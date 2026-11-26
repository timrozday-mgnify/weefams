"""Phase 4: hard EM with competition for a split, started from a rough split column.

Usage: uv run python phase4/em.py [--rounds 3] [--procs 6]   (writes data/phase4/em.pkl)

Question: phase 4's loop rebuilt each half from its own recruits and the boundaries drifted.
Hard EM with *competition* (both halves parse each protein jointly) puts the boundary per
protein, rather than at one model column. Does it recover Pfam boundaries from a rough start?

For each two-domain model (A, B) and pool (context.py's mixed pools: 600 proteins, a share f
of single-domain proteins), start at column k = true site + delta:
- round 0: the A-B model's alignment of each hit is cut at the residue aligned to k;
- M-step: rebuild each half from its regions, each extended SLACK residues past its cut so
  the halves overlap and can move (FAMSA, hmmbuild --fast symfrac 0.5; <= CAP regions);
- E-step: search both halves on the pool. A protein hit by both (A before B) is cut at the
  residue c maximising A's per-residue emission log-odds up to c plus B's after c (the
  competition); a protein hit by one half gives that half a region (single-domain evidence).
Scored on the A-B proteins: the junction (midpoint of A's end and B's start after the cut)
against Pfam's linker [env_to(A), env_from(B)]: share within 5 and 10 residues of it.
"""

import argparse
import csv
import multiprocessing as mp
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyhmmer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phase4"))
from boundaries import ALPH, OUT, P0, build_model, proteins  # noqa: E402
from context import N_POOL, Z, domain_sets, models  # noqa: E402
from loop import target_pos_at  # noqa: E402
from sitemetrics import BG  # noqa: E402

SLACK, CAP, E = 20, 300, 1e-3
DELTAS, FRACS = (-30, 0, 30), (0.0, 0.25)
AA = {c: i for i, c in enumerate(ALPH.symbols[:20])}
G = {}  # globals for forked workers


def residue_scores(hmm, d):
    """Target position (1-based) -> emission log-odds of that residue under d's alignment
    (match states only; inserts score 0)."""
    e = np.asarray(hmm.match_emissions)
    a, out = d.alignment, {}
    col, pos = a.hmm_from - 1, a.target_from - 1
    for h, t in zip(a.hmm_sequence, a.target_sequence):
        if h != ".":
            col += 1
        if t != "-":
            pos += 1
            out[pos] = np.log2(e[col, AA[t.upper()]] / BG[AA[t.upper()]]) if h != "." and t.upper() in AA else 0.0
    return out


def best(hmm, block):
    pl = pyhmmer.plan7.Pipeline(ALPH, E=E, domE=E, Z=Z, domZ=Z)
    return {(h.name.decode() if isinstance(h.name, bytes) else h.name): h.best_domain for h in pl.search_hmm(hmm, block)}


def junction_error(a_end, b_start, envs):
    lo, hi = envs
    j = (a_end + b_start) / 2
    return 0.0 if lo <= j <= hi else min(abs(j - lo), abs(j - hi))


def one(job):
    name, f, delta, rounds = job
    hmm, M, site, pick, kind = G["jobs"][(name, f)]
    seqs, envs = G["seqs"], G["envs"]
    block = pyhmmer.easel.DigitalSequenceBlock(ALPH, [
        pyhmmer.easel.TextSequence(name=p.encode(), sequence=seqs[p]).digitize(ALPH) for p in pick])
    k = int(np.clip(site + delta, 10, M - 10))
    ab = [p for p in pick if kind[p] == "AB"]
    errs, ra, rb = [], [], []
    for p, d in best(hmm, block).items():
        c = target_pos_at(d, k)
        if c is None:
            continue
        ra.append((p, d.alignment.target_from, c))
        rb.append((p, c + 1, d.alignment.target_to))
    # round-0 error: the fixed-column cut
    cut0 = {p: c for p, _, c in ra}
    errs.append([junction_error(cut0[p], cut0[p] + 1, envs[p]) for p in ab if p in cut0])
    rng = np.random.default_rng(0)
    for _ in range(rounds):
        halves = []
        for regs, sign in ((ra, 1), (rb, -1)):
            ext = [seqs[p][max(0, (s - 1) - (SLACK if sign < 0 else 0)):e + (SLACK if sign > 0 else 0)]
                   for p, s, e in regs]
            ext = [s for s in ext if len(s) >= 20]
            if len(ext) > CAP:
                ext = [ext[i] for i in rng.choice(len(ext), CAP, replace=False)]
            halves.append(build_model(ext) if len(ext) >= 10 else None)
        if None in halves:
            break
        ha, hb = (best(h, block) for h in halves)
        ra, rb, cut = [], [], {}
        for p in set(ha) | set(hb):
            da, db = ha.get(p), hb.get(p)
            if da and db and da.alignment.target_from <= db.alignment.target_from:
                sa, sb = residue_scores(halves[0], da), residue_scores(halves[1], db)
                lo, hi = db.alignment.target_from - 1, da.alignment.target_to
                if hi <= lo:  # no overlap: each keeps its own alignment
                    c, c2 = da.alignment.target_to, db.alignment.target_from
                else:
                    gain = [sum(sa.get(i, 0) for i in range(lo + 1, c + 1)) +
                            sum(sb.get(i, 0) for i in range(c + 1, hi + 1)) for c in range(lo, hi + 1)]
                    c = lo + int(np.argmax(gain))
                    c2 = c + 1
                ra.append((p, da.alignment.target_from, c))
                rb.append((p, c2, db.alignment.target_to))
                cut[p] = (c, c2)
            elif da and db:  # wrong order: keep the stronger
                (ra if da.score >= db.score else rb).append(
                    (p, *((da.alignment.target_from, da.alignment.target_to) if da.score >= db.score
                          else (db.alignment.target_from, db.alignment.target_to))))
            else:
                d = da or db
                (ra if da else rb).append((p, d.alignment.target_from, d.alignment.target_to))
        errs.append([junction_error(*cut[p], envs[p]) for p in ab if p in cut])
    return name, f, delta, errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    has, pair_prots = domain_sets()
    info, hm = models()
    info = info[:a.limit]
    doms = defaultdict(list)
    for r in csv.DictReader(open(P0 / "domains.tsv"), delimiter="\t"):
        doms[r["protein"]].append((int(r["env_from"]), int(r["env_to"]), r["acc"]))
    rng = np.random.default_rng(0)
    jobs, envs = {}, {}
    for m in info:
        A, B = m["family"]
        ab = sorted(set(pair_prots[(A, B)]))
        ao, bo = sorted(has[A] - has[B]), sorted(has[B] - has[A])
        for f in FRACS:
            n1 = int(round(f * N_POOL))
            na, nb = min(n1 // 2, len(ao)), min(n1 - n1 // 2, len(bo))
            n_ab = min(N_POOL - na - nb, len(ab))
            pab = list(rng.choice(ab, n_ab, replace=False))
            pick = pab + (list(rng.choice(ao, na, replace=False)) if na else []) + \
                (list(rng.choice(bo, nb, replace=False)) if nb else [])
            kind = {p: ("AB" if i < n_ab else "1") for i, p in enumerate(pick)}
            jobs[(m["name"], f)] = (hm[m["name"]], m["M"], m["true"][0] + 1, pick, kind)
            for p in pab:  # linker of the first adjacent A-B pair
                ds = sorted(doms[p])
                for (a1, b1, f1), (a2, b2, f2) in zip(ds, ds[1:]):
                    if (f1, f2) == (A, B) and 0 <= a2 - b1 <= 50:
                        envs[p] = (b1, a2)
                        break
    G.update(jobs=jobs, envs=envs, seqs=proteins({p for j in jobs.values() for p in j[3]}))
    work = [(n, f, d, a.rounds) for (n, f) in jobs for d in DELTAS]
    with mp.get_context("fork").Pool(a.procs) as pool:
        res = list(pool.imap_unordered(one, work, chunksize=2))
    pickle.dump(res, open(OUT / "em.pkl", "wb"))
    report(res, a.rounds)


def report(res, rounds):
    agg = defaultdict(lambda: defaultdict(list))
    for _, f, d, errs in res:
        for r, e in enumerate(errs):
            if e:
                e = np.array(e)
                agg[(f, d)][r].append(((e <= 5).mean(), (e <= 10).mean(), np.median(e)))
    print(f"{len({n for n, *_ in res})} two-domain models; per model, share of A-B proteins whose junction lies"
          " within 5 / 10 residues of Pfam's linker (median over models), and median error")
    print(f"{'f':>5} {'delta':>5}  " + "  ".join(f"{'round ' + str(r) + (' (cut)' if r == 0 else ''):>20}"
                                                for r in range(rounds + 1)))
    for (f, d), byr in sorted(agg.items()):
        cells = []
        for r in range(rounds + 1):
            v = np.array(byr.get(r, []))
            cells.append(f"{np.median(v[:, 0]):.2f}/{np.median(v[:, 1]):.2f} {np.median(v[:, 2]):5.1f} n{len(v):<3}"
                         if len(v) else "-")
        print(f"{f:5.2f} {d:+5d}  " + "  ".join(f"{c:>20}" for c in cells))


if __name__ == "__main__":
    if sys.argv[1:2] == ["report"]:
        report(pickle.load(open(OUT / "em.pkl", "rb")), 4)
    else:
        main()
