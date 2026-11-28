"""Phase 4: the segment-tree pipeline with the pseudo-merge policy, parallel throughout.

Usage: uv run python phase4/segpipe.py run [--rounds 2]     # writes data/segpipe/
       uv run python phase4/segpipe.py estimate --proteins P --clustered-proteins C --profiles N

Inputs: data/scale/ (costs.py build: 691 profiles from MMseqs2 30% clusters >= 25 members of the
first 1 M MGnify90 representatives; prefilter.py prep: the one-line FASTA).

Round 0 (initial profiles), then each policy round:
1. search: kfpfam's filter in its r999 mode (Rust; a spaced seed with a T per profile from theta 6.4, bar 17, gate
   16.5; only pairs with gapped >= 23.25 written) on all proteins, then hmmsearch on each profile's candidates in a
   process pool. Each
   worker extracts its hits' window occurrences (40 columns, step 20; vectorised) and returns
   compact arrays: (window, protein, first residue, last residue).
2. tree: segjoin (Rust): coordinated protein sample, bucketed inverted-index join, sparse average
   linkage; then segjoin.annotate (Rust): per node the children's protein-set Jaccard (bottom-k
   sketches) and the distinct origin profiles under it.
3. policy (explore/pseudomerge.py): every merge is a pseudo-merge (the union of its children's
   occurrences). A real profile is built and searched only for
   - low-overlap merges: children's protein Jaccard < LOW_JAC, the merge joins different profiles;
   - large nodes: >= BIG origin profiles, at the first crossing of BIG and each doubling after;
   among real merges (height < 1 - floor) not containing a profile built in an earlier round.
   The node's profile is built from its proteins' hull regions over its windows (coordinated
   sample of <= MAX_MEMBERS, FAMSA + hmmbuild --fast, in a process pool).
4. the new profiles' windows join the occurrences and the tree is rebuilt.
Stage CPU is measured as this process's plus its children's CPU time.
"""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import os
import pickle
import resource
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyhmmer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phase4"))
sys.path.insert(0, str(ROOT / "segjoin"))
import segjoin  # noqa: E402
import segtree as st  # noqa: E402
from boundaries import ALPH, build_model  # noqa: E402

SRC = ROOT / "data" / "scale"
WORK = ROOT / "data" / "segpipe"
PROTEINS, PROFILES = SRC / "sub1m.one.faa", SRC / "profiles.hmm"
FILTER = Path(os.environ.get("KFPFAM_FILTER", Path.home() / "Documents" / "kfpfam" / "filter" / "target" / "release" / "filter"))
# kfpfam's filter in its r999 mode (kfpfam's recall modes; hm-annotate seeds.py): the seed is a Golomb ruler of four
# residues with a T per profile, the highest at which a 50-residue stretch scoring THETA_BITS holds no seed with
# probability under exp(-THETA). Every initial profile's cut at Z >= 10^6 is above 30 bits, where seeds.py caps a
# threshold, so the index doesn't depend on Z. The band is scored around the first diagonal at the bar that passes,
# 15 rather than 16 as its SIMD bound is then tight on whole proteins. 691 initial profiles x 100,000 MGnify90
# representatives (E 1e-3, Z 1e9): 99.94% of hmmsearch's hits for 0.59x its CPU, against 99.82% for 0.43x at the
# earlier T 7, bar 22, gate 18 and a hand-off of 30 + log2(Z / 10^6).
SHAPE, THETA, THETA_BITS, BAR, GATE, HANDOFF, BAND, BLOCK = "10110001", 6.4, 30.0, 17, 16.5, 23.25, 15, 100_000
OVERLAP, NT, LOWEST, STEP = 0.936, 25, 4.5, 0.25  # seeds.py: this seed's words fail together; `filter seeds`' grid of T
E, Z = 1e-3, 1_000_000
FRAC = float(os.environ.get("SEG_FRAC", 0.05))  # segjoin protein sample (weefams: SEG_FRAC)
FLOOR = 0.05  # similarity floor
LOW_JAC, BIG, MAX_MEMBERS, MAX_BUILD = 0.5, 20, 300, 5000
PROCS = max(1, (os.cpu_count() or 2) - 1)
Q = np.array([.0787945, .0151600, .0535222, .0668298, .0397062, .0695071, .0229198, .0590092,
              .0594422, .0963728, .0237718, .0414386, .0482904, .0395639, .0540978, .0683364,
              .0540687, .0673417, .0114135, .0304133])
Q /= Q.sum()
G = {}  # shared with forked workers


# kfpfam's recall modes for the search (docs/how-it-works.md there): theta, diagonal bar, window gate, gapped hand-off.
# r99 costs about a third of r999's join and two thirds of join + HMMER, and loses 1.2% of HMMER's weak hits (domain
# < 60 bits) against r999's 0.06% (691 initial profiles x 50,000 proteins, 2026-11-28).
MODES = {"r999": (6.4, 17, 16.5, 23.25), "r99": (3.4, 20, 19.5, 26.25)}
# The Viterbi call (kfpfam's FILTER_VITERBI and FILTER_VITERBI_CAL): every candidate pair gets a Plan7
# Viterbi in the band of its diagonals at the bar, scored as HMMER scores its Viterbi path (local entry, length model)
# and given an E-value by the profile's own Viterbi calibration over Z, in the filter. Under HMMER's cut (E) by
# VIT_MARGIN orders a hit, its windows from the path; above it by as much, dropped; HMMER for the rest. 691 x 50,000, r99, 10^2: 90.5% of hits without HMMER at
# precision .996 (with confident mode, since removed: the Viterbi alone makes the same calls,
# 1 M test shard 0 x chunk 0), 0.4% of hits lost, HMMER on 9% of the candidates; the windows of these
# hits from the path, 89% HMMER's (94% of the shared ones' ends within 5 residues).
VIT_MARGIN = float(os.environ.get("VIT_MARGIN", 2))


def filter_env(threads, mode=None):
    handoff = MODES[mode][3] if mode else HANDOFF
    return dict(os.environ, RAYON_NUM_THREADS=str(threads), FILTER_MIN_GAPPED=str(handoff),
                FILTER_BAND=str(BAND), FILTER_DIAGONALS="any")


def kfpfam_index(kp, hmms, tidx, theta=THETA):
    """kfpfam's prep (kp/) and tiled index (tidx) of hmms, a T per profile as r999 has it (r99: theta 3.4),."""
    kp, tidx = Path(kp), Path(tidx)
    kp.mkdir(parents=True, exist_ok=True)
    lo = np.vstack([np.log2(np.asarray(h.match_emissions)[1:, :20] / Q) for h in hmms])
    np.hstack([lo, np.full((len(lo), 1), -100.0)]).astype(np.float32).tofile(kp / "profile.f32")
    np.array(np.r_[0, np.cumsum([h.M for h in hmms])], np.uint32).tofile(kp / "offs.u32")
    names = [f"p{i}" for i in range(len(hmms))]  # `filter seeds` keys the thresholds by these
    (kp / "accs.txt").write_text("".join(f"{n}\n" for n in names))
    tr = np.vstack([np.asarray(h.transition_probabilities)[1:h.M + 1] for h in hmms])  # node k's transitions out
    with np.errstate(divide="ignore"):
        tr = np.maximum(np.log2(tr), -100).astype(np.float32)
    tr.tofile(kp / "trans7.f32")  # all seven, HMMER's order, for the Viterbi (FILTER_VITERBI)
    (kp / "vcal.txt").write_text("".join(f"{h.evalue_parameters.v_mu} {h.evalue_parameters.v_lambda}\n" for h in hmms))
    (kp / "ga.tsv").write_text("".join(f"{n}\t{THETA_BITS}\t{THETA_BITS}\n" for n in names))
    table, tfile, idx = kp / "seeds.f32", kp / "T.txt", tidx.with_suffix(".idx")
    subprocess.run([str(FILTER), "seeds", str(kp), str(kp / "ga.tsv"), str(table), SHAPE], check=True, capture_output=True)
    quality = np.fromfile(table, "<f4").reshape(-1, 2, NT)[:, 1] * OVERLAP
    quality = np.maximum.accumulate(quality[:, ::-1], 1)[:, ::-1]  # it falls as T rises
    grid = LOWEST + STEP * np.arange(NT)
    np.savetxt(tfile, [np.interp(-theta, -q, grid) for q in quality], fmt="%.3f")
    subprocess.run([str(FILTER), "build", str(kp), SHAPE, "0", str(idx)], check=True, capture_output=True,
                   env=dict(os.environ, FILTER_T_FILE=str(tfile)))
    subprocess.run([str(FILTER), "tile", str(kp), str(idx), str(tidx)], check=True, capture_output=True)
    idx.unlink()
    table.unlink()


def nm(x):
    return x.decode() if isinstance(x, bytes) else x


def cpu():
    a, b = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime


class Stage:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def __enter__(self):
        self.t, self.c = time.time(), cpu()
        return self

    def __exit__(self, *_):
        self.log.setdefault(self.name, {"wall": 0.0, "cpu": 0.0})
        self.log[self.name]["wall"] += time.time() - self.t
        self.log[self.name]["cpu"] += cpu() - self.c


def windows_arr(M):
    w = np.array(st.windows(M), np.int32).reshape(-1, 2)
    return w[:, 0], w[:, 1]


def hit_windows(d, M, lo, hi):
    """Vectorised: windows (index) covered >= COVER by d's alignment, with their first and last
    matched residue."""
    a = d.alignment
    h = np.frombuffer(a.hmm_sequence.encode(), np.uint8) != 46  # not '.'
    t = np.frombuffer(a.target_sequence.encode(), np.uint8) != 45  # not '-'
    col = a.hmm_from - 1 + np.cumsum(h)
    pos = a.target_from - 1 + np.cumsum(t)
    k = h & t
    mc, mp_ = col[k], pos[k]  # matched columns (increasing) and their residues
    span = np.minimum(hi, a.hmm_to) - np.maximum(lo, a.hmm_from) + 1
    i0, i1 = np.searchsorted(mc, lo), np.searchsorted(mc, hi, "right")
    ok = (span >= st.need(hi - lo + 1, a.target_length)) & (i1 > i0)
    j = np.flatnonzero(ok)
    return j, mp_[i0[j]], mp_[i1[j] - 1]


def _search(job):
    pi, hmm, cand = job
    lo, hi = windows_arr(hmm.M)
    if "sbuf" in G:  # stages.search: the shard as flat buffers, sequences made here for this job's candidates only
        nb, no, sb, so = G["nbuf"], G["noff"], G["sbuf"], G["soff"]
        seqs = [pyhmmer.easel.TextSequence(name=nb[no[i]:no[i + 1]].decode(), sequence=sb[so[i]:so[i + 1]].decode())
                .digitize(ALPH) for i in cand]
    else:
        seqs = [G["block"][int(i)] for i in cand]
    sub = pyhmmer.easel.DigitalSequenceBlock(ALPH, seqs)
    at = {nm(x.name): int(i) for x, i in zip(seqs, cand)}  # this job's names only: no shard-wide dict in the workers
    off = G.get("off", 0)  # protein id = shard offset + index in the block
    pl = pyhmmer.plan7.Pipeline(ALPH, E=E, domE=E, Z=Z, domZ=Z)
    rows, n = [], 0
    for h in pl.search_hmm(hmm, sub):
        d = h.best_domain
        if d.i_evalue > E:
            continue
        n += 1
        if len(lo):
            j, f, l = hit_windows(d, hmm.M, lo, hi)
            if len(j):
                p = off + at[nm(h.name)]
                rows.append(np.c_[j, np.full(len(j), p), f, l].astype(np.int64))  # protein ids past 2^31
    return pi, n, (np.concatenate(rows) if rows else np.zeros((0, 4), np.int64))


def kfp_search(hmms, tag, log):
    """Pre-filtered search of hmms against all proteins: per profile (hits, local occurrences)."""
    kp, tidx = WORK / f"kprep_{tag}", WORK / f"{tag}.tidx"
    with Stage(log, "index"):
        kfpfam_index(kp, hmms, tidx)
    pairs = WORK / f"pairs_{tag}.tsv"
    with Stage(log, "filter join"):
        subprocess.run([str(FILTER), "join", str(kp), str(tidx), str(BAR), str(GATE), str(BLOCK), str(PROTEINS),
                        str(pairs)], check=True, capture_output=True, env=filter_env(PROCS))
    with Stage(log, "candidates"):
        cand = defaultdict(list)
        pid = G["pid"]
        for ln in open(pairs):
            f = ln.split("\t", 3)
            cand[int(f[1])].append(pid[f[0]])
        pairs.unlink()
        tidx.unlink()
    log["candidates_n"] = log.get("candidates_n", 0) + sum(map(len, cand.values()))
    with Stage(log, "hmmer + occurrences"):
        jobs = [(i, hmms[i], np.array(sorted(set(c)), np.int64)) for i, c in cand.items()]
        jobs.sort(key=lambda j: -len(j[2]))  # big jobs first, for balance
        out = {}
        with ProcessPoolExecutor(PROCS, mp_context=mp.get_context("fork")) as pool:  # raises if a worker dies; Pool hangs
            for pi, n, rows in pool.map(_search, jobs):
                out[pi] = (n, rows)
    return out


def _build(job):
    name, seqs = job
    h = build_model(seqs)
    h.name = name
    return h


def leaves_of(node, n, ann):
    out, stack = [], [node]
    while stack:
        x = stack.pop()
        if x < n:
            out.append(x)
        else:
            stack += [int(ann["left"][x - n]), int(ann["right"][x - n])]
    return out


def select(ann, n, prof_of_seg, built_profiles):
    """Policy nodes (node ids >= n) and the reason for each."""
    m = len(ann["height"])
    npf = np.r_[np.ones(n, np.uint32), ann["nprof"]]
    L, R = ann["left"].astype(np.int64), ann["right"].astype(np.int64)
    real = ann["height"] < 1 - FLOOR
    new = ann["nprof"] > np.maximum(npf[L], npf[R])
    low = real & new & (ann["jac"] < LOW_JAC)
    lvl = np.where(npf >= BIG, np.floor(np.log2(np.maximum(npf, 1) / BIG)), -1)
    big = real & (lvl[n:] > np.maximum(lvl[L], lvl[R]))
    sel = np.flatnonzero(low | big)
    if built_profiles:
        # skip nodes containing a profile built in an earlier round
        has = np.zeros(n + m, bool)
        has[:n] = np.isin(prof_of_seg, list(built_profiles))
        for i in range(m):  # merges are in creation order: children before parents
            has[n + i] = has[L[i]] | has[R[i]]
        sel = sel[~has[n + sel]]
    reason = {int(i) + n: ("low overlap" if low[i] else "") + (" large" if big[i] else "") for i in sel}
    return sorted(reason, key=lambda x: -ann["nwin"][x - n])[:MAX_BUILD], reason


def node_regions(node, n, ann, occ_by_seg, occ, seqs):
    """Hull region per protein over the node's windows, coordinated sample of <= MAX_MEMBERS."""
    rows = np.concatenate([occ[occ_by_seg[s]:occ_by_seg[s + 1]] for s in leaves_of(node, n, ann)])
    o = np.argsort(rows[:, 1], kind="stable")
    rows = rows[o]
    starts = np.r_[0, np.flatnonzero(np.diff(rows[:, 1])) + 1]
    prot = rows[starts, 1]
    lo, hi = np.minimum.reduceat(rows[:, 2], starts), np.maximum.reduceat(rows[:, 3], starts)
    keep = np.argsort(segjoin_hash(prot))[:MAX_MEMBERS]
    return [seqs[p][lo[k] - 1:hi[k]] for k, p in zip(keep, prot[keep])]


def segjoin_hash(p):
    return (p.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(11)


def run(a):
    WORK.mkdir(exist_ok=True)
    log = {"procs": PROCS}
    with Stage(log, "load"):
        with pyhmmer.easel.SequenceFile(PROTEINS, digital=True, alphabet=ALPH) as f:
            block = f.read_block()
        names = [nm(s.name) for s in block]
        seqs = [ln.rstrip("\n") for i, ln in enumerate(open(PROTEINS)) if i % 2]
        G.update(block=block, pid={x: i for i, x in enumerate(names)})
        with pyhmmer.plan7.HMMFile(PROFILES) as f:
            hmms = list(f)
    log["proteins"], log["residues"], log["profiles0"] = len(block), sum(map(len, seqs)), len(hmms)
    seg_prof, occs, built, rounds = [], [], set(), []
    new = list(range(len(hmms)))
    for r in range(a.rounds + 1):
        rl = {}
        res = kfp_search([hmms[i] for i in new], f"r{r}", rl)
        for k, i in enumerate(new):
            n_hits, rows = res.get(k, (0, np.zeros((0, 4), np.int32)))
            base = len(seg_prof)
            nw = len(windows_arr(hmms[i].M)[0])
            seg_prof += [i] * nw
            if len(rows):
                rows = rows.copy()
                rows[:, 0] += base
                occs.append(rows)
            rl.setdefault("hits", 0)
            rl["hits"] += n_hits
        occ = np.concatenate(occs)
        n = len(seg_prof)
        with Stage(rl, "tree (segjoin)"):
            merges, sj = segjoin.tree(occ[:, 0], occ[:, 1], n, frac=FRAC, floor=FLOOR)
        with Stage(rl, "annotate"):
            ann = segjoin.annotate(merges, occ[:, 0], occ[:, 1], np.array(seg_prof))
        rl.update(windows=n, occurrences=len(occ), join=sj)
        if r == a.rounds:
            rounds.append(rl)
            break
        with Stage(rl, "policy"):
            nodes, reason = select(ann, n, np.array(seg_prof), built)
            o = np.argsort(occ[:, 0], kind="stable")
            occ_s = occ[o]
            occ_by_seg = np.searchsorted(occ_s[:, 0], np.arange(n + 1))
            jobs = [(f"r{r}n{x}", node_regions(x, n, ann, occ_by_seg, occ_s, seqs)) for x in nodes]
            jobs = [j for j in jobs if len(j[1]) >= 10]
        rl["selected"] = {"nodes": len(nodes), "low overlap": sum("low" in reason[x] for x in nodes),
                          "large": sum("large" in reason[x] for x in nodes), "built": len(jobs),
                          "real merges": int((ann["height"] < 1 - FLOOR).sum())}
        with Stage(rl, "build node profiles"):
            with ProcessPoolExecutor(PROCS, mp_context=mp.get_context("fork")) as pool:  # raises if a worker dies; Pool hangs
                nh = list(pool.map(_build, jobs))
        new = list(range(len(hmms), len(hmms) + len(nh)))
        hmms += nh
        built |= set(new)
        rounds.append(rl)
        print(f"round {r}: {json.dumps(rl, default=float)}", flush=True)
        if not nh:
            break
    log["rounds"] = rounds
    json.dump(log, open(WORK / "run.json", "w"), indent=1, default=float)
    pickle.dump({"occ": occ, "seg_prof": seg_prof, "merges": merges, "ann": ann}, open(WORK / "tree.pkl", "wb"))
    print(json.dumps(log, indent=1, default=float))


def estimate(a):
    """Full-scale cost from run.json, scaling each stage by its driver."""
    lg = json.load(open(WORK / "run.json"))
    P0, res0, N0 = lg["proteins"], lg["residues"], lg["profiles0"]
    r0 = lg["rounds"][0]
    P, C, N = a.proteins, a.clustered_proteins, a.profiles
    s = P / P0  # proteins scale
    pair0 = N0 * P0
    # hits scale with the proteins in clusters >= 25 (costs.py: hits = k x members)
    members0 = pickle.load(open(SRC / "info.pkl", "rb"))["clustered"]
    f_hits = C / members0
    per_cand = r0["hmmer + occurrences"]["cpu"] / r0["candidates_n"]
    rand = 5.0e-6  # decoy candidates per pair at gapped >= 40, the hand-off at 10^9 (prefilter2.py, reversed proteins)

    # filter join = fixed cost per pass over the proteins (postings) + cost per profile-protein pair,
    # fitted over the rounds (each round is one pass with a different number of profiles)
    npr = [N0] + [lg["rounds"][i - 1]["selected"]["built"] for i in range(1, len(lg["rounds"]))]
    jc = [rl["filter join"]["cpu"] for rl in lg["rounds"]]
    per_pass, per_prof = np.polyfit(npr, jc, 1)[::-1] if len(npr) > 1 else (0.0, jc[0] / N0)
    per_pass, per_pair = per_pass / P0, per_prof / P0
    print(f"filter join: {per_pass * 1e6:.1f} CPU-s per pass per 10^6 proteins + {per_pair * 1e9:.0f} ns per "
          f"profile-protein pair; HMMER {per_cand * 1e3:.2f} ms per candidate")

    def search(rl, n_prof, n_local):
        """join (per pass + per pair); HMMER on true candidates (scale with hits) and on random
        candidates (per pair, at the full-scale hand-off)."""
        return [("filter join", per_pass * P + per_pair * n_prof * P),
                ("hmmer + occurrences (hits)", rl["hmmer + occurrences"]["cpu"] * f_hits),
                ("hmmer on random candidates", n_prof * P * rand * per_cand),
                ("index + candidates", (rl["index"]["cpu"] + rl["candidates"]["cpu"]) * n_prof / n_local * s)]
    rows = [("round 0: " + k_, v) for k_, v in search(r0, N, N0)]
    rows += [("round 0: tree (segjoin) + annotate",
              (r0["tree (segjoin)"]["cpu"] + r0["annotate"]["cpu"]) * f_hits)]
    for i, rl in enumerate(lg["rounds"][1:], 1):
        prev = lg["rounds"][i - 1]
        nb = prev["selected"]["built"]
        frac_new = nb / N0
        rows.append((f"round {i}: build {nb} node profiles ({frac_new:.1%} of initial)",
                     prev["build node profiles"]["cpu"] / max(nb, 1) * frac_new * N))
        rows.append((f"round {i}: policy (select + regions)", prev["policy"]["cpu"] * f_hits))
        rows += [(f"round {i}: {k_}", v) for k_, v in search(rl, frac_new * N, nb)]
        rows.append((f"round {i}: tree + annotate", (rl["tree (segjoin)"]["cpu"] + rl["annotate"]["cpu"]) * f_hits))
    tot = sum(v for _, v in rows)
    print(f"local: {P0:,} proteins, {N0} profiles, {PROCS} worker processes; full scale: {P:.3g} proteins, "
          f"{N:.3g} profiles, {C:.3g} clustered proteins (hits x {f_hits:.3g})")
    print(f"{'stage':58} {'CPU-hours':>11} {'share':>6}")
    for name, v in rows:
        print(f"{name:58} {v / 3600:11.3g} {v / tot:6.1%}")
    print(f"{'total':58} {tot / 3600:11.3g}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--proteins", type=float)
    ap.add_argument("--clustered-proteins", type=float)
    ap.add_argument("--profiles", type=float)
    args = ap.parse_args()
    {"run": run, "estimate": estimate}[args.mode](args)
