"""Phase 4: the split -> rebuild -> recruit -> re-scan loop, with no reference profiles.

Usage: uv run python phase4/loop.py run [--rounds 3]   (writes data/phase4/loop.pkl)
       uv run python phase4/loop.py evaluate
       uv run python phase4/loop.py selftest

Candidates: every phase-4 test model. Splits are proposed by the reference-free rule from
explore_split.candidates (two dissimilar candidates aligned to disjoint segments).

Round 0: each model searched against the 5.09 M whole proteins (domain E <= 1e-5, top RECRUIT
hits). Later rounds search only the proteins any model hit at E <= 10 in round 0 (memory),
with E-values at the full sample size. A proposed split at column k cuts each hit's aligned target at the residue aligned to k:
left recruits are the target residues aligned to columns <= k, right recruits the rest.
Unsplit models recruit their hits' envelopes.
Rounds 1..R: rebuild each unit (half or whole model) from its recruits (FAMSA, hmmbuild --fast
symfrac 0.5), search it against the proteins, recruit the envelopes of its top hits. After every
round each unit is mapped back to the original model by searching it against the model's
consensus: the envelope on the consensus gives the unit's columns on the original model.
Acceptance evidence for a split, from the last round: proteins hit by one half and not the other.
"""

import argparse
import io
import pickle
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pyhmmer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phase4"))
import explore_split  # noqa: E402
from boundaries import ALPH, OUT, SAMPLE, build_model  # noqa: E402

RECRUIT, MIN_LEN, E = 500, 30, 1e-5


def target_pos_at(d, k):
    """1-based target residue aligned at or before model column k in domain d (None if none)."""
    a = d.alignment
    col, pos, last = a.hmm_from - 1, a.target_from - 1, None
    for h, t in zip(a.hmm_sequence, a.target_sequence):
        if h != ".":
            col += 1
        if t != "-":
            pos += 1
        if col > k:
            break
        if t != "-" and h != ".":
            last = pos
    return last


def search(hmms, block, cpus, z=None, report=E):
    """Streams TopHits in query order (kept lazy: alignments for 10^3 models don't fit in memory).
    z: database size for E-values (the full sample when block is a subset)."""
    z = z or len(block)
    return pyhmmer.hmmsearch(hmms, block, cpus=cpus, E=report, domE=report, Z=z, domZ=z)


def best_domains(hits, n):
    """(protein name, domain) of the top n hits' best domains."""
    out = []
    for h in list(hits)[:n]:
        d = h.best_domain
        if d.i_evalue <= E:
            out.append((h.name, d))
    return out


def envelopes(hits, seqs, n):
    return [seqs(p)[d.env_from - 1:d.env_to] for p, d in best_domains(hits, n)
            if d.env_to - d.env_from + 1 >= MIN_LEN]


def map_back(units, cons_of):
    """Columns of each unit on its original model: (start, end) of its best envelope on the
    model's consensus, or None."""
    out = {}
    for key, hmm in units.items():
        c = cons_of[key[0]]
        hits = pyhmmer.plan7.Pipeline(ALPH, E=10.0, domE=10.0, Z=1).search_hmm(hmm, c)
        out[key] = None
        for h in hits:
            d = h.best_domain
            out[key] = (d.env_from, d.env_to)
    return out


def run(a):
    info = pickle.load(open(OUT / "info.pkl", "rb"))
    with redirect_stdout(io.StringIO()):
        segs = explore_split.candidates(info)
    similar = {(x[3], n) for n, ss in segs.items() for x in ss}
    proposal = {}
    for m in info:
        s = sorted(segs[m["name"]], reverse=True)
        for i in range(len(s)):
            for j in range(i + 1, len(s)):
                x, y = sorted([s[i], s[j]], key=lambda z: z[1])
                if x[2] - y[1] < 10 and (x[3], y[3]) not in similar and (y[3], x[3]) not in similar:
                    proposal[m["name"]] = int((x[2] + y[1]) / 2)
                    break
            if m["name"] in proposal:
                break
    with pyhmmer.plan7.HMMFile(OUT / "models.hmm") as f:
        models = {h.name: h for h in f}
    cons_of = {n: pyhmmer.easel.DigitalSequenceBlock(ALPH, [pyhmmer.easel.TextSequence(
        name=b"c", sequence=h.consensus.upper()).digitize(ALPH)]) for n, h in models.items()}
    with pyhmmer.easel.SequenceFile(SAMPLE, digital=True, alphabet=ALPH) as f:
        block = f.read_block()
    pos = {s.name: i for i, s in enumerate(block)}
    seqs = lambda p: block[pos[p]].textize().sequence  # noqa: E731
    print(f"{len(models)} models, {len(proposal)} with a proposed split", flush=True)
    names = list(models)
    recruits = {}
    z_full = len(block)
    touched = set()  # proteins any model hits at E <= 10: the database for later rounds
    for n, hits in zip(names, search([models[x] for x in names], block, a.cpus, report=10.0)):
        touched.update(h.name for h in hits)
        if n in proposal:
            k = proposal[n]
            left, right = [], []
            for p, d in best_domains(hits, RECRUIT):
                cut = target_pos_at(d, k)
                s = seqs(p)
                if cut is not None and cut - d.alignment.target_from + 1 >= MIN_LEN:
                    left.append(s[d.alignment.target_from - 1:cut])
                if cut is not None and d.alignment.target_to - cut >= MIN_LEN:
                    right.append(s[cut:d.alignment.target_to])
            recruits[(n, "L")], recruits[(n, "R")] = left, right
        recruits[(n, "W")] = envelopes(hits, seqs, RECRUIT)
    # keep only touched proteins: the full 5.09 M block doesn't fit next to 12 search threads
    block = pyhmmer.easel.DigitalSequenceBlock(ALPH, [block[pos[p]] for p in sorted(touched)])
    pos = {s.name: i for i, s in enumerate(block)}
    print(f"round 0 done; later rounds search {len(block):,} touched proteins", flush=True)
    history, last_hits = [], {}
    for r in range(1, a.rounds + 1):
        units = {k: build_model(v) for k, v in recruits.items() if len(v) >= 10}
        keys = list(units)
        for k in keys:
            units[k].name = f"{k[0]}|{k[1]}"
        all_hits = search([units[k] for k in keys], block, a.cpus, z=z_full)
        recruits = {}
        for k, hits in zip(keys, all_hits):
            recruits[k] = envelopes(hits, seqs, RECRUIT)
            last_hits[k] = {h.name for h in hits if h.best_domain.i_evalue <= E}
        history.append(map_back(units, cons_of))
        print(f"round {r}: {len(units)} units", flush=True)
        # checkpoint every round, so a killed run keeps what it finished
        pickle.dump({"proposal": proposal, "history": history,
                     "own_only": {n: (len(last_hits.get((n, "L"), set()) - last_hits.get((n, "R"), set())),
                                      len(last_hits.get((n, "R"), set()) - last_hits.get((n, "L"), set())))
                                  for n in proposal}},
                    open(OUT / "loop.pkl", "wb"))
        del units, all_hits


def evaluate(_a):
    info = {m["name"]: m for m in pickle.load(open(OUT / "info.pkl", "rb"))}
    L = pickle.load(open(OUT / "loop.pkl", "rb"))
    prop, hist, own = L["proposal"], L["history"], L["own_only"]
    split_names = [n for n in prop if info[n]["kind"] == "split"]
    single_names = [n for n in prop if info[n]["kind"] == "trim"]
    print(f"proposed splits: {len(split_names)} two-domain, {len(single_names)} one-domain")
    e0 = [abs(prop[n] + 0.5 - (info[n]["true"][0] + 1)) for n in split_names]
    print(f"round 0 (rough point): split error median {np.median(e0):.1f}, <= 10 {np.mean(np.array(e0) <= 10):.3f}")
    for r, mp in enumerate(hist, 1):
        err, trim = [], []
        for n in split_names:
            lft, rgt = mp.get((n, "L")), mp.get((n, "R"))
            if lft and rgt:
                err.append(abs((lft[1] + rgt[0]) / 2 - (info[n]["true"][0] + 1)))
        for n, m in info.items():
            w = mp.get((n, "W"))
            if m["kind"] == "trim" and w:
                trim += [abs(w[0] - (m["true"][0] + 1)), abs(w[1] - (m["true"][1] + 1))]
        err, trim = np.array(err), np.array(trim)
        print(f"round {r}: split error median {np.median(err):.1f}, <= 10 {(err <= 10).mean():.3f} "
              f"(n {len(err)}); trim error median {np.median(trim):.1f}, <= 10 {(trim <= 10).mean():.3f} "
              f"(n {len(trim) // 2})")
    s2 = np.array([min(own[n]) for n in split_names])
    s1 = np.array([min(own[n]) for n in single_names])
    auc = explore_split.auc(s2, s1)
    print(f"acceptance (proteins hit by one half but not the other, min of the two): AUC {auc:.3f}; "
          f"median {np.median(s2):.0f} (two-domain) vs {np.median(s1):.0f} (one-domain)")
    for t in (10, 50, 100):
        print(f"  accept if >= {t}: two-domain {(s2 >= t).mean():.3f}, one-domain {(s1 >= t).mean():.3f}")


def selftest(_a):
    class A:  # a fake alignment: columns 3..7, one insert, one deletion
        hmm_from, target_from = 3, 10
        hmm_sequence, target_sequence = "ab.cdx", "ABXC-E"

    class D:
        alignment = A
    # columns: a=3 b=4 (insert) c=5 d=6 x=7 ; target: A=10 B=11 X=12 C=13 (gap) E=14
    assert target_pos_at(D, 4) == 11, target_pos_at(D, 4)
    assert target_pos_at(D, 6) == 13, target_pos_at(D, 6)
    assert target_pos_at(D, 7) == 14, target_pos_at(D, 7)
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "evaluate", "selftest"])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--cpus", type=int, default=12)
    a = ap.parse_args()
    {"run": run, "evaluate": evaluate, "selftest": selftest}[a.mode](a)


if __name__ == "__main__":
    main()
