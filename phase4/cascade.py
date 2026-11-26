"""Phase 4: a cheap filter join first, then the current join only on the proteins it flags.

Usage: uv run python phase4/cascade.py run      # writes data/scale/cascade.json
       uv run python phase4/cascade.py report

Pass 1: kfpfam's join at a stricter index/bar (cheaper per profile-protein pair) on all proteins;
a protein passes if any profile reaches gapped >= G1 on it.
Pass 2: the current join (k 4, T 7, bar 20, gate 16.5, hand-off gapped >= 30) on the passing
proteins only. HMMER then runs on pass 2's candidates (plus pass 1's at >= 30).
Costs (CPU-s, children's rusage) on the 1 M proteins; recall against the 50 k truth
(prefilter.py truth 50000: hits at domain E <= 1e-3, and their window occurrences).
The full-scale question is how many proteins pass pass 1: true homologues of some profile, plus
proteins with a random pass-1 candidate, which grow with the number of profiles N
(1 - exp(-rate x N)); the rate per pair is measured on reversed proteins.
"""

import json
import os
import pickle
import resource
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phase4"))
import prefilter as pf  # noqa: E402

D = pf.D
KP, ONE = pf.KP, pf.ONE
PASS1 = [(8, 22, 18), (9, 24, 20), (10, 26, 22)]
G1 = [25, 30, 35, 40]
CURRENT = (7, 20, 16.5, 30)
N50 = 50_000


def child_cpu():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def index(t):
    tidx = D / f"k4T{t}.tidx"
    if not tidx.exists():
        idx = D / f"k4T{t}.idx"
        subprocess.run([str(pf.FILTER), "build", str(KP), "4", str(t), str(idx)], check=True, capture_output=True)
        subprocess.run([str(pf.FILTER), "tile", str(KP), str(idx), str(tidx)], check=True, capture_output=True)
        idx.unlink()
    return tidx


def join(t, bar, gate, faa, out, min_gapped):
    c0 = child_cpu()
    env = dict(os.environ, FILTER_MIN_GAPPED=str(min_gapped))
    subprocess.run([str(pf.FILTER), "join", str(KP), str(index(t)), str(bar), str(gate), str(pf.BLOCK), str(faa),
                    str(out)], check=True, capture_output=True, env=env)
    rows = [ln.split("\t") for ln in open(out)]
    out.unlink()
    return [(r[0], int(r[1]), float(r[3])) for r in rows], child_cpu() - c0


def subset(names, faa, out):
    keep = set(names)
    with open(faa) as f, open(out, "w") as o:
        for name in f:
            seq = next(f)
            if name[1:].strip() in keep:
                o.write(name + seq)


def recall(cands, truth, n50names):
    """HMMER on the 50 k proteins' candidates: hits and window occurrences recovered."""
    cand = defaultdict(set)
    for p, m in cands:
        if p in n50names:
            cand[m].add(p)
    hmms = pf.profiles()
    import multiprocessing as mp  # noqa: PLC0415

    jobs = [(hmms[i], sorted(c)) for i, c in sorted(cand.items())]
    with mp.get_context("fork").Pool(pf.CPUS) as pool:
        res = pool.map(pf._search, jobs, chunksize=4)
    found = {(i, p) for (i, _), (hits, _) in zip(sorted(cand.items()), res) for p in hits}
    tp = truth["pairs"]
    M = [h.M for h in hmms]
    import segtree as st  # noqa: PLC0415

    def occ(keys):
        n = 0
        for i, p in keys:
            hf, ht = tp[(i, p)]
            if M[i] >= st.W:
                n += sum(1 for lo, hi in st.windows(M[i]) if min(hi, ht) - max(lo, hf) + 1 >= st.COVER * st.W)
        return n
    got = found & set(tp)
    return len(got) / len(tp), occ(got) / occ(tp), sum(map(len, cand.values()))


def run(_):
    truth = pickle.load(open(D / "truth50000.pkl", "rb"))
    block = pf.load(pf.first(N50))
    pf.G.update(block=block, pos={pf.nm(s.name): i for i, s in enumerate(block)})
    n50 = set(pf.G["pos"])
    n_prot = sum(1 for _ in open(ONE)) // 2
    n_prof = len(pf.profiles())
    # reversed proteins (50 k) for the random rate per pair
    rev = D / "rev50000.one.faa"
    res = {"n_prot": n_prot, "n_prof": n_prof}
    t, bar, gate, hand = CURRENT
    base, c_base = join(t, bar, gate, ONE, D / "c_base.tsv", hand)
    res["single"] = {"cpu": c_base, "pairs": len(base),
                     "recall": recall([(p, m) for p, m, _ in base], truth, n50)}
    print("single pass:", res["single"], flush=True)
    for t1, b1, g1 in PASS1:
        p1, c1 = join(t1, b1, g1, ONE, D / "c_p1.tsv", min(G1))
        d1, _ = join(t1, b1, g1, rev, D / "c_rev.tsv", min(G1))
        for gmin in G1:
            flagged = {p for p, _, g in p1 if g >= gmin}
            rate = sum(1 for _, _, g in d1 if g >= gmin) / (N50 * n_prof)
            sub = D / "c_sub.faa"
            subset(flagged, ONE, sub)
            p2, c2 = join(t, bar, gate, sub, D / "c_p2.tsv", hand)
            sub.unlink()
            cands = {(p, m) for p, m, g in p2} | {(p, m) for p, m, g in p1 if g >= hand}
            r = recall(sorted(cands), truth, n50)
            key = f"T{t1} bar {b1} gate {g1}; protein passes at gapped >= {gmin}"
            res[key] = {"pass1_cpu": c1, "pass2_cpu": c2, "flagged": len(flagged) / n_prot, "rand_rate": rate,
                        "recall": r}
            print(key, res[key], flush=True)
    json.dump(res, open(D / "cascade.json", "w"), indent=1)


def report(_):
    res = json.load(open(D / "cascade.json"))
    P0, N0 = res["n_prot"], res["n_prof"]
    s = res["single"]
    print(f"single pass (T7, bar 20): {s['cpu']:.0f} CPU-s; hit recall {s['recall'][0]:.4f}, windows {s['recall'][1]:.4f}")
    print(f"{'pass 1 setting':52} {'p1 CPU':>6} {'p2 CPU':>6} {'total':>6} {'flagged':>7} {'rand/pair':>9} "
          f"{'hits':>6} {'windows':>7}")
    for k, v in res.items():
        if not isinstance(v, dict) or k == "single":
            continue
        print(f"{k:52} {v['pass1_cpu']:6.0f} {v['pass2_cpu']:6.0f} {v['pass1_cpu'] + v['pass2_cpu']:6.0f} "
              f"{v['flagged']:7.3f} {v['rand_rate']:9.2e} {v['recall'][0]:6.4f} {v['recall'][1]:7.4f}")
    _ = (P0, N0)


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]](None)
