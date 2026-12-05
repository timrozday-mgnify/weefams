"""Build and test any node of the vertical tree after the run, from what the run records (weefams-hierarchy.md).

  python explore/node_build.py DIR (--nodes X [X ...] | --band LO HI --sample K) [--seed S] [--check TSV ...]
                               [--fasta FASTA_DIR]

DIR holds VTREE's vtree.pkl and wsample.npz and WEXTRACT's wmembers_*_*.pkl (each window's sampled members and
their sequence segments), or with --fasta its wocc_*.npz (the members only; sequences from the proteins FASTA). A node's members are its windows' members (the bottom-k of their union), exactly as
WBUILD takes them, so any node can be built and tested later: WBUILD's own `_node`, run here on demand.
--band: K random internal nodes with height in [LO, HI) (e.g. 0.95 1.0: above the cut, never built by WBUILD).
--check: weefams_*.tsv files from WBUILD; their nodes are rebuilt and the recall compared.
"""
import argparse
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase4"))
import stages  # noqa: E402


def one(x):
    t = time.process_time()
    r = stages._node(x)
    return dict(node=x, windows=len(r["wins"]), train=len(r["tr"]), test=len(r["te"]),
                recall=r.get("recall", float("nan")), loo_bits=r.get("stats", {}).get("loo_bits", float("nan")),
                cpu=time.process_time() - t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--nodes", type=int, nargs="*", default=[])
    ap.add_argument("--band", type=float, nargs=2)
    ap.add_argument("--sample", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", nargs="*", default=[])
    ap.add_argument("--fasta", help="directory of proteins.json and its shards: read wocc_*.npz, not wmembers")
    a = ap.parse_args()
    d = Path(a.dir)
    t = pickle.load(open(d / "vtree.pkl", "rb"))
    n, ann = t["n"], t["ann"]
    nodes = list(a.nodes)
    want = {}
    for f in a.check:
        for r in stages.csv_rows(f):
            if r["recall"] != "nan":
                want[int(r["node"])] = float(r["recall"])
    nodes += list(want)
    if a.band:
        h = ann["height"]
        c = np.flatnonzero((h >= a.band[0]) & (h < a.band[1]) & (ann["nwin"] <= 200)) + n  # bounded size
        nodes += np.random.default_rng(a.seed).choice(c, min(a.sample, len(c)), replace=False).tolist()
    need = {w for x in nodes for w in stages._leaves(int(x), n, ann)}
    t0 = time.time()
    occ, seq = [], {}
    if a.fasta:  # the occurrences-only record (WEXTRACT's wocc_*.npz), segments cut from the proteins FASTA
        for f in sorted(d.glob("wocc_*.npz")):
            z = np.load(f)
            m = np.isin(z["window"], list(need))
            occ.append(np.c_[z["window"][m], z["protein"][m], z["lo"][m], z["hi"][m]].astype(np.int64))
        occ = np.concatenate(occ)
        prots = set(np.unique(occ[:, 1]).tolist())
        fd = Path(a.fasta)
        for sh in json.load(open(fd / "proteins.json"))["shards"]:
            off = sh["offset"]
            for k, ln in enumerate(open(fd / sh["path"])):
                if k % 2 and k // 2 + off in prots:
                    s = ln.rstrip("\n")
                    seq[k // 2 + off] = (1, s, len(s))  # the whole protein: _region clips the same as a segment
    else:  # WEXTRACT's wmembers_*_*.pkl: members with their sequence segments
        for f in sorted(d.glob("wmembers_*_*.pkl")):
            z = pickle.load(open(f, "rb"))
            m = np.isin(z["occ"][:, 0], list(need))
            if m.any():
                occ.append(z["occ"][m])
                ps = set(np.unique(z["occ"][m, 1]).tolist())
                seq.update({p: v for p, v in z["seq"].items() if p in ps})
        occ = np.concatenate(occ).astype(np.int64)
    occ = occ[np.argsort(occ[:, 0], kind="stable")]
    stages.W_G.update(n=n, ann=ann, seg_prof=t["seg_prof"], occ=occ, seq=seq, z=stages.wf.Z_CUT, prefix="wee",
                      thresh=np.load(d / "wsample.npz")["thresh"], by_w=np.searchsorted(occ[:, 0], np.arange(n + 1)))
    print(f"{len(nodes):,} nodes, {len(need):,} windows, {len(occ):,} member occurrences loaded in "
          f"{time.time() - t0:.0f} s", flush=True)
    with ProcessPoolExecutor(int(os.environ.get("STAGE_CPUS", os.cpu_count())), mp_context=mp.get_context("fork")) as pool:
        res = list(pool.map(one, [int(x) for x in nodes]))
    if want:
        got = np.array([(want[r["node"]], r["recall"]) for r in res if r["node"] in want])
        print(f"rebuilt {len(got):,} of WBUILD's nodes: recall identical in {np.mean(got[:, 0] == got[:, 1]):.3f}, "
              f"max difference {np.abs(got[:, 0] - got[:, 1]).max():.3g}")
    new = [r for r in res if r["node"] not in want]
    for r in new:
        h = ann["height"][r["node"] - n] if r["node"] >= n else 0.0
        print(f"  node {r['node']}: height {h:.3f}, {r['windows']} windows, {r['train']} train / {r['test']} test, "
              f"recall {r['recall']:.2f}, loo_bits {r['loo_bits']:.2f}, {r['cpu']:.2f} CPU-s")
    if new:
        print(f"median CPU-s a node {np.median([r['cpu'] for r in new]):.2f}")


if __name__ == "__main__":
    main()
