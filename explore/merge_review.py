"""Merges against their children (docs/weefams-review.md, merging).

  python explore/merge_review.py --run DIR --tsv weefams.tsv [--n 300] --out FILE

DIR as explore/wbuild_review.py (vtree.pkl, wnodes.npy, wsample.npz, wmembers_*.pkl; some batches will do). For --n candidate merges
accepted and --n that failed, the merge and its two children are built as WBUILD would (training half, own cut).
On the merge's held-out fragments: the merge's recall, and the recall of its accepted children together (a child
is accepted on its own held-out members, as WBUILD tests it).
"""
import argparse
import csv
import multiprocessing as mp
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wbuild_review as wr  # noqa: E402

wf, G = wr.wf, wr.G


def load(run, nodes):
    """As wbuild_review.load, for any nodes: a node's batch is its candidate's (wnodes index mod 200)."""
    d = Path(run)
    t = pickle.load(open(d / "vtree.pkl", "rb"))
    n, ann = t["n"], t["ann"]
    cand = np.load(d / "wsample.npz")["cand"]
    leaves = {x: wr.leaves_of(x, n, ann) for x in nodes}
    need = {w for ls in leaves.values() for w in ls}
    batches = sorted({int(cand[ls[0]]) % 200 for ls in leaves.values()})
    occ, seq = [], {}
    for b in batches:
        for f in sorted(d.glob(f"wmembers_*_{b}.pkl")):
            z = pickle.load(open(f, "rb"))
            m = np.isin(z["occ"][:, 0], list(need))
            occ.append(z["occ"][m])
            ps = set(np.unique(z["occ"][m, 1]).tolist())
            seq.update({p: v for p, v in z["seq"].items() if p in ps})
    occ = np.concatenate(occ).astype(np.int64)
    occ = occ[np.argsort(occ[:, 0], kind="stable")]
    G.update(occ=occ, seq=seq, leaves=leaves, thresh=np.load(d / "wsample.npz")["thresh"],
             by_w=np.searchsorted(occ[:, 0], np.arange(n + 1)), n=n, ann=ann)


def model(x):
    """WBUILD's weefam of node x: (hmm, cut, held-out members, self-recall), or None if too few members."""
    mem = wr.members(x)
    tr = [m for m in mem if wf.is_train(m[0])]
    te = [m for m in mem if not wf.is_train(m[0])]
    if len(tr) < wf.MIN_TRAIN or not te:
        return None
    hmm, cut = wr.build(tr)
    return hmm, cut, te, float((wf.region_scores(hmm, wr.frag(te)) >= cut).mean())


def compare(x):
    n, ann = G["n"], G["ann"]
    kids = [int(ann["left"][x - n]), int(ann["right"][x - n])]
    mx = model(x)
    if mx is None:
        return None
    hmm, cut, te, rec = mx
    fr = wr.frag(te)
    out = dict(node=x, windows=len(G["leaves"][x]), held=len(te), M=hmm.M, merge=rec)
    union = np.zeros(len(te), bool)
    for i, k in enumerate(kids):
        mk = model(k)
        ok = mk is not None and mk[3] >= wf.SELF_MIN
        out[f"child{i}_recall"] = mk[3] if mk else float("nan")
        out[f"child{i}_M"] = mk[0].M if mk else 0
        if ok:
            union |= wf.region_scores(mk[0], fr) >= mk[1]
    out["children"] = float(union.mean())
    out["n_children_ok"] = sum(out[f"child{i}_recall"] >= wf.SELF_MIN for i in range(2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--tsv", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = Path(a.run)
    n = pickle.load(open(d / "vtree.pkl", "rb"))["n"]
    wn = np.load(d / "wnodes.npy")
    rows = {int(r["node"]): r for r in csv.DictReader(open(a.tsv), delimiter="\t")}
    merges = wn[wn >= n]
    # only candidates whose batch's members are here (a few batches will do: wmembers_*_<b>.pkl)
    have = {int(f.stem.split("_")[2]) for f in d.glob("wmembers_*_*.pkl")}
    merges = merges[np.isin(np.flatnonzero(wn >= n) % 200, list(have))]
    acc = np.array([x for x in merges if x in rows and rows[x]["accepted"] == "True"])
    fail = np.array([x for x in merges if x not in rows])  # a failed merge leaves no row
    rng = np.random.default_rng(1)
    pick = {"accepted": rng.choice(acc, min(a.n, len(acc)), replace=False),
            "failed": rng.choice(fail, min(a.n, len(fail)), replace=False)}
    nodes = [int(x) for v in pick.values() for x in v]
    load(a.run, nodes)  # a merge's windows hold its children's
    t = pickle.load(open(d / "vtree.pkl", "rb"))
    for x in nodes:  # the children's leaves
        for k in (int(t["ann"]["left"][x - n]), int(t["ann"]["right"][x - n])):
            G["leaves"][k] = wr.leaves_of(k, n, t["ann"])
    with ProcessPoolExecutor(a.procs, mp_context=mp.get_context("fork")) as ex:
        res = list(ex.map(compare, nodes, chunksize=2))
    cls = {int(x): k for k, v in pick.items() for x in v}
    res = [dict(r, cls=cls[r["node"]]) for r in res if r]
    keys = list(res[0])
    with open(a.out, "w") as f:
        f.write("\t".join(keys) + "\n")
        f.writelines("\t".join(str(r[k]) for k in keys) + "\n" for r in res)
    for c in pick:
        s = [r for r in res if r["cls"] == c]
        mg, ch = np.array([r["merge"] for r in s]), np.array([r["children"] for r in s])
        nk = np.array([r["n_children_ok"] for r in s])
        print(f"{c} merges ({len(s)}): merge recall p50 {np.median(mg):.2f}; accepted children's recall on the merge's "
              f"held-out p50 {np.median(ch):.2f}; children better by >= 0.1 {np.mean(ch >= mg + 0.1):.3f}, merge better "
              f"by >= 0.1 {np.mean(mg >= ch + 0.1):.3f}; children accepted 0/1/2 {np.bincount(nk, minlength=3) / len(s)}")


if __name__ == "__main__":
    main()
