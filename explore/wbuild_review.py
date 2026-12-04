"""WBUILD rerun on chosen candidates, from a rung's WBUILD inputs (docs/weefams-review.md, R1).

  python explore/wbuild_review.py large --run DIR --tsv weefams.tsv [--n 150]   # why large single windows fail
  python explore/wbuild_review.py small --run DIR --tsv weefams.tsv [--n 1000 --min 5]  # never-built candidates, LOO test
  python explore/wbuild_review.py calib --run DIR --tsv weefams.tsv [--n 400]   # LOO on 8 members vs the full test

DIR holds vtree.pkl, wnodes.npy, wsample.npz and one run's wmembers_<shard>_<batch>.pkl (symlinks will do); --tsv is
that run's weefams.tsv (which candidates were built, accepted). Members, split, build, cut and fragments as WBUILD.
"""
import argparse
import multiprocessing as mp
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase4"))
import weefams as wf  # noqa: E402

PAD = 25  # WBUILD's fragment region pad (segtree.W // 2)
G = {}


def load(run, nodes):
    """occurrences, sequences and thresholds of these candidate nodes, as WBUILD loads its batch."""
    d = Path(run)
    t = pickle.load(open(d / "vtree.pkl", "rb"))
    n, ann = t["n"], t["ann"]
    wn = np.load(d / "wnodes.npy")
    pos = {int(x): i for i, x in enumerate(wn)}
    leaves = {x: leaves_of(x, n, ann) for x in nodes}
    need = {w for ls in leaves.values() for w in ls}
    batches = sorted({pos[x] % 200 for x in nodes})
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
             by_w=np.searchsorted(occ[:, 0], np.arange(n + 1)))


def leaves_of(x, n, ann):
    out, st = [], [x]
    while st:
        y = st.pop()
        if y < n:
            out.append(y)
        else:
            st += [int(ann["left"][y - n]), int(ann["right"][y - n])]
    return out


def members(x):
    """WBUILD's members of node x: bottom-k below the windows' smallest threshold, grouped per protein."""
    wins = G["leaves"][x]
    rows = np.concatenate([G["occ"][G["by_w"][w]:G["by_w"][w + 1]] for w in wins])
    hs = wf.h53(rows[:, 1]).astype(np.float64)
    tau = G["thresh"][wins].min()
    rows, hs = rows[hs <= tau], hs[hs <= tau]
    u = np.unique(hs)
    if len(u):
        rows = rows[hs <= u[min(len(u), wf.K_MEMBERS) - 1]]
    mem = wf.group_members(rows)
    mem.sort(key=lambda m: float(wf.h53(m[0])))  # hash order: a prefix is a uniform subsample
    return mem


def region(m, pad):
    s0, sq = G["seq"][m[0]][:2]
    a0 = max(m[1] - pad, s0)
    return sq[a0 - s0:m[2] + pad - s0 + 1], m[1] - a0 + 1, m[2] - a0 + 1


def build(tr):
    hmm = wf.build_trim([region(m, wf.CONTEXT)[0] for m in tr], by="re", width=wf.WIDTH, ere=wf.ERE)
    e = hmm.evalue_parameters
    return hmm, wf.e_cut(e.f_lambda, e.f_tau)


def frag(ms):
    return wf.read_fragments([region(m, PAD) for m in ms])


def entropy(s):
    c = np.bincount(np.frombuffer(s.encode(), np.uint8), minlength=128)[np.frombuffer(wf.AA.encode(), np.uint8)]
    p = c[c > 0] / c.sum()
    return float(-(p * np.log2(p)).sum())


def kmedoids(dist, k, iters=20):
    """k-medoids (alternating) on a distance matrix; deterministic start: the k farthest-first points."""
    med = [int(np.argmin(dist.sum(1)))]
    while len(med) < k:
        med.append(int(np.argmax(dist[:, med].min(1))))
    for _ in range(iters):
        lab = np.argmin(dist[:, med], 1)
        new = [int(np.flatnonzero(lab == j)[np.argmin(dist[np.ix_(lab == j, lab == j)].sum(1))]) for j in range(k)]
        if new == med:
            break
        med = new
    return np.argmin(dist[:, med], 1)


def identity(tr):
    """Pairwise distance (1 - identity over columns both occupy) from FAMSA's alignment of the training regions."""
    import pyfamsa
    from boundaries import aligner
    msa = aligner().align([pyfamsa.Sequence(f"s{i}".encode(), region(m, wf.CONTEXT)[0].encode())
                           for i, m in enumerate(tr)])
    a = np.array([np.frombuffer(s.sequence, np.uint8) for s in msa])
    occ = a != ord("-")
    both = occ[:, None, :] & occ[None, :, :]
    same = (a[:, None, :] == a[None, :, :]) & both
    return 1 - same.sum(2) / np.maximum(both.sum(2), 1)


def large(x):
    mem = members(x)
    tr = [m for m in mem if wf.is_train(m[0])][:300]
    te = [m for m in mem if not wf.is_train(m[0])][:300]
    hmm, cut = build(tr)
    sf = wf.region_scores(hmm, frag(te))
    full = wf.region_scores(hmm, [region(m, PAD) for m in te])
    strn = wf.region_scores(hmm, frag(tr))
    out = dict(node=x, train=len(tr), test=len(te), M=hmm.M, cut=cut, rec=float((sf >= cut).mean()),
               rec_full=float((full >= cut).mean()), rec_train=float((strn >= cut).mean()),
               span=float(np.median([m[2] - m[1] + 1 for m in te])),
               plen=float(np.median([G["seq"][m[0]][2] for m in te])),
               lowc=float(np.mean([entropy(region(m, 0)[0]) < 3.3 for m in te])))
    dist = identity(tr)
    out["ident"] = float(1 - np.median(dist[np.triu_indices(len(tr), 1)]))
    for k in (2, 4, 8):
        lab = kmedoids(dist, k)
        best = np.zeros(len(te), bool)
        ng = 0
        for j in range(k):
            g = [m for m, l in zip(tr, lab) if l == j]
            if len(g) < wf.MIN_TRAIN:
                continue
            h, c = build(g)
            best |= wf.region_scores(h, frag(te)) >= c
            ng += 1
        out[f"rec_k{k}"], out[f"groups_k{k}"] = float(best.mean()), ng
    return out


def loo(mem):
    """Leave-one-out recall: each member's fragment against the weefam of the others (at its own cut)."""
    hit, ms = [], []
    for i, m in enumerate(mem):
        hmm, cut = build(mem[:i] + mem[i + 1:])
        hit.append(wf.region_scores(hmm, frag([m]))[0] >= cut)
        ms.append(hmm.M)
    return float(np.mean(hit)), float(np.median(ms))


def small(x):
    mem = members(x)
    r, M = loo(mem)
    return dict(node=x, members=len(mem), loo=r, M=M)


def calib(x, k=8):
    mem = members(x)[:k]  # the k lowest hashes: a uniform subsample, as a small cluster would give
    r, M = loo(mem)
    return dict(node=x, loo8=r, M8=M)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["large", "small", "calib"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--tsv", required=True)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--min", type=int, default=5, help="small: members a never-built candidate needs")
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import csv
    rows = list(csv.DictReader(open(a.tsv), delimiter="\t"))
    wn = set(np.load(Path(a.run) / "wnodes.npy").tolist())
    rows = [r for r in rows if int(r["node"]) in wn and r["windows"] == "1"]
    acc = {int(r["node"]): r for r in rows}
    rng = np.random.default_rng(1)
    if a.what == "large":
        pick = [r for r in rows if int(r["test"]) > 99]
    elif a.what == "small":
        pick = [r for r in rows if r["M"] == "0" and int(r["train"]) + int(r["test"]) >= a.min]
    else:
        pick = [r for r in rows if r["M"] != "0" and 10 <= int(r["test"]) <= 99]
    if a.n and len(pick) > a.n:
        pick = [pick[i] for i in sorted(rng.choice(len(pick), a.n, replace=False))]
    nodes = [int(r["node"]) for r in pick]
    load(a.run, nodes)
    fn = {"large": large, "small": small, "calib": calib}[a.what]
    with ProcessPoolExecutor(a.procs, mp_context=mp.get_context("fork")) as ex:
        res = list(ex.map(fn, nodes, chunksize=4))
    with open(a.out, "w") as f:
        keys = list(res[0]) + ["prod_recall", "prod_accepted", "members_est"]
        f.write("\t".join(keys) + "\n")
        for r in res:
            p = acc[r["node"]]
            r.update(prod_recall=p["recall"], prod_accepted=p["accepted"], members_est=p["members_est"])
            f.write("\t".join(str(r[k]) for k in keys) + "\n")
    print(f"{a.what}: {len(res)} candidates -> {a.out}")


if __name__ == "__main__":
    main()
