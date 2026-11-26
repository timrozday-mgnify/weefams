"""Phase 4: can the segment tree's similarities be computed without all-vs-all comparisons?

Usage: uv run python phase4/segscale.py hits    # all significant hits, data/phase4/segments_all.pkl
       uv run python phase4/segscale.py test
       uv run python phase4/segscale.py rust    # segjoin (Rust) trees against the dense numpy tree

segtree.py builds a dense n_seg x n_seg matrix (fine for 10^4 windows, impossible for 10^7).
The similarity is a Jaccard of protein sets, so it never needs all pairs: an inverted index
(protein -> windows) touches only pairs that share a protein, at sum_p n_p^2 cost. To bound
that, sample proteins. The sample must be *coordinated*: the same proteins for every window
(keep a protein if hash(protein) < r, a MinHash-style threshold sketch; or a bottom-k sketch per
window), so that shared counts survive sampling. Independent samples per model (segtree.py's
random 1,000) lose most shared proteins.

test: windows and occurrences from all hits (<= CAP per model) as the reference, then
- independent: a random 1,000 hits per model (segtree.py);
- coordinated r: proteins with hash < r, r matched to the independent sample's size and 1/4 of it;
- bottom-k: per window, the K proteins with the smallest hashes, Jaccard estimated from sketches.
For each: sparse join time and pairs, Spearman of J with the reference on the reference's
pairs, protein-rule junction AUC (windows two apart, segtree.py), and nearest-neighbour family
precision (a domain window's most similar window in another model has its family).
"""

import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyhmmer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phase4"))
import segtree as st  # noqa: E402
from boundaries import ALPH, OUT, proteins  # noqa: E402
from context import Z, domain_sets  # noqa: E402

CAP, K = 20_000, 200
ALL = OUT / "segments_all.pkl"


def hits(_):
    info = pickle.load(open(OUT / "info.pkl", "rb"))
    has, pair_prots = domain_sets()
    rng = np.random.default_rng(0)  # same protein set as segtree.py
    fams = {f for m in info for f in (m["family"] if m["kind"] == "split" else [m["family"]])}
    wanted = set()
    for f in sorted(fams):
        ps = sorted(has[f])
        wanted.update(rng.choice(ps, min(st.PER_FAM, len(ps)), replace=False))
    for m in info:
        if m["kind"] == "split":
            wanted.update(pair_prots[m["family"]])
    seqs = proteins(wanted)
    names = sorted(seqs)
    pid = {p: i for i, p in enumerate(names)}
    block = pyhmmer.easel.DigitalSequenceBlock(ALPH, [
        pyhmmer.easel.TextSequence(name=p.encode(), sequence=seqs[p]).digitize(ALPH) for p in names])
    with pyhmmer.plan7.HMMFile(OUT / "models.hmm") as f:
        hmms = list(f)
    segs, occ, base_of = [], [], []
    for hmm, th in zip(hmms, pyhmmer.hmmsearch(hmms, block, cpus=8, E=st.E, domE=st.E, Z=Z, domZ=Z)):
        name = hmm.name.decode() if isinstance(hmm.name, bytes) else hmm.name
        win = st.windows(hmm.M)
        base = len(segs)
        segs += [(name, a, b) for a, b in win]
        th = [h for h in th if h.best_domain.i_evalue <= st.E]
        for k in sorted(rng.choice(len(th), min(CAP, len(th)), replace=False)) if th else []:
            d = th[k].best_domain
            r = st.residue_at_columns(d, hmm.M)
            p = pid[th[k].name.decode() if isinstance(th[k].name, bytes) else th[k].name]
            js = [j for j, (a, b) in enumerate(win)
                  if min(b, d.alignment.hmm_to) - max(a, d.alignment.hmm_from) + 1 >= st.COVER * st.W
                  and (r[a:b + 1] > 0).any()]
            if js:  # numpy rows, not tuples: tens of millions of occurrences
                occ.append(np.array([(base + j, p, k) for j in js], np.int32))
        base_of.append((base, len(win), len(th)))
    occ = np.concatenate(occ)  # seg, protein, hit rank in the model's (sampled) list
    pickle.dump({"segs": segs, "occ": occ, "models": base_of}, open(ALL, "wb"))
    print(f"{len(names):,} proteins, {len(segs):,} windows, {len(occ):,} occurrences; hits per model "
          f"median {np.median([x[2] for x in base_of]):.0f}, max {max(x[2] for x in base_of):,}")


def sparse_join(seg, prot, n_seg):
    """Shared-protein counts for every pair of windows that share one: {a * n + b: count}, a < b.
    Inverted index by protein; cost sum_p n_p^2."""
    o = np.lexsort((seg, prot))
    seg, prot = seg[o], prot[o]
    starts = np.r_[0, np.flatnonzero(np.diff(prot)) + 1, len(prot)]
    sizes = np.diff(starts)
    keys = []
    for n in np.unique(sizes[sizes > 1]):
        g = starts[:-1][sizes == n]
        i, j = np.triu_indices(n, 1)
        step = max(1, 4_000_000 // len(i))
        for c in range(0, len(g), step):
            gg = g[c:c + step][:, None]
            a, b = seg[gg + i].ravel().astype(np.int64), seg[gg + j].ravel().astype(np.int64)
            keys.append(np.minimum(a, b) * n_seg + np.maximum(a, b))
    k, cnt = np.unique(np.concatenate(keys), return_counts=True) if keys else (np.zeros(0, np.int64),) * 2
    return k, cnt, int((sizes.astype(np.int64) ** 2).sum() // 2)


def jaccard(k, cnt, size, n):
    a, b = k // n, k % n
    return a, b, cnt / np.maximum(size[a] + size[b] - cnt, 1)


def phash(p):
    return (p.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(11)


def evaluate(name, a, b, J, n, lab, model, ref, dt, work):
    S = dict(zip(a * n + b, J))
    # junction AUC, windows two apart
    P, Kd = [], []
    for i in range(n - 2):
        if lab[i] is not None and lab[i + 2] is not None and model[i] == model[i + 2]:
            P.append(i * n + i + 2)
            Kd.append(lab[i] != lab[i + 2] and "flank" not in lab[i] + lab[i + 2])
    s = 1 - np.array([S.get(x, 0.0) for x in P])
    Kd = np.array(Kd)
    auc = (s[Kd][:, None] > s[~Kd][None]).mean() + 0.5 * (s[Kd][:, None] == s[~Kd][None]).mean()
    # nearest neighbour in another model
    best = defaultdict(lambda: (-1.0, None))
    for x, y, j in zip(a, b, J):
        if model[x] != model[y]:
            if j > best[x][0]:
                best[x] = (j, y)
            if j > best[y][0]:
                best[y] = (j, x)
    nn = [lab[best[i][1]] == lab[i] for i in range(n)
          if lab[i] is not None and "flank" not in lab[i] and best[i][1] is not None and lab[best[i][1]] is not None]
    rho = np.nan
    if ref is not None:
        rk, rj = ref
        v = np.array([S.get(x, 0.0) for x in rk])
        r = lambda x: np.argsort(np.argsort(x))  # noqa: E731
        rho = np.corrcoef(r(v), r(rj))[0, 1]
    print(f"{name:26} {work:>13,} {len(a):>11,} {dt:7.1f}s  rho {rho:5.2f}  junction AUC {auc:.3f}  "
          f"NN family {np.mean(nn):.3f} (n {len(nn):,})", flush=True)


def test(_):
    info = pickle.load(open(OUT / "info.pkl", "rb"))
    d = pickle.load(open(ALL, "rb"))
    segs, occ = d["segs"], d["occ"]
    n = len(segs)
    lab, model = st.labels(segs, info), [s[0] for s in segs]
    seg, prot = occ[:, 0], occ[:, 1]
    print(f"{n:,} windows, {len(occ):,} occurrences on {len(np.unique(prot)):,} proteins")
    print(f"{'variant':26} {'pair work':>13} {'pairs':>11} {'time':>8}")
    rng = np.random.default_rng(1)
    variants = {"all hits (reference)": np.ones(len(occ), bool)}
    # independent: a random 1,000 of each model's hits (hit rank k < 1000 of a shuffled list)
    keep = np.zeros(len(occ), bool)
    for base, nw, nh in d["models"]:
        m = (seg >= base) & (seg < base + nw)
        chosen = rng.choice(nh, min(1000, nh), replace=False) if nh else []
        keep[m] = np.isin(occ[m, 2], chosen)
    variants["independent 1,000 / model"] = keep
    frac = keep.mean()
    print(f"independent sample keeps {frac:.3f} of occurrences")
    h = phash(prot.astype(np.int64))
    hmax = float(2 ** 53)
    for f in (frac, frac / 4, frac / 16, frac / 64):
        variants[f"coordinated {f:.3f} of proteins"] = h < f * hmax
    # bottom-k: each window's K smallest protein hashes
    o = np.lexsort((h, seg))
    first = np.r_[0, np.flatnonzero(np.diff(seg[o])) + 1]
    rank = np.arange(len(o)) - np.repeat(first, np.diff(np.r_[first, len(o)]))
    bk = np.zeros(len(occ), bool)
    bk[o[rank < K]] = True
    variants[f"bottom-{K} sketch"] = bk
    ref = None
    for name, m in variants.items():
        t0 = time.time()
        k, cnt, work = sparse_join(seg[m], prot[m], n)
        size = np.bincount(seg[m], minlength=n).astype(float)
        a, b, J = jaccard(k, cnt, size, n)
        if name.startswith("bottom"):
            # sketch estimate: shared among the K smallest of the union ~ J; approximated by
            # shared / (K-capped union size), exact when both windows have < K proteins
            J = cnt / np.maximum(np.minimum(size[a] + size[b] - cnt, K), 1)
        dt = time.time() - t0
        if ref is None:
            sel = J >= 0.05
            ref = (k[sel], J[sel])
        evaluate(name, a, b, J, n, lab, model, ref if name != "all hits (reference)" else None, dt, work)


def rust(_):
    """Trees from segjoin (sampled join + sparse average linkage) against segtree.py's dense numpy
    tree on all hits (protein rule): time, merge heights, and the tree metrics."""
    sys.path.insert(0, str(ROOT / "segjoin"))
    import segjoin  # noqa: PLC0415

    info = pickle.load(open(OUT / "info.pkl", "rb"))
    d = pickle.load(open(ALL, "rb"))
    segs, occ = d["segs"], d["occ"]
    n = len(segs)
    lab, model = st.labels(segs, info), [s[0] for s in segs]
    t0 = time.time()
    C = st.shared_counts(np.c_[occ[:, :2], np.zeros((len(occ), 2), np.int32)], n, False)
    size = np.bincount(occ[:, 0], minlength=n).astype(np.float32)
    J = C / np.maximum(size[:, None] + size[None] - C, 1)
    del C
    trees = {"numpy dense, all hits": (st.linkage((1 - J).astype(np.float32), "average"), time.time() - t0, None)}
    for frac, floor in ((1.0, 0.0), (1.0, 0.05), (0.05, 0.05), (0.012, 0.05)):
        t0 = time.time()
        m, stats = segjoin.tree(occ[:, 0], occ[:, 1], n, frac=frac, floor=floor)
        trees[f"rust frac {frac} floor {floor}"] = ([(int(a), int(b), h) for a, b, h in m], time.time() - t0, stats)
    ref = trees["numpy dense, all hits"][0]
    cut = 0.7
    print(f"{'tree':28} {'time':>7} {'edges':>10}  {'coph. rho':>9}  {'junction AUC':>12}  "
          f"at similarity {1 - cut:.1f}: {'prec':>4} {'rec':>4} {'A|B apart':>9} {'whole':>5} {'flank':>5} {'joined':>6}")
    grid = np.linspace(0, 1, 101)

    def heights(Lk, P):
        h = np.ones(len(P))
        for t in grid[::-1]:
            cl = np.array(st.fcluster(Lk, n, t))
            h[cl[P[:, 0]] == cl[P[:, 1]]] = t
        return h
    rng = np.random.default_rng(0)
    P = rng.integers(0, n, (20000, 2))
    href = heights(ref, P)
    rk = lambda x: np.argsort(np.argsort(x))  # noqa: E731
    for name, (Lk, dt, stats) in trees.items():
        ja = st.junction_auc(Lk, J, lab, model, n)[1]
        cl = st.fcluster(Lk, n, cut)
        p, r = st.pair_scores(cl, lab, model)
        tg = st.targeted(cl, lab, segs, info)
        rho = np.corrcoef(rk(heights(Lk, P)), rk(href))[0, 1]
        print(f"{name:28} {dt:6.1f}s {stats['edges'] if stats else n * (n - 1) // 2:>10,}  {rho:9.3f}  {ja:12.3f}  "
              f"{'':16}{p:4.2f} {r:4.2f} {tg[0]:9.2f} {tg[1]:5.2f} {tg[2]:5.2f} {tg[3]:6.2f}", flush=True)


if __name__ == "__main__":
    {"hits": hits, "test": test, "rust": rust}[sys.argv[1]](None)
