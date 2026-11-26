"""Chaining weefams: neighbouring weefams merged into chains, a greedy merge tree (post-processing).

Usage: python phase4/chaining.py --dir D [--stop 0.9]
  in:  D/weefams.chain.npz (stages.py wcollect)
  out: D/weefams.chaintree.npz (the whole tree), D/weefams.chains.tsv (chains at --stop)

Method (docs/phase4.md, "Chaining weefams"; evaluation against Pfam in explore/chain.py):
- candidate pair (A, B): training-member cores of A and B on one protein, B starting >= MIN_SHIFT
  residues after A and at most GAP after A's end (pairs at one place, shift < MIN_SHIFT, are
  near-duplicates, kept apart);
- offset: the median of B's start - A's start over shared proteins; a protein agrees within TOL;
- score: min(c(A->B), c(B->A)), within the samples' common hash range (both are bottom-k of one
  hash): c(A->B) = agreeing shared proteins / A's members long enough to hold B at that offset;
- greedy tree: pairs in decreasing score, union-find with each weefam's position in its chain's
  frame; height = 1 - score.
Memory: about 100 bytes per training row (the file's int32 columns, widened, and their sorts)
plus 8 bytes per pair instance (two int32 row indices); about 50-60 GB for 3e8 training rows.

Self-check: python phase4/chaining.py --selftest
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import weefams as wf  # noqa: E402

GAP, MIN_SHIFT, TOL, MIN_SHARED = 30, 10, 5, 5
STOP = 0.9  # chains for profile reduction: units that nearly always occur together


def groups(key):
    """Start indices of runs of equal values in a sorted key array (with the end)."""
    return np.r_[0, np.flatnonzero(np.diff(key)) + 1, len(key)]


def edges(z, plen=None):
    """Candidate pairs: rows (A, B, offset, agreeing shared proteins, agreeing share, c(A->B), c(B->A),
    A's core length, B's core length); near-duplicate pairs; the training rows (W, P, L0, L1) used.
    plen: protein lengths by id (default: the chain file's plen column)."""
    tr = (z["train"] == 1) & (z["core_lo"] > 0)
    W, P, L0, L1 = (z[k][tr].astype(np.int64) for k in ("wee", "protein", "core_lo", "core_hi"))
    PL = z["plen"][tr].astype(np.int64) if plen is None else np.asarray(plen)[P]
    o = np.lexsort((L0, P))
    W, P, L0, L1, PL = W[o], P[o], L0[o], L1[o], PL[o]
    h = wf.h53(P).astype(np.float64)
    # each weefam's hash ceiling: the largest sampled hash if its sample is full, else everything
    ow = np.argsort(z["wee"], kind="stable")
    wall, hall = z["wee"][ow], wf.h53(z["protein"][ow]).astype(np.float64)
    g = groups(wall)
    ids = wall[g[:-1]]
    hmax = np.maximum.reduceat(hall, g[:-1]) if len(ids) else np.zeros(0)
    ceil = dict(zip(ids.tolist(), np.where(np.diff(g) >= wf.K_MEMBERS, hmax, 2.0 ** 53).tolist()))
    # training rows by weefam, and each weefam's median core length
    rw = np.argsort(W, kind="stable")
    gw = groups(W[rw])
    span = {int(W[rw[a]]): rw[a:b] for a, b in zip(gw[:-1], gw[1:])}
    clen = {w: float(np.median(L1[r] - L0[r] + 1)) for w, r in span.items()}
    # pair instances: rows are sorted by protein then start, so the k-th next row is a candidate
    # only while it is on the same protein and starts within GAP of this core's end
    ia, ib = [], []
    for k in range(1, len(P)):
        m = (P[k:] == P[:-k]) & (L0[k:] <= L1[:-k] + GAP)
        if not m.any():
            break
        i = np.flatnonzero(m).astype(np.int32)
        ia.append(i)
        ib.append(i + np.int32(k))
    ia = np.concatenate(ia) if ia else np.zeros(0, np.int64)
    ib = np.concatenate(ib) if ib else np.zeros(0, np.int64)
    same = (L0[ib] - L0[ia]) < MIN_SHIFT
    dup = np.unique(np.c_[np.minimum(W[ia[same]], W[ib[same]]), np.maximum(W[ia[same]], W[ib[same]])], axis=0)
    ia, ib = ia[~same], ib[~same]
    key = W[ia] * (int(W.max()) + 1 if len(W) else 1) + W[ib]
    o = np.argsort(key, kind="stable")
    ia, ib, key = ia[o], ib[o], key[o]
    gs = groups(key)
    out = []
    for s, e in zip(gs[:-1], gs[1:]):
        if e - s < MIN_SHARED:
            continue
        A, B = int(W[ia[s]]), int(W[ib[s]])
        tau = min(ceil[A], ceil[B])
        ok = h[ia[s:e]] <= tau
        d = (L0[ib[s:e]] - L0[ia[s:e]])[ok]
        if len(d) < MIN_SHARED:
            continue
        dm = float(np.median(d))
        agree = np.abs(d - dm) <= TOL
        k = len(np.unique(P[ia[s:e]][ok][agree]))
        ra, rb = span[A], span[B]
        ra, rb = ra[h[ra] <= tau], rb[h[rb] <= tau]
        lenA, lenB = clen[A], clen[B]
        eligA = ((L0[ra] + dm) >= 1) & ((L0[ra] + dm + lenB - 1) <= PL[ra])  # room for B
        eligB = ((L0[rb] - dm) >= 1) & ((L0[rb] - dm + lenA - 1) <= PL[rb])  # room for A
        out.append((A, B, dm, k, agree.mean(), min(k / max(eligA.sum(), 1), 1.0), min(k / max(eligB.sum(), 1), 1.0),
                    lenA, lenB))
    return np.array(out, np.float64).reshape(-1, 9), dup, (W, P, L0, L1)


def greedy(E, leaves):
    """Kruskal on min containment; union-find with positions. Returns merges (score, edge index,
    left node, right node, new node, size, shift of the absorbed chain), edges inside chains, those
    off the frame by > 2 TOL, scores, edge order, and final positions (leaf i = node i)."""
    score = np.minimum(E[:, 5], E[:, 6])
    o = np.argsort(-score, kind="stable")
    parent, pos, members, node = {}, {}, {}, {}
    for i, w in enumerate(leaves):
        w = int(w)
        parent[w], pos[w], members[w], node[w] = w, 0.0, [w], i
    nid = len(leaves)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    merges, inconsistent, inside = [], 0, 0
    for i in o:
        A, B, dm = int(E[i, 0]), int(E[i, 1]), E[i, 2]
        ra, rb = find(A), find(B)
        if ra == rb:
            inside += 1
            inconsistent += abs((pos[B] - pos[A]) - dm) > 2 * TOL
            continue
        shift = pos[A] + dm - pos[B]  # move B's chain into A's frame
        if len(members[ra]) < len(members[rb]):  # move the smaller chain
            ra, rb, shift = rb, ra, -shift
        for w in members[rb]:
            pos[w] += shift
        parent[rb] = ra
        members[ra] += members.pop(rb)
        merges.append((score[i], i, node[ra], node[rb], nid, len(members[ra]), shift))
        node[ra] = nid
        nid += 1
    return np.array(merges, np.float64).reshape(-1, 7), inside, inconsistent, score, o, pos


def chains_at(leaves, left, right, height, stop):
    """Chain index per leaf, joining merges with score (1 - height) >= stop."""
    n = len(leaves)
    parent = np.arange(n + len(left))
    for k, (a, b, hh) in enumerate(zip(left, right, height)):
        if 1 - hh >= stop:
            parent[a] = parent[b] = n + k

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x
    roots = np.array([find(i) for i in range(n)])
    _, cid = np.unique(roots, return_inverse=True)
    return cid


def run(d, stop):
    z = np.load(d / "weefams.chain.npz")
    E, dup, _ = edges(z)
    leaves = np.unique(z["wee"])
    merges, inside, incons, score, o, pos = greedy(E, leaves)
    mi = merges[:, 1].astype(int)
    tree = dict(leaves=leaves, left=merges[:, 2].astype(np.int64), right=merges[:, 3].astype(np.int64),
                height=1 - merges[:, 0], size=merges[:, 5].astype(np.int64), shift=merges[:, 6],
                edge_A=E[mi, 0].astype(np.int64), edge_B=E[mi, 1].astype(np.int64), edge_offset=E[mi, 2],
                position=np.array([pos[int(w)] for w in leaves]), pairs=E, duplicates=dup)
    np.savez_compressed(d / "weefams.chaintree.npz", **tree)
    cid = chains_at(leaves, tree["left"], tree["right"], tree["height"], stop)
    p = tree["position"]
    start = np.full(cid.max() + 1 if len(cid) else 0, np.inf)
    np.minimum.at(start, cid, p)
    size = np.bincount(cid)
    o = np.lexsort((p, cid))
    with open(d / "weefams.chains.tsv", "w") as f:
        f.write("chain\tweefam\tposition\tweefams_in_chain\n")
        for i in o:
            f.write(f"{cid[i]}\twee{leaves[i]}\t{p[i] - start[cid[i]]:.0f}\t{size[cid[i]]}\n")
    print(f"chaining: {len(leaves):,} weefams, {len(E):,} candidate pairs, {len(dup):,} near-duplicates; "
          f"{len(merges):,} merges ({incons:,} of {inside:,} pairs inside chains off the frame by > {2 * TOL}); "
          f"at stop {stop}: {len(size):,} chains, {(size > 1).sum():,} with >= 2 weefams, largest {size.max() if len(size) else 0}")


def _selftest():
    # two proteins carrying weefams 1 then 2 (offset 40), one fragment holding only 1, one carrying 3 alone
    rows = []
    for p in range(1, 41):
        rows.append((1, p, 1, 100, 11, 110, 1, np.nan, 300))
        rows.append((2, p, 1, 100, 51, 150, 1, np.nan, 300))
    for p in range(41, 51):
        rows.append((1, p, 1, 100, 11, 110, 1, np.nan, 115))  # too short to hold 2: not counted against
    for p in range(51, 61):
        rows.append((3, p, 1, 100, 11, 110, 1, np.nan, 300))
    a = np.array(rows, np.float64)
    cols = ("wee", "protein", "lo", "hi", "core_lo", "core_hi", "train", "score", "plen")
    z = {k: a[:, i].astype(np.float32 if k == "score" else np.int64) for i, k in enumerate(cols)}
    E, dup, _ = edges(z)
    assert len(E) == 1 and E[0, 0] == 1 and E[0, 1] == 2 and E[0, 2] == 40 and E[0, 5] == 1.0 and E[0, 6] == 1.0, E
    merges, *_, pos = greedy(E, np.array([1, 2, 3]))
    assert len(merges) == 1 and pos[2] - pos[1] == 40
    cid = chains_at(np.array([1, 2, 3]), merges[:, 2].astype(int), merges[:, 3].astype(int), 1 - merges[:, 0], 0.9)
    assert cid[0] == cid[1] != cid[2], cid
    print("ok: 1 pair, offset 40, containment 1.0 both ways (fragments not counted), 2 chains")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir")
    ap.add_argument("--stop", type=float, default=STOP)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    _selftest() if a.selftest else run(Path(a.dir), a.stop)
