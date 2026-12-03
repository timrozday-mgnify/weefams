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
Memory: about 100 bytes per training row (the file's int32 columns, widened, and their sorts), plus about
150 bytes per pair instance of one part (edges' part, 2^26: ~10 GB); about 50-60 GB for 3e8 training rows.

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
    return np.r_[0, np.flatnonzero(np.diff(key)) + 1, len(key)] if len(key) else np.zeros(1, np.int64)


def seg_median(x, g):
    """np.median of each segment [g[i], g[i+1]) of x, x sorted within segments (segments non-empty)."""
    n = np.diff(g)
    return (x[g[:-1] + (n - 1) // 2] + x[g[:-1] + n // 2]) / 2.0


def edges(z, plen=None, chunk=1 << 24, part=1 << 26):
    """Candidate pairs: rows (A, B, offset, agreeing shared proteins, agreeing share, c(A->B), c(B->A),
    A's core length, B's core length); near-duplicate pairs; the training rows (W, P, L0, L1) used.
    plen: protein lengths by id (default: the chain file's plen column). Vectorised over pairs (chunk:
    member rows expanded at a time for the containment counts; part: pair instances worked at a time)."""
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
    ids = wall[g[:-1]].astype(np.int64)
    hmax = np.maximum.reduceat(hall, g[:-1]) if len(ids) else np.zeros(0)
    ceil = np.where(np.diff(g) >= wf.K_MEMBERS, hmax, 2.0 ** 53)
    wi = np.searchsorted(ids, W)  # each training row's weefam, as an index into ids
    # each weefam's median core length (its training rows)
    clen = np.full(len(ids), np.nan)
    if len(W):
        cl = L1 - L0 + 1
        rl = np.lexsort((cl, wi))
        gl = groups(wi[rl])
        clen[wi[rl][gl[:-1]]] = seg_median(cl[rl].astype(np.float64), gl)
    # pair instances: rows are sorted by protein then start, so row i pairs with the next rows on its protein
    # that start within GAP of its core's end (a contiguous run: one searchsorted)
    big = int(max(L0.max(), L1.max())) + GAP + 1 if len(W) else 1
    key = P * big + L0
    c = np.maximum(np.searchsorted(key, P * big + L1 + GAP, side="right") - np.arange(len(P)) - 1, 0)
    del key
    wmax1 = int(W.max()) + 1 if len(W) else 1
    pmax1 = int(P.max()) + 1 if len(P) else 1
    # members long enough to hold the other weefam at the offset: each weefam's rows by hash, so the rows below
    # tau are a prefix of its run
    rh = np.lexsort((h, wi))
    uh = np.unique(h)
    ck = wi[rh] * (len(uh) + 1) + np.searchsorted(uh, h[rh])
    start = np.searchsorted(wi[rh], np.arange(len(ids)))

    def held(w, shift, other, tr_):
        """Per pair, rows of weefam w (below its tau, tr_) with room for a core of length other at shift."""
        cnt = np.searchsorted(ck, w * (len(uh) + 1) + tr_) - start[w]
        out = np.zeros(len(w), np.int64)
        cs = np.cumsum(cnt)
        lo = 0
        while lo < len(w):  # pairs in chunks of about `chunk` expanded rows
            hi = max(lo + 1, int(np.searchsorted(cs, (cs[lo - 1] if lo else 0) + chunk, side="right")))
            n = cnt[lo:hi]
            q = np.repeat(np.arange(lo, hi), n)
            r = rh[np.repeat(start[w[lo:hi]], n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)]
            e = ((L0[r] + shift[q]) >= 1) & ((L0[r] + shift[q] + other[q] - 1) <= PL[r])
            out[lo:hi] = np.bincount(q[e] - lo, minlength=hi - lo)
            lo = hi
        return out

    # a pair's instances all have A's row first, so the pairs are worked in parts by A's weefam, each part about
    # `part` instances: memory ~100 bytes a part's instance, not every instance at once (stacked weefams: 10^9+)
    cw = np.cumsum(np.bincount(wi, weights=c, minlength=len(ids)))
    cuts = np.unique(np.r_[0, np.searchsorted(cw, np.arange(part, cw[-1] if len(cw) else 0, part), side="right"),
                           len(ids)])
    Es, dks = [np.zeros((0, 9))], [np.zeros(0, np.int64)]
    for wa, wb in zip(cuts[:-1], cuts[1:]):
        r = np.flatnonzero((wi >= wa) & (wi < wb))
        cr = c[r]
        it = np.int32 if len(P) < 2 ** 31 else np.int64
        ia = np.repeat(r.astype(it), cr)
        ib = ia + (np.arange(len(ia), dtype=np.int64) - np.repeat(np.cumsum(cr) - cr, cr)).astype(it) + 1
        del r, cr
        same = (L0[ib] - L0[ia]) < MIN_SHIFT
        x, y = W[ia[same]], W[ib[same]]
        dks.append(np.unique(np.minimum(x, y) * wmax1 + np.maximum(x, y)))
        ia, ib = ia[~same], ib[~same]
        del same, x, y
        key = W[ia] * wmax1 + W[ib]
        o = np.argsort(key, kind="stable")
        ia, ib, key = ia[o], ib[o], key[o]
        gs = groups(key)
        del key, o
        ng = len(gs) - 1
        gid = np.repeat(np.arange(ng), np.diff(gs))
        ga, gb = wi[ia[gs[:-1]]], wi[ib[gs[:-1]]]  # each pair's weefams, as indices
        tau = np.minimum(ceil[ga], ceil[gb])
        ok = h[ia] <= tau[gid]
        nok = np.bincount(gid[ok], minlength=ng)
        sel = (np.diff(gs) >= MIN_SHARED) & (nok >= MIN_SHARED)
        m = ok & sel[gid]  # the instances that count
        gk, d, pk = gid[m], (L0[ib] - L0[ia])[m].astype(np.float64), P[ia][m]
        del ia, ib, gid, ok, m
        o = np.lexsort((d, gk))
        gk, d, pk = gk[o], d[o], pk[o]
        gg = groups(gk)
        sg = gk[gg[:-1]]  # the selected pairs, in pair order
        dm = np.zeros(ng)
        dm[sg] = seg_median(d, gg)
        agree = np.abs(d - dm[gk]) <= TOL
        share = np.bincount(gk[agree], minlength=ng)[sg] / nok[sg]
        k = np.bincount(np.unique(gk[agree] * pmax1 + pk[agree]) // pmax1, minlength=ng)[sg]
        del gk, d, pk, agree, o
        tr_ = np.searchsorted(uh, tau[sg], side="right")
        A, B = ga[sg], gb[sg]
        eA = held(A, dm[sg], clen[B], tr_)
        eB = held(B, -dm[sg], clen[A], tr_)
        Es.append(np.c_[ids[A], ids[B], dm[sg], k, share, np.minimum(k / np.maximum(eA, 1), 1.0),
                        np.minimum(k / np.maximum(eB, 1), 1.0), clen[A], clen[B]].astype(np.float64).reshape(-1, 9))
    E = np.concatenate(Es)
    dk = np.unique(np.concatenate(dks))
    dup = np.c_[dk // wmax1, dk % wmax1]
    return E.reshape(-1, 9), dup, (W, P, L0, L1)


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
