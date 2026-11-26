"""Vertical merging to completion, then horizontal: two trees instead of one balanced tree.

Usage: uv run python explore/vertical.py

Vertical = homology: windows of *different* profiles that cover the same residues (overlap >= VOV
of the shorter range) on shared proteins. Their Jaccard over such proteins drives an average-
linkage tree whose nodes are groups of homologous windows (column groups). No within-profile
edges, so neighbouring windows never merge vertically.
Horizontal = adjacency: at a vertical cut, groups whose occurrences sit next to each other on the
same proteins (consecutive along the protein, overlap < VOV, gap <= GAP). Similarity: proteins with
the pair adjacent / proteins of either group. Average linkage over groups gives the horizontal tree:
domain extents, then architectures.
Scored as explore/domainnodes.py: does a node hold >= 90% of a two-domain model's A windows and
<= 10% of its B windows (and the reverse); one-domain models: the domain without its flanks.
Baseline: the single combined tree (protein rule, average linkage): .55 / .37.
Efficiency: as vertical merges proceed, the horizontal graph is contracted; a merge touches only the
adjacency edges of the two merged groups. Counted against rebuilding the horizontal graph.
"""

import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phase4"))
sys.path.insert(0, str(ROOT / "explore"))
import segtree as st  # noqa: E402
from domainnodes import exists  # noqa: E402

VOV, GAP = 0.75, 20


def vertical_counts(occ, n, model_id):
    """Shared proteins per window pair: different profiles, residue overlap >= VOV of the shorter."""
    o = occ[np.lexsort((occ[:, 0], occ[:, 1]))]
    starts = np.r_[0, np.flatnonzero(np.diff(o[:, 1])) + 1, len(o)]
    C = np.zeros((n, n), np.float32)
    sizes = np.diff(starts)
    for k in np.unique(sizes):
        if k < 2:
            continue
        g = starts[:-1][sizes == k]
        i, j = np.triu_indices(k, 1)
        step = max(1, 2_000_000 // len(i))
        for c in range(0, len(g), step):
            gg = g[c:c + step][:, None]
            A, B = o[gg + i], o[gg + j]
            ov = np.minimum(A[..., 3], B[..., 3]) - np.maximum(A[..., 2], B[..., 2]) + 1
            short = np.minimum(A[..., 3] - A[..., 2], B[..., 3] - B[..., 2]) + 1
            keep = (ov >= VOV * short) & (model_id[A[..., 0]] != model_id[B[..., 0]])
            np.add.at(C, (A[..., 0][keep], B[..., 0][keep]), 1)
    return C + C.T


def flat(merges, n, t):
    return np.array(st.fcluster(merges, n, t))


def horizontal(occ, grp, ng):
    """Adjacency counts between groups: proteins where an occurrence of each lies next to the other
    (overlap < VOV of the shorter, gap <= GAP), all such pairs per protein; group protein sets."""
    o = occ[np.lexsort((occ[:, 0], occ[:, 1]))]
    starts = np.r_[0, np.flatnonzero(np.diff(o[:, 1])) + 1, len(o)]
    sizes = np.diff(starts)
    keys = []
    for k in np.unique(sizes):
        if k < 2:
            continue
        g = starts[:-1][sizes == k]
        i, j = np.triu_indices(k, 1)
        step = max(1, 2_000_000 // len(i))
        for c in range(0, len(g), step):
            gg = g[c:c + step][:, None]
            A, B = o[gg + i], o[gg + j]
            ov = np.minimum(A[..., 3], B[..., 3]) - np.maximum(A[..., 2], B[..., 2]) + 1
            short = np.minimum(A[..., 3] - A[..., 2], B[..., 3] - B[..., 2]) + 1
            ga, gb = grp[A[..., 0]], grp[B[..., 0]]
            keep = (ga != gb) & (ov < VOV * short) & (ov > -GAP)
            lo, hi = np.minimum(ga, gb)[keep], np.maximum(ga, gb)[keep]
            keys.append((lo.astype(np.int64) * ng + hi) * (int(o[:, 1].max()) + 1) + A[..., 1][keep])
    key = np.unique(np.concatenate(keys)) if keys else np.zeros(0, np.int64)  # one count per protein
    pk, cnt = np.unique(key // (int(o[:, 1].max()) + 1), return_counts=True)
    pairs = np.c_[pk // ng, pk % ng]
    gp = np.unique(np.c_[grp[occ[:, 0]], occ[:, 1]], axis=0)
    size = np.bincount(gp[:, 0], minlength=ng).astype(np.float32)
    return pairs, cnt, size


def main():
    info = pickle.load(open(st.OUT / "info.pkl", "rb"))
    d = pickle.load(open(st.SEG, "rb"))
    segs, occ = d["segs"], d["occ"]
    n = len(segs)
    lab, model = st.labels(segs, info), [s[0] for s in segs]
    mid = np.unique(model, return_inverse=True)[1]
    nsize = np.bincount(occ[:, 0], minlength=n).astype(np.float32)
    C = vertical_counts(occ, n, mid)
    J = C / np.maximum(nsize[:, None] + nsize[None] - C, 1)
    del C
    np.fill_diagonal(J, 1)
    print(f"{n:,} windows; vertical edges {int((J > 0).sum() - n) // 2:,}; windows with a vertical partner "
          f"{((J > 0).sum(1) > 1).mean():.2f}")
    V = st.linkage((1 - J).astype(np.float32), "average")
    del J
    print(f"{'vertical cut':>12} {'groups':>7} {'pair prec':>9} {'pair rec':>8} {'same-model A|B together':>23} "
          f"{'horiz. edges':>12} {'both domain nodes':>17} {'domain w/o flanks':>17}")
    for t in (0.5, 0.7, 0.8, 0.9, 0.95):
        grp = flat(V, n, t)
        _, grp = np.unique(grp, return_inverse=True)
        ng = grp.max() + 1
        p, r = st.pair_scores(grp, lab, model)
        # same-model windows of different domains merged vertically (should be ~0)
        bad = tot = 0
        for x in info:
            if x["kind"] == "split":
                ws = [i for i in range(n) if model[i] == x["name"] and lab[i] is not None]
                ga = {grp[i] for i in ws if lab[i] == x["family"][0]}
                gb = {grp[i] for i in ws if lab[i] == x["family"][1]}
                bad += bool(ga & gb)
                tot += 1
        pairs, cnt, size = horizontal(occ, grp, ng)
        Hs = np.zeros((ng, ng), np.float32)
        jh = cnt / np.maximum(size[pairs[:, 0]] + size[pairs[:, 1]] - cnt, 1)
        Hs[pairs[:, 0], pairs[:, 1]] = jh
        Hs[pairs[:, 1], pairs[:, 0]] = jh
        np.fill_diagonal(Hs, 1)
        H = st.linkage((1 - Hs).astype(np.float32), "average")
        del Hs
        # window-level merge list: vertical groups first (height -1), then horizontal merges on groups
        rep = {}
        merges = []
        for i in range(n):
            if grp[i] in rep:
                merges.append((rep[grp[i]], i, -1.0))
            else:
                rep[grp[i]] = i
        merges += [(rep[a], rep[b], h) for a, b, h in H]
        f = exists(merges, n, lab, model)
        two = [x for x in info if x["kind"] == "split"]
        both = np.mean([f[(x["name"], x["family"][0])] and f[(x["name"], x["family"][1])] for x in two])
        one = [x for x in info if x["kind"] == "trim" and any(model[i] == x["name"] and lab[i] == x["family"]
                                                               for i in range(n))]
        dom = np.mean([f[(x["name"], x["family"])] for x in one])
        print(f"{1 - t:12.2f} {ng:7,} {p:9.2f} {r:8.2f} {bad / tot:23.2f} {len(pairs):12,} {both:17.2f} {dom:17.2f}",
              flush=True)
    # efficiency: contract the horizontal graph along the vertical merges; a merge updates the edges
    # of its two groups. Compare with rebuilding the horizontal graph after every merge.
    grp = np.arange(n)
    pairs, cnt, _ = horizontal(occ, grp, n)
    nbr = defaultdict(dict)
    for (a, b), c in zip(pairs, cnt):
        nbr[a][b] = nbr[a].get(b, 0) + c
        nbr[b][a] = nbr[b].get(a, 0) + c
    touched, edges, m = 0, len(pairs), 0
    for a, b, h in sorted(V, key=lambda x: x[2]):
        if h >= 0.95:
            break
        na, nb = nbr.pop(a, {}), nbr.pop(b, {})
        touched += len(na) + len(nb)
        new = Counter(na) + Counter(nb)
        new.pop(a, None)
        new.pop(b, None)
        for k, c in new.items():
            nbr[k].pop(a, None)
            nbr[k].pop(b, None)
            nbr[k][a] = c
        nbr[a] = dict(new)
        edges = sum(len(v) for v in nbr.values()) // 2 if m % 2000 == 0 else edges
        m += 1
    # recomputing the horizontal tree of the merged group's adjacency component, per vertical merge
    par = list(range(n))
    csize = [1] * n

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for a_, b_ in pairs:
        ra, rb = find(int(a_)), find(int(b_))
        if ra != rb:
            par[rb] = ra
            csize[ra] += csize[rb]
    comp0 = [csize[find(i)] for i in range(n)]
    cost, m2 = 0, 0
    for a_, b_, h in sorted(V, key=lambda x: x[2]):
        if h >= 0.95:
            break
        ra, rb = find(a_), find(b_)
        if ra != rb:
            par[rb] = ra
            csize[ra] += csize[rb]
        cost += csize[find(a_)] ** 2  # dense linkage on the component (upper bound: groups not contracted)
        m2 += 1
    print(f"horizontal adjacency components of windows: median {np.median(comp0):.0f}, max {max(comp0):,}; "
          f"recomputing the merged node's component tree each vertical merge: {cost:,.0f} pair-ops, against "
          f"{m2 * n * n:,.0f} for a whole horizontal tree each time ({m2 * n * n / max(cost, 1):,.1f}x less)")
    print(f"\nincremental horizontal graph over {m:,} vertical merges: {touched:,} edge updates "
          f"({touched / m:.1f} per merge) against {len(pairs):,} edges to rebuild after each merge "
          f"({len(pairs) * m:,} in all): {len(pairs) * m / max(touched, 1):,.0f}x less work")


if __name__ == "__main__":
    main()
