"""Does the segment tree contain each domain as a node? (Can node choice replace splitting?)

Usage: uv run python explore/domainnodes.py

The segment tree only merges. A split is then a choice of nodes: a two-domain model is split if
some node holds (nearly) all of its A windows and none of its B windows, and another node the
reverse. Trimming likewise: a node with the domain's windows and not the flank windows. A global
cut needn't find those nodes, but a per-node rule can only find them if they exist. So for each
model: is there a node with >= COMPLETE of the model's windows of one label and <= LEAK of that
model's other windows (other models' windows are allowed: they are the homologues)?
Trees: phase 4's 888 models' windows (segtree.py segments.pkl), protein rule (segjoin, exact) and
overlap rule (segtree.py dense), average and single linkage.
"""

import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phase4"))
sys.path.insert(0, str(ROOT / "segjoin"))
import segjoin  # noqa: E402
import segtree as st  # noqa: E402

COMPLETE, LEAK = 0.9, 0.1


def exists(merges, n, lab, model):
    """(model, label) -> True if some node holds >= COMPLETE of the model's label windows and
    <= LEAK of the node's same-model windows carry another label."""
    tot = Counter((model[i], lab[i]) for i in range(n) if lab[i] is not None)
    cnt = [Counter({(model[i], lab[i]): 1}) if lab[i] is not None else Counter() for i in range(n)]
    found = defaultdict(bool)
    for key, c in tot.items():  # single windows can be a node too
        if c == 1:
            found[key] = True
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b, h in sorted(merges, key=lambda m: m[2]):
        if h >= 1:
            break
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        parent[rb] = ra
        cnt[ra] = cnt[ra] + cnt[rb]
        cnt[rb] = Counter()
        per_model = defaultdict(int)
        for (m, l), c in cnt[ra].items():
            per_model[m] += c
        for (m, l), c in cnt[ra].items():
            if not found[(m, l)] and c >= COMPLETE * tot[(m, l)] and c >= (1 - LEAK) * per_model[m]:
                found[(m, l)] = True
    return found


def diagnose(merges, n, lab, model, info):
    """Two-domain failures: when the model's A windows first reach COMPLETE in one node, what share of
    that node's same-model windows are B (leak)? High leak: A joined B before A was whole
    (over-merging across the junction). A never complete: under-merging (neighbours don't rejoin)."""
    tot = Counter((model[i], lab[i]) for i in range(n) if lab[i] is not None)
    cnt = [Counter({(model[i], lab[i]): 1}) if lab[i] is not None else Counter() for i in range(n)]
    first = {}
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b, h in sorted(merges, key=lambda m: m[2]):
        if h >= 1:
            break
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        parent[rb] = ra
        cnt[ra] = cnt[ra] + cnt[rb]
        cnt[rb] = Counter()
        pm = defaultdict(int)
        for (m, l), c in cnt[ra].items():
            pm[m] += c
        for (m, l), c in cnt[ra].items():
            if (m, l) not in first and c >= COMPLETE * tot[(m, l)]:
                first[(m, l)] = (1 - c / pm[m], h)
    leak = []
    for x in info:
        if x["kind"] != "split":
            continue
        for f in x["family"]:
            leak.append(first.get((x["name"], f), (np.nan, np.nan)))
    return np.array(leak)


def main():
    info = pickle.load(open(st.OUT / "info.pkl", "rb"))
    d = pickle.load(open(st.SEG, "rb"))
    segs, occ = d["segs"], d["occ"]
    n = len(segs)
    lab, model = st.labels(segs, info), [s[0] for s in segs]
    trees = {}
    m, _ = segjoin.tree(occ[:, 0], occ[:, 1], n, floor=0.0)
    trees["protein rule, average"] = [(int(x), int(y), z) for x, y, z in m]
    if "--fast" in sys.argv:  # protein rule, average linkage only (no dense matrices)
        return report(trees, n, lab, model, info)
    nsize = np.bincount(occ[:, 0], minlength=n).astype(np.float32)
    for rule in ("protein", "overlap"):
        C = st.shared_counts(occ, n, rule == "overlap")
        J = C / np.maximum(nsize[:, None] + nsize[None] - C, 1).astype(np.float32)
        del C
        np.fill_diagonal(J, 1)
        for method in ("single",) if rule == "protein" else ("average", "single"):
            trees[f"{rule} rule, {method}"] = st.linkage((1 - J).astype(np.float32), method)
    report(trees, n, lab, model, info)


def report(trees, n, lab, model, info):
    print(f"windows W {st.W}, step {st.STEP}: {n:,}")
    print(f"{'tree':24} {'two-domain: A node':>18} {'B node':>7} {'both (split by choice)':>22} "
          f"{'one-domain: domain node w/o flanks':>34}   both, by whether A and B also have one-domain models")
    for name, mg in trees.items():
        f = exists(mg, n, lab, model)
        two = [x for x in info if x["kind"] == "split"]
        a = np.array([f[(x["name"], x["family"][0])] for x in two])
        b = np.array([f[(x["name"], x["family"][1])] for x in two])
        one = [x for x in info if x["kind"] == "trim" and (x["name"], x["family"]) in {(model[i], lab[i]) for i in range(n)}]
        dom = np.array([f[(x["name"], x["family"])] for x in one])
        # domain node exists even allowing flanks in (leak up to 100%)
        fams1 = {x["family"] for x in info if x["kind"] == "trim"}
        k = np.array([(x["family"][0] in fams1) + (x["family"][1] in fams1) for x in two])
        by_k = "  ".join(f"{j} of 2: {(a & b)[k == j].mean():.2f} (n {(k == j).sum()})" for j in (0, 1, 2) if (k == j).any())
        print(f"{name:24} {a.mean():18.2f} {b.mean():7.2f} {(a & b).mean():22.2f} {dom.mean():34.2f}   {by_k}")
        lk = diagnose(mg, n, lab, model, info)
        never = np.isnan(lk[:, 0])
        print(f"{'':24} domain windows never all in one node (under-merging, below the root): {never.mean():.2f}; "
              f"when first whole, other-domain share of the node: median {np.nanmedian(lk[:, 0]):.2f}, "
              f"> 10% (joined the neighbour first) {(lk[~never, 0] > LEAK).mean():.2f}")


if __name__ == "__main__":
    main()
