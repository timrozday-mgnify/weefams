"""Do horizontal trees carry a cut that joins within domains but not between them?

Usage: uv run python explore/hcut.py [VERTICAL_CUT]   (similarity, default 0.2)

Horizontal tree at a vertical cut, as explore/vertical.py. For each two-domain model (A, B):
- h_A, h_B: the merge height at which >= 90% of the model's A (B) windows first share a node;
- h_AB: the height at which a node first holds > 10% of A's and > 10% of B's windows (they meet).
A cut separates the model iff max(h_A, h_B) < h_AB, and a single global cut t works for it iff
max(h_A, h_B) <= t < h_AB. For one-domain models the same with domain vs flank windows.
Evidence: the share of the model's hit proteins that carry only one of A and B (phase-0 Pfam
domains of the sampled proteins), against separability.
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
from boundaries import proteins  # noqa: E402
from context import domain_sets  # noqa: E402
from vertical import flat, horizontal, vertical_counts  # noqa: E402

COMPLETE, MEET = 0.9, 0.1


def heights(merges, n, lab, model, keyset):
    """Per (model, label): first height complete; per model and label pair: first height they meet."""
    tot = Counter((model[i], lab[i]) for i in range(n) if lab[i] is not None)
    cnt = [Counter({(model[i], lab[i]): 1}) if lab[i] is not None else Counter() for i in range(n)]
    complete = {k: (0.0 if v == 1 else None) for k, v in tot.items()}
    meet = {}
    par = list(range(n))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for a, b, h in sorted(merges, key=lambda m: m[2]):
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        par[rb] = ra
        cnt[ra] = cnt[ra] + cnt[rb]
        cnt[rb] = Counter()
        labs = defaultdict(dict)
        for (m, l), c in cnt[ra].items():
            labs[m][l] = c
            if complete.get((m, l)) is None and c >= COMPLETE * tot[(m, l)]:
                complete[(m, l)] = h
        for m, ls in labs.items():
            if m not in keyset or len(ls) < 2:
                continue
            for l1 in ls:
                for l2 in ls:
                    if l1 < l2 and (m, l1, l2) not in meet and ls[l1] > MEET * tot[(m, l1)] and ls[l2] > MEET * tot[(m, l2)]:
                        meet[(m, l1, l2)] = h
    return complete, meet


def main():
    vcut = float(sys.argv[1]) if len(sys.argv) > 1 else 0.2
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
    V = st.linkage((1 - J).astype(np.float32), "average")
    del J
    grp = flat(V, n, 1 - vcut)
    _, grp = np.unique(grp, return_inverse=True)
    ng = grp.max() + 1
    pairs, cnt, size = horizontal(occ, grp, ng)
    Hs = np.zeros((ng, ng), np.float32)
    jh = cnt / np.maximum(size[pairs[:, 0]] + size[pairs[:, 1]] - cnt, 1)
    Hs[pairs[:, 0], pairs[:, 1]] = jh
    Hs[pairs[:, 1], pairs[:, 0]] = jh
    np.fill_diagonal(Hs, 1)
    import os  # noqa: PLC0415
    hmethod = os.environ.get("HLINK", "average")
    print(f"horizontal linkage: {hmethod}")
    H = st.linkage((1 - Hs).astype(np.float32), hmethod)
    del Hs
    rep, merges = {}, []
    for i in range(n):
        if grp[i] in rep:
            merges.append((rep[grp[i]], i, -1.0))
        else:
            rep[grp[i]] = i
    merges += [(rep[a], rep[b], h) for a, b, h in H]
    names = {m["name"] for m in info}
    complete, meet = heights(merges, n, lab, model, names)
    # proteins of each model, and their Pfam domains (the hits.py protein order: sorted names)
    has, _ = domain_sets()
    rng = np.random.default_rng(0)
    fams = {f for m in info for f in (m["family"] if m["kind"] == "split" else [m["family"]])}
    wanted = set()
    for f in sorted(fams):
        ps = sorted(has[f])
        wanted.update(rng.choice(ps, min(st.PER_FAM, len(ps)), replace=False))
    _, pair_prots = domain_sets()
    for m in info:
        if m["kind"] == "split":
            wanted.update(pair_prots[m["family"]])
    pname = sorted(proteins(wanted))
    prot_of_model = defaultdict(set)
    for s_, p in zip(occ[:, 0], occ[:, 1]):
        prot_of_model[model[s_]].add(int(p))
    rows = []
    for x in info:
        if x["kind"] != "split":
            continue
        A, B = x["family"]
        hA, hB = complete.get((x["name"], A)), complete.get((x["name"], B))
        k = (x["name"], *sorted((A, B)))
        hAB = meet.get(k, 1.0)
        if hA is None or hB is None:
            continue
        ps = [pname[p] for p in prot_of_model[x["name"]]]
        single = np.mean([(p in has[A]) != (p in has[B]) for p in ps]) if ps else 0.0
        rows.append((max(hA, hB), hAB, single))
    r = np.array(rows)
    sep = r[:, 0] < r[:, 1]
    print(f"vertical cut {vcut}: {ng:,} groups; {len(r)} two-domain models")
    print(f"  separable by some cut (both domains whole before they meet): {sep.mean():.2f}")
    print(f"  height domains complete (median) {np.median(r[:, 0]):.3f}; height they meet {np.median(r[:, 1]):.3f}")
    best = max(((np.mean((r[:, 0] <= t) & (t < r[:, 1])), t) for t in np.linspace(0, 1, 201)))
    print(f"  best single global cut: height {best[1]:.3f} separates {best[0]:.2f}")
    print(f"  separable vs share of proteins with only one of the two domains:")
    for lo, hi in ((0, .05), (.05, .15), (.15, .3), (.3, 1.01)):
        m = (r[:, 2] >= lo) & (r[:, 2] < hi)
        if m.any():
            print(f"    [{lo:.2f}, {hi:.2f}): {m.sum():3} models, separable {sep[m].mean():.2f}")
    auc = (r[sep, 2][:, None] > r[~sep, 2][None]).mean() + 0.5 * (r[sep, 2][:, None] == r[~sep, 2][None]).mean()
    print(f"  AUC of single-domain share for separable vs not: {auc:.3f}")
    # local rule: accept a merge if its height is within delta of the highest merge inside its
    # children (and below a cap); clusters = maximal accepted subtrees. Partition scored per model.
    def partition(delta, cap=0.95):
        inner = {}
        par = list(range(n))

        def find(x):
            while par[x] != x:
                par[x] = par[par[x]]
                x = par[x]
            return x
        for a, b, h in merges:
            if h < 0:  # vertical group
                par[find(b)] = find(a)
        okrep = {}
        for a, b, h in merges:
            if h < 0:
                continue
            ra, rb = rep_of[a], rep_of[b]
            ia, ib = inner.get(ra, None), inner.get(rb, None)
            ok_a, ok_b = okrep.get(ra, True), okrep.get(rb, True)
            ref = max([x for x in (ia, ib) if x is not None], default=None)
            accept = ok_a and ok_b and h < cap and (ref is None or h - ref <= delta)
            inner[ra] = h
            okrep[ra] = accept
            if accept:
                par[find(b)] = find(a)
        return np.array([find(i) for i in range(n)])
    rep_of = {i: i for i in range(n)}
    two = [x for x in info if x["kind"] == "split"]
    print("  local rule (accept a merge if within delta of its children's highest merge):")
    for delta in (0.01, 0.02, 0.05, 0.1, 0.2):
        cl = partition(delta)
        ok, okd = [], []
        for x in two:
            ws = [i for i in range(n) if model[i] == x["name"] and lab[i] is not None]
            res = []
            for f in x["family"]:
                own = [i for i in ws if lab[i] == f]
                c = Counter(cl[i] for i in own).most_common(1)[0][0]
                same = [i for i in ws if cl[i] == c]
                res.append(len([i for i in own if cl[i] == c]) >= COMPLETE * len(own)
                           and sum(lab[i] != f for i in same) <= MEET * len(same))
            ok.append(all(res))
        for x in info:
            if x["kind"] != "trim":
                continue
            ws = [i for i in range(n) if model[i] == x["name"] and lab[i] is not None]
            own = [i for i in ws if lab[i] == x["family"]]
            if not own:
                continue
            c = Counter(cl[i] for i in own).most_common(1)[0][0]
            same = [i for i in ws if cl[i] == c]
            okd.append(len([i for i in own if cl[i] == c]) >= COMPLETE * len(own)
                       and sum(lab[i] != x["family"] for i in same) <= MEET * len(same))
        print(f"    delta {delta:.2f}: {len(set(cl.tolist())):,} clusters; two-domain split correctly {np.mean(ok):.2f}; "
              f"one-domain domain kept whole without flanks {np.mean(okd):.2f}")
    # per-tree threshold: within each horizontal component (merges below CAP), cut at the largest gap
    # between consecutive merge heights (above the lowest MINQ of them)
    def per_tree(cap=0.95, minq=0.25):
        par = list(range(n))

        def find(x):
            while par[x] != x:
                par[x] = par[par[x]]
                x = par[x]
            return x
        hm = [(a, b, h) for a, b, h in merges if h >= 0]
        for a, b, h in merges:
            if h < 0:
                par[find(b)] = find(a)
        comp = list(range(n))
        cpar = list(range(n))

        def cf(x):
            while cpar[x] != x:
                cpar[x] = cpar[cpar[x]]
                x = cpar[x]
            return x
        for a, b, h in merges:
            if h < cap:
                cpar[cf(b)] = cf(a)
        byc = defaultdict(list)
        for a, b, h in hm:
            if h < cap:
                byc[cf(a)].append(h)
        thr = {}
        for c, hs in byc.items():
            hs = np.sort(hs)
            if len(hs) < 3:
                thr[c] = cap
                continue
            k0 = int(minq * len(hs))
            g = np.diff(hs[k0:])
            thr[c] = (hs[k0 + np.argmax(g)] + hs[k0 + np.argmax(g) + 1]) / 2 if len(g) else cap
        for a, b, h in hm:
            if h < thr.get(cf(a), cap):
                par[find(b)] = find(a)
        _ = comp
        return np.array([find(i) for i in range(n)])

    def score(cl):
        ok, okd = [], []
        for x in info:
            ws = [i for i in range(n) if model[i] == x["name"] and lab[i] is not None]
            fams_ = x["family"] if x["kind"] == "split" else (x["family"],)
            res = []
            for f in fams_:
                own = [i for i in ws if lab[i] == f]
                if not own:
                    res = None
                    break
                c = Counter(cl[i] for i in own).most_common(1)[0][0]
                same = [i for i in ws if cl[i] == c]
                res.append(len([i for i in own if cl[i] == c]) >= COMPLETE * len(own)
                           and sum(lab[i] != f for i in same) <= MEET * len(same))
            if res is not None:
                (ok if x["kind"] == "split" else okd).append(all(res))
        return np.mean(ok), np.mean(okd)
    for mq in (0.0, 0.25, 0.5):
        cl = per_tree(minq=mq)
        a2, a1 = score(cl)
        print(f"  per-tree largest-gap cut (ignoring the lowest {mq:.0%} of heights): {len(set(cl.tolist())):,} clusters; "
              f"two-domain split correctly {a2:.2f}; one-domain whole without flanks {a1:.2f}")
    for t in (0.8, 0.86, 0.9):
        cl = np.array(st.fcluster(merges, n, t))
        a2, a1 = score(cl)
        print(f"  global cut at height {t}: two-domain split correctly {a2:.2f}; one-domain whole without flanks {a1:.2f}")
    # one-domain models: domain whole before it meets either flank
    one = []
    for x in info:
        if x["kind"] != "trim":
            continue
        h = complete.get((x["name"], x["family"]))
        if h is None:
            continue
        ms = [v for (m_, l1, l2), v in meet.items() if m_ == x["name"] and x["family"] in (l1, l2)]
        one.append(h < (min(ms) if ms else 1.0))
    print(f"  one-domain models: domain whole before meeting a flank {np.mean(one):.2f} (n {len(one)})")


if __name__ == "__main__":
    main()
