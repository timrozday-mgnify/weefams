"""Phase 4: over-segment every model and merge segments by shared residues (one merge type).

Usage: uv run python phase4/segtree.py hits    # search, write data/phase4/segments.pkl
       uv run python phase4/segtree.py tree    # trees and evaluation

The user's idea: cut all models into overlapping segments and merge them hierarchically, across
models (homology) and with neighbours in their own model. Both merges become one if a segment
is the set of residues it covers on proteins: neighbours overlap on the same proteins'
residues, homologues cover the same residues.

hits: the 888 phase-4 models searched against a protein set with natural architecture mixes
(for every family, up to PER_FAM proteins carrying it, plus every split pair's A-B proteins;
E-values at the full sample size); a random TOP of each model's hits at domain E <= 1e-3, best domain. Windows of W columns,
step STEP. A hit occurs in a window if its alignment spans >= 70% of the window's columns; the
occurrence is (protein, first and last residue matched in the window).

tree: similarity of two segments = Jaccard of their proteins, counting a protein as shared
- "overlap": only if their residue ranges overlap (the unified merge), or
- "protein": if both occur anywhere on it (co-occurrence, the architecture-level rule).
Average and single linkage; "within model" keeps only same-model similarities (no homology).
Truth per window from the model's Pfam columns (>= 75% of its columns): the family, or the
model's left/right flank. Pairwise precision/recall over labelled windows at every cut
(cross-model flank pairs are ignored: flanks are often an unannotated neighbouring domain).
At the best-F1 cut: split models whose A and B windows land in different clusters; trim
models whose flank windows leave the domain's cluster, and whose domain stays in one cluster;
and windows of one family that join other models' windows of it.
"""

import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyhmmer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phase4"))
from boundaries import ALPH, OUT, proteins  # noqa: E402
from context import Z, domain_sets  # noqa: E402

import os  # noqa: E402
W, STEP = int(os.environ.get("SEG_W", 50)), int(os.environ.get("SEG_STEP", 25))  # window size, period (weefams: 50)
TOP, PER_FAM, E, COVER, MIN_SPAN = 1000, 1000, 1e-3, 0.7, 20
SEG = OUT / ("segments.pkl" if (W, STEP) == (40, 20) else f"segments_w{W}s{STEP}.pkl")


def windows(M):
    if M < W:  # a profile shorter than the window is one window of its own length
        return [(1, M)]
    s = list(range(1, M - W + 2, STEP))
    if s[-1] + W - 1 < M:
        s.append(M - W + 1)
    return [(a, a + W - 1) for a in s]


def need(win_len, prot_len):
    """Columns a hit must span to occur in a window: COVER of the window or of the protein, whichever
    is shorter (fragments and short proteins can be members), but at least MIN_SPAN."""
    return np.maximum(MIN_SPAN, COVER * np.minimum(win_len, prot_len))


def residue_at_columns(d, M):
    """Model column (1-based) -> target residue (1-based) for d's match states, else 0."""
    a, out = d.alignment, np.zeros(M + 1, np.int32)
    col, pos = a.hmm_from - 1, a.target_from - 1
    for h, t in zip(a.hmm_sequence, a.target_sequence):
        if h != ".":
            col += 1
        if t != "-":
            pos += 1
            if h != ".":
                out[col] = pos
    return out


def hits(_):
    info = pickle.load(open(OUT / "info.pkl", "rb"))
    has, pair_prots = domain_sets()
    rng = np.random.default_rng(0)
    fams = {f for m in info for f in (m["family"] if m["kind"] == "split" else [m["family"]])}
    wanted = set()
    for f in sorted(fams):
        ps = sorted(has[f])
        wanted.update(rng.choice(ps, min(PER_FAM, len(ps)), replace=False))
    for m in info:
        if m["kind"] == "split":
            wanted.update(pair_prots[m["family"]])
    seqs = proteins(wanted)
    names = sorted(seqs)
    pid = {p: i for i, p in enumerate(names)}
    block = pyhmmer.easel.DigitalSequenceBlock(ALPH, [
        pyhmmer.easel.TextSequence(name=p.encode(), sequence=seqs[p]).digitize(ALPH) for p in names])
    print(f"{len(block):,} proteins", flush=True)
    with pyhmmer.plan7.HMMFile(OUT / "models.hmm") as f:
        hmms = list(f)
    segs, occ = [], []  # segs: (model, start, end); occ rows: seg, protein, lo, hi
    for hmm, th in zip(hmms, pyhmmer.hmmsearch(hmms, block, cpus=8, E=E, domE=E, Z=Z, domZ=Z)):
        name = hmm.name.decode() if isinstance(hmm.name, bytes) else hmm.name
        win = windows(hmm.M)
        base = len(segs)
        segs += [(name, a, b) for a, b in win]
        th = [h for h in th if h.best_domain.i_evalue <= E]
        # a random sample, not the top: top hits are the seed architecture, dropping the
        # weaker single-domain hits that carry the boundary evidence
        for k in sorted(rng.choice(len(th), min(TOP, len(th)), replace=False)) if th else []:
            h = th[k]
            d = h.best_domain
            r = residue_at_columns(d, hmm.M)
            p = pid[h.name.decode() if isinstance(h.name, bytes) else h.name]
            for j, (a, b) in enumerate(win):
                span = min(b, d.alignment.hmm_to) - max(a, d.alignment.hmm_from) + 1
                got = r[a:b + 1][r[a:b + 1] > 0]
                if span >= need(b - a + 1, d.alignment.target_length) and len(got):
                    occ.append((base + j, p, got[0], got[-1]))
    occ = np.array(occ, np.int32)
    pickle.dump({"segs": segs, "occ": occ, "n_prot": len(names)}, open(SEG, "wb"))
    print(f"{len(segs):,} windows, {len(occ):,} occurrences")


def linkage(D, method):
    """Nearest-neighbour-chain agglomeration on a dense distance matrix (overwritten).
    Returns merges (i, j, height) with Lance-Williams updates; ponytail: O(n^2) memory and
    numpy-vectorised O(n) steps, fine to ~2e4 points, use a sparse graph beyond that."""
    n = len(D)
    size = np.ones(n)
    alive = np.ones(n, bool)
    np.fill_diagonal(D, np.inf)
    chain, merges = [], []
    while alive.sum() > 1:
        if not chain:
            chain.append(int(np.flatnonzero(alive)[0]))
        a = chain[-1]
        row = np.where(alive, D[a], np.inf)
        b = int(np.argmin(row))
        if len(chain) > 1 and row[chain[-2]] <= row[b]:
            b = chain[-2]
        if len(chain) > 1 and b == chain[-2]:
            chain.pop(); chain.pop()
            h = D[a, b]
            merges.append((a, b, h))
            new = np.minimum(D[a], D[b]) if method == "single" else \
                (size[a] * D[a] + size[b] * D[b]) / (size[a] + size[b])
            D[a], D[:, a] = new, new
            D[a, a] = np.inf
            size[a] += size[b]
            alive[b] = False
            D[b], D[:, b] = np.inf, np.inf
        else:
            chain.append(b)
    return merges


def fcluster(merges, n, t):
    """Flat clusters: union of all merges at height <= t (the linkages here are monotone)."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b, h in merges:
        if h <= t:
            parent[find(b)] = find(a)
    return [find(i) for i in range(n)]


def shared_counts(occ, n_seg, overlap):
    """(n_seg x n_seg) counts of proteins shared by two segments (dense, symmetric)."""
    o = occ[np.lexsort((occ[:, 0], occ[:, 1]))]
    starts = np.r_[0, np.flatnonzero(np.diff(o[:, 1])) + 1, len(o)]
    C = np.zeros((n_seg, n_seg), np.float32)
    sizes = np.diff(starts)
    for n in np.unique(sizes):
        if n < 2:
            continue
        g = starts[:-1][sizes == n]
        i, j = np.triu_indices(n, 1)
        for c in range(0, len(g), max(1, 2_000_000 // len(i))):
            gg = g[c:c + max(1, 2_000_000 // len(i))][:, None]
            A, B = o[gg + i], o[gg + j]
            keep = np.ones(A.shape[:2], bool) if not overlap else \
                (A[..., 2] <= B[..., 3]) & (B[..., 2] <= A[..., 3])
            np.add.at(C, (A[..., 0][keep], B[..., 0][keep]), 1)
    return C + C.T


def labels(segs, info):
    by = {m["name"]: m for m in info}
    out = []
    for name, a, b in segs:
        m = by[name]
        cols = np.arange(a, b + 1)
        if m["kind"] == "split":
            site = m["true"][0] + 1
            lab = np.where(cols <= site, m["family"][0], m["family"][1])
        else:
            s, e = m["true"][0] + 1, m["true"][1] + 1
            lab = np.where(cols < s, f"flankL:{name}", np.where(cols > e, f"flankR:{name}", m["family"]))
        v, c = Counter(lab).most_common(1)[0]
        out.append(v if c >= 0.75 * len(cols) else None)
    return out


def pair_scores(cl, lab, model):
    """Pairwise precision, recall over labelled windows; cross-model flank pairs ignored."""
    idx = [i for i, x in enumerate(lab) if x is not None]
    tp = fp = 0
    by = defaultdict(list)
    for i in idx:
        by[cl[i]].append(i)
    c2 = lambda n: n * (n - 1) // 2  # noqa: E731
    for mem in by.values():
        n = len(mem)
        same = sum(c2(v) for v in Counter(lab[i] for i in mem).values())
        fl = [model[i] for i in mem if lab[i].startswith("flank")]
        ignored = c2(len(fl)) - sum(c2(v) for v in Counter(fl).values())
        tp += same
        fp += c2(n) - same - ignored
    pos = sum(c2(v) for v in Counter(lab[i] for i in idx).values())
    return tp / max(tp + fp, 1), tp / max(pos, 1)


def targeted(cl, lab, segs, info):
    win = defaultdict(lambda: defaultdict(list))
    for i, (name, _, _) in enumerate(segs):
        if lab[i] is not None:
            win[name][lab[i]].append(cl[i])
    fam_models = defaultdict(set)  # cluster -> models with a window of that family in it
    for name, d in win.items():
        for x, cs in d.items():
            if not x.startswith("flank"):
                for c in cs:
                    fam_models[(c, x)].add(name)
    maj = lambda cs: Counter(cs).most_common(1)[0][0]  # noqa: E731
    sep, intact, flank_out, joined = [], [], [], []
    for m in info:
        d = win.get(m["name"], {})
        if m["kind"] == "split":
            A, B = m["family"]
            if d.get(A) and d.get(B):
                sep.append(maj(d[A]) != maj(d[B]))
        elif d.get(m["family"]):
            dom = maj(d[m["family"]])
            intact.append(len(set(d[m["family"]])) == 1)
            for x, cs in d.items():
                if x.startswith("flank"):
                    flank_out += [c != dom for c in cs]
        for x, cs in d.items():
            if not x.startswith("flank"):
                joined.append(len(fam_models[(maj(cs), x)]) > 1)
    return np.mean(sep), np.mean(intact), np.mean(flank_out), np.mean(joined)


def junction_auc(Lk, J, lab, model, n):
    """Windows two apart in one model (adjacent, not overlapping): AUC of junction pairs (A|B,
    domain|flank) against same-label pairs, by direct 1 - J and by tree merge height."""
    P, K = [], []
    for i in range(n - 2):
        j = i + 2
        if lab[i] is not None and lab[j] is not None and model[i] == model[j]:
            a, b = lab[i], lab[j]
            P.append((i, j))
            K.append("same" if a == b else "A|B" if not ("flank" in a or "flank" in b) else "flank")
    P, K = np.array(P), np.array(K)
    h = np.ones(len(P))
    for t in np.linspace(0, 1, 101)[::-1]:
        cl = np.array(fcluster(Lk, n, t))
        h[cl[P[:, 0]] == cl[P[:, 1]]] = t
    a = lambda s, k: (s[K == k][:, None] > s[K == "same"][None]).mean() + \
        0.5 * (s[K == k][:, None] == s[K == "same"][None]).mean()  # noqa: E731
    d = 1 - J[P[:, 0], P[:, 1]]
    return a(d, "A|B"), a(h, "A|B"), a(d, "flank"), a(h, "flank")


def tree(_):
    info = pickle.load(open(OUT / "info.pkl", "rb"))
    d = pickle.load(open(SEG, "rb"))
    segs, occ = d["segs"], d["occ"]
    n = len(segs)
    lab = labels(segs, info)
    model = [s[0] for s in segs]
    nsize = np.bincount(occ[:, 0], minlength=n).astype(np.float32)
    same_model = np.array(model)[:, None] == np.array(model)[None]
    print(f"{n:,} windows ({sum(x is not None for x in lab):,} labelled), {len(occ):,} occurrences on "
          f"{len(np.unique(occ[:, 1])):,} proteins")
    print(f"{'similarity':10} {'edges':12} {'linkage':8} {'cut':>5} {'prec':>5} {'rec':>5} {'F1':>5}   "
          f"{'A|B apart':>9} {'domain whole':>12} {'flank apart':>11} {'family joined':>13}")
    for rule in ("overlap", "protein"):
        C = shared_counts(occ, n, rule == "overlap")
        J = C / np.maximum(nsize[:, None] + nsize[None] - C, 1).astype(np.float32)
        del C
        np.fill_diagonal(J, 1)
        for edges in ("all", "within model"):
            S = J if edges == "all" else np.where(same_model, J, 0)
            for method in ("average", "single"):
                Lk = linkage((1 - S).astype(np.float32), method)
                best = None
                for t in np.arange(0.05, 1.0, 0.05):
                    cl = fcluster(Lk, n, t)
                    p, r = pair_scores(cl, lab, model)
                    f1 = 2 * p * r / max(p + r, 1e-9)
                    if best is None or f1 > best[0]:
                        best = (f1, t, p, r, cl)
                f1, t, p, r, cl = best
                tg = targeted(cl, lab, segs, info)
                ja = junction_auc(Lk, J, lab, model, n)
                print(f"{rule:10} {edges:12} {method:8} {1 - t:5.2f} {p:5.2f} {r:5.2f} {f1:5.2f}   "
                      f"{tg[0]:9.2f} {tg[1]:12.2f} {tg[2]:11.2f} {tg[3]:13.2f}   "
                      f"{ja[0]:.2f}/{ja[1]:.2f}, {ja[2]:.2f}/{ja[3]:.2f}", flush=True)


if __name__ == "__main__":
    {"hits": hits, "tree": tree}[sys.argv[1]](None)
