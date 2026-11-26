"""Chaining weefams: candidate merges of neighbours, a greedy merge tree, and where to stop.

Usage: uv run python explore/chain.py pfam      # Pfam-A at GA on the member proteins (reference only)
       uv run python explore/chain.py tree      # edges, criteria against Pfam, greedy tree, report
       uv run python explore/chain.py family    # family-level containment, homology links

The method itself (pairs, score, greedy tree) is production code in phase4/chaining.py; this
script evaluates it against Pfam on the 1 M run.

Input: data/weefams (weefams.chain.npz, proteins), a post-processing step on the library's output.
- Candidate pair (A, B): training-member cores of A and B on one protein, B starting >= MIN_SHIFT
  residues after A and at most GAP residues after A's end. Pairs at the same place (shift <
  MIN_SHIFT) are near-duplicates and counted apart.
- Offset d = B's start - A's start per shared protein; the pair's offset is the median; a protein
  agrees if |d - median| <= TOL.
- Containment, within the samples' common hash range (both are bottom-k of one hash, so unbiased):
  c(A->B) = agreeing shared proteins / A's members long enough to hold B at that offset, and the
  reverse. Fragments that end before B don't count against the merge.
- Greedy tree: edges in decreasing min(c(A->B), c(B->A)), union-find with each weefam's position in
  its chain's frame; height = 1 - score. Edges inside a chain are checked against the frame.
- Reference: each shared protein's Pfam envelopes at GA. A pair is "same domain" if A's and B's
  cores overlap the same envelope (>= 30 residues each), "different domains" if different envelopes.
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pyhmmer

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "phase4")]
import weefams as wf  # noqa: E402
from chaining import GAP, MIN_SHARED, MIN_SHIFT, TOL, edges, greedy  # noqa: E402,F401
from boundaries import ALPH  # noqa: E402

D = ROOT / "data" / "weefams"
OUT = ROOT / "data" / "chain"
PFAM = Path.home() / "Documents" / "kfpfam" / "data" / "pfam" / "Pfam-A.h3m"
OVL = 30  # residues a core must share with a Pfam envelope to be in it
TAUS = (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1)


def proteins():
    prot = json.load(open(D / "proteins.json"))
    seqs = []
    for sh in prot["shards"]:
        seqs += [ln.rstrip("\n") for i, ln in enumerate(open(D / sh["path"])) if i % 2]
    return seqs


def pfam(_):
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(D / "weefams.chain.npz")
    ps = np.unique(z["protein"][z["train"] == 1])
    seqs = proteins()
    blk = pyhmmer.easel.DigitalSequenceBlock(ALPH, [
        pyhmmer.easel.TextSequence(name=str(p).encode(), sequence=seqs[p]).digitize(ALPH) for p in ps])
    rows = []
    with pyhmmer.plan7.HMMFile(PFAM) as f:
        for top in pyhmmer.hmmsearch(f, blk, cpus=10, bit_cutoffs="gathering"):
            acc = top.query.accession
            acc = acc.decode() if isinstance(acc, bytes) else acc
            for h in top.included:
                for d in h.domains.included:
                    rows.append((int(h.name), d.env_from, d.env_to, int(acc[2:7])))
    a = np.array(rows, np.int64).reshape(-1, 4)
    np.save(OUT / "pfam.npy", a)
    print(f"{len(ps):,} proteins: {len(a):,} Pfam domains at GA, on {len(np.unique(a[:, 0])):,} proteins")


def label_edges(E, rows, pf):
    """Per edge: same domain / different domains / no domain, by majority over annotated agreeing proteins."""
    W, P, L0, L1 = rows
    dom = {}
    for p, a, b, acc in pf:
        dom.setdefault(int(p), []).append((int(a), int(b), int(acc)))
    core = {}
    for w, p, a, b in zip(W, P, L0, L1):
        core[(int(w), int(p))] = (int(a), int(b))
    byw = {}
    for w, p in zip(W, P):
        byw.setdefault(int(w), set()).add(int(p))

    def env(p, a, b):
        best, bi = 0, None
        for i, (x, y, _) in enumerate(dom.get(p, [])):
            ov = min(b, y) - max(a, x) + 1
            if ov > best:
                best, bi = ov, i
        return bi if best >= OVL else None
    lab = []
    for A, B, dm, *_ in E:
        A, B = int(A), int(B)
        votes = {"same": 0, "diff": 0, "none": 0}
        for p in byw[A] & byw[B]:
            if p not in dom:
                continue
            ea, eb = env(p, *core[(A, p)]), env(p, *core[(B, p)])
            if abs((core[(B, p)][0] - core[(A, p)][0]) - dm) > TOL:
                continue
            votes["none" if ea is None or eb is None else "same" if ea == eb else "diff"] += 1
        lab.append(max(votes, key=lambda k: votes[k]) if sum(votes.values()) else "na")
    return np.array(lab)


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg):
        return float("nan")
    r = np.argsort(np.argsort(np.r_[pos, neg])) + 1
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def tree(_):
    z = np.load(D / "weefams.chain.npz")
    seqs = proteins()
    E, dup, rows = edges(z, [len(x) for x in seqs])
    pf = np.load(OUT / "pfam.npy")
    lab = label_edges(E, rows, pf)
    pickle.dump({"E": E, "dup": dup, "lab": lab}, open(OUT / "edges.pkl", "wb"))
    nw = len(np.unique(z["wee"]))
    print(f"{nw:,} weefams; {len(E):,} candidate pairs (>= {MIN_SHARED} shared proteins in range); "
          f"{len(dup):,} near-duplicate pairs (same place)")
    print(f"offset median {np.median(E[:, 2]):.0f} residues; agreeing share median {np.median(E[:, 4]):.2f}; "
          f"labels: " + ", ".join(f"{k} {np.mean(lab == k):.2f}" for k in ("same", "diff", "none", "na")))
    mn, mx = np.minimum(E[:, 5], E[:, 6]), np.maximum(E[:, 5], E[:, 6])
    s, dfr = lab == "same", lab == "diff"
    print(f"same vs different domains, AUC: min containment {auc(mn[s], mn[dfr]):.3f}, max {auc(mx[s], mx[dfr]):.3f}, "
          f"agreement {auc(E[s, 4], E[dfr, 4]):.3f}; median min containment: same {np.median(mn[s]):.2f}, "
          f"different {np.median(mn[dfr]):.2f}, no domain {np.median(mn[lab == 'none']):.2f}")
    leaves = np.unique(z["wee"])
    merges, inside, incons, score, o, pos = greedy(E, leaves)
    print(f"greedy tree: {len(merges):,} merges; {inside:,} edges inside a chain, {incons:,} of them off the frame "
          f"by > {2 * TOL} residues")
    print(f"{'stop at':>7} {'merges':>7} {'chains':>7} {'max':>4} {'same':>5} {'diff':>5} {'none':>5}  (merges labelled)")
    for t in TAUS:
        m = merges[merges[:, 0] >= t]
        lb = lab[m[:, 1].astype(int)]  # the edges that made each merge
        tot = max((lb != "na").sum(), 1)
        print(f"{t:7.1f} {len(m):7,} {nw - len(m):7,} {int(m[:, 5].max()) if len(m) else 1:4} "
              f"{(lb == 'same').sum() / tot:5.2f} {(lb == 'diff').sum() / tot:5.2f} {(lb == 'none').sum() / tot:5.2f}")
    # the tree: leaves are weefams (node i = leaves[i]); merge k makes node n + k at height 1 - score
    np.savez(OUT / "tree.npz", leaves=leaves, left=merges[:, 2].astype(np.int64), right=merges[:, 3].astype(np.int64),
             height=1 - merges[:, 0], size=merges[:, 5].astype(np.int64), shift=merges[:, 6],
             edge_A=E[merges[:, 1].astype(int), 0].astype(np.int64), edge_B=E[merges[:, 1].astype(int), 1].astype(np.int64),
             edge_offset=E[merges[:, 1].astype(int), 2], position=np.array([pos[w] for w in leaves]))



N_CORE = 10  # member cores per weefam searched for homology links


def pfam_family(z, pf):
    """Weefam -> its majority Pfam family over training cores (reference only)."""
    dom = {}
    for p, a, b, acc in pf:
        dom.setdefault(int(p), []).append((int(a), int(b), int(acc)))
    tr = (z["train"] == 1) & (z["core_lo"] > 0)
    votes = {}
    for w, p, a, b in zip(z["wee"][tr], z["protein"][tr], z["core_lo"][tr], z["core_hi"][tr]):
        best, bo = None, 0
        for x, y, acc in dom.get(int(p), []):
            ov = min(b, y) - max(a, x) + 1
            if ov > bo:
                bo, best = ov, acc
        if bo >= OVL:
            votes.setdefault(int(w), {}).setdefault(best, 0)
            votes[int(w)][best] += 1
    return {w: max(v, key=lambda k: v[k]) for w, v in votes.items()}


def core_hits(hmms, z, seqs):
    """Every weefam HMM against N_CORE training-member cores (lowest hash) of every weefam:
    rows (query weefam, target weefam, core index, E-value over all cores, coverage of the core)."""
    f = OUT / "core_hits.npy"
    if f.exists():
        return np.load(f)
    tr = (z["train"] == 1) & (z["core_lo"] > 0)
    W, P, L0, L1 = z["wee"][tr], z["protein"][tr], z["core_lo"][tr], z["core_hi"][tr]
    o = np.lexsort((wf.h53(P), W))
    W, P, L0, L1 = W[o], P[o], L0[o], L1[o]
    first = np.r_[0, np.flatnonzero(np.diff(W)) + 1]
    keep = np.concatenate([np.arange(a, min(a + N_CORE, b)) for a, b in zip(first, np.r_[first[1:], len(W)])])
    tg, info = [], []
    for k, i in enumerate(keep):
        sq = seqs[int(P[i])][int(L0[i]) - 1:int(L1[i])]
        tg.append(pyhmmer.easel.TextSequence(name=str(k).encode(), sequence=sq).digitize(ALPH))
        info.append((int(W[i]), len(sq)))
    blk = pyhmmer.easel.DigitalSequenceBlock(ALPH, tg)
    rows = []
    for top in pyhmmer.hmmsearch(hmms, blk, cpus=10, E=1.0, domE=1.0, Z=len(tg), domZ=len(tg)):
        q = top.query.name
        q = int((q.decode() if isinstance(q, bytes) else q)[3:])
        for h in top:
            k = int(h.name)
            t, ln = info[k]
            if t == q:
                continue
            d = h.best_domain
            rows.append((q, t, k, h.evalue, (d.alignment.target_to - d.alignment.target_from + 1) / ln))
    a = np.array(rows, np.float64).reshape(-1, 5)
    np.save(f, a)
    print(f"core hits: {len(tg):,} cores of {len(first):,} weefams; {len(a):,} hits at E <= 1", flush=True)
    return a


def link_sets(ch, prot, e_max, cov_min, min_frac):
    """Undirected links: X's HMM hits >= min_frac of Y's searched cores at E <= e_max, coverage >=
    cov_min (or Y's of X's), between weefams sharing no sampled protein (other subfamilies)."""
    ok = (ch[:, 3] <= e_max) & (ch[:, 4] >= cov_min)
    qt = ch[ok][:, :2].astype(int)
    u, c = np.unique(qt[:, 0] * 10_000_000 + qt[:, 1], return_counts=True)
    links = set()
    for key, cnt in zip(u, c):
        q, t = divmod(int(key), 10_000_000)
        if cnt >= max(1, min_frac * min(N_CORE, CORES[t])) and not (prot[q] & prot[t]):
            links.add((min(q, t), max(q, t)))
    return links


CORES = {}


def family(_):
    """Family-level containment: do A's homologous weefams also have a neighbour homologous to B?
    Homology from searches of member cores (several thresholds), against Pfam as an oracle."""
    d = pickle.load(open(OUT / "edges.pkl", "rb"))
    E, lab = d["E"], d["lab"]
    with pyhmmer.plan7.HMMFile(D / "weefams.hmm") as f:
        hmms = list(f)
    z = np.load(D / "weefams.chain.npz")
    seqs = proteins()
    ch = core_hits(hmms, z, seqs)
    tr = (z["train"] == 1) & (z["core_lo"] > 0)
    for w, c in zip(*np.unique(z["wee"][tr], return_counts=True)):
        CORES[int(w)] = min(int(c), N_CORE)
    rows = [ln.rstrip("\n").split("\t") for ln in open(D / "weefams.tsv")]
    hdr = rows[0]
    size = {int(r[0]): float(r[hdr.index("members_est")]) for r in rows[1:] if r[hdr.index("accepted")] == "True"}
    prot = {}
    for w, p in zip(z["wee"], z["protein"]):
        prot.setdefault(int(w), set()).add(int(p))
    fam_of = pfam_family(z, np.load(OUT / "pfam.npy"))
    byfam = {}
    for w, fm in fam_of.items():
        byfam.setdefault(fm, []).append(w)
    oracle = {(min(a, b), max(a, b)) for ws in byfam.values() for a in ws for b in ws
              if a < b and not (prot[a] & prot[b])}
    mn = np.minimum(E[:, 5], E[:, 6])
    R, Lf = {}, {}
    for (A, B), m in zip(E[:, :2].astype(int), mn):
        if m >= 0.3:  # a neighbour relation the samples support
            R.setdefault(A, set()).add(B)
            Lf.setdefault(B, set()).add(A)
    s, df = lab == "same", lab == "diff"
    print(f"{len(size):,} weefams; oracle (same majority Pfam family, other subfamily): {len(oracle):,} links, "
          f"weefams with >= 1: {len({w for l in oracle for w in l}) / len(size):.2f}")
    print(f"{'links':24} {'n':>7} {'cover':>5} {'prec':>5} {'recall':>6} {'AUC all':>7} {'AUC where':>9} "
          f"{'where':>5} {'within@.9':>9}")
    for name, links in [("oracle", oracle)] + [
            (f"E<={e:g} cov>={c} n>={m}", link_sets(ch, prot, e, c, m))
            for e, c, m in ((1e-5, 0.5, 0.3), (1e-3, 0.5, 0.3), (1e-3, 0.5, 0.1), (1e-1, 0.5, 0.3), (1e-1, 0.3, 0.1))]:
        H = {w: {w} for w in size}
        for a, b in links:
            if a in H and b in H:
                H[a].add(b)
                H[b].add(a)

        def frac(X, nb, target):
            tot = sum(size[x] for x in X)
            return sum(size[x] for x in X if nb.get(x, set()) & target) / tot if tot else np.nan
        fam = np.array([min(frac(H[int(A)], R, H[int(B)]), frac(H[int(B)], Lf, H[int(A)])) for A, B in E[:, :2]])
        has = np.array([len(H[int(A)]) + len(H[int(B)]) > 2 for A, B in E[:, :2]])
        judged = [l for l in links if l[0] in fam_of and l[1] in fam_of]
        prec = np.mean([fam_of[a] == fam_of[b] for a, b in judged]) if judged else np.nan
        both = np.minimum(mn, fam)
        sel = both >= 0.9
        print(f"{name:24} {len(links):7,} {np.mean([len(v) > 1 for v in H.values()]):5.2f} {prec:5.2f} "
              f"{len(links & oracle) / max(len(oracle), 1):6.2f} {auc(fam[s], fam[df]):7.3f} "
              f"{auc(fam[s & has], fam[df & has]):9.3f} {has.mean():5.2f} {np.mean(lab[sel] == 'same'):9.2f}")
    print(f"weefam containment alone: AUC {auc(mn[s], mn[df]):.3f}, within one domain at >= 0.9 "
          f"{np.mean(lab[mn >= 0.9] == 'same'):.2f}")
    print("cover: weefams with >= 1 link; prec: links joining the same majority Pfam family; recall: of oracle links; "
          "AUC where: pairs with a link at A or B (share 'where'); within@.9: pairs with both scores >= 0.9 inside one domain")


if __name__ == "__main__":
    {"pfam": pfam, "tree": tree, "family": family}[sys.argv[1]](None)
