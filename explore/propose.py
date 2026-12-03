"""Proposing profiles from the regions of 30% groups that no weefam covers (weefams-hpc-plan.md, Part C, C1).

Two ways of proposing, each candidate gated inside its own group by the weefam build's own test (build_trim on the
training members, read-fragment self-recall of the held-out members at the cut for 10^9 proteins):
  msa:    the group's FAMSA alignment; runs of >= 40 match columns where most residues are uncovered
  pieces: the uncovered segments cut into 50-residue pieces (step 25), every pair of pieces of different proteins
          aligned (Opal SIMD Smith-Waterman, BLOSUM62 11/1), edges at E <= 1 over the group's pairs; a connected
          component's pieces, joined per protein, are a candidate's members
The mask: residues under occurrences of windows in accepted weefams (an earlier run's occ_0_*.npz and
weefams.chain.npz), a stand-in for those weefams' own hits.

  python explore/propose.py --faa data/scale/sub1m.one.faa --clusters data/scale/cl/c30_cluster.tsv \
      --run <weefams-local dir> --out <dir> [--min-members 10] [--groups N] [--procs 6]
  python explore/propose.py --selftest
"""
import argparse
import glob
import io
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase4"))
import weefams as wf  # noqa: E402
from boundaries import aligner  # noqa: E402
from stages import merge_intervals  # noqa: E402

SEG_MIN, PIECE, STEP, CAP = 40, 50, 25, 500  # uncovered segment, piece and step (aa); members a group keeps
LAM, K = 0.267, 0.041  # BLAST's gapped BLOSUM62 11/1 statistics
G = {}


def segments(covered):
    """Uncovered runs of >= SEG_MIN residues: [(start, end)], 0-based, end exclusive."""
    d = np.diff(np.r_[1, covered.astype(np.int8), 1])
    return [(a, b) for a, b in zip(np.flatnonzero(d == -1), np.flatnonzero(d == 1)) if b - a >= SEG_MIN]


def pieces(a, b):
    """Starts of the PIECE-residue pieces of segment [a, b): every STEP, the last one ending at b."""
    if b - a <= PIECE:
        return [a]
    s = list(range(a, b - PIECE + 1, STEP))
    return s if s[-1] + PIECE == b else s + [b - PIECE]


def gate(cands, seqs, ids):
    """Each candidate (members: [(member index, lo, hi)], 1-based) through the weefam build's test; returns rows."""
    out = []
    for mem in cands:
        tr = [m for m in mem if wf.is_train(ids[m[0]])]
        te = [m for m in mem if not wf.is_train(ids[m[0]])]
        row = {"members": len({m[0] for m in mem}), "train": len(tr), "test": len(te), "M": 0, "recall": np.nan,
               "passed": False, "mem": mem}
        if len(tr) >= wf.MIN_TRAIN and te:
            def region(m, pad):
                s = seqs[m[0]]
                a0 = max(m[1] - pad, 1)
                return s[a0 - 1:min(m[2] + pad, len(s))], m[1] - a0 + 1, m[2] - a0 + 1
            hmm = wf.build_trim([region(m, wf.CONTEXT)[0] for m in tr], by="re", width=wf.WIDTH, ere=wf.ERE)
            sc = wf.region_scores(hmm, wf.read_fragments([region(m, PIECE // 2) for m in te]))
            e = hmm.evalue_parameters
            cut = wf.e_cut(e.f_lambda, e.f_tau, z=wf.Z_CUT)
            rec = float((sc >= cut).mean())
            row.update(M=hmm.M, recall=rec, passed=rec >= wf.SELF_MIN)
            # member-light signals for a lite gate: whole held-out regions (not read fragments), training regions,
            # reversed regions (decoys), information per column
            row["rec_region"] = float((wf.region_scores(hmm, [region(m, PIECE // 2) for m in te]) >= cut).mean())
            row["rec_train"] = float((wf.region_scores(hmm, [region(m, PIECE // 2) for m in tr]) >= cut).mean())
            rev = [(seqs[m[0]][m[1] - 1:m[2]][::-1], 1, m[2] - m[1] + 1) for m in mem]
            row["decoy_max"] = float(wf.region_scores(hmm, rev).max() - cut)
            em = np.asarray(hmm.match_emissions)[1:, :20]
            row["info"] = float((em * np.log2(np.maximum(em, 1e-9) / wf.BG)).sum(1).mean())
            if G.get("save_hmm") in ("all", "passed" if row["passed"] else "failed"):
                buf = io.BytesIO()
                hmm.write(buf)
                row["hmm"] = buf.getvalue()
        out.append(row)
    return out


def by_msa(seqs, cov):
    rows = [m.sequence.decode() for m in aligner().align(
        [__import__("pyfamsa").Sequence(f"s{i}".encode(), s.encode()) for i, s in enumerate(seqs)])]
    arr = np.frombuffer("".join(rows).encode(), np.uint8).reshape(len(rows), -1)
    res = arr != ord("-")
    pos = np.cumsum(res, 1)  # residue (1-based) at or before each column
    unc = np.zeros_like(res)
    for i in range(len(rows)):
        unc[i, res[i]] = ~cov[i]
    occ = res.sum(0)
    match = np.flatnonzero(occ >= 0.5 * len(rows))
    good = unc[:, match].sum(0) >= 0.5 * occ[match]
    cands = []
    d = np.diff(np.r_[0, good.astype(np.int8), 0])
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if b - a < SEG_MIN:
            continue
        c0, c1 = match[a], match[b - 1]
        mem = []
        for i in range(len(rows)):
            lo, hi = pos[i, c0] - res[i, c0] + 1, pos[i, c1]
            if hi - lo + 1 >= 20 and (~cov[i][lo - 1:hi]).mean() >= 0.5:
                mem.append((i, int(lo), int(hi)))
        cands.append(mem)
    return cands


def by_pieces(seqs, cov):
    import pyopal
    from scoring_matrices import ScoringMatrix
    pc = [(i, s, min(s + PIECE, b)) for i, c in enumerate(cov) for a, b in segments(c) for s in pieces(a, b)]
    if len(pc) < 2:
        return [], 0
    db = pyopal.Database([seqs[i][a:b] for i, a, b in pc])
    mat = ScoringMatrix.from_name("BLOSUM62")
    thr = math.log2(PIECE * PIECE * len(pc) * (len(pc) - 1) / 2) + G.get("extra_bits", 0)  # E <= 1 over the pairs
    par = np.arange(len(pc))
    keep_edges = G.get("min_pair_edges", 1) > 1  # else components grow as hits come, no edge list (dense groups: ~1e8)
    prot = np.array([p[0] for p in pc])
    pos, neg, n_pos, edges = [], [], 0, []
    rng = np.random.default_rng(len(pc))
    al = pyopal.Aligner(mat, gap_open=11, gap_extend=1)
    # only components are wanted: a query is aligned to the later pieces of other proteins not yet in its component
    # (a skipped pair joins pieces already joined). Every pair when the edges themselves are used
    skip = not keep_edges and not G.get("features")
    idx = np.arange(len(pc))
    pf = Prefilter(pc, seqs, G["prefilter"]) if G.get("prefilter") else None
    for q, (i, a, b) in enumerate(pc):
        other = (idx > q) & (prot != i)
        if pf is not None:  # a k-mer rule a pair must pass to be aligned at all
            other &= pf.passes(q)
        if skip:
            r = roots(par, idx)
            cand = np.flatnonzero(other & (r != r[q]))
            if not len(cand):
                continue
            sc = np.array([x.score for x in al.align(seqs[i][a:b], db.extract(cand.tolist()))])
            hit = cand[(LAM * sc - math.log(K)) / math.log(2) >= thr]
        else:
            sc = np.array([x.score for x in al.align(seqs[i][a:b], db)])
            bits = (LAM * sc - math.log(K)) / math.log(2)
            hit = np.flatnonzero((bits >= thr) & other)
        if keep_edges:
            edges += [(q, int(t)) for t in hit]
        else:
            merge(par, np.r_[q, hit])
        n_pos += len(hit)
        if G.get("features"):  # pairs for the pseudo-alignment test: every edge, and non-edges at random
            pos += [(q, t) for t in hit]
            miss = np.flatnonzero((bits < thr) & other)
            neg += [(q, t) for t in miss[rng.random(len(miss)) < G["features"] / max(len(pc), 1)]]
    if G.get("features"):
        n_all = int(sum((prot[q + 1:] != prot[q]).sum() for q in range(len(pc))))
        G["feat_out"] = pair_features(pc, seqs, pos, neg, n_pos, n_all)
    if G.get("min_pair_edges", 1) > 1:  # an edge counts only if its two proteins share this many
        npair = {}
        for q, t in edges:
            k = (prot[q], prot[t]) if prot[q] < prot[t] else (prot[t], prot[q])
            npair[k] = npair.get(k, 0) + 1
        edges = [(q, t) for q, t in edges
                 if npair[(prot[q], prot[t]) if prot[q] < prot[t] else (prot[t], prot[q])] >= G["min_pair_edges"]]
    for q, t in edges:
        merge(par, np.array([q, t]))
    comp = {}
    for q, r in enumerate(roots(par, np.arange(len(pc))).tolist()):
        comp.setdefault(r, []).append(pc[q])
    cands = []
    for ps in comp.values():
        if len({p[0] for p in ps}) < 2:
            continue
        mem = []
        for i, a, b in sorted(ps):  # a protein's pieces that touch become one member region
            if mem and mem[-1][0] == i and a <= mem[-1][2]:
                mem[-1][2] = max(mem[-1][2], b)
            else:
                mem.append([i, a + 1, b])
        cands.append([tuple(m) for m in mem])
    return cands, len(pc)


def roots(par, x):
    r = par[x]
    while (par[r] != r).any():
        r = par[r]
    return r


def merge(par, x):
    """Union-find over numpy: x's components become one, under the smallest root."""
    r = np.unique(roots(par, x))
    par[r] = par[x] = r[0]


class Prefilter:
    """A k-mer rule over a group's pieces, as an index: s3 (distinct exact 3-mers shared), d3 (shared 3-mers on one
    diagonal), r4 / d4r (the same with 4-mers in Murphy's 10-letter alphabet), e.g. "d3>=2". passes(q): a bool per
    piece, whether its pair with piece q passes (pair_features' rules, before the SW)."""

    def __init__(self, pc, seqs, rule):
        key, v = rule.split(">=")
        self.diag, self.min = key[0] == "d", int(v)
        k, red = (3, False) if key in ("s3", "d3") else (4, True)
        codes, pos, piece = [], [], []
        for n, (i, a, b) in enumerate(pc):
            x = np.frombuffer((seqs[i][a:b].translate(RED) if red else seqs[i][a:b]).encode(), np.uint8)
            m = len(x) - k + 1
            if m <= 0:
                codes.append(np.zeros(0, np.int64)), pos.append(np.zeros(0, np.int64)), piece.append(np.zeros(0, np.int64))
                continue
            c = np.zeros(m, np.int64)
            for j in range(k):  # base 256: every byte its own letter, as the k-mer strings in pair_features
                c = c * 256 + x[j:j + m]
            codes.append(c), pos.append(np.arange(m)), piece.append(np.full(m, n))
        self.q = list(zip(codes, pos))
        c, ps, pp = np.concatenate(codes), np.concatenate(piece), np.concatenate(pos)
        o = np.argsort(c, kind="stable")
        self.c, self.p, self.pos, self.n = c[o], ps[o], pp[o], len(pc)

    def passes(self, q):
        qc, qj = self.q[q]
        if self.diag:
            lo, hi = np.searchsorted(self.c, qc, "left"), np.searchsorted(self.c, qc, "right")
        else:  # distinct k-mers of the query
            qc = np.unique(qc)
            lo, hi = np.searchsorted(self.c, qc, "left"), np.searchsorted(self.c, qc, "right")
        cnt = hi - lo
        at = np.repeat(lo - np.r_[0, np.cumsum(cnt)[:-1]], cnt) + np.arange(cnt.sum())
        tp = self.p[at]
        if self.diag:  # shared k-mer occurrences per (piece, diagonal); a piece's best diagonal
            d = self.pos[at] - np.repeat(qj, cnt) + PIECE
            u, n = np.unique(tp * (2 * PIECE + 1) + d, return_counts=True)
            score = np.zeros(self.n, np.int64)
            np.maximum.at(score, u // (2 * PIECE + 1), n)
        else:  # distinct shared k-mers per piece
            score = np.bincount(np.unique(tp * (1 << 40) + np.repeat(qc, cnt)) >> 40, minlength=self.n)
        return score >= self.min


RED = str.maketrans("LVIMCAGSTPFYWEDNQKRH", "LLLLCAGSSPFFFEEEEKKH")  # Murphy's 10-letter alphabet
FILTERS = ("s3>=1", "s3>=2", "d3>=2", "r4>=2", "r4>=3", "d4r>=2")


def pair_features(pc, seqs, pos, neg, n_pos, n_all):
    """Which of the exact edges (pos, all of them up to a cap) cheap k-mer filters keep, and what share of all pairs
    they pass (from the random non-edges, neg). s3: shared exact 3-mers; d3: shared 3-mers on one diagonal; r4: shared
    4-mers in the reduced alphabet; d4r: reduced 4-mers on one diagonal."""
    pos = pos[:20000]
    words = {}

    def w(q, k, red):
        key = (q, k, red)
        if key not in words:
            i, a, b = pc[q]
            s = seqs[i][a:b].translate(RED) if red else seqs[i][a:b]
            d = {}
            for j in range(len(s) - k + 1):
                d.setdefault(s[j:j + k], []).append(j)
            words[key] = d
        return words[key]

    def feats(q, t):
        out = {}
        for name, k, red in (("3", 3, False), ("4r", 4, True)):
            x, y = w(q, k, red), w(t, k, red)
            shared = x.keys() & y.keys()
            diag = {}
            for m in shared:
                for i in x[m]:
                    for j in y[m]:
                        diag[i - j] = diag.get(i - j, 0) + 1
            out["s" + name] = len(shared)
            out["d" + name] = max(diag.values(), default=0)
        return out

    def ok(f, rule):
        key, v = rule.split(">=")
        key = {"s3": "s3", "d3": "d3", "r4": "s4r", "d4r": "d4r"}[key]
        return f[key] >= int(v)
    fp, fn = [feats(*p) for p in pos], [feats(*p) for p in neg]
    n_neg_all = n_all - n_pos
    res = {"edges": n_pos, "pairs": n_all}
    for r in FILTERS:
        kp = np.mean([ok(f, r) for f in fp]) if fp else np.nan
        kn = np.mean([ok(f, r) for f in fn]) if fn else np.nan
        res[r] = (kp, (kp * n_pos + kn * n_neg_all) / max(n_all, 1) if fn and fp else np.nan)
    return res


def covered_by(rows, lens):
    out = [np.zeros(n, bool) for n in lens]
    for r in rows:
        if r["passed"]:
            for i, lo, hi in r["mem"]:
                out[i][lo - 1:hi] = True
    return out


def one(group):
    rep, gids = group
    seqs = [G["seq"][g] for g in gids]
    cov = []
    for g, s in zip(gids, seqs):
        c = np.zeros(len(s), bool)
        a, b = np.searchsorted(G["mp"], [g, g + 1])
        for lo, hi in zip(G["mlo"][a:b], G["mhi"][a:b]):
            c[lo - 1:hi] = True
        cov.append(c)
    keep = [k for k, c in enumerate(cov) if segments(c)]
    out = {"rep": rep, "members": len(gids), "with_segments": len(keep),
           "uncovered": int(sum((~c).sum() for c in cov))}
    rows = []
    if len(keep) >= 2 * wf.MIN_TRAIN:
        seqs, cov, gids = [seqs[k] for k in keep], [cov[k] for k in keep], [gids[k] for k in keep]
        t = time.process_time()
        ra = gate(by_msa(seqs, cov), seqs, gids) if "msa" in G["methods"] else []
        out["t_msa"] = time.process_time() - t
        t = time.process_time()
        cb, npc = by_pieces(seqs, cov) if "pieces" in G["methods"] else ([], 0)
        out["t_pieces_align"] = time.process_time() - t
        rb = gate(cb, seqs, gids)
        out["t_pieces"] = time.process_time() - t
        out["pieces"] = npc
        ca, cbv = covered_by(ra, map(len, seqs)), covered_by(rb, map(len, seqs))
        for k, v in (("new_msa", ca), ("new_pieces", cbv)):
            out[k] = int(sum((x & ~c).sum() for x, c in zip(v, cov)))
        out["new_both"] = int(sum((x & y & ~c).sum() for x, y, c in zip(ca, cbv, cov)))
        out["clusters"] = len({G["cl"][g] for g in gids})
        for k, v in G.pop("feat_out", {}).items():
            out[k] = v
        rows = [dict(r, method=m, rep=rep, clusters=len({G["cl"][gids[x[0]]] for x in r["mem"]}),
                     name=f"{m}_{rep}_{k}", residues=sum(x[2] - x[1] + 1 for x in r["mem"]))
                for m, rs in (("msa", ra), ("pieces", rb)) for k, r in enumerate(rs)]
    return out, rows


def main(a):
    names, seqs = [], []
    with open(a.faa) as f:
        for ln in f:
            (names if ln[0] == ">" else seqs).append(ln[1:].split(None, 1)[0] if ln[0] == ">" else ln.strip())
    gid = {n: i for i, n in enumerate(names)}
    z = np.load(Path(a.run) / "weefams.chain.npz")
    wins, first = np.unique(z["window"], return_index=True)
    wees = z["win_wee"][first].astype(np.int64)  # each window's weefam (int32: wee * proteins overflows)
    base = np.r_[0, np.cumsum([len(x) for x in seqs], dtype=np.int64)]
    # the mask as disjoint covered intervals over the concatenated residues, one occurrence file at a time (as
    # stages.covered): memory is the covered regions, not the occurrences (a dense rung has billions)
    ss, es, pairs = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)], [np.zeros(0, np.int64)]
    for f in glob.glob(str(Path(a.run) / "occ_0_*_*.npz")):
        o = np.load(f)
        k = np.isin(o["window"], wins)
        prot = o["protein"][k].astype(np.int64)
        b = base[prot]
        s, e = merge_intervals(b + o["lo"][k] - 1, b + o["hi"][k])
        ss.append(s), es.append(e)
        if a.by == "weefam":  # (weefam, protein) pairs, distinct
            pairs.append(np.unique(wees[np.searchsorted(wins, o["window"][k])] * len(seqs) + prot))
        del o, k, prot, b
    s, e = merge_intervals(np.concatenate(ss), np.concatenate(es))
    del ss, es
    mp_ = np.searchsorted(base, s, "right") - 1
    occ = np.c_[mp_, s - base[mp_] + 1, e - base[mp_]]  # protein, lo, hi (1-based): sorted by protein
    G.update(seq=seqs, mp=occ[:, 0], mlo=occ[:, 1], mhi=occ[:, 2])
    groups, cur = [], None
    cl = np.zeros(len(names), np.int64)
    for ln in open(a.clusters):
        r, m = ln.split()
        if r != cur:
            groups.append((r, []))
            cur = r
        if m in gid:
            groups[-1][1].append(gid[m])
            cl[gid[m]] = len(groups) - 1
    G["cl"] = cl
    G["features"] = a.features
    G.update(methods=a.methods.split(","), prefilter=a.prefilter, save_hmm=a.save_hmm, extra_bits=a.extra_bits,
             min_pair_edges=a.min_pair_edges)
    if a.masked:  # the proteins with covered residues as X: what a later stage's SEARCH sees
        with open(a.masked, "w") as f:
            for g, (n, s) in enumerate(zip(names, seqs)):
                x, y = np.searchsorted(occ[:, 0], [g, g + 1])
                if x < y:
                    c = np.frombuffer(s.encode(), np.uint8).copy()
                    for lo, hi in occ[x:y, 1:]:
                        c[lo - 1:hi] = ord("X")
                    s = c.tobytes().decode()
                f.write(f">{n}\n{s}\n")
    if a.by == "weefam":  # C3c: the proteins a weefam occurs in, whatever their 30% group
        pairs = np.unique(np.concatenate(pairs))
        w, prot = pairs // len(seqs), pairs % len(seqs)
        del pairs
        o = np.lexsort((wf.h53(prot), w))  # each weefam's proteins by hash: its first CAP are the ones kept
        w, prot = w[o], prot[o]
        del o
        st = np.r_[0, np.flatnonzero(np.diff(w)) + 1, len(w)]
        size = np.diff(st)
        k = (size >= a.min_members) & (len(w) > 0)
        # only the kept proteins become Python lists (a dense rung has 10^8+ weefam-protein pairs)
        groups = [(f"wee{w[s0]}", prot[s0:s0 + min(n, CAP)].tolist()) for s0, n in zip(st[:-1][k], size[k])]
    groups = [(r, np.asarray(g)[np.argsort(wf.h53(g), kind="stable")][:CAP].tolist()) for r, g in groups
              if len(g) >= a.min_members]
    groups.sort(key=lambda g: -len(g[1]))
    if a.groups:  # every n-th by size, so a subset keeps the size spread
        groups = groups[::max(1, len(groups) // a.groups)][:a.groups]
    print(f"{len(groups):,} groups of >= {a.min_members} members; mask: {len(occ):,} covered intervals from {len(wins):,} "
          f"accepted weefams' windows", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gcols = ["rep", "members", "with_segments", "clusters", "uncovered", "pieces", "edges", "pairs", *FILTERS,
             "new_msa", "new_pieces", "new_both",
             "t_msa", "t_pieces_align", "t_pieces"]
    ccols = ["name", "rep", "method", "members", "clusters", "residues", "train", "test", "M", "recall", "passed",
             "rec_region", "rec_train", "decoy_max", "info"]
    hfs = {m: open(out / f"{a.save_hmm}_{m}.hmm", "wb") for m in G["methods"]} if a.save_hmm else {}
    with mp.get_context("fork").Pool(a.procs) as pool, open(out / "groups.tsv", "w") as fg, \
            open(out / "candidates.tsv", "w") as fc:
        fg.write("\t".join(gcols) + "\n")
        fc.write("\t".join(ccols) + "\n")
        for n, (g, rows) in enumerate(pool.imap_unordered(one, groups, chunksize=1), 1):
            fg.write("\t".join(",".join(f"{x:.4g}" for x in v) if isinstance(v := g.get(c, ""), tuple) else str(v)
                                for c in gcols) + "\n")
            fc.writelines("\t".join(str(r.get(c, "")) for c in ccols) + "\n" for r in rows)
            for r in rows:
                if "hmm" in r:  # a name of its own: method, group, candidate
                    hfs[r["method"]].write(r["hmm"].replace(b"NAME  m\n", f"NAME  {r['name']}\n".encode(), 1))
            if n % 100 == 0:
                print(f"{n:,} groups", flush=True)


def selftest():
    c = np.zeros(200, bool)
    c[60:100] = True
    assert segments(c) == [(0, 60), (100, 200)]
    c[30:60] = True
    assert segments(c) == [(100, 200)]  # 30 uncovered residues: too short
    assert pieces(0, 45) == [0] and pieces(0, 50) == [0]
    assert pieces(0, 120) == [0, 25, 50, 70]  # the last piece ends at the segment's end
    assert pieces(100, 200) == [100, 125, 150]
    rng = np.random.default_rng(0)
    par, ref = np.arange(300), list(range(300))
    for _ in range(200):
        x = rng.integers(0, 300, rng.integers(1, 4))
        merge(par, x)
        for y in x[1:]:  # list union-find as the reference
            a, b = int(x[0]), int(y)
            while ref[a] != a: a = ref[a]
            while ref[b] != b: b = ref[b]
            ref[b] = a
    lab = roots(par, np.arange(300))
    def top(i):
        while ref[i] != i: i = ref[i]
        return i
    same = lambda f: {(i, j) for i in range(300) for j in range(i) if f(i) == f(j)}
    assert same(lambda i: lab[i]) == same(top)
    print("propose ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--faa")
    ap.add_argument("--clusters")
    ap.add_argument("--run", help="a weefams-local directory: occ_0_*_*.npz, weefams.chain.npz")
    ap.add_argument("--out")
    ap.add_argument("--min-members", type=int, default=10)
    ap.add_argument("--by", choices=("cluster", "weefam"), default="cluster",
                    help="groups: 30%% clusters, or the proteins each accepted weefam occurs in (C3c)")
    ap.add_argument("--features", type=int, default=0,
                    help="pseudo-alignment test: about this many random non-edge pairs per piece-query sample")
    ap.add_argument("--groups", type=int, default=0, help="this many groups, spread over the sizes (0: all)")
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--methods", default="msa,pieces")
    ap.add_argument("--prefilter", help="a k-mer rule a piece pair must pass to be aligned, e.g. d3>=2 (s3, d3, r4, d4r)")
    ap.add_argument("--save-hmm", choices=("passed", "failed", "all"),
                    help="<passed|failed>_<method>.hmm: the testable candidates the gate passed, or failed")
    ap.add_argument("--extra-bits", type=float, default=0, help="stricter edges: this many bits over E <= 1")
    ap.add_argument("--min-pair-edges", type=int, default=1,
                    help="stricter linkage: an edge counts only if its two proteins share this many edges")
    ap.add_argument("--masked", help="write the proteins here, covered residues as X")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    selftest() if a.selftest else main(a)
