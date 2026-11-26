"""Length-preserving vertical merges, with a per-profile cut score from decoys.

Usage: uv run python explore/fixedlen.py run      # writes data/phase4/fixedlen.pkl
       uv run python explore/fixedlen.py report

Vertical tree as explore/vertical.py (windows of different profiles on the same residues). A node's
members: per protein, its windows' occurrences, overlapping ones grouped. Two ways to build a node:
- hull (the pipeline now): each member is the union of its occurrences, so the profile grows with
  the offsets between merged windows;
- fixed: each member is W residues centred on the median centre of its occurrences (the
  pseudo-merge: positions only, no profile), aligned with FAMSA and built with exactly W match
  columns (hand architecture, RF = the W most-occupied alignment columns).
Each profile is searched on its members' proteins, OTHERS random real proteins and DECOYS reversed
random proteins. Cut score GA = max(top decoy domain score, the score at E = 0.01 at Z_DB proteins
from the profile's own calibration). Scored: profile length, members recovered at GA (the
pseudo-merge's members the real profile keeps), other proteins above GA per member.
"""

import csv
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import os
import pickle
from collections import Counter
import sys
from pathlib import Path

import numpy as np
import pyfamsa
import pyhmmer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phase4"))
sys.path.insert(0, str(ROOT / "explore"))
import segtree as st  # noqa: E402
from boundaries import ALPH, OUT, aligner, build_model, proteins  # noqa: E402
from context import domain_sets  # noqa: E402
from vertical import vertical_counts  # noqa: E402
from weefams import AA, BG, balanced_cut as _bc, build_trim as _bt  # noqa: E402,F401

W = st.W
HMAX, PER_BIN, MAX_MEMBERS, MAX_POOL, LEAF_MEMBERS = 0.95, 60, 300, 1000, 100
DECOYS, OTHERS, Z_DB = 20_000, 5_000, 1e9
BINS = ((2, 2), (3, 5), (6, 20), (21, 100), (101, 10**9))
LENGTHS = (40, 50, 60, 80)
COSTS = (1, 10, 100)  # false-positive cost in missed members
PROCS = max(1, (os.cpu_count() or 2) - 1)
SUF = "" if (W, st.STEP) == (40, 20) else f"_w{W}s{st.STEP}"
TREE, RES = OUT / f"vertical_tree{SUF}.pkl", OUT / f"fixedlen{SUF}.pkl"
G = {}


def build_trim(seqs, by="occ", width=W):  # phase4/weefams.py, with this script's defaults
    return _bt(seqs, by=by, width=width)


def balanced_cut(train_best, n_members, lam, tau, dec_scores, n_dec, c, z=None):
    return _bc(train_best, n_members, lam, tau, dec_scores, n_dec, c, Z_DB if z is None else z)


def names():
    """Protein ids of segments.pkl (replays segtree.hits' protein draw)."""
    info = pickle.load(open(OUT / "info.pkl", "rb"))
    has, pair_prots = domain_sets()
    rng = np.random.default_rng(0)
    fams = {f for m in info for f in (m["family"] if m["kind"] == "split" else [m["family"]])}
    wanted = set()
    for f in sorted(fams):
        ps = sorted(has[f])
        wanted.update(rng.choice(ps, min(st.PER_FAM, len(ps)), replace=False))
    for m in info:
        if m["kind"] == "split":
            wanted.update(pair_prots[m["family"]])
    seqs = proteins(wanted)
    return sorted(seqs), seqs


def vtree(segs, occ):
    if TREE.exists():
        return pickle.load(open(TREE, "rb"))
    n = len(segs)
    mid = np.unique([s[0] for s in segs], return_inverse=True)[1]
    nsize = np.bincount(occ[:, 0], minlength=n).astype(np.float32)
    C = vertical_counts(occ, n, mid)
    J = C / np.maximum(nsize[:, None] + nsize[None] - C, 1)
    del C
    np.fill_diagonal(J, 1)
    V = st.linkage((1 - J).astype(np.float32), "average")
    pickle.dump(V, open(TREE, "wb"))
    return V


def sample_nodes(V, n, segs, rng):
    """Window lists of up to PER_BIN merges per size bin, height < HMAX, >= 2 profiles."""
    par, size = list(range(n)), [1] * n

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    order = sorted(range(len(V)), key=lambda k: V[k][2])
    sz = {}
    for k in order:
        a, b, h = V[k]
        if h >= HMAX:
            break
        ra, rb = find(a), find(b)
        par[rb] = ra
        size[ra] += size[rb]
        sz[k] = size[ra]
    pick = set()
    for lo, hi in BINS:
        ks = [k for k, s in sz.items() if lo <= s <= hi]
        pick.update(rng.choice(ks, min(PER_BIN, len(ks)), replace=False).tolist())
    # registration: each cluster keeps a frame; per window the offset of its centre, per protein the
    # origin. A merge shifts the smaller cluster into the larger one's frame by the median origin
    # difference over shared proteins.
    occ, bounds = G["occ"], G["bounds"]
    par, mem, out = list(range(n)), {i: [i] for i in range(n)}, []
    off = {i: {i: 0.0} for i in range(n)}
    org = {}
    for i in range(n):
        r = occ[bounds[i]:bounds[i + 1]]
        org[i] = dict(zip(r[::-1, 1].tolist(), ((r[::-1, 2] + r[::-1, 3]) / 2).tolist()))
    for k in order:
        a, b, h = V[k]
        if h >= HMAX:
            break
        ra, rb = find(a), find(b)
        big, small = (ra, rb) if len(org[ra]) >= len(org[rb]) else (rb, ra)
        ob, os_ = org.pop(big), org.pop(small)
        shared = [q for q in os_ if q in ob]
        d = float(np.median([os_[q] - ob[q] for q in shared])) if shared else 0.0
        for q, v in os_.items():
            ob.setdefault(q, v - d)
        fb, fs = off.pop(big), off.pop(small)
        fb.update({w: v + d for w, v in fs.items()})
        par[rb] = ra
        org[ra], off[ra] = ob, fb
        mem[ra] += mem.pop(rb)
        if k in pick and len({segs[i][0] for i in mem[ra]}) > 1:
            out.append((h, list(mem[ra]), dict(fb)))
    return out


def members(wins, occ, bounds):
    """(protein, lo, hi, centre) per group of overlapping occurrences of the node's windows."""
    rows = np.concatenate([occ[bounds[w]:bounds[w + 1]] for w in wins])
    rows = rows[np.lexsort((rows[:, 2], rows[:, 1]))]
    out, cur = [], None
    for p, lo, hi in rows[:, 1:]:
        if cur and cur[0] == p and lo <= cur[2]:
            cur[2] = max(cur[2], hi)
            cur[3].append((lo + hi) / 2)
        else:
            cur and out.append(cur)
            cur = [p, lo, hi, [(lo + hi) / 2]]
    cur and out.append(cur)
    return [(int(p), int(lo), int(hi), float(np.median(c))) for p, lo, hi, c in out]


def fixed_seg(c, L, width=W):
    s = int(round(c - width / 2 + 0.5))
    s = min(max(s, 1), max(L - width + 1, 1))
    return s, min(s + width - 1, L)


def build_fixed(seqs):
    """FAMSA alignment of W-residue segments; exactly W match columns (the most occupied)."""
    msa = aligner().align(
        [pyfamsa.Sequence(f"s{i}".encode(), s.encode()) for i, s in enumerate(seqs)])
    rows = [m.sequence.decode() for m in msa]
    occ = np.array([[ch != "-" for ch in r] for r in rows]).sum(0)
    keep = np.sort(np.argsort(-occ, kind="stable")[:W])
    rf = np.full(len(occ), ".")
    rf[keep] = "x"
    text = pyhmmer.easel.TextMSA(name="m", sequences=[
        pyhmmer.easel.TextSequence(name=f"s{i}", sequence=r) for i, r in enumerate(rows)])
    text.reference = "".join(rf)
    b = pyhmmer.plan7.Builder(ALPH, architecture="hand")
    hmm, _, _ = b.build_msa(text.digitize(ALPH), pyhmmer.plan7.Background(ALPH))
    return hmm


def _score(hmm, member_rows):
    """GA and the members / others found at GA."""
    prot = sorted({m[0] for m in member_rows})
    if len(prot) > MAX_POOL:
        prot = sorted(prot, key=lambda p: hkey(p) & (2**63 - 1))[:MAX_POOL]  # independent of train()
    keep = set(prot)
    pool = [G["dig"][p] for p in prot] + G["decoys"] + G["others"]
    kind = np.r_[np.zeros(len(prot)), np.ones(len(G["decoys"])), np.full(len(G["others"]), 2)]
    idx = {nm: i for i, nm in enumerate([G["names"][p] for p in prot] + G["decoy_names"] + G["other_names"])}
    pl = pyhmmer.plan7.Pipeline(ALPH, T=0, domT=0, Z=len(pool), domZ=len(pool))
    hits = pl.search_hmm(hmm, pyhmmer.easel.DigitalSequenceBlock(ALPH, pool))
    e = hmm.evalue_parameters
    s_e = e.f_tau + np.log(Z_DB / 0.01) / e.f_lambda
    dom = []  # (kind, pool index, score, env_from, env_to)
    for h in hits:
        i = idx[h.name]
        for d in h.domains:
            dom.append((kind[i], i, d.score, d.env_from, d.env_to))
    dec = max([d[2] for d in dom if d[0] == 1], default=0.0)
    ga = max(dec, s_e)
    pos = {p: k for k, p in enumerate(prot)}
    want = [m for m in member_rows if m[0] in keep and not train(m[0])]  # held-out members only
    best = np.zeros(len(want))  # best member score on its own region
    env = [None] * len(want)
    for j, (p, lo, hi, _) in enumerate(want):
        for k, i, sc, a, b in dom:
            if k == 0 and i == pos[p] and min(hi, b) - max(lo, a) + 1 >= 0.5 * (hi - lo + 1) and sc > best[j]:
                best[j], env[j] = sc, (a, b)
    found = int((best >= ga).sum())
    # balanced cuts: training members' best scores against expected false positives at Z_DB
    tr_best = np.zeros(len(member_rows))
    for j, (p, lo, hi, _) in enumerate(member_rows):
        if p in pos and train(p):
            for k, i, sc, a, b in dom:
                if k == 0 and i == pos[p] and min(hi, b) - max(lo, a) + 1 >= 0.5 * (hi - lo + 1):
                    tr_best[j] = max(tr_best[j], sc)
    tr_best = tr_best[[train(m[0]) and m[0] in pos for m in member_rows]]
    dec_sc = np.array([d[2] for d in dom if d[0] == 1])
    bal = {}
    for c in COSTS:
        for src, ds in (("dec", dec_sc), ("cal", None)):
            t, fp = balanced_cut(tr_best, len(member_rows), e.f_lambda, e.f_tau, ds, len(G["decoys"]), c)
            bal[f"{src}{c}"] = (t, float((best >= t).mean()) if len(best) else 0.0, fp)
    # Pfam boundaries of the found members' hits: residues outside the most-overlapped Pfam
    # envelope, and whether a second Pfam domain is overlapped by >= 10 residues
    outside, two, nopfam = [], [], 0
    for j, (p, *_rest) in enumerate(want):
        if best[j] < ga:
            continue
        a, b = env[j]
        ov = sorted((min(b, y) - max(a, x) + 1 for x, y, _ in G["pfam"].get(p, ())), reverse=True)
        if not ov or ov[0] <= 0:
            nopfam += 1
            continue
        outside.append((b - a + 1) - ov[0])
        two.append(len(ov) > 1 and ov[1] >= 10)
    other = len({i for k, i, sc, *_ in dom if k == 2 and sc >= ga})
    top = max([d[2] for d in dom if d[0] == 0], default=0.0)
    return dict(bal=bal, wp=[m[0] for m in want], outside=np.array(outside), two=np.array(two, bool), nopfam=nopfam, M=hmm.M, ga=ga, decoy=dec, s_e=s_e, recall=found / max(len(want), 1),
                other=other, top=top, n=len(want), best=best,
                ident=float(hmm.mean_match_relative_entropy(pyhmmer.plan7.Background(ALPH))))


def hkey(p):
    return (int(p) * 0x9E3779B97F4A7C15) % 2**64


def train(p):
    """Half the proteins (by hash) may train profiles; recall is measured on the other half."""
    return hkey(p) >> 63 == 0


def leaf_profile(w):
    """A W-column profile rebuilt from window w's own training occurrences (cached per worker)."""
    if w not in G["leaf"]:
        r = G["occ"][G["bounds"][w]:G["bounds"][w + 1]]
        r = sorted((x for x in r.tolist() if train(x[1])), key=lambda x: hkey(x[1]))[:LEAF_MEMBERS]
        seqs = G["seqs"]
        segs_ = [seqs[p][a - 1:b] for _, p, lo, hi in r for a, b in [fixed_seg((lo + hi) / 2, len(seqs[p]))]]
        G["leaf"][w] = (np.asarray(build_fixed(segs_).match_emissions)[1:W + 1, :20].copy(), len(r)) \
            if len(segs_) >= 2 else (None, 0)
    return G["leaf"][w]


def registered(wins, off, occ, bounds):
    """Members in the node's frame: W residues around the core (the occurrence-weighted median
    window offset); groups with no occurrence within 0.3 W of the core are dropped."""
    rows = np.concatenate([occ[bounds[w]:bounds[w + 1]] for w in wins])
    o = np.array([off[w] for w in rows[:, 0]])
    core = float(np.median(o))
    srt = np.lexsort((rows[:, 2], rows[:, 1]))
    rows, o = rows[srt], o[srt]
    out, cur = [], None
    for (w, p, lo, hi), x in zip(rows, o):
        c = (lo + hi) / 2
        if cur and cur[0] == p and lo <= cur[2]:
            cur[2] = max(cur[2], hi)
            cur[3].append((c, x))
        else:
            cur and out.append(cur)
            cur = [p, lo, hi, [(c, x)]]
    cur and out.append(cur)
    res = []
    for p, lo, hi, cx in out:
        if min(abs(x - core) for _, x in cx) <= 0.3 * W:
            res.append((int(p), float(np.median([c - x for c, x in cx])) + core))
    spread = float(np.percentile(o, 90) - np.percentile(o, 10))
    return res, spread, core


def count_merge(template, wins, off, core, source):
    """No alignment: per-window W-column emissions, shifted into the node frame by their offsets and
    averaged with weights. Transitions and calibration are borrowed from template (pyhmmer has no
    calibration call): ponytail, re-calibrate (hmmsim tail fit) if the cut must be right to < 1 bit."""
    em, wt = np.zeros((W, 20)), np.zeros(W)
    for w in wins:
        e, x = source(w)
        if e is None or x == 0:
            continue
        sh = int(round(core - off[w]))
        j = np.arange(W)
        ok = (j + sh >= 0) & (j + sh < W)
        em[j[ok]] += x * e[j[ok] + sh]
        wt[j[ok]] += x
    em = np.where(wt[:, None] > 0, em / np.maximum(wt, 1e-9)[:, None], BG)
    h = template.copy()
    np.asarray(h.match_emissions)[1:W + 1, :20] = em / em.sum(1, keepdims=True)
    h.set_composition()
    return h


def _node(job):
    h, wins, off = job
    rows = members(wins, G["occ"], G["bounds"])
    seqs = G["seqs"]
    tr = sorted((k for k in range(len(rows)) if train(rows[k][0])), key=lambda k: hkey(rows[k][0]))[:MAX_MEMBERS]
    hull = [seqs[rows[k][0]][rows[k][1] - 1:rows[k][2]] for k in tr]
    reg, spread, core = registered(wins, off, G["occ"], G["bounds"])
    reg_rows = [(p, *fixed_seg(c, len(seqs[p])), c) for p, c in reg]
    rk = sorted((k for k in range(len(reg_rows)) if train(reg_rows[k][0])), key=lambda k: hkey(reg_rows[k][0]))[:MAX_MEMBERS]
    top, k = Counter(G["lab"][w] for w in wins).most_common(1)[0]
    out = {"kind": "Pfam" if top is not None and str(top).startswith("PF") and k >= len(wins) / 2 else "flank/unlabelled",
           "h": h, "nwin": len(wins), "nmem": len(rows), "spread": spread, "kept": len(reg_rows) / len(rows),
           "span": float(np.median([r[2] - r[1] + 1 for r in rows]))}
    if len(tr) < 2 or len(rk) < 2:
        return out
    out["hull"] = _score(build_model(hull), rows)
    out["fixed"] = _score(build_trim(hull), rows)
    out["re"] = _score(build_trim(hull, by="re"), rows)
    reg_hmm = build_fixed([seqs[reg_rows[k][0]][reg_rows[k][1] - 1:reg_rows[k][2]] for k in rk])
    out["reg"] = _score(reg_hmm, reg_rows)
    # longer profiles: each member padded to L residues around its centre, the L most informative
    # contiguous match columns kept (fewer if the alignment has fewer match columns)
    for L in LENGTHS:
        rows_l = [(p, *fixed_seg(c, len(seqs[p]), L), c) for p, c in reg]
        out[f"pad{L}"] = _score(build_trim([seqs[rows_l[k][0]][rows_l[k][1] - 1:rows_l[k][2]] for k in rk],
                                           by="re", width=L), rows_l)
    occs = lambda w: G["bounds"][w + 1] - G["bounds"][w]  # noqa: E731
    out["cnt_orig"] = _score(count_merge(reg_hmm, wins, off, core, lambda w: (G["leaf_em"][w], occs(w))), reg_rows)
    out["cnt"] = _score(count_merge(reg_hmm, wins, off, core, leaf_profile), reg_rows)
    out["cnt1"] = _score(count_merge(reg_hmm, wins, off, core, lambda w: (leaf_profile(w)[0], 1)), reg_rows)
    return out


def run(_):
    d = pickle.load(open(st.SEG, "rb"))
    segs, occ = d["segs"], d["occ"]
    n = len(segs)
    occ = occ[np.argsort(occ[:, 0], kind="stable")]
    bounds = np.searchsorted(occ[:, 0], np.arange(n + 1))
    nm, seqd = names()
    assert len(nm) == d["n_prot"], (len(nm), d["n_prot"])
    seqs = [seqd[p] for p in nm]
    V = vtree(segs, occ)
    with pyhmmer.plan7.HMMFile(OUT / "models.hmm") as f:
        em = {(h.name.decode() if isinstance(h.name, bytes) else h.name): np.asarray(h.match_emissions)[:, :20].copy()
              for h in f}
    leaf_em = [em[m][a:b + 1] for m, a, b in segs]
    rng = np.random.default_rng(1)
    info = pickle.load(open(OUT / "info.pkl", "rb"))
    pid = {q: i for i, q in enumerate(nm)}
    pfam = {}
    for r in csv.DictReader(open(ROOT / "data" / "phase0" / "domains.tsv"), delimiter="\t"):
        if r["protein"] in pid:
            pfam.setdefault(pid[r["protein"]], []).append((int(r["env_from"]), int(r["env_to"]), r["acc"]))
    G.update(pfam=pfam, occ=occ, bounds=bounds, leaf_em=leaf_em, leaf={}, lab=st.labels(segs, info))
    dig = [pyhmmer.easel.TextSequence(name=p, sequence=s).digitize(ALPH) for p, s in zip(nm, seqs)]
    pick = rng.choice(len(nm), DECOYS + OTHERS, replace=False)
    decoys = [pyhmmer.easel.TextSequence(name=f"rev_{nm[p]}", sequence=seqs[p][::-1]).digitize(ALPH)
              for p in pick[:DECOYS]]
    G.update(occ=occ, bounds=bounds, seqs=seqs, dig=dig, names=nm, decoys=decoys,
             decoy_names=[f"rev_{nm[p]}" for p in pick[:DECOYS]],
             others=[dig[p] for p in pick[DECOYS:]], other_names=[nm[p] for p in pick[DECOYS:]])
    nodes = sample_nodes(V, n, segs, rng)
    print(f"{n:,} windows, {len(V):,} vertical merges, {len(nodes)} sampled nodes", flush=True)
    res = []
    with ProcessPoolExecutor(PROCS, mp_context=mp.get_context("fork")) as pool:  # raises if a worker dies; Pool hangs
        for k, r in enumerate(pool.map(_node, nodes)):
            res.append(r)
            if (k + 1) % 25 == 0:
                print(f"{k + 1} nodes", flush=True)
    pickle.dump(res, open(RES, "wb"))


def report(_):
    res = [r for r in pickle.load(open(RES, "rb")) if "cnt" in r and r["hull"]["n"] > 0]
    ms = (("hull", "hull"), ("fixed", "trim occ"), ("re", "trim RE"), ("reg", "reg"), ("cnt_orig", "count, orig."),
          ("cnt", "count")) + tuple(
        (f"pad{L}", f"padded {L}") for L in LENGTHS)
    print(f"{len(res)} nodes (W = {W}); GA = max(top of {DECOYS:,} reversed decoys, E = 0.01 at Z = {Z_DB:.0e}).")
    print("Median recall of held-out members (proteins never used to build) at the profile's own GA [share of nodes < 0.5]")
    print(f"{'node kind':17} {'windows':>7} {'nodes':>5} " + " ".join(f"{t:>14}" for _, t in ms))
    for kind in ("Pfam", "flank/unlabelled"):
        for lo, hi in ((2, 5), (6, 20), (21, 10**9)):
            b = [r for r in res if r["kind"] == kind and lo <= r["nwin"] <= hi]
            if not b:
                continue
            cells = []
            for m, _ in ms:
                x = np.array([r[m]["recall"] for r in b])
                cells.append(f"{np.median(x):.2f} [{(x < .5).mean():.2f}]")
            print(f"{kind:17} {f'{lo}-{hi}' if hi < 1e9 else f'{lo}+':>7} {len(b):5} " + " ".join(f"{c:>14}" for c in cells))
    print(f"{'':31}" + " ".join(f"{t:>14}" for _, t in ms))
    for k, name in (("M", "length"), ("ga", "GA bits"), ("decoy", "top decoy"), ("top", "best member"),
                    ("other", "others above GA")):
        print(f"{'median ' + name:31}" + " ".join(f"{np.median([r[m][k] for r in res]):14.1f}" for m, _ in ms))
    print("\nPfam boundaries of found held-out members' hits (pooled over nodes): median residues outside the "
          "main Pfam envelope; share >= 10 outside; share overlapping a 2nd Pfam domain by >= 10; share on no Pfam")
    for kind in ("Pfam", "flank/unlabelled"):
        b = [r for r in res if r["kind"] == kind]
        print(f"{kind:17}")
        for m, t in ms:
            o = np.concatenate([r[m]["outside"] for r in b])
            tw = np.concatenate([r[m]["two"] for r in b])
            nf = sum(r[m]["nopfam"] for r in b)
            tot = len(o) + nf
            print(f"  {t:14} hits {tot:6}  outside median {np.median(o) if len(o) else 0:5.0f}  >=10 out "
                  f"{(o >= 10).mean() if len(o) else 0:.2f}  2nd Pfam {tw.mean() if len(tw) else 0:.2f}  "
                  f"no Pfam {nf / max(tot, 1):.2f}")
    print("\nBalanced cut (min missed members + c x expected false positives at Z_DB), chosen on training "
          "members; held-out recall; decoy tail = max(HMMER calibration, reversed decoys) vs calibration only")
    for m, t in ms:
        if "bal" not in res[0][m]:
            continue
        cells = []
        for c in COSTS:
            g = np.median([r[m]["bal"][f"dec{c}"][0] for r in res])
            rc = np.median([r[m]["bal"][f"dec{c}"][1] for r in res])
            fp = np.median([r[m]["bal"][f"dec{c}"][2] for r in res])
            dg = np.median([abs(r[m]["bal"][f"dec{c}"][0] - r[m]["bal"][f"cal{c}"][0]) for r in res])
            cells.append(f"c{c}: cut {g:.1f} recall {rc:.2f} FP {fp:.2g} |cal-dec| {dg:.2f}")
        print(f"  {t:14} E-bound recall {np.median([r[m]['recall'] for r in res]):.2f}; " + "; ".join(cells))
    print("pairwise wins (recall higher by > 0.05) over hull, Pfam nodes: " + ", ".join(
        f"{t} {np.mean([r[m]['recall'] > r['hull']['recall'] + .05 for r in res if r['kind'] == 'Pfam']):.2f}/"
        f"{np.mean([r[m]['recall'] < r['hull']['recall'] - .05 for r in res if r['kind'] == 'Pfam']):.2f}"
        for m, t in ms[1:]) + " (better/worse)")


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]](None)
