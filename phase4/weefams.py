"""Weefams (Window-Extracted Elementary families): short profiles from the vertical tree.

Production logic used by stages.py (vtree, wextract, wbuild, wcollect); docs/weefams.md describes
the method. Validated in explore/fixedlen.py, explore/shortfams.py, explore/weecost.py.

- members: per protein, the node's windows' occurrences, overlapping ones grouped: hull (lo, hi);
- sample: a coordinated bottom-k of proteins by hash (the same proteins for every node), split
  into training and held-out by an independent hash bit;
- build_trim: FAMSA (no refinement) of the training hulls with CONTEXT residues each side; the
  contiguous match columns of the best segment of (information - RE_T), WIDTH limits; hmmbuild hand
  architecture with ERE bits per column (HMMER's default thins long models: ~55 bits per model);
- e_cut: the cut from HMMER's calibrated tail alone, E_CUT false positives over z proteins (the same
  for any alignment length, so for any read length);
- self-recall: held-out members found at the cut, each scored as one READ-residue fragment of its
  span (read units); a merge whose weefam recalls < SELF_MIN falls back to its children, and one below
  MERGE_CMP gives way to its accepted children if together they find more of its held-out fragments.
Chosen by the read-level test (explore/readtest.py, docs/phase4.md "Read-level test"). balanced_cut
(missed members + c x false positives) is the earlier cut, still used by explore/.

Self-check: uv run python phase4/weefams.py
"""

import sys
from pathlib import Path

import numpy as np
import pyfamsa
import pyhmmer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from boundaries import ALPH, aligner  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "segjoin"))

AA = "ACDEFGHIKLMNPQRSTVWY"
BG = np.array(pyhmmer.plan7.Background(ALPH).residue_frequencies)[:20]
MIX = 0x9E3779B97F4A7C15
K_MEMBERS = 600     # bottom-k proteins per window and per node (about half train, half held out)
MIN_TRAIN = 5       # fewer training members: no weefam
SELF_MIN = 0.5      # held-out recall a merge's weefam needs, else its children are tried
MERGE_CMP = 0.8     # a merge passing below this is compared with its children; the better is kept (R6)
PROV_MIN = 0.2      # a rejected single window recalling >= this is kept as a provisional weefam (recruited later)
PROV_MEMBERS = 3    # a single window too small to test, with >= this many members, is built untested, provisional
LOWC_BITS = 3.3     # a member region of lower residue entropy is compositionally biased; no provisional weefam if
                    # half its members' are
COST_C = 10.0       # one expected false positive = COST_C missed members
Z_CUT = 1e9         # proteins the cut is set for (the target database)
HCUT = 0.95         # candidate weefams: maximal vertical-tree nodes below this height
RE_T = 0.59         # bits per column: HMMER's entropy-weighting target, the variable-width trim
WIDTH = (40, 100)   # weefam columns: below ~40 a ~31-bit cut isn't reached reliably
CONTEXT = 25        # training context per side (<= W / 2, what wextract stores)
ERE = 1.1           # bits per column the build is weighted to (the 50-column default build's median)
E_CUT = 0.01        # false positives expected at the cut over z proteins
READ = 50           # aa: self-recall fragment length (150 nt)


def h53(p):
    """The coordinated sampling hash (segjoin's): top 53 bits of p x MIX."""
    return (np.asarray(p, np.uint64) * np.uint64(MIX)) >> np.uint64(11)


def is_train(p):
    """Training half: bit 5 of p x MIX, which h53 drops (independent of the sample order)."""
    return ((np.asarray(p, np.uint64) * np.uint64(MIX)) >> np.uint64(5)) & np.uint64(1) == 0


def group_members(rows):
    """rows: (window, protein, lo, hi). Returns (protein, lo, hi) per group of overlapping
    occurrences on a protein (hull)."""
    rows = rows[np.lexsort((rows[:, 2], rows[:, 1]))]
    out = []
    for _, p, lo, hi in rows:
        if out and out[-1][0] == p and lo <= out[-1][2]:
            out[-1][2] = max(out[-1][2], hi)
        else:
            out.append([int(p), int(lo), int(hi)])
    return out


def column_stats(rows, match, side=None, prior=2.0):
    """Information of an alignment's match columns from counts alone (no HMM). Members carry Henikoff's
    position-based weights (mean 1); the background q is the rows' own residue composition, so compositional bias
    carries no information. Returns (loo, js):
    loo: the median over members of their mean bits per residue at the match columns, log2 p(x) / q(x), p from the
    column's counts with that member left out (prior pseudocounts spread as q): a count-based self-recall proxy;
    js: with side (per row 0 left child, 1 right, 2 both), the mean over columns of the generalised Jensen-Shannon
    divergence of the two children's columns, weighted by their members' weights, in bits: what a merge loses."""
    aa = np.frombuffer(AA.encode(), np.uint8)
    arr = np.frombuffer("".join(rows).encode(), np.uint8).reshape(len(rows), -1)
    q = (arr[..., None] == aa).sum((0, 1)) + 1.0
    q /= q.sum()
    one = arr[:, match][..., None] == aa  # members x columns x 20
    cnt = one.sum(0)
    kinds = (cnt > 0).sum(1)
    w = (one / np.maximum(kinds[:, None] * cnt, 1)).sum((1, 2))
    w = w * (w > 0).sum() / max(w.sum(), 1e-12)
    c = (one * w[:, None, None]).sum(0)  # weighted counts, columns x 20
    has = one.any(2)
    x = one.argmax(2)
    p = (c[np.arange(len(match)), x] - w[:, None] + prior * q[x]) / (c.sum(1) - w[:, None] + prior)
    bits = np.where(has, np.log2(np.maximum(p, 1e-12) / q[x]), 0.0)
    ok = has.sum(1) > 0
    loo = float(np.median(bits[ok].sum(1) / has[ok].sum(1))) if ok.any() else float("nan")
    if side is None:
        return loo, float("nan")
    side = np.asarray(side)
    cl = (one * (w * np.isin(side, (0, 2)))[:, None, None]).sum(0)
    cr = (one * (w * np.isin(side, (1, 2)))[:, None, None]).sum(0)
    pl = (cl + prior * q) / (cl.sum(1, keepdims=True) + prior)
    pr = (cr + prior * q) / (cr.sum(1, keepdims=True) + prior)
    a = cl.sum() / max(cl.sum() + cr.sum(), 1e-12)
    m = a * pl + (1 - a) * pr
    js = a * (pl * np.log2(pl / m)).sum(1) + (1 - a) * (pr * np.log2(pr / m)).sum(1)
    return loo, float(js.mean())


def build_trim(seqs, by="re", width=50, ere=None, spans=False, aln=False):
    """FAMSA alignment of the hull regions; match columns as hmmbuild's symfrac 0.5; keep the
    contiguous run of `width` match columns with the most residues (by="occ") or the most
    information (by="re": occupancy x relative entropy to the background, in bits).
    width (lo, hi): variable, the contiguous run maximising the sum of (information - RE_T),
    widened to lo or cut to hi by the same rule; width None: every match column (the hull).
    ere: hmmbuild's per-column relative entropy target (None: HMMER's default).
    spans: also return, per input sequence, the residues (1-based, inclusive) aligned between the
    weefam's first and last column, or (0, 0) if none.
    aln: also return (aligned rows, the weefam's match columns), for column_stats."""
    msa = aligner().align([pyfamsa.Sequence(f"s{i}".encode(), s.encode()) for i, s in enumerate(seqs)])
    rows = [m.sequence.decode() for m in msa]
    occ = np.array([[ch != "-" for ch in r] for r in rows]).sum(0)
    match = np.flatnonzero(occ >= 0.5 * len(rows))
    lo = hi = width
    if isinstance(width, tuple):
        lo, hi = width
    if width is not None and len(match) > lo:
        val = occ[match].astype(float)
        if by == "re" or lo != hi:
            aa = np.frombuffer(AA.encode(), np.uint8)
            arr = np.frombuffer("".join(rows).encode(), np.uint8).reshape(len(rows), -1)[:, match]
            cnt = (arr[..., None] == aa).sum(0) + 0.5
            f = cnt / cnt.sum(1, keepdims=True)
            val = occ[match] / len(rows) * (f * np.log2(f / BG)).sum(1)
        n = lo
        if lo != hi:  # best segment of val - RE_T (Kadane), its length clipped to [lo, hi]
            best, cur, start, seg = -np.inf, 0.0, 0, (0, 0)
            for i, v in enumerate(val - RE_T):
                if cur <= 0:
                    cur, start = 0.0, i
                cur += v
                if cur > best:
                    best, seg = cur, (start, i + 1)
            n = int(np.clip(seg[1] - seg[0], lo, min(hi, len(match))))
        run = np.convolve(val, np.ones(n), "valid")
        match = match[int(np.argmax(run)):][:n]
    rf = np.full(len(occ), ".")
    rf[match] = "x"
    text = pyhmmer.easel.TextMSA(name="m", sequences=[
        pyhmmer.easel.TextSequence(name=f"s{i}", sequence=r) for i, r in enumerate(rows)])
    text.reference = "".join(rf)
    hmm, _, _ = pyhmmer.plan7.Builder(ALPH, architecture="hand", **({"ere": ere} if ere else {})).build_msa(
        text.digitize(ALPH), pyhmmer.plan7.Background(ALPH))
    out = [hmm]
    if spans:
        res = np.frombuffer("".join(rows).encode(), np.uint8).reshape(len(rows), -1) != ord("-")
        pos = np.cumsum(res, 1)  # residue number at each column (of the last residue up to it)
        c0, c1 = match[0], match[-1]
        first = pos[:, c0] - res[:, c0] + 1  # first residue at or after column c0
        last = pos[:, c1]
        has = last >= first
        out.append([(int(a), int(b)) if h else (0, 0) for a, b, h in zip(first, last, has)])
    if aln:
        out.append((rows, match))
    return out[0] if len(out) == 1 else tuple(out)


def model_stats(hmm):
    """The built model's mean relative entropy per match column (bits) and its effective sequence count over its
    sequences: entropy weighting only lowers the count, so a ratio below 1 means the group held more than ERE bits."""
    return float(hmm.mean_match_relative_entropy(pyhmmer.plan7.Background(ALPH))), float(hmm.nseq_effective / hmm.nseq)


def balanced_cut(train_best, n_members, lam, tau, dec_scores=None, n_dec=0, c=COST_C, z=Z_CUT):
    """Cut t minimising (members missed) + c x (false positives expected over z proteins).
    Missed: the training members' share below t, times n_members. False positives: z times the
    larger of HMMER's calibrated tail exp(-lam (t - tau)) and the decoys' empirical tail (if given).
    Returns (t, expected false positives at t)."""
    t = np.arange(5.0, 120.0, 0.25)
    missed = n_members * (np.asarray(train_best)[:, None] < t).mean(0) if len(train_best) else np.zeros_like(t)
    p = np.minimum(1.0, np.exp(-lam * (t - tau)))
    if dec_scores is not None and len(dec_scores):
        p = np.maximum(p, (np.asarray(dec_scores)[:, None] >= t).sum(0) / n_dec)
    k = int(np.argmin(missed + c * z * p))
    return float(t[k]), float(z * p[k])


def entropy(s):
    """Shannon entropy (bits) of a sequence's amino-acid composition."""
    c = np.bincount(np.frombuffer(s.encode(), np.uint8), minlength=128)[np.frombuffer(AA.encode(), np.uint8)]
    p = c[c > 0] / max(c.sum(), 1)
    return float(-(p * np.log2(p)).sum())


def lowc(seqs):
    """At least half the sequences compositionally biased (below LOWC_BITS): the provisional rule, and PROFILE_BUILD's
    before the search."""
    return np.mean([entropy(s) < LOWC_BITS for s in seqs]) >= 0.5


def e_cut(lam, tau, z=Z_CUT, e=E_CUT):
    """The score at which e false positives are expected over z targets (HMMER's calibrated tail)."""
    return float(tau + np.log(z / e) / lam)


def read_fragments(regions, read=READ):
    """One read-length fragment per (seq, member start, member end), centred at a point of the
    member's span chosen from the sequence (deterministic); as regions (seq, 1, len)."""
    out = []
    for s, a, b in regions:
        c = int(np.random.default_rng(len(s) * 7919 + a).integers(a, b + 1))
        s0 = int(np.clip(c - read // 2, 1, max(1, len(s) - read + 1)))
        fr = s[s0 - 1:s0 - 1 + read]
        out.append((fr, 1, len(fr)))
    return out


def region_scores(hmm, regions):
    """Best domain score per region (seq, member start, member end within seq), the domain's
    envelope overlapping >= 50% of the member's span; 0 if none."""
    blk = pyhmmer.easel.DigitalSequenceBlock(ALPH, [
        pyhmmer.easel.TextSequence(name=str(i), sequence=s).digitize(ALPH) for i, (s, _, _) in enumerate(regions)])
    best = np.zeros(len(regions))
    for h in pyhmmer.plan7.Pipeline(ALPH, T=0, domT=0, Z=len(regions), domZ=len(regions)).search_hmm(hmm, blk):
        i = int(h.name)
        _, a, b = regions[i]
        for d in h.domains:
            if min(b, d.env_to) - max(a, d.env_from) + 1 >= 0.5 * (b - a + 1):
                best[i] = max(best[i], d.score)
    return best


def kmv(hashes, k):
    """Distinct-count estimate from a bottom-k sample of 53-bit hashes (exact if fewer than k)."""
    hs = np.sort(np.asarray(hashes, np.float64))
    return len(hs) if len(hs) < k else (k - 1) / (hs[k - 1] / 2.0 ** 53)


def member_thresh(win, prot, n, frac, k=K_MEMBERS):
    """Per window (win, prot: one occurrence each, of the protein sample, hash < frac), the hash
    threshold of its member sample: the k-th smallest sampled hash (the exact global bottom-k, the
    sample being the lowest hashes), else about 2k expected members, at most everything (2**53)."""
    import segjoin  # the per-window bottom-k in Rust: a sort per window, not one over every occurrence
    kth, m = segjoin.window_bottom(win, prot, n, k)
    m = m.astype(np.int64)
    t = np.minimum(2.0 ** 53, 2 * k * frac * 2.0 ** 53 / np.maximum(m, 1))
    t[m == 0] = 2.0 ** 53
    big = m >= k
    t[big] = kth[big].astype(np.float64)  # 53 bits: exact in float64
    return t


def _selftest():
    rng = np.random.default_rng(0)
    tr = rng.normal(50, 8, 500)
    t1, f1 = balanced_cut(tr, 1000, 0.69, -4.0, c=1)
    t2, f2 = balanced_cut(tr, 1000, 0.69, -4.0, c=100)
    assert t2 > t1 and f2 < f1
    p = np.arange(100_000)
    assert abs(is_train(p).mean() - 0.5) < 0.01
    lo = h53(p) < np.uint64(int(0.05 * 2 ** 53))  # the lowest hashes are not all training
    assert abs(is_train(p[lo]).mean() - 0.5) < 0.03
    est = kmv(np.sort(h53(p))[:600], 600)
    assert abs(est / len(p) - 1) < 0.15, est
    sizes = [200, 5_000, 30_000, 200_000]  # proteins per window; sample 1%: thresholds keep the bottom-600
    occ = np.concatenate([np.c_[np.full(z, w), rng.choice(10 ** 8, z, replace=False)] for w, z in enumerate(sizes)])
    ho = h53(occ[:, 1]).astype(np.float64)
    s01 = occ[ho < 0.01 * 2 ** 53]
    th = member_thresh(s01[:, 0], s01[:, 1], len(sizes), 0.01)
    for w in range(len(sizes)):
        hw = np.sort(ho[occ[:, 0] == w])
        assert th[w] >= hw[min(len(hw), K_MEMBERS) - 1] and (hw <= th[w]).sum() <= 4 * K_MEMBERS, (w, th[w])
    g = group_members(np.array([[0, 7, 1, 40], [1, 7, 30, 70], [2, 7, 100, 140], [0, 9, 5, 44]]))
    assert g == [[7, 1, 70], [7, 100, 140], [9, 5, 44]], g
    base = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG"
    seqs = ["".join(ch if rng.random() > 0.15 else rng.choice(list(AA)) for ch in base) for _ in range(30)]
    hmm = build_trim(seqs, width=40)
    assert hmm.M == 40, hmm.M
    assert build_trim(seqs, width=None).M == 50 and 40 <= build_trim(seqs, width=(40, 45)).M <= 45
    sc = region_scores(hmm, [(s, 1, len(s)) for s in seqs[:5]] + [(base[::-1], 1, 50)])
    assert sc[:5].min() > sc[5], sc
    e = hmm.evalue_parameters
    assert 25 < e_cut(e.f_lambda, e.f_tau) < 40 and e_cut(e.f_lambda, e.f_tau, z=1e3) < e_cut(e.f_lambda, e.f_tau)
    fr = read_fragments([("A" * 200, 90, 110), ("A" * 30, 5, 20)], read=50)
    assert [len(f) for f, _, _ in fr] == [50, 30] and fr == read_fragments([("A" * 200, 90, 110), ("A" * 30, 5, 20)], read=50)
    assert build_trim(seqs, width=(40, 45), ere=ERE).M >= 40
    h2, sp2 = build_trim(seqs[:6] + ["MKT" + base], width=40, spans=True)
    assert h2.M == 40 and all(1 <= a <= b <= len(q) for (a, b), q in zip(sp2, seqs[:6] + ["MKT" + base]))
    assert sp2[-1][0] - 3 == sp2[0][0] or sp2[-1][1] - sp2[-1][0] >= 35, sp2  # a 3-residue prefix shifts the span
    # column_stats on given alignments: a family, shuffled columns, a biased composition, and merges
    cols = np.arange(len(base))
    fam, _ = column_stats(seqs, cols)
    shuf = ["".join(rng.permutation(list(s))) for s in seqs]
    rand, _ = column_stats(shuf, cols)
    biased = ["".join(rng.choice(list("SGP"), 50)) for _ in range(30)]
    bias, _ = column_stats(biased, cols)
    assert fam > 1.5 and rand < 0 and abs(bias) < 0.3, (fam, rand, bias)  # unrelated columns score below 0
    other = "".join(rng.choice(list(AA), 50))
    seqs2 = ["".join(ch if rng.random() > 0.15 else rng.choice(list(AA)) for ch in other) for _ in range(30)]
    _, same = column_stats(seqs, cols, side=[0] * 15 + [1] * 15)
    _, diff = column_stats(seqs + seqs2, cols, side=[0] * 30 + [1] * 30)
    assert same < 0.2 < 0.5 < diff, (same, diff)
    re, nf = model_stats(build_trim(seqs, width=40, ere=ERE))
    assert re > 1.0 and 0 < nf < 1, (re, nf)  # 40 columns: above ERE (hmmbuild's esigma floor on the model's total)
    h3, _, (r3, m3) = build_trim(seqs, width=40, spans=True, aln=True)
    assert len(m3) == h3.M == 40 and len(r3) == len(seqs)
    norm = ["".join(rng.choice(list(AA), 100)) for _ in range(4)]
    biased = ["GPP" * 33 + "G", "Q" * 60 + norm[0][:40], "".join(rng.choice(list("SG"), 100))]
    assert lowc(biased) and lowc(biased + norm[:3]) and not lowc(biased[:2] + norm[:3]) and not lowc(norm)
    print(f"ok: cuts {t1:.2f} / {t2:.2f}, kmv {est:,.0f} of {len(p):,}, M {hmm.M}, scores {sc.round(1)}; "
          f"loo bits family {fam:.2f} shuffled {rand:.2f} biased {bias:.2f}, js {same:.2f} / {diff:.2f}, "
          f"re {re:.2f} neff {nf:.2f}")


if __name__ == "__main__":
    _selftest()
