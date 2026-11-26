"""Phase 4: how much does each split-site metric know about the true split site?

Usage: uv run python phase4/sitemetrics.py [MARGIN]  (needs data/phase4/pools.pkl with |meta rows;
       MARGIN, default 10: residues from a protein end within which an alignment counts as reaching it)

Rather than thresholding a metric and measuring the error of its argmax, every metric is computed
at every column of every model and lined up on the true split site:
- profile: the metric's mean (z-scored within each model) by distance from the true split, in
  5-column bins from -40 to +40, for the 99 two-domain models; one-domain models are lined up on
  their midpoint for comparison;
- within-model AUC: columns within +-10 of the truth against the other columns (interior
  20-80% only), median over models; 0.5 = no information;
- rank: percentile of the true site's value among the model's columns (1 = top).

Queries (hits) are filtered three ways: all; not truncated (a hit is truncated at an end when
its alignment reaches within MARGIN residues of the protein end while > 5 model columns remain on
that side); and full-length genes only (MGnify FL=1). Leading-M rates are reported too.

Metrics per column k:
- endpoints: hits whose alignment ends at k or starts at k + 1 (triangular smoothing, w = 3);
- bimodal: min(hits covering >= 70% of columns < k and < 30% of columns >= k, and the mirror);
- partial-left / partial-right: hits ending at k (or starting at k + 1) relative to hits
  covering k; the share of hits that stop there;
- conservation dip: minus the smoothed relative entropy (7 columns), high at poorly conserved
  linkers.
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pyhmmer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phase4"))
from boundaries import ALPH, OUT  # noqa: E402

BG = np.asarray(pyhmmer.plan7.Background(ALPH).residue_frequencies)[:20]
BG = BG / BG.sum()
MARGIN = 10  # residues from a protein end that count as reaching it (command-line override)


def truncated(meta, M, margin=10):
    L, tf, tt, hf, ht, _ = meta.T
    n_trunc = (tf <= margin) & (hf > 5)
    c_trunc = (tt > L - margin) & (ht < M - 5)
    return n_trunc, c_trunc


def truncated_ends(meta, regs, M, c_unknown_dodgy=True, margin=10):
    """End-aware: a hit is dodgy only where its alignment runs into an *incomplete* end.

    N end reached: alignment starts within `margin` residues of residue 1 with > 5 model columns before
    it. N end incomplete: FL=0 and the protein doesn't start with M (known only when the
    alignment starts at residue 1; otherwise FL=0 counts as possibly incomplete).
    C end reached: alignment ends within `margin` residues of the protein end with > 5 columns after it.
    C end incomplete: FL=0 and the protein starts with M (start present, so the stop is missing);
    FL=0 without M leaves the C end unknown, counted as incomplete if c_unknown_dodgy.
    FL=1 proteins are complete at both ends."""
    L, tf, tt, hf, ht, fl = meta.T
    first = np.array([r[0] if (t == 1 and r) else "" for r, t in zip(regs, tf)])
    n_reach, c_reach = (tf <= margin) & (hf > 5), (tt > L - margin) & (ht < M - 5)
    starts_m = first == "M"
    known_first = tf == 1
    n_incomplete = (fl == 0) & ~(known_first & starts_m)
    c_incomplete = (fl == 0) & ((known_first & starts_m) | (~known_first if c_unknown_dodgy else False)
                                | ((known_first & ~starts_m) if c_unknown_dodgy else False))
    return (n_reach & n_incomplete) | (c_reach & c_incomplete)


def tri(x, w):
    k = np.r_[np.arange(1, w + 2), np.arange(w, 0, -1)].astype(float)
    return np.convolve(x, k / k.sum(), "same")


def metrics(meta, M, re):
    hf, ht = meta[:, 3], meta[:, 4]
    ends = np.zeros(M + 2)
    np.add.at(ends, ht, 1)          # alignment ends at column ht: boundary after ht
    starts = np.zeros(M + 2)
    np.add.at(starts, hf - 1, 1)    # alignment starts at hf: boundary after hf - 1
    cover = np.zeros(M + 2)
    np.add.at(cover, hf, 1)
    np.add.at(cover, ht + 1, -1)
    cover = np.cumsum(cover)
    k = np.arange(1, M + 1)  # boundary after column k
    out = {"endpoints": tri(ends[1:M + 1] + starts[1:M + 1], 3),
           "partial-left": tri(ends[1:M + 1], 3) / np.maximum(cover[1:M + 1], 1),
           "partial-right": tri(starts[1:M + 1], 3) / np.maximum(cover[2:M + 2], 1)}
    lo = np.clip(np.minimum(ht, k[:, None]) - hf + 1, 0, None) / k[:, None]
    ro = np.clip(ht - np.maximum(hf, k[:, None] + 1) + 1, 0, None) / np.maximum(M - k[:, None], 1)
    left = ((lo >= 0.7) & (ro < 0.3)).sum(1)
    right = ((ro >= 0.7) & (lo < 0.3)).sum(1)
    out["bimodal"] = np.minimum(left, right).astype(float)
    out["conservation dip"] = -np.convolve(re, np.ones(7) / 7, "same")
    return out


def main():
    global MARGIN
    if len(sys.argv) > 1:
        MARGIN = int(sys.argv[1])
    info = pickle.load(open(OUT / "info.pkl", "rb"))
    pool = pickle.load(open(OUT / "pools.pkl", "rb"))
    with pyhmmer.plan7.HMMFile(OUT / "models.hmm") as f:
        hmms = {h.name: h for h in f}
    bins = np.arange(-40, 45, 5)
    report = {}
    lead = {0: [0, 0], 1: [0, 0]}  # FL -> [hits starting at residue 1, of which start with M]
    trunc_rate = []
    for m in info:
        meta, regs = pool[m["name"] + "|meta"], pool[m["name"]]
        M = m["M"]
        nt, ct = truncated(meta, M, MARGIN)
        trunc_rate.append((nt | ct).mean())
        for row, reg in zip(meta, regs):
            if row[1] == 1 and reg:
                lead[int(row[5])][0] += 1
                lead[int(row[5])][1] += reg[0] == "M"
        e = np.asarray(hmms[m["name"]].match_emissions)[1:, :20]
        re = (e * np.log2(e / BG)).sum(1)
        site = (m["true"][0] + 1) if m["kind"] == "split" else M / 2
        filt = {"all queries": np.ones(len(meta), bool),
                "not truncated (geometry only)": ~(nt | ct),
                "end-aware, C unknown = dodgy": ~truncated_ends(meta, regs, M, True, MARGIN),
                "end-aware, C unknown = fine": ~truncated_ends(meta, regs, M, False, MARGIN),
                "full-length genes (FL=1)": meta[:, 5] == 1}
        for fname, keep in filt.items():
            if keep.sum() < 20:
                continue
            for mname, val in metrics(meta[keep], M, re).items():
                lo_c, hi_c = int(0.2 * M), int(0.8 * M)
                v = val[lo_c:hi_c]
                cols = np.arange(lo_c, hi_c) + 1
                if v.std() == 0:
                    continue
                z = (v - v.mean()) / v.std()
                d = cols - site
                near = np.abs(d) <= 10
                r = report.setdefault((fname, mname, m["kind"]), {"prof": [], "auc": [], "rank": []})
                r["prof"].append([z[(d >= b - 2.5) & (d < b + 2.5)].mean() if ((d >= b - 2.5) & (d < b + 2.5)).any()
                                  else np.nan for b in bins])
                if near.any() and (~near).any():
                    pos, neg = v[near], v[~near]
                    r["auc"].append((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())
                    r["rank"].append((v < v[near].max()).mean())
    print(f"truncated queries (alignment hits a protein end with model columns left): median "
          f"{np.median(trunc_rate):.3f} of a model's hits")
    for fl, (a, b) in lead.items():
        print(f"hits whose alignment starts at the protein's first residue, FL={fl}: {a:,}, "
              f"of which the protein starts with M {b / max(a, 1):.3f}")
    print("\nprofile: mean within-model z of each metric by distance from the true split (two-domain)"
          " / from the midpoint (one-domain); bins of 5 columns")
    print(f"{'filter':30} {'metric':17} {'kind':6} " + " ".join(f"{b:>5}" for b in bins) +
          "   AUC(+-10)  rank")
    for (fname, mname, kind), r in sorted(report.items()):
        prof = np.nanmean(np.array(r["prof"], float), 0)
        print(f"{fname:30} {mname:17} {kind:6} " + " ".join(f"{x:5.2f}" for x in prof) +
              f"   {np.median(r['auc']) if r['auc'] else np.nan:6.3f}  {np.median(r['rank']) if r['rank'] else np.nan:5.2f}")
    pickle.dump(report, open(OUT / "sitemetrics.pkl", "wb"))


if __name__ == "__main__":
    main()
