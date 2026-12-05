"""Do WBUILD's information columns predict self-recall? (docs/weefams-review.md, "Information columns").

  python explore/info_review.py NEW [OLD]

NEW: a WBUILD directory run with the columns (weefams_<b>.tsv, merges_<b>.tsv); OLD: the same batches run before them,
whose rows must match NEW's on every earlier column. Prints, for built candidates, each column's AUC for acceptance and
its rank correlation with recall; for merges, merge_js of accepted against failed ones.
"""
import sys
from pathlib import Path

import numpy as np

NEW_COLS = ("re_pos", "neff", "loo_bits", "merge_js")


def read(d, pat):
    rows = []
    for f in sorted(Path(d).glob(pat)):
        lines = [ln.rstrip("\n").split("\t") for ln in open(f)]
        rows += [dict(zip(lines[0], r)) for r in lines[1:]]
    return rows


def num(rows, k):
    return np.array([float(r[k]) for r in rows])


def auc(score, label):
    """P(score of a positive > score of a negative), ties half (Mann-Whitney)."""
    r = np.argsort(np.argsort(score, kind="stable"), kind="stable").astype(float)
    for v in np.unique(score):  # average ranks over ties
        r[score == v] = r[score == v].mean()
    npos, nneg = label.sum(), (~label).sum()
    return float((r[label].sum() - npos * (npos - 1) / 2) / (npos * nneg)) if npos and nneg else float("nan")


def spearman(a, b):
    ra, rb = (np.argsort(np.argsort(x)).astype(float) for x in (a, b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main(new, old=None):
    rows = read(new, "weefams_*.tsv")
    if old:
        prev = read(old, "weefams_*.tsv")
        same = len(prev) == len(rows) and all(r[k] == p[k] for r, p in zip(rows, prev) for k in p if k not in NEW_COLS)
        print(f"earlier columns identical to OLD: {same} ({len(rows):,} rows against {len(prev):,})")
    merged = read(new, "merges_*.tsv")  # merges replaced by their children: failed, or gave way
    built = [r for r in rows + merged if r["recall"] != "nan"]
    sign = {"neff": -1}  # a low ratio (hmmbuild cut the group down) predicts acceptance; AUCs are oriented so
    for kind, sel in (("single windows", lambda r: r["windows"] == "1"), ("merges", lambda r: r["windows"] != "1")):
        b = [r for r in built if sel(r)]
        if not b:
            continue
        acc = np.array([r["accepted"] == "True" for r in b])  # passed self-recall (a merge that gave way too)
        rec = num(b, "recall")
        print(f"\n{kind}: {len(b):,} built, {acc.mean():.2f} pass self-recall")
        for k in ("loo_bits", "neff", "re_pos", "M") + (("merge_js",) if kind == "merges" else ()):
            v = num(b, k) * sign.get(k, 1) * (-1 if k == "merge_js" else 1)
            pct = lambda m: np.percentile(v[m] * sign.get(k, 1) * (-1 if k == "merge_js" else 1),  # noqa: E731
                                          [10, 50, 90]).round(3) if m.any() else "-"
            print(f"  {k:9s} AUC {auc(v, acc):.3f}  spearman(recall) {spearman(v, rec):+.3f}  "
                  f"p10/50/90 pass {pct(acc)} fail {pct(~acc)}")
        for k, ts in (("loo_bits", (0.0, 0.25, 0.5, 1.0)), ("neff", (0.9, 0.8, 0.6, 0.5))):
            v = num(b, k)
            for t in ts:
                lo = v < t if k == "loo_bits" else v >= t
                print(f"  {k} {'<' if k == 'loo_bits' else '>='} {t}: {lo.mean():.3f} of built, {acc[lo].mean():.2f} of "
                      f"them pass; catches {(~acc & lo).sum() / max((~acc).sum(), 1):.2f} of failures, "
                      f"loses {(acc & lo).sum() / max(acc.sum(), 1):.3f} of passes")
    if merged:
        kept = [r for r in rows if r["windows"] != "1" and r["accepted"] == "True"]
        print(f"\nmerges: {len(kept):,} kept, {sum(r['accepted'] == 'True' for r in merged):,} gave way, "
              f"{sum(r['accepted'] == 'False' and r['recall'] != 'nan' for r in merged):,} failed, "
              f"{sum(r['recall'] == 'nan' for r in merged):,} too small to build")
        for name, g in (("kept", kept), ("gave way", [r for r in merged if r["accepted"] == "True"]),
                        ("failed", [r for r in merged if r["accepted"] == "False" and r["recall"] != "nan"])):
            if g:
                print(f"  {name:8s} merge_js p10/50/90 {np.percentile(num(g, 'merge_js'), [10, 50, 90]).round(3)}  "
                      f"loo_bits p50 {np.median(num(g, 'loo_bits')):.2f}  recall p50 {np.median(num(g, 'recall')):.2f}")
    prov = [r for r in rows if r["provisional"] == "True" and r["recall"] == "nan"]
    if prov:
        print(f"\nuntested provisional: {len(prov):,}, loo_bits p10/50/90 "
              f"{np.percentile(num(prov, 'loo_bits'), [10, 50, 90]).round(2)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
