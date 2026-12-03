"""Lite gates for propose.py's candidates, judged by what the whole pipeline made of every candidate (propose.py
--save-hmm all, then weefams-local on the masked proteins). Per rule: candidates kept (the initial profiles SEARCH
would carry), and the uncovered residues still covered by the accepted weefams those candidates feed (a weefam is
kept if any of its profiles is). Also the candidates' density in their source groups.

  python explore/propose_lite.py --cands candidates.tsv --groups groups.tsv --run <weefams-local dir> \
      --hmm all_<method>.hmm --masked masked.faa
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pyhmmer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from masked import merge_intervals, occurrences, read_masked, uncovered_in, wee_map  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("--cands", "--groups", "--run", "--hmm", "--masked"):
    ap.add_argument(k, required=True)
a = ap.parse_args()

_, unc, base = read_masked(a.masked)

with pyhmmer.plan7.HMMFile(a.hmm) as f:
    names = [h.name for h in f]
method = names[0].split("_")[0]
rows = [r for r in csv.DictReader(open(a.cands), delimiter="\t") if r["method"] == method and r["info"] != ""]
by = {r["name"]: r for r in rows}
assert set(names) <= set(by), "candidates.tsv and the HMM file are from different runs"
run = Path(a.run)
z = np.load(run / "weefams.chain.npz")
wins, wees = wee_map(z)
profs = {}
for w, p in zip(z["win_wee"].tolist(), z["profile"].tolist()):
    profs.setdefault(w, set()).add(names[p])
# each accepted weefam's occurrences as intervals over the residues end to end, merged per weefam and file
iw, iss, ies = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)], [np.zeros(0, np.int64)]


def per_file(w, p, s, e):
    wee = wees[np.searchsorted(wins, w)]
    off = wee * (base[-1] + 1)  # weefams apart, so one merge keeps each weefam's own intervals
    s2, e2 = merge_intervals(off + s, off + e)
    k = s2 // (base[-1] + 1)
    iw.append(k), iss.append(s2 - k * (base[-1] + 1)), ies.append(e2 - k * (base[-1] + 1))


occurrences(run, base, wins, per_file)
IW, IS, IE = np.concatenate(iw), np.concatenate(iss), np.concatenate(ies)


def covered(sel):
    """Uncovered residues under the union of the intervals of the weefams in sel (a bool per interval)."""
    return uncovered_in(unc, *merge_intervals(IS[sel], IE[sel]))


gave = {n for ps in profs.values() for n in ps}
total = covered(np.ones(len(IW), bool))

g = [r for r in csv.DictReader(open(a.groups), delimiter="\t") if r["pieces"] != ""]
cnt = {}
for n in names:
    cnt[by[n]["rep"]] = cnt.get(by[n]["rep"], 0) + 1
c = np.array([cnt.get(r["rep"], 0) for r in g])
mem = np.array([int(r["with_segments"]) for r in g])
uncg = np.array([int(r["uncovered"]) for r in g])
cols = sum(int(by[n]["M"]) for n in names)
print(f"== {method}: {len(names):,} testable candidates from {len(g):,} groups; {len(gave) / len(names):.2f} feed a weefam; "
      f"accepted weefams cover {total:,} uncovered residues")
print(f"  density: per group median {np.median(c):.0f} (p90 {np.percentile(c, 90):.0f}, max {c.max()}); "
      f"{c.sum() / mem.sum() * 100:.1f} per 100 members with an uncovered segment; {cols:,} columns, "
      f"{cols / uncg.sum() * 1000:.1f} per 1,000 uncovered residues of their groups")

v = lambda n, k: float(by[n][k])
rules = {
    "none": lambda n: True,
    "fragment recall >= 0.5 (the gate)": lambda n: v(n, "recall") >= 0.5,
    "region recall >= 0.5": lambda n: v(n, "rec_region") >= 0.5,
    "region recall > 0": lambda n: v(n, "rec_region") > 0,
    "training recall >= 0.5": lambda n: v(n, "rec_train") >= 0.5,
    "members >= 10": lambda n: v(n, "members") >= 10,
    "reject region recall 0 if >= 5 held out": lambda n: v(n, "test") < 5 or v(n, "rec_region") > 0,
    "reject region recall 0 if >= 10 held out": lambda n: v(n, "test") < 10 or v(n, "rec_region") > 0,
    "reject the gate's fail if >= 10 held out": lambda n: v(n, "test") < 10 or v(n, "recall") >= 0.5,
    "reject the gate's fail if >= 20 held out": lambda n: v(n, "test") < 20 or v(n, "recall") >= 0.5,
}
print(f"  {'rule':40s} {'kept':>6s} {'feed a weefam':>14s} {'coverage kept':>14s}")
for name, ok in rules.items():
    keep = {n for n in names if ok(n)}
    ws = [w for w, ps in profs.items() if ps & keep]
    cov = covered(np.isin(IW, ws))
    print(f"  {name:40s} {len(keep) / len(names):6.2f} {len(keep & gave) / max(len(keep), 1):14.2f} {cov / total:14.2f}")
