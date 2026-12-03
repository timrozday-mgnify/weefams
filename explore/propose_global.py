"""Do candidates past propose.py's gate make weefams once searched against every protein? A weefams-local run on the
masked proteins (covered residues as X) with propose.py's passed_<method>.hmm as the initial profiles.

  python explore/propose_global.py --run <weefams-local dir> --hmm passed_pieces.hmm --masked masked.faa \
      --clusters c30_cluster.tsv [--origin <the masking run's dir>, for groups by weefam]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pyhmmer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from masked import merge_intervals, occurrences, read_masked, uncovered_in, wee_map  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("--run", "--hmm", "--masked", "--clusters"):
    ap.add_argument(k, required=True)
ap.add_argument("--origin", help="the masking run (weefams.chain.npz, occ_0_*.npz): groups wee<n> are its weefams'")
a = ap.parse_args()
run = Path(a.run)

names, unc, base = read_masked(a.masked)
gid = {n: i for i, n in enumerate(names)}
with pyhmmer.plan7.HMMFile(a.hmm) as f:
    prof = [h.name for h in f]  # profile i of the run: the i-th of the file (split-profiles keeps the order)
rep_of = [p.split("_")[1] for p in prof]
wanted = set(rep_of)  # only the candidates' own groups are needed

origin = {}
for ln in open(a.clusters):
    r, m = ln.split()
    if r in wanted:
        origin.setdefault(r, set()).add(gid[m])
if a.origin:  # the masking run's occurrences of the candidates' weefams only, as distinct (weefam, protein) pairs
    w0, wee0 = wee_map(np.load(Path(a.origin) / "weefams.chain.npz"))
    want = np.array(sorted(int(r[3:]) for r in wanted if r.startswith("wee")), np.int64)
    w0 = w0[np.isin(wee0, want)]
    wee0 = wee0[np.isin(wee0, want)]
    pairs = []
    occurrences(a.origin, None, w0, lambda w, p, s, e: pairs.append(np.unique(wee0[np.searchsorted(w0, w)] * len(names) + p)))
    pairs = np.unique(np.concatenate(pairs)) if pairs else np.zeros(0, np.int64)
    wid, cut = np.unique(pairs // len(names), return_index=True)
    for x, ps in zip(wid.tolist(), np.split(pairs % len(names), cut[1:])):
        origin.setdefault(f"wee{x}", set()).update(ps.tolist())

z = np.load(run / "weefams.chain.npz")
t = np.genfromtxt(run / "weefams.tsv", names=True, delimiter="\t", dtype=None, encoding=None)
acc = t["accepted"].astype(str) == "True"
wins, wees = wee_map(z)
wee_profs = {}
for w, p in zip(z["win_wee"].tolist(), z["profile"].tolist()):
    wee_profs.setdefault(w, set()).add(p)
ss, es, pairs = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)], [np.zeros(0, np.int64)]


def per_file(w, p, s, e):
    s, e = merge_intervals(s, e)
    ss.append(s), es.append(e)
    pairs.append(np.unique(wees[np.searchsorted(wins, w)] * len(names) + p))


occurrences(run, base, wins, per_file)
S, E = merge_intervals(np.concatenate(ss), np.concatenate(es))
pairs = np.unique(np.concatenate(pairs))
wid, cut = np.unique(pairs // len(names), return_index=True)
mem = {x: set(ps.tolist()) for x, ps in zip(wid.tolist(), np.split(pairs % len(names), cut[1:]))}
new = uncovered_in(unc, S, E)
total = int(unc.sum())
home = np.zeros(len(names), bool)
for ps in wee_profs.values():
    for p in ps:
        home[list(origin.get(rep_of[p], ()))] = True
out = ~home[np.searchsorted(base, S, "right") - 1]
new_out = uncovered_in(unc, S[out], E[out])
outside = [len(ps - set().union(*(origin.get(rep_of[q], set()) for q in wee_profs[w]))) / len(ps) for w, ps in mem.items()]
made = {p for ps in wee_profs.values() for p in ps}
print(f"{run.name}: {len(prof):,} candidates; {len(t):,} tested, {acc.sum():,} weefams (median self-recall "
      f"{np.median(t['recall'][acc]):.2f}); {len(made):,} candidates ({len(made) / len(prof):.2f}) gave one or more")
print(f"  uncovered residues newly covered {new:,} = {new / total:.4f} of all uncovered; {new_out / max(new, 1):.2f} of "
      f"them outside the candidates' own groups")
print(f"  per weefam: median {np.median([len(m) for m in mem.values()]):.0f} member proteins, median share outside its "
      f"profiles' groups {np.median(outside):.2f}")
