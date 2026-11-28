"""Do candidates past propose.py's gate make weefams once searched against every protein? A weefams-local run on the
masked proteins (covered residues as X) with propose.py's passed_<method>.hmm as the initial profiles.

  python explore/propose_global.py --run <weefams-local dir> --hmm passed_pieces.hmm --masked masked.faa \
      --clusters c30_cluster.tsv [--origin <the masking run's dir>, for groups by weefam]
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pyhmmer

ap = argparse.ArgumentParser()
for k in ("--run", "--hmm", "--masked", "--clusters"):
    ap.add_argument(k, required=True)
ap.add_argument("--origin", help="the masking run (weefams.chain.npz, occ_0_*.npz): groups wee<n> are its weefams'")
a = ap.parse_args()
run = Path(a.run)

names, unc = [], []
for ln in open(a.masked):
    if ln[0] == ">":
        names.append(ln[1:].strip())
    else:
        unc.append(np.frombuffer(ln.strip().encode(), np.uint8) != ord("X"))
gid = {n: i for i, n in enumerate(names)}
with pyhmmer.plan7.HMMFile(a.hmm) as f:
    prof = [h.name for h in f]  # profile i of the run: the i-th of the file (split-profiles keeps the order)
rep_of = [p.split("_")[1] for p in prof]

origin = {}
for ln in open(a.clusters):
    r, m = ln.split()
    origin.setdefault(r, set()).add(gid[m])
if a.origin:
    z0 = np.load(Path(a.origin) / "weefams.chain.npz")
    wee0 = dict(zip(z0["window"].tolist(), z0["win_wee"].tolist()))
    for f in glob.glob(str(Path(a.origin) / "occ_0_*_*.npz")):
        o = np.load(f)
        for w, p in zip(o["window"].tolist(), o["protein"].tolist()):
            if w in wee0:
                origin.setdefault(f"wee{wee0[w]}", set()).add(p)

z = np.load(run / "weefams.chain.npz")
t = np.genfromtxt(run / "weefams.tsv", names=True, delimiter="\t", dtype=None, encoding=None)
acc = t["accepted"].astype(str) == "True"
win_wee = dict(zip(z["window"].tolist(), z["win_wee"].tolist()))
wee_profs = {}
for w, p in zip(z["win_wee"].tolist(), z["profile"].tolist()):
    wee_profs.setdefault(w, set()).add(p)
mem, cov = {}, [np.zeros(len(u), bool) for u in unc]
for f in glob.glob(str(run / "occ_0_*_*.npz")):
    o = np.load(f)
    for w, p, lo, hi in zip(o["window"].tolist(), o["protein"].tolist(), o["lo"].tolist(), o["hi"].tolist()):
        if w in win_wee:
            mem.setdefault(win_wee[w], set()).add(p)
            cov[p][lo - 1:hi] = True
new = sum(int((c & u).sum()) for c, u in zip(cov, unc))
total = sum(int(u.sum()) for u in unc)
home = set().union(*(origin[rep_of[p]] for ps in wee_profs.values() for p in ps))
new_out = sum(int((cov[p] & unc[p]).sum()) for p in range(len(cov)) if p not in home)
outside = [len(ps - set().union(*(origin[rep_of[q]] for q in wee_profs[w]))) / len(ps) for w, ps in mem.items()]
made = {p for ps in wee_profs.values() for p in ps}
print(f"{run.name}: {len(prof):,} candidates; {len(t):,} tested, {acc.sum():,} weefams (median self-recall "
      f"{np.median(t['recall'][acc]):.2f}); {len(made):,} candidates ({len(made) / len(prof):.2f}) gave one or more")
print(f"  uncovered residues newly covered {new:,} = {new / total:.4f} of all uncovered; {new_out / max(new, 1):.2f} of "
      f"them outside the candidates' own groups")
print(f"  per weefam: median {np.median([len(m) for m in mem.values()]):.0f} member proteins, median share outside its "
      f"profiles' groups {np.median(outside):.2f}")
