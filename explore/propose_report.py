"""Summary of explore/propose.py runs: yield and cost of the two ways of proposing, candidates spanning 30% clusters,
and the k-mer filters' edge recall against the share of pairs they pass (pair-weighted over groups).

  python explore/propose_report.py <out dir> [<out dir> ...]
"""
import csv
import sys

import numpy as np

FILTERS = ("s3>=1", "s3>=2", "d3>=2", "r4>=2", "r4>=3", "d4r>=2")


def load(p):
    rows = list(csv.DictReader(open(p), delimiter="\t"))
    return rows


def num(x):
    return float(x) if x not in ("", "nan") else np.nan


for d in sys.argv[1:]:
    g = [r for r in load(f"{d}/groups.tsv") if r["pieces"] != ""]
    c = load(f"{d}/candidates.tsv")
    unc = sum(num(r["uncovered"]) for r in g)
    print(f"== {d}: {len(g):,} groups tested, {unc:,.0f} uncovered residues, median 30% clusters a group "
          f"{np.median([num(r['clusters']) for r in g]):.0f}")
    for m in ("msa", "pieces"):
        cm = [r for r in c if r["method"] == m]
        ok = [r for r in cm if r["passed"] == "True"]
        new = sum(num(r[f"new_{m}"]) for r in g)
        cpu = np.nansum([num(r[f"t_{m}"]) for r in g])
        multi = sum(num(r["clusters"]) >= 2 for r in ok)
        print(f"  {m:6s}: {len(cm):,} candidates, {len(ok):,} passed ({multi:,} spanning >= 2 clusters); "
              f"{new:,.0f} residues = {new / unc:.3f}; {cpu:,.0f} CPU-s")
    both = sum(num(r["new_both"]) for r in g)
    a, b = (sum(num(r[f"new_{m}"]) for r in g) for m in ("msa", "pieces"))
    print(f"  both {both:,.0f}, msa only {a - both:,.0f}, pieces only {b - both:,.0f}; together {(a + b - both) / unc:.3f}")
    al = np.nansum([num(r["t_pieces_align"]) for r in g])
    pairs = sum(num(r["pairs"]) for r in g if r["pairs"])
    edges = sum(num(r["edges"]) for r in g if r["edges"])
    print(f"  pieces: {pairs:,.0f} pairs aligned in {al:,.0f} CPU-s ({al / max(pairs, 1) * 1e6:.1f} us a pair, Python "
          f"included); {edges:,.0f} edges ({edges / max(pairs, 1):.4f} of pairs)")
    for f in FILTERS:
        kp = kn = w = we = 0.0
        for r in g:
            if not r.get(f) or "nan" in r[f]:
                continue
            x, y = map(float, r[f].split(","))
            kp += x * num(r["edges"])
            we += num(r["edges"])
            kn += y * num(r["pairs"])
            w += num(r["pairs"])
        print(f"    filter {f:7s}: keeps {kp / max(we, 1):.3f} of edges, passes {kn / max(w, 1):.3f} of pairs")
