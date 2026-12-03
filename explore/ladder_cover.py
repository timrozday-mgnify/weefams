"""How much of a protein set a ladder's weefams match, rung by rung: a protein is matched where an occurrence of a
window in one of a rung's accepted weefams lies in it (occurrences stand in for weefam hits, as in the mask).

  python explore/ladder_cover.py --proteins proteins.faa --rung <rung dir> [<rung dir> ...]

Each rung dir as rung_cover.py's --rung (occ_0_*.npz, weefams.chain.npz, proteins.json, shard_*.faa): protein ids are
mapped to --proteins by name, whatever proteins the rung left out.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from masked import merge_intervals, read_masked  # noqa: E402
from rung_cover import covered, rung_ids  # noqa: E402


def per_protein(base, s, e):
    """Residues covered per protein, from disjoint intervals that never cross a protein boundary."""
    return np.bincount(np.searchsorted(base, s, "right") - 1, weights=e - s, minlength=len(base) - 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--proteins", required=True)
    ap.add_argument("--rung", nargs="+", required=True)
    a = ap.parse_args()
    names, _, base = read_masked(a.proteins)
    gid = {n: i for i, n in enumerate(names)}
    lens, n, total = np.diff(base), len(names), int(base[-1])
    S, E = np.zeros(0, np.int64), np.zeros(0, np.int64)
    print(f"{n:,} proteins, {total:,} residues; matched = an accepted weefam's occurrence in the protein")
    print(f"{'after':16s} {'searched':>9s} {'matched':>8s} {'>= half':>8s} {'residues':>9s}  (shares of all proteins / residues)")
    for r in a.rung:
        ids = rung_ids(r, gid)
        ok = ids >= 0
        s, e = covered(r, base[ids.clip(0)], ok)
        S, E = merge_intervals(np.r_[S, s], np.r_[E, e])
        cov = per_protein(base, S, E)
        print(f"{Path(r).name:16s} {ok.sum() / n:9.3f} {(cov > 0).mean():8.3f} {(cov >= lens / 2).mean():8.3f} "
              f"{cov.sum() / total:9.3f}" + (f"  ({(~ok).sum():,} of its proteins not in --proteins)" if not ok.all() else ""))
    q = cov[cov > 0] / lens[cov > 0]
    print(f"matched proteins: median share of residues covered {np.median(q):.2f}; by length (aa) "
          + ", ".join(f"{lo}-{hi}: {(cov[(lens >= lo) & (lens < hi)] > 0).mean():.3f}"
                      for lo, hi in ((0, 100), (100, 200), (200, 400), (400, 10**9)) if ((lens >= lo) & (lens < hi)).any()))
