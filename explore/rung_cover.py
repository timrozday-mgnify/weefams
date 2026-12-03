"""What a later ladder rung's weefams cover of the residues an earlier rung left (A6's comparison): the rung's
occurrences of its accepted weefams' windows, over the uncovered residues of propose.py's masked.faa, and how much of
that the propose runs' weefams also cover.

  python explore/rung_cover.py --rung <dir: occ_0_*.npz, weefams.chain.npz, proteins.json, shard_*.faa> \
      --masked masked.faa [--vs <a global run's eval dir> ...]

The rung's protein ids are its own (shard offset + index; its shards leave out what earlier rungs covered), so they
are mapped to masked.faa by name. The --vs runs searched masked.faa itself: their ids are its positions.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from masked import merge_intervals, occurrences, read_masked, uncovered_in, wee_map  # noqa: E402


def covered(run, starts):
    """Disjoint intervals of masked.faa's coordinates under run's accepted weefams' occurrences; starts[p] is where
    the run's protein p begins in those coordinates."""
    wins, _ = wee_map(np.load(Path(run) / "weefams.chain.npz"))
    ss, es = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)]

    def per_file(_w, _p, s, e):
        s, e = merge_intervals(s, e)
        ss.append(s), es.append(e)

    occurrences(run, starts, wins, per_file)
    return merge_intervals(np.concatenate(ss), np.concatenate(es))


def rung_ids(rung, gid):
    """masked.faa's index of each of the rung's protein ids, from its proteins.json and shards."""
    pj = json.load(open(Path(rung) / "proteins.json"))
    ids = np.zeros(pj["total"], np.int64)
    for sh in pj["shards"]:
        i = sh["offset"]
        for ln in open(Path(rung) / sh["path"], "rb"):
            if ln[:1] == b">":
                ids[i] = gid[ln[1:].split(None, 1)[0].decode()]  # KeyError: the rung didn't search masked.faa's proteins
                i += 1
        assert i == sh["offset"] + sh["n"], sh["path"]
    return ids


ap = argparse.ArgumentParser()
ap.add_argument("--rung", required=True)
ap.add_argument("--masked", required=True)
ap.add_argument("--vs", nargs="*", default=[])
a = ap.parse_args()

names, unc, base = read_masked(a.masked)
ids = rung_ids(a.rung, {n: i for i, n in enumerate(names)})
total = int(unc.sum())
o = np.sort(ids)
reach = uncovered_in(unc, base[o], base[o + 1])  # what the rung searched: its proteins' uncovered residues
S, E = covered(a.rung, base[ids])
r = uncovered_in(unc, S, E)
print(f"{Path(a.rung).name}: {len(ids):,} of masked.faa's {len(names):,} proteins, holding {reach:,} of its "
      f"{total:,} uncovered residues ({reach / total:.3f}); its weefams cover {r:,} ({r / total:.4f})")
for v in a.vs:
    s, e = covered(v, base)
    x = uncovered_in(unc, s, e)
    both = uncovered_in(unc, *merge_intervals(np.r_[S, s], np.r_[E, e]))
    print(f"  {v}: {x:,} ({x / total:.4f}); shared with the rung {r + x - both:,}, beyond it {both - r:,}; "
          f"together {both / total:.4f}")
