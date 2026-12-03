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


def covered(run, starts, ok=None):
    """Disjoint intervals of masked.faa's coordinates under run's accepted weefams' occurrences; starts[p] is where
    the run's protein p begins in those coordinates, and ok[p] whether it is in masked.faa at all."""
    wins, _ = wee_map(np.load(Path(run) / "weefams.chain.npz"))
    ss, es = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)]

    def per_file(_w, p, s, e):
        if ok is not None:
            s, e = s[ok[p]], e[ok[p]]
        s, e = merge_intervals(s, e)
        ss.append(s), es.append(e)

    occurrences(run, starts, wins, per_file)
    return merge_intervals(np.concatenate(ss), np.concatenate(es))


def rung_ids(rung, gid):
    """masked.faa's index of each of the rung's protein ids, from its proteins.json and shards."""
    pj = json.load(open(Path(rung) / "proteins.json"))
    ids = np.full(pj["total"], -1, np.int64)
    for sh in pj["shards"]:
        i = sh["offset"]
        for ln in open(Path(rung) / sh["path"], "rb"):
            if ln[:1] == b">":
                ids[i] = gid.get(ln[1:].split(None, 1)[0].decode(), -1)  # -1: not in masked.faa
                i += 1
        assert i == sh["offset"] + sh["n"], sh["path"]
    return ids


def shard_names(rung, which):
    """The names of the rung's proteins with these ids."""
    pj, want, out = json.load(open(Path(rung) / "proteins.json")), set(which.tolist()), []
    for sh in pj["shards"]:
        i = sh["offset"]
        for ln in open(Path(rung) / sh["path"], "rb"):
            if ln[:1] == b">":
                if i in want:
                    out.append(ln[1:].decode())
                i += 1
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", required=True)
    ap.add_argument("--masked", required=True)
    ap.add_argument("--vs", nargs="*", default=[])
    a = ap.parse_args()

    names, unc, base = read_masked(a.masked)
    ids = rung_ids(a.rung, {n: i for i, n in enumerate(names)})
    ok = ids >= 0
    if not ok.all():  # the rung searched proteins masked.faa doesn't have: a different input, or stale shards
        print(f"warning: {(~ok).sum():,} of the rung's {len(ids):,} proteins aren't in {a.masked} (left out), e.g. "
              f"{', '.join(n.split()[0] for n in shard_names(a.rung, np.flatnonzero(~ok)[:3]))}")
    total = int(unc.sum())
    o = np.sort(ids[ok])
    reach = uncovered_in(unc, base[o], base[o + 1])  # what the rung searched: its proteins' uncovered residues
    S, E = covered(a.rung, base[ids.clip(0)], ok)
    r = uncovered_in(unc, S, E)
    print(f"{Path(a.rung).name}: {ok.sum():,} of masked.faa's {len(names):,} proteins, holding {reach:,} of its "
          f"{total:,} uncovered residues ({reach / total:.3f}); its weefams cover {r:,} ({r / total:.4f})")
    for v in a.vs:
        s, e = covered(v, base)
        x = uncovered_in(unc, s, e)
        both = uncovered_in(unc, *merge_intervals(np.r_[S, s], np.r_[E, e]))
        print(f"  {v}: {x:,} ({x / total:.4f}); shared with the rung {r + x - both:,}, beyond it {both - r:,}; "
              f"together {both / total:.4f}")
