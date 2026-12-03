"""propose_global.py's and propose_lite.py's reading: the masked proteins as one array of uncovered residues, and a
weefams.nf run's occurrences as intervals over it, file by file (a dense run has billions of occurrences)."""
import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase4"))
from stages import merge_intervals  # noqa: E402


def read_masked(path):
    """Names, the uncovered residues of every protein end to end (uint8, one trailing 0), each protein's start."""
    names, lens, buf = [], [], bytearray()  # one buffer: about 2 bytes a residue at the peak
    for ln in open(path, "rb"):
        if ln[:1] == b">":
            names.append(ln[1:].split(None, 1)[0].decode())
        else:
            ln = ln.rstrip(b"\n")
            lens.append(len(ln))
            buf += ln
    buf += b"X"
    base = np.r_[0, np.cumsum(lens, dtype=np.int64)]
    unc = np.frombuffer(buf, np.uint8) != ord("X")
    del buf
    return names, unc.view(np.uint8), base


def uncovered_in(unc, s, e, chunk=1 << 24):
    """Uncovered residues under disjoint sorted intervals [s, e) of unc's coordinates (unc ends in an extra 0).
    In chunks of residues, as int32 (reduceat otherwise widens its whole input to int64: 8 bytes a residue)."""
    n, out = len(unc) - 1, 0
    for c0 in range(0, n, chunk):
        c1 = min(c0 + chunk, n)
        i, j = np.searchsorted(e, c0, "right"), np.searchsorted(s, c1, "left")  # the intervals overlapping it
        if i < j:
            x, y = np.maximum(s[i:j], c0) - c0, np.minimum(e[i:j], c1) - c0  # clipped to the chunk; y <= c1 - c0
            out += int(np.add.reduceat(unc[c0:c1 + 1], np.c_[x, y].ravel(), dtype=np.int32)[::2].sum())
    return out


def occurrences(run, base, windows, per_file):
    """Each occ_0_*.npz of run, its occurrences of `windows` only: per_file(window, protein, s, e) (s, e as
    [s, e) over base's coordinates) for each file."""
    for f in sorted(glob.glob(str(Path(run) / "occ_0_*_*.npz"))):
        o = np.load(f)
        k = np.isin(o["window"], windows)
        p = o["protein"][k].astype(np.int64)
        b = base[p] if base is not None else 0
        per_file(o["window"][k].astype(np.int64), p, b + o["lo"][k] - 1, b + o["hi"][k])


def wee_map(z):
    """A weefams.chain.npz's windows (sorted) and each one's weefam."""
    w, first = np.unique(z["window"], return_index=True)
    return w, z["win_wee"][first].astype(np.int64)


if __name__ == "__main__":  # self-check
    unc = np.array([1, 1, 0, 1, 0, 0, 1, 1, 0, 0], np.uint8)  # read_masked's trailing 0
    s, e = merge_intervals(np.array([0, 2, 6]), np.array([3, 4, 9]))
    assert uncovered_in(unc, s, e) == 3 + 2 and uncovered_in(unc, s[:0], e[:0]) == 0
    assert all(uncovered_in(unc, s, e, chunk=c) == 5 for c in (1, 2, 3, 4))  # intervals split at chunk edges
    print("masked ok")
