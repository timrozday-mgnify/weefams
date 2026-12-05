"""Where WBUILD's CPU goes: FAMSA, hmmbuild, the self-recall search, the information columns (weefams-hierarchy.md, H4).

  python explore/wbuild_timing.py DIR BATCH OF

Runs `stages.py wbuild` on DIR (a WBUILD directory: vtree.pkl, wnodes.npy, wsample.npz, wmembers_*_BATCH.pkl) with
those calls timed in every worker (process CPU time), and prints each one's share. Writes DIR's usual outputs.
"""
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase4"))
import pyhmmer  # noqa: E402
import stages  # noqa: E402
import weefams as wf  # noqa: E402

LOG = Path(tempfile.mkdtemp()) / "t"


def timed(name, fn):
    def run(*a, **k):
        t = time.process_time()
        try:
            return fn(*a, **k)
        finally:
            with open(f"{LOG}.{os.getpid()}", "a") as f:
                f.write(f"{name}\t{time.process_time() - t}\n")
    return run


class Aligner:
    def __init__(self, a):
        self.a = a

    def align(self, seqs):
        return timed("famsa", self.a.align)(seqs)


class Builder:
    def __init__(self, *a, **k):
        self.b = _Builder(*a, **k)

    def build_msa(self, *a, **k):
        return timed("hmmbuild", self.b.build_msa)(*a, **k)


_aligner, _Builder = wf.aligner, pyhmmer.plan7.Builder
wf.aligner = lambda: Aligner(_aligner())
pyhmmer.plan7.Builder = Builder
wf.region_scores = timed("search", wf.region_scores)
wf.column_stats = timed("info", wf.column_stats)
wf.model_stats = timed("info", wf.model_stats)


def main(d, batch, of):
    t0 = time.time()
    sys.argv = ["stages.py", "wbuild", "--batch", batch, "--of", of, "--dir", d]
    stages.main()
    tot = {}
    for f in LOG.parent.glob("t.*"):
        for ln in open(f):
            k, v = ln.split("\t")
            tot[k] = tot.get(k, 0.0) + float(v)
    s = sum(tot.values())
    print(f"timed calls {s:.0f} CPU-s ({time.time() - t0:.0f} s wall): " +
          ", ".join(f"{k} {v:.0f} ({v / s:.0%})" for k, v in sorted(tot.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main(*sys.argv[1:])
