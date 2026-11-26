"""kfpfam's filter in front of HMMER, for reads against a weefam library: what it loses, at what cost.

Usage: KFPFAM_OLD=filter uv run python explore/readfilter.py WEEFAMS_DIR    # weefams.hmm, proteins.json, shards

Reads: one 50-aa fragment from each of 100,000 held-out proteins (as explore/readtest.py), and each reversed.
Truth: the (read, weefam) pairs HMMER calls at the weefam's own cut (0.01 false positives over 10^9 targets, about
31 bits), and at two cuts below it that a read set of 10^5 could use (-6 and -12 bits: docs/phase4.md "Do weefams need
HMMs?"). HMMER re-scores the candidates, so a pair that is a candidate is a pair that is found.
"""

import json
import os
import re
import resource
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyhmmer

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "phase4"), str(ROOT / "segjoin")]
import segpipe as sp  # noqa: E402
import weefams as wf  # noqa: E402
from boundaries import ALPH  # noqa: E402

D = Path(sys.argv[1])
NEW = sp.FILTER
OLD = Path(os.environ["KFPFAM_OLD"]) if "KFPFAM_OLD" in os.environ else None
READ, N = int(os.environ.get("READ_AA", 50)), 100_000
THREADS = os.environ.get("RAYON_NUM_THREADS", "6")
# name: (binary, seed, T or theta, bar, gate, gapped bar, band, diagonals); theta: a T per weefam from `filter seeds`
MODES = {
    "Mode A": ("old", "4", 6.5, 17, 16.5, 21.25, 8, "best"),
    "Mode A, new": ("new", "4", 6.5, 17, 16.5, 21.25, 8, "best"),
    "Mode A, b15": ("new", "4", 6.5, 17, 16.5, 21.25, 15, "all"),
    "r99": ("new", "10110001", "t3.4", 20, 19.5, 26.25, 7, "best"),
    "r999": ("new", "10110001", "t6.4", 17, 16.5, 23.25, 7, "best"),
    "T7 b20": ("new", "10110001", 7, 20, 18, 26.25, 15, "all"),
    "T7.5 b20": ("new", "10110001", 7.5, 20, 18, 26.25, 15, "all"),
    "T8 b22": ("new", "10110001", 8, 22, 20, 28.25, 15, "all"),
    "T8.5 b22": ("new", "10110001", 8.5, 22, 20, 28.25, 15, "all"),
    "T7 b17": ("new", "10110001", 7, 17, 16.5, 23.25, 15, "all"),
    "T6.5 b17": ("new", "10110001", 6.5, 17, 16.5, 23.25, 15, "all"),
    "top": ("new", "10110001", "t9", 15, 14.5, 21.25, 15, "all"),
}


def reads():
    rng, out = np.random.default_rng(0), []
    seqs = []
    for sh in json.load(open(D / "proteins.json"))["shards"]:
        seqs += [ln.rstrip("\n") for i, ln in enumerate(open(D / sh["path"])) if i % 2]
    p = np.arange(len(seqs))
    ok = ~wf.is_train(p) & (np.array([len(s) for s in seqs]) >= READ)
    for i in np.sort(rng.choice(p[ok], N, replace=False)):
        s = int(rng.integers(0, len(seqs[i]) - READ + 1))
        out.append(seqs[i][s:s + READ])
    return out


def main():
    rs = reads()
    with pyhmmer.plan7.HMMFile(D / "weefams.hmm") as f:
        hmms = list(f)
    block = pyhmmer.easel.DigitalSequenceBlock(ALPH, [
        pyhmmer.easel.TextSequence(name=str(i), sequence=s).digitize(ALPH) for i, s in enumerate(rs)])
    truth = []
    cuts = [h.cutoffs.gathering1 for h in hmms]
    c0 = resource.getrusage(resource.RUSAGE_SELF)
    for m, th in enumerate(pyhmmer.hmmsearch(hmms, block, cpus=6, T=12, domT=12, incT=12, incdomT=12)):
        truth += [(int(h.name), m, h.best_domain.score - cuts[m]) for h in th if len(h.domains)]
    c1 = resource.getrusage(resource.RUSAGE_SELF)
    print(f"{len(hmms):,} weefams, {N:,} reads of {READ} aa; hmmsearch {c1.ru_utime - c0.ru_utime:.0f} CPU-s; "
          f"pairs at cut {sum(s >= 0 for *_, s in truth):,}, cut-6 {sum(s >= -6 for *_, s in truth):,}, "
          f"cut-12 {sum(s >= -12 for *_, s in truth):,}", flush=True)
    t = np.array(truth)
    key = t[:, 0].astype(np.int64) * len(hmms) + t[:, 1].astype(np.int64)
    with tempfile.TemporaryDirectory(dir=D) as tmp:
        tmp = Path(tmp)
        kp = tmp / "kp"
        kp.mkdir()
        lo = np.vstack([np.log2(np.asarray(h.match_emissions)[1:, :20] / sp.Q) for h in hmms])
        np.hstack([lo, np.full((len(lo), 1), -100.0)]).astype(np.float32).tofile(kp / "profile.f32")
        np.array(np.r_[0, np.cumsum([h.M for h in hmms])], np.uint32).tofile(kp / "offs.u32")
        (kp / "accs.txt").write_text("".join(f"w{i}\n" for i in range(len(hmms))))
        (tmp / "ga.tsv").write_text("".join(f"w{i}\t{c - 6}\t{c - 6}\n" for i, c in enumerate(cuts)))
        for name, ss in (("fwd.faa", rs), ("rev.faa", [s[::-1] for s in rs])):
            (tmp / name).write_text("".join(f">{i}\n{s}\n" for i, s in enumerate(ss)))
        subprocess.run([NEW, "seeds", kp, tmp / "ga.tsv", tmp / "seeds.f32", "10110001"], check=True, capture_output=True)
        print(f"{'mode':12} {'T':>14} {'CPU-s':>6} {'cand/read':>9} {'reversed':>8} | pairs lost %, reads lost %: at cut; cut-6; cut-12")
        for name, (which, seed, T, bar, gate, gap, band, dg) in MODES.items():
            b = OLD if which == "old" else NEW
            if b is None:
                continue
            env = dict(os.environ, RAYON_NUM_THREADS=THREADS)
            shown = f"{T}"
            if isinstance(T, str):
                q = np.fromfile(tmp / "seeds.f32", "<f4").reshape(-1, 2, 25)[:, 1] * 0.936
                q = np.maximum.accumulate(q[:, ::-1], 1)[:, ::-1]
                ts = np.array([np.interp(-float(T[1:]), -x, 4.5 + .25 * np.arange(25)) for x in q])
                np.savetxt(tmp / "T.txt", ts, fmt="%.3f")
                env["FILTER_T_FILE"] = str(tmp / "T.txt")
                shown = "{:.1f}/{:.1f}/{:.1f}".format(*np.quantile(ts, [.05, .5, .95]))
            subprocess.run([b, "build", kp, seed, "0" if isinstance(T, str) else str(T), tmp / "i"], check=True, env=env, capture_output=True)
            subprocess.run([b, "tile", kp, tmp / "i", tmp / "t"], check=True, env=env, capture_output=True)
            env.update(FILTER_MIN_GAPPED=str(gap), FILTER_BAND=str(band), FILTER_DIAGONALS=dg)
            got = {}
            for f in ("fwd", "rev"):
                c0 = resource.getrusage(resource.RUSAGE_CHILDREN)
                subprocess.run([b, "join", kp, tmp / "t", str(bar), str(gate), "100000", tmp / f"{f}.faa", tmp / "p.tsv"],
                               check=True, env=env, capture_output=True)
                c1 = resource.getrusage(resource.RUSAGE_CHILDREN)
                a = np.loadtxt(tmp / "p.tsv", usecols=(0, 1), dtype=np.int64, ndmin=2) if (tmp / "p.tsv").stat().st_size else np.zeros((0, 2), np.int64)
                got[f] = (a, c1.ru_utime + c1.ru_stime - c0.ru_utime - c0.ru_stime)
            a, cpu = got["fwd"]
            found = np.isin(key, a[:, 0] * len(hmms) + a[:, 1])
            cells = []
            for c in (0, -6, -12):
                m = t[:, 2] >= c
                r, rf = np.unique(t[m, 0]), np.unique(t[m & found, 0])
                cells.append(f"{100 * (~found[m]).mean():.3f} {100 * (1 - len(rf) / len(r)):.3f}")
            print(f"{name:12} {shown:>14} {cpu:6.1f} {len(a) / N:9.2f} {len(got['rev'][0]) / N:8.3f} | " + "; ".join(cells), flush=True)


if __name__ == "__main__":
    main()
