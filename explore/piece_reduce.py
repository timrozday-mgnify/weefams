"""Fewer pieces: high-identity collapse against density, and masking (docs/weefams-pieces.md).

  python explore/piece_reduce.py OUT --faa proteins.faa [--hits pfam_subset_hits.parquet]
                                 [--fractions 0.03125,0.125,0.5,1] [--piece 100 --step 50] [--threads 12]

collapse: for nested hash samples of the proteins (a fraction f keeps proteins whose hash is below f), chop into pieces
and run the cheap first rungs, recording pieces left after each:
  95     linclust 95%, 0.6 coverage of both
  95+f   then 95% again, the member covered 0.75 (cov-mode 1): fragments fold into the piece containing them
  90+f   linclust 90%, 0.6 of both, then the fragment rung at 90%
The subset is whole 30% groups, so at f = 1 it is as dense as the full data for its families.
mask (--hits): with the proteins' Pfam envelopes masked, the pieces left when only unmasked stretches of at least
--min-region residues are chopped, against chopping whole proteins.
"""
import argparse
import subprocess
from pathlib import Path

import numpy as np

H = np.uint64(0x9E3779B97F4A7C15)


def starts(L, piece, step):
    s = list(range(0, max(L - piece, 0) + 1, step))
    if s[-1] + piece < L:
        s.append(L - piece)
    return s


def mm(*a):

    r = subprocess.run(["/usr/bin/time", "mmseqs", *map(str, a)], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr[-2000:])
    p = r.stderr.strip().splitlines()[-1].split()
    return float(p[2]) + float(p[4])


def nreps(tsv):
    return len({ln.split("\t", 1)[0] for ln in open(tsv)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--faa", required=True)
    ap.add_argument("--hits")
    ap.add_argument("--fractions", default="0.03125,0.125,0.5,1")
    ap.add_argument("--piece", type=int, default=100)
    ap.add_argument("--step", type=int, default=50)
    ap.add_argument("--min-region", type=int, default=60)
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    th = ["--threads", a.threads]

    if a.hits:  # masking
        import duckdb
        h = duckdb.sql(f"SELECT protein_id, env_from, env_to FROM '{a.hits}' ORDER BY protein_id").fetchnumpy()
        hp, h0, h1 = (h[k].astype(np.int64) for k in ("protein_id", "env_from", "env_to"))
        whole = masked = res = res_m = nprot = 0
        name = None
        seq = []

        def tally(name, s):
            nonlocal whole, masked, res, res_m, nprot
            L = len(s)
            nprot += 1
            res += L
            whole += len(starts(L, a.piece, a.step))
            cov = np.zeros(L + 1, np.int32)
            lo, hi = np.searchsorted(hp, name), np.searchsorted(hp, name, "right")
            for x0, x1 in zip(h0[lo:hi], h1[lo:hi]):
                cov[max(x0 - 1, 0)] += 1
                cov[min(x1, L)] -= 1
            free = np.cumsum(cov)[:L] == 0
            res_m += free.sum()
            # unmasked stretches of >= min_region, each chopped on its own
            e = np.flatnonzero(np.diff(np.r_[0, free.astype(np.int8), 0]))
            for b0, b1 in zip(e[::2], e[1::2]):
                if b1 - b0 >= a.min_region:
                    masked += len(starts(b1 - b0, a.piece, a.step))

        for ln in open(a.faa):
            if ln[0] == ">":
                if name is not None:
                    tally(name, "".join(seq))
                name, seq = int(ln[5:].split()[0]), []
            else:
                seq.append(ln.strip())
        tally(name, "".join(seq))
        print(f"mask: {nprot:,} proteins, {res:,} residues; unmasked {res_m / res:.3f} of residues")
        print(f"mask: pieces from whole proteins {whole:,}; from unmasked stretches >= {a.min_region}: {masked:,} "
              f"({masked / whole:.3f})")
        return

    ids = np.array([int(ln[5:].split()[0]) for ln in open(a.faa) if ln[0] == ">"], np.uint64)
    hv = (ids * H) / np.float64(2 ** 64)
    print("| proteins | pieces | 95% | 95% + fragment | 90% + fragment | CPU s (95 + f) |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for f in (float(x) for x in a.fractions.split(",")):
        w = out / f"f{f:g}"
        w.mkdir(exist_ok=True)
        keep = set(ids[hv < f].tolist())
        np_ = 0
        with open(w / "pieces.faa", "w") as q:
            name, seq = None, []
            for ln in open(a.faa):
                if ln[0] == ">":
                    if name in keep:
                        s = "".join(seq)
                        for b in starts(len(s), a.piece, a.step):
                            q.write(f">{name}_{b}\n{s[b:b + a.piece]}\n")
                            np_ += 1
                    name, seq = int(ln[5:].split()[0]), []
                else:
                    seq.append(ln.strip())
            if name in keep:
                s = "".join(seq)
                for b in starts(len(s), a.piece, a.step):
                    q.write(f">{name}_{b}\n{s[b:b + a.piece]}\n")
                    np_ += 1
        mm("createdb", w / "pieces.faa", w / "p")
        got = {}
        cpu = 0.0
        for tag, idt in (("95", 0.95), ("90", 0.90)):
            c = mm("linclust", w / "p", w / f"c{tag}", w / f"tmp{tag}", "--min-seq-id", idt, "-c", 0.6,
                   "--cov-mode", 0, "--split-memory-limit", "12G", *th)
            mm("createsubdb", w / f"c{tag}", w / "p", w / f"r{tag}")
            mm("createsubdb", w / f"c{tag}", w / "p_h", w / f"r{tag}_h")
            c += mm("linclust", w / f"r{tag}", w / f"cf{tag}", w / f"tmpf{tag}", "--min-seq-id", idt, "-c", 0.75,
                    "--cov-mode", 1, "--split-memory-limit", "12G", *th)
            mm("createtsv", w / "p", w / "p", w / f"c{tag}", w / f"c{tag}.tsv", *th)
            mm("createtsv", w / f"r{tag}", w / f"r{tag}", w / f"cf{tag}", w / f"cf{tag}.tsv", *th)
            got[tag] = (nreps(w / f"c{tag}.tsv"), nreps(w / f"cf{tag}.tsv"))
            if tag == "95":
                cpu = c
        n = len(keep)
        print(f"| {n:,} | {np_:,} | {got["95"][0] / np_:.3f} | {got["95"][1] / np_:.3f} | {got["90"][1] / np_:.3f} "
              f"| {cpu:.0f} |", flush=True)
        for x in w.glob("tmp*"):
            subprocess.run(["rm", "-rf", str(x)])


if __name__ == "__main__":
    main()
