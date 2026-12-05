"""Initial clusters from chopped sequences, against whole-sequence 30% clusters (docs/weefams-pieces.md).

  python explore/piece_cluster.py OUT --faa proteins.faa --hits pfam_subset_hits.parquet [--n 100000]
                                  [--piece 100 --step 50] [--threads 12] [--runs whole,mm,dm]

Samples --n proteins (lowest hash of the MGYP number), chops each into pieces of --piece residues every --step (the last
piece ends at the protein's end; shorter proteins are one piece), and clusters:
  whole  MMseqs2 easy-cluster on whole proteins, 30% identity, 80% coverage of both (how the 30% clusters were made)
  mm     the same on pieces
  mm60   the same on pieces, 60% coverage of both (pieces of homologues are out of phase by up to step/2)
  dm     DIAMOND cluster on pieces, --approx-id 30 --member-cover 80
  mms    mm60 with MMseqs2's most sensitive prefilter (-s 7.5)
  dms    DIAMOND at 60% cover, with the sensitive cascade (--cluster-steps faster_lin fast default sensitive)
Scored on the Pfam domains of the sampled proteins. A domain is held by its protein's cluster (whole), or by the cluster
of the piece overlapping it most (pieces). For clusters of >= m members (an initial profile's minimum), per m:
  reach      share of domains held by such a cluster (they get an initial profile)
  pure       share of held domains whose cluster's most common family is theirs
and, over all m, together: the chance two copies of one region share a cluster. Copies are two proteins carrying the
family (whole), or two pieces over the same 50 HMM columns of the family (pieces: a piece's family is the domain
covering at least half of it).
"""
import argparse
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

import duckdb
import numpy as np

H = np.uint64(0x9E3779B97F4A7C15)


def read_faa(path, keep):
    name, seq = None, []
    for ln in open(path):
        if ln[0] == ">":
            if name is not None and name in keep:
                yield name, "".join(seq)
            name, seq = int(ln[5:].split()[0]), []
        else:
            seq.append(ln.strip())
    if name is not None and name in keep:
        yield name, "".join(seq)


def run(cmd, log):
    t = time.time()
    r = subprocess.run(["/usr/bin/time", "-l", *cmd], capture_output=True, text=True)
    open(log, "w").write(r.stdout + r.stderr)
    if r.returncode:
        raise SystemExit(f"{cmd[0]} failed, see {log}")
    rss = [int(ln.split()[0]) for ln in r.stderr.splitlines() if "maximum resident set size" in ln]
    return time.time() - t, (rss[0] / 2**30 if rss else float("nan"))


def cpu_of(log):
    # /usr/bin/time -l on macOS: "  12.34 real  56.78 user  1.23 sys"
    for ln in open(log).read().splitlines()[::-1]:
        p = ln.split()
        if len(p) == 6 and p[1] == "real":
            return float(p[2]) + float(p[4])
    return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--faa", required=True)
    ap.add_argument("--hits", required=True)
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--piece", type=int, default=100)
    ap.add_argument("--step", type=int, default=50)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--runs", default="whole,mm,mm60,mms,dm,dms")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # sample: --n proteins of lowest hash (the faa's names, in one pass)
    if not (out / "whole.faa").exists():
        ids = np.array([int(ln[5:].split()[0]) for ln in open(a.faa) if ln[0] == ">"], np.uint64)
        keep = set(ids[np.argsort(ids * H)[:a.n]].tolist())
        with open(out / "whole.faa", "w") as w, open(out / "pieces.faa", "w") as q:
            for p, s in read_faa(a.faa, keep):
                w.write(f">{p}\n{s}\n")
                L = len(s)
                starts = list(range(0, max(L - a.piece, 0) + 1, a.step))
                if starts[-1] + a.piece < L:
                    starts.append(L - a.piece)
                for b in starts:
                    q.write(f">{p}_{b}\n{s[b:b + a.piece]}\n")
    prots = np.array([int(ln[1:]) for ln in open(out / "whole.faa") if ln[0] == ">"], np.int64)
    npieces = sum(1 for ln in open(out / "pieces.faa") if ln[0] == ">")
    print(f"{len(prots):,} proteins, {npieces:,} pieces of {a.piece} every {a.step}")

    # Pfam domains of the sample
    duckdb.sql("CREATE TABLE s AS SELECT unnest($1) AS protein_id", params=[prots.tolist()])
    h = duckdb.sql(f"SELECT protein_id, pfam_accession, env_from, env_to, hmm_from, hmm_to FROM '{a.hits}' JOIN s USING (protein_id)"
                   ).fetchnumpy()
    dp, df, d0, d1, hf, ht = (h[k].astype(np.int64) for k in ("protein_id", "pfam_accession", "env_from", "env_to",
                                                             "hmm_from", "hmm_to"))
    print(f"{len(dp):,} Pfam domains of {len(np.unique(df)):,} families on {len(np.unique(dp)):,} proteins")

    cmds = {
        "whole": lambda: ["mmseqs", "easy-cluster", str(out / "whole.faa"), str(out / "whole"), str(out / "tmp_whole"),
                          "--min-seq-id", "0.3", "-c", "0.8", "--cov-mode", "0", "--threads", str(a.threads)],
        "mm": lambda: ["mmseqs", "easy-cluster", str(out / "pieces.faa"), str(out / "mm"), str(out / "tmp_mm"),
                       "--min-seq-id", "0.3", "-c", "0.8", "--cov-mode", "0", "--threads", str(a.threads)],
        "mm60": lambda: ["mmseqs", "easy-cluster", str(out / "pieces.faa"), str(out / "mm60"), str(out / "tmp_mm60"),
                         "--min-seq-id", "0.3", "-c", "0.6", "--cov-mode", "0", "--threads", str(a.threads)],
        "mms": lambda: ["mmseqs", "easy-cluster", str(out / "pieces.faa"), str(out / "mms"), str(out / "tmp_mms"),
                        "--min-seq-id", "0.3", "-c", "0.6", "--cov-mode", "0", "-s", "7.5", "--threads", str(a.threads)],
        "dms": lambda: ["diamond", "cluster", "-d", str(out / "pieces.faa"), "-o", str(out / "dms_cluster.tsv"),
                        "--approx-id", "30", "--member-cover", "60", "--cluster-steps", "faster_lin", "fast", "default",
                        "sensitive", "-M", "16G", "--threads", str(a.threads)],
        "dm": lambda: ["diamond", "cluster", "-d", str(out / "pieces.faa"), "-o", str(out / "dm_cluster.tsv"),
                       "--approx-id", "30", "--member-cover", "80", "-M", "16G", "--threads", str(a.threads)],
    }
    rows = []
    for k in a.runs.split(","):
        tsv = out / f"{k}_cluster.tsv"
        log = out / f"{k}.log"
        if not tsv.exists():
            wall, rss = run(cmds[k](), log)
            open(out / f"{k}.cost", "w").write(f"{wall}\t{cpu_of(log)}\t{rss}\n")
        wall, cpu, rss = map(float, open(out / f"{k}.cost").read().split())
        rows.append((k, *score(tsv, k == "whole", dp, df, d0, d1, hf, ht, a.piece), wall, cpu, rss))

    ms = (2, 5, 10)
    print("\n| run | clusters | together | " + " | ".join(f"reach m{m} | pure m{m}" for m in ms) +
          " | wall s | CPU s | RSS GB |")
    print("| --- " * (3 + 2 * len(ms) + 3) + "|")
    for k, nclu, tog, res, wall, cpu, rss in rows:
        cells = " | ".join(f"{res[m][0]:.3f} | {res[m][1]:.3f}" for m in ms)
        print(f"| {k} | {nclu:,} | {tog:.3f} | {cells} | {wall:.0f} | {cpu:.0f} | {rss:.1f} |")


def score(tsv, whole, dp, df, d0, d1, hf, ht, piece):
    rep_of = {}
    for ln in open(tsv):
        r, m = ln.split()[:2]
        rep_of[m] = r
    size = Counter(rep_of.values())
    starts = defaultdict(list)
    if not whole:
        for m in rep_of:
            p, b = m.split("_")
            starts[int(p)].append(int(b))
    # each domain's holder: its protein's cluster, or the cluster of the piece overlapping it most
    held = []
    for p, x0, x1 in zip(dp, d0 - 1, d1):  # env is 1-based, inclusive
        if whole:
            held.append(rep_of.get(str(p)))
            continue
        bs = np.array(starts.get(int(p), []))
        ov = np.minimum(bs + piece, x1) - np.maximum(bs, x0) if len(bs) else []
        held.append(rep_of[f"{p}_{bs[np.argmax(ov)]}"] if len(bs) else None)
    hsize = np.array([size[c] if c else 0 for c in held])
    held = np.array([c or "" for c in held])
    # copies of one region: (family) for proteins; (family, 50-column bin of the HMM position) for pieces
    groups = defaultdict(list)
    if whole:
        for f, p in set(zip(df.tolist(), dp.tolist())):
            groups[f].append(rep_of.get(str(p), ""))
    else:
        by_p = defaultdict(list)
        for i, p in enumerate(dp.tolist()):
            by_p[p].append(i)
        for p, bs in starts.items():
            ii = np.array(by_p.get(p, []), int)
            if not len(ii):
                continue
            for b in bs:
                ov = np.minimum(b + piece, d1[ii]) - np.maximum(b, d0[ii] - 1)
                if ov.max() < piece / 2:
                    continue
                j = ii[np.argmax(ov)]
                mid = np.clip(b + piece / 2, d0[j], d1[j])  # piece centre, mapped linearly onto the HMM
                pos = hf[j] + (mid - d0[j]) / max(d1[j] - d0[j], 1) * (ht[j] - hf[j])
                groups[(df[j], int(pos // 50))].append(rep_of[f"{p}_{b}"])
    same = tot = 0
    for g in groups.values():
        n = len(g)
        if n < 2:
            continue
        c = np.array(list(Counter(g).values()))
        same += (c * (c - 1)).sum()
        tot += n * (n - 1)
    res = {}
    for m in (2, 5, 10):
        ok = hsize >= m
        clu_fam = defaultdict(Counter)
        for f, c in zip(df[ok], held[ok]):
            clu_fam[c][f] += 1
        top = {c: cnt.most_common(1)[0][0] for c, cnt in clu_fam.items()}
        pure = np.mean([top[c] == f for f, c in zip(df[ok], held[ok])]) if ok.any() else float("nan")
        res[m] = (ok.mean(), pure)
    return len(size), same / tot, res


if __name__ == "__main__":
    main()
