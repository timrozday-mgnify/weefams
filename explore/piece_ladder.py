"""An identity ladder over pieces: each rung clusters the previous rung's representatives (docs/weefams-pieces.md).

  python explore/piece_ladder.py DIR --hits pfam_subset_hits.parquet --name NAME [--reps rep|cons]
                                 [--rungs 0.9,0.7,0.5,0.3,p] [--cov 0.6] [--linclust 0.7] [-s 4] [--threads 12]

DIR is a piece_cluster.py directory (pieces.faa, whole.faa). A rung is an identity (rungs >= --linclust use linclust,
k-mers only; lower ones cluster at sensitivity -s) or p, a profile round. An identity ending in f (0.95f) is a fragment
rung: the member must be covered (--frag-cov, cov-mode 1), not both, so a fragment folds into the piece containing it;
safe only at high identity. Each rung's representatives go on to the next:
  rep   the cluster's representative piece (MMseqs2's own cascade does this)
  cons  the consensus of the cluster's members aligned to its representative (result2profile, profile2consensus):
        nearer every member than any one member is, and the same length and frame as the representative
p: each previous-rung cluster's profile searched against that rung's representatives (E <= 1e-3, the same coverage),
clustered by set cover. Below 30% identity, so it can join what sequence rungs can't; p,p is two rounds.
Every piece is followed through the rungs to its last cluster, then scored as piece_cluster.py scores (reach, purity,
together), with each rung's clusters and CPU.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import duckdb
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from piece_cluster import score  # noqa: E402


def mm(log, *a):
    t = time.time()
    r = subprocess.run(["/usr/bin/time", "mmseqs", *map(str, a)], capture_output=True, text=True)
    log.write(r.stdout + r.stderr)
    if r.returncode:
        raise SystemExit(f"mmseqs {a[0]} failed:\n{r.stderr[-2000:]}")
    p = r.stderr.strip().splitlines()[-1].split()  # "  1.2 real  3.4 user  0.5 sys"
    return float(p[2]) + float(p[4]), time.time() - t


def tsv_map(path):
    m = {}
    for ln in open(path):
        r, x = ln.split()[:2]
        m[x] = r
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--hits", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--reps", default="cons", choices=["rep", "cons"])
    ap.add_argument("--rungs", default="0.9,0.7,0.5,0.3")
    ap.add_argument("--cov", type=float, default=0.6)
    ap.add_argument("--linclust", type=float, default=0.7, help="rungs at or above this identity use linclust")
    ap.add_argument("--frag-cov", type=float, default=0.75, help="member coverage at a fragment rung (0.95f)")
    ap.add_argument("-s", default="4", help="cluster's sensitivity for the rungs below --linclust")
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    d = Path(a.dir)
    w = d / f"ladder_{a.name}"
    w.mkdir(exist_ok=True)
    log = open(w / "mmseqs.log", "w")
    th = ["--threads", a.threads]
    cov = ["-c", a.cov, "--cov-mode", 0]

    mm(log, "createdb", d / "pieces.faa", w / "in0")
    owner = {}  # piece -> its current representative's header
    first = True
    rows = []
    db = w / "in0"
    prev = None
    for i, t in enumerate(a.rungs.split(",")):
        clu, tmp = w / f"clu{i}", w / f"tmp{i}"
        frag = False
        if t == "p":  # the previous rung's profiles against its representatives, clustered by set cover
            prof, cpu = w / f"prof{i - 1}", 0.0
            if not Path(f"{prof}.dbtype").exists():  # rep: the previous rung's profiles, made now
                cpu += mm(log, "align", prev, prev, w / f"clu{i - 1}", w / f"alnp{i}", "-a", "-e", "inf", *th)[0]
                cpu += mm(log, "result2profile", prev, prev, w / f"alnp{i}", prof, *th)[0]
            cpu += mm(log, "search", prof, db, w / f"res{i}", tmp, "-e", "1e-3", *cov, "--max-seqs", 1000, *th)[0]
            cpu += mm(log, "clust", db, w / f"res{i}", clu, *th)[0]
        else:
            frag = t.endswith("f")  # fragments: the member covered, not both (a fragment inside a longer piece joins it)
            t = float(t.rstrip("f"))
            how = ["linclust"] if t >= a.linclust else ["cluster", "-s", a.s]
            c = ["-c", a.frag_cov, "--cov-mode", 1] if frag else cov
            cpu, _ = mm(log, how[0], db, clu, tmp, "--min-seq-id", t, *c, *how[1:], *th)
        cpu += mm(log, "createtsv", db, db, clu, w / f"clu{i}.tsv", *th)[0]
        m = tsv_map(w / f"clu{i}.tsv")
        owner = dict(m) if first else {p: m[r] for p, r in owner.items()}
        first = False
        nxt = w / f"in{i + 1}"
        if a.reps == "rep":
            cpu += mm(log, "createsubdb", clu, db, nxt)[0]
            cpu += mm(log, "createsubdb", clu, f"{db}_h", f"{nxt}_h")[0]
        else:
            cpu += mm(log, "align", db, db, clu, w / f"aln{i}", "-a", "-e", "inf", *th)[0]
            cpu += mm(log, "result2profile", db, db, w / f"aln{i}", w / f"prof{i}", *th)[0]
            cpu += mm(log, "profile2consensus", w / f"prof{i}", nxt, *th)[0]
        rows.append((t if t == "p" else f"{t:.0%}{'f' if frag else ''}", len(set(m.values())), cpu))
        prev, db = db, nxt

    with open(w / "final_cluster.tsv", "w") as f:
        for p, r in owner.items():
            f.write(f"{r}\t{p}\n")
    prots = np.array([int(ln[1:]) for ln in open(d / "whole.faa") if ln[0] == ">"], np.int64)
    duckdb.sql("CREATE TABLE s AS SELECT unnest($1) AS protein_id", params=[prots.tolist()])
    h = duckdb.sql(f"SELECT protein_id, pfam_accession, env_from, env_to, hmm_from, hmm_to FROM '{a.hits}' "
                   "JOIN s USING (protein_id)").fetchnumpy()
    dp, df, d0, d1, hf, ht = (h[k].astype(np.int64) for k in ("protein_id", "pfam_accession", "env_from", "env_to",
                                                             "hmm_from", "hmm_to"))
    piece = max(len(ln.strip()) for ln in open(d / "pieces.faa") if ln[0] != ">")
    nclu, tog, res = score(w / "final_cluster.tsv", False, dp, df, d0, d1, hf, ht, piece)
    rungs = ", ".join(f"{n} {k:,} ({c:.0f} CPU-s)" for n, k, c in rows)
    print(f"{a.name}: rungs {rungs}")
    print(f"| {a.name} | {nclu:,} | {tog:.3f} | " + " | ".join(f"{res[m][0]:.3f} | {res[m][1]:.3f}" for m in (2, 5, 10))
          + f" | {sum(c for _, _, c in rows):.0f} |")


if __name__ == "__main__":
    main()
