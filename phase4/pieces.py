"""Clustering of protein pieces to 30% and below, with a cost record per stage (docs/weefams-pieces-hpc.md).

  pieces.py chop   --release R --clusters C --frac f --out D/pieces.faa [--piece 100 --step 50]
  pieces.py ladder --release R --clusters C --frac f --dir D [--rungs 0.5,0.3,p,p] [--max-seqs 1000] [--threads n]
                   [--mem-gb g]
  pieces.py scale  DIR... [--full-pieces 6.3e9]
  pieces.py --selftest

chop: the MGnify90 representatives (every member of C, the 30% table) whose hash(protein_id) is below f, read from
R/mgy_protein_sequences.parquet, cut into pieces of --piece residues every --step (the last piece ends at the protein's
end; shorter proteins are one piece), named MGYP<12 digits>_<start>. One DuckDB job. Hash fractions are nested: a
fraction holds every smaller one, at the density the full data has over that fraction.

ladder: chop, then the recommended ladder (docs/weefams-pieces.md): rungs >= --linclust run MMseqs2 linclust, lower
identities run cluster -s 4, p is a profile round (the previous rung's profiles searched against its consensus
representatives at E <= 1e-3, at most --max-seqs hits each, clustered by set cover). Coverage 0.6 of both. After each rung its clusters are written
as D/rung<i>.tsv (representative, member) and, but for the last, the next rung's input is each cluster's consensus. Intermediate
databases are deleted once no later stage reads them, so the disk peak is what a full run would hold.
Every stage runs as a child process and is recorded in D/stages.tsv: wall s, CPU s (user + sys, children included),
peak RSS, the directory's peak and final size (polled every 15 s). A resubmission skips the stages already recorded.
Last, compose: each piece's final cluster (D/final.parquet: piece, cluster), the same as D/clusters.tsv.gz
(representative, member, sorted by representative: the pipeline's CLUSTERS, whose members MGYP<12 digits>_<start> are
read as pieces of --piece residues), and D/summary.json (pieces, proteins, clusters per rung, final cluster sizes).

scale: fits log(cost) against log(pieces) per stage over the fractions' D/stages.tsv and extrapolates to
--full-pieces: CPU-h, wall h (at the largest fraction's CPU / wall, so on one node of the pilot's size), peak RSS,
peak disk.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

PIECE, STEP = 100, 50
COLS = ["stage", "wall_s", "cpu_s", "rss_gb", "disk_peak_gb", "disk_end_gb"]


def du(d):
    n = 0
    for root, _, files in os.walk(d):
        for f in files:
            try:
                n += os.lstat(os.path.join(root, f)).st_blocks * 512
            except FileNotFoundError:
                pass
    return n / 2**30


def chop(a):
    import duckdb
    con = duckdb.connect()
    tmp = Path(a.out).parent / "duckdb_tmp"
    con.execute(f"SET temp_directory = '{tmp}'")
    if a.threads:
        con.execute(f"SET threads = {a.threads}")
    if a.mem_gb:
        con.execute(f"SET memory_limit = '{int(a.mem_gb * 0.8)}GB'")
    # hash < f * 2^64; f = 1 keeps all
    cut = "" if a.frac >= 1 else f"WHERE hash(id) < CAST({a.frac!r} * 18446744073709551615 AS UBIGINT)"
    con.execute(f"""
        COPY (
          WITH reps AS (SELECT DISTINCT id FROM (SELECT CAST(substr(m, 5) AS BIGINT) AS id
                        FROM read_csv('{a.clusters}', delim='\t', header=false, columns={{'r': 'VARCHAR', 'm': 'VARCHAR'}}))
                        {cut}),
          s AS (SELECT protein_id, sequence, length(sequence) AS L
                FROM read_parquet('{a.release}/mgy_protein_sequences.parquet') SEMI JOIN reps ON protein_id = reps.id),
          p AS (SELECT protein_id, sequence,
                       unnest(list_distinct(list_append(range(0, greatest(L - {a.piece}, 0) + 1, {a.step}),
                                                        greatest(L - {a.piece}, 0)))) AS b FROM s)
          SELECT '>' || printf('MGYP%012d', protein_id) || '_' || b, substr(sequence, b + 1, {a.piece}) FROM p
        ) TO '{a.out}' (FORMAT csv, DELIMITER E'\n', HEADER false, QUOTE '', ESCAPE '')""")
    shutil.rmtree(tmp, ignore_errors=True)


class Ladder:
    def __init__(self, a):
        self.a, self.d = a, Path(a.dir)
        self.d.mkdir(parents=True, exist_ok=True)
        self.st = self.d / "stages.tsv"
        if not self.st.exists():
            self.st.write_text("\t".join(COLS) + "\n")
        self.done = {ln.split("\t")[0] for ln in self.st.read_text().splitlines()[1:]}
        self.log = open(self.d / "stages.log", "a")

    def stage(self, name, cmd):
        """Run cmd as a child; record wall, CPU (rusage of the child and its waited-for descendants), peak RSS, disk."""
        if name in self.done:
            return
        print(f"{time.strftime('%H:%M:%S')} {name}: {' '.join(map(str, cmd))}", file=self.log, flush=True)
        t, peak = time.time(), du(self.d)
        p = subprocess.Popen(list(map(str, cmd)), stdout=self.log, stderr=subprocess.STDOUT)
        last = 0.0
        while True:
            pid, status, ru = os.wait4(p.pid, os.WNOHANG)
            if pid:
                break
            if time.time() - last >= 15:
                peak, last = max(peak, du(self.d)), time.time()
            time.sleep(0.2)
        if os.waitstatus_to_exitcode(status):
            raise SystemExit(f"stage {name} failed: see {self.d / 'stages.log'}")
        end = du(self.d)
        rss = ru.ru_maxrss / (2**30 if sys.platform == "darwin" else 2**20)  # bytes on macOS, KiB on Linux
        row = [name, time.time() - t, ru.ru_utime + ru.ru_stime, rss, max(peak, end), end]
        with open(self.st, "a") as f:
            f.write("\t".join(str(x) if isinstance(x, str) else f"{x:.2f}" for x in row) + "\n")
        self.done.add(name)

    def rm(self, *names):
        """Delete files and directories named n or n.*, and symlinks n_*: later databases' headers link to in0's
        headers (in0_h, in0.lookup, in0.source), which are kept."""
        for n in names:
            for p in [*self.d.glob(n), *self.d.glob(f"{n}.*"), *self.d.glob(f"{n}_*")]:
                if p.is_symlink() or (p.name.startswith(f"{n}.") and p.suffix not in (".lookup", ".source")) \
                        or p.name == n:
                    shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()

    def run(self):
        a, d = self.a, self.d
        me = [sys.executable, __file__]
        th = ["--threads", a.threads]
        mem = ["--split-memory-limit", f"{int(a.mem_gb * 0.7)}G"] if a.mem_gb else []
        cov = ["-c", a.cov, "--cov-mode", 0]
        mm = ["mmseqs"]
        self.stage("chop", [*me, "chop", "--release", a.release, "--clusters", a.clusters, "--frac", a.frac,
                            "--out", d / "pieces.faa", "--piece", a.piece, "--step", a.step,
                            "--threads", a.threads, "--mem-gb", a.mem_gb])
        self.stage("createdb", [*mm, "createdb", d / "pieces.faa", d / "in0"])
        self.rm("pieces.faa")
        rungs = a.rungs.split(",")
        for i, t in enumerate(rungs):
            db, clu, tmp = d / f"in{i}", d / f"clu{i}", d / f"tmp{i}"
            if t == "p":  # the previous rung's profiles against its consensus representatives, then set cover
                self.stage(f"r{i}_search", [*mm, "search", d / f"prof{i - 1}", db, d / f"res{i}", tmp, "-e", "1e-3",
                                            *cov, "--max-seqs", a.max_seqs, *th, *mem])
                self.rm(f"tmp{i}")
                self.stage(f"r{i}_clust", [*mm, "clust", db, d / f"res{i}", clu, *th])
                self.rm(f"res{i}")
            else:
                ident = float(t)
                how = ["linclust"] if ident >= a.linclust else ["cluster", "-s", a.s]
                self.stage(f"r{i}_{how[0]}{t}", [*mm, how[0], db, clu, tmp, "--min-seq-id", ident, *cov, *how[1:],
                                                 *th, *mem])
                self.rm(f"tmp{i}")
            self.stage(f"r{i}_tsv", [*mm, "createtsv", db, db, clu, d / f"rung{i}.tsv", *th])
            if i + 1 < len(rungs):  # the next rung's input: consensus representatives (and profiles, for a p round)
                self.stage(f"r{i}_align", [*mm, "align", db, db, clu, d / f"aln{i}", "-a", "-e", "inf", *th])
                self.stage(f"r{i}_profile", [*mm, "result2profile", db, db, d / f"aln{i}", d / f"prof{i}", *th])
                self.rm(f"aln{i}")
                self.stage(f"r{i}_consensus", [*mm, "profile2consensus", d / f"prof{i}", d / f"in{i + 1}", *th])
            # no later stage reads this rung's input or clusters, nor the profiles before it
            self.rm(f"in{i}", f"clu{i}", f"prof{i - 1}")
        self.stage("compose", [*me, "compose", "--dir", d, "--rungs", len(rungs), "--threads", a.threads,
                               "--mem-gb", a.mem_gb, "--frac", a.frac])


def compose(a):
    """Each piece's final cluster: rung0 maps pieces to representatives, each later rung maps those onward."""
    import duckdb
    d = Path(a.dir)
    con = duckdb.connect()
    con.execute(f"SET temp_directory = '{d / 'duckdb_tmp'}'")
    con.execute(f"SET threads = {a.threads}")
    if a.mem_gb:
        con.execute(f"SET memory_limit = '{int(a.mem_gb * 0.8)}GB'")
    rd = "read_csv('{}', delim='\t', header=false, columns={{'r': 'VARCHAR', 'm': 'VARCHAR'}})"
    per = []
    for i in range(a.rungs):
        n, k = con.execute(f"SELECT count(*), count(DISTINCT r) FROM {rd.format(d / f'rung{i}.tsv')}").fetchone()
        per.append({"rung": i, "in": n, "clusters": k})
    q = f"SELECT m AS piece, r AS c FROM {rd.format(d / 'rung0.tsv')}"
    for i in range(1, a.rungs):
        q = f"SELECT x.piece, y.r AS c FROM ({q}) x JOIN {rd.format(d / f'rung{i}.tsv')} y ON x.c = y.m"
    con.execute(f"COPY (SELECT piece, c AS cluster FROM ({q})) TO '{d / 'final.parquet'}' (FORMAT parquet)")
    # the pipeline's CLUSTERS (profile-clusters): representative, member; a cluster's rows together
    con.execute(f"COPY (SELECT cluster, piece FROM '{d / 'final.parquet'}' ORDER BY cluster, piece) "
                f"TO '{d / 'clusters.tsv.gz'}' (FORMAT csv, DELIMITER '\t', HEADER false, QUOTE '', COMPRESSION gzip)")
    cur = con.execute(f"""SELECT count(*) AS clusters, sum(n) AS pieces, count(*) FILTER (n = 1) AS singletons,
        count(*) FILTER (n >= 5) AS ge5, count(*) FILTER (n >= 25) AS ge25, count(*) FILTER (n >= 100) AS ge100,
        sum(n) FILTER (n >= 5) AS pieces_in_ge5, max(n) AS largest,
        (SELECT count(DISTINCT split_part(piece, '_', 1)) FROM '{d / 'final.parquet'}') AS proteins
        FROM (SELECT cluster, count(*) AS n FROM '{d / 'final.parquet'}' GROUP BY cluster)""")
    sizes = dict(zip([c[0] for c in cur.description], cur.fetchone()))
    out = {"frac": a.frac, "rungs": per, **{k: int(v) for k, v in sizes.items()}}
    (d / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    shutil.rmtree(d / "duckdb_tmp", ignore_errors=True)


def fit(xs, ys):
    """Least squares of log y on log x: (exponent, y at x = 1)."""
    import numpy as np
    lx, ly = np.log(xs), np.log(np.maximum(ys, 1e-9))
    b, c = np.polyfit(lx, ly, 1) if len(xs) > 1 else (1.0, ly[0] - lx[0])
    return b, np.exp(c)


def scale(a):
    import numpy as np
    runs = []
    for d in map(Path, a.dirs):
        s = json.loads((d / "summary.json").read_text())
        rows = [ln.split("\t") for ln in (d / "stages.tsv").read_text().splitlines()[1:]]
        runs.append((s["pieces"], s, {r[0]: list(map(float, r[1:])) for r in rows}))
    runs.sort(key=lambda r: r[0])
    xs = np.array([r[0] for r in runs], float)
    full = a.full_pieces
    print(f"fractions: " + ", ".join(f"{r[1]['frac']:g} ({r[0]:,.0f} pieces)" for r in runs))
    print(f"\n| stage | CPU exponent | CPU-h at {full:.2g} pieces | wall h (pilot's threads) | "
          f"RSS exponent | RSS GB | disk peak GB |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    tot_cpu = tot_wall = 0.0
    rss_max = disk_max = 0.0
    for st in runs[-1][2]:
        have = [(x, r[2][st]) for x, r in zip(xs, runs) if st in r[2]]
        x = np.array([h[0] for h in have])
        v = np.array([h[1] for h in have])  # wall, cpu, rss, disk peak, disk end
        bc, cc = fit(x, v[:, 1])
        br, cr = fit(x, v[:, 2])
        bd, cd = fit(x, v[:, 3])
        cpu = cc * full ** bc / 3600
        wall = cpu / max(v[-1, 1] / max(v[-1, 0], 1e-9), 1.0)  # the largest fraction's CPU / wall carried over
        rss, disk = cr * full ** br, cd * full ** bd
        tot_cpu, tot_wall = tot_cpu + cpu, tot_wall + wall
        rss_max, disk_max = max(rss_max, rss), max(disk_max, disk)
        print(f"| {st} | {bc:.2f} | {cpu:,.0f} | {wall:,.1f} | {br:.2f} | {rss:,.0f} | {disk:,.0f} |")
    print(f"| **total** | | **{tot_cpu:,.0f}** | **{tot_wall:,.0f}** | | **{rss_max:,.0f}** (max) | "
          f"**{disk_max:,.0f}** (max) |")
    print("\nclusters (final) per fraction: " + ", ".join(
        f"{r[1]['frac']:g}: {r[1]['clusters']:,} ({r[1]['clusters'] / r[0]:.3f} per piece, {r[1]['ge25']:,} >= 25)"
        for r in runs))
    print("rung reduction (clusters / in): " + "; ".join(
        f"{r[1]['frac']:g}: " + ", ".join(f"{p['clusters'] / p['in']:.3f}" for p in r[1]["rungs"]) for r in runs))


def selftest():
    import numpy as np
    b, c = fit(np.array([1e3, 1e4, 1e5]), np.array([2e3, 2e4 * 10 ** 0.2, 2e5 * 10 ** 0.4]))
    assert abs(b - 1.2) < 1e-9 and abs(c - 2e3 / 1e3 ** 1.2) < 1e-6, (b, c)
    import duckdb
    got = duckdb.sql(f"SELECT list_sort(list_distinct(list_append(range(0, greatest(L - 100, 0) + 1, 50), "
                     f"greatest(L - 100, 0)))) FROM (VALUES (60), (100), (150), (230)) t(L)").fetchall()
    assert [g[0] for g in got] == [[0], [0], [0, 50], [0, 50, 100, 130]], got
    print("pieces selftest ok")


def main():
    if sys.argv[1:] == ["--selftest"]:
        return selftest()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("chop", "ladder", "compose"):
        p = sub.add_parser(name)
        p.add_argument("--frac", type=float, default=1.0)
        p.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
        p.add_argument("--mem-gb", type=float, default=0)
        if name != "compose":
            p.add_argument("--release", required=True)
            p.add_argument("--clusters", required=True)
            p.add_argument("--piece", type=int, default=PIECE)
            p.add_argument("--step", type=int, default=STEP)
    sub.choices["chop"].add_argument("--out", required=True)
    lad = sub.choices["ladder"]
    lad.add_argument("--dir", required=True)
    lad.add_argument("--rungs", default="0.5,0.3,p,p")
    lad.add_argument("--linclust", type=float, default=0.5, help="identities at or above this run linclust")
    lad.add_argument("-s", default="4", help="cluster's sensitivity below --linclust")
    lad.add_argument("--cov", type=float, default=0.6)
    lad.add_argument("--max-seqs", type=int, default=1000, help="hits kept per profile in a p round")
    sub.choices["compose"].add_argument("--dir", required=True)
    sub.choices["compose"].add_argument("--rungs", type=int, required=True)
    sc = sub.add_parser("scale")
    sc.add_argument("dirs", nargs="+")
    sc.add_argument("--full-pieces", type=float, default=6.3e9)
    a = ap.parse_args()
    {"chop": chop, "ladder": lambda a: Ladder(a).run(), "compose": compose, "scale": scale}[a.cmd](a)


if __name__ == "__main__":
    main()
