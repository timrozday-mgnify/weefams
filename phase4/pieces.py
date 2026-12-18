"""Clustering of protein pieces to 30% and below, in bounded disk, with a cost record per stage
(docs/weefams-pieces-hpc.md).

  pieces.py ladder --release R --clusters C --frac f --dir D [--shards 8] [--rounds 2] [--chunk-queries 2000000]
                   [--top-k 4] [--max-seqs 1000] [--threads n] [--mem-gb g]
  pieces.py scale  DIR... [--full-pieces 6.3e9]
  pieces.py modules DIR...
  pieces.py --selftest

ladder, in D:
1. chop: the MGnify90 representatives (the members of C, the 30% table) whose hash(protein_id) is below f, from
   R/mgy_protein_sequences.parquet, cut into pieces of --piece residues every --step (the last piece ends at the
   protein's end; a shorter protein is one piece), named MGYP<12 digits>_<start>, written as one gzip FASTA per
   protein-hash shard. Hash fractions are nested: a fraction holds every smaller one, at the full data's density over
   that fraction.
2. Per shard, one after another (keys are global: shard k's from its first piece's number, offs[k]. MMseqs2's keys are
   32-bit, so with --rung30 gpuclust its DBs keep each shard's own (0..n-1) and level and the join add offs[k]; the
   MMseqs2 join and rounds need global keys in the DBs, so all pieces below 2**32):
   createdb (compressed), linclust at 50%, consensus representatives (align, result2profile, profile2consensus), then
   cluster at 30% (-s 4) of those, and its consensus. The shard's pieces DB, profiles and temporary files are deleted
   as soon as they are used: a shard's peak is 1/shards of the whole.
3. --rounds profile rounds, over all shards. Each round's clusters (the 30% clusters, then the last round's) are
   ranked by the pieces they hold, most first. Their consensus is built chunk by chunk and joined (the targets). Then
   chunk by chunk, the profiles of clusters of >= 2 pieces (a singleton's profile is its own sequence, already a
   target) are built, searched against the targets (E <= 1e-3, coverage 0.6 of both, --max-seqs), and reduced to each
   target's --top-k best-ranked queries; the chunk's profiles and hits are then deleted. The round's clusters are a
   greedy cover in rank order: a query is a centre unless a better-ranked centre hit it, a target joins its
   best-ranked centre (it is its own centre if none of its candidates is one). Disk holds one chunk's hits and k
   numbers a target, not every hit (docs/weefams-pieces-hpc.md, Disk).
4. compose: each piece's final cluster: D/final.parquet (piece, cluster) and D/clusters.tsv.gz (representative, member,
   sorted by representative: the pipeline's CLUSTERS, whose members MGYP<12 digits>_<start> are read as pieces of
   --piece residues), and D/summary.json (pieces, proteins, clusters at each level, final cluster sizes).
Every stage runs as a child process, recorded in D/stages.tsv as kind@where (linclust@s3, search@r1c12): wall s, CPU s
(user + sys, descendants included), peak RSS, the directory's peak and final size (polled every 15 s). A resubmission
skips the stages already recorded.

modules: wall time per MMseqs2 module inside each stage kind (prefilter against align in cluster and search: what a GPU
or a custom aligner could take over).

scale: sums each stage kind per fraction, fits log(cost) against log(pieces), and extrapolates to --full-pieces: CPU-h,
wall h (at that fraction's own CPU / wall), peak RSS and peak disk.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

PIECE, STEP = 100, 50
COLS = ["stage", "wall_s", "cpu_s", "rss_gb", "disk_peak_gb", "disk_end_gb"]
SHARD = "hash(protein_id * 2 + 1) % {n}"  # independent of the fraction's hash(protein_id)
# Linclust at 30%: a 13-letter alphabet and 50 k-mers a sequence come within 2 points of cluster -s 4's reach, in linear
# time (docs/weefams-pieces-hpc.md). Both parts of --alph-size: aa:13 alone is read as alphabet size 0.
L13 = ["--alph-size", "aa:13,nucl:5", "-k", 7, "--kmer-per-seq", 50]
# --rung30 gpuclust: explore/gpuclust.py at 30% (on the GPU if the node has one; docs/weefams-pieces-hpc.md)
GPUCLUST = Path(__file__).resolve().parents[1] / "explore" / "gpuclust.py"
# --comp: the identity a pair needs rises with its chance identity (full30's charged, composition-joined clusters)
# --mask (prep's): low-entropy stretches can lower a pair's identity, never raise it above the rest of its alignment's
# --mask-kmers 1.8 (prep's and the k-mer stages'): no k-mers over the lowest-entropy stretches (66k set: 56 -> 36 s on
# the CPU, the families kept; 2.2's dropped them)
MASK30 = ["--mask", 2.2, "--mask-kmers", 1.8]
G30 = ["--id", 0.3, "--alph", 13, "-k", 7, "-m", 50, "--adj", 3, "--passes", 2, "--rounds", 2, "--band", 8, "--gmin", 50, "--comp",
       "--mask-kmers", 1.8]


def du(d):
    n = 0
    for root, _, files in os.walk(d):
        for f in files:
            try:
                n += os.lstat(os.path.join(root, f)).st_blocks * 512
            except FileNotFoundError:
                pass
    return n / 2**30


def connect(d, threads, mem_gb):
    import duckdb
    con = duckdb.connect()
    con.execute(f"SET temp_directory = '{Path(d) / 'duckdb_tmp'}'")
    con.execute(f"SET threads = {threads}")
    if mem_gb:
        con.execute(f"SET memory_limit = '{int(mem_gb * 0.8)}GB'")
    return con


def chop(a):
    """The pieces as a FASTA file a shard, and shards.json: each shard's first key. Two passes: the proteins used, to
    Parquet by shard (one read of the release), then each shard's pieces. DuckDB's PARTITION_BY to CSV held all of its
    output in memory (~1 GB a million proteins: the full release ran out at 128G); to Parquet, and unpartitioned, it
    streams."""
    con = connect(a.dir, a.threads, a.mem_gb)
    con.execute("SET preserve_insertion_order = false")  # the order is free; DuckDB can then stream and spill
    d = Path(a.dir)
    cut = "" if a.frac >= 1 else f"WHERE hash(id) < CAST({a.frac!r} * 18446744073709551615 AS UBIGINT)"
    starts = f"list_distinct(list_append(range(0, greatest(L - {a.piece}, 0) + 1, {a.step}), greatest(L - {a.piece}, 0)))"
    # members must be whole proteins, MGYP<digits>: a piece table's MGYP…_<start> would cast to a wrong id (DuckDB
    # reads _ as a digit separator), so a check of the first rows, then a strict cast that fails on any other row
    bad = con.execute(f"""SELECT m FROM (SELECT m FROM read_csv('{a.clusters}', delim='\t', header=false,
        columns={{'r': 'VARCHAR', 'm': 'VARCHAR'}}) LIMIT 1000) WHERE NOT regexp_full_match(m, 'MGYP[0-9]+') LIMIT 1""").fetchall()
    if bad:
        sys.exit(f"{a.clusters}: member {bad[0][0]!r} is not MGYP<digits>; --clusters is the whole-protein 30% table "
                 "(the MGnify90 representatives'), not a table of pieces such as pieces30's clusters.tsv.gz")
    shutil.rmtree(d / "proteins", ignore_errors=True)
    con.execute(f"""
        COPY (
          WITH reps AS (SELECT id FROM (SELECT CAST(regexp_extract(m, '^MGYP([0-9]+)$', 1) AS BIGINT) AS id
                        FROM read_csv('{a.clusters}', delim='\t', header=false, columns={{'r': 'VARCHAR', 'm': 'VARCHAR'}}))
                        {cut})
          SELECT protein_id, sequence, {SHARD.format(n=a.shards)} AS shard
          FROM read_parquet('{a.release}/mgy_protein_sequences.parquet') SEMI JOIN reps ON protein_id = reps.id
        ) TO '{d / 'proteins'}' (FORMAT parquet, PARTITION_BY (shard), OVERWRITE_OR_IGNORE)""")
    offs = [0]  # every shard's MMseqs2 keys (from offs[k]) are known before any shard runs
    # --whole: the proteins themselves, D/fasta/proteins_<k>.fa.gz, the weefams ladder's PROTEINS for these pieces
    sel = ("SELECT '>' || printf('MGYP%012d', protein_id), sequence FROM read_parquet('{src}/*.parquet')" if a.whole else
           f"""WITH s AS (SELECT protein_id, sequence, length(sequence) AS L FROM read_parquet('{{src}}/*.parquet')),
                  p AS (SELECT protein_id, sequence, unnest({starts}) AS b FROM s)
                  SELECT '>' || printf('MGYP%012d', protein_id) || '_' || b, substr(sequence, b + 1, {a.piece}) FROM p""")
    for k in range(a.shards):
        src = d / "proteins" / f"shard={k}"
        out = d / "fasta" / (f"proteins_{k:03d}.fa.gz" if a.whole else f"shard={k}/pieces.fa.gz")
        n = 0
        if src.exists():  # no proteins in this shard: a small fraction
            out.parent.mkdir(parents=True, exist_ok=True)
            n = con.execute(f"""
                COPY ({sel.format(src=src)}
                ) TO '{out}' (FORMAT csv, DELIMITER E'\n', HEADER false, QUOTE '', ESCAPE '',
                                                COMPRESSION gzip)""").fetchone()[0]
            shutil.rmtree(src)
        offs.append(offs[-1] + n)
    (d / "shards.json").write_text(json.dumps(offs))
    shutil.rmtree(d / "proteins", ignore_errors=True)
    shutil.rmtree(d / "duckdb_tmp", ignore_errors=True)

REKEY = "{off} + ((CAST(k AS HUGEINT) - {base}) % 4294967296 + 4294967296) % 4294967296"


def rekey(a):
    """A shard's keys from --off, in its sequence and header indexes (its lookup keeps them from 0: compose adds the
    offset). Not createdb's --id-offset: an int in MMseqs2 20, read with atoi, so past 2**31 it wraps mod 2**32 (keys
    near 2**64). Keys 0..n-1 (createdb without an offset) move up by --off; any others are --off mod 2**32 on (wrapped,
    or already rekeyed) and are mended mod 2**32: a shard holds < 2**32 pieces."""
    con = connect(Path(a.db).parent, a.threads, a.mem_gb)
    for f in (f"{a.db}.index", f"{a.db}_h.index"):
        src = f"read_csv('{f}', delim='\t', header=false, columns={{'k': 'UBIGINT', 'o': 'UBIGINT', 'l': 'UBIGINT'}})"
        top, n = con.execute(f"SELECT max(k), count(*) FROM {src}").fetchone()
        rk = REKEY.format(off=a.off, base=0 if top < n else a.off)
        con.execute(f"COPY (SELECT CAST({rk} AS UBIGINT), o, l FROM {src}) TO '{f}.tmp' "
                    f"(FORMAT csv, DELIMITER '\t', HEADER false)")
        os.replace(f"{f}.tmp", f)
    shutil.rmtree(Path(a.db).parent / "duckdb_tmp", ignore_errors=True)


def level(a):
    """A clustering DB as (rep, member) keys (plus --off), applied to the owner table (piece -> current cluster), or
    starting it."""
    d = Path(a.dir)
    con = connect(d, a.threads, a.mem_gb)
    rd = (f"(SELECT r + {a.off} AS r, m + {a.off} AS m FROM read_csv('{a.tsv}', delim='\t', header=false, "
          f"columns={{'r': 'BIGINT', 'm': 'BIGINT'}}))")  # a shard's own keys (--off: its first global key)
    n, k = con.execute(f"SELECT count(*), count(DISTINCT r) FROM {rd}").fetchone()
    out = Path(a.out)
    if a.owner:  # pieces of a.owner move on to their cluster's representative here
        con.execute(f"COPY (SELECT o.piece, l.r AS c FROM read_parquet('{a.owner}') o JOIN {rd} l ON o.c = l.m) "
                    f"TO '{out}.tmp' (FORMAT parquet)")
        for f in Path(a.owner).parent.glob(Path(a.owner).name):
            f.unlink()
    else:
        con.execute(f"COPY (SELECT m AS piece, r AS c FROM {rd}) TO '{out}.tmp' (FORMAT parquet)")
    os.replace(f"{out}.tmp", out)
    with open(d / "levels.tsv", "a") as f:
        f.write(f"{a.name}\t{n}\t{k}\n")
    Path(a.tsv).unlink()
    shutil.rmtree(d / "duckdb_tmp", ignore_errors=True)


def plan(a):
    """A round's clusters ranked by pieces held (nodes.parquet: key, rank, pieces), and its chunks' key files:
    cons/src=<j>/chunk=<n>/ (every cluster) and query/... (clusters of >= 2 pieces). Sources: key ranges."""
    r = Path(a.round_dir)
    con = connect(r, a.threads, a.mem_gb)
    bounds = json.loads(a.sources)  # [[lo, hi), ...]
    src = " ".join(f"WHEN c >= {lo} AND c < {hi} THEN {j}" for j, (lo, hi) in enumerate(bounds))
    con.execute(f"""CREATE TABLE nodes AS SELECT c AS key, count(*) AS pieces, CASE {src} END AS src,
                    row_number() OVER (ORDER BY count(*) DESC, c) - 1 AS rank
                    FROM read_parquet('{a.owner}') GROUP BY c""")
    con.execute(f"COPY (SELECT key, rank, pieces FROM nodes) TO '{r / 'nodes.parquet'}' (FORMAT parquet)")
    for kind, where, size in (("cons", "", a.chunk_queries * 4), ("query", "WHERE pieces >= 2", a.chunk_queries)):
        con.execute(f"""COPY (SELECT key, src, (row_number() OVER (PARTITION BY src ORDER BY rank) - 1) // {size}
                        AS chunk FROM nodes {where}) TO '{r / kind}' (FORMAT csv, HEADER false,
                        PARTITION_BY (src, chunk), OVERWRITE_OR_IGNORE)""")
    shutil.rmtree(r / "duckdb_tmp", ignore_errors=True)


def reduce(a):
    """A chunk's hits (query key, target key, ...) to each target's top-k best-ranked queries (cand_<n>.parquet)."""
    r = Path(a.round_dir)
    con = connect(r, a.threads, a.mem_gb)
    con.execute(f"""COPY (
        WITH h AS (SELECT q.rank AS qr, t.rank AS tr FROM (SELECT q, t FROM
                       read_csv('{a.tsv}', delim='\t', header=false, names=['q', 't'])) x
                   JOIN read_parquet('{r / 'nodes.parquet'}') q ON x.q = q.key
                   JOIN read_parquet('{r / 'nodes.parquet'}') t ON x.t = t.key WHERE x.q <> x.t)
        SELECT tr, unnest(min(qr, {a.top_k})) AS qr FROM h GROUP BY tr) TO '{a.out}' (FORMAT parquet)""")
    Path(a.tsv).unlink()
    shutil.rmtree(r / "duckdb_tmp", ignore_errors=True)


def cover(cand):
    """Greedy cover in rank order. cand: (N, k) ranks hitting each node (row = the node's rank; -1 none).
    A node is a centre unless a better-ranked centre hit it; each node's centre: itself if a centre, else its
    best-ranked centre candidate, else itself."""
    import numpy as np
    n = len(cand)
    me = np.arange(n)[:, None]
    better = np.where((cand >= 0) & (cand < me), cand, n)
    state = np.where((better == n).all(1), 1, 0).astype(np.int8)  # 1 centre, 2 not, 0 undecided
    while (state == 0).any():
        s = np.append(state, 2)[better]
        und = state == 0
        state[und & (s == 1).any(1)] = 2
        state[und & (s == 2).all(1) & (state == 0)] = 1
    allc = np.where(cand >= 0, cand, n)
    allc.sort(1)
    isc = np.append(state, 2)[allc] == 1
    first = np.where(isc.any(1), allc[me[:, 0], isc.argmax(1)], me[:, 0])
    return np.where(state == 1, me[:, 0], first)


def resolve(a):
    """The round's cover: round.tsv (centre key, member key), centres first, sorted by centre key."""
    import numpy as np
    r = Path(a.round_dir)
    con = connect(r, a.threads, a.mem_gb)
    n = con.execute(f"SELECT count(*) FROM read_parquet('{r / 'nodes.parquet'}')").fetchone()[0]
    cand = np.full((n, a.top_k), -1, np.int64)
    if list(r.glob("cand_*.parquet")):
        for i in range(a.top_k):  # ponytail: one pass per column; a C kernel if this shows in stages.tsv
            col = con.execute(f"""SELECT tr, coalesce(l[{i + 1}], -1) FROM (SELECT tr, min(qr, {a.top_k}) AS l FROM
                                  read_parquet('{r / 'cand_*.parquet'}') GROUP BY tr)""").fetchnumpy()
            cand[col["tr"], i] = list(col.values())[1]
    centre = cover(cand)
    keys = con.execute(f"SELECT key FROM read_parquet('{r / 'nodes.parquet'}') ORDER BY rank").fetchnumpy()["key"]
    con.execute(f"""COPY (SELECT c, m FROM (SELECT unnest($1) AS c, unnest($2) AS m) ORDER BY c, c <> m, m)
                    TO '{r / 'round.tsv'}' (FORMAT csv, DELIMITER '\t', HEADER false)""",
                [keys[centre], keys])
    shutil.rmtree(r / "duckdb_tmp", ignore_errors=True)


def compose(a):
    """Names for the owner table: final.parquet, clusters.tsv.gz and summary.json."""
    d = Path(a.dir)
    con = connect(d, a.threads, a.mem_gb)
    offs = json.loads((d / "shards.json").read_text())
    look = " UNION ALL ".join(
        f"SELECT key + {o} AS key, name FROM read_csv('{d / f's{k}' / 'in0.lookup'}', delim='\t', header=false, "
        f"columns={{'key': 'BIGINT', 'name': 'VARCHAR', 'f': 'INT'}})" for k, o in enumerate(offs[:-1]))
    con.execute(f"CREATE TABLE names AS {look}")
    con.execute(f"""COPY (SELECT p.name AS piece, c.name AS cluster FROM read_parquet('{d / 'owner.parquet'}') o
                    JOIN names p ON o.piece = p.key JOIN names c ON o.c = c.key) TO '{d / 'final.parquet'}'
                    (FORMAT parquet)""")
    con.execute(f"COPY (SELECT cluster, piece FROM '{d / 'final.parquet'}' ORDER BY cluster, piece) "
                f"TO '{d / 'clusters.tsv.gz'}' (FORMAT csv, DELIMITER '\t', HEADER false, QUOTE '', COMPRESSION gzip)")
    cur = con.execute(f"""SELECT count(*) AS clusters, sum(n) AS pieces, count(*) FILTER (n = 1) AS singletons,
        count(*) FILTER (n >= 5) AS ge5, count(*) FILTER (n >= 25) AS ge25, count(*) FILTER (n >= 100) AS ge100,
        sum(n) FILTER (n >= 5) AS pieces_in_ge5, max(n) AS largest,
        (SELECT count(DISTINCT split_part(piece, '_', 1)) FROM '{d / 'final.parquet'}') AS proteins
        FROM (SELECT cluster, count(*) AS n FROM '{d / 'final.parquet'}' GROUP BY cluster)""")
    sizes = dict(zip([c[0] for c in cur.description], cur.fetchone()))
    lv = [ln.split("\t") for ln in (d / "levels.tsv").read_text().splitlines()]
    out = {"frac": a.frac, "shards": len(offs) - 1,
           "levels": [{"level": x, "in": int(i), "clusters": int(k)} for x, i, k in lv],
           **{k: int(v) for k, v in sizes.items()}}
    (d / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    shutil.rmtree(d / "duckdb_tmp", ignore_errors=True)


class Pause(Exception):
    """This job's phase is done (--phase): the next job resumes after the last finished stage."""


class Ladder:
    def __init__(self, a):
        self.a, self.d = a, Path(a.dir)
        self.d.mkdir(parents=True, exist_ok=True)
        # array tasks: one record each, read together by scale
        tag = f"_s{a.shard}" if a.part == "shard" else f"_e{a.gpu_round}t{a.shard}" if a.phase == "edges" else ""
        self.st = self.d / f"stages{tag}.tsv"
        if not self.st.exists():
            self.st.write_text("\t".join(COLS) + "\n")
        self.done = {ln.split("\t")[0] for ln in self.st.read_text().splitlines()[1:]}
        self.log = open(self.d / f"stages{tag}.log", "a")

    def stage(self, name, cmd, envs=None):
        """Run cmd as a child, or a list of cmds as children at once (each with its env from envs); record wall, CPU
        (rusage of the children and their waited-for descendants), peak RSS (the largest child's), disk."""
        if name in self.done:
            return
        cmds = cmd if isinstance(cmd[0], list) else [cmd]
        for c in cmds:
            print(f"{time.strftime('%H:%M:%S')} {name}: {' '.join(map(str, c))}", file=self.log, flush=True)
        t, peak, last = time.time(), du(self.d), time.time()
        ps = [subprocess.Popen(list(map(str, c)), stdout=self.log, stderr=subprocess.STDOUT, env=e)
              for c, e in zip(cmds, envs or [None] * len(cmds))]
        left, cpu, rss, bad = {p.pid for p in ps}, 0.0, 0.0, False
        while left:
            for pid in list(left):
                got, status, ru = os.wait4(pid, os.WNOHANG)
                if got:
                    left.discard(pid)
                    bad |= os.waitstatus_to_exitcode(status) != 0
                    cpu += ru.ru_utime + ru.ru_stime
                    rss = max(rss, ru.ru_maxrss / (2**30 if sys.platform == "darwin" else 2**20))  # B macOS, KiB Linux
            if time.time() - last >= 15:
                peak, last = max(peak, du(self.d)), time.time()
            time.sleep(0.2)
        if bad:
            raise SystemExit(f"stage {name} failed: see {self.log.name}")
        end = du(self.d)
        row = [name, time.time() - t, cpu, rss, max(peak, end), end]
        with open(self.st, "a") as f:
            f.write("\t".join(str(x) if isinstance(x, str) else f"{x:.2f}" for x in row) + "\n")
        self.done.add(name)

    @staticmethod
    def rm(*paths):
        """Delete MMseqs2 databases (p, p.*, p_*) and directories."""
        for p in map(Path, paths):
            for f in [p, *p.parent.glob(p.name + ".*"), *p.parent.glob(p.name + "_*")]:
                if f.is_dir() and not f.is_symlink():
                    shutil.rmtree(f)
                elif f.exists() or f.is_symlink():
                    f.unlink()

    def consensus(self, where, db, clu, out, keys=None):
        """out: the consensus of clu's clusters (of those whose representative is in keys, if given)."""
        mm, th, w = ["mmseqs"], ["--threads", self.a.threads], self.d / "work" / where  # shard tasks run at once
        w.mkdir(parents=True, exist_ok=True)
        if keys:
            self.stage(f"subdb@{where}", [*mm, "createsubdb", keys, clu, w / "clu"])
            clu = w / "clu"
        self.stage(f"align@{where}", [*mm, "align", db, db, clu, w / "aln", "-a", "-e", "inf", *th])
        self.stage(f"profile@{where}", [*mm, "result2profile", db, db, w / "aln", w / "prof", "--compressed", 1, *th])
        self.rm(w / "aln")
        if out:
            self.stage(f"consensus@{where}", [*mm, "profile2consensus", w / "prof", out, "--compressed", 1, *th])
            self.rm(w / "prof")
        if keys:
            self.rm(w / "clu")
        return w / "prof"

    def gpuclust(self, where, db, out, reps=None):
        """out.tsv (representative, member keys: as prefixid --tsv of a clustering DB, for level) of db at 30% by
        gpuclust, and reps (the representatives' keys, .npy) if given; db an MMseqs2 DB or a .dbs.tsv (gpuclust prep
        reads them itself). In gpuclust's parts: the hash
        ranges split over every GPU the job has (CUDA_VISIBLE_DEVICES), one task each; or, for the join with
        --gpu-tasks T, over T one-GPU jobs a round (--phase edges, edges_task), each round's cover in a CPU job
        (--phase post) after them."""
        py, w, a = [sys.executable, GPUCLUST], Path(f"{out}.g"), self.a
        self.stage(f"gpuprep@{where}", [*py, "--part", "prep", db, w, *MASK30])
        if a.phase == "pre":  # the CPU job ends here; the GPU job(s) do the edges and covers
            raise Pause
        rounds = G30[G30.index("--rounds") + 1]
        gpus = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g] or [None]
        split = a.gpu_tasks if where == "join" else 0
        opt = [*G30, "--cov", a.cov, "--tasks", split or len(gpus)]
        for r in range(rounds):
            cover = f"gpucover{r}@{where}"
            if split and cover not in self.done:
                if miss := [k for k in range(split) if not (w / f"acc{r}_{k}.npy").exists()]:
                    raise SystemExit(f"{where} round {r}: edges tasks {miss} of {split} have not finished")
            elif not split:
                if a.phase == "post" and cover not in self.done:
                    raise SystemExit(f"{where}: the GPU job has not finished gpuclust (no GPU here)")
                # each task's k-mer buckets: 0.15 of the job's memory between them. The rest must hold x.npy in the
                # page cache: at 0.25, each task with its own cut-offs, 440G on 4 A100s re-read the full join's (then
                # 115 GB unpacked) from scratch at ~100 MB/s (GPUs 4% busy, 7.3 h a round)
                hg = a.mem_gb * 0.15 / len(gpus) if a.mem_gb else 150
                names = [f"gpucuts{r}@{where}", f"gpuedges{r}@{where}"]
                with self.local(w, names) as xo:  # the round's cut-offs once (cut{r}.npy), for the tasks to share
                    self.stage(names[0], [*py, "--part", "cuts", w, "--round", r, *opt, *xo],
                               [None if gpus[0] is None else {**os.environ, "CUDA_VISIBLE_DEVICES": gpus[0]}])
                    self.stage(names[1], [[*py, "--part", "edges", w, "--round", r, "--task", k, *opt, "--host-gb", hg,
                                           *xo] for k in range(len(gpus))],
                               [None if g is None else {**os.environ, "CUDA_VISIBLE_DEVICES": g} for g in gpus])
            last = [f"{out}.tsv", *(["--reps", reps] if reps else [])] if r == rounds - 1 else []
            self.stage(cover, [*py, "--part", "cover", w, *last, "--round", r, *opt])
            if split and r < rounds - 1 and any(not (w / f"acc{r + 1}_{k}.npy").exists() for k in range(split)):
                raise Pause  # the next round's edges: one-GPU jobs
        if a.phase == "gpu" and where == "join":  # the rest of the final job needs no GPU
            raise Pause
        shutil.rmtree(w, ignore_errors=True)
        return Path(f"{out}.tsv")

    def edges_task(self):
        """--phase edges: task --shard of --gpu-tasks, round --gpu-round, of the join's gpuclust edges, on this job's
        GPU (one job a task: each node caches x.npy for itself). Its own cut-offs (no other task shares this host)."""
        a, w = self.a, self.d / "join" / "clu.g"
        r, k, name = a.gpu_round, a.shard, f"gpuedges{a.gpu_round}t{a.shard}@join"
        if (w / f"acc{r}_{k}.npy").exists():
            return
        # its k-mer buckets: 0.3 of the job (90 GB at MEM_TASK=300G: ~4 groups of hash ranges a task, so ~8 passes
        # over the pieces, not ~14 at 27.5 GB); beside them ~40 GB (cut-offs, key lists, a range's pieces) and the
        # packed x.npy's 77 GB of page cache. ponytail: each group hashes every piece again; spill each range's k-mer
        # rows to node-local disk once a round if the kmers+edges timer stays large
        hg = a.mem_gb * 0.3 if a.mem_gb else 150
        with self.local(w, [name]) as xo:
            self.stage(name, [sys.executable, GPUCLUST, "--part", "edges", w, "--round", r, "--task", k, *G30,
                              "--cov", a.cov, "--tasks", a.gpu_tasks, "--host-gb", hg, *xo])

    @contextmanager
    def local(self, w, names):
        """["--x", a copy of w/x.npy on node-local disk (--local DIR)] while a stage in names is to run, for the edges'
        random reads (scratch: ~100 MB/s once the page cache can't hold it); [] without --local, or no room there."""
        src = w / "x.npy"
        if not self.a.local or all(n in self.done for n in names):
            yield []
            return
        dst = Path(self.a.local) / f"weefams_x_{os.environ.get('SLURM_JOB_ID', os.getpid())}_{self.a.shard}.npy"
        if shutil.disk_usage(self.a.local).free < src.stat().st_size * 1.05:
            print(f"--local {self.a.local}: no room for {src.stat().st_size / 2**30:.0f} GB; reading {src}",
                  file=self.log, flush=True)
            yield []
            return
        t = time.time()
        try:
            shutil.copyfile(src, dst)
            print(f"{src} -> {dst}: {time.time() - t:.0f} s", file=self.log, flush=True)
            yield ["--x", dst]
        finally:
            dst.unlink(missing_ok=True)

    def concat(self, where, parts, out):
        """Join databases with distinct keys into out, pairwise (each round halves the list)."""
        n = 0
        while len(parts) > 1:
            nxt = []
            for i in range(0, len(parts) - 1, 2):
                j = self.d / "work" / f"cat{where}_{n}"
                n += 1
                for suf in ("", "_h"):
                    self.stage(f"concat@{where}{j.name}{suf}", ["mmseqs", "concatdbs", f"{parts[i]}{suf}",
                                                                 f"{parts[i + 1]}{suf}", f"{j}{suf}",
                                                                 "--preserve-keys", 1, "--threads", 1])
                self.rm(*parts[i:i + 2])
                nxt.append(j)
            if len(parts) % 2:
                nxt.append(parts[-1])
            parts = nxt
        # ponytail: a crash inside the joins can leave parts deleted but not joined; then delete r<n>/ and resubmit
        if Path(f"{parts[0]}.dbtype").exists():
            for f in self.d.glob(f"work/{Path(parts[0]).name}*"):
                f.rename(out.parent / f.name.replace(Path(parts[0]).name, out.name, 1))

    def run(self):
        try:
            self.steps()
        except Pause:
            print(f"phase {self.a.phase} done", file=self.log, flush=True)

    def steps(self):
        a, d = self.a, self.d
        if a.phase == "edges":
            return self.edges_task()
        me = [sys.executable, __file__]
        com = ["--threads", a.threads, "--mem-gb", a.mem_gb]
        th = ["--threads", a.threads]
        mem = ["--split-memory-limit", f"{int(a.mem_gb * 0.7)}G"] if a.mem_gb else []
        cov = ["-c", a.cov, "--cov-mode", 0]
        mm = ["mmseqs"]
        if a.part in ("all", "chop"):
            self.stage("chop@all", [*me, "chop", "--release", a.release, "--clusters", a.clusters, "--frac", a.frac,
                                    "--dir", d, "--piece", a.piece, "--step", a.step, "--shards", a.shards, *com])
        if a.part == "chop":
            return
        offs = json.loads((d / "shards.json").read_text())
        # MMseqs2 20's keys are 32-bit (4294967306 reads as 10): past 2**32 a shard's keys wrap onto shard 0's. So
        # with gpuclust (no MMseqs2 DB over shards) each shard's DBs keep their own keys and level adds offs[k]
        own = a.rung30 == "gpuclust"
        if not own and offs[-1] > 2**32:
            raise SystemExit(f"{offs[-1]:,} pieces: the MMseqs2 join and rounds need global keys below 2**32 in "
                             f"their DBs; use --rung30 gpuclust")

        # rungs 0 and 1, shard by shard (or one shard, an array task); keys from offs[k]
        for k in range(a.shards) if a.part == "all" else [a.shard] if a.part == "shard" else []:
            s, fa = d / f"s{k}", sorted((d / "fasta" / f"shard={k}").glob("*"))
            s.mkdir(exist_ok=True)
            if offs[k + 1] == offs[k]:  # no pieces in this shard (a small fraction)
                continue
            if f"createdb@s{k}" not in self.done:
                if not fa:
                    raise SystemExit(f"shard {k}: no FASTA in {d / 'fasta'} and no createdb@s{k}: rerun chop "
                                     f"(delete chop@all from {d / 'stages.tsv'})")
                self.stage(f"createdb@s{k}", [*mm, "createdb", *fa, s / "in0", "--shuffle", 0, "--compressed", 1])
                got = sum(1 for _ in open(s / "in0.index"))
                if got != offs[k + 1] - offs[k]:
                    raise SystemExit(f"shard {k}: {got} pieces in in0, chop counted {offs[k + 1] - offs[k]}")
                shutil.rmtree(d / "fasta" / f"shard={k}", ignore_errors=True)
            if own and f"rekey@s{k}" in self.done:
                raise SystemExit(f"shard {k}: in0 has global keys (an older pieces.py); start again in a new --dir")
            if not own and f"linclust@s{k}" not in self.done:  # in0's keys from offs[k] (before linclust)
                self.stage(f"rekey@s{k}", [*me, "rekey", "--db", s / "in0", "--off", offs[k], *com])
            off = ["--off", offs[k] if own else 0]
            self.stage(f"linclust@s{k}", [*mm, "linclust", s / "in0", s / "clu0", s / "tmp", "--min-seq-id", 0.5,
                                          *cov, "--compressed", 1, *th, *mem])
            self.rm(s / "tmp")
            self.stage(f"levels@s{k}r0", [*mm, "prefixid", s / "clu0", s / "r0.tsv", "--tsv", 1, *th])
            self.stage(f"owner@s{k}r0", [*me, "level", "--dir", d, "--tsv", s / "r0.tsv", "--out",
                                         d / f"owner_s{k}.parquet", "--name", f"linclust50@s{k}", *off, *com])
            self.consensus(f"s{k}r0", s / "in0", s / "clu0", s / "cons0")
            self.rm(s / "clu0")
            for f in s.glob("in0*"):  # the pieces themselves; their headers and lookup stay (names)
                if f.name in ("in0", "in0.index", "in0.dbtype") or f.name.startswith("in0.") and f.suffix.isdigit():
                    f.unlink()
            if a.rung30 == "gpuclust":  # its TSV straight to level; the representatives' keys for the join
                r1 = self.gpuclust(f"s{k}", s / "cons0", s / "clu1", s / "reps.npy")
            else:
                how = ["cluster", "-s", a.s] if a.rung30 == "cluster" else ["linclust", *L13]
                self.stage(f"cluster@s{k}", [*mm, how[0], s / "cons0", s / "clu1", s / "tmp", "--min-seq-id", 0.3,
                                             *cov, *how[1:], "--compressed", 1, *th, *mem])
                self.rm(s / "tmp")
                r1 = s / "r1.tsv"
                self.stage(f"levels@s{k}r1", [*mm, "prefixid", s / "clu1", r1, "--tsv", 1, *th])
            self.stage(f"owner@s{k}r1", [*me, "level", "--dir", d, "--tsv", r1, "--owner",
                                         d / f"owner_s{k}.parquet", "--out", d / f"owner_s{k}.parquet.1",
                                         "--name", f"cluster30@s{k}", *off, *com])
            if (d / f"owner_s{k}.parquet.1").exists():
                os.replace(d / f"owner_s{k}.parquet.1", d / f"owner_s{k}.parquet")
        if a.part == "shard":
            return
        live = [k for k in range(a.shards) if offs[k + 1] > offs[k]]
        if not (d / "owner.parquet").exists():
            if missing := [k for k in live if not (d / f"owner_s{k}.parquet").exists()]:
                raise SystemExit(f"shards {missing} have not finished their 30% rung")
            self.stage("owner@shards", [*me, "level-concat", "--dir", d, *com])
        if a.join:  # across shards: the 30% representatives, Linclust at 30% on a 13-letter alphabet (linear)
            j = d / "join"
            j.mkdir(exist_ok=True)
            if a.rung30 == "gpuclust":  # gpuclust reads each shard's representatives from its cons0 itself, and
                # adds the shard's offset to their keys: the join's TSV has global keys
                (j / "in.dbs.tsv").write_text("".join(f"{d / f's{k}' / 'cons0'}\t{d / f's{k}' / 'reps.npy'}\t{offs[k]}\n"
                                                      for k in live))
                jt = self.gpuclust("join", j / "in.dbs.tsv", j / "clu")
            elif not (j / "reps.dbtype").exists():
                parts = []
                for k in live:
                    self.stage(f"reps@s{k}", [*mm, "createsubdb", d / f"s{k}" / "clu1", d / f"s{k}" / "cons0",
                                              d / "work" / f"reps{k}", "--subdb-mode", 0])
                    parts.append(d / "work" / f"reps{k}")
                self.concat("join", parts, j / "reps")
            if a.rung30 != "gpuclust":
                self.stage("join@all", [*mm, "linclust", j / "reps", j / "clu", j / "tmp", "--min-seq-id", 0.3, *cov,
                                        *L13, "--compressed", 1, *th, *mem])
                self.rm(j / "tmp")
                jt = j / "join.tsv"
                self.stage("levels@join", [*mm, "prefixid", j / "clu", jt, "--tsv", 1, *th])
            self.stage("owner@join", [*me, "level", "--dir", d, "--tsv", jt, "--owner",
                                      d / "owner.parquet", "--out", d / "owner.parquet.1", "--name", "join30", *com])
            if (d / "owner.parquet.1").exists():
                os.replace(d / "owner.parquet.1", d / "owner.parquet")
            shutil.rmtree(j, ignore_errors=True)
        sources = [(d / f"s{k}" / "cons0", d / f"s{k}" / "clu1") for k in live]
        bounds = [[offs[k], offs[k + 1]] for k in live]

        for r in range(1, a.rounds + 1):
            rd = d / f"r{r}"
            rd.mkdir(exist_ok=True)
            self.stage(f"plan@r{r}", [*me, "plan", "--round-dir", rd, "--owner", d / "owner.parquet", "--sources",
                                      json.dumps(bounds), "--chunk-queries", a.chunk_queries, *com])
            # the targets: every cluster's consensus, chunk by chunk, joined
            parts = []
            for j, (db, clu) in enumerate(sources):
                for c in sorted((rd / "cons" / f"src={j}").glob("chunk=*"), key=lambda p: int(p.name[6:])):
                    part = d / "work" / f"t{r}_{j}_{c.name[6:]}"
                    if not Path(f"{part}.dbtype").exists() and not (rd / "targets.dbtype").exists():
                        self.consensus(f"r{r}t{j}.{c.name[6:]}", db, clu, part, next(c.glob("*.csv")))
                    parts.append(part)
            if not (rd / "targets.dbtype").exists():
                self.concat(f"r{r}", parts, rd / "targets")
            # the queries: profiles of clusters of >= 2 pieces, chunk by chunk, reduced to top-k per target
            for j, (db, clu) in enumerate(sources):
                for c in sorted((rd / "query" / f"src={j}").glob("chunk=*"), key=lambda p: int(p.name[6:])):
                    w, tag = d / "work", f"r{r}q{j}.{c.name[6:]}"
                    if f"reduce@{tag}" in self.done:
                        continue
                    prof = self.consensus(tag, db, clu, None, next(c.glob("*.csv")))
                    self.stage(f"search@{tag}", [*mm, "search", prof, rd / "targets", w / "res", w / "tmp", "-e",
                                                 "1e-3", "-s", a.search_s, *cov, "--max-seqs", a.max_seqs, "--compressed", 1, *th,
                                                 *mem])
                    self.rm(w / "tmp", prof)
                    self.stage(f"hits@{tag}", [*mm, "prefixid", w / "res", w / "hits.tsv", "--tsv", 1, *th])
                    self.rm(w / "res")
                    self.stage(f"reduce@{tag}", [*me, "reduce", "--round-dir", rd, "--tsv", w / "hits.tsv", "--out",
                                                 rd / f"cand_{j}_{c.name[6:]}.parquet", "--top-k", a.top_k, *com])
            self.stage(f"resolve@r{r}", [*me, "resolve", "--round-dir", rd, "--top-k", a.top_k, *com])
            if r < a.rounds:  # the next round's clusters as an MMseqs2 clustering DB over these targets
                self.stage(f"clusterdb@r{r}", [*mm, "tsv2db", rd / "round.tsv", rd / "clu", "--output-dbtype", 6])
            self.stage(f"owner@r{r}", [*me, "level", "--dir", d, "--tsv", rd / "round.tsv", "--owner",
                                       d / "owner.parquet", "--out", d / "owner.parquet.1", "--name", f"round{r}",
                                       *com])
            if (d / "owner.parquet.1").exists():
                os.replace(d / "owner.parquet.1", d / "owner.parquet")
            for p in rd.glob("cand_*.parquet"):
                p.unlink()
            for x in ("cons", "query"):
                shutil.rmtree(rd / x, ignore_errors=True)
            if r > 1:  # the previous round's targets and clusters are no longer read
                self.rm(d / f"r{r - 1}" / "targets", d / f"r{r - 1}" / "clu")
            sources = [(rd / "targets", rd / "clu")]
            bounds = [[0, 2**62]]
        self.stage("compose@all", [*me, "compose", "--dir", d, "--frac", a.frac, *com])
        for k in range(a.shards):  # what is left: the names (in0 headers, lookup) are in final.parquet now
            shutil.rmtree(d / f"s{k}", ignore_errors=True)
        for r in range(1, a.rounds + 1):
            shutil.rmtree(d / f"r{r}", ignore_errors=True)
        shutil.rmtree(d / "work", ignore_errors=True)


def level_concat(a):
    d = Path(a.dir)
    con = connect(d, a.threads, a.mem_gb)
    con.execute(f"COPY (SELECT * FROM read_parquet('{d / 'owner_s*.parquet'}')) TO '{d / 'owner.parquet'}' "
                "(FORMAT parquet)")
    for f in d.glob("owner_s*.parquet"):
        f.unlink()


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
        kinds = {}
        for ln in [x for f in sorted(d.glob("stages*.tsv")) for x in f.read_text().splitlines()[1:]]:
            name, *v = ln.split("\t")
            wall, cpu, rss, dpk, _ = map(float, v)
            k = kinds.setdefault(name.split("@")[0], [0.0, 0.0, 0.0, 0.0])
            k[0], k[1], k[2], k[3] = k[0] + wall, k[1] + cpu, max(k[2], rss), max(k[3], dpk)
        runs.append((s["pieces"], s, kinds))
    runs.sort(key=lambda r: r[0])
    xs = np.array([r[0] for r in runs], float)
    full = a.full_pieces
    print("fractions: " + ", ".join(f"{r[1]['frac']:g} ({r[0]:,.0f} pieces, {r[1]['shards']} shards)" for r in runs))
    print(f"\n| stage kind | CPU exponent | CPU-h at {full:.2g} pieces | wall h (pilot's node) | RSS exponent | "
          "RSS GB | disk peak GB |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    tot_cpu = tot_wall = rss_max = disk_max = 0.0
    for st in runs[-1][2]:
        have = [(x, r[2][st]) for x, r in zip(xs, runs) if st in r[2]]
        x, v = np.array([h[0] for h in have]), np.array([h[1] for h in have])
        bc, cc = fit(x, v[:, 1])
        br, cr = fit(x, v[:, 2])
        bd, cd = fit(x, v[:, 3])
        cpu = cc * full ** bc / 3600
        wall = cpu / max(v[-1, 1] / max(v[-1, 0], 1e-9), 1.0)
        rss, disk = cr * full ** br, cd * full ** bd
        tot_cpu, tot_wall, rss_max, disk_max = tot_cpu + cpu, tot_wall + wall, max(rss_max, rss), max(disk_max, disk)
        print(f"| {st} | {bc:.2f} | {cpu:,.0f} | {wall:,.1f} | {br:.2f} | {rss:,.0f} | {disk:,.0f} |")
    print(f"| **total** | | **{tot_cpu:,.0f}** | **{tot_wall:,.0f}** | | **{rss_max:,.0f}** (max) | "
          f"**{disk_max:,.0f}** (max) |")
    print("\nfinal clusters: " + ", ".join(
        f"{r[1]['frac']:g}: {r[1]['clusters']:,} ({r[1]['clusters'] / r[0]:.3f} per piece, {r[1]['ge25']:,} >= 25)"
        for r in runs))
    for r in runs:
        lv = {}
        for x in r[1]["levels"]:
            n = x["level"].split("@")[0]
            i, k = lv.get(n, (0, 0))
            lv[n] = (i + x["in"], k + x["clusters"])
        print(f"levels {r[1]['frac']:g}: " + ", ".join(f"{n} {k / i:.3f}" for n, (i, k) in lv.items()))


def modules(a):
    """Wall seconds per MMseqs2 module within each stage kind, from D/stages.log (MMseqs2's "Time for processing"
    lines, attributed to the module whose command line came last): where a stage's time goes, e.g. prefilter
    against align inside cluster and search."""
    import re
    for d in map(Path, a.dirs):
        kind = mod = None
        tot = {}
        for ln in (x for f in sorted(d.glob("stages*.log")) for x in open(f, errors="replace")):
            if m := re.match(r"\d\d:\d\d:\d\d (\w+)@", ln):
                kind = m.group(1)
            elif m := re.match(r"([a-z0-9]+) /", ln):
                mod = m.group(1)
            elif ln.startswith("Time for processing:"):
                t = sum(float(v) * {"h": 3600, "m": 60, "s": 1, "ms": 1e-3}[u]
                        for v, u in re.findall(r"(\d+)(ms|h|m|s)\b", ln))
                tot[(kind, mod)] = tot.get((kind, mod), 0.0) + t
        print(f"{d}:")
        for k in sorted({k for k, _ in tot}):
            row = sorted(((t, m) for (kk, m), t in tot.items() if kk == k), reverse=True)
            print(f"  {k}: " + ", ".join(f"{m} {t:,.0f} s" for t, m in row if t >= 0.5))


def selftest():
    import numpy as np
    b, c = fit(np.array([1e3, 1e4, 1e5]), np.array([2e3, 2e4 * 10 ** 0.2, 2e5 * 10 ** 0.4]))
    assert abs(b - 1.2) < 1e-9 and abs(c - 2e3 / 1e3 ** 1.2) < 1e-6, (b, c)
    import duckdb
    got = duckdb.sql("SELECT list_sort(list_distinct(list_append(range(0, greatest(L - 100, 0) + 1, 50), "
                     "greatest(L - 100, 0)))) FROM (VALUES (60), (100), (150), (230)) t(L)").fetchall()
    assert [g[0] for g in got] == [[0], [0], [0, 50], [0, 50, 100, 130]], got
    # 0 <- 1 <- 2 (1 hit by 0, 2 hit by 1): 0 centre, 1 joins 0, 2 a centre (its better candidate 1 is not one);
    # 3 hit by 2 and 0: joins 0; 4 hit by nothing: its own
    wrap = 2**64 - 2**32 + 2_200_000_000  # atoi("2200000000") as a key: offset 2.2e9 wrapped
    got = duckdb.sql(f"SELECT {REKEY.format(off=2_200_000_000, base=2_200_000_000)} FROM (VALUES ({wrap}::UBIGINT), "
                     f"({wrap + 5}::UBIGINT), (2200000007::UBIGINT)) t(k)").fetchall()
    assert [g[0] for g in got] == [2_200_000_000, 2_200_000_005, 2_200_000_007], got
    # level --off: a shard's own keys move to global ones past 2**32 (shard 7 of full30), at both of its levels
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        o, big = Path(t), 2**32 + 5
        (o / "r0.tsv").write_text("0\t0\n0\t1\n2\t2\n")
        level(argparse.Namespace(dir=t, tsv=o / "r0.tsv", owner=None, out=o / "own.parquet", name="r0", off=big,
                                 threads=1, mem_gb=0))
        (o / "r1.tsv").write_text("2\t2\n2\t0\n")
        level(argparse.Namespace(dir=t, tsv=o / "r1.tsv", owner=o / "own.parquet", out=o / "own1.parquet", name="r1",
                                 off=big, threads=1, mem_gb=0))
        got = duckdb.sql(f"SELECT piece, c FROM '{o / 'own1.parquet'}' ORDER BY piece").fetchall()
        assert got == [(big, big + 2), (big + 1, big + 2), (big + 2, big + 2)], got
    cand = np.array([[-1, -1], [0, -1], [1, -1], [2, 0], [-1, -1]])
    assert cover(cand).tolist() == [0, 0, 2, 0, 4], cover(cand)
    print("pieces selftest ok")


def main():
    if sys.argv[1:] == ["--selftest"]:
        return selftest()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    common.add_argument("--mem-gb", type=float, default=0)
    p = {n: sub.add_parser(n, parents=[common]) for n in ("ladder", "chop", "level", "level-concat", "plan", "reduce",
                                                           "resolve", "compose", "rekey")}
    for n in ("ladder", "chop"):
        p[n].add_argument("--release", required=True)
        p[n].add_argument("--clusters", required=True)
        p[n].add_argument("--piece", type=int, default=PIECE)
        p[n].add_argument("--step", type=int, default=STEP)
        p[n].add_argument("--shards", type=int, default=8)
    p["chop"].add_argument("--whole", action="store_true", help="whole proteins, not pieces (the ladder's PROTEINS)")
    for n in ("ladder", "chop", "compose"):
        p[n].add_argument("--frac", type=float, default=1.0)
    for n in ("ladder", "chop", "level", "level-concat", "compose"):
        p[n].add_argument("--dir", required=True)
    for n in ("plan", "reduce", "resolve"):
        p[n].add_argument("--round-dir", required=True)
    for n in ("ladder", "reduce", "resolve"):
        p[n].add_argument("--top-k", type=int, default=4)
    for n in ("ladder", "plan"):
        p[n].add_argument("--chunk-queries", type=int, default=2_000_000, help="query profiles per search chunk (each chunk indexes all targets once)")
    lad = p["ladder"]
    lad.add_argument("--rounds", type=int, default=2)
    lad.add_argument("--part", choices=["all", "chop", "shard", "final"], default="all",
                     help="all in one job, or as a SLURM pipeline: chop; then one shard per array task (--shard); then final")
    lad.add_argument("--shard", type=int, default=0)
    lad.add_argument("--phase", choices=["all", "pre", "gpu", "post", "edges"], default="all",
                     help="--rung30 gpuclust, a shard or final part as CPU and GPU jobs: pre (to gpuclust's edges), "
                          "gpu (its edges and covers; a shard to its end), post (the final job's rest); with "
                          "--gpu-tasks, edges (one task of one round of the join's edges) and post (each round's cover)")
    lad.add_argument("--gpu-tasks", type=int, default=0,
                     help="the join's gpuclust edges as this many one-GPU jobs a round (--phase edges, --shard the task)")
    lad.add_argument("--gpu-round", type=int, default=0, help="--phase edges: the round")
    lad.add_argument("--local", default="", help="node-local disk for a copy of gpuclust's x.npy (the edges' reads)")
    lad.add_argument("--join", action="store_true",
                     help="after the shards' 30%% rung, join their representatives across shards (13-letter Linclust at 30%%)")
    lad.add_argument("-s", default="4", help="the 30%% rung's sensitivity (--rung30 cluster)")
    lad.add_argument("--rung30", choices=["cluster", "linclust", "gpuclust"], default="cluster",
                     help="the 30%% rung: cluster -s (prefilter grows faster than linear), 13-letter Linclust (linear), or gpuclust (linear, on the GPU if there is one; as cluster -s 4 on the pfam sample)")
    lad.add_argument("--search-s", default="5.7", help="the profile rounds' search sensitivity (its k-mer matches, and so its cost, grow with the targets)")
    lad.add_argument("--cov", type=float, default=0.6)
    lad.add_argument("--max-seqs", type=int, default=1000, help="prefilter hits kept per profile in a round")
    for n in ("level", "reduce"):
        p[n].add_argument("--tsv", required=True)
        p[n].add_argument("--out", required=True)
    p["level"].add_argument("--owner")
    p["level"].add_argument("--name", required=True)
    p["level"].add_argument("--off", type=int, default=0, help="added to the TSV's keys (a shard's first global key)")
    p["plan"].add_argument("--owner", required=True)
    p["plan"].add_argument("--sources", required=True)
    p["rekey"].add_argument("--db", required=True)
    p["rekey"].add_argument("--off", type=int, required=True)
    sc = sub.add_parser("scale")
    sc.add_argument("dirs", nargs="+")
    sc.add_argument("--full-pieces", type=float, default=6.3e9)
    sub.add_parser("modules").add_argument("dirs", nargs="+")
    a = ap.parse_args()
    if a.cmd == "ladder" and a.join and a.rounds:
        ap.error("--join is for --rounds 0 (the rounds read each shard's own 30% clusters)")
    if a.cmd == "ladder" and a.rung30 == "gpuclust" and a.rounds:
        ap.error("--rung30 gpuclust is for --rounds 0 (the rounds read each shard's clu1 as an MMseqs2 DB; gpuclust's "
                 "rung writes a TSV)")
    {"ladder": lambda a: Ladder(a).run(), "chop": chop, "level": level, "level-concat": level_concat,
     "plan": plan, "reduce": reduce, "resolve": resolve, "compose": compose, "rekey": rekey,
     "scale": scale, "modules": modules}[a.cmd](a)


if __name__ == "__main__":
    main()
