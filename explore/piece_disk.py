"""Disk of the piece ladder's profile rounds, and rounds that need less (docs/weefams-pieces-hpc.md).

  python explore/piece_disk.py DIR --hits pfam_subset_hits.parquet [--variants base,m100,topk,topk_ns] [--k 4]
                               [--chunks 8] [--threads 12]

DIR is a piece_cluster.py directory (pieces.faa, whole.faa). Shared: linclust 50%, consensus, cluster 30% -s 4, then
the 30% clusters' profiles and consensus. Then two profile rounds per variant, each in DIR/disk/<variant>/:
  base     search every profile against the consensus representatives, --max-seqs 1000, then MMseqs2 clust (set cover)
  m100     the same at --max-seqs 100
  z        base with --compressed 1 (sizes only)
  topk     profiles searched in --chunks chunks; of each chunk's hits only each target's --k best-ranked queries are
           kept (rank: the cluster's pieces, most first), the chunk's results then deleted; then a greedy cover in
           rank order: a query is a centre unless a better-ranked centre hit it, a target joins its best-ranked centre.
           Disk holds one chunk's hits, and k candidates per target: O(pieces), not O(hits).
  topk_ns  topk with queries only the profiles of clusters of >= 2 pieces (singletons are still targets)
Reported per variant: the rounds' CPU, the variant directory's peak (polled), the largest databases, and the final
clusters scored as piece_cluster.py scores them.
"""
import argparse
import heapq
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import duckdb
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from piece_cluster import score  # noqa: E402


def du(d):
    n = 0
    for root, _, files in os.walk(d):
        for f in files:
            try:
                n += os.lstat(os.path.join(root, f)).st_blocks * 512
            except FileNotFoundError:
                pass
    return n / 2**30


class Run:
    def __init__(self, w, log):
        self.w, self.log, self.cpu, self.peak, self.hist = w, log, 0.0, 0.0, []

    def __call__(self, *a):
        p = subprocess.Popen(["mmseqs", *map(str, a)], stdout=self.log, stderr=subprocess.STDOUT)
        last, before, top = 0.0, du(self.w), 0.0
        while True:
            pid, st, ru = os.wait4(p.pid, os.WNOHANG)
            if pid:
                break
            if time.time() - last > 2:
                top, last = max(top, du(self.w)), time.time()
            time.sleep(0.1)
        if os.waitstatus_to_exitcode(st):
            raise SystemExit(f"mmseqs {a[0]} failed, see {self.log.name}")
        top = max(top, du(self.w))
        self.peak = max(self.peak, top)
        self.cpu += ru.ru_utime + ru.ru_stime
        self.hist.append((a[0], before, top, ru.ru_utime + ru.ru_stime))


def size(prefix):
    """GB of a database: its data and index files (not symlinked headers)."""
    p = Path(prefix)
    return sum(f.stat().st_size for f in p.parent.glob(p.name + "*") if not f.is_symlink() and f.is_file()) / 2**30


def tsv_pairs(path):
    for ln in open(path):
        r, m = ln.split("\t")[:2]
        yield r, m.rstrip("\n")


def lookup(db):
    """name -> key of the entries in db (its .lookup may be a link to a larger database's)."""
    have = {ln.split("\t", 1)[0] for ln in open(f"{db}.index")}
    return {n: k for k, n in (ln.split("\t")[:2] for ln in open(f"{db}.lookup")) if k in have}


def consensus(run, db, clu, w, tag, th):
    run("align", db, db, clu, w / f"aln{tag}", "-a", "-e", "inf", *th)
    run("result2profile", db, db, w / f"aln{tag}", w / f"prof{tag}", *th)
    run("profile2consensus", w / f"prof{tag}", w / f"cons{tag}", *th)
    for f in w.glob(f"aln{tag}*"):
        f.unlink()


def sharded(run, db, clu, w, how, shards, th):
    """how (linclust or cluster and its options) on db in shards by protein (a piece's name before '_'), one after
    another, merged into one clustering DB clu."""
    if shards == 1:
        run(how[0], db, clu, w / "tmp", *how[1:], *th)
        shutil.rmtree(w / "tmp")
        return
    keys = lookup(db)
    with open(w / "merged.tsv", "w") as out:
        for k in range(shards):
            mine = [key for n, key in keys.items() if int(n.split("_")[0]) * 0x9E3779B97F4A7C15 % 2**64 % shards == k]
            (w / "keys").write_text("".join(f"{x}\n" for x in mine))
            run("createsubdb", w / "keys", db, w / "sh")
            run(how[0], w / "sh", w / "shc", w / "tmp", *how[1:], *th)
            shutil.rmtree(w / "tmp")
            run("createtsv", w / "sh", w / "sh", w / "shc", w / "shc.tsv", *th)
            by = defaultdict(list)
            for r, m in tsv_pairs(w / "shc.tsv"):
                by[keys[r]].append(keys[m])
            for r in by:
                out.write("".join(f"{r}\t{m}\n" for m in [r, *(x for x in by[r] if x != r)]))
            for f in [*w.glob("sh*"), w / "keys"]:
                f.unlink()
    rows = sorted((tuple(map(int, ln.split())) for ln in open(w / "merged.tsv")), key=lambda t: (t[0], t[0] != t[1]))
    (w / "merged.tsv").write_text("".join(f"{r}\t{m}\n" for r, m in rows))
    run("tsv2db", w / "merged.tsv", clu, "--output-dbtype", 6)


def sizes_of(owner):
    return Counter(owner.values())


def p_round(run, v, prof, db, w, tag, owner, a, th, cov):
    """One profile round: returns {rep name: centre name} over db's representatives, and the largest result size."""
    biggest = 0.0
    if v in ("base", "m100", "z"):
        ms = 100 if v == "m100" else 1000
        z = ["--compressed", 1] if v == "z" else []
        run("search", prof, db, w / f"res{tag}", w / "tmp", "-e", "1e-3", *cov, "--max-seqs", ms, *z, *th)
        biggest = size(w / f"res{tag}")
        tmp = du(w / "tmp")
        shutil.rmtree(w / "tmp")
        run("clust", db, w / f"res{tag}", w / f"clu{tag}", *th)
        run("createtsv", db, db, w / f"clu{tag}", w / f"clu{tag}.tsv", *th)
        for f in w.glob(f"res{tag}*"):
            f.unlink()
        return {m: r for r, m in tsv_pairs(w / f"clu{tag}.tsv")}, biggest, tmp
    # topk: rank by pieces held, most first
    held = sizes_of(owner)
    keys = lookup(db)
    names = list(keys)
    rank = {n: i for i, n in enumerate(sorted(names, key=lambda n: (-held.get(n, 1), n)))}
    queries = [n for n in names if v == "topk" or held.get(n, 1) >= 2]
    queries.sort(key=rank.get)
    cand = defaultdict(list)  # target -> max-heap (negated) of its k best-ranked queries
    tmp = 0.0
    for c in range(a.chunks):
        part = queries[c::a.chunks]
        if not part:
            continue
        (w / "keys").write_text("".join(f"{keys[n]}\n" for n in part))
        run("createsubdb", w / "keys", prof, w / "q")
        run("search", w / "q", db, w / "res", w / "tmp", "-e", "1e-3", *cov, "--max-seqs", 1000, *th)
        biggest = max(biggest, size(w / "res"))
        tmp = max(tmp, du(w / "tmp"))
        shutil.rmtree(w / "tmp")
        run("createtsv", w / "q", db, w / "res", w / "res.tsv", *th)
        for q, t in tsv_pairs(w / "res.tsv"):
            h, r = cand[t], -rank[q]
            if len(h) < a.k:
                heapq.heappush(h, r)
            elif r > h[0]:
                heapq.heapreplace(h, r)
        for f in [*w.glob("res*"), *w.glob("q*")]:
            f.unlink()
    order = sorted(names, key=rank.get)
    centre = {}
    for n in order:  # a centre unless a better-ranked centre hit it
        better = sorted(-r for r in cand.get(n, []) if -r < rank[n])
        centre[n] = not any(centre[order[r]] for r in better)
    out = {}
    for n in names:
        if centre[n]:
            out[n] = n
            continue
        cs = sorted(-r for r in cand.get(n, []))
        out[n] = next((order[r] for r in cs if centre[order[r]]), n)
    return out, biggest, tmp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--hits", required=True)
    ap.add_argument("--variants", default="base,m100,z,topk,topk_ns")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--chunks", type=int, default=8)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--shards", type=int, default=1, help="rungs 0 and 1 per protein-hash shard, the rounds global")
    a = ap.parse_args()
    d = Path(a.dir)
    s = d / ("disk" if a.shards == 1 else f"disk_s{a.shards}")
    s.mkdir(exist_ok=True)
    log = open(s / "mmseqs.log", "a")
    th = ["--threads", a.threads]
    cov = ["-c", 0.6, "--cov-mode", 0]
    run = Run(s, log)
    if not (s / "cons1.dbtype").exists():  # shared: linclust 50%, consensus, cluster 30%, its profiles and consensus
        run("createdb", d / "pieces.faa", s / "in0")
        sharded(run, s / "in0", s / "clu0", s, ["linclust", "--min-seq-id", 0.5, *cov], a.shards, th)
        run("createtsv", s / "in0", s / "in0", s / "clu0", s / "clu0.tsv", *th)
        consensus(run, s / "in0", s / "clu0", s, "0", th)
        sharded(run, s / "cons0", s / "clu1", s, ["cluster", "--min-seq-id", 0.3, *cov, "-s", 4], a.shards, th)
        run("createtsv", s / "cons0", s / "cons0", s / "clu1", s / "clu1.tsv", *th)
        consensus(run, s / "cons0", s / "clu1", s, "1", th)
        print(f"shared: CPU {run.cpu:.0f} s, peak {run.peak:.2f} GB; pieces DB {size(s / 'in0'):.3f} GB, "
              f"headers {size(s / 'in0_h'):.3f}, profiles of the 30% clusters {size(s / 'prof1'):.3f}, "
              f"their consensus {size(s / 'cons1'):.3f}", flush=True)
        print("shared stages (GB before, peak; CPU s): " + "; ".join(
            f"{n} {b:.2f} {t:.2f} {c:.0f}" for n, b, t, c in run.hist), flush=True)
    owner = {m: r for r, m in tsv_pairs(s / "clu0.tsv")}
    m1 = {m: r for r, m in tsv_pairs(s / "clu1.tsv")}
    owner = {p: m1[r] for p, r in owner.items()}

    prots = np.array([int(ln[1:]) for ln in open(d / "whole.faa") if ln[0] == ">"], np.int64)
    duckdb.sql("CREATE TABLE s AS SELECT unnest($1) AS protein_id", params=[prots.tolist()])
    h = duckdb.sql(f"SELECT protein_id, pfam_accession, env_from, env_to, hmm_from, hmm_to FROM '{a.hits}' "
                   "JOIN s USING (protein_id)").fetchnumpy()
    dom = [h[k].astype(np.int64) for k in ("protein_id", "pfam_accession", "env_from", "env_to", "hmm_from", "hmm_to")]
    piece = max(len(ln.strip()) for ln in open(d / "pieces.faa") if ln[0] != ">")
    print(f"pieces {len(owner):,}; 30% clusters {len(set(owner.values())):,}")
    print("\n| variant | clusters | together | reach m5 | pure m5 | CPU s (2 rounds) | peak GB | largest results GB "
          "| search tmp GB |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for v in a.variants.split(","):
        w = s / v
        shutil.rmtree(w, ignore_errors=True)
        w.mkdir()
        r = Run(w, log)
        own, prof, db, big, tmp = dict(owner), s / "prof1", s / "cons1", 0.0, 0.0
        for i in (2, 3):
            m, b, t = p_round(r, v, prof, db, w, str(i), own, a, th, cov)
            big, tmp = max(big, b), max(tmp, t)
            own = {p: m[c] for p, c in own.items()}
            if i == 2:  # the next round's profiles and consensus, from these clusters (as a clustering DB)
                keys = lookup(db)
                by = defaultdict(list)
                for mem, c in m.items():
                    by[c].append(mem)
                with open(w / "c.tsv", "w") as f:
                    for c in sorted(by, key=lambda c: int(keys[c])):
                        for mem in [c, *sorted(x for x in by[c] if x != c)]:
                            f.write(f"{keys[c]}\t{keys[mem]}\n")
                r("tsv2db", w / "c.tsv", w / "c", "--output-dbtype", 6)
                consensus(r, db, w / "c", w, "2", th)
                prof, db = w / "prof2", w / "cons2"
        with open(w / "final.tsv", "w") as f:
            for p, c in own.items():
                f.write(f"{c}\t{p}\n")
        nclu, tog, res = score(w / "final.tsv", False, *dom, piece)
        print(f"| {v} | {nclu:,} | {tog:.3f} | {res[5][0]:.3f} | {res[5][1]:.3f} | {r.cpu:.0f} | {r.peak:.2f} | "
              f"{big:.3f} | {tmp:.3f} |", flush=True)


if __name__ == "__main__":
    main()
