"""Phase 4: the segment-tree pipeline as independent stages (file in, file out), for Nextflow.

Each stage is one command; parallel stages share nothing but their input files. The logic is
segpipe.py's; global ids make the outputs independent of how the work is split:
- protein ids: position in the input FASTA (shard offset + index), Z = the global count;
- profile and window ids: assigned in order, round by round, by split-profiles.

  stages.py shard-proteins  --proteins F (--shards S | --per N) [--part f] --out D           D/shard_{s}.faa, D/proteins.json
  stages.py shard-index     --parts D/part_*.json --out D             D/proteins.json (shards of every part, numbered)
  stages.py split-profiles  --hmms F.. --chunks C --round R [--prev D/profiles_{R-1}.json] --out D
                                                                       D/chunk_{R}_{c}.hmm, D/profiles_{R}.json
  stages.py prep-chunk      --chunk D/chunk_{R}_{c}.hmm --out D        D/chunk_{R}_{c}.tidx, kprep_{R}_{c}/
  stages.py search          --shard s --chunk c --round R --dir D      D/occ_{R}_{c}_{s}.npz, D/occs_{R}_{c}_{s}.npz
  stages.py reconcile       --round R --dir D [--final]                D/tree_{R}.pkl, D/nodes_{R}.npz
  stages.py extract         --shard s --round R --dir D                D/regions_{R}_{s}.pkl
  stages.py build           --batch b --of B --round R --dir D         D/nodes_{R}_{b}.hmm

Weefams (docs/weefams.md): one search of the initial profiles (round 0), then
  stages.py vtree      --dir D [--hcut H]                          D/vtree.pkl, D/wnodes.npy, D/wsample.npz
  stages.py wextract   --shard s --of B --dir D                    D/wmembers_{s}_{b}.pkl, D/wocc_{s}.npz
  stages.py wbuild     --batch b --of B --dir D [--z Z]            D/weefams_{b}.hmm, .provisional.hmm, .tsv, .chain.npz
  stages.py wcollect   --dir D                                     D/weefams.hmm, .provisional.hmm, .tsv, .chain.npz, .merges.tsv
  stages.py tile-rank  --dir D                                     D/tile_rank.npz (from the chain files)
  stages.py tile-cover --part i --of P --dir D                     D/tile_cover_{i}.npz (protein hash mod P = i)
  stages.py tile-plan  --dir D                                     D/tile_plan.npz (from the parts; else one part)
  stages.py tile-frags --shard s --dir D                           D/frags_{s}.pkl
  stages.py tile       --dir D [--miss f --prefix P]               D/weefams.tiled.hmm, D/tile.tsv, D/tile_hits.npz
  stages.py weefams-local [--dir D]                                every stage in order, for testing

Initial profiles from clusters, and the ladder (hpc/weefams/ladder): each rung builds profiles from the clusters with
>= m members not yet covered, and leaves out the proteins earlier rungs covered.
  stages.py profile-clusters --clusters T --min-members m [--sample f] [--exclude X] --out D   D/pclusters.tsv, D/pmembers.npy
  stages.py profile-extract  --shard s --of B --dir D                       D/pmem_{s}_{b}.pkl
  stages.py profile-build    --batch b --min-members m [--prefix P] --dir D D/profiles_b{b}.hmm
  stages.py covered          --shard s --cover f [--windows C] --dir D      D/covered_{s}.npy
  stages.py exclude          --covered D/covered_*.npy [--prev X] --out D   D/exclude.npz

occ_*: every hit window occurrence (window, protein, first residue, last residue); occs_*: the occurrences of the
coordinated protein sample (hash < SEG_FRAC), for the trees. Each is an .npz of four arrays, the protein int64 (every
MGnify protein, 5.7 x 10^9, has its own id) and the others int32: 20 bytes an occurrence (save_occ, load_occ).
Node regions: each shard holds all occurrences of its proteins, so a protein's hull over a node's
windows is exact per shard; each shard keeps its <= MAX_MEMBERS smallest-hash proteins per node
and build keeps the global smallest (the coordinated sample is the same whatever the split).
"""

import argparse
import io
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import os
import pickle
import queue
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyhmmer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phase4"))
sys.path.insert(0, str(ROOT / "segjoin"))
import segjoin  # noqa: E402
import segpipe as sp  # noqa: E402
import segtree as st  # noqa: E402
import weefams as wf  # noqa: E402
from boundaries import ALPH, build_model  # noqa: E402

PROCS = int(os.environ.get("STAGE_CPUS", sp.PROCS))
TREE_K = 1000  # vertical tree: bottom-k proteins per window (0: every sampled protein; nextflow.config tree_k)


def h53(p):
    return sp.segjoin_hash(np.asarray(p))


def save_occ(path, occ):
    occ = np.asarray(occ)
    np.savez(path, window=occ[:, 0].astype(np.int32), protein=occ[:, 1].astype(np.int64),
             lo=occ[:, 2].astype(np.int32), hi=occ[:, 3].astype(np.int32))


def load_occ(path):
    """(window, protein, first residue, last residue) as one int64 array."""
    z = np.load(path)
    return np.c_[z["window"], z["protein"], z["lo"], z["hi"]].astype(np.int64)


def load_occs(paths):
    occ = [load_occ(f) for f in paths]
    return np.concatenate(occ) if occ else np.zeros((0, 4), np.int64)


def tree_proteins(p):
    """Protein ids for segjoin, which takes them as u32: as they are below 2^32, else renumbered densely (the tree's
    protein sample is about 2 M proteins). Only equality matters to the tree; the sample was drawn by the real ids."""
    p = np.asarray(p)
    return p if not len(p) or p.max() < 2 ** 32 else np.unique(p, return_inverse=True)[1]


def read_fasta(path):
    """(header line, sequence) per record; plain or gzip, any line wrapping."""
    import gzip
    name, buf = None, []
    with (gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)) as f:
        for ln in f:
            if ln[0] == ">":
                if name is not None:
                    yield name, "".join(buf)
                name, buf = ln.rstrip("\n"), []
            else:
                buf.append(ln.strip())
    if name is not None:
        yield name, "".join(buf)


def in_sample(header, frac):
    """Deterministic protein subsample: a hash of the name (first word) below frac."""
    import hashlib
    name = header[1:].split(None, 1)[0].encode()
    return int.from_bytes(hashlib.blake2b(name, digest_size=8).digest(), "little") < frac * 2.0 ** 64


def shard_proteins(a):
    """Shards of a.per proteins (or a.shards equal shards: one extra counting pass), two-line FASTA.
    a.sample: keep only proteins whose name hashes below this fraction (the same ones in any order).
    a.part: one input file of several, sharded in its own task: writes shards/shard_<part>_<j>.faa (a subdirectory, so
    that an input named like an output, a previous rung's shard, is never overwritten) and part_<part>.json, which
    shard-index numbers into proteins.json."""
    part = getattr(a, "part", None)
    out = Path(a.out) if part is None else Path(a.out) / "shards"
    out.mkdir(parents=True, exist_ok=True)
    sample = getattr(a, "sample", None)
    exclude = getattr(a, "exclude", None)
    exclude = None if not exclude or Path(exclude).name == "NO_FILE" else exclude
    prefix = "shard_" if part is None else f"shard_{part}_"
    exe = os.environ.get("SHARDFA", Path(__file__).resolve().parents[1] / "shardfa/target/release/shardfa")
    if exe and Path(exe).is_file():  # the same shards, ~10x faster, gzip on its own thread (SHARDFA= for Python)
        cmd = [str(exe), "--proteins", str(a.proteins), "--out", str(out), "--prefix", prefix,
               *(["--per", str(a.per)] if a.per else ["--shards", str(a.shards)]),
               *(["--sample", repr(sample)] if sample is not None else []), *(["--exclude", exclude] if exclude else [])]
        shards, total = [], 0
        for ln in subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True).stdout.splitlines():  # stderr to the log
            path, n = ln.split("\t")
            shards.append({"shard": len(shards), "offset": total, "n": int(n), "path": path})
            total += int(n)
        return _shard_json(a, part, out, sample, shards, total)
    bitmap = load_exclude(exclude)

    def kept(r):
        if sample is not None and not in_sample(r[0], sample):
            return False
        if bitmap is None:
            return True
        i = mgyp(r[0][1:].split(None, 1)[0])
        return (i >> 3) >= len(bitmap) or not (int(bitmap[i >> 3]) >> (i & 7)) & 1

    records = (r for r in read_fasta(a.proteins) if kept(r))
    per = a.per
    if not per:
        total = sum(1 for _ in records)
        per = -(-total // a.shards)
        records = (r for r in read_fasta(a.proteins) if kept(r))
    shards, o, n, total = [], None, 0, 0
    for name, seq in records:
        if o is None or n == per:
            if o:
                o.close()
            path = out / f"{prefix}{len(shards)}.faa"
            shards.append({"shard": len(shards), "offset": total, "n": 0, "path": path.name})
            o, n = open(path, "w"), 0
        o.write(f"{name}\n{seq}\n")
        n += 1
        total += 1
        shards[-1]["n"] = n
    if o:
        o.close()
    _shard_json(a, part, out, sample, shards, total)


def _shard_json(a, part, out, sample, shards, total):
    if part is not None:
        json.dump({"part": part, "shards": [{"n": x["n"], "path": x["path"]} for x in shards]},
                  open(Path(a.out) / f"part_{part}.json", "w"), indent=1)
    else:
        json.dump({"total": total, "sample": sample, "shards": shards}, open(out / "proteins.json", "w"), indent=1)
    print(f"{total:,} proteins in {len(shards)} shards")


def shard_index(a):
    """proteins.json from every part's part_<f>.json: shards numbered in part order, each with its protein offset."""
    parts = sorted((json.load(open(f)) for f in a.parts), key=lambda x: x["part"])
    shards, total = [], 0
    for p in parts:
        for x in p["shards"]:
            shards.append({"shard": len(shards), "offset": total, "n": x["n"], "path": x["path"]})
            total += x["n"]
    json.dump({"total": total, "sample": a.sample, "shards": shards}, open(Path(a.out) / "proteins.json", "w"),
              indent=1)
    print(f"{total:,} proteins in {len(shards)} shards from {len(parts)} parts")


CHUNK_MAX = 50_000


def split_profiles(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    hmms = []
    for f in sorted(a.hmms, key=lambda x: Path(x).name):  # name order, not arrival order: ids reproducible
        if Path(f).stat().st_size == 0:  # e.g. a rung with no provisional weefams
            continue
        with pyhmmer.plan7.HMMFile(f) as hf:
            hmms += list(hf)
    prev = json.load(open(a.prev)) if a.prev else {"profile_end": 0, "window_end": 0}
    pid, wid = prev["profile_end"], prev["window_end"]
    n_chunks = max(a.chunks, -(-len(hmms) // CHUNK_MAX))  # kfpfam's index holds < 65,536 profiles a chunk
    cuts = np.linspace(0, len(hmms), n_chunks + 1).astype(int)
    chunks = []
    for c in range(n_chunks):
        part = hmms[cuts[c]:cuts[c + 1]]
        path = out / f"chunk_{a.round}_{c}.hmm"
        with open(path, "wb") as f:
            for h in part:
                h.write(f)
        nwin = [len(sp.windows_arr(h.M)[0]) for h in part]
        chunks.append({"chunk": c, "path": path.name, "profile_base": pid, "window_base": wid,
                       "n": len(part), "windows": nwin, "lengths": [h.M for h in part]})
        pid += len(part)
        wid += sum(nwin)
    json.dump({"round": a.round, "chunks": chunks, "profile_end": pid, "window_end": wid,
               "profile_start": prev["profile_end"]}, open(out / f"profiles_{a.round}.json", "w"), indent=1)
    print(f"round {a.round}: {len(hmms)} profiles in {n_chunks} chunks, windows {prev['window_end']}..{wid}")


def prep_chunk(a):
    """The chunk's index in a.mode, and mode.json beside it so search uses the mode's bars and, unless --no-viterbi,
    kfpfam's Viterbi call."""
    path = Path(a.chunk)
    tag = path.stem.replace("chunk_", "")
    with pyhmmer.plan7.HMMFile(path) as f:
        hmms = list(f)
    kp, tidx = Path(a.out) / f"kprep_{tag}", Path(a.out) / f"chunk_{tag}.tidx"
    theta, bar, gate, _ = sp.MODES[a.mode]
    sp.kfpfam_index(kp, hmms, tidx, theta=theta)
    json.dump({"mode": a.mode, "viterbi": a.viterbi}, open(kp / "mode.json", "w"))


def path_windows(called, lengths, plens):
    """Window occurrences from the Viterbi's paths, as segpipe.hit_windows takes them from an HMMER alignment.
    called: (profile, path as "column,residue,length;..." runs, 0-based) a pair, plens its proteins' lengths.
    All pairs at once: pair k's columns are offset by k << 20, so one searchsorted serves every pair.
    Returns (pair, window, first, last residue), residues 1-based."""
    keep = [k for k, (_, path) in enumerate(called) if path]
    if not keep:
        return (np.zeros(0, np.int64),) * 4
    nr = np.array([called[k][1].count(";") + 1 for k in keep])
    runs = np.array(";".join(called[k][1] for k in keep).replace(";", ",").split(","), np.int64).reshape(-1, 3)
    pair = np.repeat(np.arange(len(keep)), nr)
    gs = (pair << 20) + runs[:, 0] + 1  # a run's first and last match column, 1-based, offset by its pair
    ge = gs + runs[:, 2] - 1
    end = np.cumsum(nr)
    first, last = gs[end - nr] - (np.arange(len(keep)) << 20), ge[end - 1] - (np.arange(len(keep)) << 20)
    wins = {}
    for M in {lengths[called[k][0]] for k in keep}:
        wins[M] = sp.windows_arr(M)
    nw = np.array([len(wins[lengths[called[k][0]]][0]) for k in keep])
    wl = np.concatenate([wins[lengths[called[k][0]]][0] for k in keep]).astype(np.int64)
    wh = np.concatenate([wins[lengths[called[k][0]]][1] for k in keep]).astype(np.int64)
    pk = np.repeat(np.arange(len(keep)), nw)
    widx = np.arange(len(pk)) - np.repeat(np.cumsum(nw) - nw, nw)
    a = np.searchsorted(ge, (pk << 20) + wl)  # first run reaching the window
    b = np.searchsorted(gs, (pk << 20) + wh, "right") - 1  # last run starting in it
    fc = np.maximum(gs[np.minimum(a, len(gs) - 1)], (pk << 20) + wl)
    lc = np.minimum(ge[np.maximum(b, 0)], (pk << 20) + wh)
    span = np.minimum(wh, last[pk]) - np.maximum(wl, first[pk]) + 1
    ok = (a < len(gs)) & (b >= 0) & (fc <= lc) & (span >= st.need(wh - wl + 1, np.asarray(plens)[keep][pk]))
    a, b, fc, lc, pk = a[ok], b[ok], fc[ok], lc[ok], pk[ok]
    return (np.asarray(keep)[pk], widx[ok], runs[a, 1] + fc - gs[a] + 1, runs[b, 1] + lc - gs[b] + 1)


def search(a):
    d = Path(a.dir)
    prot = json.load(open(d / "proteins.json"))
    sh = prot["shards"][a.shard]
    meta = json.load(open(d / f"profiles_{a.round}.json"))["chunks"][a.chunk]
    tag = f"{a.round}_{a.chunk}"
    t0 = time.time()
    faa = d / sh["path"]
    # the shard (two-line FASTA) as two flat buffers and offsets, not one Python object a sequence: forked workers
    # that touch per-sequence objects update their reference counts, so each worker copies the pages they sit on and,
    # over a search, most of the shard (16 workers x 5 M proteins went past 32 GB)
    lines = faa.read_bytes().split(b"\n")
    names = [ln[1:].split(None, 1)[0] for ln in lines[0::2] if ln]
    seqs = lines[1::2][:len(names)]
    del lines
    sp.G.clear()
    sp.G.update(nbuf=b"".join(names), noff=np.r_[0, np.cumsum([len(x) for x in names])],
                sbuf=b"".join(seqs), soff=np.r_[0, np.cumsum([len(x) for x in seqs])], off=sh["offset"])
    del seqs
    local = {x.decode(): i for i, x in enumerate(names)}
    del names
    with pyhmmer.plan7.HMMFile(d / meta["path"]) as f:
        hmms = list(f)
    pairs = d / f"pairs_{tag}_{a.shard}.tsv"
    sp.Z = prot["total"]  # E-values over every protein and not this shard's
    kp = d / f"kprep_{tag}"
    mode = json.load(open(kp / "mode.json"))["mode"] if (kp / "mode.json").exists() else None
    _, bar, gate, _ = sp.MODES[mode] if mode else (None, sp.BAR, sp.GATE, None)
    env = sp.filter_env(PROCS, mode)
    viterbi = mode is not None and json.load(open(kp / "mode.json")).get("viterbi", False)
    if viterbi:  # pairs called by kfpfam's Viterbi where it is clear (VIT_MARGIN orders from HMMER's cut), HMMER the rest
        env.update(FILTER_VITERBI=str(kp / "trans7.f32"), FILTER_VITERBI_CAL=str(kp / "vcal.txt"),
                   FILTER_VITERBI_Z=str(prot["total"]), FILTER_VITERBI_E=str(sp.E), FILTER_VITERBI_MARGIN=str(sp.VIT_MARGIN))
    t_f = time.time()
    joined = subprocess.run([str(sp.FILTER), "join", str(kp), str(d / f"chunk_{tag}.tidx"), str(bar),
                             str(gate), str(sp.BLOCK), str(faa), str(pairs)], check=True, capture_output=True,
                            text=True, env=env)
    # candidates as one int64 key a pair (profile << 32 | protein's index in the shard), not Python sets (~70 bytes a
    # member); then no shard-wide dict and a frozen heap, so that 16 forked workers don't each copy the parent's objects
    from array import array
    t_f = time.time() - t_f
    keys = array("q")
    called, n_drop = [], 0  # the Viterbi's hits: profile, protein's index, path
    for ln in open(pairs):
        f = ln.rstrip("\n").split("\t")  # name, profile, d, gapped[, Viterbi score, first, last, path, call]
        if viterbi and f[8] == "1":
            called.append((int(f[1]), local[f[0]], f[7]))
        elif viterbi and f[8] == "-1":
            n_drop += 1
        else:
            keys.append(int(f[1]) << 32 | local[f[0]])
    pairs.unlink()
    del local
    keys = np.unique(np.frombuffer(keys, np.int64))
    n_cand = len(keys)
    prof, idx = keys >> 32, keys & 0xFFFFFFFF
    del keys
    cut = np.flatnonzero(np.diff(prof)) + 1
    t1 = time.time()
    # sp._search indexes G["block"] by these and gives protein ids as G["off"] + index
    # at most BATCH candidates a job: a worker holds its job's sequences (~1 KB each) and every hit's domains and
    # alignment (5-8 KB) until the job ends, and 16 workers on the 16 biggest profiles at once went past 32 GB. With Z
    # fixed, E-values don't depend on how candidates are split
    B = int(os.environ.get("SEARCH_BATCH", 10_000))
    jobs = sorted(((int(g[0]), hmms[int(g[0])], c[i:i + B]) for g, c in zip(np.split(prof, cut), np.split(idx, cut))
                   for i in range(0, len(c), B)), key=lambda j: -len(j[2]))
    del prof, idx
    wbase = np.r_[0, np.cumsum(meta["windows"])] + meta["window_base"]
    rows, hits = [], 0
    import gc
    gc.collect()
    gc.freeze()  # the forked workers' collections then leave the inherited objects (and their pages) alone
    with ProcessPoolExecutor(PROCS, mp_context=mp.get_context("fork")) as pool:  # raises if a worker dies; Pool hangs
        for pi, n, r in pool.map(sp._search, jobs):
            hits += n
            if len(r):
                r = r.copy()
                r[:, 0] += wbase[pi]
                rows.append(r)
    t_pool = time.time() - t1
    tw = time.time()
    soff = sp.G["soff"]
    lengths = [h.M for h in hmms]
    if called:  # Viterbi calls: windows from its paths
        pi, ii = np.array([c[0] for c in called]), np.array([c[1] for c in called])
        k, j, f0, f1 = path_windows([(c[0], c[2]) for c in called], lengths, soff[ii + 1] - soff[ii])
        rows.append(np.stack([wbase[pi[k]] + j, sh["offset"] + ii[k], f0, f1], 1).astype(np.int64))
    hits += len(called)
    t_windows = time.time() - tw
    occ = np.concatenate(rows) if rows else np.zeros((0, 4), np.int64)
    save_occ(d / f"occ_{tag}_{a.shard}.npz", occ)
    keep = h53(occ[:, 1]) < np.uint64(int(sp.FRAC * 2 ** 53))
    save_occ(d / f"occs_{tag}_{a.shard}.npz", occ[keep])  # with residue ranges: the vertical tree needs them
    json.dump({"candidates": n_cand + len(called) + n_drop, "to_hmmer": n_cand,
               "viterbi_called": len(called), "viterbi_dropped": n_drop, "mode": mode or "r999",
               "t_filter": t_f, "t_hmmer_pool": t_pool, "t_windows": t_windows,
               "hits": hits, "occurrences": len(occ), "t_join": t1 - t0,
               "t_hmmer": time.time() - t1, "filter": joined.stderr.splitlines()[-1]},
              open(d / f"search_{tag}_{a.shard}.json", "w"))
    print(f"search r{a.round} c{a.chunk} s{a.shard}: {n_cand + len(called) + n_drop:,} candidates "
          f"({len(called):,} called and {n_drop:,} dropped by the Viterbi, {n_cand:,} to HMMER), "
          f"{hits:,} hits, {len(occ):,} occurrences")


def window_profiles(d, upto):
    """Window id -> profile id, for rounds 0..upto."""
    out = []
    for r in range(upto + 1):
        for c in json.load(open(d / f"profiles_{r}.json"))["chunks"]:
            for k, nw in enumerate(c["windows"]):
                out += [c["profile_base"] + k] * nw
    return np.array(out, np.int64)


def window_columns(d, r):
    """Window id -> (first, last) column in its initial profile, for round r (None if the profiles
    json predates the stored lengths)."""
    out = []
    for c in json.load(open(d / f"profiles_{r}.json"))["chunks"]:
        if "lengths" not in c:
            return None
        for M in c["lengths"]:
            lo, hi = sp.windows_arr(M)
            out += list(zip(lo.tolist(), hi.tolist()))
    return np.array(out, np.int32)


def reconcile(a):
    d = Path(a.dir)
    occ = load_occs([f for r in range(a.round + 1) for f in sorted(d.glob(f"occs_{r}_*_*.npz"))])
    seg_prof = window_profiles(d, a.round)
    n = len(seg_prof)
    prot = tree_proteins(occ[:, 1])
    merges, sj = segjoin.tree(occ[:, 0], prot, n, frac=1.0, floor=sp.FLOOR)  # already sampled
    ann = segjoin.annotate(merges, occ[:, 0], prot, seg_prof)
    pickle.dump({"merges": merges, "ann": ann, "seg_prof": seg_prof, "join": sj},
                open(d / f"tree_{a.round}.pkl", "wb"))
    if a.final:
        print(f"final tree: {n:,} windows, {len(occ):,} sampled occurrences, {sj}")
        return
    built = set(range(json.load(open(d / "profiles_0.json"))["profile_end"], int(seg_prof.max()) + 1))
    nodes, reason = sp.select(ann, n, seg_prof, built)
    leaves = [np.array(sp.leaves_of(x, n, ann), np.int64) for x in nodes]
    np.savez(d / f"nodes_{a.round}.npz", nodes=np.array(nodes, np.int64),
             off=np.r_[0, np.cumsum([len(x) for x in leaves])].astype(np.int64),
             leaves=np.concatenate(leaves) if leaves else np.zeros(0, np.int64))
    print(f"reconcile r{a.round}: {n:,} windows, {len(occ):,} sampled occurrences, {sj}; {len(nodes)} nodes selected "
          f"({sum('low' in reason[x] for x in nodes)} low overlap, {sum('large' in reason[x] for x in nodes)} large)")


def extract(a):
    d = Path(a.dir)
    sh = json.load(open(d / "proteins.json"))["shards"][a.shard]
    z = np.load(d / f"nodes_{a.round}.npz")
    nodes, off, leaves = z["nodes"], z["off"], z["leaves"]
    files = [f for r in range(a.round + 1) for f in sorted(d.glob(f"occ_{r}_*_{a.shard}.npz"))]
    occ = load_occs(files)
    occ = occ[np.argsort(occ[:, 0], kind="stable")]
    by_seg = np.searchsorted(occ[:, 0], np.arange(int(window_profiles(d, a.round).size) + 1))
    seqs = [ln.rstrip("\n") for i, ln in enumerate(open(d / sh["path"])) if i % 2]
    out = {}
    for k, x in enumerate(nodes):
        ls = leaves[off[k]:off[k + 1]]
        rows = [occ[by_seg[s]:by_seg[s + 1]] for s in ls]
        rows = np.concatenate(rows) if rows else np.zeros((0, 4), np.int64)
        if not len(rows):
            continue
        rows = rows[np.argsort(rows[:, 1], kind="stable")]
        st = np.r_[0, np.flatnonzero(np.diff(rows[:, 1])) + 1]
        prot = rows[st, 1]
        lo, hi = np.minimum.reduceat(rows[:, 2], st), np.maximum.reduceat(rows[:, 3], st)
        hs = h53(prot)
        keep = np.argsort(hs)[:sp.MAX_MEMBERS]
        out[int(x)] = [(int(hs[j]), seqs[prot[j] - sh["offset"]][lo[j] - 1:hi[j]]) for j in keep]
    pickle.dump(out, open(d / f"regions_{a.round}_{a.shard}.pkl", "wb"))
    print(f"extract r{a.round} s{a.shard}: regions for {len(out)} nodes")


def build(a):
    d = Path(a.dir)
    nodes = np.load(d / f"nodes_{a.round}.npz")["nodes"]
    mine = set(nodes[a.batch::a.of].tolist())
    regs = defaultdict(list)
    for f in sorted(d.glob(f"regions_{a.round}_*.pkl")):
        for x, v in pickle.load(open(f, "rb")).items():
            if x in mine:
                regs[x] += v
    jobs = []
    for x in sorted(regs):
        v = sorted(regs[x])[:sp.MAX_MEMBERS]  # global coordinated sample
        if len(v) >= 10:
            jobs.append((f"r{a.round}n{x}", [s for _, s in v]))
    with ProcessPoolExecutor(PROCS, mp_context=mp.get_context("fork")) as pool:  # raises if a worker dies; Pool hangs
        hmms = list(pool.map(sp._build, jobs))
    with open(d / f"nodes_{a.round}_{a.batch}.hmm", "wb") as f:
        for h in hmms:
            h.write(f)
    print(f"build r{a.round} batch {a.batch}: {len(hmms)} node profiles")


def load_occ_columns(paths):
    """Window, protein, first and last residue as uint32 columns, file by file (16 bytes an occurrence; proteins
    renumbered densely if any id is >= 2^32, as tree_proteins does), and the protein ids as stored (for hashes)."""
    cols = [[], [], [], []]
    for f in paths:
        z = np.load(f)
        for c, k in zip(cols, ("window", "protein", "lo", "hi")):
            v = z[k]
            c.append(v.astype(np.uint32) if k != "protein" or not len(v) or v.max() < 2 ** 32 else v)
    out = [np.concatenate(c) if c else np.zeros(0, np.uint32) for c in cols]
    return out[0], out[1], out[2], out[3]


def vtree(a):
    """Vertical tree over the round-0 occurrences of the protein sample (other profile, overlapping residues),
    each window's proteins sampled to its bottom-k by hash (a.tree_k; 0: all), and the candidate weefams:
    maximal nodes below hcut, plus windows under none."""
    d = Path(a.dir)
    t0 = time.time()
    win, prot, lo, hi = load_occ_columns(sorted(d.glob("occs_0_*_*.npz")))  # proteins with hash < SEG_FRAC
    seg_prof = window_profiles(d, 0)
    n = len(seg_prof)
    tp = tree_proteins(prot) if prot.dtype != np.uint32 else prot
    print(f"vtree: {len(win):,} occurrences loaded, {time.time() - t0:.0f} s", flush=True)
    merges, sj = segjoin.tree(win, tp, n, frac=1.0, floor=sp.FLOOR, lo=lo, hi=hi, prof_of_seg=seg_prof,
                              threads=PROCS, k=a.tree_k, vov=a.vov)
    del lo, hi
    print(f"vtree: tree {sj}, {time.time() - t0:.0f} s", flush=True)
    ann = segjoin.annotate(merges, win, tp, seg_prof)
    m = len(ann["height"])
    parent_h = np.full(n + m, np.inf)  # height of each node's parent (inf: a root)
    for i in range(m):
        parent_h[ann["left"][i]] = parent_h[ann["right"][i]] = ann["height"][i]
    h = np.r_[np.zeros(n), ann["height"]]
    nodes = np.flatnonzero((h < a.hcut) & (parent_h >= a.hcut))
    cand = np.full(n, -1, np.int64)  # window -> index of its candidate in wnodes (they partition the windows)
    for i, x in enumerate(nodes):
        cand[_leaves(int(x), n, ann)] = i
    np.savez(d / "wsample.npz", cand=cand, thresh=wf.member_thresh(win, prot, n, sp.FRAC))
    cols = window_columns(d, 0)
    pickle.dump({"ann": ann, "n": n, "seg_prof": seg_prof, "join": sj, "win_cols": cols}, open(d / "vtree.pkl", "wb"))
    np.save(d / "wnodes.npy", nodes)
    print(f"vtree: {n:,} windows, {len(win):,} occurrences, {sj}; {len(nodes):,} candidate weefams "
          f"({(nodes < n).sum():,} single windows), {time.time() - t0:.0f} s")


def wextract(a):
    """Per window, this shard's occurrences of proteins below the window's sample threshold, and
    the sequence around each kept protein's occurrences (padded by W / 2); one file per build batch."""
    d = Path(a.dir)
    sh = json.load(open(d / "proteins.json"))["shards"][a.shard]
    ws = np.load(d / "wsample.npz")
    thresh = ws["thresh"]
    rows = []
    for f in sorted(d.glob(f"occ_0_*_{a.shard}.npz")):  # file by file, filtered on the stored columns: memory = kept
        z = np.load(f)
        w, p = z["window"], z["protein"]
        k = wf.h53(p).astype(np.float64) <= thresh[w]
        rows.append(np.c_[w[k], p[k], z["lo"][k], z["hi"][k]].astype(np.int64))
    occ = np.concatenate(rows) if rows else np.zeros((0, 4), np.int64)
    hs = wf.h53(occ[:, 1])
    seqs = [ln.rstrip("\n") for i, ln in enumerate(open(d / sh["path"])) if i % 2]
    pad = st.W // 2
    po = occ[np.argsort(occ[:, 1], kind="stable")]
    bnd = np.r_[0, np.flatnonzero(np.diff(po[:, 1])) + 1] if len(po) else np.zeros(0, np.int64)
    s0 = np.maximum(np.minimum.reduceat(po[:, 2], bnd) - pad, 1) if len(po) else bnd
    s1 = np.maximum.reduceat(po[:, 3], bnd) + pad if len(po) else bnd
    seg = {}
    for p, x0, x1 in zip(po[bnd, 1].tolist(), s0.tolist(), s1.tolist()):
        full = seqs[p - sh["offset"]]
        seg[p] = (x0, full[x0 - 1:x1], len(full))  # start, segment, protein length
    # the tree record for building any node after the run (explore/node_build.py): occurrences only, segments are
    # cut again from the proteins FASTA (weefams-hierarchy.md)
    np.savez_compressed(d / f"wocc_{a.shard}.npz", window=occ[:, 0].astype(np.uint32), protein=occ[:, 1],
                        lo=occ[:, 2].astype(np.uint32), hi=occ[:, 3].astype(np.uint32))
    batch = ws["cand"][occ[:, 0]] % a.of  # wbuild b builds wnodes[b::of]
    o = np.argsort(batch, kind="stable")  # each batch's rows in their order
    bs = np.searchsorted(batch[o], np.arange(a.of + 1))
    for b in range(a.of):
        i = o[bs[b]:bs[b + 1]]
        pickle.dump({"occ": occ[i], "hash": hs[i], "seq": {p: seg[p] for p in np.unique(occ[i, 1]).tolist()}},
                    open(d / f"wmembers_{a.shard}_{b}.pkl", "wb"))
    print(f"wextract s{a.shard}: {len(occ):,} occurrences kept for {len(np.unique(occ[:, 0])):,} windows, "
          f"{len(seg):,} protein segments, {a.of} batches")


W_G = {}  # shared with forked wbuild workers


def _leaves(x, n, ann):
    out, stack = [], [x]
    while stack:
        y = stack.pop()
        if y < n:
            out.append(y)
        else:
            stack += [int(ann["left"][y - n]), int(ann["right"][y - n])]
    return out


def _region(m, pad):
    """A member's sequence with pad residues a side (within the stored segment), and its span in it."""
    s0, sq = W_G["seq"][m[0]][:2]
    a0 = max(m[1] - pad, s0)
    return sq[a0 - s0:m[2] + pad - s0 + 1], m[1] - a0 + 1, m[2] - a0 + 1


def _stats(x, hmm, aln, rows, mem):
    """The information columns of a built weefam (wf.model_stats, wf.column_stats): its model's bits per column and
    effective sequences over sequences; its members' leave-one-out bits per residue; for a merge, the bits per column
    its two children's members' columns diverge (each member on the side its occurrences' windows are)."""
    n, ann = W_G["n"], W_G["ann"]
    side = None
    if x >= n:
        lw = np.isin(rows[:, 0], _leaves(int(ann["left"][x - n]), n, ann))
        by = {}
        for (p, lo, hi), left in zip(rows[:, 1:].tolist(), lw.tolist()):
            by.setdefault(p, []).append((lo, hi, left))
        side = []
        for p, lo, hi in mem:
            s = {left for a, b, left in by[p] if a >= lo and b <= hi}
            side.append(2 if len(s) == 2 else 0 if True in s else 1)
    re, neff = wf.model_stats(hmm)
    loo, js = wf.column_stats(*aln, side=side)
    return {"re_pos": round(re, 3), "neff": round(neff, 3), "loo_bits": round(loo, 3), "merge_js": round(js, 3)}


NO_STATS = {"re_pos": float("nan"), "neff": float("nan"), "loo_bits": float("nan"), "merge_js": float("nan")}


def _node(x):
    """Node x's members (the union's bottom-k), split, and if there are enough, its weefam built, cut and tested."""
    G = W_G
    n, ann = G["n"], G["ann"]
    wins = _leaves(x, n, ann)
    rows = np.concatenate([G["occ"][G["by_w"][w]:G["by_w"][w + 1]] for w in wins])
    hs = wf.h53(rows[:, 1])
    tau = G["thresh"][wins].min()  # the union is a uniform sample below the windows' smallest threshold
    rows, hs = rows[hs.astype(np.float64) <= tau], hs[hs.astype(np.float64) <= tau]
    u = np.unique(hs)
    rows = rows[hs <= u[min(len(u), wf.K_MEMBERS) - 1]] if len(u) else rows  # bottom-k of the union
    est = wf.kmv(u, wf.K_MEMBERS) if len(u) >= wf.K_MEMBERS or tau >= 2.0 ** 53 else len(u) / (tau / 2.0 ** 53)
    mem = wf.group_members(rows)
    r = {"wins": wins, "est": est, "tr": [m for m in mem if wf.is_train(m[0])],
         "te": [m for m in mem if not wf.is_train(m[0])], "hmm": None}
    if len(r["tr"]) >= wf.MIN_TRAIN and len(r["te"]):
        r["hmm"], r["spans"], aln = wf.build_trim([_region(m, wf.CONTEXT)[0] for m in r["tr"]], by="re",
                                                  width=wf.WIDTH, ere=wf.ERE, spans=True, aln=True)
        r["stats"] = _stats(x, r["hmm"], aln, rows, r["tr"])
        r["frags"] = wf.read_fragments([_region(m, st.W // 2) for m in r["te"]])
        r["sc"] = wf.region_scores(r["hmm"], r["frags"])
        e = r["hmm"].evalue_parameters
        r["cut"] = wf.e_cut(e.f_lambda, e.f_tau, z=G["z"])
        r["recall"] = float((r["sc"] >= r["cut"]).mean())
    return r


def _children_win(x, r):
    """A merge passing below MERGE_CMP: do its two children, each accepted on its own held-out members, together
    find more of its held-out fragments than it does? (They are then tried in its place, as after a failure.)"""
    n, ann = W_G["n"], W_G["ann"]
    found = np.zeros(len(r["frags"]), bool)
    for k in (int(ann["left"][x - n]), int(ann["right"][x - n])):
        c = _node(k)
        if c["hmm"] is not None and c["recall"] >= wf.SELF_MIN:
            found |= wf.region_scores(c["hmm"], r["frags"]) >= c["cut"]
    return found.mean() > r["recall"]


def _weefam(x):
    """Build, cut and test the weefam of node x. Returns ((row dict, hmm or None, chaining data), None), or
    (row dict, (left, right)) if x is a merge that fails self-recall, or passes below MERGE_CMP and its children do
    better: its children are tried instead."""
    G = W_G
    n, ann = G["n"], G["ann"]
    r = _node(x)
    wins, tr, te = r["wins"], r["tr"], r["te"]
    info = {"node": int(x), "windows": len(wins), "profiles": len({int(G["seg_prof"][w]) for w in wins}),
            "members_est": round(r["est"]), "train": len(tr), "test": len(te),
            "M": 0, "cut": float("nan"), "fp_expected": float("nan"), "recall": float("nan"), "accepted": False,
            "provisional": False,
            "lowc": round(float(np.mean([wf.entropy(_region(m, 0)[0]) < wf.LOWC_BITS for m in tr + te])), 3)
            if tr or te else float("nan"), **NO_STATS}
    out = chain = None
    if r["hmm"] is not None:
        hmm, cut, rec = r["hmm"], r["cut"], r["recall"]
        info.update(M=hmm.M, cut=cut, fp_expected=wf.E_CUT, recall=rec, accepted=rec >= wf.SELF_MIN, **r["stats"])
        kids = (int(ann["left"][x - n]), int(ann["right"][x - n])) if x >= n else None
        if kids and info["accepted"] and rec < wf.MERGE_CMP and _children_win(x, r):
            return info, kids  # ponytail: children rebuilt in their own tasks; pass them on if costly
        hmm.name = f"{W_G.get('prefix', 'wee')}{x}"
        hmm.description = (f"weefam node {x}: {len(wins)} windows, {info['profiles']} profiles, "
                           f"~{info['members_est']} members; self-recall {rec:.2f} at cut {cut:.2f}")
        hmm.cutoffs.gathering = (cut, cut)
        out = hmm
        # chaining data: every sampled member, the training members' residues under the weefam's columns
        # (protein coordinates), the held-out members' read-fragment scores; and the node's windows
        base = [max(m[1] - wf.CONTEXT, G["seq"][m[0]][0]) - 1 for m in tr]
        core = [(b + s0, b + s1) if s0 else (-1, -1) for b, (s0, s1) in zip(base, r["spans"])]
        plen = [G["seq"][m[0]][2] if len(G["seq"][m[0]]) > 2 else -1 for m in tr + te]
        chain = {"members": [(x, m[0], m[1], m[2], c0, c1, 1, np.nan, n_) for m, (c0, c1), n_ in zip(tr, core, plen)]
                 + [(x, m[0], m[1], m[2], -1, -1, 0, float(v), n_) for m, v, n_ in zip(te, r["sc"], plen[len(tr):])],
                 "windows": [(x, w) for w in wins]}
    if not info["accepted"] and x >= n:  # merge rejected: its children are tried instead (wbuild queues them)
        return info, (int(ann["left"][x - n]), int(ann["right"][x - n]))
    if not info["accepted"] and info["lowc"] < 0.5:  # a single window: provisional, for the recruit round
        if out is not None and info["recall"] >= wf.PROV_MIN:  # a near-miss
            info["provisional"] = True
        elif out is None and len(tr) + len(te) >= wf.PROV_MEMBERS:  # too small to test: built on every member
            out, aln = wf.build_trim([_region(m, wf.CONTEXT)[0] for m in tr + te], by="re", width=wf.WIDTH,
                                     ere=wf.ERE, aln=True)
            info.update(_stats(x, out, aln, None, tr + te))  # a single window: no merge columns
            e = out.evalue_parameters
            cut = wf.e_cut(e.f_lambda, e.f_tau, z=G["z"])
            out.name = f"{W_G.get('prefix', 'wee')}{x}"
            out.description = f"provisional weefam node {x}: {len(tr) + len(te)} members, untested, cut {cut:.2f}"
            out.cutoffs.gathering = (cut, cut)
            info.update(M=out.M, cut=cut, fp_expected=wf.E_CUT, provisional=True)
    return (info, out, chain), None


CHAIN_COLS = ("wee", "protein", "lo", "hi", "core_lo", "core_hi", "train", "score", "plen")


def write_chain(path, res, win_cols, seg_prof):
    """weefams_*.chain.npz, accepted weefams only (wee = node id, the HMM's name without 'wee'):
    members: wee, protein (global id: position in the input FASTA), lo, hi (the member's residues
    from the occurrences), core_lo, core_hi (residues aligned to the weefam's first and last column,
    training members; else -1), train (1/0), score (held-out: best bits on its read fragment), plen
    (the protein's length);
    windows: wee, window, profile, col_lo, col_hi (the window's columns in its initial profile)."""
    mem = [r for _, _, ch in res if ch for r in ch["members"]]
    win = [r for _, _, ch in res if ch for r in ch["windows"]]
    m = np.array(mem, np.float64).reshape(-1, len(CHAIN_COLS))
    w = np.array(win, np.int64).reshape(-1, 2)
    cols = win_cols[w[:, 1]] if win_cols is not None and len(w) else np.full((len(w), 2), -1)
    # int32 but the protein, int64: every MGnify protein has its own id; node ids and residues are far below 2^31
    np.savez_compressed(path, **{k: m[:, i].astype(np.float32 if k == "score" else np.int64 if k == "protein" else np.int32)
                                 for i, k in enumerate(CHAIN_COLS)},
                        win_wee=w[:, 0].astype(np.int32), window=w[:, 1].astype(np.int32),
                        profile=(seg_prof[w[:, 1]] if len(w) else w[:, 1]).astype(np.int32),
                        col_lo=cols[:, 0].astype(np.int32), col_hi=cols[:, 1].astype(np.int32))


def wbuild(a):
    d = Path(a.dir)
    nodes = np.load(d / "wnodes.npy")[a.batch::a.of]
    t = pickle.load(open(d / "vtree.pkl", "rb"))
    n, ann = t["n"], t["ann"]
    need = set()
    for x in nodes:
        need.update(_leaves(int(x), n, ann))
    occ, hs, seq = [], [], {}
    for f in sorted(d.glob(f"wmembers_*_{a.batch}.pkl")):
        z = pickle.load(open(f, "rb"))
        m = np.isin(z["occ"][:, 0], list(need))
        occ.append(z["occ"][m])
        hs.append(z["hash"][m])
        ps = set(np.unique(z["occ"][m, 1]).tolist())
        seq.update({p: v for p, v in z["seq"].items() if p in ps})
    occ = np.concatenate(occ).astype(np.int64) if occ else np.zeros((0, 4), np.int64)
    occ = occ[np.argsort(occ[:, 0], kind="stable")]
    W_G.update(n=n, ann=ann, seg_prof=t["seg_prof"], occ=occ, seq=seq, z=a.z, prefix=a.prefix,
               thresh=np.load(d / "wsample.npz")["thresh"],
               by_w=np.searchsorted(occ[:, 0], np.arange(n + 1)))
    # every node is a task, and a rejected merge's children go back in the queue, so a deep split doesn't run
    # serially in one worker; results in depth-first order (each node, or its children's results in its place)
    done, q = {}, queue.SimpleQueue()
    with ProcessPoolExecutor(PROCS, mp_context=mp.get_context("fork")) as pool:  # raises if a worker dies
        def submit(x):
            pool.submit(_weefam, x).add_done_callback(lambda f: q.put((x, f)))
        for x in nodes:
            submit(int(x))
        pending = len(nodes)
        while pending:  # each finished node in turn (a queue: no scan of the pending ones)
            x, f = q.get()
            pending -= 1
            done[x] = f.result()
            for y in done[x][1] or ():
                submit(y)
                pending += 1

    res = []
    for x in nodes:
        stack = [int(x)]
        while stack:  # depth-first, left child first
            r, kids = done[stack.pop()]
            if kids is None:
                res.append(r)
            else:
                stack += kids[::-1]
    cols = list(res[0][0]) if res else []
    with open(d / f"weefams_{a.batch}.hmm", "wb") as f, open(d / f"weefams_{a.batch}.tsv", "w") as g, \
            open(d / f"weefams_{a.batch}.provisional.hmm", "wb") as pf:
        g.write("\t".join(cols) + "\n")
        for info, hmm, _ in res:
            g.write("\t".join(str(info[k]) for k in cols) + "\n")
            if hmm is not None and info["accepted"]:
                hmm.write(f)
            elif hmm is not None and info["provisional"]:
                hmm.write(pf)
    write_chain(d / f"weefams_{a.batch}.chain.npz", [r for r in res if r[0]["accepted"]], t.get("win_cols"),
                t["seg_prof"])
    # merges replaced by their children (accepted False: failed self-recall; True: gave way under MERGE_CMP); WCOLLECT
    # joins them into weefams.merges.tsv, the record of the tree's built nodes that no weefam row holds
    merged = [r for r, kids in done.values() if kids is not None]
    with open(d / f"merges_{a.batch}.tsv", "w") as g:
        g.write("\t".join(cols) + "\n")
        g.writelines("\t".join(str(r[k]) for k in cols) + "\n" for r in merged)
    acc = sum(r[0]["accepted"] for r in res)
    prov = sum(r[0]["provisional"] for r in res)
    gave_way = sum(r["accepted"] for r in merged)
    print(f"wbuild b{a.batch}: {len(nodes):,} candidates -> {len(res):,} tested, {acc:,} weefams accepted, "
          f"{prov:,} provisional; {gave_way:,} merges gave way to their children")


def wcollect(a):
    d = Path(a.dir)
    tsv = sorted(d.glob("weefams_*.tsv"), key=lambda f: int(f.stem.split("_")[1]))
    with open(d / "weefams.hmm", "wb") as f, open(d / "weefams.provisional.hmm", "wb") as g:
        for t in tsv:
            f.write((d / f"{t.stem}.hmm").read_bytes())
            if (d / f"{t.stem}.provisional.hmm").exists():
                g.write((d / f"{t.stem}.provisional.hmm").read_bytes())
    lines = [ln for i, t in enumerate(tsv) for j, ln in enumerate(open(t)) if i == 0 or j > 0]
    parts = [np.load(d / f"{t.stem}.chain.npz") for t in tsv if (d / f"{t.stem}.chain.npz").exists()]
    if parts:
        np.savez_compressed(d / "weefams.chain.npz", **{k: np.concatenate([z[k] for z in parts]) for k in parts[0].files})
    open(d / "weefams.tsv", "w").writelines(lines)
    mt = sorted(d.glob("merges_*.tsv"), key=lambda f: int(f.stem.split("_")[1]))
    open(d / "weefams.merges.tsv", "w").writelines(
        ln for i, t in enumerate(mt) for j, ln in enumerate(open(t)) if i == 0 or j > 0)
    rows =[ln.rstrip("\n").split("\t") for ln in lines]
    hdr, body = rows[0], rows[1:]
    acc = [r for r in body if r[hdr.index("accepted")] == "True"]
    rec = np.array([float(r[hdr.index("recall")]) for r in acc])
    cut = np.array([float(r[hdr.index("cut")]) for r in acc])
    print(f"wcollect: {len(body):,} tested, {len(acc):,} weefams; median self-recall {np.median(rec):.2f}, "
          f"median cut {np.median(cut):.1f} bits" if len(acc) else f"wcollect: {len(body):,} tested, 0 weefams")


# Tiling (docs/weefams-review.md, R5): a weefam whose training cores larger weefams cover is dropped if those find
# nearly all of its held-out read fragments.
TILE_COVER = 0.5   # a core is covered by a core of a larger weefam over >= this share of it; a weefam is a candidate
                   # if >= this share of its cores are covered
TILE_MISS = 0.1    # dropped if its kept coverers miss < this share of its held-out fragments
TILE_COVERERS = 5  # a candidate's most frequent coverers checked
TILE_HELD = 50     # held-out members a candidate is checked on (lowest hash)


def cover_by(prot, lo, hi, rk):
    """Per core (sorted by protein, lo): the smallest rank of a core on its protein covering >= TILE_COVER of it,
    or int64 max if none. Vectorised over neighbour offsets: core i is compared with i + t while they still overlap."""
    n = len(prot)
    by = np.full(n, np.iinfo(np.int64).max)
    ln = hi - lo + 1
    act, t = np.arange(n - 1), 1
    while len(act):
        act = act[act + t < n]
        j = act + t
        ok = (prot[j] == prot[act]) & (lo[j] <= hi[act])  # sorted by lo: once i misses i + t, it misses the rest
        act, j = act[ok], j[ok]
        ov = np.minimum(hi[act], hi[j]) - lo[j] + 1
        m = (rk[act] < rk[j]) & (ov >= TILE_COVER * ln[j])
        np.minimum.at(by, j[m], rk[act][m])
        m = (rk[j] < rk[act]) & (ov >= TILE_COVER * ln[act])
        np.minimum.at(by, act[m], rk[j][m])
        t += 1
    return by


def _chain_files(d):
    """WBUILD's per-batch chain files if present (the HPC's inputs to TILE), else WCOLLECT's joined one."""
    fs = sorted(d.glob("weefams_*.chain.npz"), key=lambda f: int(f.name.split("_")[1].split(".")[0]))
    return fs or [d / "weefams.chain.npz"]


def tile_rank(a):
    """tile_rank.npz: every weefam with training cores (u) and how many (nc), read file by file."""
    d = Path(a.dir)
    keys, cnts = [], []
    for f in _chain_files(d):
        z = np.load(f)
        k, c = np.unique(z["wee"][(z["train"] == 1) & (z["core_lo"] > 0)].astype(np.int64), return_counts=True)
        keys.append(k)
        cnts.append(c)
    u, inv = np.unique(np.concatenate(keys), return_inverse=True)
    nc = np.bincount(inv, np.concatenate(cnts), len(u)).astype(np.int64)
    np.savez(d / "tile_rank.npz", u=u, nc=nc)
    print(f"tile-rank: {len(u):,} weefams, {nc.sum():,} training cores")


def _rank(d):
    r = np.load(d / "tile_rank.npz")
    u, nc = r["u"], r["nc"]
    order = np.lexsort((u, -nc))  # rank 0: most cores (ties: lower node)
    rank = np.empty(len(u), np.int64)
    rank[order] = np.arange(len(u))
    return u, nc, order, rank


def tile_cover(a):
    """tile_cover_<part>.npz: part `part` of `of` by protein hash modulo (a core is compared only with cores on its own
    protein, so parts are independent). Per weefam, its training cores in the part covered by a core of a larger
    weefam (cov); per (weefam, coverer) the cores covered (key weefam index * U + coverer index, count); and each
    weefam's TILE_HELD lowest-hash held-out members in the part. Memory: the part's rows, plus one file's columns."""
    d = Path(a.dir)
    u, nc, order, rank = _rank(d)
    tr = {k: [] for k in ("wee", "protein", "core_lo", "core_hi")}
    te = {k: [] for k in ("wee", "protein", "lo", "hi", "h")}
    for f in _chain_files(d):
        z = np.load(f)
        h = wf.h53(z["protein"])
        inp = h % np.uint64(a.of) == a.part  # not hash ranges: members are bottom-k by this hash, so skewed low
        m = inp & (z["train"] == 1) & (z["core_lo"] > 0)
        for k in tr:
            tr[k].append(z[k][m])
        m = inp & (z["train"] == 0)
        for k in te:
            te[k].append(h[m] if k == "h" else z[k][m])
        del h, inp, m
    tr = {k: np.concatenate(v) for k, v in tr.items()}
    te = {k: np.concatenate(v) for k, v in te.items()}
    wi = np.searchsorted(u, tr["wee"].astype(np.int64))
    prot, lo, hi = tr["protein"], tr["core_lo"].astype(np.int64), tr["core_hi"].astype(np.int64)
    o = np.lexsort((lo, prot))
    wo = wi[o]
    by = cover_by(prot[o], lo[o], hi[o], rank[wo])
    hit = by < len(u)
    cov = np.bincount(wo, hit, len(u)).astype(np.int64)
    pk, pn = np.unique(wo[hit] * len(u) + order[by[hit]], return_counts=True)
    s = np.lexsort((te["h"], te["wee"]))
    w = te["wee"][s]
    s = s[np.arange(len(s)) - np.searchsorted(w, w) < TILE_HELD]
    np.savez(d / f"tile_cover_{a.part}.npz", cov=cov, pk=pk, pn=pn, **{f"held_{k}": v[s] for k, v in te.items()})
    print(f"tile-cover {a.part}/{a.of}: {len(prot):,} training cores, {hit.sum():,} covered; {len(s):,} held-out "
          f"members kept")


def tile_plan(a):
    """tile_plan.npz: the candidates for dropping (weefams with >= TILE_COVER of their training cores covered by
    larger weefams: more training cores), their most frequent coverers, and the held-out members to check them on.
    From tile_rank.npz and the parts tile_cover_*.npz; with neither, computes them first (one part)."""
    d = Path(a.dir)
    parts = sorted(d.glob("tile_cover_*.npz"), key=lambda f: int(f.stem.split("_")[2]))
    if not parts:
        tile_rank(a)
        tile_cover(argparse.Namespace(dir=a.dir, part=0, of=1))
        parts = [d / "tile_cover_0.npz"]
    u, nc, order, rank = _rank(d)
    zs = [np.load(f) for f in parts]
    cov = sum(z["cov"] for z in zs)
    isc = cov >= TILE_COVER * nc  # candidates (by index into u)
    # coverers: per (candidate, coverer) the cores covered, summed over parts; the TILE_COVERERS most
    pk, inv = np.unique(np.concatenate([z["pk"] for z in zs]), return_inverse=True)
    pn = np.bincount(inv, np.concatenate([z["pn"] for z in zs])).astype(np.int64)
    pw, pc = pk // len(u), pk % len(u)
    k = isc[pw]
    pw, pc, pn = pw[k], pc[k], pn[k]
    s = np.lexsort((-pn, pw))
    pw, pc = pw[s], pc[s]
    nth = np.arange(len(pw)) - np.searchsorted(pw, pw)
    keep = nth < TILE_COVERERS
    covers = np.full((len(u), TILE_COVERERS), -1, np.int64)
    covers[pw[keep], nth[keep]] = u[pc[keep]]
    # held-out members of the candidates and their coverers (scored by the candidates: tile_rev.npz), the TILE_HELD
    # lowest hashes each, over the parts (each kept its own TILE_HELD lowest)
    held = isc.copy()
    held[np.searchsorted(u, covers[isc][covers[isc] >= 0])] = True
    te, hw = None, u[held]
    for z in zs:  # folded part by part, keeping TILE_HELD a weefam: memory ~ TILE_HELD x weefams, not the parts
        nx = {k: z[f"held_{k}"] for k in ("wee", "protein", "lo", "hi", "h")}
        m = np.isin(nx["wee"], hw)
        nx = {k: v[m] for k, v in nx.items()}
        te = nx if te is None else {k: np.concatenate([te[k], nx[k]]) for k in te}
        s = np.lexsort((te["h"], te["wee"]))
        w = te["wee"][s]
        s = s[np.arange(len(s)) - np.searchsorted(w, w) < TILE_HELD]
        te = {k: v[s] for k, v in te.items()}
    s = np.arange(len(te["wee"]))
    cand = np.flatnonzero(isc)
    np.savez_compressed(d / "tile_plan.npz", cand=u[cand], rank=rank[cand], cores=nc[cand], covered=cov[cand],
                        covers=covers[cand], held_wee=te["wee"][s], held_protein=te["protein"][s],
                        held_lo=te["lo"][s], held_hi=te["hi"][s])
    print(f"tile-plan: {len(u):,} weefams, {len(cand):,} candidates (>= {TILE_COVER} of cores covered), "
          f"{held.sum() - len(cand):,} more coverers, {len(s):,} held-out members to check ({len(parts)} parts)")


def tile_frags(a):
    """This shard's held-out members of the plan as WBUILD's read fragments: frags_<shard>.pkl [(wee, fragment)]."""
    d = Path(a.dir)
    sh = json.load(open(d / "proteins.json"))["shards"][a.shard]
    p = np.load(d / "tile_plan.npz")
    i = p["held_protein"] - sh["offset"]
    m = (i >= 0) & (i < sh["n"])
    need = dict.fromkeys(i[m].tolist())
    for k, ln in enumerate(open(d / sh["path"])):
        if k % 2 and k // 2 in need:
            need[k // 2] = ln.rstrip("\n")
    pad = st.W // 2
    reg = []
    for x, lo, hi in zip(i[m].tolist(), p["held_lo"][m].tolist(), p["held_hi"][m].tolist()):
        a0 = max(lo - pad, 1)
        reg.append((need[x][a0 - 1:hi + pad], lo - a0 + 1, hi - a0 + 1))
    fr = wf.read_fragments(reg)
    pickle.dump([(w, f[0]) for w, f in zip(p["held_wee"][m].tolist(), fr)], open(d / f"frags_{a.shard}.pkl", "wb"))
    print(f"tile-frags s{a.shard}: {len(fr):,} fragments")


T_G = {}  # shared with forked tile workers


def hmm_offsets(path):
    """name -> (start, end) bytes of each model in a text HMM file, in file order."""
    starts, names, pos = [], [], 0
    with open(path, "rb") as f:
        for ln in f:
            if ln.startswith(b"HMMER3"):
                starts.append(pos)
            elif ln.startswith(b"NAME"):
                names.append(ln.split()[1].decode())
            pos += len(ln)
    return dict(zip(names, zip(starts, starts[1:] + [pos])))


def _tile_check(job):
    """Hits (at each model's cut) of a weefam's fragments: row 0 by itself, then by each of the others (TILE: a
    candidate's by its coverers; tile_rev.npz: a coverer's by the candidates it covers)."""
    x, covers, frs = job
    G = T_G
    reg = [(s, 1, len(s)) for s in frs]
    out = []
    with open(G["hmm"], "rb") as f:
        for w in [x] + covers:
            b0, b1 = G["off"][f"{G['prefix']}{w}"]
            f.seek(b0)
            with pyhmmer.plan7.HMMFile(io.BytesIO(f.read(b1 - b0))) as hf:
                out.append(wf.region_scores(hf.read(), reg) >= G["cut"][w])
    return x, np.array(out)


def tile(a):
    """Check each candidate: its held-out fragments scored by itself and its coverers, each at its own cut. In rank
    order (larger first, so a coverer's fate is known), a candidate is dropped if its kept coverers miss < a.miss of
    its fragments (found by it and by none of them). Writes weefams.tiled.hmm (the kept weefams), tile.tsv (every
    candidate) and tile_hits.npz (the hits); given tile_hits.npz it only decides again, e.g. at another --miss.
    Also tile_rev.npz, the other direction, for the record (docs/weefams-hierarchy.md, H2): each coverer's held-out
    fragments by itself (row 0) and by each candidate it covers (rows 1.., ids in `who`)."""
    d = Path(a.dir)
    p = dict(np.load(d / "tile_plan.npz"))
    frs = defaultdict(list)
    for f in sorted(d.glob("frags_*.pkl")):
        for w, s in pickle.load(open(f, "rb")):
            frs[w].append(s)
    cut = {int(r["node"]): float(r["cut"]) for r in csv_rows(d / "weefams.tsv") if r["accepted"] == "True"}
    T_G.update(off=hmm_offsets(d / "weefams.hmm"), hmm=str(d / "weefams.hmm"), prefix=a.prefix, cut=cut)
    covers = {int(x): [int(c) for c in cs if c >= 0] for x, cs in zip(p["cand"], p["covers"])}
    jobs = [(x, covers[x], frs[x]) for x in covers if frs[x] and covers[x]]
    hp = d / "tile_hits.npz"
    if hp.exists():  # rows: the candidate, then its coverers; columns: its held-out fragments
        z = np.load(hp)
        cuts = np.cumsum(z["rows"] * z["cols"])[:-1]
        hits = {int(x): b.reshape(r, c)
                for x, r, c, b in zip(z["cand"], z["rows"], z["cols"], np.split(z["bits"], cuts))}
    else:
        with ProcessPoolExecutor(PROCS, mp_context=mp.get_context("fork")) as pool:
            hits = dict(pool.map(_tile_check, jobs, chunksize=8))
        hv = list(hits.values())
        np.savez_compressed(hp, cand=np.array(list(hits), np.int64), rows=np.array([h.shape[0] for h in hv], np.int64),
                            cols=np.array([h.shape[1] for h in hv], np.int64),
                            bits=np.concatenate([h.ravel() for h in hv]) if hv else np.zeros(0, bool))
    rp = d / "tile_rev.npz"
    if not rp.exists():
        by_c = defaultdict(list)
        for x, cs in covers.items():
            for c in cs:
                by_c[c].append(x)
        rjobs = [(c, xs, frs[c]) for c, xs in by_c.items() if frs[c]]
        with ProcessPoolExecutor(PROCS, mp_context=mp.get_context("fork")) as pool:
            rev = list(pool.map(_tile_check, rjobs, chunksize=8))
        np.savez_compressed(rp, cov=np.array([c for c, _ in rev], np.int64),
                            rows=np.array([h.shape[0] for _, h in rev], np.int64),
                            cols=np.array([h.shape[1] for _, h in rev], np.int64),
                            who=np.array([x for _, xs, _ in rjobs for x in xs], np.int64),
                            bits=np.concatenate([h.ravel() for _, h in rev]) if rev else np.zeros(0, bool))
        print(f"tile: {len(rjobs):,} coverers' fragments scored by the candidates they cover")
    dropped, rows = set(), []
    for x in p["cand"][np.argsort(p["rank"])].tolist():
        if x not in hits:  # no held-out fragments: kept
            rows.append((x, 0, 0, "", "", "", False))
            continue
        h = hits[x]
        kept = [i + 1 for i, c in enumerate(covers[x]) if c not in dropped]
        anyc = h[kept].any(0) if kept else np.zeros(h.shape[1], bool)
        miss = float((h[0] & ~anyc).mean())
        if miss < a.miss:
            dropped.add(x)
        rows.append((x, h.shape[1], len(kept), f"{h[0].mean():.3f}", f"{anyc.mean():.3f}", f"{miss:.3f}", x in dropped))
    with open(d / "tile.tsv", "w") as g:
        g.write("node\theld\tcoverers_kept\town\tcoverers\tmissed\tdropped\n")
        g.writelines("\t".join(map(str, r)) + "\n" for r in rows)
    off = T_G["off"]
    with open(d / "weefams.hmm", "rb") as f, open(d / "weefams.tiled.hmm", "wb") as g:
        for name, (b0, b1) in off.items():
            if int(name[len(a.prefix):]) not in dropped:
                f.seek(b0)
                g.write(f.read(b1 - b0))
    print(f"tile: {len(off):,} weefams, {len(p['cand']):,} candidates, {len(jobs):,} checked, {len(dropped):,} "
          f"dropped, {len(off) - len(dropped):,} kept")


def weefams_local(a):
    """The weefam workflow (nextflow/weefams.nf) sequentially, for testing."""
    d = Path(a.dir)
    me = [sys.executable, __file__]

    env = dict(os.environ, SEG_FRAC=str(a.frac))

    def run(*args):
        subprocess.run(me + [str(x) for x in args], check=True, env=env)
    run("shard-proteins", "--proteins", a.proteins, "--shards", a.shards, "--out", d)
    run("split-profiles", "--hmms", a.profiles, "--chunks", a.chunks, "--round", 0, "--out", d)
    for c in range(a.chunks):
        run("prep-chunk", "--chunk", d / f"chunk_0_{c}.hmm", "--mode", a.mode, *([] if a.viterbi else ["--no-viterbi"]), "--out", d)
        for s in range(a.shards):
            run("search", "--shard", s, "--chunk", c, "--round", 0, "--dir", d)
    run("vtree", "--dir", d)
    for s in range(a.shards):
        run("wextract", "--shard", s, "--of", a.batches, "--dir", d)
    for b in range(a.batches):
        run("wbuild", "--batch", b, "--of", a.batches, "--dir", d)
    run("wcollect", "--dir", d)
    run("tile-plan", "--dir", d)
    for s in range(a.shards):
        run("tile-frags", "--shard", s, "--dir", d)
    run("tile", "--dir", d)


def local(a):
    """Run every stage in order (what main.nf does), sequentially, for testing."""
    d = Path(a.dir)
    me = [sys.executable, __file__]

    def run(*args):
        subprocess.run(me + [str(x) for x in args], check=True)
    run("shard-proteins", "--proteins", sp.PROTEINS, "--shards", a.shards, "--out", d)
    hmm_in = [sp.PROFILES]
    for r in range(a.rounds + 1):
        prev = ["--prev", d / f"profiles_{r - 1}.json"] if r else []
        run("split-profiles", "--hmms", *hmm_in, "--chunks", a.chunks, "--round", r, *prev, "--out", d)
        for c in range(a.chunks):
            run("prep-chunk", "--chunk", d / f"chunk_{r}_{c}.hmm", "--out", d)
            for s in range(a.shards):
                run("search", "--shard", s, "--chunk", c, "--round", r, "--dir", d)
        if r == a.rounds:
            run("reconcile", "--round", r, "--dir", d, "--final")
            break
        run("reconcile", "--round", r, "--dir", d)
        for s in range(a.shards):
            run("extract", "--shard", s, "--round", r, "--dir", d)
        for b in range(a.batches):
            run("build", "--batch", b, "--of", a.batches, "--round", r, "--dir", d)
        hmm_in = [d / f"nodes_{r}_{b}.hmm" for b in range(a.batches)]

# Initial profiles from clusters (the 1 M test's recipe, costs.py build), and the ladder's exclusion of covered proteins.
# Proteins are MGnify's, named MGYP + digits: an excluded set is a bitmap over those numbers (a byte per 8, so about
# 1.3 GB if they reach 10^10), so a round can drop every protein earlier rounds covered.

def mgyp(name):
    """MGYP000010576102 -> 10576102: the protein's number, for the exclusion bitmap."""
    if not name.startswith("MGYP") or not name[4:].isdigit():
        raise ValueError(f"{name!r}: exclusion needs MGnify protein names (MGYP + digits)")
    return int(name[4:])


def load_exclude(path):
    return None if not path or Path(path).name == "NO_FILE" else np.load(path)["bitmap"]


def excluded(bitmap, ids):
    """Which of ids (int array) are set in bitmap."""
    ids = np.asarray(ids, np.int64)
    if bitmap is None:
        return np.zeros(len(ids), bool)
    byte = ids >> 3
    inside = byte < len(bitmap)
    out = np.zeros(len(ids), bool)
    out[inside] = (bitmap[byte[inside]] >> (ids[inside] & 7)) & 1 == 1
    return out


def name_hash(name):
    import hashlib
    return int.from_bytes(hashlib.blake2b(name.encode(), digest_size=8).digest(), "little")


def profile_clusters(a):
    """One pass over a cluster table (representative, member: MMseqs2 createtsv's two columns, a cluster's rows
    together; plain or gzip). A cluster of >= a.min_members members outside a.exclude becomes an initial profile,
    from its a.max_members members of lowest name hash. Writes pclusters.tsv and pmembers.npy (member number, cluster
    index, first residue and length of its piece; sorted by number).
    A member named <protein>_<start> is a piece: residues start (0-based) to start + a.piece of the protein, as
    explore/piece_cluster.py cuts them. Its protein's number, hash and exclusion stand for it (length 0: whole)."""
    import gzip
    from array import array
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bitmap = load_exclude(a.exclude)
    # a.sample: only members shard-proteins keeps (in_sample's hash, the same as name_hash), so that a trial's
    # cluster sizes are its own. ids and ks as 8-byte arrays: hundreds of millions of members as Python ints is 30+ GB
    below = None if getattr(a, "sample", None) is None else a.sample * 2.0 ** 64
    rows, ids, ks, los, ns, seen = [], array("q"), array("q"), array("q"), array("q"), set()
    n_clusters = n_proteins = 0

    def done(rep, members):
        nonlocal n_clusters, n_proteins
        n_clusters += 1
        n_proteins += len(members)
        if len(members) < a.min_members:  # a cluster this small can't pass whatever is excluded
            return
        if rep in seen:
            sys.exit(f"{a.clusters}: {rep}'s rows are not together; sort it by its first column")
        seen.add(rep)
        hm = [(name_hash(m.split("_", 1)[0]), m) for m in members]
        if below is not None:
            hm = [x for x in hm if x[0] < below]
            if len(hm) < a.min_members:
                return
        num = np.array([mgyp(m.split("_", 1)[0]) for _, m in hm], np.int64)
        left = [x for x, e in zip(hm, excluded(bitmap, num)) if not e]
        if len(left) < a.min_members:
            return
        pick = sorted(left)[:a.max_members]
        k = len(rows)
        rows.append((k, rep, len(members), len(left), len(pick)))
        for _, m in pick:
            prot, _, start = m.partition("_")
            ids.append(mgyp(prot)), los.append(int(start or 0)), ns.append(a.piece if start else 0)
        ks.extend([k] * len(pick))

    rep, members = None, []
    with (gzip.open(a.clusters, "rt") if a.clusters.endswith(".gz") else open(a.clusters)) as f:
        for ln in f:
            r, m = ln.split(None, 2)[:2]
            if r != rep:
                if rep is not None:
                    done(rep, members)
                rep, members = r, []
            members.append(m)
    if rep is not None:
        done(rep, members)
    ids, ks = np.frombuffer(ids, np.int64), np.frombuffer(ks, np.int64)
    order = np.argsort(ids, kind="stable")
    pm = np.empty(len(ids), [("id", np.int64), ("k", np.int64), ("lo", np.int64), ("n", np.int64)])
    pm["id"], pm["k"] = ids[order], ks[order]
    pm["lo"], pm["n"] = np.frombuffer(los, np.int64)[order], np.frombuffer(ns, np.int64)[order]
    np.save(out / "pmembers.npy", pm)
    with open(out / "pclusters.tsv", "w") as g:
        g.write("k\trep\tmembers\tremaining\tused\n")
        g.writelines("\t".join(map(str, r)) + "\n" for r in rows)
    print(f"{n_clusters:,} clusters of {n_proteins:,} proteins; {len(rows):,} with >= {a.min_members} members left, "
          f"{len(ids):,} members to build from")


def profile_extract(a):
    """This shard's sequences of the chosen members, by build batch (cluster index mod a.of); a piece cut from its
    protein (a protein may have several, in one cluster or several)."""
    d = Path(a.dir)
    sh = json.load(open(d / "proteins.json"))["shards"][a.shard]
    pm = np.load(d / "pmembers.npy", mmap_mode="r")  # ~32 B a member: GBs at full scale, read by every shard's task
    ids = pm["id"]
    per = [[] for _ in range(a.of)]
    for name, seq in read_fasta(d / sh["path"]):
        name = name[1:].split(None, 1)[0]
        i, j = np.searchsorted(ids, mgyp(name), "left"), np.searchsorted(ids, mgyp(name), "right")
        for k, lo, n in pm[["k", "lo", "n"]][i:j].tolist():
            per[k % a.of].append((k, f"{name}_{lo}" if n else name, seq[lo:lo + n] if n else seq))
    for b, rows in enumerate(per):
        pickle.dump(rows, open(d / f"pmem_{a.shard}_{b}.pkl", "wb"))
    print(f"profile-extract s{a.shard}: {sum(map(len, per)):,} members")


def _profile(job):
    rep, seqs = job
    hmm = build_model(seqs)
    hmm.name = rep.encode()
    return hmm


def profile_build(a):
    """This batch's initial profiles: FAMSA and hmmbuild --fast (symfrac 0.5) on each cluster's members, as costs.py
    build. A cluster with fewer than a.min_members members found in the proteins (a --sample run) is left out."""
    d = Path(a.dir)
    reps = {int(r["k"]): r["rep"] for r in csv_rows(d / "pclusters.tsv")}
    by = defaultdict(list)
    for f in sorted(d.glob(f"pmem_*_{a.batch}.pkl")):
        for k, name, seq in pickle.load(open(f, "rb")):
            by[k].append((name, seq))
    jobs = [(a.prefix + reps[k], [s for _, s in sorted(v)]) for k, v in sorted(by.items()) if len(v) >= a.min_members]
    n = len(jobs)
    # compositionally biased clusters, before the search (WBUILD's rule for provisionals): their hits are composition,
    # the Viterbi call takes most of them without null2, and WBUILD rejects them only after SEARCH, VTREE and the builds
    jobs = [j for j in jobs if not wf.lowc(j[1])]
    with ProcessPoolExecutor(PROCS, mp_context=mp.get_context("fork")) as pool:
        hmms = list(pool.map(_profile, jobs))
    with open(d / f"profiles_b{a.batch}.hmm", "wb") as f:
        for h in hmms:
            h.write(f)
    print(f"profile-build b{a.batch}: {len(hmms):,} profiles ({len(by) - n:,} clusters short of members, "
          f"{n - len(jobs):,} compositionally biased)")


def csv_rows(path):
    import csv
    return list(csv.DictReader(open(path), delimiter="\t"))


def merge_intervals(s, e):
    """Disjoint [s, e) intervals with the same union as the intervals [s, e); touching ones are kept apart."""
    if not len(s):
        return s, e
    o = np.argsort(s, kind="stable")
    s, e = s[o], np.maximum.accumulate(e[o])
    i = np.flatnonzero(np.r_[True, s[1:] >= e[:-1]])  # touching stays apart: never across a protein boundary
    return s[i], e[np.r_[i[1:] - 1, len(s) - 1]]


def covered(a):
    """This shard's proteins whose residues this round's occurrences cover by >= a.cover: the next rung leaves them out.
    With a.windows (WCOLLECT's weefams.chain.npz), only the occurrences of windows inside accepted weefams count.
    One occurrence file at a time, merged to disjoint intervals over the shard's concatenated residues, so memory is
    about 50 bytes per occurrence of one file plus the shard's merged intervals."""
    d = Path(a.dir)
    sh = json.load(open(d / "proteins.json"))["shards"][a.shard]
    names, lens = [], []
    for name, seq in read_fasta(d / sh["path"]):
        names.append(name[1:].split(None, 1)[0])
        lens.append(len(seq))
    base = np.r_[0, np.cumsum(lens, dtype=np.int64)]
    acc = np.unique(np.load(a.windows)["window"]) if a.windows else None
    ss, es = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)]
    for f in sorted(d.glob(f"occ_*_{a.shard}.npz")):
        z = dict(np.load(f))
        if acc is not None:
            k = np.isin(z["window"], acc)
            z = {c: v[k] for c, v in z.items()}
        b = base[z["protein"] - sh["offset"]]
        s, e = merge_intervals(b + z["lo"] - 1, b + z["hi"])  # residues lo..hi, 1-based
        ss.append(s), es.append(e)
    s, e = merge_intervals(np.concatenate(ss), np.concatenate(es))
    cov = np.bincount(np.searchsorted(base, s, "right") - 1, weights=e - s, minlength=len(lens))
    keep = cov >= a.cover * np.array(lens)
    ids = np.array([mgyp(n) for n, k in zip(names, keep) if k], np.int64)
    np.save(d / f"covered_{a.shard}.npy", ids)
    print(f"covered s{a.shard}: {len(ids):,} of {len(names):,} proteins at >= {a.cover:.0%} of their residues")


def exclude(a):
    """The next rung's exclusion: a.prev's bitmap with every covered_*.npy set."""
    ids = np.concatenate([np.load(f) for f in a.covered]) if a.covered else np.zeros(0, np.int64)
    bitmap = load_exclude(a.prev)  # one bitmap in memory (1.3 GB at 10^10), extended only when an id is past its end
    size = int(ids.max() >> 3) + 1 if len(ids) else 0
    if bitmap is None or len(bitmap) < size:
        grown = np.zeros(max(size, 0 if bitmap is None else len(bitmap)), np.uint8)
        if bitmap is not None:
            grown[:len(bitmap)] = bitmap
        bitmap = grown
    np.bitwise_or.at(bitmap, ids >> 3, (1 << (ids & 7)).astype(np.uint8))
    dest = Path(a.out) / "exclude.npz"
    dest.unlink(missing_ok=True)  # it may be the staged a.prev, a symlink to the last rung's: never write through it
    np.savez_compressed(dest, bitmap=bitmap)  # mostly zeros
    n = int(np.bitwise_count(bitmap).sum(dtype=np.int64))  # not unpackbits: eight times the bitmap
    print(f"exclude: {len(ids):,} proteins covered this round, {n:,} excluded in all")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("shard-proteins")
    p.add_argument("--proteins", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--shards", type=int, help="this many equal shards")
    g.add_argument("--per", type=int, help="shards of this many proteins (one pass)")
    p.add_argument("--sample", type=float, help="keep this fraction of proteins, by a hash of the name")
    p.add_argument("--exclude", help="leave out the proteins set in this bitmap (the stage exclude's output)")
    p.add_argument("--part", type=int, help="this input's number among several, each sharded in its own task")
    p.add_argument("--out", required=True)
    p = sub.add_parser("shard-index")
    p.add_argument("--parts", nargs="+", required=True, help="every part_<f>.json")
    p.add_argument("--sample", type=float)
    p.add_argument("--out", required=True)
    p = sub.add_parser("profile-clusters")
    p.add_argument("--clusters", required=True, help="representative, member: two columns, a cluster's rows together")
    p.add_argument("--min-members", type=int, required=True)
    p.add_argument("--max-members", type=int, default=500)
    p.add_argument("--piece", type=int, default=100, help="length of a piece member (<protein>_<start>)")
    p.add_argument("--sample", type=float, help="count only members shard-proteins --sample keeps")
    p.add_argument("--exclude")
    p.add_argument("--out", required=True)
    p = sub.add_parser("profile-extract")
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--of", type=int, required=True, help="profile build batches")
    p.add_argument("--dir", required=True)
    p = sub.add_parser("profile-build")
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--min-members", type=int, required=True)
    p.add_argument("--prefix", default="", help="before each representative's name, as the profile's NAME")
    p.add_argument("--dir", required=True)
    p = sub.add_parser("covered")
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--cover", type=float, required=True, help="share of a protein's residues under occurrences")
    p.add_argument("--dir", required=True)
    p.add_argument("--windows", help="weefams.chain.npz: count only the windows of its (accepted) weefams")
    p = sub.add_parser("exclude")
    p.add_argument("--covered", nargs="*", default=[])
    p.add_argument("--prev")
    p.add_argument("--out", required=True)
    p = sub.add_parser("split-profiles")
    p.add_argument("--hmms", nargs="+", required=True)
    p.add_argument("--chunks", type=int, required=True)
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--prev")
    p.add_argument("--out", required=True)
    p = sub.add_parser("prep-chunk")
    p.add_argument("--chunk", required=True)
    p.add_argument("--mode", choices=sorted(sp.MODES), default="r99", help="kfpfam's recall mode")
    p.add_argument("--no-viterbi", dest="viterbi", action="store_false", help="HMMER on every candidate")
    p.add_argument("--out", required=True)
    for name in ("search", "extract"):
        p = sub.add_parser(name)
        p.add_argument("--shard", type=int, required=True)
        if name == "search":
            p.add_argument("--chunk", type=int, required=True)
        p.add_argument("--round", type=int, required=True)
        p.add_argument("--dir", required=True)
    p = sub.add_parser("reconcile")
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--dir", required=True)
    p.add_argument("--final", action="store_true")
    p = sub.add_parser("build")
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--of", type=int, required=True)
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--dir", required=True)
    p = sub.add_parser("local")
    p.add_argument("--dir", default=str(ROOT / "data" / "stages"))
    p.add_argument("--shards", type=int, default=4)
    p.add_argument("--chunks", type=int, default=2)
    p.add_argument("--batches", type=int, default=2)
    p.add_argument("--rounds", type=int, default=2)
    p = sub.add_parser("vtree")
    p.add_argument("--dir", required=True)
    p.add_argument("--hcut", type=float, default=wf.HCUT)
    p.add_argument("--vov", type=float, default=0.75, help="vertical edge: windows of different profiles overlapping >= vov of the shorter")
    p.add_argument("--tree-k", type=int, default=TREE_K, help="bottom-k proteins per window in the tree (0: all)")
    p = sub.add_parser("wextract")
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--of", type=int, required=True, help="build batches")
    p.add_argument("--dir", required=True)
    p = sub.add_parser("wbuild")
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--of", type=int, required=True)
    p.add_argument("--dir", required=True)
    p.add_argument("--z", type=float, default=wf.Z_CUT)
    p.add_argument("--prefix", default="wee", help="a weefam is named this and its node: one per rung of a ladder")
    p = sub.add_parser("wcollect")
    p.add_argument("--dir", required=True)
    p = sub.add_parser("tile-rank")
    p.add_argument("--dir", required=True)
    p = sub.add_parser("tile-cover")
    p.add_argument("--part", type=int, required=True)
    p.add_argument("--of", type=int, required=True)
    p.add_argument("--dir", required=True)
    p = sub.add_parser("tile-plan")
    p.add_argument("--dir", required=True)
    p = sub.add_parser("tile-frags")
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--dir", required=True)
    p = sub.add_parser("tile")
    p.add_argument("--dir", required=True)
    p.add_argument("--miss", type=float, default=TILE_MISS, help="drop a candidate if its coverers miss < this share")
    p.add_argument("--prefix", default="wee", help="the weefams' name prefix (wbuild --prefix)")
    p = sub.add_parser("weefams-local")
    p.add_argument("--dir", default=str(ROOT / "data" / "weefams"))
    p.add_argument("--frac", type=float, default=1.0, help="SEG_FRAC: protein sample of the vertical tree")
    p.add_argument("--proteins", default=str(sp.PROTEINS))
    p.add_argument("--profiles", default=str(sp.PROFILES), help="the initial profiles (HMMER text)")
    p.add_argument("--mode", choices=sorted(sp.MODES), default="r99")
    p.add_argument("--no-viterbi", dest="viterbi", action="store_false", help="HMMER on every candidate")
    p.add_argument("--shards", type=int, default=4)
    p.add_argument("--chunks", type=int, default=2)
    p.add_argument("--batches", type=int, default=2)
    a = ap.parse_args()
    {"vtree": vtree, "wextract": wextract, "wbuild": wbuild, "wcollect": wcollect, "weefams-local": weefams_local,
     "tile-rank": tile_rank, "tile-cover": tile_cover, "tile-plan": tile_plan, "tile-frags": tile_frags, "tile": tile,
     "shard-proteins": shard_proteins, "shard-index": shard_index, "split-profiles": split_profiles, "prep-chunk": prep_chunk, "search": search,
     "reconcile": reconcile, "extract": extract, "build": build, "local": local,
     "profile-clusters": profile_clusters, "profile-extract": profile_extract, "profile-build": profile_build,
     "covered": covered, "exclude": exclude}[a.cmd](a)


if __name__ == "__main__":
    main()
