"""Phase 4: what would a full-scale segment-tree run cost? Measured on a local run.

Usage: uv run python phase4/costs.py build      # profiles from 30% clusters >= 25 members
       uv run python phase4/costs.py search     # hmmsearch + window occurrences
       uv run python phase4/costs.py join       # segjoin (Rust) at several sample rates
       uv run python phase4/costs.py estimate --proteins N --clustered-proteins C --profiles P

Setup (data/scale/): the first 1 M MGnify90 representatives of the phase-0 sample, clustered by
MMseqs2 easy-cluster at 30% identity (80% coverage), the user's AAI-30% clusters in miniature.
Every cluster with >= 25 members becomes an initial profile (members
capped at MAX_MEMBERS, FAMSA, hmmbuild --fast symfrac 0.5). Profiles are searched against the
1 M proteins (domain E <= 1e-3, Z = 1 M); every significant hit gives window occurrences (40
columns, step 20, as segtree.py). segjoin then builds the tree.

estimate: scales each stage by the quantity that drives it.
- build: per profile, by members;
- search: per profile column x database residue (the MSV filter dominates);
- occurrences: hits = k x clustered proteins, where k = hits / members of clusters >= 25 measured
  here; windows per hit measured;
- join: pair work per occurrence at the same windows-per-protein distribution;
- linkage: per edge; edges per window measured.
"""

import argparse
import multiprocessing as mp
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyhmmer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phase4"))
sys.path.insert(0, str(ROOT / "segjoin"))
import segtree as st  # noqa: E402
from boundaries import ALPH, build_model  # noqa: E402

D = ROOT / "data" / "scale"
FAA, CL = D / "sub1m.faa", D / "cl" / "c30_cluster.tsv"
MIN_MEMBERS, MAX_MEMBERS, E, CPUS = 25, 500, 1e-3, 6


def nm(x):
    return x.decode() if isinstance(x, bytes) else x


def read_fasta(path, wanted=None):
    out, name, buf = {}, None, []
    for ln in open(path):
        if ln.startswith(">"):
            if name is not None and (wanted is None or name in wanted):
                out[name] = "".join(buf)
            name, buf = ln[1:].split()[0], []
        else:
            buf.append(ln.strip())
    if name is not None and (wanted is None or name in wanted):
        out[name] = "".join(buf)
    return out


def _build(job):
    rep, seqs = job
    t0 = time.time()
    hmm = build_model(seqs)
    hmm.name = rep
    return hmm, len(seqs), time.time() - t0


def build(_):
    members = defaultdict(list)
    for ln in open(CL):
        rep, m = ln.split()
        members[rep].append(m)
    sizes = np.array([len(v) for v in members.values()])
    big = {r: v for r, v in members.items() if len(v) >= MIN_MEMBERS}
    seqs = read_fasta(FAA)
    rng = np.random.default_rng(0)
    jobs = []
    for r, v in sorted(big.items()):
        pick = v if len(v) <= MAX_MEMBERS else list(rng.choice(v, MAX_MEMBERS, replace=False))
        jobs.append((r, [seqs[m] for m in pick]))
    t0 = time.time()
    with mp.get_context("fork").Pool(CPUS) as pool:
        res = pool.map(_build, jobs, chunksize=4)
    wall = time.time() - t0
    with open(D / "profiles.hmm", "wb") as f:
        for h, _, _ in res:
            h.write(f)
    info = {"n_proteins": len(seqs), "residues": sum(map(len, seqs.values())),
            "n_clusters": len(members), "n_profiles": len(big),
            "clustered": int(sizes[sizes >= MIN_MEMBERS].sum()),
            "members": {nm(h.name): len(big[nm(h.name)]) for h, _, _ in res},
            "M": [h.M for h, _, _ in res], "t_build": [t for *_, t in res],
            "n_used": [n for _, n, _ in res], "build_wall": wall}
    pickle.dump(info, open(D / "info.pkl", "wb"))
    print(f"{len(seqs):,} proteins, {len(members):,} clusters; {len(big):,} with >= {MIN_MEMBERS} members "
          f"holding {info['clustered']:,} proteins ({info['clustered'] / len(seqs):.1%})")
    print(f"built in {wall:.0f}s wall on {CPUS} processes; per profile median {np.median(info['t_build']):.2f}s "
          f"(CPU), M median {np.median(info['M']):.0f}")


def search(_):
    info = pickle.load(open(D / "info.pkl", "rb"))
    with pyhmmer.plan7.HMMFile(D / "profiles.hmm") as f:
        hmms = list(f)
    with pyhmmer.easel.SequenceFile(FAA, digital=True, alphabet=ALPH) as f:
        block = f.read_block()
    pid = {nm(s.name): i for i, s in enumerate(block)}
    z = len(block)
    segs, occ, hits_per = [], [], {}
    t_search = t_occ = 0.0
    t0 = time.time()
    for hmm, th in zip(hmms, pyhmmer.hmmsearch(hmms, block, cpus=CPUS, E=E, domE=E, Z=z, domZ=z)):
        t1 = time.time()
        t_search += t1 - t0
        win = st.windows(hmm.M)
        base = len(segs)
        segs += [(nm(hmm.name), a, b) for a, b in win]
        n = 0
        for h in th:
            d = h.best_domain
            if d.i_evalue > E:
                continue
            n += 1
            if not win:
                continue
            r = st.residue_at_columns(d, hmm.M)
            a = d.alignment
            js = [j for j, (lo, hi) in enumerate(win)
                  if min(hi, a.hmm_to) - max(lo, a.hmm_from) + 1 >= st.COVER * st.W and (r[lo:hi + 1] > 0).any()]
            if js:
                occ.append(np.array([(base + j, pid[nm(h.name)]) for j in js], np.int32))
        hits_per[nm(hmm.name)] = n
        t0 = time.time()
        t_occ += t0 - t1
    occ = np.concatenate(occ)
    out = {"segs": segs, "occ": occ, "hits": hits_per, "t_search": t_search, "t_occ": t_occ,
           "db_residues": info["residues"], "cols": sum(h.M for h in hmms)}
    pickle.dump(out, open(D / "occ.pkl", "wb"))
    mem = np.array([info["members"][k] for k in hits_per])
    hit = np.array(list(hits_per.values()))
    print(f"{len(hmms):,} profiles x {z:,} proteins: search {t_search:.0f}s wall on {CPUS} threads "
          f"({t_search * CPUS / (out['cols'] * info['residues']) * 1e12:.2f} CPU-s per 10^12 cells); "
          f"occurrence extraction {t_occ:.0f}s (Python, 1 thread)")
    print(f"hits per profile median {np.median(hit):.0f}; hits / members k = {hit.sum() / mem.sum():.2f} "
          f"(median per profile {np.median(hit / mem):.2f}); {len(segs):,} windows, {len(occ):,} occurrences "
          f"({len(occ) / hit.sum():.1f} per hit)")


def join(_):
    import segjoin  # noqa: PLC0415

    d = pickle.load(open(D / "occ.pkl", "rb"))
    occ, n = d["occ"], len(d["segs"])
    npp = np.bincount(occ[:, 1])
    npp = npp[npp > 0]
    print(f"{n:,} windows, {len(occ):,} occurrences on {len(npp):,} proteins; windows per protein median "
          f"{np.median(npp):.0f}, p99 {np.percentile(npp, 99):.0f}, max {npp.max():,}; "
          f"sum n_p^2 / 2 = {int((npp.astype(np.int64) ** 2).sum() // 2):,}")
    res = {}
    for frac in (1.0, 0.2, 0.05):
        t0 = time.time()
        _, s = segjoin.tree(occ[:, 0], occ[:, 1], n, frac=frac, floor=0.05)
        res[frac] = dict(s, t=time.time() - t0)
        print(f"frac {frac}: {res[frac]['t']:.1f}s {s}", flush=True)
    d["join"] = res
    pickle.dump(d, open(D / "occ.pkl", "wb"))


def estimate(a):
    info = pickle.load(open(D / "info.pkl", "rb"))
    d = pickle.load(open(D / "occ.pkl", "rb"))
    hit = np.array(list(d["hits"].values()))
    mem = np.array([info["members"][k] for k in d["hits"]])
    k = hit.sum() / mem.sum()
    n_win, n_occ = len(d["segs"]), len(d["occ"])
    mean_M = np.mean(info["M"])
    res_per_prot = info["residues"] / info["n_proteins"]
    # rates measured here
    cpu_build = np.sum(info["t_build"]) / len(info["t_build"])
    cpu_search = d["t_search"] * CPUS / (d["cols"] * info["residues"])  # CPU-s per profile column x residue
    t_occ_hit = d["t_occ"] / hit.sum()
    occ_per_hit = n_occ / hit.sum()
    win_per_prof = n_win / len(hit)
    print(f"measured: {len(hit):,} profiles, k = {k:.2f} hits per member, {occ_per_hit:.1f} occurrences per hit, "
          f"{win_per_prof:.1f} windows per profile, mean M {mean_M:.0f}, {res_per_prot:.0f} residues per protein")
    P, C, N = a.proteins, a.clustered_proteins, a.profiles
    hits = k * C
    occs = hits * occ_per_hit
    wins = N * win_per_prof
    # search split into a scan per profile-protein pair and a cost per hit (hmmsearch on exactly the
    # hits, prefilter.py oracle: ~1 ms each); the kfpfam pre-filter replaces the scan by its join
    import json  # noqa: PLC0415
    hit_ms = 39.0 / 40145  # oracle: 39 CPU-s for 40,145 hits (50 k proteins)
    pairs_local = len(hit) * info["n_proteins"]
    scan = (d["t_search"] * CPUS - hit_ms * hit.sum()) / pairs_local
    fj = json.load(open(D / "filter_k4T7b20g16.5.json"))
    join_pair = fj["join_cpu"] / pairs_local
    rand = 1.2e-5  # decoy candidates per pair at gapped >= 35 (reversed proteins), hand-off near full-scale E
    print(f"per profile-protein pair: hmmsearch scan {scan * 1e9:.0f} ns, kfpfam join (k4 T7 bar 20) "
          f"{join_pair * 1e9:.0f} ns; {hit_ms * 1e3:.2f} ms per hit or candidate")
    rows = [("build profiles", N * cpu_build, "per profile"),
            ("search (hmmsearch)", N * P * scan + hits * hit_ms, "scan per pair + per hit"),
            ("search (kfpfam + HMMER)", N * P * (join_pair + rand * hit_ms) + hits * hit_ms,
             "join per pair + HMMER on candidates (recall .993 hits, .995 occurrences)"),
            ("occurrence extraction", hits * t_occ_hit, "per hit (Python here; Rust ~50x less)")]
    for frac, s in sorted(d["join"].items()):
        per_occ_work = s["work"] / max(s["kept"], 1)
        kept = occs * (s["kept"] / n_occ)
        work = kept * per_occ_work
        edges = wins * s["edges"] / n_win
        # ponytail: join + linkage wall time scaled linearly by pair work (the join dominates here;
        # the serial linkage scales with edges); measured on 12 threads, reported as wall x 12
        t = s["t"] * (work / max(s["work"], 1))
        rows.append((f"join + tree, sample {frac:g}", t * 12,
                     f"{work:.2g} pair keys, {edges:.2g} edges ({edges * 80 / 2**30:.0f} GB for linkage), "
                     f"{kept * 8 / 2**30:.0f} GB occurrences"))
    print(f"\nfull scale: {P:.3g} proteins, {C:.3g} in clusters >= {MIN_MEMBERS}, {N:.3g} profiles "
          f"-> {hits:.3g} hits, {occs:.3g} occurrences, {wins:.3g} windows")
    print(f"{'stage':28} {'CPU-hours':>12}  driver")
    for name, cpu_s, note in rows:
        print(f"{name:28} {cpu_s / 3600:12.3g}  {note}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("--proteins", type=float)
    ap.add_argument("--clustered-proteins", type=float)
    ap.add_argument("--profiles", type=float)
    args = ap.parse_args()
    {"build": build, "search": search, "join": join, "estimate": estimate}[args.mode](args)
