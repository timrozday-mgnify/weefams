"""Phase 4: kfpfam's k-mer pre-filter in front of hmmsearch, for the all-profiles x all-proteins search.

Usage: uv run python phase4/prefilter.py prep                 # profiles -> kfpfam arrays, one-line FASTA
       uv run python phase4/prefilter.py truth [N]            # full hmmsearch of the first N proteins (pairs)
       uv run python phase4/prefilter.py filter K T BAR GATE [N]   # index + join (kfpfam filter, Rust)
       uv run python phase4/prefilter.py hmmer TAG [MIN_GAPPED]    # hmmsearch on each profile's candidates
       uv run python phase4/prefilter.py report

The full search (costs.py) is 10^4-10^5 x the segment tree's cost at full scale. kfpfam's filter
indexes every k-mer scoring >= T bits at some column of a profile, joins blocks of proteins from
the profiles' side (48-residue windows, SIMD), keeps (protein, profile) pairs whose ungapped
diagonal reaches BAR bits after a window gate of GATE bits, and gives a banded gapped score.
hmmsearch then runs only on each profile's candidates (Z = all proteins, so E-values match).
Recall: of the full search's hits at domain E <= 1e-3 (and of their window occurrences), the
share found again. kfpfam was tuned on 50-aa reads; full proteins give longer diagonals, so
higher bars should hold recall at lower cost.
"""

import json
import multiprocessing as mp
import pickle
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyhmmer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phase4"))
from boundaries import ALPH  # noqa: E402
from costs import CPUS, D, E, FAA, nm  # noqa: E402

FILTER = Path.home() / "Documents" / "kfpfam" / "filter" / "target" / "release" / "filter"
KP = D / "kprep"
ONE = D / "sub1m.one.faa"
BLOCK = 50_000  # proteins per join block (postings ~48 B per k-mer position: ~0.5 GB)
Q = np.array([.0787945, .0151600, .0535222, .0668298, .0397062, .0695071, .0229198, .0590092,
              .0594422, .0963728, .0237718, .0414386, .0482904, .0395639, .0540978, .0683364,
              .0540687, .0673417, .0114135, .0304133])  # kfpfam's background (measure/prep.py)
Q /= Q.sum()


def profiles():
    with pyhmmer.plan7.HMMFile(D / "profiles.hmm") as f:
        return list(f)


def prep(_):
    KP.mkdir(exist_ok=True)
    hmms = profiles()
    rows, offs = [], [0]
    for h in hmms:
        e = np.asarray(h.match_emissions)[1:, :20]
        rows.append(np.log2(e / Q))
        offs.append(offs[-1] + h.M)
    lo = np.vstack(rows)
    np.hstack([lo, np.full((len(lo), 1), -100.0)]).astype(np.float32).tofile(KP / "profile.f32")
    np.array(offs, np.uint32).tofile(KP / "offs.u32")
    with open(ONE, "w") as o:  # the filter reads one line per sequence
        name, buf = None, []
        for ln in open(FAA):
            if ln.startswith(">"):
                if name:
                    o.write(f">{name}\n{''.join(buf)}\n")
                name, buf = ln[1:].split()[0], []
            else:
                buf.append(ln.strip())
        o.write(f">{name}\n{''.join(buf)}\n")
    print(f"{len(hmms)} profiles, {len(lo):,} columns -> {KP}")


def first(n):
    """One-line FASTA of the first n proteins (for smaller tests)."""
    if n is None:
        return ONE
    out = D / f"sub{n}.one.faa"
    if not out.exists():
        with open(ONE) as f, open(out, "w") as o:
            for i, ln in enumerate(f):
                if i >= 2 * n:
                    break
                o.write(ln)
    return out


def load(path):
    with pyhmmer.easel.SequenceFile(path, digital=True, alphabet=ALPH) as f:
        return f.read_block()


def truth(a):
    n = int(a[0]) if a else None
    block = load(first(n))
    z = 1_000_000  # E-values at the 1 M proteins whatever the subset
    hmms = profiles()
    t0 = time.time()
    pairs = {}
    for i, th in enumerate(pyhmmer.hmmsearch(hmms, block, cpus=CPUS, E=E, domE=E, Z=z, domZ=z)):
        for h in th:
            d = h.best_domain
            if d.i_evalue <= E:
                pairs[(i, nm(h.name))] = (d.alignment.hmm_from, d.alignment.hmm_to)
    dt = time.time() - t0
    pickle.dump({"pairs": pairs, "t": dt, "n": len(block)}, open(D / f"truth{n or ''}.pkl", "wb"))
    print(f"full search: {len(hmms)} profiles x {len(block):,} proteins in {dt:.0f}s wall ({CPUS} threads), "
          f"{len(pairs):,} hits")


def filt(a):
    k, t, bar, gate = a[:4]
    n = int(a[4]) if len(a) > 4 else None
    tag = f"k{k}T{t}b{bar}g{gate}" + (f"n{n}" if n else "")
    idx, tidx, out = D / f"k{k}T{t}.idx", D / f"k{k}T{t}.tidx", D / f"pairs_{tag}.tsv"
    times = {}
    t0 = time.time()
    if not tidx.exists():
        subprocess.run([str(FILTER), "build", str(KP), k, t, str(idx)], check=True)
        subprocess.run([str(FILTER), "tile", str(KP), str(idx), str(tidx)], check=True)
        idx.unlink()
    times["index"] = time.time() - t0
    t0 = time.time()
    r = subprocess.run(["/usr/bin/time", "-l", str(FILTER), "join", str(KP), str(tidx), bar, gate, str(BLOCK),
                        str(first(n)), str(out)], capture_output=True, text=True, check=True)
    times["join"] = time.time() - t0
    cpu = sum(float(x) for x in r.stderr.split("real")[1].split()[0:4:2])  # user + sys
    rss = int([ln for ln in r.stderr.splitlines() if "maximum resident" in ln][0].split()[0])
    meta = {"tag": tag, "n": n, "times": times, "join_cpu": cpu, "rss": rss, "log": r.stdout[-2000:]}
    json.dump(meta, open(D / f"filter_{tag}.json", "w"))
    print(r.stdout[-800:])
    print(f"{tag}: index {times['index']:.0f}s, join {times['join']:.0f}s wall, {cpu:.0f} CPU-s, "
          f"peak RSS {rss / 2**30:.1f} GB, {sum(1 for _ in open(out)):,} pairs")


def _search(job):
    """hmmsearch of one profile on its candidates: {protein: (hmm_from, hmm_to, windows hit)}, the
    window indices as in costs.search (40 columns, step 20, >= 70% of the window aligned)."""
    import segtree as st  # noqa: PLC0415

    hmm, names = job
    sub = pyhmmer.easel.DigitalSequenceBlock(ALPH, [G["block"][G["pos"][x]] for x in names])
    pl = pyhmmer.plan7.Pipeline(ALPH, E=E, domE=E, Z=1_000_000, domZ=1_000_000)
    win = st.windows(hmm.M)
    t0 = time.process_time()
    out = {}
    for h in pl.search_hmm(hmm, sub):
        d = h.best_domain
        if d.i_evalue <= E:
            a = d.alignment
            r = st.residue_at_columns(d, hmm.M)
            js = [j for j, (lo, hi) in enumerate(win)
                  if min(hi, a.hmm_to) - max(lo, a.hmm_from) + 1 >= st.COVER * st.W and (r[lo:hi + 1] > 0).any()]
            out[nm(h.name)] = (a.hmm_from, a.hmm_to, js)
    return out, time.process_time() - t0


G = {}


def hmmer(a):
    tag = a[0]
    min_gapped = float(a[1]) if len(a) > 1 else -1e9
    meta = json.load(open(D / f"filter_{tag}.json"))
    cand = defaultdict(set)
    for ln in open(D / f"pairs_{tag}.tsv"):
        f = ln.split("\t")
        if len(f) >= 4 and f[0] != "orf" and float(f[3]) >= min_gapped:
            cand[int(f[1])].add(f[0])
    block = load(first(meta["n"]))
    G.update(block=block, pos={nm(s.name): i for i, s in enumerate(block)})
    hmms = profiles()
    jobs = [(hmms[i], sorted(c)) for i, c in sorted(cand.items())]
    t0 = time.time()
    with mp.get_context("fork").Pool(CPUS) as pool:
        res = pool.map(_search, jobs, chunksize=4)
    wall = time.time() - t0
    found = {(i, p): v[:2] for (i, _), (hits, _) in zip(sorted(cand.items()), res) for p, v in hits.items()}
    # window occurrences in costs.py's layout (segs, occ rows of window id, protein index), so the
    # pre-filtered search feeds segjoin directly
    segs, base = [], []
    import segtree as st  # noqa: PLC0415
    for h in hmms:
        base.append(len(segs))
        segs += [(nm(h.name), a, b) for a, b in st.windows(h.M)]
    occ = [(base[i] + j, G["pos"][p]) for (i, _), (hits, _) in zip(sorted(cand.items()), res)
           for p, (_, _, js) in hits.items() for j in js]
    pickle.dump({"segs": segs, "occ": np.array(occ, np.int32).reshape(-1, 2)},
                open(D / f"occ_{tag}_g{min_gapped:g}.pkl", "wb"))
    cpu = sum(c for _, c in res)
    key = f"{tag}_g{min_gapped:g}"
    pickle.dump({"found": found, "wall": wall, "cpu": cpu, "cands": sum(map(len, cand.values()))},
                open(D / f"found_{key}.pkl", "wb"))
    print(f"{key}: {sum(map(len, cand.values())):,} candidate pairs; hmmsearch on candidates {wall:.0f}s wall, "
          f"{cpu:.0f} CPU-s; {len(found):,} hits")


def oracle(a):
    """hmmsearch on exactly the full search's hit pairs: HMMER's floor cost under a perfect filter."""
    n = int(a[0]) if a else None
    tr = pickle.load(open(D / f"truth{n or ''}.pkl", "rb"))
    cand = defaultdict(set)
    for i, p in tr["pairs"]:
        cand[i].add(p)
    block = load(first(n))
    G.update(block=block, pos={nm(s.name): i for i, s in enumerate(block)})
    hmms = profiles()
    jobs = [(hmms[i], sorted(c)) for i, c in sorted(cand.items())]
    t0 = time.time()
    with mp.get_context("fork").Pool(CPUS) as pool:
        res = pool.map(_search, jobs, chunksize=4)
    print(f"oracle: {len(tr['pairs']):,} pairs, hmmsearch {time.time() - t0:.0f}s wall, "
          f"{sum(c for _, c in res):.0f} CPU-s (full search {tr['t'] * CPUS:.0f} CPU-s)")


def tree_check(a):
    """segjoin trees from the full search's and the pre-filtered search's window occurrences
    (same proteins): cophenetic rank correlation on random window pairs, and edges."""
    sys.path.insert(0, str(ROOT / "segjoin"))
    import segjoin  # noqa: PLC0415
    import segtree as st  # noqa: PLC0415

    key, n = a[0], int(a[1])
    full = pickle.load(open(D / "occ.pkl", "rb"))  # costs.py search, 1 M proteins in file order
    fo = full["occ"][full["occ"][:, 1] < n]
    pf = pickle.load(open(D / f"occ_{key}.pkl", "rb"))
    assert len(pf["segs"]) == len(full["segs"])
    nw = len(full["segs"])
    trees = []
    for o in (fo, pf["occ"]):
        m, s = segjoin.tree(o[:, 0], o[:, 1], nw, floor=0.05)
        trees.append([(int(x), int(y), z) for x, y, z in m])
        print(f"{len(o):,} occurrences: {s}")
    c2 = lambda x: (x * (x - 1) // 2).sum()  # noqa: E731
    for t in (0.5, 0.7, 0.9):
        a_, b_ = (np.array(st.fcluster(tr, nw, t)) for tr in trees)
        _, ab = np.unique(np.c_[a_, b_], axis=0, return_counts=True)
        both, na, nb = c2(ab), c2(np.unique(a_, return_counts=True)[1]), c2(np.unique(b_, return_counts=True)[1])
        print(f"cut at similarity {1 - t:.1f}: window pairs together in the full-search tree {na:,}, in the "
              f"pre-filtered tree {nb:,}; kept {both / max(na, 1):.3f}, extra {1 - both / max(nb, 1):.3f}")


def report(_):
    import segtree as st  # noqa: PLC0415

    def occ(pairs):  # window occurrences implied by the hits' model spans (40-col windows, 70% cover)
        n = 0
        for (i, _), (hf, ht) in pairs.items():
            if G["M"][i] < st.W:
                continue
            n += sum(1 for lo, hi in st.windows(G["M"][i]) if min(hi, ht) - max(lo, hf) + 1 >= st.COVER * st.W)
        return n
    G["M"] = [h.M for h in profiles()]
    for tp in sorted(D.glob("truth*.pkl")):
        tr = pickle.load(open(tp, "rb"))
        n = tp.stem[5:] or None
        cells = sum(G["M"]) * sum(1 for _ in open(first(int(n) if n else None))) // 2  # profiles x proteins
        print(f"\n{tp.stem}: {tr['n']:,} proteins; full hmmsearch {tr['t'] * CPUS:.0f} CPU-s, "
              f"{len(tr['pairs']):,} hits, {occ(tr['pairs']):,} window occurrences")
        print(f"{'filter':28} {'candidates':>11} {'per protein':>11} {'filter CPU-s':>12} {'HMMER CPU-s':>11} "
              f"{'total vs full':>13} {'hit recall':>10} {'occ. recall':>11}")
        for fp in sorted(D.glob("found_*.pkl")):
            key = fp.stem[6:]
            tag = key.rsplit("_g", 1)[0]
            meta = json.load(open(D / f"filter_{tag}.json"))
            if str(meta["n"] or "") != (n or ""):
                continue
            f = pickle.load(open(fp, "rb"))
            hit = len(set(f["found"]) & set(tr["pairs"])) / len(tr["pairs"])
            oc = occ({k: tr["pairs"][k] for k in set(f["found"]) & set(tr["pairs"])}) / occ(tr["pairs"])
            tot = meta["join_cpu"] + f["cpu"]
            print(f"{key:28} {f['cands']:>11,} {f['cands'] / tr['n']:>11.2f} {meta['join_cpu']:>12.0f} "
                  f"{f['cpu']:>11.0f} {tot / (tr['t'] * CPUS):>13.3f} {hit:>10.4f} {oc:>11.4f}")
        _ = cells


if __name__ == "__main__":
    {"prep": prep, "truth": truth, "filter": filt, "hmmer": hmmer, "oracle": oracle, "tree": tree_check, "report": report}[sys.argv[1]](sys.argv[2:])
