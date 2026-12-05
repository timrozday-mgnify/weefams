"""H3 (docs/weefams-hierarchy.md): a bottom-up merge level over TILE's scored pairs, against TILE's drop.

  python explore/wmerge_trial.py DIR [--groups N] [--largest L] [--hcut H] [--tol T] [--seed S] [--prefix P]

DIR: a finished TILE directory run with both directions (tile_plan.npz, tile_hits.npz, tile_rev.npz, tile.tsv,
frags_*.pkl, weefams.hmm, weefams.tsv, weefams.chain.npz, proteins.json and its FASTA).

1. Similarity of a (candidate, coverer) pair: the mean of the two cross-recalls (each one's model, at its own cut, on
   the other's <= 50 held-out fragments). Exact average linkage on 1 - similarity over all scored pairs at once
   (segjoin's sparse NN-chain: missing pairs 0, no dense matrix); groups are its subtrees below H.
2. Per group, bottom-up in linkage order, while the height is < H: build the merged model as WBUILD does (FAMSA of both nodes' training regions with context, hull
   trimmed to 40-100 columns, cut for 1e9 proteins). Accept it if it finds >= as many of the union of its
   children's held-out fragments as the children together (each child's model on both sides), less T of the union. A failed merge, and
   everything above it, stays split.
3. Globally, over every scored weefam's own held-out fragments: found by TILE's models for it (itself if kept, its
   kept coverers) and by WMERGE's (its final model). Then, for groups of <= 30 weefams, every leaf model and every final model scores all the group's fragments: fragments
   found by TILE's kept weefams, by WMERGE's final models, and by all leaves, with the model counts.
Groups are sampled (N, by seed, always the L largest) and run in parallel; prints totals.
"""
import argparse
import io
import json
import os
import pickle
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase4"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "segjoin"))
import pyhmmer  # noqa: E402
import segjoin  # noqa: E402
import segtree  # noqa: E402
import stages  # noqa: E402
import weefams as wf  # noqa: E402

G = {}  # shared with forked workers
SMALL = 30


def blocks(z, key):
    cuts = np.cumsum(z["rows"] * z["cols"])[:-1]
    return {int(x): b.reshape(r, c) for x, r, c, b in zip(z[key], z["rows"], z["cols"], np.split(z["bits"], cuts))}


def load_hmm(w):
    b0, b1 = G["off"][f"{G['prefix']}{w}"]
    with open(G["hmm"], "rb") as f:
        f.seek(b0)
        with pyhmmer.plan7.HMMFile(io.BytesIO(f.read(b1 - b0))) as hf:
            return hf.read()


def found(model, cut, frags):
    return wf.region_scores(model, [(s, 1, len(s)) for s in frags]) >= cut if frags else np.zeros(0, bool)


def build(train):
    """WBUILD's build on training members (protein, lo, hi): the model and its cut."""
    regs = []
    for p, lo, hi in train:
        s = G["seq"][p]
        regs.append(s[max(lo - wf.CONTEXT, 1) - 1:hi + wf.CONTEXT])
    hmm = wf.build_trim(regs, by="re", width=wf.WIDTH, ere=wf.ERE)
    e = hmm.evalue_parameters
    return hmm, wf.e_cut(e.f_lambda, e.f_tau)


def run_group(job):
    ws, pairs = job
    t0 = time.process_time()
    idx = {w: i for i, w in enumerate(ws)}
    n = len(ws)
    pa, pb = (np.array([idx[e[k]] for e in pairs], np.int64) for k in (0, 1))
    merges = segjoin.linkage(n, pa, pb, np.array(list(pairs.values()), np.float32)).tolist() if n > 1 else []
    node = {}  # id -> dict(model, cut, frags, found, train, leaves)
    for i, w in enumerate(ws):
        m = load_hmm(w)
        fr = G["frags"].get(w, [])
        node[i] = dict(model=m, cut=G["cut"][w], frags=fr, found=found(m, G["cut"][w], fr), train=G["train"][w],
                       leaves=[w])
    alive, rec, nb = set(range(n)), [], 0
    rep = list(range(n))  # linkage cluster id (the kept index) -> its node; -1: a failed merge is below it
    for k, (ca, cb, h) in enumerate(merges):  # children before parents (NN-chain order)
        a, b, x = rep[int(ca)], rep[int(cb)], n + k
        rep[int(ca)] = -1
        if h >= G["hcut"] or a not in alive or b not in alive:
            continue
        A, B = node[a], node[b]
        tr = A["train"] + B["train"]
        if len(tr) > wf.K_MEMBERS // 2:  # WBUILD's bottom-k: lowest hashes
            tr = [tr[i] for i in np.argsort(wf.h53(np.array([t[0] for t in tr])))[:wf.K_MEMBERS // 2]]
        tb = time.process_time()
        model, cut = build(tr)
        nb += 1
        fr = A["frags"] + B["frags"]
        kids = np.r_[A["found"] | found(B["model"], B["cut"], A["frags"]),
                     B["found"] | found(A["model"], A["cut"], B["frags"])]
        mine = found(model, cut, fr)
        ok = mine.sum() >= kids.sum() - G["tol"] * len(fr) and len(fr) > 0
        rec.append((len(A["leaves"]) + len(B["leaves"]), float(h), len(fr), int(kids.sum()), int(mine.sum()), ok,
                    time.process_time() - tb))
        if ok:
            alive -= {a, b}
            alive.add(x)
            rep[int(ca)] = x
            node[x] = dict(model=model, cut=cut, frags=fr, found=mine, train=tr, leaves=A["leaves"] + B["leaves"])
    per = []  # (weefam, its held-out fragments found by its final model, its fragments)
    for x in alive:
        o = 0
        for w in node[x]["leaves"]:
            k = len(G["frags"].get(w, []))
            per.append((w, int(node[x]["found"][o:o + k].sum()), k))
            o += k
    out = dict(n=n, merges=rec, final=len(alive), builds=nb, per=per)
    if n <= SMALL:  # the three choices on all the group's fragments
        allf = [s for w in ws for s in G["frags"].get(w, [])]
        leaf = np.array([found(node[i]["model"], node[i]["cut"], allf) for i in range(n)])
        kept = [i for i, w in enumerate(ws) if w not in G["dropped"]]
        fin = np.array([found(node[x]["model"], node[x]["cut"], allf) for x in alive])
        out.update(frags=len(allf), all=int(leaf.any(0).sum()), tile=int(leaf[kept].any(0).sum()),
                   tile_n=len(kept), wmerge=int(fin.any(0).sum()))
    out["cpu"] = time.process_time() - t0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--groups", type=int, default=2000)
    ap.add_argument("--hcut", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--largest", type=int, default=0)  # always include the L largest subtrees
    ap.add_argument("--tol", type=float, default=0.0)  # accept a merge missing < tol of the union's fragments
    ap.add_argument("--prefix", default="wee_m25_")
    a = ap.parse_args()
    d = Path(a.dir)
    t0 = time.time()
    p = dict(np.load(d / "tile_plan.npz"))
    fwd, rev = blocks(np.load(d / "tile_hits.npz"), "cand"), np.load(d / "tile_rev.npz")
    covers = {int(x): [int(c) for c in cs if c >= 0] for x, cs in zip(p["cand"], p["covers"])}
    # cross-recall: share of y's fragments x finds; forward rows 1.. are coverers on the candidate's fragments
    cross = {}
    for x, h in fwd.items():
        for i, c in enumerate(covers[x]):
            cross[(c, x)] = float(h[i + 1].mean())
    cuts = np.cumsum(rev["rows"] * rev["cols"])[:-1]
    who = np.split(rev["who"], np.cumsum(rev["rows"] - 1)[:-1])
    for c, r, cl, b, xs in zip(rev["cov"], rev["rows"], rev["cols"], np.split(rev["bits"], cuts), who):
        h = b.reshape(r, cl)
        for i, x in enumerate(xs.tolist()):
            cross[(x, int(c))] = float(h[i + 1].mean())
    sim = {}
    for (u, v), s in cross.items():
        if (v, u) in cross and u < v:
            sim[(u, v)] = (s + cross[(v, u)]) / 2
    # one sparse average linkage over every scored pair (segjoin, memory follows the edges), then its subtrees
    # below H: each is an independent job (merges are only tried below H)
    ids = np.array(sorted({w for e in sim for w in e}), np.int64)
    ea, eb = (np.searchsorted(ids, [e[k] for e in sim]) for k in (0, 1))
    tl = time.time()
    lk = segjoin.linkage(len(ids), ea, eb, np.array(list(sim.values()), np.float32))
    lab = np.array(segtree.fcluster([(int(x), int(y), h) for x, y, h in lk], len(ids), np.nextafter(a.hcut, 0)))
    tl = time.time() - tl
    groups = defaultdict(list)
    for i, c in enumerate(lab.tolist()):
        groups[c].append(int(ids[i]))
    gl = sorted((g for g in groups.values() if len(g) > 1), key=len)
    sizes = np.array([len(g) for g in gl])
    print(f"{len(sim):,} pairs scored both ways, {(np.array(list(sim.values())) >= 0.5).mean():.3f} at >= 0.5; "
          f"linkage over {len(ids):,} weefams in {tl:.1f} s; {len(gl):,} subtrees below {a.hcut} of "
          f"{sizes.sum():,} weefams (median {np.median(sizes):.0f}, p99 {np.percentile(sizes, 99):.0f}, "
          f"max {sizes.max():,})")
    rng = np.random.default_rng(a.seed)
    rest = rng.permutation(len(gl) - a.largest)[:max(a.groups - a.largest, 0)]
    pick = sorted(rest.tolist() + list(range(len(gl) - a.largest, len(gl))))
    gs = [sorted(gl[i]) for i in pick]
    need = {w for g in gs for w in g}
    cl = dict(zip(ids.tolist(), lab.tolist()))
    gp = defaultdict(dict)
    for (u, v), s in sim.items():
        if u in need and cl[u] == cl[v]:
            gp[cl[u]][(u, v)] = s
    z = np.load(d / "weefams.chain.npz")
    tr = (z["train"] == 1) & np.isin(z["wee"], list(need))
    train = defaultdict(list)
    for w, pr, lo, hi in zip(z["wee"][tr].tolist(), z["protein"][tr].tolist(), z["lo"][tr].tolist(),
                             z["hi"][tr].tolist()):
        train[w].append((pr, lo, hi))
    prots = {pr for v in train.values() for pr, _, _ in v}
    sh = json.load(open(d / "proteins.json"))["shards"][0]
    seq = {}
    for k, ln in enumerate(open(d / sh["path"])):
        if k % 2 and k // 2 in prots:
            seq[k // 2] = ln.rstrip("\n")
    frags = defaultdict(list)
    for f in sorted(d.glob("frags_*.pkl")):
        for w, s in pickle.load(open(f, "rb")):
            if w in need:
                frags[w].append(s)
    tt = stages.csv_rows(d / "tile.tsv")
    G.update(off=stages.hmm_offsets(d / "weefams.hmm"), hmm=str(d / "weefams.hmm"), prefix=a.prefix,
             cut={int(r["node"]): float(r["cut"]) for r in stages.csv_rows(d / "weefams.tsv") if r["accepted"] == "True"},
             train=train, seq=seq, frags=frags, hcut=a.hcut, tol=a.tol,
             dropped={int(r["node"]) for r in tt if r["dropped"] == "True"})
    print(f"loaded {len(gs):,} sampled groups ({len(need):,} weefams), {time.time() - t0:.0f} s", flush=True)
    jobs = [(g, gp[cl[g[0]]]) for g in gs]
    jobs.sort(key=lambda j: -len(j[0]))  # largest first
    procs = int(os.environ.get("STAGE_CPUS", os.cpu_count()))
    with ProcessPoolExecutor(procs, mp_context=mp.get_context("fork")) as pool:
        res = list(pool.map(run_group, jobs))
    m = np.array([r for g in res for r in g["merges"]], dtype=object).reshape(-1, 7)
    n_w = sum(g["n"] for g in res)
    print(f"\n{len(res):,} groups, {n_w:,} weefams; merges below {a.hcut} tried {len(m):,}, "
          f"accepted {sum(m[:, 5]) if len(m) else 0:,}; final models {sum(g['final'] for g in res):,} "
          f"(from {n_w:,}); builds {sum(g['builds'] for g in res):,}, CPU {sum(g['cpu'] for g in res) / 3600:.2f} h")
    if len(m):
        ok = m[:, 5].astype(bool)
        f = lambda v: np.percentile(v.astype(float), [10, 50, 90]).round(3)  # noqa: E731
        print(f"  height p10/50/90 accepted {f(m[ok, 1]) if ok.any() else '-'} failed "
              f"{f(m[~ok, 1]) if (~ok).any() else '-'}")
        gain = (m[:, 4] - m[:, 3]).astype(float) / np.maximum(m[:, 2].astype(float), 1)
        print(f"  merged minus children, share of the union's fragments: p10/50/90 {f(gain)}; "
              f"build CPU-s p50 {np.median(m[:, 6].astype(float)):.2f}")
        for lo, hi in ((2, 2), (3, 5), (6, 20), (21, 10 ** 9)):
            s = (m[:, 0] >= lo) & (m[:, 0] <= hi)
            if s.any():
                print(f"  merges of {lo}-{hi if hi < 10 ** 9 else 'more'} weefams: {s.sum():,}, "
                      f"accepted {m[s, 5].astype(bool).mean():.2f}")
    # global: every scored weefam's own held-out fragments, found by TILE's models for it (itself if kept, its kept
    # coverers) and by WMERGE's (its final model, or itself), over the same fragments
    tile = {}
    for r in tt:
        if int(r["held"]):
            h = int(r["held"])
            f = float(r["coverers"]) + (float(r["missed"]) if r["dropped"] == "False" else 0.0)
            tile[int(r["node"])] = (round(f * h), h)
    for c, r, cl, b in zip(rev["cov"], rev["rows"], rev["cols"], np.split(rev["bits"], cuts)):
        if int(c) not in tile:
            tile[int(c)] = (int(b.reshape(r, cl)[0].sum()), int(cl))
    wm = {w: (f, k) for g in res for w, f, k in g["per"]}
    own = dict(tile)  # outside the sampled subtrees: itself
    for x, h in fwd.items():
        own[x] = (int(h[0].sum()), h.shape[1])
    U = [w for w in ids.tolist() if w in tile and tile[w][1]]
    tf = sum(tile[w][0] for w in U)
    wf_ = sum(wm.get(w, own[w])[0] for w in U)
    af = sum(own[w][0] for w in U)
    nf = sum(tile[w][1] for w in U)
    acc = int(sum(m[:, 5])) if len(m) else 0
    print(f"\nall {len(U):,} scored weefams ({nf:,} held-out fragments, each weefam's own): found by the weefams "
          f"themselves {af / nf:.3f}; TILE {tf / nf:.3f} with {sum(w not in G['dropped'] for w in U):,} models; "
          f"WMERGE {wf_ / nf:.3f} with {len(U) - acc:,} models (sampled subtrees {len(res):,} of {len(gl):,})")
    sm = [g for g in res if "frags" in g]
    if sm:
        t = {k: sum(g[k] for g in sm) for k in ("n", "frags", "all", "tile", "tile_n", "wmerge", "final")}
        print(f"\ngroups of <= {SMALL} ({len(sm):,}, {t['n']:,} weefams, {t['frags']:,} held-out fragments): found by "
              f"all weefams {t['all'] / t['frags']:.3f}; TILE's kept {t['tile_n']:,} models {t['tile'] / t['frags']:.3f}; "
              f"WMERGE's {t['final']:,} models {t['wmerge'] / t['frags']:.3f}")


if __name__ == "__main__":
    main()
