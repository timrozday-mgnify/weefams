"""kfpfam's filter after its November changes (spaced seeds, a T per profile, a gapped bar per profile,
every diagonal, X scored as HMMER does), as the pre-filter of the weefam search.

Usage: uv run python explore/prefilter2.py truth          # hmmsearch, 691 profiles x 50,000 proteins, with scores
       uv run python explore/prefilter2.py prep           # arrays, reversed proteins, seed tables
       uv run python explore/prefilter2.py sweep [NAME..] # each setting: recall, candidates, CPU, forward and reversed

Recall: hits of the full search (best domain E <= 1e-3) that are candidates, at the sample's Z (10^6) and at
the production one (10^9: the hits with E <= 1e-6 here), and the share of their window occurrences. HMMER scores a
candidate as in the full search, so a candidate is a hit found again.
Cost: the forward sample is dense in hits (0.8 a protein); at 10^9 proteins nearly every pair is random, so the
join's cost per pair and the candidates per pair are read from the reversed proteins.
"""

import json
import os
import pickle
import re
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pyhmmer

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "phase4"), str(ROOT / "segjoin")]
import segpipe as sp  # noqa: E402
import segtree as st  # noqa: E402
from boundaries import ALPH  # noqa: E402

D, OUT = ROOT / "data" / "scale", ROOT / "data" / "prefilter2"
FWD, REV = D / "sub50000.one.faa", D / "rev50000.one.faa"
NEW = Path(os.environ.get("KFPFAM_FILTER", sp.FILTER))
OLD = Path(os.environ["KFPFAM_OLD"]) if "KFPFAM_OLD" in os.environ else None
THREADS = os.environ.get("RAYON_NUM_THREADS", "6")
NT, STEP, LOW = 25, 0.25, {3: 3.0, 4: 4.5}  # filter seeds' table
OVERLAP = {"10110001": 0.936, "1111": 0.72, "1011001": 0.885, "11001": 0.9}


def profiles():
    with pyhmmer.plan7.HMMFile(D / "profiles.hmm") as f:
        return list(f)


def truth():
    OUT.mkdir(exist_ok=True)
    with pyhmmer.easel.SequenceFile(FWD, digital=True, alphabet=ALPH) as f:
        block = f.read_block()
    idx = {sp.nm(s.name): i for i, s in enumerate(block)}
    hmms, rows = profiles(), []
    for i, th in enumerate(pyhmmer.hmmsearch(hmms, block, cpus=6, E=1e-3, domE=1e-3, Z=10 ** 6, domZ=10 ** 6)):
        for h in th:
            d = h.best_domain
            if d.i_evalue <= 1e-3:
                a = d.alignment
                rows.append((i, idx[sp.nm(h.name)], d.score, np.log10(max(d.i_evalue, 1e-300)), a.hmm_from, a.hmm_to,
                             len(block[idx[sp.nm(h.name)]]), d.bias))
    np.save(OUT / "truth.npy", np.array(rows))
    print(len(rows), "hits,", (np.array(rows)[:, 3] <= -6).sum(), "at Z 1e9")


def prep():
    OUT.mkdir(exist_ok=True)
    hmms, kp = profiles(), OUT / "kprep"
    kp.mkdir(exist_ok=True)
    lo = np.vstack([np.log2(np.asarray(h.match_emissions)[1:, :20] / sp.Q) for h in hmms])
    np.hstack([lo, np.full((len(lo), 1), -100.0)]).astype(np.float32).tofile(kp / "profile.f32")
    np.array(np.r_[0, np.cumsum([h.M for h in hmms])], np.uint32).tofile(kp / "offs.u32")
    (kp / "accs.txt").write_text("".join(f"p{i}\n" for i in range(len(hmms))))
    ep = [(h.evalue_parameters.f_lambda, h.evalue_parameters.f_tau) for h in hmms]
    # the domain score a hit needs at 1e-3 over 10^6 and 10^9 targets
    need = np.array([[t + np.log(z / 1e-3) / lam for z in (1e6, 1e9)] for lam, t in ep])
    np.savez(OUT / "models.npz", M=[h.M for h in hmms], need=need)
    print("profiles", len(hmms), "M 5/50/95%", np.quantile([h.M for h in hmms], [.05, .5, .95]),
          "score needed", np.median(need, 0).round(1))
    for tag, col in (("z6", 0), ("z9", 1)):
        (OUT / f"ga_{tag}.tsv").write_text("".join(f"p{i}\t{x:.2f}\t{x:.2f}\n" for i, x in enumerate(need[:, col])))
        for shape in ("10110001", "1111"):
            subprocess.run([NEW, "seeds", kp, OUT / f"ga_{tag}.tsv", OUT / f"seeds_{tag}_{shape}.f32", shape], check=True,
                           capture_output=True)


def index(b, shape, t, name):
    """t: a number, or ('tag', theta): a T per profile from the seed table."""
    out = OUT / f"{name}.tidx"
    if out.exists():
        return out
    env = dict(os.environ, RAYON_NUM_THREADS=THREADS)
    if isinstance(t, tuple):
        tab = np.fromfile(OUT / f"seeds_{t[0]}_{shape}.f32", "<f4").reshape(-1, 2, NT)[:, 1] * OVERLAP[shape]
        tab = np.maximum.accumulate(tab[:, ::-1], 1)[:, ::-1]
        ts = np.array([np.interp(-t[1], -q, LOW[4] + STEP * np.arange(NT)) for q in tab])
        np.savetxt(OUT / f"{name}.T.txt", ts, fmt="%.3f")
        env["FILTER_T_FILE"] = str(OUT / f"{name}.T.txt")
    tt = "0" if isinstance(t, tuple) else str(t)
    subprocess.run([b, "build", OUT / "kprep", "4" if shape == "1111" else shape, tt, OUT / "b.idx"], check=True, env=env, capture_output=True)
    subprocess.run([b, "tile", OUT / "kprep", OUT / "b.idx", out], check=True, env=env, capture_output=True)
    (OUT / "b.idx").unlink()
    return out


def join(b, tidx, bar, gate, faa, gap, band=8, diagonals="best", gaps=None, block=50_000):
    env = dict(os.environ, RAYON_NUM_THREADS=THREADS, FILTER_MIN_GAPPED=str(gap), FILTER_BAND=str(band),
               FILTER_DIAGONALS=diagonals, **({"FILTER_GAPPED_FILE": str(gaps)} if gaps else {}))
    c0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    r = subprocess.run([b, "join", OUT / "kprep", tidx, str(bar), str(gate), str(block), faa, OUT / "pairs.tsv"],
                       check=True, capture_output=True, text=True, env=env)
    c1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    hits = int(re.search(r"(\d+) hits", r.stderr).group(1))
    gapped = float(re.search(r"gapped ([\d.]+) core-s", r.stderr).group(1))
    return c1.ru_utime + c1.ru_stime - c0.ru_utime - c0.ru_stime, hits, gapped


def read_pairs():
    """(protein index, profile, gapped) of pairs.tsv."""
    out = []
    for ln in open(OUT / "pairs.tsv"):
        q, m, _, g = ln.rstrip("\n").split("\t")
        out.append((G["idx"][q], int(m), float(g)))
    return np.array(out).reshape(-1, 3)


G = {}


def setup():
    names = [ln[1:].split()[0] for ln in open(FWD) if ln[0] == ">"]
    G.update(idx={x: i for i, x in enumerate(names)}, M=np.load(OUT / "models.npz")["M"], n=len(names))
    t = np.load(OUT / "truth.npy")
    G["key"] = t[:, 0].astype(np.int64) * G["n"] + t[:, 1].astype(np.int64)
    G["deep"] = t[:, 3] <= -6
    w = []
    for i, _, _, _, a, b, L, _ in t:  # window occurrences of each hit, as weefams counts them
        lo, hi = sp.windows_arr(int(G["M"][int(i)]))
        need = np.array([st.need(h - l + 1, int(L)) for l, h in zip(lo, hi)])
        w.append(int((np.minimum(hi, b) - np.maximum(lo, a) + 1 >= need).sum()))
    G["w"] = np.array(w)


# name: (binary, shape, T or (seed table, theta), bar, gate, lowest gapped kept, band, diagonals)
NAMES = {
    "old T7 (production)": ("old", "1111", 7, 20, 16.5, 20, 8, "best"),
    "new T7 (same)": ("new", "1111", 7, 20, 16.5, 20, 8, "best"),
    "old T6.5 b17": ("old", "1111", 6.5, 17, 16.5, 20, 8, "best"),
    "T7 all16": ("new", "1111", 7, 20, 16.5, 20, 16, "all"),
}
for th in (2.5, 3.4, 5, 6.4, 9):
    for bar, gate in ((17, 16.5), (20, 16.5), (20, 19.5), (22, 18), (24, 20)):
        for band, dg in ((8, "best"), (16, "all")):
            NAMES[f"g{th} b{bar}/{gate} {dg}{band}"] = ("new", "10110001", ("z9", th), bar, gate, 20, band, dg)
for t in (7.5, 8, 8.5):
    NAMES[f"G T{t} b20/16.5"] = ("new", "10110001", t, 20, 16.5, 20, 8, "best")
for t in (6, 6.25, 6.5, 6.75, 7):  # a band of 15: no merged column in its bound
    for bar, gate in ((18, 16.5), (20, 16.5), (20, 18), (22, 18), (22, 20), (24, 20)):
        NAMES[f"G T{t} b{bar}/{gate} all15"] = ("new", "10110001", t, bar, gate, 25, 15, "all")
for t in (6.25, 6.5, 6.75, 7, 7.25, 7.5):  # one T for every profile
    for bar, gate in ((20, 18), (22, 18), (22, 20), (24, 20), (26, 22)):
        NAMES[f"G T{t} b{bar}/{gate} all16"] = ("new", "10110001", t, bar, gate, 25, 16, "all")


def sweep(names):
    setup()
    res = json.load(open(OUT / "sweep.json")) if (OUT / "sweep.json").exists() else {}
    for name in names or list(NAMES):
        if name not in NAMES:
            sys.exit(f"no setting {name!r}; have {list(NAMES)}")
        if name in res:
            continue
        which, shape, t, bar, gate, gap, band, dg = NAMES[name]
        b = OLD if which == "old" else NEW
        tname = f"{which}_{shape}_" + (f"{t[0]}_{t[1]}" if isinstance(t, tuple) else f"T{t}")
        tidx = index(b, shape, t, tname)
        cf, hf, gf = join(b, tidx, bar, gate, FWD, gap, band, dg)
        p = read_pairs()
        cr, hr, gr = join(b, tidx, bar, gate, REV, gap, band, dg)
        r = read_pairs()
        np.savez_compressed(OUT / f"pairs_{len(res)}.npz", fwd=p.astype(np.float32), rev=r.astype(np.float32))
        res[name] = dict(file=f"pairs_{len(res)}.npz", cpu_fwd=cf, cpu_rev=cr, hits_fwd=hf, hits_rev=hr, gap_rev=gr,
                         tidx_mb=tidx.stat().st_size / 1e6)
        json.dump(res, open(OUT / "sweep.json", "w"), indent=1)
    report()


def recall(p, handoff):
    """hit recall at Z 10^6 and 10^9, window recall at each, for candidates with gapped >= handoff."""
    q = p[p[:, 2] >= handoff] if np.isscalar(handoff) else p[p[:, 2] >= handoff[p[:, 1].astype(int)]]
    found = np.isin(G["key"], q[:, 1].astype(np.int64) * G["n"] + q[:, 0].astype(np.int64))
    d, w = G["deep"], G["w"]
    return found.mean(), found[d].mean(), (found * w)[d].sum() / w[d].sum(), len(q)


def report(handoffs=(30, 35, 40, 45, 50)):
    setup() if "key" not in G else None
    res = json.load(open(OUT / "sweep.json"))
    print(f"{'setting':26} {'CPU fwd':>7} {'rev':>6} {'gap':>4} {'MB':>5} {'hits rev':>9} | per hand-off: hit recall Z6, Z9; window recall Z9; "
          "random candidates per 1e6 pairs")
    for name, r in res.items():
        z = np.load(OUT / r["file"])
        cells = []
        for g in handoffs:
            a, b, c, _ = recall(z["fwd"], g)
            cells.append(f"{g}: {a:.4f} {b:.4f} {c:.4f} {(z['rev'][:, 2] >= g).sum() / (691 * G['n']) * 1e6:6.1f}")
        print(f"{name:26} {r['cpu_fwd']:7.1f} {r['cpu_rev']:6.1f} {r['gap_rev']:4.1f} {r['tidx_mb']:5.0f} {r['hits_rev'] / 1e6:8.0f}M | " + " | ".join(cells))


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    t0 = time.time()
    {"truth": truth, "prep": prep, "sweep": lambda: sweep(a), "report": report}[cmd]()
    print(f"{time.time() - t0:.0f} s")
