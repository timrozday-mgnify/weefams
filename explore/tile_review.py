"""Does tiling lose recall? (docs/weefams-review.md, R5)

  python explore/tile_review.py --rung ladder-pfam/rung_m25 --hmm weefams.hmm --proteins proteins.faa [--n 300]

Tiling drops a weefam when larger weefams (more training cores) cover its cores: a core is covered if a core of a
larger weefam on the same protein covers at least half of it. Dropped: covered on at least half its cores, on a
sample of 50,000 proteins. For --n dropped weefams (uniform), each one's held-out members (up to 50) are cut to
WBUILD's 50-aa fragments and scored by the weefam itself and by its 5 most frequent coverers, each at its own cut.
"""
import argparse
import csv
import io
import multiprocessing as mp
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyhmmer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase4"))
import weefams as wf  # noqa: E402

PAD = 25
G = {}


def covered(prot, lo, hi, rk):
    """For each core (sorted by protein, lo): the rank of the largest weefam covering >= half of it, or -1."""
    by = np.full(len(prot), -1, np.int64)
    st = np.searchsorted(prot, np.unique(prot)); en = np.r_[st[1:], len(prot)]
    for a, b in zip(st, en):
        for i in range(a, b):
            for j in range(i + 1, b):
                if lo[j] > hi[i]:
                    break
                ov = min(hi[i], hi[j]) - lo[j] + 1
                if rk[i] < rk[j] and ov >= 0.5 * (hi[j] - lo[j] + 1) and (by[j] < 0 or rk[i] < by[j]):
                    by[j] = rk[i]
                if rk[j] < rk[i] and ov >= 0.5 * (hi[i] - lo[i] + 1) and (by[i] < 0 or rk[j] < by[i]):
                    by[i] = rk[j]
    return by


def hmm_index(path):
    """name -> (start, end) byte range of each model in a text HMM file."""
    out = subprocess.run(["grep", "-b", "-e", "^HMMER3", "-e", "^NAME", path], capture_output=True, text=True).stdout
    starts, idx = [], {}
    for ln in out.splitlines():
        off, txt = ln.split(":", 1)
        if txt.startswith("HMMER3"):
            starts.append(int(off))
        else:
            idx[txt.split()[1]] = len(starts) - 1
    ends = starts[1:] + [Path(path).stat().st_size]
    return {k: (starts[i], ends[i]) for k, i in idx.items()}


def read_hmm(name):
    a, b = G["idx"][name]
    with open(G["hmm"], "rb") as f:
        f.seek(a)
        buf = f.read(b - a)
    with pyhmmer.plan7.HMMFile(io.BytesIO(buf)) as hf:
        return hf.read()


def score(job):
    x, covers, held = job
    fr = wf.read_fragments(held)
    hit = {}
    for w in [x] + covers:
        hit[w] = wf.region_scores(read_hmm(f"{G['prefix']}{w}"), fr) >= G["cut"][w]
    own = hit[x]
    anyc = np.any([hit[w] for w in covers], axis=0) if covers else np.zeros(len(fr), bool)
    return dict(weefam=x, held=len(fr), covers=len(covers), own=own.mean(), cover=anyc.mean(),
                own_only=(own & ~anyc).mean(), union=(own | anyc).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", required=True)
    ap.add_argument("--hmm", required=True)
    ap.add_argument("--proteins", required=True)
    ap.add_argument("--prefix", default="wee_m25_")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    d = dict(np.load(f"{a.rung}/results/wcollect/weefams.chain.npz"))  # an NpzFile re-reads an array on each access
    tr = (d["train"] == 1) & (d["core_lo"] > 0)
    wee, prot, lo, hi = d["wee"][tr], d["protein"][tr], d["core_lo"][tr].astype(np.int64), d["core_hi"][tr].astype(np.int64)
    u, wi, nc = np.unique(wee, return_inverse=True, return_counts=True)
    order = np.argsort(-nc, kind="stable")
    rank = np.argsort(order)[wi]  # 0 = most cores

    # which weefams tiling drops, on 50,000 sampled proteins
    s = np.isin(prot, rng.choice(np.unique(prot), 50000, replace=False))
    o = np.flatnonzero(s)[np.lexsort((lo[s], prot[s]))]
    by = covered(prot[o], lo[o], hi[o], rank[o])
    seen = np.bincount(wi[o], minlength=len(u))
    cov = np.bincount(wi[o], by >= 0, len(u))
    drop = np.flatnonzero((seen >= 3) & (cov >= 0.5 * seen))
    print(f"weefams seen on >= 3 sampled cores {np.sum(seen >= 3):,}; dropped {len(drop):,}")
    pick = rng.choice(drop, min(a.n, len(drop)), replace=False)

    # coverers of each picked weefam: the 5 most frequent on its sampled cores
    jobs, need = [], {}
    held_all = (d["train"] == 0)
    for k in pick:
        m = wi[o] == k
        c = u[order[by[m][by[m] >= 0]]]
        cu, cc = np.unique(c, return_counts=True)
        covers = cu[np.argsort(-cc)][:5].tolist()
        rows = np.flatnonzero(held_all & (d["wee"] == u[k]))
        rows = rows[rng.permutation(len(rows))[:50]]
        held = [(int(d["protein"][r]), int(d["lo"][r]), int(d["hi"][r])) for r in rows]
        for p, _, _ in held:
            need[p] = None
        jobs.append((int(u[k]), [int(x) for x in covers], held))

    # sequences of the held-out members (proteins.faa in order: position = protein id)
    i = -1
    with open(a.proteins) as f:
        for ln in f:
            if ln[0] == ">":
                i += 1
            elif i in need:
                need[i] = (need[i] or "") + ln.strip()
    jobs = [(x, c, [(need[p][max(lo_ - PAD, 1) - 1:hi_ + PAD], lo_ - max(lo_ - PAD, 1) + 1, hi_ - max(lo_ - PAD, 1) + 1)
                    for p, lo_, hi_ in h]) for x, c, h in jobs if h]

    G.update(idx=hmm_index(a.hmm), hmm=a.hmm, prefix=a.prefix,
             cut={int(r["node"]): float(r["cut"]) for r in csv.DictReader(open(f"{a.rung}/results/wcollect/weefams.tsv"), delimiter="\t")
                  if r["accepted"] == "True"})
    with ProcessPoolExecutor(a.procs, mp_context=mp.get_context("fork")) as ex:
        res = list(ex.map(score, jobs, chunksize=2))
    keys = list(res[0])
    with open(a.out, "w") as f:
        f.write("\t".join(keys) + "\n")
        for r in res:
            f.write("\t".join(str(r[k]) for k in keys) + "\n")
    w = np.array([r["held"] for r in res], float)
    for k in ("own", "cover", "own_only", "union"):
        v = np.array([r[k] for r in res])
        print(f"  {k}: mean {np.average(v, weights=w):.3f} (by member), median by weefam {np.median(v):.3f}")
    oo = np.array([r["own_only"] for r in res])
    print(f"  dropped weefams with own_only >= 0.2: {np.mean(oo >= 0.2):.3f}; no coverer: {np.mean([r['covers'] == 0 for r in res]):.3f}")


if __name__ == "__main__":
    main()
