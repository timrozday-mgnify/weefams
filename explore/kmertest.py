"""Do weefams need HMMs? Reads scored three ways against the same library, at matched decoy rates.

Usage: uv run python explore/kmertest.py      # data/weefams (production library + weefams.chain.npz)

- hmmer: HMMER, every domain hit (T 0); score = bits - the weefam's own cut (production calls at >= 0);
- filter: kfpfam's filter alone (PSSM 4-mers T 7 from the HMM's match emissions, diagonal, banded
  gapped score with fixed gap costs); score = gapped bits; no HMMER;
- kmer K: no profile at all; each weefam is the set of exact K-mers of its training members' cores
  (weefams.chain.npz); score = distinct K-mers a read shares with it.
Reads, truth and metrics as explore/readtest.py (50-aa fragments of held-out proteins, family-level
truth, reversed fragments as decoys). Each method is swept over its score; the table gives, at a
decoy budget (hits on reversed reads per 1,000), the threshold with the most reads found.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyhmmer

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "phase4"), str(ROOT / "explore")]
import readtest as rt  # noqa: E402
import segpipe as sp  # noqa: E402
import stages  # noqa: E402
from boundaries import ALPH  # noqa: E402

D = ROOT / "data" / "weefams"
OUT = ROOT / "data" / "kmertest"
BUDGETS = (0.0, 0.1, 1.0)  # decoy hits per 1,000 reads
KS = (5, 6)  # exact 4-mers: ~190 weefams per code here, ~2e9 read pairs
AA = np.full(256, -1, np.int64)
AA[np.frombuffer(b"ACDEFGHIKLMNPQRSTVWY", np.uint8)] = np.arange(20)


def kmers(s, k):
    """Distinct K-mer codes of a sequence (K-mers with non-standard residues skipped)."""
    a = AA[np.frombuffer(s.encode(), np.uint8)]
    if len(a) < k:
        return np.zeros(0, np.int64)
    win = np.lib.stride_tricks.sliding_window_view(a, k)
    ok = (win >= 0).all(1)
    return np.unique((win[ok] * 20 ** np.arange(k - 1, -1, -1)).sum(1))


def pairs_kmer(lib_codes, lib_wee, reads, k):
    """(read, weefam index, shared distinct K-mers) from sorted (code, weefam) postings."""
    o = np.lexsort((lib_wee, lib_codes))
    code, wee = lib_codes[o], lib_wee[o]
    rr, ww = [], []
    for i, s in enumerate(reads):
        q = kmers(s, k)
        lo, hi = np.searchsorted(code, q), np.searchsorted(code, q, "right")
        n = hi - lo
        if n.sum():
            idx = np.repeat(lo, n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
            rr.append(np.full(len(idx), i))
            ww.append(wee[idx])
    r, w = np.concatenate(rr), np.concatenate(ww)
    u, c = np.unique(r * 1_000_000 + w, return_counts=True)
    keep = c >= 2  # one shared K-mer is chance at these sizes; kept pairs fit on disk
    return u[keep] // 1_000_000, u[keep] % 1_000_000, c[keep].astype(float)


def sweep(name, r, w, sc, n_reads, tw, fam, out):
    """r: read index (>= n_reads: decoy), w: weefam index, sc: score; best threshold per decoy budget."""
    dec = r >= n_reads
    ts = np.unique(sc)
    ds = np.sort(sc[dec])[::-1]
    pos = np.array([len(x) > 0 for x in tw])
    true = np.array([bool(fam[wi] & tw[ri]) if ri < n_reads else False for ri, wi in zip(r, w)])
    for budget in BUDGETS:
        allowed = int(budget * n_reads / 1000)
        # lowest threshold with at most `allowed` decoy hits
        t = ts[0] if len(ds) <= allowed else np.nextafter(ds[allowed], np.inf)
        if budget == 0 and len(ds):
            t = max(t, np.nextafter(ds[0], np.inf))
        sel = (sc >= t) & ~dec
        found = np.zeros(n_reads, bool)
        found[r[sel & true]] = True
        nh = sel.sum()
        out.append(f"{name:8} {budget:6.1f} {t:9.2f} {found[pos].mean():6.3f} {true[sel].sum() / max(nh, 1):8.3f} "
                   f"{len(np.unique(r[sel])) / n_reads:9.3f} {((sc >= t) & dec).sum() * 1000 / n_reads:6.2f}")


def cached(name, fn):
    """(read, weefam, score) arrays for one method, computed once into OUT/name.npz."""
    f = OUT / f"{name}.npz"
    if not f.exists():
        r, w, sc = fn()
        np.savez(f, r=np.asarray(r, np.int32), w=np.asarray(w, np.int32), sc=np.asarray(sc, np.float32))
    z = np.load(f)
    print(f"{name}: {len(z['r']):,} pairs", flush=True)
    return z["r"], z["w"], z["sc"]


def main(_):
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    frag, pick, start = rt.reads(rng)
    n = len(frag)
    import pickle
    t = pickle.load(open(D / "vtree.pkl", "rb"))
    tw = rt.truth(pick, start, t["seg_prof"])
    z = np.load(D / "weefams.chain.npz")
    with pyhmmer.plan7.HMMFile(D / "weefams.hmm") as f:
        hmms = list(f)
    names = [h.name.decode() if isinstance(h.name, bytes) else h.name for h in hmms]
    widx = {int(nm[3:]): i for i, nm in enumerate(names)}
    fam = [set() for _ in hmms]
    for w, p in zip(z["win_wee"], z["profile"]):
        fam[widx[int(w)]].add(int(p))
    allreads = frag + [s[::-1] for s in frag]
    rows = []

    def hmmer():
        blk = pyhmmer.easel.DigitalSequenceBlock(ALPH, [
            pyhmmer.easel.TextSequence(name=str(i).encode(), sequence=s).digitize(ALPH) for i, s in enumerate(allreads)])
        r, w, sc = [], [], []
        for qi, top in enumerate(pyhmmer.hmmsearch(hmms, blk, cpus=max(1, (os.cpu_count() or 2) - 1), T=0, domT=0)):
            cut = hmms[qi].cutoffs.gathering[0]
            for h in top:
                r.append(int(h.name))
                w.append(qi)
                sc.append(h.best_domain.score - cut)  # every domain >= 0 bits, relative to the weefam's cut
        return r, w, sc

    def filt():
        # PSSM 4-mers from the HMMs, diagonal and banded gapped score, no HMMER; kfpfam's high-recall
        # setting (README "Mode A": bar 17, gate 16.5); gapped >= 12 written
        chunk = OUT / "chunk_9_0.hmm"
        if not (OUT / "chunk_9_0.tidx").exists():
            with open(chunk, "wb") as f:
                for h in hmms:
                    h.write(f)
            stages.prep_chunk(argparse.Namespace(chunk=str(chunk), out=str(OUT)))
        faa, pairs = OUT / "reads.faa", OUT / "pairs.tsv"
        faa.write_text("".join(f">{i}\n{s}\n" for i, s in enumerate(allreads)))
        env = dict(os.environ, FILTER_MIN_GAPPED="12")
        subprocess.run([str(sp.FILTER), "join", str(OUT / "kprep_9_0"), str(OUT / "chunk_9_0.tidx"), "17", "16.5",
                        "50000", str(faa), str(pairs)], check=True, capture_output=True, env=env)
        a = np.loadtxt(pairs, dtype=np.float64, usecols=(0, 1, 3), ndmin=2)
        return a[:, 0].astype(int), a[:, 1].astype(int), a[:, 2]

    def kmer(k):
        prot = __import__("json").load(open(D / "proteins.json"))
        seqs = []
        for sh in prot["shards"]:
            seqs += [ln.rstrip("\n") for i, ln in enumerate(open(D / sh["path"])) if i % 2]
        tr = (z["train"] == 1) & (z["core_lo"] > 0)
        codes, wees = [], []
        for wv, p, c0, c1 in zip(z["wee"][tr], z["protein"][tr], z["core_lo"][tr], z["core_hi"][tr]):
            q = kmers(seqs[int(p)][int(c0) - 1:int(c1)], k)  # exact member K-mers: no profile
            codes.append(q)
            wees.append(np.full(len(q), widx[int(wv)]))
        u = np.unique(np.concatenate(codes) * 1_000_000 + np.concatenate(wees))
        print(f"kmer{k}: {len(u):,} postings", flush=True)
        return pairs_kmer(u // 1_000_000, u % 1_000_000, allreads, k)

    for name, fn in [("hmmer", hmmer), ("filter", filt)] + [(f"kmer{k}", lambda k=k: kmer(k)) for k in KS]:
        sweep(name, *cached(name, fn), n, tw, fam, rows)

    print(f"{n:,} reads of {rt.READ} aa (held-out proteins), {n:,} reversed decoys; {len(hmms):,} weefams")
    print(f"{'method':8} {'decoys':>6} {'threshold':>9} {'found':>6} {'true/hit':>8} {'reads hit':>9} {'decoys':>6}")
    print("\n".join(rows))
    print("decoys (2nd column): budget of hits on reversed reads per 1,000; last column: the rate reached")
    (OUT / "report.txt").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main(None)
