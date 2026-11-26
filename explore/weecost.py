"""Per-weefam CPU cost, for the full-scale estimate.

Usage: uv run python explore/weecost.py      # W 50 / step 25 tree (segtree defaults)

Single process, CPU time per step, on nodes of the vertical tree (fixedlen.sample_nodes) and on single
windows (singleton clusters, half of all clusters):
- regions: members and their regions from the occurrences;
- align: FAMSA of <= TRAIN training regions (hull; the weefam build aligns these);
- build: hmmbuild, hand architecture, W columns (includes HMMER's E-value calibration);
- test, regions only: held-out members' regions padded by W/2 each side (the self-recall test);
- test, whole proteins: the same members' full sequences (<= 1000);
- decoys: DECOYS reversed proteins (the decoy guard on GA).
"""

import sys
import time
from pathlib import Path

import numpy as np
import pyfamsa
import pyhmmer

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "phase4"), str(ROOT / "explore")]
import fixedlen as fl  # noqa: E402
import segtree as st  # noqa: E402
from boundaries import ALPH, aligner  # noqa: E402

N_NODES, N_SINGLE, SHORT_DECOYS = 40, 40, 2000
W = st.W


def cpu():
    return time.process_time()


def search(hmm, seqs):
    """CPU-s and the best domain score of every reported sequence."""
    blk = pyhmmer.easel.DigitalSequenceBlock(ALPH, seqs)
    t = cpu()
    hits = pyhmmer.plan7.Pipeline(ALPH, T=0, domT=0, Z=1e9, domZ=1e9).search_hmm(hmm, blk)
    return cpu() - t, np.array([max(d.score for d in h.domains) for h in hits if len(h.domains)])


def main():
    import pickle
    d = pickle.load(open(st.SEG, "rb"))
    segs, occ = d["segs"], d["occ"]
    n = len(segs)
    occ = occ[np.argsort(occ[:, 0], kind="stable")]
    bounds = np.searchsorted(occ[:, 0], np.arange(n + 1))
    nm, seqd = fl.names()
    seqs = [seqd[p] for p in nm]
    dig = [pyhmmer.easel.TextSequence(name=p, sequence=s).digitize(ALPH) for p, s in zip(nm, seqs)]
    rng = np.random.default_rng(2)
    decoys = [pyhmmer.easel.TextSequence(name=f"r{p}", sequence=seqs[p][::-1]).digitize(ALPH)
              for p in rng.choice(len(nm), fl.DECOYS, replace=False)]
    fl.G.update(occ=occ, bounds=bounds)
    V = fl.vtree(segs, occ)
    nodes = fl.sample_nodes(V, n, segs, rng)
    nodes = [nodes[i] for i in rng.choice(len(nodes), N_NODES, replace=False)]
    nodes += [(0.0, [int(w)], {int(w): 0.0}) for w in rng.choice(n, N_SINGLE, replace=False)]
    rows_out = []
    for h, wins, off in nodes:
        t0 = cpu()
        rows = fl.members(wins, occ, bounds)
        tr = sorted((r for r in rows if fl.train(r[0])), key=lambda r: fl.hkey(r[0]))[:fl.MAX_MEMBERS]
        hull = [seqs[p][lo - 1:hi] for p, lo, hi, _ in tr]
        t1 = cpu()
        if len(hull) < 2:
            continue
        msa = aligner().align(
            [pyfamsa.Sequence(f"s{i}".encode(), s.encode()) for i, s in enumerate(hull)])
        t2 = cpu()
        hmm = fl.build_trim(hull, by="re", width=W)  # aligns again; build time = total - align
        t3 = cpu()
        test = [r for r in rows if not fl.train(r[0])][:1000]
        reg = [pyhmmer.easel.TextSequence(name=f"m{i}", sequence=seqs[p][max(lo - 1 - W // 2, 0):hi + W // 2])
               .digitize(ALPH) for i, (p, lo, hi, _) in enumerate(test)]
        full = [dig[p] for p, *_ in test]
        if not reg:
            continue
        # composition-matched short decoys: reversed padded regions of the members (<= SHORT_DECOYS)
        allreg = [seqs[p][max(lo - 1 - W // 2, 0):hi + W // 2] for p, lo, hi, _ in rows][:SHORT_DECOYS]
        short = [pyhmmer.easel.TextSequence(name=f"d{i}", sequence=x[::-1]).digitize(ALPH) for i, x in enumerate(allreg)]
        t_reg, sc = search(hmm, reg)
        t_full, _ = search(hmm, full)
        t_dec, dsc = search(hmm, decoys)
        t_short, ssc = search(hmm, short)
        e = hmm.evalue_parameters
        cuts = {src: fl.balanced_cut(sc, len(rows), e.f_lambda, e.f_tau, ds, nd, 10)[0]
                for src, ds, nd in (("cal", None, 0), ("prot", dsc, len(decoys)), ("short", ssc, len(short)))}
        rows_out.append(dict(single=len(wins) == 1, nwin=len(wins), ntrain=len(hull), ntest=len(test),
                             regions=t1 - t0, align=t2 - t1, build=(t3 - t2) - (t2 - t1), test_regions=t_reg,
                             test_full=t_full, decoys=t_dec, short_decoys=t_short, nshort=len(short), cuts=cuts,
                             topdec=max(dsc, default=0.0), topshort=max(ssc, default=0.0)))
        del msa
    cut_report(rows_out)
    print(f"W {W}: {len(rows_out)} weefams timed (CPU-s, single process)")
    keys = ("regions", "align", "build", "test_regions", "test_full", "decoys", "short_decoys")
    print(f"{'':10} {'n':>3} {'train':>5} {'test':>5} " + " ".join(f"{k:>12}" for k in keys))
    for lab, sel in (("nodes", False), ("singletons", True)):
        b = [r for r in rows_out if r["single"] == sel]
        print(f"{lab:10} {len(b):3} {np.median([r['ntrain'] for r in b]):5.0f} {np.median([r['ntest'] for r in b]):5.0f} "
              + " ".join(f"{np.mean([r[k] for r in b]):12.3f}" for k in keys))


def cut_report(rows_out):
    c = np.array([[r["cuts"]["cal"], r["cuts"]["prot"], r["cuts"]["short"]] for r in rows_out])
    print(f"balanced cut (c = 10) median: calibration only {np.median(c[:, 0]):.1f}, + {fl.DECOYS:,} reversed "
          f"proteins {np.median(c[:, 1]):.1f}, + reversed member regions {np.median(c[:, 2]):.1f} bits; "
          f"|prot - cal| median {np.median(abs(c[:, 1] - c[:, 0])):.2f}, max {abs(c[:, 1] - c[:, 0]).max():.2f}; "
          f"|short - cal| median {np.median(abs(c[:, 2] - c[:, 0])):.2f}, max {abs(c[:, 2] - c[:, 0]).max():.2f}")
    print(f"top decoy score median: proteins {np.median([r['topdec'] for r in rows_out]):.1f}, "
          f"member regions {np.median([r['topshort'] for r in rows_out]):.1f} "
          f"(median {np.median([r['nshort'] for r in rows_out]):.0f} regions)")


if __name__ == "__main__":
    main()
