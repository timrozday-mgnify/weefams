"""Read-level test of weefam libraries: fixed 50 columns, variable width, and the free-length hull.

Usage: uv run python explore/readtest.py build     # disabled: built 2026-11-12 with the pre-adoption code
       uv run python explore/readtest.py search    # reads, truth, hits, report
       READ_AA=33 LIBS=fixed,hull+25E uv run python explore/readtest.py search   # other read lengths

Libraries: the production wbuild (same candidates, members, balanced cut, self-recall test and
fallback to children), with only the column rule changed:
- fixed: the 50 most informative contiguous match columns (production);
- var: the best segment of (information - 0.59 bits), widened to 50 or cut to VMAX;
- hull: every match column (symfrac 0.5): the trim-after-merge profile, length free;
- each also with 25 residues of context on each side of the training members ("+25"): without it
  the members are the windows' occurrences, and no rule can make a profile longer than ~50.

Reads: one 50-aa fragment (a 150-nt read in its coding frame, no errors) from each of N_READS
held-out proteins (the hash half no weefam trains on), and each fragment reversed as a decoy.
Truth, the same for every library, at family level: fragment f is a true hit for initial profile P
if an occurrence of one of P's windows (round-0 search) overlaps f by >= 25 residues; a hit
(f, weefam) is true if one of the weefam's windows comes from such a profile. (Window-level truth
counted a longer weefam's hits in the neighbouring windows of its own family as wrong.) Truth is incomplete (homologs the initial profiles missed count as
false), so decoy hits are the clean false-positive measure. Scoring: HMMER at each profile's own
cut (kfpfam's scoring stage, without its k-mer pre-filter).
"""

import argparse
import multiprocessing as mp
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pyhmmer

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "phase4"), str(ROOT / "segjoin")]
import stages  # noqa: E402
import weefams as wf  # noqa: E402
from boundaries import ALPH  # noqa: E402

SRC = ROOT / "data" / "weefams"
OUT = ROOT / "data" / "readtest"
VMAX = 100
ERE = 1.1  # bits per column: the 50-column default build's median
# name: (training context per side, width); context 0 = the windows' occurrences only (production)
WIDTHS = {"fixed": (0, 50), "var": (0, (50, VMAX)), "hull": (0, None),
          "fixed+25": (25, 50), "var75+25": (25, (50, 75)), "var100+25": (25, (50, 100)), "hull+25": (25, None),
          "v30-50": (0, (30, 50)), "v30-75+25": (25, (30, 75)), "v30-100+25": (25, (30, 100)),
          # R: cut and self-recall on read-length fragments of the members, not whole members
          "fixedR": (0, 50, True), "v30-75+25R": (25, (30, 75), True), "v30-100+25R": (25, (30, 100), True),
          "hull+25R": (25, None, True),
          # E: the cut from the false-positive bound alone (E_FP expected over Z_CUT; no member term, so
          # no length the members are scored at); self-recall on read fragments as R
          "fixedE": (0, 50, "E"), "v30-75+25E": (25, (30, 75), "E"), "v30-100+25E": (25, (30, 100), "E"),
          "hull+25E": (25, None, "E"), "production": None,
          # I: as E, built with a fixed per-column information target (hmmbuild --ere ERE) instead of
          # HMMER's default, which holds a model's total near ~55 bits and so thins long models
          "fixedEI": (0, 50, "E", ERE), "v30-75+25EI": (25, (30, 75), "E", ERE), "hull+25EI": (25, None, "E", ERE)}
E_FP = 0.01
N_READS = 100_000
READ = int(os.environ.get("READ_AA", 50))     # fragment length (search only; R libraries are cut at 50)
MIN_OV = READ // 2
LINK = ("vtree.pkl", "wnodes.npy", "wsample.npz", "proteins.json")


def read_scores(orig):
    """region_scores on one READ-residue fragment of each member, centred at a point of its span
    chosen from the sequence (deterministic): the cut and self-recall in read units."""
    def f(hmm, regions):
        frags = []
        for s, a, b in regions:
            r = np.random.default_rng(len(s) * 7919 + a)
            c = int(r.integers(a, b + 1))
            s0 = int(np.clip(c - READ // 2, 1, max(1, len(s) - READ + 1)))
            fr = s[s0 - 1:s0 - 1 + READ]
            frags.append((fr, 1, len(fr)))
        return orig(hmm, frags)
    return f


def build(_):
    raise SystemExit("the libraries in data/readtest/ were built before the winning variant became production "
                     "(2026-11-12; stages.TRAIN_PAD, weefams.BUILD_KW and the balanced cut patches are gone); "
                     "'production' links to data/weefams. search still runs.")
    orig, orig_rs, orig_bc = wf.build_trim, wf.region_scores, wf.balanced_cut

    def e_cut(train_best, n_members, lam, tau, *a, z=wf.Z_CUT, **k):  # noqa: ARG001
        return float(tau + np.log(z / E_FP) / lam), E_FP
    for name, (pad, width, *rd) in WIDTHS.items():
        ere = rd[1:]
        rd = rd[:1]
        d = OUT / name
        if (d / "weefams.hmm").exists():
            continue
        stages.TRAIN_PAD = pad
        wf.region_scores = read_scores(orig_rs) if rd else orig_rs
        wf.balanced_cut = e_cut if rd == ["E"] else orig_bc
        wf.BUILD_KW = {"ere": ere[0]} if ere else {}
        d.mkdir(parents=True, exist_ok=True)
        for f in [*LINK, *(x.name for x in SRC.glob("wmembers_*_*.pkl"))]:
            if not (d / f).exists():
                (d / f).symlink_to(SRC / f)
        wf.build_trim = lambda seqs, by="re", width=50, _w=width: orig(seqs, by=by, width=_w)  # noqa: ARG005
        batches = len(list(SRC.glob("wmembers_0_*.pkl")))
        for b in range(batches):  # forked workers inherit the patched build_trim
            stages.wbuild(argparse.Namespace(dir=str(d), batch=b, of=batches, c=wf.COST_C, z=wf.Z_CUT))
        stages.wcollect(argparse.Namespace(dir=str(d)))
    wf.build_trim, wf.region_scores, wf.balanced_cut = orig, orig_rs, orig_bc
    wf.BUILD_KW = {}
    stages.TRAIN_PAD = 0


def reads(rng):
    """(fragments, source protein ids, fragment start (1-based)) from held-out proteins >= READ aa."""
    prot = __import__("json").load(open(SRC / "proteins.json"))
    seqs = []
    for sh in prot["shards"]:
        seqs += [ln.rstrip("\n") for i, ln in enumerate(open(SRC / sh["path"])) if i % 2]
    p = np.arange(len(seqs))
    ok = ~wf.is_train(p) & (np.array([len(s) for s in seqs]) >= READ)
    pick = np.sort(rng.choice(p[ok], N_READS, replace=False))
    start = np.array([rng.integers(1, len(seqs[i]) - READ + 2) for i in pick])
    frag = [seqs[i][s - 1:s - 1 + READ] for i, s in zip(pick, start)]
    return frag, pick, start


def truth(pick, start, seg_prof):
    """Per fragment index, the set of initial profiles with an occurrence overlapping it by >= MIN_OV."""
    occ = np.concatenate([np.load(f) for f in sorted(SRC.glob("occ_0_*_*.npy"))]).astype(np.int64)
    idx = np.full(int(occ[:, 1].max()) + 1, -1, np.int64)
    idx[pick] = np.arange(len(pick))
    occ = occ[idx[occ[:, 1]] >= 0]
    fi = idx[occ[:, 1]]
    f0 = start[fi]
    ov = np.minimum(occ[:, 3], f0 + READ - 1) - np.maximum(occ[:, 2], f0) + 1
    t = [set() for _ in pick]
    for i, w in zip(fi[ov >= MIN_OV], occ[ov >= MIN_OV, 0]):
        t[i].add(int(seg_prof[w]))
    return t


def search(_):
    rng = np.random.default_rng(0)
    frag, pick, start = reads(rng)
    t = pickle.load(open(SRC / "vtree.pkl", "rb"))
    tw = truth(pick, start, t["seg_prof"])
    n, ann = t["n"], t["ann"]
    seqs = [pyhmmer.easel.TextSequence(name=f"f{i}".encode(), sequence=s).digitize(ALPH) for i, s in enumerate(frag)]
    seqs += [pyhmmer.easel.TextSequence(name=f"r{i}".encode(), sequence=s[::-1]).digitize(ALPH) for i, s in enumerate(frag)]
    block = pyhmmer.easel.DigitalSequenceBlock(ALPH, seqs)
    pos = np.array([len(x) > 0 for x in tw])
    print(f"{N_READS:,} fragments of {READ} aa from held-out proteins; {pos.mean():.3f} overlap an occurrence "
          f"of the initial profiles (>= {MIN_OV} residues); {N_READS:,} reversed decoys")
    hdr = (f"{'library':10} {'profiles':>8} {'len med':>7} {'p10-p90':>9} {'found':>6} {'reads hit':>9} "
           f"{'true/hit':>8} {'wrong fam':>9} {'no truth':>8} {'decoys':>6}")
    print(hdr)
    stats = []
    only = os.environ.get("LIBS", "").split(",") if os.environ.get("LIBS") else list(WIDTHS)
    for name in only:
        with pyhmmer.plan7.HMMFile(OUT / name / "weefams.hmm") as f:
            hmms = list(f)
        wins = {h.name: {int(t["seg_prof"][w]) for w in stages._leaves(int(h.name[3:]), n, ann)} for h in hmms}
        hit = [set() for _ in frag]
        dec = 0
        for top in pyhmmer.hmmsearch(hmms, block, cpus=max(1, (os.cpu_count() or 2) - 1), bit_cutoffs="gathering"):
            q = top.query.name
            for h in top.included:
                if h.name[0:1] == b"r":
                    dec += 1
                else:
                    hit[int(h.name[1:])].add(q)
        tp = wrong = none = 0
        found = 0
        for i in range(len(frag)):
            ok = {q for q in hit[i] if wins[q] & tw[i]}
            tp += len(ok)
            if tw[i]:
                found += bool(ok)
                wrong += len(hit[i]) - len(ok)
            else:
                none += len(hit[i])
        nh = tp + wrong + none
        M = np.array([h.M for h in hmms])
        rows = [ln.rstrip("\n").split("\t") for ln in open(OUT / name / "weefams.tsv")]
        acc = np.array([r[rows[0].index("accepted")] == "True" for r in rows[1:]])
        rec = np.array([float(r[rows[0].index("recall")]) for r in rows[1:]])
        mm = np.array([int(r[rows[0].index("M")]) for r in rows[1:]])
        built = mm > 0
        rej = built & ~acc
        short = acc & (mm < 50)
        stats.append(f"{name:10} built {built.sum():,}: accepted {acc.sum():,}, median self-recall {np.median(rec[acc]):.2f}; "
                     f"rejected {rej.sum():,} (median M {np.median(mm[rej]) if rej.any() else 0:.0f}, recall "
                     f"{np.median(rec[rej]) if rej.any() else 0:.2f}); accepted < 50 columns {short.sum():,} "
                     f"(median M {np.median(mm[short]) if short.any() else 0:.0f}, recall {np.median(rec[short]) if short.any() else 0:.2f})")
        per_k = 1000 / N_READS
        print(f"{name:10} {len(hmms):8,} {np.median(M):7.0f} {np.percentile(M, 10):4.0f}-{np.percentile(M, 90):<4.0f} "
              f"{found / pos.sum():6.3f} {np.mean([bool(x) for x in hit]):9.3f} {tp / max(nh, 1):8.3f} "
              f"{wrong * per_k:9.1f} {none * per_k:8.1f} {dec * per_k:6.2f}")
    print("found: share of fragments with truth hit by a true weefam; reads hit: share of all fragments hit; "
          "true/hit: true share of hits; wrong fam / no truth / decoys: hits per 1,000 fragments that are not "
          "true, on fragments with other truth / with none / reversed")
    print("\n".join(stats))


if __name__ == "__main__":
    mp.set_start_method("fork", force=True)
    {"build": build, "search": search}[sys.argv[1]](None)
