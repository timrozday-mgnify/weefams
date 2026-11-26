"""Phase 4: trimming and splitting, scored against Pfam domain boundaries (no structure).

Usage: uv run python phase4/boundaries.py build      # test models + true boundaries
       uv run python phase4/boundaries.py search     # models x whole MGnify proteins
       uv run python phase4/boundaries.py evaluate
       uv run python phase4/boundaries.py selftest

Test models (data/phase4/):
- trim: each phase-0 seed rebuilt from <= 100 of its member regions extended by FLANK residues of
  the protein on each side (FAMSA, hmmbuild --fast symfrac 0.5). The truth is the
  model columns of the Pfam envelope: the median over members of the column of the envelope's
  first and last residue (hmmalign).
- split: proteins with two adjacent chosen-family GA domains A then B (linker <= 50 aa), >= 25
  proteins per (A, B): <= 100 of them, region from A's start to B's end. The truth is the column
  between A's last and B's first residue.

Predictions use only hits of each model on whole proteins (5.09 M, domain E <= 1e-5):
- support: keep the columns of the best segment of (fraction of hits covering the column - 0.5),
  i.e. the stretch most hits cover;
- endpoints: start and end where hits' alignments most often start and end (+-2 columns),
  searched in the first and last half of the model;
- split: the interior column (20-80% of the model) where most hit alignments end or start; its
  share of all hits is the split score.
"""

import argparse
import csv
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyfamsa
import pyhmmer

ROOT = Path(__file__).resolve().parents[1]
P0, OUT = ROOT / "data/phase0", ROOT / "data/phase4"
SAMPLE = ROOT / "data/mgnify/head.faa"
ALPH = pyhmmer.easel.Alphabet.amino()
FLANK, PER, MIN_PAIR = 50, 100, 25


def read_sto_names(path):
    return list(dict.fromkeys(ln.split()[0] for ln in open(path)
                              if ln.strip() and not ln.startswith(("#", "//"))))


def proteins(wanted):
    """Sequences of the wanted protein ids from the sample FASTA."""
    out, name, buf = {}, None, []
    for ln in open(SAMPLE):
        if ln.startswith(">"):
            if name in wanted:
                out[name] = "".join(buf)
            name, buf = ln[1:].split()[0], []
        else:
            buf.append(ln.strip())
    if name in wanted:
        out[name] = "".join(buf)
    return out


def column_map(row):
    """Residue index (0-based) -> match column (0-based) for one hmmalign row."""
    m, res, col = {}, 0, 0
    for ch in row:
        if ch.isupper():
            m[res] = col
            res += 1
            col += 1
        elif ch.islower():
            res += 1
        elif ch == "-":
            col += 1
    return m


def model_columns(hmm, seqs, marks):
    """For each mark index k, the median match column of residue marks[i][k] over sequences
    (nearest matched residue inward when the residue itself is an insert)."""
    block = pyhmmer.easel.DigitalSequenceBlock(ALPH, [
        pyhmmer.easel.TextSequence(name=f"{i}".encode(), sequence=s).digitize(ALPH)
        for i, s in enumerate(seqs)])
    msa = pyhmmer.hmmer.hmmalign(hmm, block)
    keep = [i for i, c in enumerate(msa.reference) if c not in ".-~"]
    rows = ["".join(r[i] if i in set(keep) else r[i].lower() for i in range(len(r)))
            for r in msa.alignment]
    cols = [[] for _ in marks[0]]
    for row, mk in zip(rows, marks):
        cm = column_map(row)
        for k, (pos, step) in enumerate(mk):
            p = pos
            while p not in cm and 0 <= p < len(row):
                p += step
            if p in cm:
                cols[k].append(cm[p])
    return [float(np.median(c)) if c else np.nan for c in cols]


def aligner():
    """FAMSA without refinement: pyfamsa 0.7.0 segfaults intermittently in CFAMSA::RefineAlignment
    (macOS crash reports, 2026-11-11), and a dead pool worker hung the build stage. ponytail: turn
    refinement back on if a fixed pyfamsa no longer crashes."""
    return pyfamsa.Aligner(threads=1, refine=False)


def build_model(seqs):
    msa = aligner().align(
        [pyfamsa.Sequence(f"s{i}".encode(), s.encode()) for i, s in enumerate(seqs)])
    text = pyhmmer.easel.TextMSA(name=b"m", sequences=[
        pyhmmer.easel.TextSequence(name=m.id, sequence=m.sequence.decode()) for m in msa])
    b = pyhmmer.plan7.Builder(ALPH, architecture="fast", symfrac=0.5)
    hmm, _, _ = b.build_msa(text.digitize(ALPH), pyhmmer.plan7.Background(ALPH))
    return hmm


def build(_a):
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    members = {r["region"] for r in csv.DictReader(open(P0 / "members.tsv"), delimiter="\t")}
    seeds = list(csv.DictReader(open(P0 / "seeds.tsv"), delimiter="\t"))
    trim_sets = []
    for s in seeds:
        names = [n for n in read_sto_names(P0 / "round1_msa" / f"{s['seed']}.sto") if n in members]
        names = [names[i] for i in sorted(rng.permutation(len(names))[:PER])]
        trim_sets.append((s["seed"], s["top_family"], names))
    doms = defaultdict(list)
    for r in csv.DictReader(open(P0 / "domains.tsv"), delimiter="\t"):
        doms[r["protein"]].append((int(r["env_from"]), int(r["env_to"]), r["acc"]))
    pairs = defaultdict(list)
    for p, ds in doms.items():
        ds.sort()
        for (a1, b1, f1), (a2, b2, f2) in zip(ds, ds[1:]):
            if f1 != f2 and 0 <= a2 - b1 <= 50:
                pairs[(f1, f2)].append((p, a1, b1, a2, b2))
    split_sets = []
    for k, v in sorted(pairs.items()):
        if len(v) >= MIN_PAIR:
            idx = sorted(rng.permutation(len(v))[:PER])
            split_sets.append((k, [v[i] for i in idx]))
    wanted = {n.rsplit("/", 1)[0] for _, _, ns in trim_sets for n in ns}
    wanted |= {x[0] for _, v in split_sets for x in v}
    seq = proteins(wanted)
    print(f"{len(trim_sets)} trim sets, {len(split_sets)} split sets, {len(seq):,} proteins", flush=True)
    models, info = [], []
    for sid, fam, names in trim_sets:
        seqs, marks = [], []
        for n in names:
            p, rg = n.rsplit("/", 1)
            a, b = map(int, rg.split("-"))
            s = seq[p]
            lo, hi = max(1, a - FLANK), min(len(s), b + FLANK)
            seqs.append(s[lo - 1:hi])
            marks.append([(a - lo, +1), (b - lo, -1)])  # envelope's first and last residue
        if len(seqs) < 10:
            continue
        hmm = build_model(seqs)
        start, end = model_columns(hmm, seqs, marks)
        hmm.name = f"trim_{sid}"
        models.append(hmm)
        info.append({"name": hmm.name, "kind": "trim", "family": fam, "M": hmm.M,
                     "true": (start, end), "n_seqs": len(seqs)})
    for (fa, fb), v in split_sets:
        seqs, marks = [], []
        for p, a1, b1, a2, b2 in v:
            s = seq[p][a1 - 1:b2]
            seqs.append(s)
            marks.append([(b1 - a1, -1), (a2 - a1, +1)])  # A's last, B's first residue
        hmm = build_model(seqs)
        ea, sb = model_columns(hmm, seqs, marks)
        hmm.name = f"split_{fa}_{fb}"
        models.append(hmm)
        info.append({"name": hmm.name, "kind": "split", "family": (fa, fb), "M": hmm.M,
                     "true": ((ea + sb) / 2,), "true_parts": (ea, sb), "n_seqs": len(seqs)})
    with open(OUT / "models.hmm", "wb") as f:
        for h in models:
            h.write(f)
    pickle.dump(info, open(OUT / "info.pkl", "wb"))
    print(f"{len(models)} models written")


def search(a):
    with pyhmmer.plan7.HMMFile(OUT / "models.hmm") as f:
        hmms = list(f)
    with pyhmmer.easel.SequenceFile(SAMPLE, digital=True, alphabet=ALPH) as f:
        targets = f.read_block()
    z = len(targets)
    print(f"{len(hmms)} models x {z:,} proteins", flush=True)
    res = {}
    for hits in pyhmmer.hmmsearch(hmms, targets, cpus=a.cpus, E=1e-5, domE=1e-5, Z=z, domZ=z):
        ends = [(d.alignment.hmm_from, d.alignment.hmm_to) for h in hits for d in h.domains
                if d.i_evalue <= 1e-5]
        res[hits.query.name] = np.array(ends, np.int32).reshape(-1, 2)
    pickle.dump(res, open(OUT / "hits.pkl", "wb"))
    print(f"median hit domains per model {np.median([len(v) for v in res.values()]):.0f}")


def support_trim(ends, M):
    """Best segment of (coverage fraction - 0.5); columns 1-based. Returns (start, end)."""
    cov = np.zeros(M + 2)
    for a, b in ends:
        cov[a] += 1
        cov[b + 1] -= 1
    frac = np.cumsum(cov)[1:M + 1] / max(len(ends), 1)
    x = frac - 0.5
    best, cur, s0, bs, be = -np.inf, 0.0, 0, 0, M - 1
    for i, v in enumerate(x):
        if cur <= 0:
            cur, s0 = v, i
        else:
            cur += v
        if cur > best:
            best, bs, be = cur, s0, i
    return bs + 1, be + 1


def endpoint_trim(ends, M, w=2):
    st = np.bincount(ends[:, 0], minlength=M + 2)[: M + 1]
    en = np.bincount(ends[:, 1], minlength=M + 2)[: M + 1]
    tri = np.r_[np.arange(1, w + 2), np.arange(w, 0, -1)].astype(float)  # peaks stay centred
    smooth = lambda c: np.convolve(c, tri, "same")  # noqa: E731
    s, e = smooth(st), smooth(en)
    half = M // 2
    return int(np.argmax(s[: half + 1])), int(half + np.argmax(e[half:]))


def split_point(ends, M, w=3):
    """Interior column where most alignments end (just before) or start (just after)."""
    c = np.zeros(M + 2)
    for a, b in ends:
        if 1 < a <= M:
            c[a - 1] += 1  # a start at a puts a boundary between a-1 and a
        if 1 <= b < M:
            c[b] += 1
    c = np.convolve(c, np.r_[np.arange(1, w + 2), np.arange(w, 0, -1)].astype(float), "same")
    lo, hi = int(0.2 * M), int(0.8 * M)
    k = lo + int(np.argmax(c[lo:hi + 1]))
    return k + 0.5, c[k] / (w + 1) / max(len(ends), 1)


def evaluate(_a):
    info = pickle.load(open(OUT / "info.pkl", "rb"))
    hits = pickle.load(open(OUT / "hits.pkl", "rb"))
    rows = defaultdict(list)
    scores = []
    for m in info:
        ends, M = hits.get(m["name"], np.zeros((0, 2), int)), m["M"]
        if len(ends) < 10 or any(np.isnan(x) for x in m["true"]):
            rows["skipped"].append(m["name"])
            continue
        sp, share = split_point(ends, M)
        scores.append((m["kind"] == "split", share))
        if m["kind"] == "trim":
            ts, te = m["true"]
            ts, te = ts + 1, te + 1  # to 1-based columns
            for tag, (ps, pe) in (("untrimmed", (1, M)), ("support", support_trim(ends, M)),
                                  ("endpoints", endpoint_trim(ends, M))):
                rows[tag].append((abs(ps - ts), abs(pe - te)))
            rows["flank_cols"].append((ts - 1, M - te))
        else:
            rows["split"].append(abs(sp - (m["true"][0] + 1)))
    print(f"models scored: trim {len(rows['untrimmed'])}, split {len(rows['split'])}, "
          f"skipped (< 10 hits or no truth) {len(rows['skipped'])}")
    fc = np.array(rows["flank_cols"])
    print(f"trim test: model columns outside the Pfam envelope, median start {np.median(fc[:, 0]):.0f} "
          f"/ end {np.median(fc[:, 1]):.0f}")
    for tag in ("untrimmed", "support", "endpoints"):
        e = np.array(rows[tag], float)
        allv = e.ravel()
        print(f"  {tag:10} boundary error median {np.median(allv):.1f} columns "
              f"(start {np.median(e[:, 0]):.1f}, end {np.median(e[:, 1]):.1f}); "
              f"<= 10: {(allv <= 10).mean():.3f}; p90 {np.quantile(allv, .9):.0f}")
    se = np.array(rows["split"])
    print(f"split test: split-point error median {np.median(se):.1f} columns; <= 10: {(se <= 10).mean():.3f}")
    y = np.array([s for s, _ in scores])
    x = np.array([v for _, v in scores])
    auc = (x[y][:, None] > x[~y][None]).mean() + 0.5 * (x[y][:, None] == x[~y][None]).mean()
    print(f"split detection (interior endpoint share): AUC two-domain vs single-domain models {auc:.3f}; "
          f"median share {np.median(x[y]):.3f} vs {np.median(x[~y]):.3f}")
    for thr in (0.1, 0.2, 0.3):
        print(f"  share >= {thr}: two-domain models flagged {(x[y] >= thr).mean():.3f}, "
              f"single-domain flagged {(x[~y] >= thr).mean():.3f}")


def selftest(_a):
    assert column_map("AB-c.D") == {0: 0, 1: 1, 3: 3}, column_map("AB-c.D")
    ends = np.array([[5, 20]] * 8 + [[1, 30]] * 2)
    assert support_trim(ends, 30) == (5, 20), support_trim(ends, 30)
    assert endpoint_trim(ends, 30) == (5, 20), endpoint_trim(ends, 30)
    sp, share = split_point(np.array([[1, 15]] * 5 + [[16, 30]] * 5), 30)
    assert abs(sp - 15.5) <= 1 and share > 0.5, (sp, share)
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "search", "evaluate", "selftest"])
    ap.add_argument("--cpus", type=int, default=12)
    a = ap.parse_args()
    {"build": build, "search": search, "evaluate": evaluate, "selftest": selftest}[a.mode](a)


if __name__ == "__main__":
    main()
