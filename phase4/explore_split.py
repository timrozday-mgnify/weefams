"""Phase 4 exploration: two more sequence-only signals for splitting (and trimming).

Usage: uv run python phase4/explore_split.py {bimodal,library,candidates}

- bimodal: partial hits. For each candidate split k, left-only hits end before k + 5 and
  start in the first 20% of the model; right-only start after k - 5 and end in the last 20%.
  Score = min(left-only, right-only) / all hits, maximised over k in 20-80% of the model.
- library: each test model's consensus searched with the phase-2 refined leaf models (the
  seeds; a trim model's own seed excluded). Domain hits (i-E <= 1e-3, >= 30 columns) give
  segments on the consensus = model columns. Split if two hits from different seeds overlap
  by < 10 columns; split point between them. Trim to the span of the best hit.
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pyhmmer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phase4"))
from boundaries import ALPH, OUT  # noqa: E402

LEAVES = ROOT / "data/phase2_refined/nodes.hmm"


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def bimodal(info, hits):
    sc, err, lab = [], [], []
    for m in info:
        ends, M = hits[m["name"]], m["M"]
        best, bk = 0.0, None
        for k in range(int(0.2 * M), int(0.8 * M) + 1):
            left = ((ends[:, 1] <= k + 5) & (ends[:, 0] <= 0.2 * M)).sum()
            right = ((ends[:, 0] >= k - 5) & (ends[:, 1] >= 0.8 * M)).sum()
            v = min(left, right) / len(ends)
            if v > best:
                best, bk = v, k
        sc.append(best)
        lab.append(m["kind"] == "split")
        if m["kind"] == "split" and bk is not None:
            err.append(abs(bk + 0.5 - (m["true"][0] + 1)))
    sc, lab = np.array(sc), np.array(lab)
    print(f"bimodal partial hits: AUC {auc(sc[lab], sc[~lab]):.3f}; median score {np.median(sc[lab]):.3f} "
          f"(two-domain) vs {np.median(sc[~lab]):.3f}; split error median {np.median(err):.1f}, "
          f"<= 10 {np.mean(np.array(err) <= 10):.3f}")
    for thr in (0.02, 0.05, 0.1):
        print(f"  score >= {thr}: two-domain flagged {(sc[lab] >= thr).mean():.3f}, "
              f"single-domain flagged {(sc[~lab] >= thr).mean():.3f}")


def library(info):
    with pyhmmer.plan7.HMMFile(OUT / "models.hmm") as f:
        tests = list(f)
    with pyhmmer.plan7.HMMFile(LEAVES) as f:
        leaves = list(f)[:789]
    seeds = pickle.load(open(ROOT / "data/phase2_refined/tree.pkl", "rb"))["meta"]["seeds"]
    cons = pyhmmer.easel.DigitalSequenceBlock(ALPH, [
        pyhmmer.easel.TextSequence(name=h.name.encode() if isinstance(h.name, str) else h.name,
                                   sequence=h.consensus.upper()).digitize(ALPH) for h in tests])
    segs = {h.name if isinstance(h.name, str) else h.name.decode(): [] for h in tests}
    for k, hits in enumerate(pyhmmer.hmmsearch(leaves, cons, cpus=12, E=1e-3, domE=1e-3, Z=len(cons))):
        for h in hits:
            for d in h.domains:
                if d.i_evalue <= 1e-3 and d.env_to - d.env_from + 1 >= 30:
                    segs[h.name].append((d.score, d.env_from, d.env_to, seeds[k]))
    lab, flag, err, trim = [], [], [], []
    for m in info:
        own = m["name"].removeprefix("trim_") if m["kind"] == "trim" else None
        s = sorted((x for x in segs[m["name"]] if x[3] != own), reverse=True)
        split = None
        for i in range(len(s)):
            for j in range(i + 1, len(s)):
                a, b = sorted([s[i], s[j]], key=lambda x: x[1])
                if a[3] != b[3] and a[2] - b[1] < 10:
                    split = (a[2] + b[1]) / 2
                    break
            if split is not None:
                break
        lab.append(m["kind"] == "split")
        flag.append(split is not None)
        if m["kind"] == "split" and split is not None:
            err.append(abs(split - (m["true"][0] + 1)))
        if m["kind"] == "trim" and s:
            ts, te = m["true"][0] + 1, m["true"][1] + 1
            trim += [abs(s[0][1] - ts), abs(s[0][2] - te)]
    lab, flag = np.array(lab), np.array(flag)
    n_hit = sum(1 for m in info if m["kind"] == "trim" and any(
        x[3] != m["name"].removeprefix("trim_") for x in segs[m["name"]]))
    print(f"library scan: split flagged in {flag[lab].mean():.3f} of two-domain models, "
          f"{flag[~lab].mean():.3f} of single-domain; split error median {np.median(err):.1f}, "
          f"<= 10 {np.mean(np.array(err) <= 10):.3f} (n {len(err)})")
    t = np.array(trim)
    print(f"library trim (best other-seed hit's span): {n_hit} of {(~lab).sum()} trim models have a hit; "
          f"error median {np.median(t):.1f}, <= 10 {(t <= 10).mean():.3f}")


def main():
    info = pickle.load(open(OUT / "info.pkl", "rb"))
    if sys.argv[1] == "bimodal":
        bimodal(info, pickle.load(open(OUT / "hits.pkl", "rb")))
    elif sys.argv[1] == "library":
        library(info)


if __name__ == "__main__":
    main()


def candidates(info):
    """Library = the flanked/fused test models themselves: no domain-shaped (Pfam) models.

    Each candidate's consensus is searched with every other candidate. Split X if two partners
    P, Q align to disjoint segments of X (overlap < 10 columns, each >= 40 columns) and P and Q
    are not similar to each other (neither hits the other's consensus). Trim X to where partner
    alignments agree: the innermost quartile of partner segment starts and ends.
    """
    with pyhmmer.plan7.HMMFile(OUT / "models.hmm") as f:
        tests = list(f)
    names = [h.name for h in tests]
    cons = pyhmmer.easel.DigitalSequenceBlock(ALPH, [
        pyhmmer.easel.TextSequence(name=h.name.encode(), sequence=h.consensus.upper()).digitize(ALPH)
        for h in tests])
    segs = {n: [] for n in names}
    for k, hits in enumerate(pyhmmer.hmmsearch(tests, cons, cpus=12, E=1e-3, domE=1e-3, Z=len(cons))):
        for h in hits:
            if h.name == names[k]:
                continue
            for d in h.domains:
                if d.i_evalue <= 1e-3 and d.env_to - d.env_from + 1 >= 40:
                    segs[h.name].append((d.score, d.env_from, d.env_to, names[k]))
    similar = {(x[3], n) for n, ss in segs.items() for x in ss}  # partner x[3] hits n
    lab, flag, err, trim = [], [], [], {"median": [], "innermost quartile": []}
    for m in info:
        s = sorted(segs[m["name"]], reverse=True)
        split = None
        for i in range(len(s)):
            for j in range(i + 1, len(s)):
                a, b = sorted([s[i], s[j]], key=lambda x: x[1])
                if a[2] - b[1] < 10 and (a[3], b[3]) not in similar and (b[3], a[3]) not in similar:
                    split = (a[2] + b[1]) / 2
                    break
            if split is not None:
                break
        lab.append(m["kind"] == "split")
        flag.append(split is not None)
        if m["kind"] == "split" and split is not None:
            err.append(abs(split - (m["true"][0] + 1)))
        if m["kind"] == "trim" and len(s) >= 3:
            st, en = np.array([x[1] for x in s]), np.array([x[2] for x in s])
            ts, te = m["true"][0] + 1, m["true"][1] + 1
            trim["median"] += [abs(np.median(st) - ts), abs(np.median(en) - te)]
            trim["innermost quartile"] += [abs(np.quantile(st, .75) - ts), abs(np.quantile(en, .25) - te)]
    lab, flag = np.array(lab), np.array(flag)
    print(f"candidate scan (no domain-shaped models): split flagged {flag[lab].mean():.3f} of two-domain, "
          f"{flag[~lab].mean():.3f} of single-domain; split error median {np.median(err):.1f}, "
          f"<= 10 {np.mean(np.array(err) <= 10):.3f} (n {len(err)})")
    for k, v in trim.items():
        v = np.array(v)
        print(f"  trim to partner {k}: error median {np.median(v):.1f}, <= 10 {(v <= 10).mean():.3f} "
              f"(n models {len(v) // 2})")
    return segs


if __name__ == "__main__" and sys.argv[1] == "candidates":
    candidates(pickle.load(open(OUT / "info.pkl", "rb")))
