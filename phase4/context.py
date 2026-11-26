"""Phase 4: why do split-site metrics fail? Context diversity, natural and constructed.

Usage: uv run python phase4/context.py natural      # accuracy vs single-domain occurrences
       uv run python phase4/context.py mixed         # constructed pools, then site metrics

natural: for each two-domain model (A, B), the sample proteins with A and no B (A-only) and B
and no A (B-only), from the phase-0 GA domains; per-model endpoint-metric accuracy (within-model
AUC, argmax error) from the existing pools, binned by min(A-only, B-only).

mixed: for each pair, pools of N_POOL proteins: A-B proteins (with A then B adjacent) plus a
fraction f of single-domain proteins (half A-only, half B-only), f in FRACS. The pair's model is
searched against each pool (E <= 10, Z = the full sample). The same per-column metrics as
sitemetrics.py are scored against the true split site. Also: the share of single-domain proteins
the A-B model hits at all, and where their alignments stop relative to the true site.
"""

import csv
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyhmmer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phase4"))
from boundaries import ALPH, OUT, P0, proteins  # noqa: E402
from sitemetrics import BG, metrics, truncated  # noqa: E402

N_POOL, FRACS, Z = 600, (0.0, 0.1, 0.25, 0.5), 5_092_355


def domain_sets():
    doms = defaultdict(list)
    for r in csv.DictReader(open(P0 / "domains.tsv"), delimiter="\t"):
        doms[r["protein"]].append((int(r["env_from"]), int(r["env_to"]), r["acc"]))
    has = defaultdict(set)
    pair_prots = defaultdict(list)
    for p, ds in doms.items():
        for _, _, f in ds:
            has[f].add(p)
        ds.sort()
        for (a1, b1, f1), (a2, b2, f2) in zip(ds, ds[1:]):
            if f1 != f2 and 0 <= a2 - b1 <= 50:
                pair_prots[(f1, f2)].append(p)
    return has, pair_prots


def site_stats(meta, M, re, site):
    lo, hi = int(0.2 * M), int(0.8 * M)
    out = {}
    for name, v in metrics(meta, M, re).items():
        v = v[lo:hi]
        cols = np.arange(lo, hi) + 1
        near = np.abs(cols - site) <= 10
        if v.std() == 0 or not near.any() or near.all():
            continue
        auc = (v[near][:, None] > v[~near][None]).mean() + 0.5 * (v[near][:, None] == v[~near][None]).mean()
        out[name] = (auc, abs(cols[np.argmax(v)] - site))
    return out


def clean_estimate(meta, M, own=0.8, other=0.2):
    """Split estimate from clean one-sided hits: for each candidate k, hits covering >= own of
    one side and < other of the other side; take k maximising their number, then return the
    mean of the median end of left-side hits and the median start of right-side hits."""
    hf, ht = meta[:, 3], meta[:, 4]
    best, out = 0, None
    for k in range(int(0.2 * M), int(0.8 * M)):
        lo = np.clip(np.minimum(ht, k) - hf + 1, 0, None) / k
        ro = np.clip(ht - np.maximum(hf, k + 1) + 1, 0, None) / max(M - k, 1)
        L, R = (lo >= own) & (ro < other), (ro >= own) & (lo < other)
        n = min(L.sum(), R.sum())
        if n > best:
            best, out = n, (np.median(ht[L]) + np.median(hf[R])) / 2
    return out


def models():
    info = [m for m in pickle.load(open(OUT / "info.pkl", "rb")) if m["kind"] == "split"]
    with pyhmmer.plan7.HMMFile(OUT / "models.hmm") as f:
        hm = {h.name: h for h in f}
    return info, hm


def rel_ent(h):
    e = np.asarray(h.match_emissions)[1:, :20]
    return (e * np.log2(e / BG)).sum(1)


def natural():
    has, _ = domain_sets()
    info, hm = models()
    pool = pickle.load(open(OUT / "pools.pkl", "rb"))
    rows = []
    for m in info:
        A, B = m["family"]
        a_only, b_only = len(has[A] - has[B]), len(has[B] - has[A])
        meta = pool[m["name"] + "|meta"]
        nt, ct = truncated(meta, m["M"], 10)
        st = site_stats(meta[~(nt | ct)], m["M"], rel_ent(hm[m["name"]]), m["true"][0] + 1)
        if "endpoints" in st:
            rows.append((min(a_only, b_only), st["endpoints"][0], st["endpoints"][1]))
    r = np.array(rows, float)
    rk = lambda x: np.argsort(np.argsort(x))  # noqa: E731
    print(f"{len(r)} two-domain models. Spearman(min single-domain proteins, endpoint AUC) "
          f"{np.corrcoef(rk(r[:, 0]), rk(r[:, 1]))[0, 1]:.3f}; with argmax error "
          f"{np.corrcoef(rk(r[:, 0]), rk(r[:, 2]))[0, 1]:.3f}")
    for lo, hi in ((0, 50), (50, 500), (500, 5000), (5000, 1e9)):
        s = (r[:, 0] >= lo) & (r[:, 0] < hi)
        if s.any():
            print(f"  min(A-only, B-only) in [{lo}, {hi}): {s.sum():3} models, endpoint AUC median "
                  f"{np.median(r[s, 1]):.3f}, argmax error median {np.median(r[s, 2]):.1f}, "
                  f"<= 10 {(r[s, 2] <= 10).mean():.3f}")


def mixed():
    has, pair_prots = domain_sets()
    info, hm = models()
    rng = np.random.default_rng(0)
    plan = {}
    for m in info:
        A, B = m["family"]
        ab = sorted(set(pair_prots[(A, B)]))
        ao, bo = sorted(has[A] - has[B]), sorted(has[B] - has[A])
        plan[m["name"]] = (ab, ao, bo)
    wanted = {p for ab, ao, bo in plan.values() for p in ab + ao[:2000] + bo[:2000]}
    seqs = proteins(wanted)
    res = defaultdict(lambda: defaultdict(list))
    recall = defaultdict(list)
    stops = []
    for m in info:
        ab, ao, bo = plan[m["name"]]
        hmm, M, site = hm[m["name"]], m["M"], m["true"][0] + 1
        re = rel_ent(hmm)
        for f in FRACS:
            n_single = int(round(f * N_POOL))
            na, nb = min(n_single // 2, len(ao)), min(n_single - n_single // 2, len(bo))
            n_ab = min(N_POOL - na - nb, len(ab))
            pick = (list(rng.choice(ab, n_ab, replace=False)) +
                    list(rng.choice(ao, na, replace=False) if na else []) +
                    list(rng.choice(bo, nb, replace=False) if nb else []))
            kind = {p: k for k, ps in (("AB", pick[:n_ab]), ("A", pick[n_ab:n_ab + na]),
                                       ("B", pick[n_ab + na:])) for p in ps}
            block = pyhmmer.easel.DigitalSequenceBlock(ALPH, [
                pyhmmer.easel.TextSequence(name=p.encode(), sequence=seqs[p]).digitize(ALPH)
                for p in pick if p in seqs])
            hits = pyhmmer.plan7.Pipeline(ALPH, E=10.0, domE=10.0, Z=Z, domZ=Z).search_hmm(hmm, block)
            meta, got = [], defaultdict(int)
            for h in hits:
                d = h.best_domain
                a = d.alignment
                meta.append((len(seqs[h.name]), a.target_from, a.target_to, a.hmm_from, a.hmm_to, 1))
                got[kind[h.name]] += 1
                if kind[h.name] in ("A", "B") and f == 0.5:
                    # where single-domain hits stop relative to the true site
                    stops.append((kind[h.name], a.hmm_to - site if kind[h.name] == "A" else a.hmm_from - site))
            if f == 0.5:
                recall["A"].append(got["A"] / max(na, 1))
                recall["B"].append(got["B"] / max(nb, 1))
                recall["AB"].append(got["AB"] / max(n_ab, 1))
            meta = np.array(meta, np.int32).reshape(-1, 6)
            if len(meta) < 20:
                continue
            nt, ct = truncated(meta, M, 10)
            a_end, b_start = m["true_parts"][0] + 1, m["true_parts"][1] + 1
            rlo, rhi = min(a_end, b_start), max(a_end, b_start)
            for filt, keep in (("all", np.ones(len(meta), bool)), ("not truncated", ~(nt | ct))):
                for name, (auc, err) in site_stats(meta[keep], M, re, site).items():
                    res[(filt, name)][f].append((auc, err))
                # robust point estimate: median end of clean one-sided hits, searched over k
                est = clean_estimate(meta[keep], M)
                if est is not None:
                    reg = 0 if rlo <= est <= rhi else min(abs(est - rlo), abs(est - rhi))
                    res[(filt, "clean-median est.")][f].append((np.nan, abs(est - site), reg))
    print(f"{len(info)} two-domain models; pools of {N_POOL} proteins")
    print(f"share hit by the A-B model (f = 0.5): A-B proteins {np.median(recall['AB']):.3f}, "
          f"A-only {np.median(recall['A']):.3f}, B-only {np.median(recall['B']):.3f}")
    st = np.array([x for _, x in stops])
    print(f"single-domain hits stop at: median {np.median(st):+.0f} columns from the true site, "
          f"|offset| <= 10 for {(np.abs(st) <= 10).mean():.3f} (A-only alignments' ends, B-only starts)")
    print(f"\n{'filter':14} {'metric':17} " + "  ".join(f"f={f:<4} AUC / err<=10" for f in FRACS))
    for (filt, name), byf in sorted(res.items()):
        cells = []
        for f in FRACS:
            v = np.array(byf.get(f, []))
            if not len(v):
                cells.append("   -")
            elif v.shape[1] == 3:  # point estimate: error <= 10 to the midpoint / inside the linker +-5
                cells.append(f"mid {(v[:, 1] <= 10).mean():.2f} reg {(v[:, 2] <= 5).mean():.2f}")
            else:
                cells.append(f"{np.median(v[:, 0]):.3f} / {(v[:, 1] <= 10).mean():.3f}")
        print(f"{filt:14} {name:17} " + "  ".join(f"{c:>20}" for c in cells))


if __name__ == "__main__":
    {"natural": natural, "mixed": mixed}[sys.argv[1]]()
