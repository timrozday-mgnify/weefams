"""Weefams and chains of a first rung against Pfam (docs/weefams-review.md, R2).

  python explore/pfam_review.py --rung ladder-pfam/rung_m25 --names pfam_names.txt.gz --hits pfam_subset_hits.parquet

The rung must be a first rung (no exclusion): its protein ids are positions in the subset's proteins.faa, whose names
(MGYP + number) --names lists in order. --hits: the release's Pfam domain hits on those proteins (protein_id,
pfam_accession, env_from, env_to, ...). Each training member's core (the residues under the weefam's columns) is placed
against the protein's Pfam envelopes:
  inside: >= 80% of the core in one envelope; across: >= 15 residues in each of two envelopes; partial: some overlap,
  neither; none: no envelope overlaps it.
A weefam's family is its cores' most common best-overlap family, its purity that family's share of its cores.
"""
import argparse
import csv
import gzip

import duckdb
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", required=True)
    ap.add_argument("--names", required=True)
    ap.add_argument("--hits", required=True)
    a = ap.parse_args()

    num = np.array([int(ln[4:]) for ln in gzip.open(a.names, "rt")], np.int64)  # position -> MGYP number
    d = np.load(f"{a.rung}/results/wcollect/weefams.chain.npz")
    tr = (d["train"] == 1) & (d["core_lo"] > 0)
    wee, prot, lo, hi = d["wee"][tr], num[d["protein"][tr]], d["core_lo"][tr].astype(np.int64), d["core_hi"][tr].astype(np.int64)
    h = duckdb.sql(f"SELECT protein_id, pfam_accession, env_from, env_to FROM '{a.hits}' ORDER BY protein_id").fetchnumpy()
    hp, hf, h0, h1 = (h[k].astype(np.int64) for k in ("protein_id", "pfam_accession", "env_from", "env_to"))

    # every (core, envelope on its protein) pair
    s, e = np.searchsorted(hp, prot, "left"), np.searchsorted(hp, prot, "right")
    cnt = e - s
    ci = np.repeat(np.arange(len(prot)), cnt)
    hi_ = np.concatenate([np.arange(x, y) for x, y in zip(s[cnt > 0], e[cnt > 0])]) if cnt.any() else np.zeros(0, int)
    ov = np.maximum(0, np.minimum(hi[ci], h1[hi_]) - np.maximum(lo[ci], h0[hi_]) + 1)
    clen = hi - lo + 1
    best = np.zeros(len(prot), np.int64)
    np.maximum.at(best, ci, ov)
    # across: >= 15 residues in each of two envelopes that are distinct domains (overlapping each other by < half the
    # shorter: the release keeps overlapping hits of related families on one region)
    k15 = ov >= 15
    c15, e15 = ci[k15], hi_[k15]
    o15 = np.lexsort((h0[e15], c15))
    c15, e15 = c15[o15], e15[o15]
    same = c15[1:] == c15[:-1]
    ea, eb = e15[:-1][same], e15[1:][same]
    eo = np.minimum(h1[ea], h1[eb]) - np.maximum(h0[ea], h0[eb]) + 1
    distinct = eo < 0.5 * np.minimum(h1[ea] - h0[ea] + 1, h1[eb] - h0[eb] + 1)
    n15 = np.bincount(c15[1:][same][distinct], minlength=len(prot)) + 1
    # the family of each core's best envelope
    o = np.lexsort((-ov, ci))
    first = o[np.r_[True, ci[o][1:] != ci[o][:-1]]]
    fam = np.full(len(prot), -1, np.int64)
    fam[ci[first]] = np.where(ov[first] > 0, hf[hi_[first]], -1)
    cls = np.where(best == 0, 0, np.where(n15 >= 2, 2, np.where(best >= 0.8 * clen, 1, 3)))
    names = ["none", "inside", "across", "partial"]
    print(f"{a.rung}: {len(np.unique(wee)):,} weefams, {len(prot):,} training cores, median core {np.median(clen):.0f} aa")
    print("  cores: " + ", ".join(f"{names[k]} {np.mean(cls == k):.3f}" for k in (1, 3, 2, 0)))

    # per weefam: main family, purity, its cores' classes
    u, wi = np.unique(wee, return_inverse=True)
    key = wi.astype(np.int64) * (1 << 32) + (fam + 1)
    ks, kc = np.unique(key[fam >= 0], return_counts=True)
    kw = ks >> 32
    o = np.lexsort((-kc, kw))
    top = o[np.r_[True, kw[o][1:] != kw[o][:-1]]]
    main = np.full(len(u), -1, np.int64)
    main[kw[top]] = (ks[top] & ((1 << 32) - 1)) - 1
    tot = np.bincount(wi, minlength=len(u))
    ann = np.bincount(wi, fam >= 0, len(u))
    pur = np.zeros(len(u))
    pur[kw[top]] = kc[top] / ann[kw[top]]  # among its cores on a Pfam envelope
    # purity by any envelope: a core counts for the main family if any envelope of it overlaps the core >= 15
    hasm = np.zeros(len(prot), bool)
    k = (ov >= 15) & (hf[hi_] == main[wi[ci]])
    hasm[ci[k]] = True
    pur = np.where(ann > 0, np.bincount(wi, hasm, len(u)) / np.maximum(ann, 1), 0)
    frac = {k: np.bincount(wi, cls == k, len(u)) / tot for k in range(4)}
    print(f"  weefams with a Pfam family: {np.mean(main >= 0):.3f}; purity of those p10/p50: "
          f"{np.percentile(pur[main >= 0], [10, 50]).round(2)}; share >= 0.9 pure {np.mean(pur[main >= 0] >= 0.9):.3f}")
    print(f"  weefams mostly inside one domain (>= 0.8 of cores): {np.mean(frac[1] >= 0.8):.3f}; "
          f"mostly across two (>= 0.5): {np.mean(frac[2] >= 0.5):.3f}; mostly unannotated (>= 0.5 none): {np.mean(frac[0] >= 0.5):.3f}")

    # the tsv: windows and members per weefam, by purity and class
    rows = {int(r["node"]): r for r in csv.DictReader(open(f"{a.rung}/results/wcollect/weefams.tsv"), delimiter="\t")}
    nwin = np.array([int(rows[int(x)]["windows"]) for x in u])
    for lab, m in (("single window", nwin == 1), ("2-4 windows", (nwin > 1) & (nwin <= 4)), ("5+ windows", nwin > 4)):
        if m.any():
            print(f"  {lab}: {m.sum():,} weefams, inside {np.median(frac[1][m]):.2f} (median share of cores), "
                  f"across {np.mean(frac[2][m] >= 0.5):.3f} mostly, purity p50 {np.median(pur[m & (main >= 0)]):.2f}")

    # weefams per family and per family-protein (redundancy), and families split
    fams, nw = np.unique(main[main >= 0], return_counts=True)
    print(f"  families: {len(fams):,}; weefams a family p50/p90/max {np.percentile(nw, [50, 90]).round(0)} {nw.max()}")
    o = np.lexsort((lo, prot))
    p_, l_, h_ = prot[o], lo[o], hi[o]
    tot_res, uni, cur_p, cur_e = int(clen.sum()), 0, -1, -1
    for pp, x, y in zip(p_.tolist(), l_.tolist(), h_.tolist()):
        if pp != cur_p:
            cur_p, cur_e = pp, -1
        if y > cur_e:
            uni += y - max(x, cur_e + 1) + 1
            cur_e = y
    print(f"  redundancy: training cores over a covered residue {tot_res / uni:.2f}")

    # chains
    cpath = f"{a.rung}/results/chain/weefams.chains.tsv"
    ch = list(csv.DictReader(open(cpath), delimiter="\t"))
    c_of = {int(r["weefam"][3:]): int(r["chain"]) for r in ch}
    cid = np.array([c_of.get(int(x), -1) for x in u])
    fam_of = dict(zip(u.tolist(), main.tolist()))
    by_c = {}
    for x, c in zip(u.tolist(), cid.tolist()):
        by_c.setdefault(c, []).append(fam_of[x])
    multi = [v for v in by_c.values() if len(v) > 1]
    nf = np.array([len({f for f in v if f >= 0}) for v in multi])
    print(f"  chains: {len(by_c):,} ({len(multi):,} of >= 2 weefams, {sum(map(len, multi)):,} weefams); of those with "
          f"a family, one family {np.mean(nf[nf > 0] == 1):.3f}, two or more {np.mean(nf[nf > 0] >= 2):.3f}")
    chains_per_fam = {}
    for c, v in by_c.items():
        for f in set(v):
            if f >= 0:
                chains_per_fam[f] = chains_per_fam.get(f, 0) + 1
    cpf = np.array(list(chains_per_fam.values()))
    print(f"  chains a family p50/p90/max {np.percentile(cpf, [50, 90]).round(0)} {cpf.max()}")


if __name__ == "__main__":
    main()
