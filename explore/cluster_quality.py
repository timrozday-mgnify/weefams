"""pieces30's clusters against Pfam, in the domain's own coordinates (docs/weefams-pieces-hpc.md, "The full30 rerun", step 7).

  python explore/cluster_quality.py --clusters OUT/final.parquet --release RELEASE [--clans Pfam-A.clans.tsv.gz]
                                    [--dat Pfam-A.hmm.dat] [--frac 0.001] [--m 5] [--threads 16]

A hash sample of clusters (--frac; every member of a sampled cluster). A piece [b, b + 100) of a protein: its family is
the Pfam domain covering at least half of it (else none), its HMM interval its overlap with that domain's envelope
mapped linearly onto [hmm_from, hmm_to] (indels ignored). Per cluster of >= M pieces:
  pure     share of members of its most common family (no domain counts as a family)
  core     share of that family's members covering the cluster's best-covered HMM column (1: all over one region)
  apart    share of the family's member pairs with no HMM column in common (sampled pairs): drift along the domain
  off_rep  share of the family's members with no HMM column in common with the representative's piece
Off-family members, by what they are: boundary (the piece overlaps a domain of the cluster's family, < half of it:
a piece across two domains), same clan (--clans), neighbour (its protein has the cluster's family elsewhere), none
(no domain), other. With --dat (Pfam-A.hmm.dat: model lengths and types): drift by model length, and the families
with most apart pairs, with how far apart they are along the model (a peak at a half: the model's internal repeat,
e.g. MFS_1's two halves; a smooth spread: a chain along it). And cluster-protein reach: the residues from a cluster's
first to its last piece of one protein (150: two steps of 50; more: a cluster along the protein).
The 400k pfam sample's pieces30 run (2026-12-17, every cluster): pure 0.820, core 0.948, apart 0.064, off_rep 0.048;
92% of apart pairs MFS_1, about half its length apart; off-family members boundary 0.092, none 0.060, same clan 0.006,
other 0.006, neighbour 0.004; drift only in models of >= 300 columns (apart 0.105; below 150 columns 0.001-0.003). A
10% sample (--frac 0.1) gave the same to within 0.01."""
import argparse
import gzip

import duckdb
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clusters", required=True, help="pieces30's final.parquet (piece, cluster), or clusters.tsv.gz")
    ap.add_argument("--release", help="mgy_proteins_pfam.parquet and mgy_protein_sequences.parquet in it")
    ap.add_argument("--pfam", help="the Pfam hits instead (protein_id, pfam_accession, hmm_from, hmm_to, env_from, env_to)")
    ap.add_argument("--sequences", help="the sequences instead (protein_id, sequence)")
    ap.add_argument("--clans", help="Pfam-A.clans.tsv.gz (accession, clan, ...)")
    ap.add_argument("--dat", help="Pfam-A.hmm.dat(.gz) (ID, AC, TP, ML)")
    ap.add_argument("--frac", type=float, default=1.0, help="clusters sampled by hash")
    ap.add_argument("--m", type=int, default=5, help="clusters of at least this many pieces")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    pfam = a.pfam or f"{a.release}/mgy_proteins_pfam.parquet"
    seqs = a.sequences or f"{a.release}/mgy_protein_sequences.parquet"
    con = duckdb.connect()
    con.execute(f"SET threads = {a.threads}")
    src = (f"read_parquet('{a.clusters}')" if a.clusters.endswith(".parquet") else f"read_csv('{a.clusters}', "
           "delim='\t', header=false, columns={'cluster': 'VARCHAR', 'piece': 'VARCHAR'})")
    keep = "" if a.frac >= 1 else f"WHERE hash(cluster) < CAST({a.frac!r} * 18446744073709551615 AS UBIGINT)"
    con.execute(f"""CREATE TABLE p AS SELECT cluster, piece, CAST(regexp_extract(piece, '^MGYP0*([0-9]+)_', 1) AS BIGINT) AS pid,
        CAST(regexp_extract(piece, '_([0-9]+)$', 1) AS BIGINT) AS b FROM {src} {keep}""")
    con.execute("CREATE TABLE pids AS SELECT DISTINCT pid FROM p")
    cols = {c[0]: c[1] for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{pfam}')").fetchall()}
    need = {"protein_id", "pfam_accession", "hmm_from", "hmm_to", "env_from", "env_to"}
    if not need <= cols.keys():
        raise SystemExit(f"{pfam}: columns {sorted(cols)}; need {sorted(need)}")
    acc = ("pfam_accession" if "INT" in cols["pfam_accession"] else
           "CAST(regexp_extract(pfam_accession, '([0-9]+)', 1) AS BIGINT)")  # PF00001(.N) or 1
    con.execute(f"""CREATE TABLE h AS SELECT protein_id AS pid, {acc} AS fam, hmm_from, hmm_to, env_from - 1 AS e0, env_to AS e1
        FROM read_parquet('{pfam}') SEMI JOIN pids ON protein_id = pids.pid""")
    con.execute(f"""CREATE TABLE L AS SELECT protein_id AS pid, length(sequence) AS L FROM read_parquet('{seqs}')
        SEMI JOIN pids ON protein_id = pids.pid""")
    con.execute("""CREATE TABLE a AS
      WITH o AS (SELECT p.*, h.fam, hmm_from, hmm_to, e0, e1, greatest(e0, p.b) AS o0, least(e1, p.b + 100, L.L) AS o1,
                        least(p.b + 100, L.L) - p.b AS n FROM p JOIN L USING (pid) JOIN h USING (pid)),
           best AS (SELECT * FROM o WHERE o1 - o0 >= 0.5 * n QUALIFY row_number() OVER (PARTITION BY piece ORDER BY o1 - o0 DESC) = 1)
      SELECT p.cluster, p.piece, p.pid, p.b, coalesce(best.fam, -1) AS fam,
             CAST(round(hmm_from + (o0 - e0) * (hmm_to - hmm_from) / greatest(e1 - e0, 1)) AS INT) AS h0,
             CAST(round(hmm_from + (o1 - e0) * (hmm_to - hmm_from) / greatest(e1 - e0, 1)) AS INT) AS h1
      FROM p LEFT JOIN best USING (piece)""")
    con.execute(f"CREATE TABLE big AS SELECT cluster, count(*) AS n FROM a GROUP BY cluster HAVING n >= {a.m}")
    con.execute("""CREATE TABLE top AS SELECT cluster, fam AS tfam FROM (SELECT cluster, fam, count(*) AS k FROM a SEMI JOIN big USING (cluster)
                   GROUP BY ALL) QUALIFY row_number() OVER (PARTITION BY cluster ORDER BY k DESC, fam) = 1""")
    n = con.execute("SELECT count(*), count(DISTINCT cluster), avg((fam >= 0)::INT) FROM a").fetchall()[0]
    nb = con.execute("SELECT count(*), sum(n) FROM big").fetchall()[0]
    print(f"{n[0]:,} pieces in {n[1]:,} sampled clusters (frac {a.frac}), {n[2]:.3f} of them in a Pfam domain; "
          f"{nb[0]:,} clusters of >= {a.m}, holding {int(nb[1] or 0):,} pieces")

    ml, tp, nm = {}, {}, {}
    if a.dat:
        name = ac = None
        for ln in (gzip.open(a.dat, "rt") if a.dat.endswith(".gz") else open(a.dat)):
            if ln.startswith("#=GF ID"):
                name = ln.split()[2]
            elif ln.startswith("#=GF AC"):
                ac = int(ln.split()[2][2:].split(".")[0])
                nm[ac] = name
            elif ln.startswith("#=GF TP"):
                tp[ac] = ln.split()[2]
            elif ln.startswith("#=GF ML"):
                ml[ac] = int(ln.split()[2])

    # per cluster: purity over all members; core, apart, off_rep over its top family's members
    d = con.execute("""SELECT a.cluster, a.piece, a.fam, a.h0, a.h1, t.tfam FROM a JOIN top t USING (cluster)
                       ORDER BY a.cluster""").fetchnumpy()
    cl, pc, fam, tf = d["cluster"], d["piece"], d["fam"], d["tfam"]
    h0, h1 = np.nan_to_num(d["h0"].astype(float)).astype(int), np.nan_to_num(d["h1"].astype(float)).astype(int)
    cut = np.flatnonzero(np.r_[True, cl[1:] != cl[:-1], True])
    rng = np.random.default_rng(0)
    rows, offs = [], {}
    for s, e in zip(cut[:-1], cut[1:]):
        F = int(tf[s])
        k = np.flatnonzero(fam[s:e] == F) + s
        pure = len(k) / (e - s)
        if F < 0 or len(k) < 2:
            rows.append((e - s, pure, np.nan, np.nan, np.nan, F))
            continue
        a0, a1 = h0[k], h1[k]
        lo = a0.min()
        cov = np.zeros(a1.max() - lo + 2, int)
        np.add.at(cov, a0 - lo, 1)
        np.add.at(cov, a1 - lo, -1)
        i, j = rng.integers(0, len(k), (2, 500))
        i, j = i[i != j], j[i != j]
        apart = np.minimum(a1[i], a1[j]) - np.maximum(a0[i], a0[j]) <= 0
        r = np.flatnonzero(pc[k] == cl[s])
        offr = np.mean(np.minimum(a1, a1[r[0]]) - np.maximum(a0, a0[r[0]]) <= 0) if len(r) else np.nan
        rows.append((e - s, pure, np.cumsum(cov).max() / len(k), apart.mean(), offr, F))
        o = offs.setdefault(F, [0, []])
        o[0] += len(apart)
        o[1].extend(np.abs((a0[i] + a1[i]) - (a0[j] + a1[j]))[apart] / 2 / max(ml.get(F, 1), 1))
    R = np.array([r[:5] for r in rows], float)
    w = R[:, 0]

    def mean(c):
        ok = ~np.isnan(R[:, c])
        return f"{R[ok, c].mean():.3f} (by pieces {np.sum(R[ok, c] * w[ok]) / w[ok].sum():.3f})"
    print(f"\nclusters of >= {a.m}:")
    print(f"  pure     {mean(1)}")
    print(f"  core     {mean(2)}   clusters with core < 0.5: {np.nanmean(R[:, 2] < 0.5):.3f}")
    print(f"  apart    {mean(3)}   clusters with apart > 0.1: {np.mean(R[~np.isnan(R[:, 3]), 3] > 0.1):.3f}")
    print(f"  off_rep  {mean(4)}   clusters with off_rep > 0.1: {np.mean(R[~np.isnan(R[:, 4]), 4] > 0.1):.3f}")

    # off-family members, by what they are
    clan = ""
    if a.clans:
        con.execute(f"""CREATE TABLE clan AS SELECT CAST(substr(c0, 3) AS BIGINT) AS fam, c1 AS clan FROM read_csv('{a.clans}',
            delim='\t', header=false, columns={{'c0': 'VARCHAR', 'c1': 'VARCHAR', 'c2': 'VARCHAR', 'c3': 'VARCHAR',
            'c4': 'VARCHAR'}}) WHERE c1 IS NOT NULL""")
        clan = ("WHEN o.fam >= 0 AND EXISTS (SELECT 1 FROM clan x JOIN clan y USING (clan) WHERE x.fam = o.fam "
                "AND y.fam = o.tfam) THEN 'same clan'")
    tot = con.execute("SELECT count(*) FROM a JOIN top USING (cluster)").fetchall()[0][0]
    why = con.execute(f"""WITH o AS (SELECT a.*, t.tfam FROM a JOIN top t USING (cluster) WHERE t.tfam >= 0 AND a.fam <> t.tfam)
        SELECT CASE WHEN EXISTS (SELECT 1 FROM h WHERE h.pid = o.pid AND h.fam = o.tfam AND h.e1 > o.b AND h.e0 < o.b + 100) THEN 'boundary'
                    {clan}
                    WHEN EXISTS (SELECT 1 FROM h WHERE h.pid = o.pid AND h.fam = o.tfam) THEN 'neighbour'
                    WHEN o.fam < 0 THEN 'none' ELSE 'other' END AS why, count(*) FROM o GROUP BY why ORDER BY 2 DESC""").fetchall()
    print("  off-family members, of all members:", ", ".join(f"{k} {v / tot:.3f}" for k, v in why))

    if a.dat:  # drift by model length, and the families with most apart pairs
        print("\n  drift by model length      clusters   pieces  apart  off_rep  clusters apart > 0.1")
        g = np.array(["ML < 60" if ml.get(r[5], 0) < 60 else "ML 60-150" if ml.get(r[5], 0) < 150 else
                      "ML 150-300" if ml.get(r[5], 0) < 300 else "ML >= 300" for r in rows])
        for k in ("ML < 60", "ML 60-150", "ML 150-300", "ML >= 300"):
            x = R[(g == k) & ~np.isnan(R[:, 3])]
            if len(x):
                print(f"  {k:24} {len(x):9,} {int(x[:, 0].sum()):9,}  {np.sum(x[:, 3] * x[:, 0]) / x[:, 0].sum():.3f}  "
                      f"{np.nansum(x[:, 4] * x[:, 0]) / x[~np.isnan(x[:, 4]), 0].sum():.3f}    {np.mean(x[:, 3] > 0.1):.3f}")
        allap = sum(len(v[1]) for v in offs.values())
        print(f"\n  families with most apart pairs ({allap:,} sampled): share, rate, offset/ML histogram (tenths)")
        for F, (N, o) in sorted(offs.items(), key=lambda kv: -len(kv[1][1]))[:15]:
            hist = np.histogram(o, bins=10, range=(0, 1))[0]
            print(f"    {nm.get(F, F):22.22} {tp.get(F, '?'):8} ML {ml.get(F, 0):4}  {len(o) / max(allap, 1):.3f}  "
                  f"{len(o) / N:.3f}  {' '.join(map(str, hist))}")

    print("\n  cluster-protein reach (residues from a cluster's first to last piece of one protein):")
    for k, v in con.execute("""WITH r AS (SELECT cluster, pid, max(b) - min(b) + 100 AS reach FROM p SEMI JOIN big USING (cluster)
            GROUP BY cluster, pid HAVING count(*) > 1)
        SELECT CASE WHEN reach < 150 THEN '< 150 (the last piece)' WHEN reach = 150 THEN '150' WHEN reach <= 200
               THEN '151-200' ELSE '> 200' END, count(*) FROM r GROUP BY ALL ORDER BY 1""").fetchall():
        print(f"    {k:24} {v:,}")


if __name__ == "__main__":
    main()
