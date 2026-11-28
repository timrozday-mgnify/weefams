"""Development subsets of MGnify proteins for weefams: whole 30% groups, two kinds.

- ``pfam``: groups whose members' most frequent Pfam family (by members hit) is one of ``--families`` families drawn at
  random from those that are the main family of at least ``--min-groups`` groups. Few families over many groups: high
  sharing of Pfam annotations, so many groups' profiles overlap and merge.
- ``dark``: groups in which no member has a Pfam hit.

From each pool, groups of at least ``--min-size`` members are drawn at random (a hash of the representative and
``--seed``) until ``--target`` proteins. Whole groups are kept, so cluster sizes, and the ladder's minimums, are as at
full scale.

  subset.py --clusters C.tsv --release R --out D [--families 200 --min-groups 50 --target 5000000 --min-size 1]

C: the 30% table (representative, member: MGYP names); R: a MGnify Proteins release directory
(``mgy_proteins_pfam.parquet``, ``mgy_protein_sequences.parquet``, ``protein_id`` = the MGYP number). Writes, per
subset, ``D/<subset>/proteins.faa``, ``clusters.tsv`` (its rows of C, a group's rows together) and ``groups.tsv``
(representative, members, members with Pfam, main family); ``D/families.tsv`` (the families drawn) and
``D/summary.json``. Then run the ladder on ``PROTEINS=D/<subset>/proteins.faa CLUSTERS=D/<subset>/clusters.tsv``.
"""

import argparse
import json
from pathlib import Path

import duckdb

NAME = "printf('MGYP%012d', {})"


def num(col):
    return f"CAST(substr({col}, 5) AS BIGINT)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clusters", required=True)
    ap.add_argument("--release", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--families", type=int, default=200)
    ap.add_argument("--min-groups", type=int, default=50)
    ap.add_argument("--target", type=int, default=5_000_000, help="proteins per subset (whole groups, so about)")
    ap.add_argument("--min-size", type=int, default=1, help="draw only groups with at least this many members")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--memory", default="48GB", help="DuckDB's limit; it spills the rest to --out/duckdb_tmp")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET threads = {a.threads}; SET memory_limit = '{a.memory}'; "
                f"SET temp_directory = '{out / 'duckdb_tmp'}'; SET preserve_insertion_order = false")
    pfam, seqs = f"read_parquet('{a.release}/mgy_proteins_pfam.parquet')", \
        f"read_parquet('{a.release}/mgy_protein_sequences.parquet')"

    con.execute(f"""CREATE TABLE g AS SELECT {num('r')} AS rep, {num('m')} AS m
        FROM read_csv('{a.clusters}', delim = '\t', header = false, columns = {{'r': 'VARCHAR', 'm': 'VARCHAR'}})""")
    # per group and family: members hit; per group: size, members with any hit, main family (most members, then name)
    con.execute(f"""CREATE TABLE gf AS SELECT g.rep, p.pfam_accession AS fam, count(DISTINCT g.m) AS n
        FROM g JOIN (SELECT DISTINCT protein_id, pfam_accession FROM {pfam}) p ON p.protein_id = g.m
        GROUP BY ALL""")
    con.execute(f"""CREATE TABLE groups AS
        WITH size AS (SELECT rep, count(*) AS members FROM g GROUP BY rep),
        hit AS (SELECT g.rep, count(DISTINCT g.m) AS with_pfam FROM g SEMI JOIN {pfam} p ON p.protein_id = g.m
                GROUP BY g.rep),
        main AS (SELECT rep, fam FROM (SELECT rep, fam, row_number() OVER (PARTITION BY rep ORDER BY n DESC, fam) AS k
                 FROM gf) WHERE k = 1)
        SELECT rep, members, coalesce(with_pfam, 0) AS with_pfam, fam
        FROM size LEFT JOIN hit USING (rep) LEFT JOIN main USING (rep)""")
    con.execute(f"""CREATE TABLE families AS SELECT fam, count(*) AS groups, sum(members) AS proteins FROM groups
        WHERE fam IS NOT NULL GROUP BY fam HAVING count(*) >= {a.min_groups}
        ORDER BY hash(fam || '{a.seed}') LIMIT {a.families}""")
    con.execute(f"COPY (SELECT * FROM families ORDER BY groups DESC) TO '{out / 'families.tsv'}' (DELIMITER '\t')")

    pools = {"pfam": "fam IN (SELECT fam FROM families)", "dark": "with_pfam = 0"}
    summary = {"args": vars(a)}
    for name, where in pools.items():
        d = out / name
        d.mkdir(exist_ok=True)
        # groups in a random order (hash of the representative and the seed) until the target
        con.execute(f"""CREATE OR REPLACE TABLE pick AS SELECT * FROM (
            SELECT *, sum(members) OVER (ORDER BY hash(rep + {a.seed}), rep ROWS UNBOUNDED PRECEDING) AS upto
            FROM groups WHERE {where} AND members >= {a.min_size}) WHERE upto - members < {a.target}""")
        con.execute(f"""COPY (SELECT {NAME.format('rep')} AS rep, members, with_pfam, fam FROM pick ORDER BY rep)
            TO '{d / 'groups.tsv'}' (DELIMITER '\t')""")
        con.execute(f"""COPY (SELECT {NAME.format('rep')}, {NAME.format('m')} FROM g SEMI JOIN pick USING (rep)
            ORDER BY rep, m) TO '{d / 'clusters.tsv'}' (DELIMITER '\t', HEADER false)""")
        q = con.execute(f"""SELECT {NAME.format('protein_id')} AS name, sequence FROM {seqs}
            WHERE protein_id IN (SELECT m FROM g SEMI JOIN pick USING (rep)) ORDER BY protein_id""")
        n = 0
        with open(d / "proteins.faa", "w") as f:
            for batch in iter(lambda: q.fetchmany(100_000), []):
                f.writelines(f">{x}\n{s}\n" for x, s in batch)
                n += len(batch)
        groups, members, with_pfam, singletons = con.execute(
            "SELECT count(*), sum(members), sum(with_pfam), count(*) FILTER (members = 1) FROM pick").fetchone()
        if n != members:
            raise SystemExit(f"{name}: {members:,} members but {n:,} sequences in the release")
        sizes = dict(con.execute("""SELECT CASE WHEN members >= 1000 THEN '>=1000' WHEN members >= 100 THEN '100-999'
            WHEN members >= 25 THEN '25-99' WHEN members >= 5 THEN '5-24' ELSE '1-4' END, count(*) FROM pick
            GROUP BY 1""").fetchall())
        summary[name] = {"groups": groups, "proteins": int(members), "with_pfam": int(with_pfam),
                         "singletons": singletons, "groups_by_size": sizes,
                         "pool_groups": con.execute(f"SELECT count(*) FROM groups WHERE {where}").fetchone()[0]}
        print(f"{name}: {groups:,} groups, {int(members):,} proteins ({int(with_pfam):,} with Pfam); by size {sizes}")
    json.dump(summary, open(out / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
