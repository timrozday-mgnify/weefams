# Weefam generation reviewed against the dark subset (2026-12-04)

A review of each step of [weefams.md](weefams.md) against the `ladder-dark` rungs (m25, m10, m5 on the `dark`
subset, 5.0 M proteins), the pfam subset's bottom-k runs and Part C (C6). It ends with the method proposed for full
scale, and the results still needed to settle its open parts. Numbers are from each rung's `weefams.tsv`,
`weefams.chain.npz` and `trace.tsv`, unless stated.

## What the dark ladder shows

| | m25 | m10 | m5 |
| --- | ---: | ---: | ---: |
| candidates tested | 70,794 | 169,725 | 379,225 |
| never built (fewer than 5 training members) | 27% | 64% | **94%** |
| their share of the candidates' members (est.) | 3% | 40% | **82%** |
| built candidates accepted | 79% | 79% | 74% |
| accepted weefams | 41,023 | 48,899 | 16,213 |
| proteins matched, cumulative | 6.8% | 12.1% | 14.3% |
| single-window candidates | 97.5% | 98.8% | 99.4% |
| training cores over one residue (redundancy) | 2.81 | 2.06 | 1.55 |
| CPU-h (SEARCH, PBUILD, WBUILD) | 1.5 | 1.5 | 2.1 |

Five findings:

1. **Small rungs are limited by the member split, not by the test.** A candidate needs 5 training members, and half
   of its members are held out, so it needs about 10 members to be built. A 30% cluster of 5–9 proteins with little
   recruitment never gets there: at m5, 94% of candidates (82% of their members) were never built. Of those built,
   74–79% pass self-recall at every rung. So the low yield of m10 and m5 is a cost of the design, not evidence that
   small clusters aren't families.
2. **The biggest candidates mostly fail.** At m25, the 2,010 candidates with more than 99 held-out members hold 39% of
   all candidates' members, but only 25% are accepted (median recall 0.04). 88% of them are single windows, which
   have no children to fall back to, so they are dropped. These are the largest dark families, and the library loses
   most of them. The cause isn't known yet (R1 below).
3. **Vertical merging barely acts on dark.** 97.5–99.4% of candidates are single windows: dark 30% clusters rarely
   overlap each other. The tree matters where profiles stack (pfam subset: about 3.4 windows a weefam), and there
   bottom-k at k 1,000 changes nothing that k 4,000 would.
4. **The library is redundant.** Windows are 50 columns at step 25, and each weefam grows to 40–100 columns with
   context, so neighbouring weefams of one profile cover the same residues. At m25, each covered residue lies in a
   median of 2.8 weefams' cores, and a protein carries 4.6 weefams. Read profiling pays for every column, and counts
   a read several times.
5. **The search is cheap here, and the rungs add less each time.** Each rung took 1.5–2.1 CPU-h, and exclusion
   removed only 7.5% and 14% of the proteins from later rungs. The newly matched share fell from 6.8 to 5.3 to 2.2
   points.

## Each step

### Initial profiles and the ladder (multiple rungs, or one at m5 or m3?)

- **On a subset, one rung at the smallest size would do as well.** The ladder's purpose is to search fewer proteins
  in later rungs, and on dark it saved little (7.5% and 14%). One rung at m5 searches the same profiles against
  slightly more proteins, and lets the vertical tree merge a small cluster's windows with a big homologous cluster's,
  rather than starving the small cluster of members that an earlier rung excluded.
- **At full scale the ladder is still needed, for cost.** 5.15 M clusters have ≥ 25 members and 636 M exist in all;
  one search can't take every cluster of ≥ 5 members. The ladder then starts high (≥ 1,000 was the earlier estimate)
  and steps down while newly matched proteins per CPU-h stay above a set rate.
- **m3 is pointless under the current build.** Clusters of 3–4 members give 1–2 training members, below the minimum,
  and at m5 recruitment barely raised members (median 8 estimated for accepted weefams). Lowering the rung only helps
  once the build can use small member sets (the next section).
- **COVERED should count accepted weefams only.** It counts every SEARCH occurrence, so 0.7% of the dark proteins
  (about 35 k) were excluded from later rungs on rejected weefams' hits, though no weefam covers them.

### Scoring candidates: the tree and self-recall

- **The tree is sound and cheap:** bottom-k at k 1,000 gives the same weefams as k 4,000 (pfam +0.2%; dark
  identical), and VTREE takes seconds on dark. Keep it as is.
- **Self-recall is a reasonable test for merges, and a poor one for small and for large single windows.**
  - *Small:* a held-out half of 2–4 members gives a recall of 0, 0.5 or 1, and C5 showed such a gate says more
    about group size than about the region. A single window of one 30% cluster is homologous by construction (MMseqs2
    put its members together), so the test there only asks whether the region is conserved enough for reads.
    Proposed: for single windows, build from all members and test by two-fold cross-fitting (build on each half, score
    the other half's fragments, pool the recalls), with a minimum of 5 members in all rather than 5 training members.
    It costs two extra builds for small candidates only. Merges keep today's held-out test, which is what protects
    them.
  - *Large:* the test drops whole large families (finding 2). If their members are too diverse for one 100-column
    model to reach the 31-bit cut on 50-residue fragments, then a failed single window should be split, like a failed
    merge: into subgroups of its members (by their source 30% cluster, or by clustering the held-out scores). If
    instead many members only pass the occurrence rule because the rest of the protein carried the hit's E-value,
    then the occurrence rule should also ask for a minimum score inside the window. R1 decides which.

### Trimming and extending (40–100 columns, 25 residues of context)

- **Acceptance rises with length:** at m25, 47% for models at the 40-column floor, 96% at the 100-column cap; at m10,
  66% and 99%. Models at the floor were widened from a short informative segment, and many don't carry a read past the
  cut.
- **The 100-column cap is set by the stored context** (a 50-column window plus 25 residues a side). Raising it would
  add to the redundancy (finding 4) more than to recall: a weefam at the cap already overlaps its neighbours.
- **Keep the rule.** Two cheap additions: report the floor-widened models as a class (they fail twice as often), and
  at small rungs, where 40–69% of models sit at the floor, check after R1's fix whether their recall holds.

### Chaining

- **Chaining is the counting unit, and it should also cut the redundancy at source.** On dark, a chain is mostly one
  profile's consecutive windows, so CHAIN rebuilds the 30% cluster in pieces. Read profiling needs that unit to count
  a read once, and the library needn't keep every overlapping weefam: along a chain, keep a tiling (greedy by
  self-recall, dropping a weefam whose core is ≥ 50% inside the kept ones on shared proteins). On dark that should take
  the library to about a third to a half of its columns (redundancy 1.5–2.8), and read profiling's cost with it.
- **Cost:** CHAIN in parts (≤ 10 GB) is ready for the next image; no change needed to its method.
- **Across rungs,** chains can't link (later rungs exclude the proteins), so that waits for B3, as planned.
- **Not measured on pfam here:** how chains line up with Pfam domains at the pfam subset's density (R2).

### Pfam splits (C1: Pfam models cut into windows)

- **Not run yet.** C1 cuts each Pfam model into 50-column windows (step 25), with the build's context and trim doing
  the rest.
- **Expect the large-family failure there too.** Pfam's families are large and diverse, like m25's biggest dark
  candidates, which pass 25% of the time. Fix finding 2 before C1, or C1 will drop most of Pfam.
- **Smarter splits come second.** Cutting where release hits start or end, or at low-information stretches, only
  pays if the crude windows lose recall or cross domain boundaries; R2's boundary counts on the pfam subset show
  whether they do.

### Part C

Settled by C6: no C2 alongside the ladder; weefam groups only after the last rung. Most dark residues are in
singletons (2.77 M of 3.35 M groups), which only recruitment by weefams built elsewhere or residue clustering (C3d)
reaches.

## The method proposed for full scale

1. **Profiles:** 30% clusters in a ladder by size, from ≥ 1,000 down, each rung's size set by its search cost; Pfam
   windows (C1) as rung 0 once finding 2 is fixed.
2. **Exclusion:** proteins half covered by accepted weefams' occurrences only.
3. **Search:** unchanged (kfpfam r999, the Viterbi call, HMMER).
4. **Tree:** unchanged (exact sparse average linkage on a bottom-k sample, k 1,000).
5. **Build:** single windows from all members, cross-fitted test, minimum 5 members; failed single windows split into
   member subgroups, or the occurrence rule tightened (R1); merges as now.
6. **Tile:** per chain, a non-redundant set of weefams; chains are the counting unit.
7. **Stop:** a rung, or a Part C level, when newly matched proteins per CPU-h fall below a set rate.

## Results needed

**R1. Why large dark candidates fail, and whether small ones build (`ladder-dark`, rungs m25 and m5).** WBUILD's
inputs, to rerun the build here with the cross-fitted test, subgroup splits and a stricter occurrence rule:

```bash
cd <runs>/weefams/ladder-dark
find rung_m25/work rung_m5/work -mindepth 3 -maxdepth 3 \( -name 'wmembers_*.pkl' -o -name vtree.pkl -o -name wnodes.npy -o -name wsample.npz \) | xargs du -ch | tail -1
```

```bash
tar czf wbuild-dark.tar.gz $(find rung_m25/work rung_m5/work -mindepth 3 -maxdepth 3 \( -name 'wmembers_*.pkl' -o -name vtree.pkl -o -name wnodes.npy -o -name wsample.npz \))
```

**R2. The pfam subset (`ladder-pfam`), for chains against domains and for boundaries.** Rung m25's results, and each
later rung that finished:

```bash
cd <runs>/weefams && tar czf ladder-pfam.tar.gz ladder-pfam/rung_m*/results/wcollect/weefams.{tsv,chain.npz} ladder-pfam/rung_m*/results/chain ladder-pfam/rung_m*/trace.tsv
```

The pfam subset's protein names in order (chain.npz's ids are positions in `proteins.faa`) and the release's Pfam
hits on them:

```bash
cd <runs>/weefams/subset && grep '^>' out/pfam/proteins.faa | cut -c2- | gzip > pfam_names.txt.gz
```

```bash
cd <runs>/weefams/subset && cat > pfam_hits.py <<'EOF'
import sys, duckdb
con = duckdb.connect(); con.execute("SET memory_limit = '48GB'")
con.execute(f"""COPY (SELECT p.* FROM read_parquet('{sys.argv[1]}/mgy_proteins_pfam.parquet') p
  SEMI JOIN (SELECT CAST(substr(column1, 5) AS BIGINT) AS id FROM read_csv('out/pfam/clusters.tsv', delim='\t', header=false)) s
  ON p.protein_id = s.id) TO 'pfam_subset_hits.parquet'""")
EOF
```

```bash
cd <runs>/weefams/subset && sbatch --mem=64G --cpus-per-task=8 --time=4:00:00 --wrap "singularity exec -B /$(cut -d/ -f2 <<< "$RELEASE") -B /$(realpath "$RELEASE" | cut -d/ -f2) ../weefams_0.13.sif python pfam_hits.py $RELEASE"
```

Bring back `wbuild-dark.tar.gz`, `ladder-pfam.tar.gz`, `pfam_names.txt.gz` and `pfam_subset_hits.parquet`.
