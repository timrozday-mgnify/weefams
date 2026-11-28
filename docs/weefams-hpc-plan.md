# Weefams on the HPC, then what to build next

A plan to follow, step by step (2026-11-26). The method is [weefams.md](weefams.md); the HPC layout and each run's
outputs are in [hpc/weefams/README.md](../hpc/weefams/README.md). Log each step's outcome in [progress.md](progress.md).

## Decided (2026-11-26)

1. **The search is kfpfam's filter in its r999 mode** (a T per profile from θ 6.4, bar 17, gate 16.5, hand-off 23.25),
   then HMMER at E ≤ 10⁻³ over the proteins searched. On 691 initial profiles × 100,000 MGnify90 representatives
   (`hmmsearch` 182 CPU-s, 63,923 hits):

   | search | CPU-s | hits found |
   | --- | ---: | ---: |
   | **r999** | 107.5 | 99.94% |
   | the earlier settings (T 7, bar 22, gate 18, hand-off 40) | 79.1 | 99.82% |
   | kfpfam top | 152.5 | 99.98% |
   | proteins cut into 50-residue pieces | 53.5 | 73% |

   HMMER on the true hits is most of the cost. Chopping loses the weak, cross-cluster occurrences that vertical merges
   are made of, so proteins are searched whole.

2. **Initial profiles are built in the workflow from the 30% clusters on the HPC**, as the 1 M test's were (members
   capped at 500, those of lowest name hash; FAMSA, `hmmbuild --fast --symfrac 0.5`), from clusters with at least a
   minimum of members (`weefams.nf --clusters --min_members`).

3. **Weefams are built in a ladder** (`hpc/weefams/ladder/run.sh`): rungs of decreasing minimum members (default
   `50 25 10 5`). A rung marks as covered the proteins whose residues its occurrences cover by half or more (`COVER`),
   and every later rung leaves those out, both as proteins searched and as cluster members.

**Laptop test of the ladder** (the first 1 M MGnify90 representatives and their MMseqs2 30% clusters):

| rung | proteins searched | initial profiles | weefams (of tested) | median self-recall | proteins covered |
| --- | ---: | ---: | ---: | ---: | ---: |
| ≥ 25 members | 1,000,000 | 691 (median 336 columns) | 6,162 (6,955) | 0.90 | 139,376 |
| ≥ 10 members | 860,624 | 1,068 (median 314) | 8,305 (11,398) | 0.85 | 77,182 more |

The first rung gives what the 1 M test gave before (6,206 weefams), now with r999 and profiles built in the workflow.

## Part A: the HPC runs, in order

Each run has its own directory under `<base>/weefams_runs/weefams/`, a copy of `hpc/weefams/`. Submit from that
directory; resubmitting resumes.

### A0. Build image 0.8 (laptop; 0.7 before DuckDB and subset.py, 0.6 before SEARCH batched candidates, 0.5 before SEARCH's memory fix, 0.4 before shardfa and per-file shards, 0.3 before PCLUSTERS took --sample)

`container/build.sh` (amd64, with kfpfam's filter from `~/Documents/kfpfam/filter`, which needs `filter seeds`: kfpfam
9833cf6 or later). It writes `data/container/weefams_0.8_amd64.tar`.

### A1. The container (minutes)

Copy the tar to `weefams/`, then `cd weefams/00-container && sbatch run.sh`.
- **Check:** the log ends with `weefams.py`'s self-check, `stages ok` and `filter ok`.

### A2. The 1 M test (under an hour, about 30 tasks)

Copy `data/scale/sub1m.one.faa` and `data/scale/cl/c30_cluster.tsv` to `weefams/inputs/test-1m/`, then
`cd weefams/test-1m && sbatch run.sh`. It runs rung 1 of the laptop test above.
- **Check against the laptop:** 691 initial profiles, 6,955 tested, **6,162 weefams**, median self-recall 0.90, median
  cut 30.6 bits, 139,376 proteins covered. x86 HMMER differs in the last digits of scores, so within about 1%.
- **Check the kernel:** `filter` in `work/*/*/search_*.json` starts `avx512` or `avx2`, never `sse4.1`.

### A3. Check the cluster table

`CLUSTERS` must be two columns, representative then member, with each cluster's rows together (MMseqs2 `createtsv`
output is; otherwise `sort -k1,1`), members named as in `PROTEINS` (MGYP + digits).
- `PROTEINS` can be every MGnify protein: occurrence files hold protein ids as int64 (20 bytes an occurrence). Cluster
  members missing from `PROTEINS` aren't used. Searching all 5.7 × 10⁹ rather than the representatives multiplies
  SEARCH's cost and storage by about their ratio, so decide which with A4's numbers.
- Count clusters by size (`cut -f1 | uniq -c`), to set `LADDER`: each rung's profile count drives its search cost.

### A4. The ladder as a 10% trial

`cd weefams/ladder && PROTEINS=... CLUSTERS=... SAMPLE=0.1 FRAC=0.02 sbatch run.sh`
- **Read before full**, per rung: the summed `occurrences` in `work/*/*/search_*.json` (20 bytes each, about a tenth of
  full's), `trace.tsv` and `report.html` (SEARCH, VTREE, WCOLLECT, CHAIN above all; PCLUSTERS's time), the weefam count,
  and `results/initial/pclusters.tsv`.
- With 10% of the proteins, clusters keep about a tenth of their members, so a rung's minimum excludes far more clusters
  than at full scale: read the trial for resources, not for counts.

### A5. The ladder at full scale

`mkdir weefams/ladder-full && cp weefams/ladder/run.sh weefams/ladder-full/`, then from there
`PROTEINS=... CLUSTERS=... sbatch run.sh`. One head job runs every rung in turn (30 days at most).
- **Watch** each rung's first SEARCH tasks' `occurrences`; `scancel` the head job if the projected sum won't fit.
- **Bring back** per rung: `results/wcollect/weefams.{hmm,tsv,chain.npz}`, `results/chain/`, `results/initial/pclusters.tsv`,
  `trace.tsv`.

## Part B: development, once a library exists

In order of value. kfpfam earns its place where short models meet short sequences, so B1 to B3 use it.

### B1. Profile reads with weefams (kfpfam's core use)

Built in kmer-functional-profiler and the raw-reads pipeline (commits not pushed yet: kfpfam `9833cf6`,
kmer-functional-profiler `9b7402a`, the pipeline `e549b80`). A ladder gives one library per rung: concatenate them
(names are unique: `wee_m<min>_<node>`).
- **Reads:** in the pipeline's `hpc/pfam-arms`, `WEEFAMS=<weefams.hmm> KFP=<kmer-functional-profiler> sbatch
  weefams_setup.sh` (after `kfpfam_setup.sh`), then `run.sh` adds the arms `kfpfam_top_weefams` and `current_weefams`
  (`hmmsearch`, the truth) and writes `results/compare_weefams.tsv`. `current_weefams` costs what the library's columns
  cost against Pfam's: check the weefam count first.
- **Proteins (benchmark):** hm-annotate, `COLLECTION=weefams HMM=<weefams.hmm>`, and `PROFILE=true` for each protein's
  cost by both tools.
- **Expect:** with 2,547 Pfam models of 40–100 columns as stand-ins, kfpfam top was 14× `hmmsearch` on 309,149 read ORFs
  (2.6× on whole proteins), none missed.

### B2. The decoy audit (weefams.md § 4.1 step 7)

All weefams once, through kfpfam, against a shared decoy set (reversed and low-complexity proteins); raise or flag the
cuts that decoys pass. About 3 CPU-h at 10⁶ weefams. Use top's method with seeds and bars from each weefam's own cut.

### B3. Homology links between weefams (for merging above the vertical tree)

Search the weefams' member cores (50–100 residues, about 10 a weefam) against the library: short against short,
kfpfam's best case. Test first on the laptop ladder's rung-1 library (kept in the session's scratch): kfpfam against
`hmmsearch` for cost and links, and the Pfam oracle's gain at that scale before building more. Across rungs, this is
also how a later rung's weefams would be linked to an earlier rung's.

### B4. Per-run cuts for reads (weefams.md § 4.3)

Recompute each weefam's cut at the run's Z from its calibration; check on decoy reads first (calibrating at −12 bits let
about 1 reversed read in 1,000 pass).

### B5. Recruiting rounds against chopped proteins (optional)

If finished weefams should recruit more members, search them against overlapping 50-residue pieces of the proteins (step
25) and keep a hit only if its centre is in its piece's middle half. On pieces kfpfam found exactly what `hmmsearch`
found, about 7× cheaper (stand-ins).

### B6. Chaining across rungs, horizontal trees, extension (weefams.md § 4.2)

Chaining runs per rung (CHAIN). Rungs' weefams share no proteins (a covered protein is left out of later rungs), so
links across rungs need B3. Extension into full families works on whole proteins with long models: use `hmmsearch`.

## Open questions

- **COVER:** a protein half covered by one rung leaves its other half to no later rung. 0.5 is a first setting; the
  share of residues left uncovered in excluded proteins (from `covered` and the proteins' lengths) would show its cost.
- **Ladder steps:** `50 25 10 5`, or finer at the small end where clusters are most numerous; set from A3's counts.
