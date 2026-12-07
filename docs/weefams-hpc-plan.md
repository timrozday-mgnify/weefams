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

### A0. Build image 0.16 (laptop; 0.15 before MMseqs2 and pieces.py, 0.14 before the TILE_PLAN split, the merges table, WBUILD information columns and WEXTRACT's wocc tree record, 0.13 before TILE, the weak-merge comparison, provisional weefams, COVERED from accepted weefams and SEG_W, 0.12 before propose.py's streamed mask, numpy weefam groups, component-skipping and k-mer-prefiltered piece alignment, and CHAIN in parts, 0.11 before CHAIN, WBUILD and WEXTRACT for dense occurrences, 0.10 before VTREE's bottom-k sample, sweep and pair counts, 0.9 before covered streamed its occurrences, 0.8 before SEARCH's Viterbi call and propose.py, 0.7 before DuckDB and subset.py, 0.6 before SEARCH batched candidates, 0.5 before SEARCH's memory fix, 0.4 before shardfa and per-file shards, 0.3 before PCLUSTERS took --sample)

`container/build.sh` (amd64, with kfpfam's filter from `~/Documents/kfpfam/filter`, which needs `filter seeds`: kfpfam
9833cf6 or later; SEARCH's Viterbi call needs eff54e4, branch filter-span). It writes `data/container/weefams_0.16_amd64.tar`.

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
- **Bring back** per rung: `results/wcollect/weefams.{hmm,tsv,chain.npz,merges.tsv}`, `results/chain/`,
  `results/initial/pclusters.tsv`, `trace.tsv`, and the tree record for selecting after the run
  (weefams-hierarchy.md): `results/vtree/{vtree.pkl,wsample.npz}` and `results/wextract/wocc_*.npz`. The
  `results/` entries are symlinks into `work/`, so copy them before cleaning it.

### A6. Part C at HPC scale (the `dark` subset)

1. `cd weefams/subset && RELEASE=... CLUSTERS=... sbatch run.sh` (the `dark` and `pfam` subsets).
2. The `dark` subset's ladder, as `subset/run.sh` says (`ladder-dark/`, `LADDER="25 10 5"`, `PER=500000 FRAC=0.4`):
   its `rung_m25` is the mask, and `rung_m10` the ladder's own next step to compare with.
3. `weefams/propose` (hpc/weefams/README.md, "propose"): `STEP=propose`, then `global`, then `report`.
- **Read in `summary.txt`:** per kind of group, candidates feeding a weefam, residues covered, density (candidates and
  columns a group), and the lite gates' trade-off, now with groups of hundreds of members.
- **Compare with `rung_m10`** (`STEP=compare RUNG=../ladder-dark/rung_m10`, `explore/rung_cover.py`): the residues
  its weefams cover of what `rung_m25` left, against `global_*`'s, and what each adds beyond the other.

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

## Part C: beyond the cluster ladder (plan, 2026-11-28)

Every stage after the first is one loop, run with looser groups each time:

1. **Propose** profiles from the residues no weefam covers, inside a group of probably related proteins.
2. **Gate** each inside its own group: the weefam build's test (`build_trim` on the training members, read-fragment
   self-recall of the held-out members at the cut for 10⁹ proteins). A profile that fails is dropped before any search.
3. **Recruit** the survivors against every protein, uncovered residues only: SEARCH, as now.
4. **Merge and build:** the vertical tree, the build and the cuts, as now.
5. **Mask** what the new weefams cover.

Global cost is about (profiles past the gate) × (residues still uncovered); within-group cost is about the sum of
the squares of the group sizes, with groups capped by sampling. Neither is ever an unconstrained all-vs-all.

### C0. What every stage needs

- **A residue mask** in place of protein exclusion (`COVER`): an interval list per protein, and searches over the
  uncovered segments. On the 1 M test, 93% of uncovered residues are in proteins with no occurrence at all, so it
  matters little there. It matters once Pfam covers most multi-domain proteins and their uncovered regions are the
  targets.
- **Occurrences stand in for weefam hits** in the mask: the occurrences of windows in accepted weefams, rather than a
  search of every new weefam each stage. Check once on a slice against a real search of the weefams.
- **Provenance per weefam** (stage and group). Pfam can't be the answer key for Pfam-seeded weefams; held-out
  self-recall and reads carry the evaluation.

### C1. Pfam-seeded weefams

- **Initial profiles:** Pfam 38.1, cut into 50-column windows (step 25; models under 50 columns whole). The build's
  context and 40–100-column trim do the trimming and extending; self-recall drops the bad windows.
- **Occurrences without SEARCH:** from the release's `mgy_proteins_pfam` table (the same release, Pfam 38.1): which
  windows from `hmm_from..hmm_to`, residues by interpolation in the envelope. HMMER only if interpolation is too rough,
  and then only for the ≤ 300 sampled members a weefam aligns (`hm-annotate ENGINE=release` re-aligns release pairs).
- **Then recruit** the weefams against all proteins (SEARCH): members below GA and fragments. The first mask.
- **Smarter splitting, if the crude one loses:** cuts where many release hits start or end inside a model, and at
  low-information stretches. Compare with the crude chop on the reads test first, on `subset.py`'s `pfam` subset.

### C2. Large 30% groups, uncovered regions

A ladder of group sizes (500+, 100+, 50+, 25+, 10+), each rung searching fewer uncovered residues. Proposals inside a
group by one of the methods below (C4); C5's first result compares two of them.

### C3. Groups the weefams define, looser each round

| level | group | candidates within it |
| --- | --- | --- |
| C3a, anchored slots | proteins whose uncovered region lies between the same two weefams (or chains), in order | the slot's regions aligned directly, similar lengths |
| C3b, shared architecture | proteins sharing ≥ k weefams, across 30% groups | the uncovered regions all-vs-all (C4) |
| C3c, shared neighbourhood | proteins sharing any weefam, chain or clan of chains | the same, smaller k, capped groups |
| C3d, residue clustering | the uncovered regions themselves | MMseqs2 cascaded clustering, 30% then lower |

Genomic neighbourhood (adjacent genes on a contig) is a constraint independent of sequence, if the sequence levels
run dry.

**Stopping:** newly covered residues per CPU-hour, per level; stop a level below a fixed rate. Report what is left:
disordered, low-complexity and transmembrane-only regions, linkers under 40 residues (extend the neighbouring weefam
instead), singletons.

### C4. How to align inside a group: set by how many pieces the group leaves

| pieces (50 aa, step 25) | method | tool |
| --- | --- | --- |
| up to ~10⁵ (a 30% group, a slot) | every pair, SIMD Smith-Waterman | pyopal (Opal), or MMseqs2 `--exhaustive-search` |
| ~10⁵–10⁷ (C3b, C3c) | k-mer prefilter at the loose rate the group allows, then SW | MMseqs2 `-s 7.5`, DIAMOND `--ultra-sensitive` |
| beyond (C3d) | clustering, not all-vs-all | MMseqs2 cascaded clustering, DIAMOND's clustering |

The 60-residue all-vs-all rejected for SEARCH (cross-cluster pieces score a median 31 bits; at 2 × 10¹⁰ pieces no
seed rule keeps more than ~30% of them at the random rate needed) doesn't carry over: inside a group the pieces are
closer, and few enough to align every pair. From piece alignments to regions (as ADDA did): a graph of pieces with
significant alignments as edges, a protein's touching pieces joined, a component's regions a candidate.

Without sequence all-vs-all: structure domain parsers (Merizo, Chainsaw) on the ESM Metagenomic Atlas's MGnify90
structures, Foldseek to cluster the domains. Check first how much of this release the atlas covers, and whether
domain-sized pieces suit weefams (40–100 columns, often sub-domain).

### C5. First result: proposing in 30% groups (`explore/propose.py`, laptop)

The 1 M sample's own 30% groups with ≥ 10 members (3,142; 1,432 with ≥ 10 members holding an uncovered segment of
≥ 40 aa), masked by the 1 M test's accepted weefams' occurrences. Two ways of proposing, the same gate:

| | msa: group alignment, runs of ≥ 40 match columns mostly uncovered | pieces: uncovered segments in 50-aa pieces, every pair aligned (pyopal), E ≤ 1 over the group's pairs, components |
| --- | ---: | ---: |
| candidates (≥ 5 training members) | 1,594 (1,331) | 2,681 (1,390) |
| past the gate | 344 | 344 |
| uncovered residues covered | 818,138 (13.1%) | 832,725 (13.3%) |
| CPU-s, all groups | 78 | 114 (78 aligning 232,008 pieces) |

- **They find different regions:** 531 k residues by both, 287 k by msa only, 302 k by pieces only; together 18%.
- **Partly covered groups yield most:** together 24% of their uncovered residues (264 groups), against 16% in groups
  with nothing covered (878) and 17% in mostly covered ones (290).
- **The gate is strict on small groups:** median held-out recall 0.25. These groups have 10–24 members, so about 5–12
  training members a candidate.
- **Caveats:** these groups were clustered within the sample (81% of its proteins are singletons), so they are
  small; the `dark` subset's whole HPC groups are the real test. And whether the gate predicts a weefam that recruits
  and passes after the global search is not measured yet: next, run the survivors through SEARCH, the tree and the
  build.

**Looser groups (C3c):** each accepted weefam's proteins, whatever their 30% group (`--by weefam`; 4,709 groups
tested, median 20 clusters a group). Groups overlap, so residues are summed per group, not a union.

| | msa | pieces |
| --- | ---: | ---: |
| candidates | 3,974 | 56,405 |
| past the gate (spanning ≥ 2 clusters) | 276 (273) | 1,739 (1,671) |
| uncovered residues covered | 1.1% | 6.3% |
| CPU-s | 1,193 | 2,403 |

- **Pieces win where groups are loose:** 5.6× the alignment's residues at 2× its cost. A whole-protein alignment of
  mixed architectures has few columns most members share.
- **All pairs cost 2.3 µs each** (Opal, 50 × 50, Python's per-query loop included): 992 M pairs in 2,271 CPU-s.
  Edges are 0.5% of pairs here, against 8% inside 30% groups.

**Pseudo-alignment as a prefilter** (`--features`): which exact edges cheap k-mer rules keep, against the share of
all pairs they pass.

| rule | edges kept, 30% groups | pairs passed | edges kept, weefam groups | pairs passed |
| --- | ---: | ---: | ---: | ---: |
| ≥ 1 shared exact 3-mer | .966 | .497 | .968 | .414 |
| ≥ 2 shared exact 3-mers | .894 | .225 | .896 | .136 |
| ≥ 2 shared 3-mers on one diagonal | .845 | .127 | .845 | .046 |
| ≥ 3 shared 4-mers, reduced alphabet (Murphy 10) | .903 | .265 | .917 | .185 |
| ≥ 2 reduced 4-mers on one diagonal | .920 | .264 | .930 | .181 |

- **A constant factor, not a new scaling.** The rate at which random 50-residue pieces share words is fixed by the
  piece length, so a filter passes a fixed share of pairs: 5–20× fewer alignments at 85–93% of edges. The group
  constraint is what scales; the filter makes each group cheaper.
- **Lost edges cost less than they seem** if the component survives through other edges; candidates lost is the
  measure, not measured yet.
- **The two-hit diagonal rule is MMseqs2's prefilter** (with similar, not only exact, k-mers), so for groups too big
  for all pairs, MMseqs2 rather than a new pseudo-aligner.

**Candidates lost to a prefilter** (`--prefilter`: an edge needs the SW score and the rule; 789 weefam groups):
none are lost; the yield rises. No filter: 272 past the gate, 5.9% of uncovered residues; d3 ≥ 2: 321, 6.5%; r4 ≥ 3:
298, 6.2%; s3 ≥ 2: 297, 6.2%. Fewer edges split components that had chained unrelated regions together, so
connected components over-merge: a stricter linkage (two edges, or average linkage on the pieces) is worth trying.

**Past the gate, then the whole pipeline** (`explore/propose_global.py`: `weefams-local` on the 1 M proteins with
covered residues as X, the gated candidates as initial profiles; `search-confident`'s SEARCH):

| | 30% groups, msa | 30% groups, pieces | weefam groups, pieces |
| --- | ---: | ---: | ---: |
| candidates | 344 | 344 | 1,739 |
| giving ≥ 1 weefam | 96% | 96% | 86% |
| weefams (median self-recall) | 694 (0.95) | 669 (0.95) | 914 (0.88) |
| uncovered residues covered (of all 131 M) | 1.43 M | 1.35 M | 1.15 M |
| of those, outside the candidates' own groups | 71% | 70% | 47% |
| median members a weefam, share outside its groups | 43, 0.63 | 43, 0.61 | 27, 0.40 |

- **The gate's passes hold up:** 86–96% of them make weefams that pass self-recall against every protein. Its
  misses are not measured: running the failed candidates the same way would show what the gate drops.
- **Recruitment is most of the gain:** 70% of the residues the 30% groups' weefams cover are in other groups' proteins.
- **The levels add:** msa and pieces in 30% groups 1.76 M together (1.02 M shared); the weefam groups' 1.15 M
  overlaps them by 0.31 M. All three about 2.6 M, 2% of the uncovered residues, from groups of the 1 M sample (small;
  the HPC's groups are the real test).
- **Cost:** each global run took 19–30 s on 6 threads, next to 34 s (30% groups) and 7 min (weefam groups) of
  proposing.

**What the gate drops** (`--save-hmm failed`: testable candidates under the gate's recall, through the same run):

| | 30% groups, msa | 30% groups, pieces | weefam groups, pieces (1,000 groups) |
| --- | ---: | ---: | ---: |
| failed candidates | 986 | 1,044 | 628 |
| giving ≥ 1 weefam (passed candidates: above) | 84% (96%) | 89% (96%) | 67% (86%) |
| weefams (median self-recall) | 1,511 (0.96) | 1,513 (0.96) | 373 (0.86) |
| uncovered residues covered | 3.03 M | 2.91 M | 0.67 M |

- **In 30% groups the gate drops more than it keeps:** its failures cover twice the residues its passes do, and
  their weefams pass self-recall as often. With 5–12 training members and a handful of held-out fragments, the
  held-out recall at a 10⁹ cut says more about the group's size than the region. The whole-pipeline test, with the
  recruited members, decides better.
- **In weefam groups it separates somewhat** (67% against 86%), but its failures still add a sixth of what its
  passes cover.
- **So the gate as built is too strict to drop candidates outright.** Either let every testable candidate through to
  the global search and the build's own test (what the global runs cost here is seconds), or gate on something
  that doesn't need many members: decoy scores, information per column, or low-complexity and disorder masks.

**Stricter linkage** (the same 789 weefam groups; the gate's passes, so read it against the gate's caveat above):

| linkage | past the gate | uncovered residues covered |
| --- | ---: | ---: |
| connected components, E ≤ 1 | 272 | 5.9% |
| edges 5 bits over E ≤ 1 | 391 | **7.2%** |
| edges 10 bits over | 396 | 6.5% |
| two edges a protein pair | 314 | 7.0% |
| two edges a pair, and d3 ≥ 2 | 327 | 6.9% |
| d3 ≥ 2 alone | 321 | 6.5% |

5 bits over E ≤ 1 gives a fifth more than plain components; tighter thresholds start splitting real regions.

**No rejection, edges 5 bits over** (`--save-hmm all`, every testable candidate through the whole pipeline;
`explore/propose_lite.py`):

| | 30% groups, msa | 30% groups, pieces | weefam groups, pieces |
| --- | ---: | ---: | ---: |
| testable candidates (groups) | 1,330 (1,432) | 1,460 (1,432) | 5,460 (4,709) |
| feeding an accepted weefam | 87% | 91% | 80% |
| weefams | 2,129 | 2,177 | 2,275 |
| uncovered residues covered | 4.24 M | 4.13 M | 2.08 M |
| candidates a group: median (p90, max) | 1 (1, 3) | 1 (2, 4) | 0 (3, 17) |
| per 100 members with an uncovered segment | 5.9 | 6.5 | 1.8 |
| columns (per 1,000 uncovered residues of their groups) | 94 k (15) | 93 k (15) | 317 k (5.4) |

- **Three times the gated runs' coverage** (4.1–4.2 M against 1.35–1.43 M in 30% groups). All three runs together:
  5.93 M residues, 4.5% of the 132 M uncovered (pieces in both kinds of group: 5.39 M).
- **The reference set doesn't grow much without rejection.** About one candidate a group, 70 columns each. The
  ladder's own initial profile for a 30% group is the whole cluster's profile, median 336 columns (rung 1: 691
  profiles, 232 k columns). SEARCH's cost goes with columns, so a group's candidates cost about a fifth of its rung
  profile.
- **Little to save by rejecting:** 9–20% of candidates feed no weefam, the most any gate could drop. No in-group
  signal finds them on these groups (a median of 7 held-out members a candidate):

  | rule (weefam groups) | candidates kept | coverage kept |
  | --- | ---: | ---: |
  | the gate (fragment recall ≥ 0.5) | 0.47 | 0.69 |
  | region recall > 0 | 0.71 | 0.92 |
  | reject region recall 0 only with ≥ 5 held out | 0.87 | 0.96 |
  | reject region recall 0 only with ≥ 10 held out | 0.96 | 0.98 |
  | members ≥ 10 | 0.76 | 0.94 |

  In 30% groups every rule that drops more than a tenth of the candidates loses more than a tenth of the coverage.
  Decoys (reversed regions) never reached a cut, and information per column is fixed by the build's weighting
  (`ERE`), so neither separates.
- **Lite rejection, then:** reject only where the group gives the test enough evidence (region recall 0 with ≥ 10
  held-out members). It bites rarely on the sample's small groups; the HPC's groups are larger, so measure its
  reach on the `dark` subset before relying on it.

### C6. The `dark` subset at HPC scale (2026-12-03, Codon; image 0.13)

`hpc/weefams/propose` (`propose-dark/`) masked by `ladder-dark/rung_m25`'s accepted weefams: `NGROUPS` 3,000,
`MIN_MEMBERS` 10, `EXTRA_BITS` 5, `PREFILTER` d4r ≥ 2, every testable candidate through the whole pipeline on
`masked.faa` (5.0 M proteins, 413.7 M uncovered residues). A first run took the `pfam` subset's proteins with this
mask, which `propose.py` applies by position, and measured nothing; `run.sh` now refuses unless `PROTEINS` (and
`masked.faa`) hold `MASK`'s input names in order.

The subset: 3.35 M groups, 2.77 M of them singletons; 5,854 of ≥ 25 members (the ladder's first rung) and 92,539 of
5–24.

| | 30% groups, msa | 30% groups, pieces | weefam groups, pieces |
| --- | ---: | ---: | ---: |
| groups tested (their uncovered residues) | 1,941 (4.38 M) | 1,941 (4.38 M) | 678 (3.08 M, summed) |
| candidates; past the gate; gated residues | 1,930; 830; 26.3% | 2,725; 767; 27.8% | 3,141; 98; 7.0% |
| testable candidates | 1,606 | 1,624 | 385 |
| feeding an accepted weefam (laptop) | 89% (87%) | 87% (91%) | 51% (80%) |
| weefams (median self-recall) | 2,336 (1.00) | 2,310 (1.00) | 226 (0.93) |
| uncovered residues covered (of 413.7 M) | 1.25 M (0.30%) | 1.24 M (0.30%) | 0.24 M (0.06%) |
| of those, outside the candidates' own groups | 11% | 11% | 38% |
| median members a weefam, share outside its groups | 13, 0.00 | 13, 0.00 | 20, 0.29 |
| per 100 members with an uncovered segment | 5.4 | 5.5 | 2.5 |
| columns (per 1,000 uncovered residues of their groups) | 91 k (20.8) | 91 k (20.8) | 22 k (7.3) |
| proposing, CPU-s | 84 | 63 | 52 |

**Against the ladder's next rung** (`STEP=compare`, `explore/rung_cover.py`): `rung_m10` searched 4.63 M of the
proteins (96.5% of the uncovered residues: only proteins half covered by `rung_m25` were left out) and its weefams
cover 20.79 M (5.03%), in about 1.5 CPU-h used (4.0 allocated; WBUILD 0.6, SEARCH 0.5, PBUILD 0.4; no task over 41 s).

| | covered | shared with `rung_m10` | beyond it |
| --- | ---: | ---: | ---: |
| 30% groups, msa | 1.25 M | 0.86 M (68%) | 0.40 M |
| 30% groups, pieces | 1.24 M | 0.85 M (68%) | 0.40 M |
| weefam groups, pieces | 0.24 M | 0.01 M (3%) | 0.24 M |

- **The next rung is the better step:** 17× any propose run's coverage, for about a CPU-hour and a half.
- **Proposing in 30% groups repeats the next rung** (two thirds shared): both draw on the same clusters of ≥ 10
  members, whole-cluster profiles against uncovered stretches. What it adds beyond (0.40 M) is 2% of the rung's gain.
  Alongside the ladder, C2 isn't worth running.
- **Weefam groups find what the rung doesn't** (97% beyond it), but little: 0.24 M, 1% of the rung's gain, and only
  half their candidates feed a weefam. If at all, after the last rung, masked by every rung's weefams.
- **Little recruitment outside the group** (11% in 30% groups, against the laptop's 70%, which its within-sample
  clustering inflated). Most of the dark subset's uncovered residues are in singletons and small groups, which no
  in-group proposal reaches; only recruitment by weefams built elsewhere, or residue clustering (C3d), does.
- **No gate, confirmed on whole groups:** the gate (fragment recall ≥ 0.5) keeps 44–61% of the coverage; the lightest
  rule (region recall 0 with ≥ 10 held out) drops 5–7% of candidates and 3–4% of coverage, and moves the share
  feeding a weefam by at most 1 point.
- **Not in `summary.txt`:** the k-mer filters' lines and pairs aligned are empty (`propose.py` fills `pairs` and
  `edges` only with `--features`), and the cluster block prints once per cluster set. The global runs' costs aren't
  measured here.
- **What the ladder matches** (`STEP=ladder`, `explore/ladder_cover.py`): after `rung_m25`, `rung_m10` and `rung_m5`,
  6.8%, 12.1% and 14.3% of the 5.0 M proteins have an accepted weefam's occurrence (15.1% of residues at the end);
  a matched protein is a median 90% covered; 10% of proteins under 100 aa are matched, 51% over 400. COVERED left out
  0.7% more proteins than `rung_m25`'s accepted weefams match: it counts rejected weefams' occurrences too.

## Open questions

- **COVER:** a protein half covered by one rung leaves its other half to no later rung. 0.5 is a first setting; the
  share of residues left uncovered in excluded proteins (from `covered` and the proteins' lengths) would show its cost.
- **Ladder steps:** `50 25 10 5`, or finer at the small end where clusters are most numerous; set from A3's counts.
