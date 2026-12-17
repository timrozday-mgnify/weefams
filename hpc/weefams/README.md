# weefams: HPC runs on Slurm with Singularity

One directory per run of `nextflow/weefams.nf` (method: `docs/weefams.md`). Every path is relative, for this layout:

```
<base>/weefams/                               the repository (only nextflow/ is used: the code is in the image)
<base>/weefams_runs/weefams/                  a copy of this directory
    site.config  common.sh                    shared by every run
    weefams_0.16_amd64.tar            copied from the laptop's data/container/ (container/build.sh)
    weefams_0.16.sif                  built by 00-container
    inputs/test-1m/                           sub1m.one.faa and c30_cluster.tsv (from the laptop's data/scale/cl/)
    <run>/run.sh                              results/, work/ and the head job's log land here
```

Submit each run from its own directory (`run.sh` checks this):

```bash
cd weefams/00-container && sbatch run.sh   # first: the .sif from the Docker archive, and its smoke test
cd weefams/test-1m && sbatch run.sh        # then: the laptop test on Slurm (about 30 tasks, under an hour)
# then the ladder as a 10% trial, on the full inputs with a tenth of the proteins:
cd weefams/ladder && PROTEINS=/path/to/proteins.fa.gz CLUSTERS=/path/to/clusters_30.tsv SAMPLE=0.1 FRAC=0.02 sbatch run.sh
# then the ladder at full scale, in a directory of its own so the trial's rungs aren't resumed:
mkdir weefams/ladder-full && cp weefams/ladder/run.sh weefams/ladder-full/
cd weefams/ladder-full && PROTEINS=/path/to/proteins.fa.gz CLUSTERS=/path/to/clusters_30.tsv sbatch run.sh
```

`sample10/` and `full/` still run one search of a given `PROFILES` file, as before the ladder.

A resubmission resumes (`-resume`), as long as the image is the same: a run started on an older image keeps its old `run.sh` (and that image's `.sif`), since a new image reruns every task. Results:
- `results/wcollect/weefams.hmm`: the library (HMMs with GA lines);
- `results/wcollect/weefams.tsv`: every candidate tested;
- `results/wcollect/weefams.chain.npz`: members, core coordinates and windows, for chaining (docs/weefams.md §3.9);
- `results/chain/weefams.chaintree.npz`: the chaining merge tree, cut anywhere later;
- `results/chain/weefams.chains.tsv`: the chains at merge score ≥ 0.9 (`--chain_stop`).

## test-1m

The initial profiles are built from the 30% clusters of ≥ 25 members (691), and searched against the first 1 M MGnify90 representatives, with the exact vertical tree (`--frac 1`). The laptop (image 0.3, kfpfam's r999 search) gave 691 initial profiles (median 336 columns), 6,955 candidates tested, 6,162 weefams, median self-recall 0.90, median cut 30.6 bits, and 139,376 proteins covered (`results/exclude/exclude.npz`). x86 HMMER can differ from arm64 in the last digits of scores, so expect counts within about 1%.

**Check the kernel** in the same run: `filter` in `work/*/*/search_*.json` is the filter's last line, and starts with `avx512` on a node that has VBMI (`avx2` elsewhere, never `sse4.1` on Codon).

With 2 profile chunks a chunk is 3 tiles, so SEARCH's join uses 3 threads of 16 here; at full scale a chunk is some 75.

## ladder

Weefams in rungs (`ladder/run.sh`; plan: `docs/weefams-hpc-plan.md`). Each rung:
1. builds its initial profiles from the clusters with at least its minimum members not yet covered (`LADDER`, default
   `50 25 10 5`), up to 500 members each (lowest name hash), with FAMSA and `hmmbuild --fast`, as the 1 M test's;
2. searches them against the proteins not yet covered: kfpfam's filter in its r999 mode (a T per profile from θ 6.4,
   bar 17, gate 16.5, hand-off 23.25), then HMMER at E ≤ 10⁻³ over those proteins;
3. builds weefams (named `wee_m<min>_<node>`), and marks as covered the proteins whose residues its occurrences cover
   by `COVER` (0.5) or more. Every later rung leaves those out, as proteins searched and as cluster members.

- **Inputs:** `PROTEINS` as `full`'s (any number: all 5.7 × 10⁹ MGnify proteins, or the MGnify90 representatives), one
  FASTA or a glob of several (`PROTEINS='release/mgy_proteins_*.fasta.gz'`: read in name order, plain or gzip), and
  `CLUSTERS`, two columns (representative, member) with a cluster's rows together, as MMseqs2's `createtsv` writes them,
  members named as in `PROTEINS`. Members missing from `PROTEINS` aren't used. With `SAMPLE`, clusters are sized by their sampled members only, so scale `LADDER` by `SAMPLE` (`SAMPLE=0.1 LADDER="100 25"` picks about what `"1000 250"` picks at full scale).
- **Outputs** per rung, in `rung_m<min>/`: `results/wcollect/weefams.hmm` (the rung's weefams), `results/initial/`
  (`initial.hmm`, `pclusters.tsv`: each cluster's members, those left and those used), `results/exclude/exclude.npz`
  (every rung's covered proteins so far, a bitmap over MGYP numbers), `trace.tsv`, `report.html`.
- **Resuming:** a rung with `exclude.npz` is skipped; an unfinished one resumes. Rungs run one after another in one head
  job, so the head job's time limit (30 days) must cover all of them.
- **Cost:** rung 1 shards `PROTEINS` in one task per file (SHARD_PART; with a glob of a release's files they run
  together), at gzip's speed (shardfa: about 2 M proteins a second a task). Each later rung shards the previous rung's
  `results/shards/` instead (symlinks into its `work/`: keep every rung's `work/` until the ladder is done), one task
  per shard, leaving out what is now covered. Each rung also reads its proteins for coverage, and the cluster table
  once (PCLUSTERS, one task).
  The search is the bulk, as before; later rungs search fewer proteins with more, smaller profiles.
- **Laptop test** (1 M representatives, `25` then `10`): see `docs/progress.md`.

## pieces

Clustering of 100-residue pieces of the MGnify90 representatives to 30% and below (`phase4/pieces.py`; plan, costs and
steps: `docs/weefams-pieces-hpc.md`). One job per hash fraction `FRAC`, each recording every stage's wall, CPU, peak
memory and disk, so that `pieces.py scale f*/` can extrapolate to the full 6.3 × 10⁹ pieces:

```bash
cd weefams/pieces && RELEASE=/path/release CLUSTERS=/path/clusters_30.tsv FRAC=0.00390625 sbatch --mem=128G run.sh
```

Outputs per fraction in `f<FRAC>/`: `stages.tsv`, `summary.json`, and `clusters.tsv.gz` (representative, member;
members `MGYP…_<start>`), which is a ready `CLUSTERS` for a ladder over pieces.

## pieces30

The pieces of the MGnify90 representatives clustered to 30%, for weefams: no profile rounds, sharded, with a
cross-shard join (`docs/weefams-pieces-hpc.md`, "The 30% pipeline"). Not under sbatch: `run.sh` submits three
chained jobs (chop, a shard array, final):

```bash
cd weefams/pieces30 && RELEASE=/path/release CLUSTERS=/path/clusters_30.tsv bash run.sh
```

- **Settings:** `FRAC`, `SHARDS` (8), `RUNG30` (`cluster`; `linclust` for a linear 30% rung on CPUs; `gpuclust` for
  a linear one on GPUs, `GRES` default `gpu:1`), `PARALLEL` (2 shards at once), `OUT`.
- **Output:** `$OUT/clusters.tsv.gz`, the weefams `CLUSTERS` for pieces.

## reps, then the ladder over piece clusters

Weefams from pieces30's 30% clusters (`docs/weefams-fullscale.md`, stage 0 then A). The ladder needs the proteins the
pieces were cut from, whole: `reps/run.sh` writes them (`pieces.py chop --whole`, the same `FRAC` and hash as
pieces30's chop), one gzip FASTA a shard, so the ladder's first rung shards them in parallel.

```bash
# 1. the trial: pieces30's 1/64 run (g0.015625r: 26.0 M proteins, 70.2 M pieces, 22.5 M clusters)
cd weefams/reps && RELEASE=/path/release CLUSTERS=/path/clusters_30.tsv FRAC=0.015625 OUT=f0.015625 sbatch run.sh
mkdir ../ladder-p64 && cp ../ladder/run.sh ../ladder-p64/ && cd ../ladder-p64
PROTEINS="$PWD/../reps/f0.015625/fasta/proteins_*.fa.gz" CLUSTERS=../pieces30/g0.015625r/clusters.tsv.gz \
    LADDER="100 25 10 5" PER=1000000 FRAC=0.08 sbatch run.sh
# 2. full scale, once pieces30's full run has written out/clusters.tsv.gz
cd weefams/reps && RELEASE=/path/release CLUSTERS=/path/clusters_30.tsv SHARDS=64 OUT=full sbatch run.sh
mkdir ../ladder-pfull && cp ../ladder/run.sh ../ladder-pfull/ && cd ../ladder-pfull
PROTEINS="$PWD/../reps/full/fasta/proteins_*.fa.gz" CLUSTERS=../pieces30/out/clusters.tsv.gz \
    LADDER="<from the trial>" sbatch run.sh
```

- **Two different `CLUSTERS`:** `reps` takes the whole-protein 30% table pieces30 was given (members `MGYP<digits>`);
  the ladder takes pieces30's `clusters.tsv.gz` (members `MGYP…_<start>`). `reps` stops on a table of pieces, and its
  log ends with the proteins written: that should equal pieces30's `summary.json` `proteins` (1,661,142,385 for
  `full30`).
- **No `SAMPLE`:** a pieces30 trial is already a hash fraction of the proteins, and its clusters were made at that
  density, so `reps` with the same `FRAC` gives exactly its proteins.
- **Rung sizes:** at 1/64, ≥ 100 members is 46.6 k clusters and ≥ 25 is 199 k. A full-scale cluster holds about 64×
  its trial members, so the trial's `100 25` stands for about `6400 1600` at full scale. Set the full `LADDER` (from
  ≥ 1,000, `weefams-fullscale.md`) from the trial's `pclusters.tsv` counts and each rung's SEARCH CPU in `trace.tsv`.
  Never the default `50 25 10 5` at full scale: ≥ 50 there is tens of millions of profiles.
- **Chunks:** SPLIT_PROFILES makes at least one chunk per 50,000 profiles (kfpfam's index holds < 65,536), whatever
  `CHUNKS` says, so a large rung doesn't fail in PREP_CHUNK. SEARCH tasks are shards × chunks.
- **Members:** `min_members` counts pieces; each profile is built from ≤ 500 pieces of 100 aa (PEXTRACT cuts them),
  so initial profiles are about 100 columns.
- **PCLUSTERS** reads the whole table in one Python pass each rung (~4.5 × 10⁹ rows at full scale: hours; 72 h
  allowed). Its `pmembers.npy` is 32 B a member used; PEXTRACT maps it rather than loading it.
- **Then Stage B** (`recruit/`, `FROM=../ladder-p64`, the same `PROTEINS`).

## gpuclust

The benchmark of `explore/gpuclust.py`, the Linclust-shaped clusterer in CuPy, on one GPU (`docs/weefams-pieces-hpc.md`,
Steps on the HPC, 8). It runs in the weefams image (CuPy in it) and needs
`../inputs/gpuclust/{pieces,cons0}.faa` from the laptop's `data/review/gpuclust/`. Then `cd weefams/gpuclust && sbatch run.sh`.

## subset

Development subsets, so a ladder runs in hours (`phase4/subset.py`, one DuckDB job): whole 30% groups, drawn at random
to about `TARGET` proteins each, of two kinds.
- `pfam`: groups whose main Pfam family (the family most of its members hit) is one of `FAMILIES` (200) families drawn at
  random from those that are the main family of at least `MIN_GROUPS` (50) groups: few families over many groups, so
  many groups' profiles share Pfam annotations and merge.
- `dark`: groups with no member hit by any Pfam family in the release.

```bash
cd weefams/subset && RELEASE=/path/release CLUSTERS=/path/clusters_30.tsv sbatch run.sh
```

Outputs, per subset: `out/<subset>/proteins.faa`, `clusters.tsv` (the groups' rows of `CLUSTERS`), `groups.tsv`
(representative, members, members with Pfam, main family); `out/families.tsv`, `out/summary.json` (groups, proteins,
singletons and groups by size, per subset). Whole groups are kept, so the ladder's minimums mean what they mean at full
scale. `MIN_SIZE` draws only groups of at least that many members (most groups are singletons). Then a ladder per
subset, without `SAMPLE` (the commands are in `subset/run.sh`).

## propose

Part C's experiment (`docs/weefams-hpc-plan.md`, C5) on a subset: profiles proposed from the residues a first rung's
weefams leave uncovered, in 30% groups (`cluster/`) and in groups of a weefam's proteins (`weefam/`), every testable
candidate run through `weefams.nf` on the masked proteins, then what each lite gate would keep (`summary.txt`).
`MASK` is that first rung (a weefams.nf run on `PROTEINS`, one FASTA, no `SAMPLE` or exclusion). Three submissions,
each resumable:

```bash
cd weefams/propose
export MASK=../ladder-dark/rung_m25 PROTEINS=../subset/out/dark/proteins.faa CLUSTERS=../subset/out/dark/clusters.tsv
STEP=propose sbatch run.sh                                  # 32 CPUs: propose.py, both kinds of group
STEP=global sbatch --cpus-per-task=2 --mem=8G run.sh        # head job: three weefams.nf runs on masked.faa
STEP=report sbatch --cpus-per-task=4 --mem=96G run.sh       # summary.txt
```

`NGROUPS` (3,000) groups of each kind, spread over the sizes; `MIN_MEMBERS` 10; piece edges `EXTRA_BITS` (5) over
E ≤ 1. The global runs shard as the subset ladder does (`PER` 500,000, `FRAC` 0.4).

## sample10

The full run's inputs with 10% of the proteins, kept by a hash of the name (`--sample 0.1`, the same proteins whatever the order or sharding). It costs about a tenth of `full`, and checks resources, storage and output sizes before committing to the full run.
- **Vertical tree:** `--frac 0.02` keeps its protein sample at about 2 M, the same as `full` (0.002 of 10⁹).
- **Cut:** still set for 10⁹ targets, so its weefams are comparable with `full`'s. There will be fewer of them, from fewer members per window.
- **What to read before `full`:**
  - SEARCH's `occurrences` in `work/*/*/search_*.json`. Their sum is about a tenth of `full`'s occurrence storage.
  - Peak memory and time per task, in `trace.tsv` and `report.html` (written in the run directory), above all SEARCH, VTREE, WCOLLECT and CHAIN.
  - The number of weefams. `full` should have somewhat more, from more members per window.

## full

- **Inputs:**
  - `PROTEINS`: one FASTA, plain or gzip, any line wrapping. Protein ids are int64, so all of MGnify's proteins fit.
  - `PROFILES`: the initial profiles, one HMM file.
- **Sizes:** the defaults are for about 10⁹ proteins and 10⁵ profiles; `run.sh` lists them with their reasons. Set `PER`, `CHUNKS`, `BATCHES` and `FRAC` to change them.
- **Compute:**
  - about 1.7 × 10³ CPU-h in all (laptop CPU-h, scaled from measurements; x86 isn't timed), 98% of it in SEARCH: about 2,000 tasks of about 0.8 CPU-h, each on 16 CPUs and 32 GB;
  - VTREE is one 128 GB task;
  - SHARD_PROTEINS is a single pass of a few hours, and writes an uncompressed copy of the proteins.
- **Storage, still unmeasured:** SEARCH keeps every occurrence (20 bytes each: int32 window and residues, int64 protein) in `work/`. Occurrences per protein grow with the number of overlapping profiles: the 1 M test had 4.1 per protein with 691 profiles.
  - At 10⁹ proteins, that means anywhere from about 0.1 TB to several TB.
  - Check after the first SEARCH tasks finish: `occurrences` in `work/*/*/search_*.json`, times the number of SEARCH tasks.
  - Stop the run (`scancel` the head job) if that sum won't fit; it resumes where it stopped.
- **Vertical tree:** it is built from proteins with hash < `FRAC` (2 × 10⁻³, about 2 M proteins).
  - Jaccard estimates depend on the sampled proteins per window, not on the fraction.
  - The 1 M test is exact, so this is twice its sample.
  - It is the one setting not tested at scale. The 1 M test shows what sampling costs (`docs/phase4.md`, "vertical tree in segjoin": ARI .78–.97 at 5% of 1 M).
- **Member samples:** each window's sample is drawn below a hash threshold set from the same protein sample. It is the exact bottom-600 when the sample holds ≥ 600 proteins, and about 1,200 expected members otherwise. Each build batch reads only its own members.
