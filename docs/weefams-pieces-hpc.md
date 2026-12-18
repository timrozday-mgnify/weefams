# Piece clustering on the HPC: pilot, then full scale

The method is in `docs/weefams-pieces.md`:
- cut the MGnify90 representatives into pieces of 100 residues every 50;
- run MMseqs2 Linclust at 50%, then `cluster` at 30% (`-s 4`);
- run two profile rounds, with consensus representatives and coverage 0.6 of both.

The full run is about 6.3 × 10⁹ pieces. This document covers:
- the scaling pilot that prices it;
- what it costs;
- how to run it.

## Why a pilot

Laptop runs of the whole ladder on nested fractions of the first 1 M representatives (`phase4/pieces.py`, image
0.16's code; 185 k, 746 k and 2.97 M pieces) give the shape of the cost, but not its size at full scale:

| stage | share of CPU at 3 M pieces | CPU exponent (cost ∝ pieces^b) |
| --- | ---: | ---: |
| Linclust 50% | 3% | 1.12 |
| `cluster` 30% | 10% | 1.03 |
| profile round 1 (`search`) | 46% | 1.37 |
| profile round 2 (`search`) | 39% | 1.34 |
| consensus, profiles, tsv, compose | 2% | ≈ 0.9–1.0 |

- **The profile searches are almost all of it, and they grow faster than the input.** Each profile finds more
  targets as the data gets denser, up to `--max-seqs` (1,000). Both CPU (alignments) and disk (the result database)
  follow the hits.
- **The extrapolation is the problem.** From 3 M to 6.3 × 10⁹ pieces is 2,000×:
  - a linear model gives about 8 × 10³ CPU-h;
  - the fitted exponents give about 1 × 10⁵ CPU-h and a 300 TB result database.
  
  The cap of 1,000 hits per profile should flatten the growth somewhere in between, but these samples can't say
  where.
- **So yes, a pilot pays.** Nested hash fractions of the real representatives, up to 1/64 (10⁸ pieces), cut the
  extrapolation to 64×. They also measure what the laptop can't:
  - x86 cores;
  - the 64-bit-ID MMseqs2 build the full run needs (6.3 × 10⁹ pieces exceed the default build's 4.3 × 10⁹);
  - memory under `--split-memory-limit`;
  - the real density of each fraction.
  
  A hash fraction f is exactly the full data at density f, so the fit is over the variable that matters.
- **It also guides the optimisations:**
  - The exponent of each stage shows where a pieces-optimised tool (`docs/weefams-pieces.md`, custom search) would
    pay.
  - `MAXSEQS` prices the cap.
  - `RUNGS` prices a single profile round.
  - The rung reductions in `summary.json` show how much a high-identity first rung would collapse at real density.

## What the pilot records

`hpc/weefams/pieces/run.sh` runs `pieces.py ladder` for one fraction in one job. It is the design of "Disk" below,
with the peak under 1 TB at full scale. In order, the job:
1. **chop:** one DuckDB pass reads `mgy_protein_sequences.parquet`, keeps the members of the 30% table (the MGnify90
   representatives) whose `hash(protein_id)` < f, and writes the pieces as `SHARDS` gzip FASTA files, by
   `hash(protein_id * 2 + 1)`.
2. **Per shard,** one at a time:
   - createdb (`--compressed 1`). Keys are global (shard k's from its first piece's number), but MMseqs2 20 keeps keys
     as 32-bit (4294967306 reads as 10). With `RUNG30=gpuclust` each shard's DBs keep their own keys (0..n-1) and
     `level` and the join add the shard's offset: full scale (4.49e9 pieces) runs past 2³², and full30's shard 7
     wrapped onto shard 0. The MMseqs2 join and the rounds put global keys in their DBs, so they need fewer than 2³²
     pieces;
   - Linclust at 50%, then its consensus representatives (align, result2profile, profile2consensus);
   - the shard's pieces DB is deleted, keeping its headers;
   - `cluster` at 30% (`-s 4`) over the consensus.
3. **Profile rounds** (`ROUNDS`, 2), over all shards together:
   - **plan:** the round's clusters, ranked by the pieces they hold; queries are those with ≥ 2 pieces, in chunks of
     `CHUNK` profiles;
   - per chunk: the targets' consensus, the queries' profiles, `search` (E ≤ 10⁻³, `MAXSEQS` hits), and each
     target's `TOPK` best-ranked queries; the chunk's files are then deleted;
   - **resolve:** the greedy cover in rank order gives the round's clusters.
4. **compose:** each piece's final cluster.

**Per stage,** in `f<FRAC>/stages.tsv`, one line a stage, named `kind@where` (`linclust@s3`, `search@r1q0.2`):
- wall seconds;
- CPU seconds (user + system, the child and its descendants);
- peak RSS;
- the run directory's peak and final size, polled every 15 s.

**Per fraction,** in `f<FRAC>/summary.json`:
- pieces and proteins;
- each level's input and clusters, per shard for the sequence rungs (`linclust50@s0`, `cluster30@s0`, …), then
  `round1`, `round2`;
- the final clusters: singletons, ≥ 5, ≥ 25, ≥ 100, the largest.

**Outputs:**
- `f<FRAC>/clusters.tsv.gz` holds (representative, member), sorted by representative. Members are named
  `MGYP<12 digits>_<start>`, with a 0-based start. It is the weefams pipeline's `CLUSTERS` for pieces (`hpc-propose`
  b503b8f: `profile-clusters` reads such a member as a 100-residue piece of that protein).
- `f<FRAC>/final.parquet` holds the same as (piece, cluster).

**Across fractions,** `pieces.py scale f*/` sums each stage kind (all shards, all chunks), fits log cost against
log pieces, and extrapolates to 6.3 × 10⁹ pieces: CPU-h, wall (at the pilot's parallel efficiency), peak RSS and
peak disk, with each kind's exponent. `pieces.py modules f*/` splits each kind's time by MMseqs2 module
(kmermatcher, align2clust, prefilter, align, …), for the GPU question.

## Pilot plan and cost

The fractions are of the 1.66 × 10⁹ representatives, about 6.3 × 10⁹ pieces.

**How the figures were made:**
- CPU is the laptop fit, × 1.5 for HPC cores (an allowance, not measured).
- Wall assumes 32 threads at the laptop's efficiency (about 0.9).
- Disk is the projected peak of the run directory.
- Chop adds a scan of the sequence parquet and the 30% table to every fraction, whatever its size. The subset job's
  DuckDB pass over the same tables is the guide: an hour to a few hours on 32 CPUs. That is I/O, not part of the
  scaling.

| step | FRAC | pieces | CPU-h | wall (32 CPUs) | `--mem` | disk peak | `--time` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 1/4096 = `0.000244140625` | 1.5 M | 3 | < 1 h + chop | 64G | 10 GB | 12:00:00 |
| A | 1/1024 = `0.0009765625` | 6.2 M | 15 | ~1 h + chop | 64G | 50 GB | 12:00:00 |
| A | 1/256 = `0.00390625` | 25 M | 90 | 3–4 h + chop | 128G | 0.3 TB | 1-00:00:00 |
| A′ | 1/256, `MAXSEQS=100` | 25 M | < 90 | < 4 h | 128G | < 0.3 TB | 1-00:00:00 |
| B | 1/64 = `0.015625` | 98 M | 600 | ~20 h (64 CPUs: ~11 h) | 256G | 2 TB | 3-00:00:00 |
| (C) | 1/16 = `0.0625` | 390 M | ~4,000 | 5 days (64 CPUs: 2.5 days) | 512G | ~12 TB | 7-00:00:00 |

- **A** (the three smallest, run together) costs about 110 CPU-h, done in an afternoon. It shows the HPC
  exponents.
- **A′** prices the cap: `MAXSEQS=100`, and if wanted `RUNGS=0.5,0.3,p` for one profile round.
- **B** is the point the full run is extrapolated from: about 600 CPU-h, a day, 2 TB of scratch.
- **C** only if B's exponents still differ from A's: if growth is still bending, the 64× extrapolation from B
  isn't safe.
- **Pilot total:** about 800 CPU-h and 2.5 TB of scratch without C, about 5,000 CPU-h and 12 TB with it.

## Full scale: the estimate now, and what the pilot will change

| | now (laptop fits) | planning figure | what sets it |
| --- | --- | --- | --- |
| CPU | 8 × 10³ (linear) to 1 × 10⁵ (fitted) CPU-h | ~3 × 10⁴ CPU-h | the profile searches' exponent, and `--max-seqs` |
| memory | 3–5 TB a node if never split | 256–512 GB nodes, with `--split-memory-limit` | Linclust's k-mer table and the search's index, split into passes |
| storage, inputs | ~1 TB | ~1 TB | pieces DB (6.3 × 10⁹ × ~130 B) and headers (~0.15 TB) |
| storage, peak | ~300 TB at `--max-seqs 1000` | 10–30 TB with a cap of ~100 | the profile search's result database (hits × ~20–40 B) |
| storage, kept | | ~0.1 TB | `clusters.tsv.gz` (~60 GB) and `final.parquet` |
| wall, one 64-core node | 5–90 days | ~3 weeks | the searches: split them across nodes (below) |

**The planning figure** sits where the cap of 1,000 hits per profile should flatten the searches' growth. It is
an informed guess until B. B will narrow it to a factor of about 2.

**What the full run needs beyond the pilot's single job:**
- **The profile searches across nodes.** A `search` is independent per query profile:
  - split the profiles into chunks (`mmseqs createsubdb`);
  - run one array task per chunk against the whole representative DB;
  - concatenate the results (`mmseqs mergedbs`);
  - then one `clust`.
  
  Linclust (~600 CPU-h) and the 30% `cluster` (~1,000) fit on one large node in about a day each.
- **A cap on hits per profile.** It bounds the result database and the alignments. Set it from A′. The set-cover
  `clust` still joins through other profiles' hits when one profile's are capped. Quality at a lower cap should be
  checked on the pfam subset (`explore/piece_ladder.py`) before relying on it.
- **Restarts:** the pilot resumes by stage. A multi-day full run needs the sharded searches to resume by chunk.

## Disk: where it goes, and a design under 1 TB (`explore/piece_disk.py`, 2026-12-07)

The pfam subset at 400k proteins (1.51 M pieces), measured per stage. Scaled linearly to 6.3 × 10⁹ pieces, except
where noted:

| item | GB at 1.5 M pieces | bytes per piece | at full scale |
| --- | ---: | ---: | ---: |
| pieces DB (`--compressed 1`) | 0.25 (0.15) | 166 (100) | 1.0 TB (0.6) |
| headers (names) | 0.05 | 32 | 0.2 TB |
| Linclust temporary files (`--compressed 1`) | 0.54 (0.35) | 360 (230) | 2.3 TB (1.5) |
| rung-0 profiles, for the consensus (compressed) | 1.12 | 740 | 4.7 TB (2.6) |
| 30% `cluster` temporary files (compression ~no help) | 0.34 | 670 per input sequence | 1.4–2.1 TB |
| 30% clusters' profiles (compressed) | 0.52 (0.29) | 340 | 2.2 TB (1.2) |
| profile search temporary files, two rounds | 0.46 | grows faster than linear | most of the 300 TB |
| consensus representatives after 50% / 30% | 0.055 / 0.025 | 36 / 17 | 0.2–0.5 / 0.1–0.2 TB |

- **The 300 TB is the profile search's prefilter output.** Each profile keeps up to 1,000 candidates (`--max-seqs`),
  so it grows with hits. The final result database is a tenth of it. Lowering the cap halves it (`m100`), and
  `--compressed 1` divides it by about 2.3. Neither changes how it grows.
- **Everything else is linear but large.** Profiles are about 23 bytes a column against 1 byte a residue. Linclust's
  k-mer candidate lists (`pref`) and `cluster`'s per-step prefilter and alignment databases are each hundreds of bytes
  a piece. Fewer k-mers per piece shrink Linclust's files only a little: 0.54, 0.37 and 0.29 GB at 21, 10 and 5 k-mers.
  They also lose reduction: 499 k, 538 k and 577 k clusters.

### A profile round whose disk is O(pieces): chunked search, top-k candidates, greedy cover

`topk` searches the profiles in chunks.
- Of each chunk's hits, only each target's k (4) best-ranked queries are kept, ranked by the pieces their cluster
  holds.
- The chunk's results and temporary files are then deleted. Disk holds one chunk's hits, plus k numbers a target.
- The clusters come from a greedy cover in rank order:
  - a query is a centre unless a better-ranked centre hit it;
  - a target joins its best-ranked centre.
  
  This is MMseqs2's set cover with a fixed order (cluster size) instead of a dynamic one.

`topk_ns` searches only the profiles of clusters with ≥ 2 pieces; singletons are still targets.

| variant (two rounds, 400k) | clusters | together | reach m5 | pure m5 | rounds' CPU s | search temporary files |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base (`--max-seqs 1000`, `clust`) | 176,506 | 0.034 | 0.929 | 0.811 | 686 | 0.457 GB |
| `--max-seqs 100` | 177,108 | 0.032 | 0.928 | 0.812 | 585 | 0.247 GB |
| `--compressed 1` | 176,506 | 0.034 | 0.929 | 0.811 | 703 | 0.198 GB |
| topk, 8 chunks | 183,812 | 0.072 | 0.922 | 0.812 | 754 | 0.057 GB |
| **topk_ns, 8 chunks** | 185,911 | **0.072** | 0.922 | 0.812 | **399** | **0.029 GB** |

- **The fixed-order cover joins twice as well:** together 0.072 against 0.034. Reach is 0.7 points lower, and purity
  is the same. Set cover picks first the profiles that hit most. Those are often broad and pull a few pieces each
  from many regions, so they leave copies of one region apart. Ranking by cluster size keeps the round's best-built
  clusters as centres.
- **Singletons' profiles add nothing.** A singleton's profile is its sequence, which the singleton's target already
  covers. Leaving them out of the queries halves the rounds' CPU, with the same clusters to within 1%.
- **The 100k sample agrees:** together 0.074 against 0.040, and rounds' CPU 115 s against 192 s.

### Shards for the sequence rungs

Linclust 50% and `cluster` 30% are the stages whose files scale with the whole input. Run one protein-hash shard at
a time, and their temporary files are 1/P of it. The profile rounds stay global, so they still join across shards.

400k, 4 shards for rungs 0 and 1, then the two rounds globally:

| | 30% clusters | final clusters | together | reach m5 | pure m5 | CPU s (all) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| unsharded, topk_ns | 237,520 | 185,911 | 0.072 | 0.922 | 0.812 | 1,045 |
| 4 shards, topk_ns | 368,551 | 208,983 | 0.077 | 0.916 | 0.810 | 1,354 |
| unsharded, base | 237,520 | 176,506 | 0.034 | 0.929 | 0.811 | 1,332 |

- **Sharding at 4 costs 30% more CPU and 12% more final clusters, at the same quality.** Each shard is a quarter of
  the density, so the sequence rungs collapse less, and the rounds then have more clusters to search.
- **At full scale a shard of 8 is still 8 times as dense as the pilot's 1/64,** so the loss should be smaller. The
  pilot can measure it directly.

### Projected peak at 6.3 × 10⁹ pieces

| design | peak | where |
| --- | ---: | --- |
| as committed (pilot 565f6d0) | 10–300 TB | profile searches; then rung-0 profiles (5 TB) |
| topk_ns rounds, profiles made per chunk, everything compressed | ~3.5 TB | Linclust over all pieces (in0 0.6 + headers 0.2 + temporary files 1.5 + gz FASTA 0.4 TB), then the 30% `cluster` (~2.7 TB) |
| that, with rung 0 in 8 shards and rung 1 global | ~2.7 TB | the 30% `cluster` over all rung-0 consensus |
| that, with rungs 0 and 1 in 8 shards | ~0.9 TB | the first shard: gz FASTA of all shards (0.4), headers (0.2), the shard's pieces DB and Linclust files (0.26) |
| that, with 16 shards and chopping per shard | ~0.6 TB | headers and consensus representatives (the floor) |

**What the redesign needs in `phase4/pieces.py`:**
- Chop into P gzip FASTA shards.
- Per shard:
  - createdb with `--compressed 1`;
  - Linclust, with compressed temporary files;
  - the consensus, made from that shard's profiles and then deleted;
  - `cluster` at 30%;
  - delete the shard's pieces DB, keeping its headers, which the consensus names link to.
- The profile rounds as topk_ns over chunks:
  - each chunk's profiles are built (align, result2profile), searched against the concatenated consensus, reduced to
    k candidates a target, and deleted;
  - then the cover is computed in rank order with numpy (k × 4 bytes a target: about 20 GB at full scale);
  - the next round's consensus is made chunk by chunk too.
- The pilot should then measure this design, with a sharded and an unsharded run at one fraction to price the shards.

## GPUs (2026-12-07)

The question is whether GPUs (Turing or newer; the P100 is out, see below) can speed up the clustering: Linclust at
50% and `cluster` at 30%. The weefams SEARCH comes after it.

### What MMseqs2 can run on a GPU

As of release 20-ae60e:
- **Only `search`.** "Clustering does not support GPUs yet" (MMseqs2 wiki). `linclust`, `cluster`, `align` after a
  k-mer prefilter, `result2profile` and the rest run on the CPU.
- **The GPU search is exhaustive.** `--gpu 1` replaces the k-mer prefilter with a gapless filter over every query
  against every target residue, always at full sensitivity: `-s` doesn't apply. The target DB must be padded
  (`makepaddedseqdb`, or `createdb --gpu 1`).
- **Throughput:** about 11–13.5 TCUPS (10¹² cell updates a second) on one L40S or H100, and about 1.6× slower on an
  A100 (Kallenborn et al., Nature Methods 2025).
- **Hardware:** Turing (sm_75) and newer. Ampere or newer for full speed. Volta and Pascal (P100) aren't supported.
  The prebuilt `mmseqs-linux-gpu` covers sm_75–sm_90 (`-cuda13` adds Blackwell). It needs glibc ≥ 2.29 and NVIDIA
  driver ≥ 525.60.13, but no CUDA toolkit.
- **The GPU build has 32-bit sequence ids.** It can't hold more than 4.3 × 10⁹ entries, so it can't hold the pieces
  as one database. A build with both `-DENABLE_CUDA=1` and `-DMMSEQS_INT64_IDS=1` from source is untested.

### Why the GPU search doesn't fit the clustering

An exhaustive search costs query residues × target residues. The clustering's searches are all-against-all over
10⁹–10¹⁰ pieces, where a k-mer prefilter does 10⁴–10⁵ times less work:

| step at full scale (6.3 × 10⁹ pieces) | cells (query × target residues) | at 10 TCUPS | CPU, k-mer prefilter (planning) |
| --- | ---: | ---: | ---: |
| 30% rung, 8 shards of ~4.7 × 10⁸ consensus pieces each | 8 × (4.7 × 10¹⁰)² ≈ 1.8 × 10²² | ~5 × 10⁵ GPU-h | ~1–2 × 10³ CPU-h |
| a profile round: ~6 × 10⁸ profiles × 100 columns against ~1.3 × 10¹¹ target residues | ~8 × 10²¹ | ~2 × 10⁵ GPU-h | ~1 × 10⁴ CPU-h |
| Linclust 50% | no GPU path (k-mer hashing and sorting, memory-bound) | | ~600 CPU-h |

- **No:** with MMseqs2 as it is, GPUs can't speed up Linclust or the 30% rung, and the exhaustive search is the
  wrong shape for the profile rounds. The profile and target counts are rough, but the gap is four or five orders
  of magnitude.

### Where a GPU would help in the clustering: scoring the k-mer candidates (custom code)

After the CPU k-mer prefilter, every candidate pair is two 100-residue pieces at an offset of at most 45. That is
ideal GPU work: fixed size, a narrow band, no traceback.

The same pieces-optimised filter, `docs/weefams-pieces.md`:
- the ungapped score on the k-mer's diagonal;
- then a banded global score, about 100 × 91 cells.

**What it would take over:** the alignment part of each stage.

| stage (pfam subset, 1/50) | prefilter or k-mer matching | alignment | other |
| --- | ---: | ---: | ---: |
| Linclust 50% | kmermatcher 60% | align2clust 40% | |
| `cluster` 30% | prefilter 45%, kmermatcher 15% | align 25%, align2clust 10% | clust 5% |
| profile-round `search` | prefilter 70% | align 30% | |

(`pieces.py modules` gives this per stage from `stages.log`. The pilot will give it at scale, on x86.)

**The size of it:**
- The 30% rung scores about 50 candidates a consensus piece: ~2 × 10¹¹ pairs × ~9 × 10³ cells ≈ 2 × 10¹⁵ cells.
  That is under an hour on one GPU, even at a tenth of the gapless rate (banded, gapped).
- The profile rounds score at most `--max-seqs` 1,000 candidates a profile: ~6 × 10¹¹ pairs, ~5 × 10¹⁵ cells. That
  is a few GPU-h.
- **Saving:** the alignment share of each stage, about 30–50%. Amdahl caps each stage at 1.4–2×, because the
  k-mer step stays on the CPU. Over the whole run that is roughly 1.4×, most of it from the profile rounds.
- **Cost:** custom code, the candidate generation and the scorer, written against MMseqs2's result format or
  replacing it.

**Before writing it,** the CPU side of the same pieces-optimised tool is the larger gain:
- 2.3–3.2× on the sequence stages, from seeds that only look at the band, and no gapped local alignment;
- no hardware constraint.

The GPU scorer is a later step for that tool, worth it only if the pilot's `modules` breakdown shows alignment
dominating at scale.

### Can Linclust be the skeleton for the 30% rung? (2026-12-07)

The pieces-optimised tool has not been built: only its seed rules were measured, and `pieces.py` runs MMseqs2.

Linclust is the natural skeleton for a GPU version:
- It groups pieces by shared k-mers on the CPU, in linear time.
- Its `align2clust` step compares each piece with its group's centre, on a known diagonal. For 100-residue pieces
  that is the fixed-size, narrow-band work a GPU does well.

The open question was whether Linclust's grouping reaches 30% identity. The test used the 400k pfam sample:
1,509,545 pieces, clustered first by Linclust 50% with consensus representatives (499,228 clusters). Each variant
then made the 30% rung at the same coverage; each line is scored with Pfam, like the tables in
`docs/weefams-pieces.md`.

| 30% rung | clusters | together | reach m5 | pure m5 | CPU s |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cluster` -s 4 (now) | 237,534 | 0.010 | 0.883 | 0.821 | 232 |
| `linclust`, 21 letters (default) | 376,908 | 0.005 | 0.761 | 0.826 | 62 |
| `linclust`, 13 letters, k 7, 50 k-mers | 257,989 | 0.011 | 0.865 | 0.823 | 599 |
| `linclust`, 10 letters, k 6, 80 k-mers | 294,586 | 0.017 | 0.839 | 0.821 | 832 |
| `linclust`, 10 letters, k 5, 100 k-mers | 362,041 | 0.015 | 0.783 | 0.822 | 748 |

The 13-letter options in full: `--alph-size aa:13,nucl:5 -k 7 --kmer-per-seq 50`. Give both parts of
`--alph-size`: `aa:13` alone is read as alphabet size 0, and kmermatcher then ran for over 30 minutes without
finishing.

**Findings:**
- **Default Linclust misses much of the 30% clustering:** 59% more clusters and 12 points less reach.
- **The 13-letter alphabet nearly closes the gap:** 9% more clusters, 2 points less reach, the same purity.
- **Fewer letters is worse.** More k-mers make larger groups, but each piece is compared only with its group's
  centre, and at 30% identity more of those comparisons fail.
- **On the CPU, the 13-letter Linclust costs 2.6× `cluster`.** Wall time: `align2clust` 47 s (80%), kmermatcher
  11 s.

**With the centre comparisons on a GPU:**
- The 30% rung would cost roughly 130 CPU-s for the k-mer step, against 232 for `cluster`, plus seconds of GPU.
- The Linclust 50% rung's `align2clust` (40%) would move to the GPU too.
- Over the projected 2,232 CPU-h (local fit, `pieces.py scale` at 0.02–0.32), that saves about 500 CPU-h:
  - Linclust 50%: about 300 of 751 CPU-h;
  - the 30% rung: about 200 of 457.
- Overall that is about 1.3×. Search (900 CPU-h) is untouched.

**Since then:**
- SEARCH goes to CPU nodes; the GPU effort is the clustering.
- The CPU reference is built, as array code that runs on a GPU unchanged: see "A clusterer of our own for the GPU"
  below.

### One A100 against one 64-core node, per single-node job (2026-12-07)

**Why a GPU can be worth many cores:**

| | one A100 | one 64-core x86 node (AVX2) |
| --- | ---: | ---: |
| lanes | 6,912 at 1.4 GHz | 64 × 2 × 16 int16 = 2,048 at ~2.5–3 GHz |
| memory bandwidth | 1.6–2 TB/s | 0.2–0.4 TB/s |
| gapless profile scoring (MMseqs2-GPU) | ~7–8 TCUPS (1.6× under an L40S or H100) | k-mer prefilter instead: no like-for-like rate |
| banded gapped scoring of known pairs, assumed | ~1 TCUPS (0.5–2) | ~0.05–0.1 TCUPS (MMseqs2's aligner) |

The lanes and bandwidth pay where the work is dense arithmetic on candidates already known: scoring a piece
against its group's centre, sorting k-mer tuples. They don't pay where a k-mer index already skips most of the
work: exhaustive scoring then does 10³–10⁵ times more cells.

**The jobs at full scale,** 8 shards of ~7.9 × 10⁸ pieces:
- CPU figures are the real-sample run (below) at 2.97 M pieces, scaled to a shard, × 1.5 for HPC cores, at 80%
  parallel efficiency.
- The A100 job has a quarter of a 4-GPU node's host CPUs: 16 cores.

| single-node job | CPU-h | 64-core node | one A100 + 16 cores, MMseqs2 as it is | one A100, custom kernels |
| --- | ---: | ---: | ---: | ---: |
| Linclust 50%, one shard | ~38 | ~0.75 h | no GPU path: ~3 h on the 16 cores | ~2 h with the k-mer step on the 16 cores, centre scoring ~3 min; < 0.3 h with the k-mer sort on the GPU too |
| consensus representatives (align, result2profile), one shard | ~51 | ~1 h | no GPU path: ~4 h | < 0.3 h (alignment to the centre and column counts) |
| 30% rung, `cluster` -s 4, one shard | 180–2,000 (the prefilter's quadratic part, below) | 3.5–40 h | exhaustive `--gpu 1`: ~10⁵ GPU-h | |
| 30% rung, 13-letter Linclust, one shard | ~370 (linear) | ~7 h | no GPU path: ~29 h | ~6 h with the k-mer step on the 16 cores, centre scoring ~6 min; < 1 h with the k-mer sort on the GPU |
| profile round, one chunk of 2 M profiles against ~2.5 × 10⁹ targets, `-s 5.7` | ~1,200 | ~24 h | exhaustive `--gpu 1`: ~1,900 GPU-h | |

- **Where a GPU wins, it wins by 10–50×,** but only with custom code: centre scoring and profile column counts
  drop from hours to minutes.
- **The k-mer step then decides the job.** On a GPU node's few host cores it is slower than on a 64-core node, so
  the k-mer sort has to move to the GPU too, as radix sorts of hash ranges. A shard's tuples are 0.3–0.6 TB, so
  this is PCIe-bound, minutes rather than hours.
- **MMseqs2's own GPU path loses on every clustering job,** by 80× to 10⁴×: it scores everything.
- **The profile-round search is the job that matters,** and neither the GPU nor more cores fix it. At full scale
  its prefilter, not its alignment, is the cost; see "The profile rounds' search grows quadratically" in the plan.

### A clusterer of our own for the GPU (`explore/gpuclust.py`, 2026-12-07)

A Linclust-shaped clusterer written as whole-array operations: numpy on the Mac, CuPy on a GPU, the same code. It
runs on any CUDA GPU CuPy supports, the P100 included (MMseqs2-GPU's Turing limit doesn't apply).
1. **Seeds:** the m lowest-hash k-mers of each piece (optionally in the 13-letter alphabet), sorted by hash.
2. **Edges:** in each group of equal k-mers, every member is linked to the group's centre (the longest piece) and to
   its next 3 members (MMseqs2 20's `--num-adjacency 3`), on the shared k-mer's diagonal.
3. **Scoring:** every edge ungapped on its diagonal (BLOSUM62). It passes if its best segment or the whole overlap
   has identity ≥ the threshold and covers ≥ 0.6 of both pieces. At 30% the edges that fail but score ≥ 50 ungapped
   get a banded local alignment, ±8 around the diagonal, with affine gaps (11 + 1 per residue).
4. **Cover:** greedy, nodes ranked by degree. Then a second round over the centres with new hash seeds, as
   Linclust's second k-mer pass over its representatives.

**Against MMseqs2,** on the same 400k pfam sample as the table above (1,509,545 pieces; reach and purity as there).
CPU s for gpuclust is one thread of numpy on the Mac:

| rung | clusters | together | reach m5 | pure m5 | CPU s |
| --- | ---: | ---: | ---: | ---: | ---: |
| MMseqs2 Linclust 50% | 499,228 | 0.003 | 0.642 | 0.838 | |
| gpuclust 50%, k 8, m 20 | 554,674 | 0.002 | 0.598 | 0.831 | 56 |
| gpuclust 50%, k 6, m 40 | 476,589 | 0.003 | 0.673 | 0.830 | 361 |
| 30% rung on Linclust's 50% consensus: MMseqs2 `cluster -s 4` | 237,534 | 0.010 | 0.883 | 0.821 | 232 (12 threads) |
| MMseqs2 Linclust 30%, 13 letters, k 7, 50 k-mers | 257,989 | 0.011 | 0.865 | 0.823 | 599 (12 threads) |
| gpuclust 30%, 13 letters, k 7, m 50, ungapped only | 311,903 | 0.012 | 0.814 | 0.820 | 255 |
| **gpuclust 30%, 13 letters, k 7, m 50, banded ±8** | **243,557** | **0.015** | **0.874** | **0.819** | 472 |
| gpuclust 30%, 13 letters, k 6, m 40, banded ±8 | 272,118 | 0.015 | 0.850 | 0.819 | 468 |
| **gpuclust 30%, as above with 2 hash passes** | **232,987** | **0.016** | **0.883** | **0.819** | 646 |

The two gpuclust settings to use (in the script's docstring), both with `--adj 3 --rounds 2`:
- 50%: `--id 0.5 -k 6 -m 40`;
- 30%: `--id 0.3 --alph 13 -k 7 -m 50 --passes 2 --band 8 --gmin 50`.
- pieces30 adds `--comp` (2026-12-17, not measured against MMseqs2): the identity a pair needs rises with its chance
  identity, Σ p·q over the two pieces' compositions, keeping --id's excess over chance at background composition
  (0.0585). Identity alone joined unrelated charged pieces (full30's c9: 36% Asp+Glu+Lys). On 3,000 random pieces of
  that composition it cut false merges from 24 to 9; background-composition pieces (0 either way) and the spot
  check's coherent clusters were unchanged. Per pair at 30%: unrelated Glu/Lys/Asp/Asn-rich pieces pass 1.5% (45%
  on identity alone); families at 25-30% identity lose at most 2 points. Its cost: it re-checks only the pairs that
  pass --id (a 20-count composition per piece involved), so no extra alignments; under 0.1 s of a 31 s run of 66,000
  pieces. It doesn't stop very biased sets: their pairs are so many that even 1.5% links most of them (5,412 of 6,000
  random EKDN-rich pieces still merged, the largest cluster 40 rather than 182).
- pieces30 also masks (`--mask 2.2`, in prep; 2026-12-17, not yet run on a GPU): residues in 12-residue windows below
  2.2 bits of entropy (SEG's cut-off) keep their letters and score as usual, but a pair's identity is the lower of
  that over all columns and over the columns where neither residue is masked. Matching low-complexity stretches can
  lower it, never raise it. On the 66,000 labelled pieces, with `--comp`: 2,153 of 6,000 EKDN-rich pieces merged
  (5,881 on identity alone), the largest such cluster 7 (182); families split no more than with identity alone
  (+98 of 22,696 extra splits), and the spot clusters kept their size (ABC 52 of 57, glycine repeats 114 of 117),
  except a REC cluster (37 → 20, not looked into). Cost on the CPU: 39 → 59 s (the alignments count unmasked columns
  too, and more pairs reach the banded step); the mask itself ~15 s a million pieces a thread. Tried and dropped:
  masked residues as X (charged merges 4, but ABC 30, glycine repeats 52: X changes the alignments), and
  `--mask-kmers` (no k-mers from masked residues: 2.5× faster, but the same family losses, those families being
  found through their low-complexity stretches).
- And `--mask-kmers 1.8` (2026-12-18, prep and the k-mer stages): no k-mers over residues in windows below 1.8 bits,
  stricter than the identity's 2.2, so only the near-homopolymers and short repeats stop seeding. On the 66k set
  (with `--mask 2.2 --comp`): 56 → 36 s on the CPU, nearly all of it alignment (pairs scored only 5% fewer: the pairs
  it drops are the low-complexity ones, the costliest to align); charged merged 2,153 → 1,752; family splits +18;
  every spot cluster within one member. 2.0 took 24 s but cost 56 splits and c2 64 → 59; 2.2 is the plain
  `--mask-kmers` above. Prep keeps a second plane of mask bits for it (+21% of `x.npy` at L 100).

**What made the difference:**
- **Seeding:**
  - With links to the centre only, it found 24% of Linclust's (member, representative) pairs.
  - The in-group adjacency links, a second round, and shorter k at 50% closed that.
  - At 30% shorter k makes it worse: big groups, few useful links.
- **Gaps at 30%:**
  - 89% of Linclust 50%'s pairs pass an ungapped test on some diagonal, but only 55% of `cluster -s 4`'s pairs do.
    With the ±8 band, 73% pass. Most of the rest are transitive: the cascade assigns a member to a representative
    it never aligned with.
  - Passing pairs score ≥ 69 ungapped (5th percentile), so the gate at 50 sends 3 M of the edges to the banded
    alignment.
- **A second hash pass** (more seeds per piece) brings 30% level with `cluster -s 4`: reach 0.883 for both, 2%
  fewer clusters, purity 0.002 lower, for 37% more time. With one pass it sits between `cluster -s 4` and 13-letter
  Linclust (0.874).
- Every step is linear in the pieces: there is no prefilter to grow quadratically.

**Where the time goes:**
- At 30% (two passes), 88% of the 646 s is scoring: 9.6 × 10⁷ edges ungapped, then 3.8 M banded alignments
  (~1,700 cells each, ~6 × 10⁹ cells).
- At 50%, 70% is scoring and 28% the k-mers and their sort.
- Both are dense arithmetic over fixed-size arrays: the work a GPU does at 10–100× a CPU core.

**On an A100 80GB PCIe** (2026-12-08, the `gpuclust/` benchmark; CuPy, the same code, `--range-rows 5e7`). The
cluster counts match the Mac's exactly (476,604 and 233,041), and the self-test passes on the GPU:

| run | read | k-mers + edges | score | cover (host) | total | Mac, one numpy thread | speed-up |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50%, 1.5 M pieces, 1.3 × 10⁸ edges | 2.6 | 1.7 | 42.1 | 7.1 | 53 s | ~470 s | 9× |
| 30%, 499k consensus, 9.6 × 10⁷ edges, 3.7 M banded | 1.0 | 1.1 | 38.4 | 0.8 | 41 s | ~810 s | 20× |
| 50%, sequences and lengths on the device (2026-12-08, second run) | 2.6 | 1.1 | 9.7 | 7.1 | 20 s | ~470 s | 23× |
| 30%, the same | 1.0 | 1.0 | 16.1 | 0.8 | 19 s | ~810 s | 43× |
| 50%, fused scoring kernels (third run) | 2.7 | 1.0 | 4.7 | 7.1 | 15.5 s | ~470 s | 30× |
| 30%, the same | 0.9 | 1.0 | 3.7 | 0.8 | 6.4 s | ~810 s | 127× |

- **The k-mers and their sort are done:** 130–190× the Mac, about a second.
- **Scoring is only 6–16× the Mac, and now 80–95% of the time:** ~3 M edges a second, where an A100 should
  manage 10⁸ or more.
- **The host, not the kernels, is the likely limit.** Each edge's two sequences are gathered row by row from host
  RAM in numpy on one thread, then copied to the device. That happens twice an edge: once in `score`, and again in
  `run1`, which gathers whole rows only to read their lengths. That is 4 row gathers an edge. A row gather takes
  0.042 s per million rows on the Mac, so the 50% run's 5.2 × 10⁸ row gathers cost ~22 s of its 42, plus 52 GB
  over PCIe.
- **The banded alignment isn't the limit:** at 30% the 3.7 M banded pairs are 4 chunks of ~25k small kernels, a
  second or two of launches. A fused kernel for it (item 2 below) can wait.

**Second run, with the sequences and their lengths on the device** (item 2 below; same clusters):
- **Scoring is 4.3× faster at 50% and 2.4× at 30%.** The whole run is now 23× and 43× one numpy thread.
- **The ungapped step is ~13 M edges a second** (the 50% run, 9.7 s), still well short of the card.
- **At 30% the banded step is now about half the score.** The 9.6 × 10⁷ ungapped edges take ~7 s at that rate,
  which leaves ~9 s for the 3.7 M banded pairs.
- **At 50% the host's cover is now a third of the run** (7.1 s, numpy).
- **What's left is CuPy's many small kernels:** ~100 steps of ~10 kernels for each chunk ungapped, and ~2,000 a
  chunk row banded. One fused kernel for both scorings (a thread per edge, the band in registers) is the next
  upgrade, now that it would show.

**Third run, with the fused scoring kernels** (same clusters; the self-test checks the CUDA kernels against CuPy):
- **Scoring is 2× faster at 50% (4.7 s) and 4.4× at 30% (3.7 s).** The 30% run takes 6.4 s, 127× one numpy thread.
- **At 50% the host's cover is now the largest stage:** 7.1 of 15.5 s, numpy on one thread.
- **At 30% no stage dominates:** reading the input, the k-mers and the cover are about a second each, scoring
  3.7 s.

**Even on CPUs it is linear.** Per full shard (7.9 × 10⁸ pieces, × 1.5 for HPC cores, one numpy thread per
hash-range bucket):
- 50%: ~80 CPU-h, against Linclust's ~38;
- 30% (two passes): ~400 CPU-h, against 180–2,000 for `cluster` and ~370 for 13-letter Linclust.

So it is also the CPU fallback for the 30% rung.

### GPU 30% clusters for all of MGnify: what's still to do

Per task, where each should run:

| task | where | why |
| --- | --- | --- |
| chop into pieces (DuckDB) | CPU | IO-bound, one pass |
| 50% rung | GPU (gpuclust), or MMseqs2 Linclust on CPU | Linclust is already cheap (~38 CPU-h a shard); move it once the 30% rung works on the GPU |
| consensus representatives (`align`, `result2profile`, `profile2consensus`) | CPU, on the GPU node's cores | linear, ~51 CPU-h a shard; or drop it (item 5) |
| 30% rung, per shard | GPU (gpuclust) | the only step that grows quadratically in MMseqs2 |
| cross-shard join of the 30% representatives | GPU (gpuclust) | the same code |
| names, `clusters.tsv.gz` (DuckDB) | CPU | IO-bound |

**The work, in order:**
1. **Benchmark on an HPC GPU: done** (2026-12-08, an A100 80GB; "A clusterer of our own for the GPU"). Counts match
   the Mac's; 9–20× one numpy thread; scoring is 80–95% of the time, at ~3 M edges a second.
2. **Feed the scorer from the device: done** (2026-12-08). Measured on the A100: scoring 4.3× faster at 50% and
   2.4× at 30%.
   - The lengths come from a copy on the device, not from row gathers.
   - The sequences go to the device when they fit with 16 GB to spare. A shard is 4.7 × 10⁸ × 100 B = 47 GB, so
     that needs an 80 GB card, not a 40 GB one. Otherwise each edge's rows are gathered once on the host, not twice.
   - The log says which: `sequences on device 1` or `0`.
   - The Kadane loop now reads contiguous rows of a transposed score array, not strided columns.
   - On the Mac (numpy) the 30% sample gives the same clusters (233,041) and edges, and scores in 540 s instead of 600.
   - **Fused scoring kernels: done** (2026-12-08). Measured on the A100: scoring 2× faster at 50% and 4.4× at 30%.
     - `ungapped` and `banded` in `gpuclust.py`'s `KSRC` run as one thread per edge, one launch per chunk of
       4 M edges, in place of ~1,000 and ~2,000 small CuPy kernels.
     - The same C source compiles with NVRTC on the GPU, and with `cc` on a CPU for the self-test.
     - Their outputs match the whole-array versions exactly: on the self-test's 5,000 edges, on 20,000 real
       consensus edges, and on the whole 30% sample (same clusters).
     - On the Mac, the C build on one thread scores the 30% sample in 54 s, where numpy takes 540 s.
     - The CPU fallback still uses numpy, since the image has no C compiler. ponytail: a C compiler in the image
       would make the CPU fallback 10× faster at scoring.
3. **Out-of-core by hash range: done** (`--range-rows`, 2026-12-07).
   - The sequences stay in host RAM; only chunks go to the device.
   - Each pass first records every piece's m-th lowest hash. Then, one hash range at a time, the k-mers are
     recomputed from the sequences, and those in range and under the piece's cutoff are sorted, linked and scored
     on the device.
   - Groups never cross ranges, so the result doesn't depend on the number of ranges: the self-test checks that 1
     and 14 ranges give the same clusters, and so did the pfam sample with 1 and 17 ranges.
   - Only the passing pairs are kept, on the host, and the cover runs there in numpy. A shard then needs about 100 B
     a sequence of host RAM (about twice that while reading the FASTA), plus the passing pairs.
   - The device holds `--range-rows` k-mers (default 5 × 10⁷) and their edges: a few GB, so a 16 GB card is enough;
     2 × 10⁷ for safety on one.
   - The same code without a GPU is the CPU fallback, one numpy thread. ponytail: hash ranges in parallel processes
     if the CPU path is ever the one used.
   - **Measured on the 30% sample** (two passes, two rounds), 1 range against 17: identical clusters (233,041;
     232,987 before the change, from k-mers tied at a piece's cutoff now all kept).
   - **Repeats across ranges:** an edge is deduplicated only within its range, so one reached through k-mers in
     several ranges is scored in each. 17 ranges scored 13% more edges ungapped, and at first 2.3× the banded
     alignments (1.9× the scoring time).
   - **Fixed for the banded step:** before it, each range skips:
     - the pairs already accepted;
     - the edges (member, centre, diagonal) already banded in an earlier range.

     Both are kept on the host as a few sorted arrays. 17 ranges then band 3.74 M edges against 1 range's 3.75 M,
     and score in 637 s against 600 s, with identical clusters.
   - **What that costs:**
     - The banded edges' keys take ~60 B a sequence of host RAM (~45 GB a full shard).
     - The edge key is exact up to ~3 × 10⁸ pieces. On a full shard it wraps, and a few edges a shard may be
       skipped by mistake.
     - The ungapped repeats remain: +13% here, more with many ranges. Recording every ungapped edge would take
       ~1.5 KB a sequence, so that waits for the benchmark.
4. **Into `pieces.py`: done** (`--rung30 gpuclust`, `RUNG30=gpuclust` in `pieces30/run.sh`).
   - Each shard's 30% rung and the cross-shard join go through gpuclust:
     - `convert2fasta` exports the DB (it keeps the `.index` order);
     - `gpuclust --keys DB.index` writes keys;
     - `tsv2db` makes the clustering DB that the rest reads unchanged.
   - The image has CuPy 14.2 with only the CUDA runtime and NVRTC (the kernel compiler) as wheels. It runs with
     `apptainer exec --nv`, and falls back to numpy on a node without a GPU.
   - `pieces30` then asks Slurm for a GPU (`GRES`, default `gpu:1`) for the shard and final jobs.
   - The 50% rung stays MMseqs2 Linclust: it is cheap and linear already.
5. **Try dropping the consensus.** Running the 30% rung on the 50% centres would put every heavy step on the GPU.
   Test it on the pfam sample first: the consensus may be what lifts reach.
6. **Validate at a pilot fraction:**
   - Run `pieces30` at the same `FRAC` with `RUNG30=cluster` and with `RUNG30=gpuclust`.
   - Compare the costs from `stages*.tsv`.
   - Check quality on the pfam subset, where Pfam scores it.
7. ~~Close the last 0.9 points of reach~~: done, with two hash passes (reach 0.883, as `cluster -s 4`).
8. **To do once the full30 rerun has finished:** score its clusters against Pfam (`pieces30/quality.sh`; "The full30
   rerun" below, step 7). This checks the 32-bit key fix, `--mask` and `--comp` at full scale, and whether drift along
   domains or family mixing differs from the pfam sample's.

**Full-scale estimate from the A100 benchmark** (linear from the 499k 30% run: 41 s at first, 19 s with the sequences
on the device, 6.4 s with the fused kernels):
- **With the fused kernels (the code now):**
  - A shard's 30% rung takes ~1.7 h on one A100 80GB (941 × 6.4 s), with the sequences (47 GB) on the device:
    4× faster than 13-letter Linclust on a 64-core node (~7 h), and 2–24× faster than `cluster -s 4` (3.5–40 h).
  - All 8 shards take ~14 GPU-h.
  - The join (~1.6–2.4 × 10⁹ representatives) would take ~6–9 h at the same rate. But its sequences
    (160–240 GB) don't fit on the card, so it gathers rows on the host for each chunk and will be slower. It also
    needs 260–380 GB of host RAM, and is past the edge key's exact range (~3 × 10⁸).
  - The whole 30% clustering is about a GPU-day, as first estimated.
- **Before the fused kernels, with item 2's first step:**
  - A shard's 30% rung (~4.7 × 10⁸ consensus pieces, 941× the benchmark) takes ~5 h on one A100 80GB, with the
    sequences (47 GB) on the device. That compares with ~7 h for 13-letter Linclust on a 64-core node, and 3.5–40 h
    for `cluster -s 4`. Before item 2 it was ~11 h.
  - The join (~1.6–2.4 × 10⁹ representatives) takes ~17–25 h if its scoring kept that rate. But its sequences
    (160–240 GB) don't fit on the card, so it falls back to host gathers and will be slower. It also needs 260–380 GB
    of host RAM, and is past the edge key's exact range.
- **Not yet known at scale:**
  - the ungapped repeats across hash ranges. A full shard at the default `--range-rows 5e7` has ~940 ranges.
    Beside the shard's 47 GB of sequences, an 80 GB card has ~30 GB left, so `--range-rows` can rise only as far as
    that allows;
  - the host RAM of the join.

  A `pieces30` trial with `RUNG30=gpuclust` measures both.

### SEARCH (later): where the GPU search does fit

The weefams SEARCH has the shape GPU search is built for: few queries, a huge target.
- About 10⁵ initial profiles × ~150 columns × ~1.7 × 10¹¹ residues (1.66 × 10⁹ representatives) ≈ 2.5 × 10¹⁸ cells.
  At 10 TCUPS that is about 70 GPU-h, or about 9 h on eight GPUs.
- That is against about 1.7 × 10³ CPU-h for kfpfam then HMMER now, and the exhaustive search has full sensitivity.
- The profiles would come from the initial profiles' MSAs (`msa2profile`), with HMMER kept for the final scores and
  cuts.
- This needs its own trial: recall against kfpfam r999's candidates, and the 32-bit-id limit on the target count.
  It's for after the clustering.

### Developing for CUDA from Apple Silicon

- **Keep the CPU path as the reference, and switch only the flag.**
  - For MMseqs2, `--prefilter-mode 1` runs the same exhaustive gapless filter on the CPU (`ungappedprefilter`) that
    `--gpu 1` runs on the GPU.
  - Develop and test the workflow locally on small inputs with `--prefilter-mode 1`, then run `--gpu 1` on the HPC.
    Only speed should change; compare the two outputs on a small set once on a GPU node.
- **Apple GPU, for the code path only:** release 19 added an experimental Metal build of the gapless prefilter
  (`-DENABLE_METAL=1`, built from source). It exercises the GPU code path on the Mac. Its timings say nothing about
  CUDA.
- **Images:** a GPU image variant needs no nvcc, only the prebuilt `mmseqs-linux-gpu` binary. Run it with
  `apptainer exec --nv`, which binds the host driver. It builds on the Mac like the current image (amd64, buildx).
- **Custom kernels (the candidate scorer):**
  - Write them with a CPU implementation of the same function as the test oracle.
  - nvcc compiles without a GPU, in a CUDA devel container (amd64 emulation is slow) or on the HPC.
  - Run the test, CPU against GPU on random and real piece pairs, on a GPU node (`srun --gres=gpu:1 --pty`) before
    any benchmark.
  - A portable kernel language (for example CubeCL in Rust, with CUDA and Metal backends) would let the same kernel
    run on the Mac. It is worth a look if the scorer is written in Rust like segjoin and kfpfam's filter.
- **Benchmarks only on the HPC GPUs**, with the pilot's `stages.tsv`, so CPU and GPU stages are timed alike.

## The 30% pipeline (`hpc/weefams/pieces30/`, 2026-12-07)

The pieces clustered to 30%, for weefams, with no profile rounds. Their search grows quadratically, about
1.6 × 10⁶ CPU-h at full scale. Run as `pieces.py ladder --rounds 0 --join`, in three chained Slurm jobs:
1. **chop:** one DuckDB pass writes the pieces as `SHARDS` FASTA files, plus each shard's count.
2. **shard** (an array task per shard):
   - `createdb`, Linclust 50%, the consensus representatives;
   - the 30% rung: `RUNG30=cluster` (`cluster -s 4`) or `RUNG30=linclust` (13-letter Linclust: linear, 2 points
     less reach);
   - or `RUNG30=gpuclust` (explore/gpuclust.py on a GPU: linear, as `cluster -s 4` on the pfam sample).
3. **final:**
   - joins every shard's 30% representatives with 13-letter Linclust at 30%;
   - writes `clusters.tsv.gz` (representative, member, the members `MGYP<12 digits>_<start>`). This is the weefams
     `CLUSTERS` for pieces.

The test used the pfam sample at a fraction of 0.08 (1.5 M pieces), on the laptop:

| run | clusters | reach m5 | pure m5 | CPU s | peak GB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 shard | 234,396 | 0.880 | 0.809 | 1,038 | 1.66 |
| 4 shards, no join | 368,796 | 0.787 | 0.821 | 1,047 | 0.66 |
| 4 shards and the join (run as chop, shards 0–3, final) | 236,655 | 0.881 | 0.813 | 1,470 | 0.92 |
| the same with `--rung30 gpuclust` (numpy here: no GPU) | 224,862 | 0.889 | 0.811 | 2,646 | 0.66 |
| 1 shard and the join | 92,007 | 0.964 | 0.748 | 1,176 | 1.66 |

- **The join restores what sharding loses:** 4 shards and the join match 1 shard.
- **Joining an unsharded run over-merges** (purity 0.748), so `--join` is for sharded runs only.
- **`--rung30 gpuclust` works end to end,** shards and join alike: 5% fewer clusters, reach 0.889 against 0.881,
  purity 0.002 lower.
  - On one numpy thread it costs ~450 s a shard, against 167 CPU-s for `cluster -s 4` at this size. On CPUs it
    pays only where `cluster` grows quadratically; the GPU is for the rest.

**Timings per job at full scale** (8 shards; the real-sample costs, × 1.5 for HPC cores):

| job | CPU-h | wall on 64 cores | best on |
| --- | ---: | ---: | --- |
| chop | small | ~1–2 h on 32 cores | CPU |
| Linclust 50%, per shard | ~38 | ~0.75 h | CPU (or GPU, gpuclust) |
| consensus, per shard | ~51 | ~1 h | CPU |
| 30% rung `cluster -s 4`, per shard | 180–2,000 | 3.5–40 h | GPU (gpuclust); CPU `RUNG30=linclust` meanwhile |
| join (13-letter Linclust over ~8 × 2–3 × 10⁸ representatives) | ~600–1,000 | ~12–20 h | GPU (gpuclust) |

### GPU trial at 1/64, `RUNG30=gpuclust`, 4 shards (2026-12-08)

`FRAC=0.015625 SHARDS=4 RUNG30=gpuclust`, on real MGnify proteins. It ran end to end: chop, 4 shards, join and
names in ~6.5 h, of which chop was 3.7 h. The shards got two H200 NVL and two L40S cards, by `--gres=gpu:1`. There
is no `RUNG30=cluster` run at this fraction yet, so no quality or cost comparison.

**Sizes:**

| level | in | out | out / in |
| --- | ---: | ---: | ---: |
| pieces (from 25,957,993 proteins) | | 70,208,495 | |
| Linclust 50%, per shard | ~17.55 M | ~12.93 M | 0.737 |
| gpuclust 30%, per shard | ~12.93 M | ~6.72 M | 0.520 |
| gpuclust join | 26,877,213 | 22,528,494 | 0.838 |

- **Real pieces are much less redundant than the pfam sample.** At 50%, 74% stay, against 33% on the pfam sample;
  at 30%, 52% of those stay, against 47%.
- **At full scale this gives:**
  - ~4.5 × 10⁹ pieces (64× this run), so ~5.6 × 10⁸ per shard of 8;
  - ~4.1 × 10⁸ consensus pieces per shard into the 30% rung (32× a trial shard);
  - ~1.7 × 10⁹ representatives into the join.
- **The join merges little at 1/64:** 16% fewer clusters, and 13.4 M of the 22.5 M clusters are singletons. At full
  density it will find more neighbours across shards.

**Per shard** (wall s; CPU s for MMseqs2; the four shards ranged as shown):

| stage | H200 NVL | L40S | full shard (× 32), H200 |
| --- | ---: | ---: | ---: |
| Linclust 50% | 135–250 (4,900–5,000 CPU-s) | 333 (5,700 CPU-s) | ~45–50 CPU-h, 1–3 h |
| align + profile + consensus | 66–70 | 76 | ~40 min |
| gpuclust 30% | 522–543 | 868–939 | ~4.7 h if linear; ~13 h as the code is (k-mers, below) |
| of which score | 441–466 | 691–766 | |
| of which k-mers + edges | 28–31 | 112–115 | |
| gpuclust host peak RSS | 8.4–8.6 GB | 8.4 GB | ~270 GB |

The join (H200 NVL) took 927 s for 26.9 M sequences: score 728, k-mers 139, cover 11; host peak RSS 13.8 GB.

**What scaled and what didn't:**
- **Scoring is 4.6× the A100 sample's cost per sequence** (34 µs against 7.4), on a faster card. Two causes:
  - **Edges per sequence doubled:** 371 at 26 hash ranges, against 191 at 1 range on the pfam sample (different
    data, so partly that). An edge reached through k-mers in several ranges is scored in each.
  - **Host work inside the score stage:** the banded step's skip lists (143 M edges skipped and 70.5 M banded per
    shard) are sorted and merged in numpy on one thread.
  - Edges per sequence have a ceiling (each piece's m k-mers × passes × (1 + adj), ~400 a round), so a full shard's
    ~830 ranges should cost at most ~1.6× more per sequence. That is linear, but it wastes about half the scoring.
- **The k-mer step grows as pieces × hash ranges, not linearly.** For each range, `run1` hashes every piece again
  and keeps the k-mers in that range. The ranges grow with the pieces, so the step grows with the square of the
  pieces (28–31 s for 26 ranges here).
  - A full shard has 32× the pieces and ~830 ranges at `--range-rows 5e7`: ~8.8 h of hashing on an H200.
  - The join has 63× the pieces and ~3,400 ranges: weeks.
  - The 499k sample had 1–2 ranges, so it didn't show this.
- **The L40S is 1.6× slower than the H200** overall, and 4× slower on the k-mer sort, which is bandwidth-bound
  (0.86 against 4.8 TB/s). A full shard's 41 GB of sequences doesn't fit on its 48 GB with the 16 GB margin, so it
  would gather rows on the host and be slower still. Full shards need an 80 GB card or larger (`GRES`).
- **Host memory is ~660 B a sequence for a shard and ~510 for the join,** against the ~160 I estimated.
  - A full shard then needs ~270 GB, above the shard job's 256 GB.
  - The join needs ~870 GB for its ~1.7 × 10⁹ representatives, above the final job's 512 GB.
  - The join is also past the edge key's exact range (~3 × 10⁸).
  - Its sequences (170 GB) don't fit on any one card, so it would gather rows on the host.
  - It would take ~16 h at the trial's rate per sequence, before those slowdowns.
- **Chop is 3.7 h at any fraction** (2,000 CPU-s: it waits on reading the release).

**Before a full run:**
1. **Where the host memory goes.**
   - The FASTA is now read in 256 MB blocks, into a memory-mapped `x.npy` (`gpuprep`).
   - Each part prints its host peak (`host peak … GB`), and `stages*.tsv` records it per stage. The next trial shows
     what is left.
2. **The join at 1.7 × 10⁹:** built as "The full join", next. Next, a GPU trial with the join on several GPUs.
3. **A deduplication of ungapped edges across ranges,** to halve scoring at full scale.
4. **The `RUNG30=cluster` run at 1/64,** for quality and for `cluster -s 4`'s real growth:
   `FRAC=0.015625 SHARDS=4 RUNG30=cluster OUT=c0.015625 bash run.sh`.
5. **`--nv` only for the shard and final jobs.** The chop job on a CPU node warns "Could not find any nv files"
   (harmless).

### The full join: gpuclust in three parts (built 2026-12-08, not yet run on a GPU)

The join clusters ~1.7 × 10⁹ shard representatives at 30% (8 shards × ~2.1 × 10⁸). Run as one `gpuclust` job, as
now, it breaks five ways:

| limit | the join | why |
| --- | --- | --- |
| hashing | ~3,400 ranges × 1.7 × 10⁹ pieces: weeks | every piece is hashed again for each range |
| sequences on the device | 170 GB | larger than any one card (H200: 141 GB) |
| row gathers on the host | ~1.7 × 10¹² rows | 4 for each of ~8 × 10¹¹ edges, one numpy thread |
| host RAM | ~870 GB at 510 B a sequence | the final job has 512 GB |
| edge key | wraps past ~3 × 10⁸ pieces | (member·n + centre)·199 + diagonal in 64 bits |

**Joining shards in pairs fixes none of this cheaply.**
- 28 pair jobs of ~4.3 × 10⁸ representatives each fit on a card one at a time, but cost ~7× the work: each
  representative is in 7 pairs.
- Each pair job still has the hashing problem.
- The accepted pairs still need one global cover at the end.

**The design: split `gpuclust` where its work is already independent.**
- Hash ranges never share a k-mer group, so the ranges' edges can be found on different GPUs.
- Only the cover needs every pair, and it already runs on the host.

1. **`--part prep`** (a CPU job, with a GPU for the cutoffs):
   - Read the FASTA in pieces into `x.npy` (n × 100 uint8), `lens.npy` and `keys.npy`, without the reader's whole-file
     temporaries.
   - One hashing pass per pass on the GPU gives each piece's cutoff, the m-th lowest hash (`cut.npy`, 8 B a piece
     a pass).
2. **`--part edges --task t --tasks K`** (a Slurm array of K GPU jobs, each with all of `x.npy` memory-mapped):
   - **Ranges in groups.** Hash every piece once per group of ranges, not once per range. Copy each range's
     selected k-mer rows (hash 8 B, piece 4 B, position 1 B) to host buckets, up to a host budget (~150 GB, about
     50 ranges at 3 × 10⁸ rows). The join's hashing drops from ~3,400 passes over the pieces to ~12, and a full
     shard's from ~830 to ~3.
   - **Ranges sized to the card:** `--range-rows` from the device's free memory, ~3 × 10⁸ on 80 GB, not 5 × 10⁷.
   - **Per range, as now:** sort, edges, deduplication.
   - **Then stage the range's pieces.** The unique pieces of the range's edges (~2.7 × 10⁸ at most) go to the
     device once, and the edges are renumbered into them. The fused kernels score from the device.
   - **This replaces the 4 row gathers an edge with ~1 a piece a range.**
   - **Keys:**
     - The accepted pair key, min·n + max, is exact in 64 bits up to n = 4.3 × 10⁹.
     - The banded-edge key becomes a 64-bit hash of (pair, diagonal). At ~10¹⁰ keys it collides a few hundred times
       in all: a few edges skipped, no wrong pairs.
   - **Output:** each task writes its accepted pair keys (`acc_t.npy`, uint64).
3. **`--part cover`** (a CPU job with 512 GB):
   - Take the unique union of the `acc_t`, then degrees, rank and the greedy cover, as now.
   - Write `centre.npy`. For round 2, run steps 1–3 again over the centres with new seeds, then compose.

**Shards use the same parts with K = 1** (or more), which removes their hashing problem too. `pieces.py` runs the
three parts as stages. `pieces30/run.sh` gets the join's prep, edges array and cover as jobs between the shards and
the names.

**Expected cost of the join,** from the trial's per-sequence rates on an H200 NVL:

| part | work | GPU-h | wall |
| --- | --- | ---: | --- |
| prep | read 170 GB, one hashing pass a pass | < 1 | ~1 h (IO) |
| edges: hashing, sort, edges | ~12 passes over the pieces, ~1.7 × 10¹¹ k-mer rows | ~2–3 | |
| edges: staging | ~2.7 × 10⁸ pieces a range, ~570 ranges | ~2 | |
| edges: scoring | ~8 × 10¹¹ edges, the trial's 27 µs a sequence | ~13 | |
| edges, all, K = 8 GPUs | | ~17–18 | ~2.5 h |
| cover | ~2 × 10⁹ pairs, numpy | CPU | ~1–2 h, ~250 GB |
| round 2 over the centres | ~0.7× the above | ~12 | ~3 h |

So ~30 GPU-h and ~7–8 h of wall time for the join on 8 GPUs. A full shard is ~4–5 h on one 80 GB card with the
hashing fixed. The whole 30% clustering is ~3 GPU-days.

**Host RAM of an edges task:**
- `x.npy` (170 GB, page cache, shared by the tasks on a node);
- cutoffs (27 GB);
- the k-mer buckets (≤ 150 GB);
- the task's banded keys (~10 GB).

That is ~360 GB, so a 512 GB node. With a lower bucket budget there are more groups, and hashing grows in step.

**What was built,** as designed, with these differences:
- **No separate cutoff step.** Each edges task computes the cutoffs itself: one hashing pass per pass, cheaper than
  a job.
- **The parts run inside the existing jobs.** In `pieces.py`, every shard's 30% rung and the join run the parts as
  stages: `gpuprep`, then for each round `gpuedges{r}` and `gpucover{r}`.
  - `gpuedges` runs one task per GPU the job has (`CUDA_VISIBLE_DEVICES`), at once.
  - The join gets its GPUs from `GRES_FINAL` in `pieces30/run.sh` (default `GRES`), e.g. `gpu:h200:4`.
  - Each task's bucket budget is a quarter of the job's memory, divided between the tasks.
- **There are always at least as many hash ranges as tasks,** so every GPU has work.
- **`--nv` only for the shard and final jobs.**

**Checked on the Mac** (numpy, and the C build of the kernels):
- **The self-test** gives the same clusters through:
  - 1 range and many;
  - groups of one range;
  - 3 tasks;
  - staging a range at a time (on a GPU);
  - the parts through files.

  The reader is also checked with records cut across blocks.
- **The 30% sample through 25 ranges, groups of 2 and 2 tasks:** the same 233,041 clusters.
  - Edges +14% (109 M against 95.6 M): the repeats across ranges.
  - Hashing takes 131 s against 167 s with 1 range.
- **The 4-shard pipeline on the pfam subset with 2 tasks** (`CUDA_VISIBLE_DEVICES=0,1`): 224,529 clusters, reach 0.890,
  purity 0.810, against 224,862, 0.889 and 0.811 with the single-process gpuclust. The difference comes from
  Linclust 50%, which differs between runs (302,419 against 302,012 on shard 0).

**Ceilings, ponytail:**
- Repeats across ranges (+~2× edges) are not deduplicated across tasks.
- The cover is single-threaded numpy (a CuPy cover if it shows).
- The staging gathers are single-threaded numpy (threads over chunks if they show).

### Second GPU trial at 1/64: gpuclust in parts, A100 80GB PCIe (2026-12-09)

`FRAC=0.015625 SHARDS=4 RUNG30=gpuclust OUT=g0.015625p GRES=gpu:a100:1 GRES_FINAL=gpu:2`, 16 cores and 64 GB a job
(`--host-gb 16` a shard, 8 a join task). Results in `data/review/pieces30_results2/`.

**Clusters as before:** 22,527,224 (22,528,494 in the first trial). Shards at 50% differ by a few thousand
(Linclust varies between runs), and at 30% by as much.

**Per shard** (wall s, the four shards):

| part | round 0 | round 1 |
| --- | ---: | ---: |
| gpuprep | 20 (host 4.7 GB) | |
| gpuedges | 548–564 | 58–101 |
| of which k-mers + edges | 20–24 | 11 |
| of which score | 503–519 | 40–83 |
| edges scored | 3.10 × 10⁹ (240 a piece), 26 ranges | 1.69 × 10⁹, 15 ranges |
| host peak | 23.0 GB | 14.4 GB |
| gpucover | 44–47 (26.6 M pairs) | 15 (1.2 M pairs) |

gpuclust is ~740 s a shard, against 522–543 s single-process on an H200 NVL. The k-mer step is fixed: 20–24 s for
26 ranges in 2 groups, against 28–31 on the H200 and 112 on the L40S.

**The join on 2 A100s:** 747 s in all (prep 41, edges 278 + 351, covers 33 + 44), against 927 s on one H200. Host
peak 22 GB a task, 2.4 GB for the cover.

**What the numbers show:**
- **Round 0 in the shards scores at ~6 M edges/s,** against 14–18 M in the join and 20–42 M in round 1 on the same
  cards. Round 0 in the shards accepts the most pairs (26.6 M, against 5.8 M in the join round 0). The score stage
  takes the unique accepted keys on the host, single-threaded, twice per range. Shard 2's round 1 took 40 s against
  81–83 s for identical work, which also points at host work or the node, not the kernels. This is a likely cause,
  not yet measured: the score timer covers both kernels and host keys.
- **The hash ranges are skewed (a bug).** The range of a k-mer is the top bits of its pass-0 hash, and pass 0 keeps
  each piece's lowest hashes, so pass-0 rows pile into the low ranges. In a simulation with the code's hashes,
  89% of pass-0 rows fall in the lower half of the ranges, and the lowest range has 2.1× the mean. As a result:
  - **The join's tasks are unbalanced:** task 0 scored 4.31 × 10⁹ edges, against 2.70 × 10⁹ for task 1 (1.6×). With 4
    tasks, task 0 would set the wall time.
  - **The bucket budget overshoots:** a shard's host peak is 23 GB on a 16 GB budget.
  - **The fix:** take the range from the low 32 bits instead (balanced in the same simulation). The edges and
    clusters are unchanged, because a k-mer group stays in one range.
- **Chop took 4.6 h** (16,577 s), against 3.7 h before.

**Full-scale estimate, A100 80GB, the code as run** (× 32 a shard, × 63 the join; repeats across ranges up to
1.6× at ~830 ranges):
- **A shard's gpuclust:** ~6–9.5 h.
  - Round 0 scoring is 4.5–7 h of this.
  - Round 1 is ~1 h, the covers ~0.5 h, hashing (9 groups at `--host-gb` 64) ~0.5–1 h.
- **Host memory of a shard:** ~150 GB. That is the buckets (64 GB budget, ×1.4 for the skew), cutoffs 7 GB, banded
  keys ~40 GB and accepted keys ~7 GB. It fits in 256 GB.
- **The join:** ~1,000 GPU-s in the trial, so ~18–28 GPU-h, plus staging (the join's 170 GB of sequences don't fit on
  a card).
  - Covers ~1.5 h and prep ~0.7 h.
  - On 4 balanced GPUs that is ~7–9 h. With the skew, task 0 of 4 is ~1.5× the mean.
  - Host memory is ~100 GB a task (buckets 32 × 1.4, cutoffs 27, banded keys ~28), so ~400 GB of 512.
- **If round 0's scoring is host-bound and goes to the device,** a shard drops to ~3–4 h.

**Fixed after the trial (2026-12-09):**
- **Ranges from the low 32 bits of the pass-0 hash.**
- **The accepted keys made unique on the device** (`cupy.unique`), not on the host.
- **The score timer split in two:**
  - `score`: the kernels and the device work;
  - `keys`: the host's skip lists, with their merges and lookups.

  The next run shows which one round 0 spends its time in.
- **Checked on the Mac:**
  - The self-test passes.
  - The 30% sample through 25 ranges, as parts with 2 tasks, gives the same 233,041 clusters.
  - The tasks are now balanced: 37.5 M and 40.9 M edges in round 0, 15.6 M and 15.5 M in round 1.

### GPU efficiency: measuring it, and the first changes (2026-12-09)

**Estimated from the trials** (not yet measured):
- **GPU busy time:** the GPUs do work in ~25% of the GPU-hours a run holds.
  - The shard jobs hold their GPU through 2–4 h of CPU stages (Linclust, consensus).
  - The final job holds 4 GPUs through ~6 h of CPU stages (concat, compose, names).
  - The host's key work runs between the kernels.
- **Kernel efficiency:** while busy, the kernels use ~1–5% of the card's peak.
  - The rate: ~2 × 10⁹ cell updates a second (~20 M edges/s × ~100 columns).
  - Each thread reads its two sequences a byte at a time, from scattered rows.

**Measuring it:**
- **Utilisation log:** each GPU job logs `nvidia-smi` every 15 s to `$OUT/gpu_<job>_<task>.csv` (utilisation, memory, power, SM clock). Match it to the stage times in `stages*.log`.
- **Timers:** `gpuclust` edges report:
  - `kernels`: the scoring kernels alone, synchronised;
  - `score`: the kernels plus the rest of the device work;
  - `keys`: the host's skip lists.
- **Profiling one range:** `nsys profile -o r0 python explore/gpuclust.py --part edges DIR --round 0 --task 0 --tasks 1 ...` on an existing `gpuprep` directory. It needs `nsys` on the node; it is not in the image.

**CPU stages out of the GPU jobs** (`pieces.py ladder --phase`; `pieces30/run.sh` with `RUNG30=gpuclust`):

| job | GPU | what it does |
| --- | --- | --- |
| `shard` (array) | none | createdb, Linclust 50%, consensus, FASTA, `gpuprep` (`--phase pre`) |
| `shardgpu` (array, `aftercorr`) | `GRES` | edges and covers, then the shard's names (`--phase gpu`) |
| `final` | none | the representatives, concat, FASTA, `gpuprep` |
| `finalgpu` | `GRES_FINAL` | the join's edges and covers |
| `finalpost` | none | tsv2db, levels, compose, summary (`--phase post`) |

- **Resources:** each GPU job has `CPUS_GPU=16` cores, with the memory and time limit of its CPU job.
- **Resuming:** each job resumes after the last finished stage, as before.
- **Safety check:** `post` refuses to run gpuclust without a GPU.
- **GPU-hours:** at full scale this saves ~25 GPU-h on the shards and ~25 on the final job. The GPU is then held only for the edges and the covers.
- **Fixed in passing:** each consensus now has its own `work/<stage>` directory. Before, the shard tasks running at once shared `work/aln` and `work/prof`.

**Faster kernels.** The outputs are the same, checked against numpy in the self-test. The test now includes row widths that are not a multiple of 8, and band ±16.
- **Sequences read 8 bytes at a time:** each thread keeps the aligned word, so a row costs ~13 memory requests, not ~100.
- **The ungapped scan covers the overlap only:**
  - outside the overlap every column scored −100, so the result is the same;
  - before, every scan was the full row width.
- **The banded rows cover only where the band has a valid cell.** The previous row and the current one sit in two buffers that swap each row; the per-row copy is gone.
- **BLOSUM62 in shared memory.**
- **On the CPU (cc), 1.5× faster ungapped and 1.2× faster banded.** On the GPU the memory requests are the larger cost, so the gain should be larger. The `kernels` timer will show it.

### Host work: numpy's slow `np.unique`, and Rust (`gpuhost/`, 2026-12-09)

**numpy 2.3+ (the image has 2.5.4) makes `np.unique` hash its input.**
- On 10⁷+ random 64-bit keys that is ~17× slower than a sort: 8.9 s against 0.5 s for 2 × 10⁷.
- `np.union1d` calls it too.
- gpuclust used both on the host for:
  - the skip lists (every merge);
  - the union of accepted pairs;
  - each round's centres.

**One trial shard's round-0 key work, simulated** (26 ranges; per range ~3 M accepted edges and 6.3 M banded
candidates; Mac, 12 cores):

| host key work | s |
| --- | ---: |
| as it was (`np.unique`, `union1d`, one thread) | 297 |
| sort-based numpy, lookups on 8 threads | 31 |
| Rust (rayon) | 17 |

So ~300 s of the trial's 509 s round-0 score was probably this. numpy releases the GIL in `searchsorted` and
`take`, so threads alone give 3× on the lookups and 7× on gathering rows.

**What was built:**
- **`gpuhost/`, a Rust cdylib (rayon) called through ctypes:**
  - `uniq`: a parallel sort, then dropping repeats;
  - `merge`: the union of two sorted arrays;
  - `seen`: parallel binary searches.
- **The prep straight from MMseqs2 databases:**
  - **Index:** `index_count` and `index_read` parse the `.index` in parallel.
  - **Data:** `fill` decodes every entry in parallel into the `x.npy` memory map. It handles plain and `--compressed 1` databases: each entry is a u32 size, then either a zstd frame and a 0 byte, or the residues and 0xff.
  - **Split files:** it reads databases split into `name.0, name.1, …`, whose offsets run on across the files (checked on a 12-file `align` output).
  - **Effect:** the `fasta@` stage (`convert2fasta`) and the Python FASTA parse are gone. `gpuprep` takes the database and its keys directly.
- **gpuclust uses `gpuhost` when it's built** (`/opt/mgx/gpuhost/…` in the image; `GPUHOST=` turns it off).
  - Without it, numpy does the same work: a sort-based unique, two-run merges by stable sort (timsort, linear), lookups and gathers on threads, and `convert2fasta` for the prep.
  - The self-test checks that the two paths agree with `np.unique`, `np.union1d`, `np.isin` and fancy indexing. It also checks the database prep (plain, compressed and split into two files) against the FASTA's rows.
- **Uploading sequences to the device in pieces of 4 M rows,** so round 1 (a subset of rows) never copies them all on the host first.

**Ceilings, ponytail:**
- `np.lexsort` in the cover and in `write` stays single-threaded (minutes at full scale).
- The cover's loop stays numpy.

### Third GPU trial at 1/64: split jobs, timers, nvidia-smi (e607da4, before the `np.unique` fix; 2026-12-09)

`OUT=g0.015625q`, A100 80GB PCIe, the same settings as the second trial. Results are in
`data/review/pieces30_results3/new/`.
- **The six-job chain ran as designed:** chop → shard → shardgpu → final → finalgpu → finalpost.
- **Clusters:** 22,523,880 (22,527,224 and 22,528,494 before).

**Where gpuclust's time went, per shard** (wall s, the four shards):

| | round 0 | round 1 |
| --- | ---: | ---: |
| edges stage | 477–498 | 54 |
| k-mers + edges (GPU sorts) | 20 | 10.5 |
| `kernels` (ungapped + banded) | 9.7 | 3.6 |
| `score` (kernels and other device work) | 10.8 | 4.1 |
| **`keys` (host skip lists, `np.unique`)** | **421–444** | **31–32** |
| cover | 38–43 | 2.5–2.8 |

- **Round 0 is 89% host key work.** The kernels score 3.1 × 10⁹ edges in 9.7 s, about 320 M edges/s with the banded step included. That is ~15× the rate the second trial seemed to show, because that figure had the host work in it.
- **The fix is built:** sort-based numpy and `gpuhost` (above). In the simulation the shard's key work dropped from 297 s to 17–31 s.
- **The join's tasks are balanced:** 3.507 × 10⁹ and 3.508 × 10⁹ edges in round 0 (4.31 against 2.70 before the hash-range fix). Its key work was 203–253 s (round 0) and 116–142 s (round 1).
- **GPU utilisation:** 1–4% averaged over a shard GPU job, 7–10% for the join's GPUs. The GPU sat idle while the host did the keys.
- **GPU memory reached 37–40 GB in the shard jobs and 42–47 GB in the join** (nvidia-smi, which counts CuPy's pool).
  - The sequences are only 1.3 and 2.7 GB of that. The rest is one hash range's working set: the edges, their deduplication sorts and the score outputs. That is ~750–900 B per range row at `--range-rows 5e7`.
  - The pool steps up over the first ranges and then stays level.
  - **The working set is the same at full scale,** because every range has ~5 × 10⁷ rows. So it doesn't fit beside a full shard's 41 GB of sequences on an 80 GB card. The fixed 16 GB margin would have put the sequences on the device and run short.
  - **Fixed:** the margin is now ~1 KB per range row, at least 16 GB (`on_device`; 51 GB at `--range-rows 5e7`).
  - **What that decides:**

    | input | A100 80GB | H200 |
    | --- | --- | --- |
    | 1/64 shard | on the device | on the device |
    | full shard (41 GB) | staged a range at a time (~45 GB a range) | on the device |
    | full join (170 GB) | staged | staged |

    The self-test checks these cases.
- **The split jobs:**
  - shardgpu held its GPU for 10 min a shard;
  - the shard CPU job took 7–10 min;
  - the final CPU stages took 3 + 2 min;
  - chop took 4.0 h, still the longest job by far (2,373 CPU-s: it waits on reading the release).

**Projected after the `np.unique`/`gpuhost` fix** (from the timers, with the key work at the simulated 17–31 s):
- **1/64:**
  - shard gpuclust ~100 s, against 600–620 s;
  - the join's edges and covers ~2–3 min, against 9.5 min.
- **Full scale on A100s, ×32 a shard and ×63 the join** (up to 1.6× more edges per piece from repeats across ranges):
  - shardgpu ~1–1.5 h a shard;
  - finalgpu ~2–3 h on 4 GPUs.
- **The GPU part is then no longer the long pole:**
  - chop (4 h at 1/64, more at full scale);
  - Linclust 50% (250–420 s with 16 cores at 1/64; ~0.5–1 h on 64 cores at full scale);
  - the final job's CPU stages (concat, compose: ~3–4 h at full scale).

### Fourth GPU trial at 1/64: gpuhost, Rust database prep, memory margin (76b9714, 2026-12-10)

`OUT=g0.015625r`, A100 80GB PCIe, the same settings as the third trial. Results are in
`data/review/pieces30_results4/`. The GPU jobs first waited on `MaxGRESPerAccount`: the account `rdf` had all 16 of
`gpu_queues`' per-account GPUs in use.

- **Clusters as before:** 22,518,063 (22,523,880 in the third trial). The largest cluster varies between runs (72,178;
  104,829 and 84,349 before), as Linclust's do.
- **Host key work fixed:** `keys` 444 → 21 s (shard round 0), 203–253 → 21 s (join round 0). The kernels are
  unchanged (9.7 s for 3.1 × 10⁹ edges).
- **gpuclust per shard 638 → 111 s** (the fasta stage gone, prep 9 → 5 s, edges round 0 498 → 57 s):

  | stage | third | fourth |
  | --- | --- | --- |
  | fasta + gpuprep | 27 s | 5 s |
  | gpuedges0 | 498 s | 57 s |
  | gpucover0 | 44 s | 19 s |
  | gpuedges1 + gpucover1 | 70 s | 28 s |
  | join: prep … gpucover1 | 611 s | 152 s |

- **Round 0's 57 s now:** k-mers and edges 21 s, scoring 11 s (kernels 10), keys 21 s. No one part dominates.
- **GPU use is still low:** mean utilisation 10–30% a shard (15 s samples: a job is 2 min), 38% the join, memory
  37–42 GB. At this size the job's fixed costs (start-up, reading, writing) are much of the job.
- **The shard job is now Linclust and consensus (~7–8 min on 16 cores), then 2 min on the GPU.**

## Steps on the HPC

Layout as `hpc/weefams/README.md`: the repository at `<base>/weefams`, the runs at `<base>/weefams_runs/weefams/`.

1. **Image** (on the laptop, done: `data/container/weefams_0.16_amd64.tar`, rebuilt 2026-12-07 with the sharded,
   low-disk `pieces.py`; a run inside it on 20,000 real representatives finished end to end):
   - Copy it to `<base>/weefams_runs/weefams/`. Step 2 rebuilds the `.sif` over any older 0.16 (`--force`).
   - Pull the repository there (branch `hpc-propose`).
   - Copy `hpc/weefams/pieces/` into the runs directory, and refresh `site.config`, `common.sh` and
     `00-container/run.sh`.
2. **Build the .sif and smoke-test it:** `cd weefams/00-container && sbatch run.sh`. The log ends with MMseqs2's
   version (`ae60ef69…-64bit`) and `pieces selftest ok`.
3. **Step A**, three jobs at once (set `RELEASE` and `CLUSTERS` as for `subset/`):
   ```bash
   cd weefams/pieces
   export RELEASE=/path/release CLUSTERS=/path/clusters_30.tsv
   FRAC=0.000244140625 sbatch --mem=64G --time=12:00:00 run.sh
   FRAC=0.0009765625   sbatch --mem=64G --time=12:00:00 run.sh
   FRAC=0.00390625     sbatch --mem=128G --time=1-00:00:00 run.sh
   FRAC=0.00390625 MAXSEQS=100 OUT=f0.00390625_m100 sbatch --mem=128G --time=1-00:00:00 run.sh
   ```
4. **Read A:**
   ```bash
   apptainer exec ../weefams_0.16.sif python /opt/mgx/phase4/pieces.py scale f0.000244140625 f0.0009765625 f0.00390625
   ```
   This gives the exponents and the full-scale projection. Compare `f0.00390625_m100/stages.tsv` with
   `f0.00390625/stages.tsv` for what the cap saves.
5. **Step B:**
   ```bash
   FRAC=0.015625 sbatch --cpus-per-task=64 --mem=256G --time=3-00:00:00 run.sh
   ```
   Then run `scale` over all four fractions. Check that the scratch filesystem has 2 TB free first.
6. **Decide C, the cap, and the full run's shape** from the `scale` table. Bring back each fraction's `stages.tsv`
   and `summary.json`; they are small. Each fraction's `clusters.tsv.gz` is a ready `CLUSTERS` for a weefams ladder
   at that fraction.

7. **The 30% clusters** (`pieces30/`, no sbatch: it submits its three jobs):
   ```bash
   cd weefams/pieces30
   RELEASE=/path/release CLUSTERS=/path/clusters_30.tsv FRAC=0.00390625 OUT=f0.00390625 bash run.sh   # a trial
   RELEASE=/path/release CLUSTERS=/path/clusters_30.tsv bash run.sh                                     # full
   ```
   `RUNG30=linclust` makes the 30% rung linear on CPUs, if the trial's `cluster` stage grows too fast;
   `RUNG30=gpuclust` makes it linear on GPUs (the shard and final jobs ask for `GRES`, default `gpu:1`). A
   `No datafile ... clu_step0` failure in `cluster` has passed on resubmission.
8. **The GPU clusterer's benchmark** (`gpuclust/`; "A clusterer of our own for the GPU"):
   - Once, after step 2 (the image has CuPy in it): copy `pieces.faa` and `cons0.faa` from the laptop's
     `data/review/gpuclust/` to `<base>/weefams_runs/weefams/inputs/gpuclust/`, and `hpc/weefams/gpuclust/` from the
     repository to the runs directory.
   - Then:
     ```bash
     cd weefams/gpuclust && sbatch run.sh                    # any GPU
     sbatch --gres=gpu:a100:1 run.sh                          # a given type, as the site names it
     IN=../pieces30/f0.00390625/... ARGS="--id 0.3 ..." sbatch run.sh   # an input of your own: the memory ceiling
     ```
   - The log gives:
     - the GPU;
     - the self-test;
     - for each run, the clusters (the Mac's numpy gave 476,604 at 50% and 233,041 at 30%) and wall seconds per
       stage.
   - Bring the log back: it settles items 1–2 of "GPU 30% clusters for all of MGnify". First run 2026-12-08, an
     A100 80GB: counts as the Mac's, 53 s at 50% and 41 s at 30%; 20 s and 19 s with the sequences on the device;
     15.5 s and 6.4 s with the fused kernels.

**Resubmitting** a fraction resumes after its last finished stage. To rerun one from the start, delete its
directory.

### The full30 rerun (2026-12-17; image 0.16 with `--mask`, `--mask-kmers 1.8`, `--comp`, the key fix and `explore/cluster_quality.py`)

The first full30 run's clusters are invalid: MMseqs2 20 keeps DB keys as 32-bit, and shard 7's keys (from
3,929,412,302) passed 2³² and wrapped onto shard 0's (0 of 171 sampled shard-7 members aligned to their
representative). The code now keeps each shard's DBs on its own keys and adds the offset outside MMseqs2, and the 30%
rung adds `--mask 2.2 --mask-kmers 1.8` (prep, and 1.8 in the k-mer stages) and `--comp` ("A clusterer of our own for the GPU"). A rerun is from chop, in a new
`OUT`: the code refuses to resume a directory whose DBs have global keys.

1. **The image** (laptop): `container/build.sh` writes `data/container/weefams_0.16_amd64.tar`, with its `.sha256`.
2. **Copy it and its `.sha256`** to `<base>/weefams_runs/weefams/`, and check it there:
   `sha256sum -c weefams_0.16_amd64.tar.sha256`.
3. **Copy `hpc/weefams/pieces30/`** (`run.sh` and the new `quality.sh`) from the repository to
   `<base>/weefams_runs/weefams/pieces30/`.
4. **Build the `.sif`** and its smoke test (it replaces the old one: no pieces30 job may be running on it):
   ```bash
   cd <base>/weefams_runs/weefams/00-container && sbatch run.sh
   ```
   Its log ends with `pieces selftest ok`, gpuclust's `selftest ok`, and weefams' and propose's self-checks.
5. **The rerun**, as the last full run but in a new `OUT`:
   ```bash
   cd <base>/weefams_runs/weefams/pieces30
   RELEASE=/path/release CLUSTERS=/path/clusters_30.tsv RUNG30=gpuclust OUT=full30m GRES=gpu:a100:1 \
       TIME_SHARD=12:00:00 TIME_FINAL=12:00:00 FINAL_TASKS=6 LOCAL=/tmp MEM_TASK=210G bash run.sh
   ```
6. **While it runs:**
   - each `gpuprep` stage's log line now has `masked residues`, `k-mer masked residues` (3–20% of the masked ones on
     the test sets) and `mask` (about 15 s a million pieces a thread, on
     4 threads: ~1 h a shard, ~1.7 h for the join's prep);
   - the GPU kernels count unmasked columns too, which hasn't run on a GPU before: on the CPU it made scoring ~35%
     slower, and `--mask-kmers 1.8` took about as much back. Compare `kernels` in `stages*.tsv` with the last run's.
7. **When it has finished: cluster quality against Pfam** (`explore/cluster_quality.py`, through `quality.sh`):
   - Once: download `Pfam-A.clans.tsv.gz` and `Pfam-A.hmm.dat.gz` from Pfam's FTP (`current_release/`) into a
     directory, e.g. `<base>/pfam/`. The release's `mgy_proteins_pfam.parquet` gives the domains; the script stops
     with the columns it found if they aren't `protein_id, pfam_accession, hmm_from, hmm_to, env_from, env_to`.
   - Then:
     ```bash
     cd <base>/weefams_runs/weefams/pieces30
     RELEASE=/path/release OUT=full30m PFAM=<base>/pfam sbatch quality.sh
     ```
     (`FRAC=0.001` by default: every member of 0.1% of the clusters. 16 cores, 64 GB, up to 8 h: most of it the scan
     of the release's Pfam table.)
   - Bring back `full30m/quality.txt`. On the 400k pfam sample's pieces30 run (every cluster) it gave: pure 0.820,
     core 0.948, apart 0.064, off_rep 0.048; off-family members boundary 0.092, none 0.060, same clan 0.006, other
     0.006, neighbour 0.004; drift only in models of 300 columns or more (apart 0.105, and 92% of all apart pairs
     MFS_1, its two halves). Full30 should be close to that. Worth a look if it isn't: `other` well above 0.01
     (unrelated families joined), `apart` above ~0.1 outside MFS-like families (a chain along domains), or
     cluster-protein reach often past 200 residues.
   - Then the spot check (`spot.py`, `spot2.py`) on `full30m`: shard 7's clusters should now align.

**What the pfam sample showed about the chopping** (pieces30 run locally on the 400k sample, 2026-12-17):
- Drift along domains is small. Members of a cluster's family share one HMM column in 95% of cases. The pairs that
  share none are 6% of pairs, 92% of them MFS_1 about half the model apart: its two homologous 6-helix halves, joined
  by real homology.
- Off-family members are mostly pieces across a domain boundary (9%) or pieces in no Pfam domain (6%). Unrelated
  families are 0.6% of members.
- A chopping artefact that doesn't matter: the last piece ends at the protein's end, so it overlaps the piece before
  it by 60–90 identical residues, and 76% of such pairs share a cluster. A chop with a shorter tail piece instead (from
  the step after the last whole piece) removed those links but left drift in HMM coordinates as it was (0.064 → 0.065),
  cost reach (0.658 → 0.656 of domains held by a cluster of their family) and made 25% more clusters. It was not kept.
