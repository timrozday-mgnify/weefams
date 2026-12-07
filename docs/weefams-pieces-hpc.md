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

`hpc/weefams/pieces/run.sh` runs `pieces.py ladder` for one fraction in one job. In order, the job:
1. **chop:** one DuckDB pass reads `mgy_protein_sequences.parquet` and keeps the members of the 30% table, which are
   the MGnify90 representatives, whose `hash(protein_id)` < f.
2. **createdb.**
3. **rung 0:** Linclust at 50%.
4. **rung 1:** `cluster` at 30%.
5. **rungs 2 and 3:** the profile rounds (`search` at E ≤ 10⁻³, then `clust`).
6. **compose:** each piece's final cluster.

Between rungs, `align`, `result2profile` and `profile2consensus` make the next rung's consensus representatives.
Intermediate databases are deleted as soon as nothing later reads them, so the disk peak is what a full run would
hold.

**Per stage,** in `f<FRAC>/stages.tsv`:
- wall seconds;
- CPU seconds (user + system, the child and its descendants);
- peak RSS;
- the run directory's peak and final size, polled every 15 s.

**Per fraction,** in `f<FRAC>/summary.json`:
- pieces and proteins;
- each rung's input and clusters;
- the final clusters: singletons, ≥ 5, ≥ 25, ≥ 100, the largest.

**Outputs:**
- `f<FRAC>/clusters.tsv.gz` holds (representative, member), sorted by representative. Members are named
  `MGYP<12 digits>_<start>`, with a 0-based start. It is the weefams pipeline's `CLUSTERS` for pieces (`hpc-propose`
  b503b8f: `profile-clusters` reads such a member as a 100-residue piece of that protein).
- `f<FRAC>/final.parquet` holds the same as (piece, cluster).

**Across fractions,** `pieces.py scale f*/` fits log cost against log pieces for each stage. It extrapolates to
6.3 × 10⁹ pieces: CPU-h, wall (at the pilot's parallel efficiency), peak RSS and peak disk, with each stage's
exponent.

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

## Steps on the HPC

Layout as `hpc/weefams/README.md`: the repository at `<base>/weefams`, the runs at `<base>/weefams_runs/weefams/`.

1. **Image** (on the laptop, done: `data/container/weefams_0.16_amd64.tar`):
   - Copy it to `<base>/weefams_runs/weefams/`.
   - Pull the repository there (branch `hpc-propose`).
   - Copy `hpc/weefams/pieces/` into the runs directory, and refresh `site.config`, `common.sh` and
     `00-container/run.sh`.
2. **Build the .sif and smoke-test it:** `cd weefams/00-container && sbatch run.sh`. The log ends with MMseqs2's
   version (`20.ae60e…`) and `pieces selftest ok`.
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

**Resubmitting** a fraction resumes after its last finished stage. To rerun one from the start, delete its
directory.
