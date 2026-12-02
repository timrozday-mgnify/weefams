# weefams

Weefams (*Window-Extracted Elementary families*) are short protein profile HMMs, 40–100 columns, one per conserved
stretch of sequence, built automatically from MGnify proteins to profile metagenomes, above all reads, with
[kfpfam](https://github.com/timrozday-mgnify/kfpfam) (a k-mer prefilter, then HMMER). Each carries its own cut score
(a GA line): 0.01 false positives expected over 10⁹ targets, whatever the read length.

How it works: initial profiles (from 30% protein clusters) are searched once against the proteins; each hit places the
profiles' windows (50 columns, step 25) on residues; windows of different profiles on the same residues are merged in a
vertical tree; a weefam is built at chosen nodes from their members, cut, and kept if it finds held-out members' read-length
fragments. At scale it runs in a ladder of rungs, from large clusters to small, each leaving out the proteins earlier
rungs covered.

- **Method:** [docs/weefams.md](docs/weefams.md)
- **Running it on the HPC, and what comes next:** [docs/weefams-hpc-plan.md](docs/weefams-hpc-plan.md),
  [hpc/weefams/README.md](hpc/weefams/README.md)
- **What was measured:** [docs/progress.md](docs/progress.md)

## Layout

```
phase4/         the pipeline: stages.py (every stage, file in and file out), segpipe.py (search and kfpfam's index),
                weefams.py (building and cutting weefams), chaining.py, segtree.py, boundaries.py (profile builds);
                costs.py, prefilter.py and the rest: the explorations behind them
segjoin/        Rust: the sampled inverted-index join and sparse average linkage (segjoin.py loads it)
shardfa/        Rust: shard-proteins compiled (the same shards as the Python stage, ~5x faster; stages.py calls it)
explore/        exploration scripts cited in docs/progress.md (widths, read tests, chaining, kfpfam settings)
nextflow/       weefams.nf (the weefam workflow), round.nf (shared processes), main.nf (the earlier segment-tree rounds)
container/      the image: segjoin, kfpfam's filter, Python stages (build.sh)
hpc/weefams/    Slurm and Singularity run directories: 00-container, test-1m, ladder, sample10, full
docs/
```

`data/` (local inputs and outputs, several GB) is not in the repository.

## Setup (local)

Needs [uv](https://docs.astral.sh/uv/), a Rust toolchain and a kfpfam checkout (its `filter` crate, 9833cf6 or later).

```bash
uv sync
cargo build --release --manifest-path segjoin/Cargo.toml
cargo build --release --manifest-path shardfa/Cargo.toml   # optional: shard-proteins falls back to Python
cargo build --release --manifest-path ../kfpfam/filter/Cargo.toml   # or set KFPFAM_FILTER to a filter binary
uv run python phase4/weefams.py                                      # self-check
```

The local test is the first 1 M MGnify90 representatives and their MMseqs2 30% clusters, in `data/scale/`
(`sub1m.one.faa`, `cl/c30_cluster.tsv`):

```bash
nextflow run nextflow/weefams.nf --clusters data/scale/cl/c30_cluster.tsv --min_members 25 --frac 1
```

It gives 691 initial profiles and about 6,160 weefams (see `docs/progress.md`).

## The image

`container/build.sh` builds `weefams:0.10` for x86_64 and saves `data/container/weefams_0.10_amd64.tar` for Apptainer or
Singularity (`KFPFAM_SRC` points at kfpfam's `filter` crate, `~/Documents/kfpfam/filter` by default).
`container/build.sh arm64` builds an image for local tests on Apple silicon (`-profile docker_arm64`).

## Origin

Moved on 2026-11-26 from a private exploration repository, where the earlier phases (family trees, splitting and
trimming of whole profiles) remain. Its detailed notes are cited in `docs/weefams.md` as `phase4.md`, by section.
