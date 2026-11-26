#!/usr/bin/env bash
#SBATCH --job-name=weefams-full
#SBATCH --output=%x.%j.log
#SBATCH --time=14-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --export=ALL
# Full scale: the initial profiles x all MGnify proteins (docs/weefams.md section 3.12: about
# 1.7e3 CPU-h for 1e5 profiles x 1e9 proteins, 98% of it SEARCH).
#   PROTEINS=/path/mgy_proteins.fa.gz PROFILES=/path/initial.hmm sbatch run.sh
# Sizes, for about 1e9 proteins and 1e5 profiles (override as needed):
#   PER=5000000    proteins per shard (200 shards; a shard is read whole by SEARCH and WEXTRACT)
#   CHUNKS=10      profile chunks (about 1e4 profiles each: one filter index per chunk);
#                  SEARCH tasks = shards x chunks, about 0.8 CPU-h each here
#   BATCHES=200    weefam build batches
#   FRAC=0.002     protein sample of the vertical tree: about 2 M proteins, twice the laptop's
#                  exact 1 M test; Jaccard depends on the sampled count per window, not the fraction
source ../common.sh
: "${PROTEINS:?set PROTEINS to the protein FASTA (plain or .gz), or a glob of several}"
: "${PROFILES:?set PROFILES to the initial profile HMM file}"
wee --proteins "$PROTEINS" --profiles "$PROFILES" --per "${PER:-5000000}" --chunks "${CHUNKS:-10}" \
    --batches "${BATCHES:-200}" --frac "${FRAC:-0.002}"
