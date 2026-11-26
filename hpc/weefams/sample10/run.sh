#!/usr/bin/env bash
#SBATCH --job-name=weefams-sample10
#SBATCH --output=%x.%j.log
#SBATCH --time=7-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --export=ALL
# Trial before full scale: the same inputs as full/, with 10% of the proteins kept by a hash of
# their names (shard-proteins --sample; the same proteins whatever the input order or sharding).
# About a tenth of full/'s cost (~3e2 CPU-h for 1e5 profiles x 1e8 proteins) and storage.
#   PROTEINS=/path/mgy_proteins.fa.gz PROFILES=/path/initial.hmm sbatch run.sh
# Sizes, for about 1e8 kept proteins (override as needed):
#   SAMPLE=0.1     fraction of proteins kept
#   PER=5000000    proteins per shard (20 shards)
#   CHUNKS=10      profile chunks, as full/ (the same profiles)
#   BATCHES=50     weefam build batches
#   FRAC=0.02      vertical-tree protein sample: about 2 M proteins, as full/ (FRAC x kept proteins)
# The cut is still set for 1e9 targets (--wee_z), so weefams are comparable with full/'s.
source ../common.sh
: "${PROTEINS:?set PROTEINS to the protein FASTA (plain or .gz), or a glob of several}"
: "${PROFILES:?set PROFILES to the initial profile HMM file}"
wee --proteins "$PROTEINS" --profiles "$PROFILES" --sample "${SAMPLE:-0.1}" --per "${PER:-5000000}" \
    --chunks "${CHUNKS:-10}" --batches "${BATCHES:-50}" --frac "${FRAC:-0.02}"
