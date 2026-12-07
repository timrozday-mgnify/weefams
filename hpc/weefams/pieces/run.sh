#!/usr/bin/env bash
#SBATCH --job-name=weefams-pieces
#SBATCH --output=%x.%j.log
#SBATCH --time=3-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --export=ALL
# Piece clustering to 30% and below in bounded disk (phase4/pieces.py; docs/weefams-pieces-hpc.md): the MGnify90
# representatives with hash below FRAC, cut into pieces of 100 every 50; per protein-hash shard, linclust 50% and
# cluster 30% with consensus representatives; then two profile rounds over all shards, searched chunk by chunk and
# reduced to each target's top-k queries. Every stage's wall, CPU, peak memory and disk go to f<FRAC>/stages.tsv.
#   RELEASE=/path/release CLUSTERS=/path/clusters_30.tsv FRAC=0.000244140625 sbatch run.sh
# RELEASE: the MGnify Proteins release directory (mgy_protein_sequences.parquet); CLUSTERS: the 30% table of the
# MGnify90 representatives (representative, member), whose members are the proteins used.
# Settings: FRAC (1 = everything), SHARDS=8, ROUNDS=2, CHUNK=2000000 (query profiles per search chunk), TOPK=4,
# MAXSEQS=1000 (prefilter hits per profile), SEARCH_S=5.7 (the rounds' search sensitivity), OUT=f$FRAC. Resubmitting resumes after the last finished stage.
# Size --cpus-per-task, --mem and --time per fraction (docs/weefams-pieces-hpc.md); memory is passed on to MMseqs2
# (--split-memory-limit, 70%) and DuckDB (80%).
# Then, over the finished fractions:  apptainer exec ../weefams_0.16.sif python /opt/mgx/phase4/pieces.py scale f*/
set -euo pipefail
[[ -f run.sh && -f ../site.config ]] || { echo "submit from the run's directory: cd pieces && sbatch run.sh" >&2; exit 1; }
: "${RELEASE:?set RELEASE to the release directory}"
: "${CLUSTERS:?set CLUSTERS to the 30% cluster table (representative, member)}"
: "${FRAC:?set FRAC, the fraction of representatives (by hash)}"
sif=../weefams_0.16.sif
[[ -f $sif ]] || { echo "no $sif: run 00-container first" >&2; exit 1; }
bin=$(command -v apptainer || command -v singularity)
release=$(realpath -s "$RELEASE") clusters=$(realpath -s "$CLUSTERS")
binds=()
for p in "$release" "$clusters" "$(realpath "$RELEASE")" "$(realpath "$CLUSTERS")" "$(realpath "$PWD")"; do
    t=/$(cut -d/ -f2 <<< "$p"); [[ " ${binds[*]-} " == *" $t "* ]] || binds+=(-B "$t")
done
mem=$(( ${SLURM_MEM_PER_NODE:-131072} / 1024 ))
"$bin" exec "${binds[@]}" "$sif" python /opt/mgx/phase4/pieces.py ladder --release "$release" --clusters "$clusters" \
    --frac "$FRAC" --dir "${OUT:-f$FRAC}" --shards "${SHARDS:-8}" --rounds "${ROUNDS:-2}" \
    --chunk-queries "${CHUNK:-2000000}" --top-k "${TOPK:-4}" --max-seqs "${MAXSEQS:-1000}" --search-s "${SEARCH_S:-5.7}" \
    --threads "${SLURM_CPUS_PER_TASK:-32}" --mem-gb "$mem"
column -t "${OUT:-f$FRAC}/stages.tsv"
cat "${OUT:-f$FRAC}/summary.json"
