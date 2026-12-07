#!/usr/bin/env bash
#SBATCH --job-name=weefams-pieces30
#SBATCH --output=%x.%A_%a.log
#SBATCH --ntasks=1
#SBATCH --export=ALL
# Pieces of the MGnify90 representatives clustered to 30%, for weefams (phase4/pieces.py ladder --rounds 0 --join;
# docs/weefams-pieces-hpc.md, "The 30% pipeline"). Three jobs, chained:
#   chop    one DuckDB pass: pieces of 100 every 50, as SHARDS gzip FASTA files, and each shard's count;
#   shard   an array task per shard: createdb, Linclust 50%, consensus representatives, then the 30% rung: RUNG30=cluster
#           (cluster -s 4) or RUNG30=linclust (13-letter Linclust: linear, 2 points less reach);
#   final   the 30% representatives of all shards joined (Linclust 30%, 13-letter alphabet), then the names.
# Submit from this directory, without sbatch (it submits the three jobs itself):
#   RELEASE=/path/release CLUSTERS=/path/clusters_30.tsv bash run.sh
# RELEASE: the MGnify Proteins release directory (mgy_protein_sequences.parquet); CLUSTERS: the 30% table of the
# MGnify90 representatives (representative, member), whose members are the proteins used.
# Settings: FRAC=1 (a hash fraction, for a trial), SHARDS=8, RUNG30=cluster, PARALLEL=2 (shard tasks at once: each holds about
# 1/SHARDS of the disk), OUT=out. Resubmitting resumes each job after its last finished stage.
# Output, for weefams: $OUT/clusters.tsv.gz (representative, member; members MGYP<12 digits>_<start>, the ladder's
# CLUSTERS for pieces), $OUT/final.parquet (piece, cluster), $OUT/summary.json; costs in $OUT/stages*.tsv.
set -euo pipefail
[[ -f run.sh && -f ../site.config ]] || { echo "run from the run's directory: cd pieces30 && bash run.sh" >&2; exit 1; }
: "${RELEASE:?set RELEASE to the release directory}"
: "${CLUSTERS:?set CLUSTERS to the 30% cluster table (representative, member)}"
SHARDS=${SHARDS:-8} OUT=${OUT:-out} FRAC=${FRAC:-1}
sif=../weefams_0.16.sif
[[ -f $sif ]] || { echo "no $sif: run 00-container first" >&2; exit 1; }

if [[ -z ${SLURM_JOB_ID:-} ]]; then  # submit the three jobs (sizes for the full run: docs/weefams-pieces-hpc.md)
    export RELEASE CLUSTERS SHARDS OUT FRAC RUNG30=${RUNG30:-cluster}
    c=$(sbatch --parsable --export=ALL,PART=chop --cpus-per-task=32 --mem=128G --time=1-00:00:00 run.sh)
    s=$(sbatch --parsable --export=ALL,PART=shard --dependency=afterok:$c --array=0-$((SHARDS - 1))%${PARALLEL:-2} \
        --cpus-per-task=64 --mem=256G --time=4-00:00:00 run.sh)
    f=$(sbatch --parsable --export=ALL,PART=final --dependency=afterok:$s --cpus-per-task=64 --mem=512G \
        --time=3-00:00:00 run.sh)
    echo "chop $c, shards $s, final $f: logs weefams-pieces30.<job>_<task>.log, costs $OUT/stages*.tsv"
    exit 0
fi

bin=$(command -v apptainer || command -v singularity)
release=$(realpath -s "$RELEASE") clusters=$(realpath -s "$CLUSTERS")
binds=()
for p in "$release" "$clusters" "$(realpath "$RELEASE")" "$(realpath "$CLUSTERS")" "$(realpath "$PWD")"; do
    t=/$(cut -d/ -f2 <<< "$p"); [[ " ${binds[*]-} " == *" $t "* ]] || binds+=(-B "$t")
done
"$bin" exec "${binds[@]}" "$sif" python /opt/mgx/phase4/pieces.py ladder --release "$release" --clusters "$clusters" \
    --frac "$FRAC" --dir "$OUT" --shards "$SHARDS" --rounds 0 --join --rung30 "${RUNG30:-cluster}" --part "$PART" --shard "${SLURM_ARRAY_TASK_ID:-0}" \
    --threads "${SLURM_CPUS_PER_TASK:-32}" --mem-gb "$(( ${SLURM_MEM_PER_NODE:-131072} / 1024 ))"
[[ $PART != final ]] || cat "$OUT/summary.json"
