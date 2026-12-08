#!/usr/bin/env bash
#SBATCH --job-name=weefams-pieces30
#SBATCH --output=%x.%A_%a.log
#SBATCH --ntasks=1
#SBATCH --export=ALL
# Pieces of the MGnify90 representatives clustered to 30%, for weefams (phase4/pieces.py ladder --rounds 0 --join;
# docs/weefams-pieces-hpc.md, "The 30% pipeline"). Three jobs, chained:
#   chop    one DuckDB pass: pieces of 100 every 50, as SHARDS gzip FASTA files, and each shard's count;
#   shard   an array task per shard: createdb, Linclust 50%, consensus representatives, then the 30% rung: RUNG30=cluster
#           (cluster -s 4), RUNG30=linclust (13-letter Linclust: linear, 2 points less reach) or RUNG30=gpuclust
#           (explore/gpuclust.py: linear, as cluster -s 4 on the pfam sample; the shard and final jobs then ask for
#           GPUs, GRES, default gpu:1, an 80 GB card or larger at full scale);
#   final   the 30% representatives of all shards joined (13-letter Linclust at 30%, or gpuclust over every GPU
#           the job has: GRES_FINAL, default GRES; e.g. gpu:h200:4 at full scale), then the names.
# Submit from this directory, without sbatch (it submits the three jobs itself):
#   RELEASE=/path/release CLUSTERS=/path/clusters_30.tsv bash run.sh
# RELEASE: the MGnify Proteins release directory (mgy_protein_sequences.parquet); CLUSTERS: the 30% table of the
# MGnify90 representatives (representative, member), whose members are the proteins used.
# Settings: FRAC=1 (a hash fraction, for a trial), SHARDS=8, RUNG30=cluster, GRES=gpu:1, GRES_FINAL=$GRES, PARALLEL=2 (shard tasks at once: each holds about
# 1/SHARDS of the disk), OUT=out; the shard and final jobs' CPUS_SHARD=64 MEM_SHARD=256G TIME_SHARD=4-00:00:00
# CPUS_FINAL=64 MEM_FINAL=512G TIME_FINAL=3-00:00:00 (full-scale sizes: a trial needs far less, and a GPU node may
# have fewer cores or less memory). Resubmitting resumes each job after its last finished stage.
# Output, for weefams: $OUT/clusters.tsv.gz (representative, member; members MGYP<12 digits>_<start>, the ladder's
# CLUSTERS for pieces), $OUT/final.parquet (piece, cluster), $OUT/summary.json; costs in $OUT/stages*.tsv.
set -euo pipefail
[[ -f run.sh && -f ../site.config ]] || { echo "run from the run's directory: cd pieces30 && bash run.sh" >&2; exit 1; }
: "${RELEASE:?set RELEASE to the release directory}"
: "${CLUSTERS:?set CLUSTERS to the 30% cluster table (representative, member)}"
SHARDS=${SHARDS:-8} OUT=${OUT:-out} FRAC=${FRAC:-1}
sif=../weefams_0.16.sif
[[ -f $sif ]] || { echo "no $sif: run 00-container first" >&2; exit 1; }

if [[ -z ${PART:-} ]]; then  # not one of the three jobs (even inside an allocation, or under sbatch): submit them (sizes for the full run: docs/weefams-pieces-hpc.md)
    export RELEASE CLUSTERS SHARDS OUT FRAC RUNG30=${RUNG30:-cluster}
    gpu=() gpuf=() && [[ $RUNG30 != gpuclust ]] || gpu=(--gres="${GRES:-gpu:1}") gpuf=(--gres="${GRES_FINAL:-${GRES:-gpu:1}}")
    # a job that can't be submitted (e.g. no node has its GPUs, cores and memory) cancels the ones before it
    c=$(sbatch --parsable --export=ALL,PART=chop --cpus-per-task=32 --mem=128G --time=1-00:00:00 run.sh) \
        || { echo "the chop job wasn't submitted" >&2; exit 1; }
    s=$(sbatch --parsable --export=ALL,PART=shard --dependency=afterok:$c --array=0-$((SHARDS - 1))%${PARALLEL:-2} \
        ${gpu[@]+"${gpu[@]}"} --cpus-per-task="${CPUS_SHARD:-64}" --mem="${MEM_SHARD:-256G}" --time="${TIME_SHARD:-4-00:00:00}" \
        run.sh) || { scancel "$c"; echo "the shard jobs weren't submitted (chop $c cancelled)" >&2; exit 1; }
    f=$(sbatch --parsable --export=ALL,PART=final --dependency=afterok:$s ${gpuf[@]+"${gpuf[@]}"} \
        --cpus-per-task="${CPUS_FINAL:-64}" --mem="${MEM_FINAL:-512G}" --time="${TIME_FINAL:-3-00:00:00}" run.sh) \
        || { scancel "$c" "$s"; echo "the final job wasn't submitted (chop $c and shards $s cancelled)" >&2; exit 1; }
    echo "chop $c, shards $s, final $f: logs weefams-pieces30.<job>_<task>.log, costs $OUT/stages*.tsv"
    exit 0
fi

bin=$(command -v apptainer || command -v singularity)
release=$(realpath -s "$RELEASE") clusters=$(realpath -s "$CLUSTERS")
binds=()
for p in "$release" "$clusters" "$(realpath "$RELEASE")" "$(realpath "$CLUSTERS")" "$(realpath "$PWD")"; do
    t=/$(cut -d/ -f2 <<< "$p"); [[ " ${binds[*]-} " == *" $t "* ]] || binds+=(-B "$t")
done
nv=() && [[ ${RUNG30:-cluster} != gpuclust || $PART == chop ]] || nv=(--nv)
"$bin" exec ${nv[@]+"${nv[@]}"} "${binds[@]}" "$sif" python /opt/mgx/phase4/pieces.py ladder --release "$release" --clusters "$clusters" \
    --frac "$FRAC" --dir "$OUT" --shards "$SHARDS" --rounds 0 --join --rung30 "${RUNG30:-cluster}" --part "$PART" --shard "${SLURM_ARRAY_TASK_ID:-0}" \
    --threads "${SLURM_CPUS_PER_TASK:-32}" --mem-gb "$(( ${SLURM_MEM_PER_NODE:-131072} / 1024 ))"
[[ $PART != final ]] || cat "$OUT/summary.json"
