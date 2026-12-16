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
# With RUNG30=gpuclust, the GPU work is in jobs of its own, so no GPU waits on a CPU stage: shard (CPU: to gpuclust's
# prep) -> shardgpu (an array task per shard, after its shard task: edges, covers, the shard's end) -> final (CPU:
# the representatives, the join's prep) -> finalgpu (the join's edges and covers) -> finalpost (CPU: the names).
# The GPU jobs have CPUS_GPU=16 cores, the memory and time of their CPU job, and log nvidia-smi every 15 s to
# $OUT/gpu_<job>_<task>.csv (utilization.gpu: the share of time a kernel ran).
# FINAL_TASKS=T (e.g. 8): instead of finalgpu, the join's edges as T one-GPU jobs a round (GRES_TASK=gpu:1,
# MEM_TASK=300G, CPUS_GPU cores, TIME_FINAL), each on whatever node has room, so each node caches the join's sequences
# for itself; each round's cover in a CPU job after them: final -> edges0 (array) -> cover0 -> edges1 (array) ->
# finalpost. LOCAL=DIR (node-local disk, e.g. /tmp, ~80 GB free): the GPU jobs read the sequences from a copy there.
# Submit from this directory, without sbatch (it submits the three jobs itself):
#   RELEASE=/path/release CLUSTERS=/path/clusters_30.tsv bash run.sh
# RELEASE: the MGnify Proteins release directory (mgy_protein_sequences.parquet); CLUSTERS: the 30% table of the
# MGnify90 representatives (representative, member), whose members are the proteins used.
# Settings: MEM_CHOP=256G (the full run's 1.66e9 representatives: 128G ran out), FRAC=1 (a hash fraction, for a trial), SHARDS=8, RUNG30=cluster, GRES=gpu:1, GRES_FINAL=$GRES, PARALLEL=2 (shard tasks at once: each holds about
# 1/SHARDS of the disk), OUT=out; the shard and final jobs' CPUS_SHARD=64 MEM_SHARD=256G TIME_SHARD=4-00:00:00
# CPUS_FINAL=64 MEM_FINAL=512G TIME_FINAL=3-00:00:00, MEM_FINALGPU=$MEM_FINAL (440G for gpu:a100:4: those nodes
# have 460000 MB) (full-scale sizes: a trial needs far less, and a GPU node may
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
    export RELEASE CLUSTERS SHARDS OUT FRAC RUNG30=${RUNG30:-cluster} FINAL_TASKS=${FINAL_TASKS:-0} LOCAL=${LOCAL:-}
    shard=(--mem="${MEM_SHARD:-256G}" --time="${TIME_SHARD:-4-00:00:00}") final=(--mem="${MEM_FINAL:-512G}" --time="${TIME_FINAL:-3-00:00:00}")
    cs=--cpus-per-task="${CPUS_SHARD:-64}" cf=--cpus-per-task="${CPUS_FINAL:-64}" cg=--cpus-per-task="${CPUS_GPU:-16}"
    jobs=()
    sub() {  # sbatch, or cancel the jobs before it (e.g. no node has the GPUs, cores and memory asked for)
        local j; j=$(sbatch --parsable "$@" run.sh) || { [[ ${#jobs[@]} == 0 ]] || scancel "${jobs[@]}"
            echo "a job wasn't submitted: ${jobs[*]-none} cancelled" >&2; exit 1; }
        echo "$j"
    }
    c=$(sub --export=ALL,PART=chop --cpus-per-task=32 --mem="${MEM_CHOP:-256G}" --time=1-00:00:00); jobs+=("$c")
    s=$(sub --export=ALL,PART=shard --dependency=afterok:$c --array=0-$((SHARDS - 1))%${PARALLEL:-2} "$cs" "${shard[@]}"); jobs+=("$s")
    if [[ $RUNG30 == gpuclust ]]; then
        sg=$(sub --export=ALL,PART=shardgpu --dependency=aftercorr:$s --array=0-$((SHARDS - 1))%${PARALLEL:-2} \
            --gres="${GRES:-gpu:1}" "$cg" "${shard[@]}"); jobs+=("$sg")
        f=$(sub --export=ALL,PART=final --dependency=afterok:$sg "$cf" "${final[@]}"); jobs+=("$f")
        if (( FINAL_TASKS > 0 )); then  # gpuclust's 2 rounds (pieces.py G30), each: T one-GPU jobs, then a cover
            prev=$f got=""
            for r in 0 1; do
                e=$(sub --export=ALL,PART=finaledges,ROUND=$r --dependency=afterok:$prev --array=0-$((FINAL_TASKS - 1)) \
                    --gres="${GRES_TASK:-gpu:1}" "$cg" --mem="${MEM_TASK:-300G}" --time="${TIME_FINAL:-3-00:00:00}"); jobs+=("$e")
                prev=$(sub --export=ALL,PART=finalpost --dependency=afterok:$e "$cf" "${final[@]}"); jobs+=("$prev")
                got+=" round $r: edges $e, cover $prev;"
            done
            echo "chop $c, shards $s, shards on the GPU $sg, final $f;$got the last cover also writes the names"
        else
            fg=$(sub --export=ALL,PART=finalgpu --dependency=afterok:$f --gres="${GRES_FINAL:-${GRES:-gpu:1}}" \
                "$cg" "${final[@]}" ${MEM_FINALGPU:+--mem=$MEM_FINALGPU}); jobs+=("$fg")
            fp=$(sub --export=ALL,PART=finalpost --dependency=afterok:$fg "$cf" "${final[@]}")
            echo "chop $c, shards $s, shards on the GPU $sg, final $f, final on the GPU $fg, final names $fp"
        fi
    else
        f=$(sub --export=ALL,PART=final --dependency=afterok:$s "$cf" "${final[@]}")
        echo "chop $c, shards $s, final $f"
    fi
    echo "logs weefams-pieces30.<job>_<task>.log, costs $OUT/stages*.tsv"
    exit 0
fi
case $PART in  # the job -> pieces.py's part and phase
    chop) part=chop phase=all ;;
    shard | final) part=$PART phase=all && [[ ${RUNG30:-cluster} != gpuclust ]] || phase=pre ;;
    shardgpu | finalgpu) part=${PART%gpu} phase=gpu ;;
    finaledges) part=final phase=edges ;;
    finalpost) part=final phase=post ;;
    *) echo "PART=$PART: not a job of this pipeline" >&2; exit 1 ;;
esac
if [[ $phase == gpu || $phase == edges ]] && command -v nvidia-smi > /dev/null; then
    mkdir -p "$OUT"
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm \
        --format=csv -l 15 > "$OUT/gpu_${PART}${ROUND:-}_${SLURM_ARRAY_TASK_ID:-0}.csv" &
    smi=$!
    trap 'kill $smi 2> /dev/null || true' EXIT
fi

bin=$(command -v apptainer || command -v singularity)
release=$(realpath -s "$RELEASE") clusters=$(realpath -s "$CLUSTERS")
binds=()
for p in "$release" "$clusters" "$(realpath "$RELEASE")" "$(realpath "$CLUSTERS")" "$(realpath "$PWD")" ${LOCAL:+"$LOCAL"}; do
    t=/$(cut -d/ -f2 <<< "$p"); [[ " ${binds[*]-} " == *" $t "* ]] || binds+=(-B "$t")
done
nv=() && [[ $phase != gpu && $phase != edges ]] || nv=(--nv)
"$bin" exec ${nv[@]+"${nv[@]}"} "${binds[@]}" "$sif" python /opt/mgx/phase4/pieces.py ladder --release "$release" --clusters "$clusters" \
    --frac "$FRAC" --dir "$OUT" --shards "$SHARDS" --rounds 0 --join --rung30 "${RUNG30:-cluster}" --part "$part" --phase "$phase" --shard "${SLURM_ARRAY_TASK_ID:-0}" \
    --gpu-tasks "${FINAL_TASKS:-0}" --gpu-round "${ROUND:-0}" ${LOCAL:+--local "$LOCAL"} \
    --threads "${SLURM_CPUS_PER_TASK:-32}" --mem-gb "$(( ${SLURM_MEM_PER_NODE:-131072} / 1024 ))"
[[ $PART != finalpost && ! ($PART == final && $phase == all) ]] || [[ ! -f $OUT/summary.json ]] || cat "$OUT/summary.json"  # not after a round's cover
