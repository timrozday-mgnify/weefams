#!/usr/bin/env bash
#SBATCH --job-name=weefams-gpuclust
#SBATCH --output=%x.%j.log
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
# explore/gpuclust.py on one GPU (docs/weefams-pieces-hpc.md, "A clusterer of our own for the GPU"): its self-test,
# then the pfam-sample benchmark that the laptop ran in numpy, at 50% and at 30%, then IN if set. Each run prints
# the device, the cluster count (compare with the laptop's, in the doc) and wall seconds per stage.
# Once, before the first submission (from this directory):
#   apptainer pull ../cupy.sif docker://cupy/cupy:v13.6.0
#   mkdir -p ../inputs/gpuclust && copy pieces.faa and cons0.faa there from the laptop's data/review/gpuclust/
# Then: sbatch run.sh   (a particular GPU: sbatch --gres=gpu:a100:1 run.sh, as the site names them)
# Your own input: IN=/path/x.faa[.gz] ARGS="--id 0.3 ..." sbatch run.sh (default ARGS: the 30% settings), e.g. a
# pieces30 shard's FASTA, to find the device memory's ceiling.
set -euo pipefail
[[ -f run.sh && -f ../site.config ]] || { echo "submit from the run's directory: cd gpuclust && sbatch run.sh" >&2; exit 1; }
REPO=$(realpath ../../../weefams)
sif=../cupy.sif in=../inputs/gpuclust
[[ -f $sif ]] || { echo "no $sif: apptainer pull $sif docker://cupy/cupy:v13.6.0" >&2; exit 1; }
[[ -f $in/pieces.faa && -f $in/cons0.faa ]] || { echo "no $in/{pieces,cons0}.faa: copy them from the laptop" >&2; exit 1; }
bin=$(command -v apptainer || command -v singularity)
binds=()
for p in "$REPO" "$(realpath ..)" ${IN:+"$(realpath "$IN")"}; do
    t=/$(cut -d/ -f2 <<< "$p"); [[ " ${binds[*]-} " == *" $t "* ]] || binds+=(-B "$t")
done
py() { "$bin" exec --nv "${binds[@]}" "$sif" python3 "$REPO/explore/gpuclust.py" "$@"; }
R30="--id 0.3 --alph 13 -k 7 -m 50 --adj 3 --rounds 2 --band 8 --gmin 50"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
py
py "$in/pieces.faa" out50.tsv --id 0.5 -k 6 -m 40 --adj 3 --rounds 2
py "$in/cons0.faa" out30.tsv $R30
[[ -z ${IN:-} ]] || py "$(realpath "$IN")" own.tsv ${ARGS:-$R30}
