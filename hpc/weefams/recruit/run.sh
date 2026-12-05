#!/usr/bin/env bash
#SBATCH --job-name=weefams-recruit
#SBATCH --output=%x.%j.log
#SBATCH --time=30-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --export=ALL
# Stage B, the recruit round (docs/weefams-fullscale.md): one weefams.nf run whose profiles are every rung's tiled
# weefams and provisional weefams, one window each (--seg_w 100), searched against all the proteins (none excluded).
#   FROM=../ladder-dark PROTEINS=../subset/out/dark/proteins.faa SAMPLE=0.2 PER=500000 FRAC=0.4 sbatch run.sh
# FROM: a ladder directory (its rung_m*/), or an earlier recruit round's directory (a second round).
# PROTEINS: the ladder's input (its first rung's). SAMPLE: search this fraction of the proteins (name hash; empty:
# all). VOV: the tree's vertical overlap (0.5: weefams of different clusters overlap partly; R4 found it harmless).
# PER, CHUNKS, BATCHES, FRAC as the ladder's. Writes <FROM's name>_s<SAMPLE>/ here, weefams named wee_b_<node>
# (PREFIX). Resubmitting resumes.
source ../common.sh
: "${FROM:?set FROM to the ladder directory (or an earlier recruit round's)}"
: "${PROTEINS:?set PROTEINS to the ladder's protein FASTA}"
[[ -f ../weefams_0.15.sif ]] || { echo "no ../weefams_0.15.sif: run 00-container first" >&2; exit 1; }
here=$PWD repo=$(cd "$REPO" && pwd) sif=$(cd .. && pwd)/weefams_0.15.sif
from=$(realpath "$FROM")
proteins=$(realpath "$(dirname "$PROTEINS")")/$(basename "$PROTEINS")
dir=$here/$(basename "$from")_s${SAMPLE:-1}
mkdir -p "$dir/profiles"
# every rung's files share two names, which one task can't stage: link them as <rung>.tiled.hmm, <rung>.provisional.hmm
if compgen -G "$from/rung_m*/results/tile/weefams.tiled.hmm" >/dev/null; then rungs=("$from"/rung_m*)  # a ladder
else rungs=("$from"); fi  # a recruit round
for r in "${rungs[@]}"; do
    ln -sfn "$r/results/tile/weefams.tiled.hmm" "$dir/profiles/$(basename "$r").tiled.hmm"
    ln -sfn "$r/results/wcollect/weefams.provisional.hmm" "$dir/profiles/$(basename "$r").provisional.hmm"
done
profiles="$dir/profiles/*.hmm"
# kfpfam's index holds < 65,536 profiles a chunk: 50,000 a chunk unless CHUNKS is set
n=$(cat "$dir"/profiles/*.hmm | grep -c '^NAME' || true)
CHUNKS=${CHUNKS:-$(( n / 50000 + 1 ))}
echo "$n profiles in $CHUNKS chunks"
cd "$dir" && nextflow run "$repo/nextflow/weefams.nf" -c "$here/../site.config" -w work --outdir results -resume \
    --container "$sif" --proteins "$proteins" --profiles "$profiles" --seg_w 100 --vov "${VOV:-0.5}" --prefix "${PREFIX:-wee_b_}" \
    ${SAMPLE:+--sample "$SAMPLE"} --per "${PER:-5000000}" --chunks "$CHUNKS" --batches "${BATCHES:-200}" \
    --frac "${FRAC:-0.002}"
echo "recruit round done: $dir/results/tile/weefams.tiled.hmm"
