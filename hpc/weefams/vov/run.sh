#!/usr/bin/env bash
#SBATCH --job-name=weefams-vov
#SBATCH --output=%x.%j.log
#SBATCH --time=3-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --export=ALL
# A finished first rung again from VTREE at another vertical overlap (docs/weefams-review.md, R4): its Nextflow cache
# and work/ are reused, so the stages before VTREE are cached, and it publishes into its own results/.
#   RUNG=../ladder-pfam/rung_m25 PROTEINS=../subset/out/pfam/proteins.faa CLUSTERS=../subset/out/pfam/clusters.tsv \
#       PER=500000 FRAC=0.4 VOV=0.5 sbatch run.sh
# RUNG: a ladder's first rung (no exclusion); PROTEINS, CLUSTERS, PER, FRAC, CHUNKS, BATCHES, COVER as that ladder had
# them, and SIF the image it ran on (default weefams_0.13.sif; the rung's .nextflow.log names it): all must match for
# the cache. Writes vov<VOV>/ here: results/ (wcollect/, chain/), trace.tsv.
# ponytail: the repository's phase4/ is mounted over the image's (0.13 has no --vov, and the old CHAIN); drop at 0.14
source ../common.sh
: "${RUNG:?set RUNG to the finished rung (its .nextflow/ and work/)}"
: "${PROTEINS:?}" "${CLUSTERS:?}" "${VOV:?set VOV, e.g. 0.5}"
rung=$(realpath "$RUNG") repo=$(cd "$REPO" && pwd) sif=$(cd .. && pwd)/${SIF:-weefams_0.13.sif}
[[ -f $sif ]] || { echo "no $sif" >&2; exit 1; }
m=$(basename "$rung"); m=${m#rung_m}
proteins=$(realpath "$(dirname "$PROTEINS")")/$(basename "$PROTEINS")  # as the ladder passed it
clusters=$(realpath "$CLUSTERS")  # before the cd below: relative paths are this directory's
dir=$PWD/vov$VOV
mkdir -p "$dir"
[[ -d $dir/.nextflow ]] || cp -r "$rung/.nextflow" "$dir/"  # the rung's run history and cache
# its last successful session, by id: a bare -resume takes the last session here, which may be a failed attempt
sid=$(awk -F'\t' '$4 == "OK" { s = $6 } END { print s }' "$rung/.nextflow/history")
[[ -n $sid ]] || { echo "no successful run in $rung/.nextflow/history" >&2; exit 1; }
echo "singularity.runOptions = '-B $repo/phase4:/opt/mgx/phase4'" > "$dir/bind.config"
cd "$dir" && nextflow run "$repo/nextflow/weefams.nf" -c "$PWD/../../site.config" -c bind.config -w "$rung/work" \
    --outdir results -resume "$sid" --container "$sif" --proteins "$proteins" --clusters "$clusters" \
    --min_members "$m" --prefix "wee_m${m}_" --cover "${COVER:-0.5}" --per "${PER:-5000000}" --chunks "${CHUNKS:-10}" \
    --batches "${BATCHES:-200}" --frac "${FRAC:-0.002}" --vov "$VOV"
