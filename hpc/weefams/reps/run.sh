#!/usr/bin/env bash
#SBATCH --job-name=weefams-reps
#SBATCH --output=%x.%j.log
#SBATCH --time=2-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --export=ALL
# The proteins pieces30 cut into pieces, whole, as SHARDS gzip FASTA files: the weefams ladder's PROTEINS for a
# pieces30 CLUSTERS (phase4/pieces.py chop --whole: the 30% table's members with DuckDB hash(id) < FRAC, as chop's).
#   RELEASE=/path/release CLUSTERS=/path/clusters_30.tsv FRAC=0.015625 OUT=f0.015625 sbatch run.sh   # a pieces30 trial's
#   RELEASE=/path/release CLUSTERS=/path/clusters_30.tsv SHARDS=64 OUT=full sbatch run.sh             # full scale
# FRAC must be the pieces30 run's. Output: $OUT/fasta/proteins_<k>.fa.gz (one ladder SHARD_PART task each), so
# PROTEINS="$PWD/$OUT/fasta/proteins_*.fa.gz". Settings: FRAC=1, SHARDS=8, OUT=out. One DuckDB pass over the release, as
# pieces30's chop (4 h at 1/64; 256G for the full release); it spills to $OUT/duckdb_tmp.
set -euo pipefail
[[ -f run.sh && -f ../site.config ]] || { echo "submit from the run's directory: cd reps && sbatch run.sh" >&2; exit 1; }
: "${RELEASE:?set RELEASE to the release directory}"
: "${CLUSTERS:?set CLUSTERS to the 30% cluster table of the MGnify90 representatives, as pieces30 used}"
sif=../weefams_0.16.sif
[[ -f $sif ]] || { echo "no $sif: run 00-container first" >&2; exit 1; }
out=${OUT:-out}
mkdir -p "$out"
bin=$(command -v apptainer || command -v singularity)
# as subset/run.sh: paths as given (/nfs/production may resolve to /gpfs/production, which the container may not have),
# and the top directory of each input bound, as given and as resolved
release=$(realpath -s "$RELEASE") clusters=$(realpath -s "$CLUSTERS")
binds=()
for p in "$release" "$clusters" "$(realpath "$RELEASE")" "$(realpath "$CLUSTERS")"; do
    t=/$(cut -d/ -f2 <<< "$p"); [[ " ${binds[*]-} " == *" $t "* ]] || binds+=(-B "$t")
done
"$bin" exec "${binds[@]}" "$sif" python /opt/mgx/phase4/pieces.py chop --whole --release "$release" \
    --clusters "$clusters" --dir "$out" --frac "${FRAC:-1}" --shards "${SHARDS:-8}" \
    --threads "${SLURM_CPUS_PER_TASK:-32}" --mem-gb 192
echo "proteins per file (cumulative): $(cat "$out/shards.json")"
ls -l "$out"/fasta/
