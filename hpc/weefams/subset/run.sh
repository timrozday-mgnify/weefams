#!/usr/bin/env bash
#SBATCH --job-name=weefams-subset
#SBATCH --output=%x.%j.log
#SBATCH --time=3-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --export=ALL
# Development subsets (phase4/subset.py): whole 30% groups, `pfam` (groups whose main Pfam family is one of FAMILIES
# families drawn at random, each the main family of >= MIN_GROUPS groups: high sharing) and `dark` (no member with a
# Pfam hit), each drawn at random to about TARGET proteins.
#   RELEASE=/path/release CLUSTERS=/path/clusters_30.tsv sbatch run.sh
# RELEASE: the MGnify Proteins release directory (mgy_proteins_pfam.parquet, mgy_protein_sequences.parquet).
# Settings: FAMILIES=200 MIN_GROUPS=50 TARGET=5000000 MIN_SIZE=1 SEED=1 OUT=out. One DuckDB job over the whole
# cluster table and Pfam table: it spills to $OUT/duckdb_tmp (up to some hundreds of GB on a full release).
# Then, per subset, a ladder of its own (no SAMPLE):
#   mkdir ../ladder-pfam && cp ../ladder/run.sh ../ladder-pfam/ && cd ../ladder-pfam
#   PROTEINS=../subset/out/pfam/proteins.faa CLUSTERS=../subset/out/pfam/clusters.tsv PER=500000 FRAC=0.4 \
#       LADDER="25 10 5" sbatch run.sh
# (PER 500,000: a 5 M-protein subset in ten shards, so SEARCH runs as 10 x CHUNKS tasks; FRAC 0.4: a tree sample of about
# 2 M proteins, as at full scale)
set -euo pipefail
[[ -f run.sh && -f ../site.config ]] || { echo "submit from the run's directory: cd subset && sbatch run.sh" >&2; exit 1; }
: "${RELEASE:?set RELEASE to the release directory}"
: "${CLUSTERS:?set CLUSTERS to the 30% cluster table (representative, member)}"
sif=../weefams_0.14.sif
[[ -f $sif ]] || { echo "no $sif: run 00-container first" >&2; exit 1; }
bin=$(command -v apptainer || command -v singularity)
# Paths as given (absolute, symlinks kept: /nfs/production may resolve to /gpfs/production, which the container
# may not have). The container sees only $HOME, $PWD and /tmp unless bound: bind the top directory of each input, as
# given and as resolved, so symlinks within it resolve too.
release=$(realpath -s "$RELEASE") clusters=$(realpath -s "$CLUSTERS")
binds=()
for p in "$release" "$clusters" "$(realpath "$RELEASE")" "$(realpath "$CLUSTERS")"; do
    t=/$(cut -d/ -f2 <<< "$p"); [[ " ${binds[*]-} " == *" $t "* ]] || binds+=(-B "$t")
done
"$bin" exec "${binds[@]}" "$sif" python /opt/mgx/phase4/subset.py --release "$release" --clusters "$clusters" \
    --out "${OUT:-out}" --families "${FAMILIES:-200}" --min-groups "${MIN_GROUPS:-50}" --target "${TARGET:-5000000}" \
    --min-size "${MIN_SIZE:-1}" --seed "${SEED:-1}" --threads "${SLURM_CPUS_PER_TASK:-32}" --memory 192GB
rm -rf "${OUT:-out}/duckdb_tmp"
cat "${OUT:-out}/summary.json"
