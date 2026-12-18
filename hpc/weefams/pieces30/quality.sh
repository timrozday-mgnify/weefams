#!/usr/bin/env bash
#SBATCH --job-name=pieces30-quality
#SBATCH --output=%x.%j.log
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
# After a full run: a hash sample of its clusters against the release's Pfam domains, in HMM coordinates
# (explore/cluster_quality.py; docs/weefams-pieces-hpc.md, "The full30 rerun", step 7). Submit from pieces30/:
#   RELEASE=/path/release OUT=full30m PFAM=/path/pfam sbatch quality.sh
# PFAM: a directory with Pfam-A.clans.tsv.gz and Pfam-A.hmm.dat.gz (Pfam's FTP, current_release/). FRAC=0.001: the
# clusters sampled (every member of each). Writes $OUT/quality.txt.
set -euo pipefail
[[ -f quality.sh && -f ../weefams_0.16.sif ]] || { echo "submit from pieces30/, with ../weefams_0.16.sif" >&2; exit 1; }
: "${RELEASE:?set RELEASE}" "${OUT:?set OUT, the run directory}" "${PFAM:?set PFAM, a directory with Pfam-A.clans.tsv.gz and Pfam-A.hmm.dat.gz}"
[[ -f $OUT/final.parquet ]] || { echo "no $OUT/final.parquet: the run hasn't finished" >&2; exit 1; }
bin=$(command -v apptainer || command -v singularity)
release=$(realpath "$RELEASE") pfam=$(realpath "$PFAM") out=$(realpath "$OUT")
binds=()
for p in "$release" "$(realpath -s "$RELEASE")" "$pfam" "$out"; do
    t=/$(cut -d/ -f2 <<< "$p"); [[ " ${binds[*]-} " == *" $t "* ]] || binds+=(-B "$t")
done
"$bin" exec "${binds[@]}" ../weefams_0.16.sif python /opt/mgx/explore/cluster_quality.py --clusters "$out/final.parquet" \
    --release "$release" --clans "$pfam/Pfam-A.clans.tsv.gz" --dat "$pfam/Pfam-A.hmm.dat.gz" --frac "${FRAC:-0.001}" \
    --threads "${SLURM_CPUS_PER_TASK:-16}" | tee "$out/quality.txt"
