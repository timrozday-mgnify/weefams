# Sourced by each <run>/run.sh, which must be submitted from its own directory:
#   cd <runs>/weefams/<run> && sbatch run.sh
set -euo pipefail
REPO=../../../weefams  # <runs>/../weefams: only nextflow/ is used, the code is in the image
[[ -f run.sh && -f ../site.config ]] || { echo "submit from the run's directory: cd <run> && sbatch run.sh" >&2; exit 1; }
[[ -f $REPO/nextflow/weefams.nf ]] || { echo "no repository at $REPO" >&2; exit 1; }
command -v nextflow >/dev/null || { echo "nextflow not on PATH" >&2; exit 1; }
export NXF_OPTS='-Xms1g -Xmx4g'

# wee [nextflow options]: the weefam workflow, results/ and work/ in this directory
wee() {
    [[ -f ../weefams_0.10.sif ]] || { echo "no ../weefams_0.10.sif: run 00-container first" >&2; exit 1; }
    nextflow run "$REPO/nextflow/weefams.nf" -c ../site.config -w work --outdir results -resume \
        --container "$(cd .. && pwd)/weefams_0.10.sif" "$@"  # absolute: tasks run in work/
}
