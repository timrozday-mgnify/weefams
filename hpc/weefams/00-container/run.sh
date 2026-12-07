#!/usr/bin/env bash
#SBATCH --job-name=weefams-container
#SBATCH --output=%x.%j.log
#SBATCH --time=2:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --export=ALL
# The image from container/build.sh (x86_64 Docker archive), copied to weefams/, as a .sif.
set -euo pipefail
[[ -f run.sh && -f ../site.config ]] || { echo "submit from the run's directory: cd 00-container && sbatch run.sh" >&2; exit 1; }
tar=../weefams_0.16_amd64.tar
[[ -f $tar ]] || { echo "copy data/container/weefams_0.16_amd64.tar to weefams/ first" >&2; exit 1; }
bin=$(command -v apptainer || command -v singularity)
"$bin" build --force ../weefams_0.16.sif "docker-archive://$tar"
# smoke test: the stages import, kfpfam's filter runs, weefams' self-check passes
"$bin" exec ../weefams_0.16.sif python /opt/mgx/phase4/weefams.py
"$bin" exec ../weefams_0.16.sif python -c "import sys; sys.path[:0] = ['/opt/mgx/phase4']; import stages; print('stages ok')"
"$bin" exec ../weefams_0.16.sif sh -c 'test -x "$KFPFAM_FILTER" && echo "filter ok"'
"$bin" exec ../weefams_0.16.sif python -c "import duckdb; print('duckdb ok')"
"$bin" exec ../weefams_0.16.sif python /opt/mgx/explore/propose.py --selftest
"$bin" exec ../weefams_0.16.sif sh -c 'mmseqs version && python /opt/mgx/phase4/pieces.py --selftest'
