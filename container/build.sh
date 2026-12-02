#!/usr/bin/env bash
# Build the pipeline image and export it for an HPC without Docker.
#   container/build.sh            # x86_64 image + tarball for Singularity/Apptainer
#   container/build.sh arm64      # Apple-silicon image for local tests (-profile docker_arm64)
# On the HPC:  apptainer build weefams_0.11.sif docker-archive://weefams_0.11_amd64.tar
#              nextflow run nextflow/main.nf -profile slurm,apptainer --container $PWD/weefams_0.11.sif ...
set -euo pipefail
cd "$(dirname "$0")/.."
arch=${1:-amd64}
kfpfam=${KFPFAM_SRC:-$HOME/Documents/kfpfam/filter}
tag=$([ "$arch" = amd64 ] && echo 0.11 || echo "0.11-$arch")
uv export --frozen --no-hashes --no-dev --no-emit-project > container/requirements.txt
docker buildx build -f container/Dockerfile --build-context kfpfam="$kfpfam" \
    --platform "linux/$arch" -t "weefams:$tag" --load .
if [ "$arch" = amd64 ]; then
    mkdir -p data/container
    docker save "weefams:$tag" -o "data/container/weefams_${tag}_amd64.tar"
    ls -lh "data/container/weefams_${tag}_amd64.tar"
fi
