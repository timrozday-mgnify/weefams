# Segment-tree pipeline image: segjoin and gpuhost (Rust cdylibs), kfpfam's filter and shardfa (Rust binaries), Python stages.
# Build from the repository root, with kfpfam's filter crate as a named context:
#   docker buildx build -f container/Dockerfile --build-context kfpfam=$HOME/Documents/kfpfam/filter \
#       --platform linux/amd64 -t weefams:0.16 --load .
# kfpfam's filter picks AVX-512 (VBMI), AVX2 or SSE4.1 (x86_64) or NEON (aarch64) at run time, so one build per arch.
# It needs kfpfam's spaced seeds, every diagonal and the tight bound of a band of 15 (9e7bc16 or later), and for
# SEARCH's Viterbi call FILTER_VITERBI_CAL and the SIMD Viterbi (eff54e4 or later, branch filter-span).

# Rust 1.89 or later: kfpfam's filter enables AVX-512 target features, stable from 1.89
FROM rust:1.91-slim-bookworm AS rust
WORKDIR /src/segjoin
COPY segjoin/Cargo.toml segjoin/Cargo.lock ./
COPY segjoin/src ./src
RUN cargo build --release --locked
WORKDIR /src/gpuhost
COPY gpuhost/Cargo.toml gpuhost/Cargo.lock ./
COPY gpuhost/src ./src
RUN cargo build --release --locked
WORKDIR /src/shardfa
COPY shardfa/Cargo.toml shardfa/Cargo.lock ./
COPY shardfa/src ./src
RUN cargo build --release --locked
WORKDIR /src/kfpfam
COPY --from=kfpfam Cargo.toml Cargo.lock ./
COPY --from=kfpfam src ./src
RUN cargo build --release --locked

FROM python:3.12-slim-bookworm
# procps: Nextflow reads task metrics with ps
RUN apt-get update && apt-get install -y --no-install-recommends procps && rm -rf /var/lib/apt/lists/*
COPY container/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt
# CuPy for explore/gpuclust.py (pieces.py --rung30 gpuclust) on x86 GPU nodes: the CUDA runtime and NVRTC as wheels,
# no toolkit; needs the host driver (apptainer exec --nv), and without a GPU gpuclust falls back to numpy
RUN if [ "$(uname -m)" = x86_64 ]; then pip install --no-cache-dir "cupy-cuda12x==14.2.0" \
        "cuda-toolkit[cudart,nvrtc]==12.*"; fi
COPY phase4/*.py /opt/mgx/phase4/
COPY explore/propose*.py explore/gpuclust.py explore/cluster_quality.py /opt/mgx/explore/
COPY segjoin/segjoin.py /opt/mgx/segjoin/
COPY --from=rust /src/segjoin/target/release/libsegjoin.so /opt/mgx/segjoin/target/release/
COPY --from=rust /src/gpuhost/target/release/libgpuhost.so /opt/mgx/gpuhost/target/release/
COPY --from=rust /src/kfpfam/target/release/filter /usr/local/bin/kfpfam-filter
COPY --from=rust /src/shardfa/target/release/shardfa /usr/local/bin/shardfa
# MMseqs2 for the piece clustering (phase4/pieces.py): the release's static build with 64-bit sequence ids, since the
# full run's 6.3e9 pieces pass the default build's 4.3e9
ARG MMSEQS=20-ae60e
ADD https://github.com/soedinglab/MMseqs2/releases/download/${MMSEQS}/mmseqs-linux-avx2-64bit.tar.gz /tmp/mmseqs.tgz
RUN tar xzf /tmp/mmseqs.tgz -C /opt && ln -s /opt/mmseqs/bin/mmseqs /usr/local/bin/mmseqs && rm /tmp/mmseqs.tgz
ENV KFPFAM_FILTER=/usr/local/bin/kfpfam-filter \
    SHARDFA=/usr/local/bin/shardfa \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
# smoke test: libraries load, filter runs
RUN python -c "import sys; sys.path[:0] = ['/opt/mgx/phase4', '/opt/mgx/segjoin']; import stages, segjoin; print('ok')" \
    && python /opt/mgx/explore/propose.py --selftest \
    && test -x /usr/local/bin/kfpfam-filter && test -x /usr/local/bin/shardfa \
    && mmseqs version && python /opt/mgx/phase4/pieces.py --selftest && python /opt/mgx/explore/gpuclust.py
