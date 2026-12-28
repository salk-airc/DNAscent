# DNAscent container image, built from this checkout with the Rust implementation in rust/.
#
# The image holds no CUDA libraries: for --GPU the host needs only an NVIDIA driver, which
# `docker run --gpus all` and `apptainer run --nv` bring into the container.
#
#   docker build -t dnascent .
#   docker run --rm --gpus all -u "$(id -u):$(id -g)" -v "$PWD":/data dnascent detect -b alignment.bam -r reference.fasta -i index.dnascent -o detect.bam --GPU 0
#   apptainer build DNAscent.sif docker-daemon://dnascent:latest
#
# DNAscent is software for detecting regions of BrdU and EdU incorporation in Oxford Nanopore reads.
#   Documentation: https://dnascent.readthedocs.io
FROM rust:1.99.1-bookworm AS build

# HDF5 1.8.14 linked into the binary, as in the C++ build, so fast5 input needs no system HDF5.
# Its config.guess predates aarch64, so configure gets the base image's.
ARG HDF5_URL=https://support.hdfgroup.org/ftp/HDF5/releases/hdf5-1.8/hdf5-1.8.14/src/hdf5-1.8.14.tar.gz
ARG HDF5_SHA256=1dbefeeef7f591897c632b2b090db96bb8d35ad035beaa36bc39cb2bc67e0639
RUN mkdir -p /src/hdf5 && cd /src/hdf5 \
    && curl -fsSL -o hdf5.tar.gz "$HDF5_URL" \
    && echo "$HDF5_SHA256  hdf5.tar.gz" | sha256sum -c - \
    && tar -xzf hdf5.tar.gz --strip-components=1 \
    && cp /usr/share/misc/config.guess /usr/share/misc/config.sub bin/ \
    && ./configure --prefix=/opt/hdf5 --enable-threadsafe --disable-shared --with-pic \
    && make -j"$(nproc)" && make install

# VBZ compression plugin for compressed fast5 files, for the architecture being built (x86_64 or aarch64)
RUN mkdir -p /opt/vbz && cd /opt/vbz && arch="$(uname -m)" \
    && case "$arch" in \
         x86_64) sum=3d55d28cbc15e11c80b338a7ac18d9b84adb22de0c6a2dcc5e7007bdb62a6404 ;; \
         aarch64) sum=3bffcff6baf0f53d754e3326231db5fd675a16b61e432f6dc6853635c9593968 ;; \
         *) echo "no VBZ plugin for $arch" >&2; exit 1 ;; \
       esac \
    && curl -fsSL -o vbz.tar.gz "https://github.com/nanoporetech/vbz_compression/releases/download/v1.0.1/ont-vbz-hdf-plugin-1.0.1-Linux-$arch.tar.gz" \
    && echo "$sum  vbz.tar.gz" | sha256sum -c - \
    && tar -xzf vbz.tar.gz --strip-components=1 && rm vbz.tar.gz

# rust-htslib generates its bindings with bindgen, which needs libclang
RUN apt-get update && apt-get install -y --no-install-recommends libclang-dev && rm -rf /var/lib/apt/lists/*

COPY rust /src/rust
WORKDIR /src/rust
ARG DNASCENT_COMMIT=
RUN DNASCENT_HDF5_STATIC=/opt/hdf5/lib DNASCENT_COMMIT="${DNASCENT_COMMIT}" cargo build --release --locked

# Ubuntu 26.04 for its Mesa 26.2: older Mesa cannot drive the Venus GPU that Podman's libkrun VM gives containers on a Mac
FROM ubuntu:26.04

# The release tag, passed in by CI
ARG DNASCENT_VERSION=dev

LABEL org.opencontainers.image.title="DNAscent" \
      org.opencontainers.image.description="Software for detecting regions of BrdU and EdU incorporation in Oxford Nanopore reads." \
      org.opencontainers.image.source="https://github.com/salk-airc/DNAscent" \
      org.opencontainers.image.documentation="https://dnascent.readthedocs.io" \
      org.opencontainers.image.version="${DNASCENT_VERSION}"

# Vulkan loader and Mesa drivers for --GPU on AMD, Intel and (through Venus) Apple GPUs. NVIDIA GPUs use CUDA from the host driver; the ICD
# manifest and libXext let Vulkan reach them too when the host driver's libGLX_nvidia is mounted (apptainer --nv).
# procps gives Nextflow the ps it needs to measure tasks.
RUN apt-get update && apt-get install -y --no-install-recommends libvulkan1 mesa-vulkan-drivers libxext6 procps && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /etc/vulkan/icd.d && echo '{"file_format_version": "1.0.1", "ICD": {"library_path": "libGLX_nvidia.so.0", "api_version": "1.3"}}' > /etc/vulkan/icd.d/nvidia_icd.json

# DNAscent finds pore_models/ and dnn_models/ by walking up from its own path
COPY --from=build /src/rust/target/release/DNAscent /app/DNAscent/bin/DNAscent
COPY pore_models /app/DNAscent/pore_models
COPY dnn_models /app/DNAscent/dnn_models
COPY --from=build /opt/vbz/usr/local/hdf5/lib/plugin /app/vbz

ENV PATH=/app/DNAscent/bin:$PATH \
    HDF5_PLUGIN_PATH=/app/vbz \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics

# `docker run <image> detect ...` runs DNAscent; a command on the PATH (the bash that Nextflow on AWS Batch
# passes) runs as given
RUN printf '#!/bin/sh\ncommand -v "$1" >/dev/null 2>&1 && exec "$@"\nexec DNAscent "$@"\n' > /usr/local/bin/dnascent-entry \
    && chmod +x /usr/local/bin/dnascent-entry

WORKDIR /data
ENTRYPOINT ["dnascent-entry"]
