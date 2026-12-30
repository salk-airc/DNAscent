# DNAscent 5 pure-Rust container image (zero C htslib, zero C HDF5, zero CUDA toolkit).
#
#   docker build -t dnascent .
#   docker run --rm --gpus all -u "$(id -u):$(id -g)" -v "$PWD":/data dnascent detect -b alignment.bam -r reference.fasta -p pod5/ -o detect.bam --GPU 0 -t $(nproc)
#   apptainer build DNAscent.sif docker-daemon://dnascent:latest
FROM rust:1.99.1-bookworm AS build

COPY rust /src/rust
WORKDIR /src/rust
ARG DNASCENT_COMMIT=
RUN DNASCENT_COMMIT="${DNASCENT_COMMIT}" cargo build --release --locked

FROM ubuntu:24.04

ARG DNASCENT_VERSION=dev

LABEL org.opencontainers.image.title="DNAscent" \
      org.opencontainers.image.description="Software for detecting regions of BrdU and EdU incorporation in Oxford Nanopore reads." \
      org.opencontainers.image.source="https://github.com/salk-airc/DNAscent" \
      org.opencontainers.image.documentation="https://dnascent.readthedocs.io" \
      org.opencontainers.image.version="${DNASCENT_VERSION}"

# Vulkan loader and Mesa drivers for --GPU on AMD and Intel GPUs (NVIDIA uses host libcuda.so.1; macOS uses native Metal binary).
# procps gives Nextflow the ps it needs to measure tasks.
RUN apt-get update && apt-get install -y --no-install-recommends libvulkan1 mesa-vulkan-drivers libxext6 procps && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /etc/vulkan/icd.d && echo '{"file_format_version": "1.0.1", "ICD": {"library_path": "libGLX_nvidia.so.0", "api_version": "1.3"}}' > /etc/vulkan/icd.d/nvidia_icd.json

COPY --from=build /src/rust/target/release/DNAscent /app/DNAscent/bin/DNAscent
COPY pore_models /app/DNAscent/pore_models
COPY dnn_models/detect_model_BrdUEdU_DNAr10_4_1/model.safetensors /app/DNAscent/dnn_models/detect_model_BrdUEdU_DNAr10_4_1/model.safetensors
COPY dnn_models/v5_student_BrdUEdU_DNAr10_4_1/model.safetensors /app/DNAscent/dnn_models/v5_student_BrdUEdU_DNAr10_4_1/model.safetensors

ENV PATH=/app/DNAscent/bin:$PATH \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics

RUN printf '#!/bin/sh\ncommand -v "$1" >/dev/null 2>&1 && exec "$@"\nexec DNAscent "$@"\n' > /usr/local/bin/dnascent-entry \
    && chmod +x /usr/local/bin/dnascent-entry

WORKDIR /data
ENTRYPOINT ["dnascent-entry"]
