#!/bin/sh
# Compile src/kernels.cu to src/kernels.ptx (committed, so builds need no CUDA). PTX for compute_52 is JIT-compiled by the
# driver for any newer GPU. Uses nvcc 11.0 from the rsbuild container. Without Docker, the same compiler runs from Apptainer:
#   apptainer pull cuda11.sif docker://nvidia/cuda:11.0.3-devel-ubuntu20.04
#   apptainer exec cuda11.sif /usr/local/cuda/bin/nvcc -ptx -arch=compute_52 -o src/kernels.ptx src/kernels.cu
set -e
cd "$(dirname "$0")/.."
docker exec -w "$PWD" rsbuild /usr/local/cuda-11.0/bin/nvcc -ptx -arch=compute_52 -o src/kernels.ptx src/kernels.cu
