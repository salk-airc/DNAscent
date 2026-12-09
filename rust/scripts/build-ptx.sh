#!/bin/sh
# Compile src/kernels.cu to src/kernels.ptx (committed, so builds need no CUDA). PTX for compute_52 is JIT-compiled by the
# driver for any newer GPU. Uses nvcc 11.0 from the rsbuild container.
set -e
cd "$(dirname "$0")/.."
docker exec -w "$PWD" rsbuild /usr/local/cuda-11.0/bin/nvcc -ptx -arch=compute_52 -o src/kernels.ptx src/kernels.cu
