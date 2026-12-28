#!/bin/sh
# Compile src/kernels.cu to src/kernels.ptx (committed, so builds need no CUDA). PTX for compute_52 is JIT-compiled by the
# driver for any newer GPU. Uses local nvcc when available, otherwise falls back to the rsbuild container.
set -e
cd "$(dirname "$0")/.."
if command -v nvcc >/dev/null 2>&1; then
    nvcc -ptx -arch=compute_52 -o src/kernels.ptx src/kernels.cu
elif [ -x /usr/local/cuda/bin/nvcc ]; then
    /usr/local/cuda/bin/nvcc -ptx -arch=compute_52 -o src/kernels.ptx src/kernels.cu
else
    docker exec -w "$PWD" rsbuild /usr/local/cuda-11.0/bin/nvcc -ptx -arch=compute_52 -o src/kernels.ptx src/kernels.cu
fi
