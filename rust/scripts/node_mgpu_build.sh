#!/bin/bash
#SBATCH -J dnascent-mgpu-build -p gpu -w gpu-node4 -c 32 --mem=64G -t 1:00:00 -o mgpu-build-%j.out
# Builds ~/dnascent-port/mgpu/mgpu.sif for node_mgpu.sh: the DNAscent binary from dnascent-src.tgz (a checkout's rust/
# folder: Cargo.toml, Cargo.lock, build.rs, src) inside the released 4.2.1-rust.8 image, with the def file of the
# 4.2.1-rust.10 build (~/dnascent-port/indexbench/rs10.def).
# Command: cd ~/dnascent-port/mgpu && sbatch node_mgpu_build.sh
set -eu
P=$HOME/dnascent-port; B=$P/mgpu; cd $B
W=$(mktemp -d /nvme/sdraeger-mgpu-build.XXXXXX); trap 'rm -rf "$W"' EXIT
export APPTAINER_TMPDIR=$W APPTAINER_CACHEDIR=$W/cache
tar -xzf dnascent-src.tgz -C $W
sed "s|../mlcmp/rs8.sif|$P/mlcmp/rs8.sif|" $P/indexbench/rs10.def > $W/mgpu.def
cd $W
apptainer build --fakeroot -F $B/mgpu.sif mgpu.def > $W/build.log 2>&1 || { tail -40 $W/build.log; exit 1; }
sha256sum $B/dnascent-src.tgz $B/mgpu.sif
apptainer exec $B/mgpu.sif DNAscent detect 2>&1 | grep -- --GPU
