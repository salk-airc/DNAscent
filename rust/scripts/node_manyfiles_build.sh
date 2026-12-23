#!/bin/bash
#SBATCH -J dnascent-many-build -p gpu -c 24 --mem=48G -t 1:00:00 -o manybuild-%j.out
# shared.sif: the DNAscent binary from dnascent-src.tgz inside the rust.8 image, as in mgpu/node_mgpu_build.sh.
set -eu
P=$HOME/dnascent-port; B=$P/manyfiles; cd $B
W=$(mktemp -d /nvme/sdraeger-many-build.XXXXXX); trap 'rm -rf "$W"' EXIT
export APPTAINER_TMPDIR=$W APPTAINER_CACHEDIR=$W/cache
tar -xzf dnascent-src.tgz -C $W
sed "s|../mlcmp/rs8.sif|$P/mlcmp/rs8.sif|" $P/indexbench/rs10.def > $W/b.def
cd $W; apptainer build --fakeroot -F $B/shared.sif b.def > $W/build.log 2>&1 || { tail -40 $W/build.log; exit 1; }
sha256sum $B/dnascent-src.tgz $B/shared.sif
