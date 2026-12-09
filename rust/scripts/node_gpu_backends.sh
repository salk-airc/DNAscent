#!/bin/bash
# CUDA and wgpu (Vulkan) backends of detect --GPU on the same NVIDIA GPU, inside GPU allocation $1 (1 GPU, 48 CPUs).
# Expects ~/dnascent-port/backends/src: a checkout with DNAscent.def. Builds DNAscent.sif from it, then:
#   big.sam (27 reads x 25) with DNASCENT_GPU_BACKEND=cuda and =wgpu, compared with the C++ 4.2.1 CPU run (tol 1e-5);
#   big.sam's alignments written $2 times with vary_lengths.py, with each backend at -t 48, nvidia-smi sampled every second.
# Output in ~/dnascent-port/backends: runs.tsv  run backend ms rc reads, compare_<backend>.json, util_<backend>.csv,
# <run>_<backend>.stderr
J=$1; K=$2
P=$HOME/dnascent-port; B=$P/cppbundle; W=$P/backends; cd $W
s() { srun --jobid=$J --overlap -n 1 -c 48 "$@"; }
(cd src && s bash -c 'export APPTAINER_TMPDIR=$(mktemp -d /tmp/dnascent-apptainer.XXXXXX) APPTAINER_CACHEDIR=$APPTAINER_TMPDIR/cache
  apptainer build --force '$W'/DNAscent.sif DNAscent.def; rc=$?; rm -rf $APPTAINER_TMPDIR; exit $rc') > build.log 2>&1 || exit 1
printf 'run\tbackend\tms\trc\treads\n' > runs.tsv
I=$P/lengths/c.index; A="-r $P/ref.fa -i $I"
[ -f cpp_cpu.detect ] || (cd $B && s ./run.sh detect -b $P/big.sam $A -t 48 -o $W/cpp_cpu.detect > /dev/null 2>&1)
s bash -c "S=\$(mktemp -d /tmp/dnascent-backends.XXXXXX); trap 'rm -rf \$S' EXIT
  python3 $P/vary_lengths.py $P/big.sam $K > \$S/varied.sam || exit 1
  for be in cuda wgpu; do
    a=\$(date +%s%N); DNASCENT_GPU_BACKEND=\$be apptainer run --nv DNAscent.sif detect -b $P/big.sam $A -t 48 -o $W/big_\$be.detect --GPU 0 \
      > /dev/null 2> big_\$be.stderr; rc=\$?
    printf 'big\t%s\t%s\t%s\t%s\n' \$be \$(( (\$(date +%s%N) - a) / 1000000 )) \$rc \$(grep -c '^>' big_\$be.detect) >> runs.tsv
    python3 $P/compare_detect.py cpp_cpu.detect big_\$be.detect 1e-5 > compare_\$be.json
    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits -l 1 > util_\$be.csv & U=\$!
    a=\$(date +%s%N); DNASCENT_GPU_BACKEND=\$be apptainer run --nv DNAscent.sif detect -b \$S/varied.sam $A -t 48 -o \$S/out.detect --GPU 0 \
      > /dev/null 2> varied_\$be.stderr; rc=\$?; b=\$(date +%s%N); sleep 2; kill \$U
    printf 'varied\t%s\t%s\t%s\t%s\n' \$be \$(( (b - a) / 1000000 )) \$rc \$(grep -c '^>' \$S/out.detect) >> runs.tsv; rm -f \$S/out.detect
  done"
rm -f big_*.detect
echo done > DONE
