#!/bin/bash
# Where the GPU thread's time goes in detect --GPU, for several CPU thread counts, inside GPU allocation $1 (1 GPU, 60 CPUs).
# Builds prof.sif from DNAscent.def on ~/dnascent-port/lengths/repo with src/gpu.rs replaced by ~/dnascent-port/gpu_prof.rs
# (per-batch timing on stderr when DNASCENT_GPU_PROFILE is set), writes big.sam's alignments $2 times with vary_lengths.py
# into node-local scratch, and runs detect --GPU 0 with -t for each of the remaining arguments, sampling nvidia-smi every second.
# Output in ~/dnascent-port/sweep: runs.tsv  threads ms rc reads, util_t<T>.csv, prof_t<T>.tsv (gpuprof lines:
# rows queued wait pack upload compute download unpack, times in us).
J=$1; K=$2; shift 2
P=$HOME/dnascent-port; L=$P/lengths; W=$P/sweep; mkdir -p $W; cd $W
s() { srun --jobid=$J --overlap -n 1 -c 60 "$@"; }
if [ ! -f prof.sif ]; then
  rm -rf src && cp -r $L/repo src && cp $P/gpu_prof.rs src/rust/src/gpu.rs
  (cd src && s bash -c 'export APPTAINER_TMPDIR=$(mktemp -d /tmp/dnascent-apptainer.XXXXXX) APPTAINER_CACHEDIR=$APPTAINER_TMPDIR/cache
    apptainer build '$W'/prof.sif DNAscent.def; rc=$?; rm -rf $APPTAINER_TMPDIR; exit $rc') > build.log 2>&1 || exit 1
  rm -rf src
fi
[ -f runs.tsv ] || printf 'threads\tms\trc\treads\n' > runs.tsv
s bash -c "S=\$(mktemp -d /tmp/dnascent-sweep.XXXXXX); trap 'rm -rf \$S' EXIT
  python3 $P/vary_lengths.py $P/big.sam $K > \$S/varied.sam || exit 1
  for T in $*; do
    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits -l 1 > util_t\$T.csv & U=\$!
    a=\$(date +%s%N); DNASCENT_GPU_PROFILE=1 apptainer run --nv prof.sif detect -b \$S/varied.sam -r $P/ref.fa -i $L/c.index \
      -t \$T -o \$S/out.detect --GPU 0 > /dev/null 2> \$S/err; rc=\$?; b=\$(date +%s%N); sleep 2; kill \$U
    grep '^gpuprof' \$S/err | cut -f2- > prof_t\$T.tsv; grep -v '^gpuprof' \$S/err | tail -5 > stderr_t\$T.txt
    printf '%s\t%s\t%s\t%s\n' \$T \$(( (b - a) / 1000000 )) \$rc \$(grep -c '^>' \$S/out.detect) >> runs.tsv; rm -f \$S/out.detect
  done"
echo done > DONE
