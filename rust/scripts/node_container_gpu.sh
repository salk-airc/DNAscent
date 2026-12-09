#!/bin/bash
# The Docker image (docker save, at ~/dnascent-port/container/dnascent-image.tar) run with Apptainer inside
# GPU allocation $1 (1 GPU, 32 CPUs). Builds DNAscent.sif, indexes the pod5 files in the container, runs detect --GPU 0
# on big.sam and the C++ 4.2.1 CPU detect as reference, then detect --GPU 0 on long.sam (big.sam's alignments repeated
# $2 times) with nvidia-smi sampled every second.
# Output in ~/dnascent-port/container: compare.json (compare_detect.py, container GPU vs C++ CPU, tol 1e-5),
# runs.tsv  run ms rc, long.util (nvidia-smi csv: timestamp, utilization.gpu, memory.used), stderr of each run.
J=$1; K=$2
P=$HOME/dnascent-port; B=$P/cppbundle; W=$P/container; cd $W
s() { srun --jobid=$J --overlap -n 1 -c 32 "$@"; }
# Apptainer unpacks image layers in node-local /tmp: the home filesystem rejects ':' in file names
s bash -c 'export APPTAINER_TMPDIR=$(mktemp -d /tmp/dnascent-apptainer.XXXXXX) APPTAINER_CACHEDIR=$APPTAINER_TMPDIR/cache
  apptainer build --force DNAscent.sif docker-archive://'$W'/dnascent-image.tar; rc=$?; rm -rf $APPTAINER_TMPDIR; exit $rc' > build.log 2>&1 || exit 1
printf 'run\tms\trc\n' > runs.tsv
t() { # name cmd...
  local n=$1; shift; local a=$(date +%s%N)
  "$@" > $W/$n.stdout 2> $W/$n.stderr; local rc=$?
  printf '%s\t%s\t%s\n' $n $(( ($(date +%s%N) - a) / 1000000 )) $rc >> $W/runs.tsv
}
t index s apptainer run DNAscent.sif index -f $P/pod5 -o $W/c.index
A="-r $P/ref.fa -i $W/c.index -t 32"
t gpu s apptainer run --nv DNAscent.sif detect -b $P/big.sam $A -o $W/gpu.detect --GPU 0
cd $B; t cpp_cpu s ./run.sh detect -b $P/big.sam $A -o $W/cpp_cpu.detect; cd $W  # the C++ loads pore_models from its cwd
python3 $P/compare_detect.py cpp_cpu.detect gpu.detect 1e-5 > compare.json
{ grep '^@' $P/big.sam; for i in $(seq $K); do grep -v '^@' $P/big.sam; done; } > long.sam
s bash -c "nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits -l 1 > long.util & U=\$!
  a=\$(date +%s%N); apptainer run --nv DNAscent.sif detect -b long.sam $A -o $W/long.detect --GPU 0 > long.stdout 2> long.stderr; rc=\$?
  printf 'long\t%s\t%s\n' \$(( (\$(date +%s%N) - a) / 1000000 )) \$rc >> runs.tsv; sleep 2; kill \$U"
rm -f long.sam
echo done > DONE
