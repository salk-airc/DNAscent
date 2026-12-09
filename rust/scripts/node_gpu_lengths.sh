#!/bin/bash
# GPU use over a long detect in which nearly every alignment has a new length, inside GPU allocation $1 (1 GPU, 32 CPUs).
# Builds DNAscent.sif from DNAscent.def on salk-airc/DNAscent master, indexes the pod5 files in the container, writes
# big.sam's alignments $2 times with vary_lengths.py into node-local scratch, and runs detect --GPU 0 on them while
# nvidia-smi samples the job's GPU every second. Detect output stays in that scratch and is deleted after counting reads.
# Output in ~/dnascent-port/lengths: commit, build.log, runs.tsv  run ms rc alignments reads, util.csv (timestamp, utilization.gpu,
# memory.used), detect.stderr.
J=$1; K=$2
P=$HOME/dnascent-port; W=$P/lengths; mkdir -p $W; cd $W
s() { srun --jobid=$J --overlap -n 1 -c 32 "$@"; }
[ -d repo ] || git clone -q --depth 1 https://github.com/salk-airc/DNAscent.git repo
git -C repo pull -q && git -C repo rev-parse HEAD > commit
[ -f DNAscent.sif ] || (cd repo && s bash -c 'export APPTAINER_TMPDIR=$(mktemp -d /tmp/dnascent-apptainer.XXXXXX) APPTAINER_CACHEDIR=$APPTAINER_TMPDIR/cache
  apptainer build '$W'/DNAscent.sif DNAscent.def; rc=$?; rm -rf $APPTAINER_TMPDIR; exit $rc') > build.log 2>&1 || exit 1
[ -f c.index ] || s apptainer run DNAscent.sif index -f $P/pod5 -o $W/c.index > /dev/null 2>&1 || exit 1
[ -f runs.tsv ] || printf 'run\tms\trc\talignments\treads\n' > runs.tsv
s bash -c "S=\$(mktemp -d /tmp/dnascent-lengths.XXXXXX); trap 'rm -rf \$S' EXIT
  python3 $P/vary_lengths.py $P/big.sam $K > \$S/varied.sam || exit 1
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits -l 1 > util_k$K.csv & U=\$!
  a=\$(date +%s%N); apptainer run --nv DNAscent.sif detect -b \$S/varied.sam -r $P/ref.fa -i c.index -t 32 -o \$S/out.detect --GPU 0 \
    > /dev/null 2> detect_k$K.stderr; rc=\$?
  b=\$(date +%s%N); sleep 2; kill \$U
  printf 'k$K\t%s\t%s\t%s\t%s\n' \$(( (b - a) / 1000000 )) \$rc \$(grep -vc '^@' \$S/varied.sam) \$(grep -c '^>' \$S/out.detect) >> runs.tsv"
echo done > DONE_k$K
