#!/bin/bash
#SBATCH -J dnascent-prof10 -p gpu -w gpu-node4 -c 48 --mem=64G --gres=gpu:a40:1 -t 1:00:00 -o prof10-%j.out
# Question: where does detect's CPU time go in 4.2.1-rust.10, and at how many CPU threads does the GPU become the limit?
# Image: ~/dnascent-port/indexbench/rs10.sif (4.2.1-rust.10 built from source).
# 1. perf (user-space cycles, 999 Hz) of detect -t 16 on big.sam (675 reads), with --GPU 0 and without.
#    prof_<mode>_dso.txt: share of samples per library; prof_<mode>_sym.txt: share per function (top 40).
# 2. Thread sweep with --GPU 0 on big.sam written 20 times with varied lengths (vary_lengths.py, 13,500 alignments):
#    sweep.tsv: threads, wall_s, cpu_s (cgroup usage_usec difference / 1e6), reads written,
#    reads_per_s = reads / wall_s, gpu_util = mean of nvidia-smi utilization.gpu sampled every second.
# Output in ~/dnascent-port/prof10. Command: cd ~/dnascent-port/prof10 && sbatch node_prof10.sh
set -u
P=$HOME/dnascent-port; O=$P/prof10; S=$P/indexbench/rs10.sif; cd $O
W=$(mktemp -d /nvme/sdraeger-prof10.XXXXXX); trap 'rm -rf "$W"' EXIT
A="-r $P/ref.fa -i $P/lengths/c.index"
# perf resolves symbols by the paths the container saw, so copy the binary and its libraries out under the same paths
for f in /app/DNAscent/bin/DNAscent $(apptainer exec $S ldd /app/DNAscent/bin/DNAscent | awk '$3 ~ /^\// {print $3}'); do
  mkdir -p $W/sym$(dirname $f); apptainer exec $S cat $f > $W/sym$f
done
for mode in gpu cpu; do
  g=$([ $mode = gpu ] && echo "--GPU 0")
  perf record -q -e cycles:u -F 999 -o $W/$mode.data -- apptainer exec --nv -B /nvme $S DNAscent detect -b $P/big.sam $A -t 16 $g \
    -o $W/$mode.detect > /dev/null 2> $W/$mode.err
  perf report -i $W/$mode.data --symfs $W/sym --no-children --sort dso --stdio 2> /dev/null | grep -v '^#' | grep . | head -12 > prof_${mode}_dso.txt
  perf report -i $W/$mode.data --symfs $W/sym --no-children --sort dso,symbol --stdio 2> /dev/null | grep -v '^#' | grep . | head -40 > prof_${mode}_sym.txt
done
python3 $P/vary_lengths.py $P/big.sam 20 > $W/varied.sam || exit 1
cg=/sys/fs/cgroup$(awk -F: '$1==0{print $3}' /proc/self/cgroup)/cpu.stat
printf 'threads\twall_s\tcpu_s\treads\treads_per_s\tgpu_util\n' > sweep.tsv
for T in 8 16 24 32 48; do
  nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -l 1 > $W/util & U=$!
  t0=$(date +%s.%N); c0=$(awk '/usage_usec/{print $2}' $cg)
  apptainer exec --nv -B /nvme $S DNAscent detect -b $W/varied.sam $A -t $T --GPU 0 -o $W/out.detect > /dev/null 2> $W/sweep.err
  t1=$(date +%s.%N); c1=$(awk '/usage_usec/{print $2}' $cg); kill $U
  awk -v T=$T -v t0=$t0 -v t1=$t1 -v c0=$c0 -v c1=$c1 -v n=$(grep -c '^>' $W/out.detect) -v u=$(awk '{s+=$1} END{printf "%.0f", NR ? s/NR : 0}' $W/util) \
    'BEGIN{printf "%d\t%.1f\t%.0f\t%d\t%.0f\t%s\n", T, t1-t0, (c1-c0)/1e6, n, n/(t1-t0), u}' >> sweep.tsv
done
