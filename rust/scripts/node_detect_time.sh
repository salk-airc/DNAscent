#!/bin/bash
#SBATCH -J dnascent-dtime -p gpu -w gpu-node4 -c 24 --mem=64G --gres=gpu:a40:1 -t 4:00:00 -o dtime-%j.out
# Question: on one A40, how fast is detect in 4.2.1-rust.11 against C++ DNAscent 4.2.1 with 4 threads
# (-l 100 -q 30 -t 4 --GPU 0), and how fast is rust.11 with 24 threads?
# Images: ~/dnascent-port/mlcmp/old.sif (docker://ghcr.io/mboemo/dnascent:4.2.1, upstream C++) and
# ~/dnascent-port/mgpu/rs11.sif (4.2.1-rust.11).
# Input: big.sam (700 alignments) written K times with varied lengths (vary_lengths.py), K = the first argument.
# dtime_k<K>.tsv, one row per run: image, threads (-t), wall_s, cpu_s (cgroup usage_usec difference / 1e6), reads
# written, reads_per_s = reads / wall_s, gpu_util (mean of nvidia-smi utilization.gpu, sampled every second), rc.
# Command: cd ~/dnascent-port/dtime && sbatch node_detect_time.sh <K> [image:threads ...]
set -u
K=${1:?K, the number of copies of big.sam}; shift
[ $# -gt 0 ] || set -- old:4 rs11:4 rs11:24
P=$HOME/dnascent-port; O=$P/dtime; cd $O
T=dtime_k$K.tsv; [ -e $T ] && { echo "$T exists"; exit 1; }
W=$(mktemp -d /nvme/sdraeger-dtime.XXXXXX); trap 'rm -rf "$W"' EXIT
python3 $P/vary_lengths.py $P/big.sam $K > $W/varied.sam || exit 1
sha256sum $P/mlcmp/old.sif $P/mgpu/rs11.sif $P/big.sam $W/varied.sam $P/mlcmp/abs.index
nvidia-smi --query-gpu=index,name --format=csv,noheader
cg=/sys/fs/cgroup$(awk -F: '$1==0{print $3}' /proc/self/cgroup)/cpu.stat
printf 'image\tthreads\twall_s\tcpu_s\treads\treads_per_s\tgpu_util\trc\n' > $T
for r; do
  i=${r%:*}; t=${r#*:}; sif=$P/mlcmp/old.sif; [ $i = rs11 ] && sif=$P/mgpu/rs11.sif
  nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -l 1 > $W/util & U=$!
  t0=$(date +%s.%N); c0=$(awk '/usage_usec/{print $2}' $cg)
  apptainer run --nv -B /nvme $sif detect -l 100 -q 30 -t $t --GPU 0 -b $W/varied.sam -r $P/ref.fa -i $P/mlcmp/abs.index \
    -o $W/out.detect > /dev/null 2> $W/err; rc=$?
  t1=$(date +%s.%N); c1=$(awk '/usage_usec/{print $2}' $cg); kill $U
  tr '\r' '\n' < $W/err | grep -a 'Running\|Warning\|rror' | sort | uniq -c | head
  awk -v i=$i -v T=$t -v t0=$t0 -v t1=$t1 -v c0=$c0 -v c1=$c1 -v n=$(grep -c '^>' $W/out.detect) -v rc=$rc \
    -v u=$(awk '{s+=$1; n++} END{printf "%.0f", n ? s/n : 0}' $W/util) \
    'BEGIN{printf "%s\t%d\t%.1f\t%.0f\t%d\t%.1f\t%s\t%d\n", i, T, t1-t0, (c1-c0)/1e6, n, n/(t1-t0), u, rc}' >> $T
done
