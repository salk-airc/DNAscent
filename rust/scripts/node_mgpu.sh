#!/bin/bash
#SBATCH -J dnascent-mgpu -p gpu -w gpu-node4 -c 48 --mem=64G --gres=gpu:a40:2 -t 1:00:00 -o mgpu-%j.out
# Question: does detect with two GPUs (--GPU 0,1) write the same output as with one, and how much faster is it?
# Images: ~/dnascent-port/indexbench/rs10.sif (4.2.1-rust.10) and ~/dnascent-port/mgpu/mgpu.sif (node_mgpu_build.sh).
# Input: big.sam (675 reads) written 20 times with varied lengths (vary_lengths.py, 13,500 alignments).
# mgpu.tsv, one row per run: image, gpus (the --GPU argument), threads (-t), wall_s, cpu_s (cgroup usage_usec
# difference / 1e6), reads written, reads_per_s = reads / wall_s, gpu0_util and gpu1_util (mean of nvidia-smi
# utilization.gpu per GPU, sampled every second), identical (1 if the output without its # header lines equals the
# first run's).
# Command: cd ~/dnascent-port/mgpu && sbatch node_mgpu.sh
set -u
P=$HOME/dnascent-port; O=$P/mgpu; cd $O
W=$(mktemp -d /nvme/sdraeger-mgpu.XXXXXX); trap 'rm -rf "$W"' EXIT
A="-r $P/ref.fa -i $P/lengths/c.index"
python3 $P/vary_lengths.py $P/big.sam 20 > $W/varied.sam || exit 1
sha256sum $P/indexbench/rs10.sif $O/mgpu.sif $P/big.sam $W/varied.sam
nvidia-smi --query-gpu=index,name --format=csv,noheader
cg=/sys/fs/cgroup$(awk -F: '$1==0{print $3}' /proc/self/cgroup)/cpu.stat
printf 'image\tgpus\tthreads\twall_s\tcpu_s\treads\treads_per_s\tgpu0_util\tgpu1_util\tidentical\n' > mgpu.tsv
run() {
  nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader,nounits -l 1 > $W/util & U=$!
  t0=$(date +%s.%N); c0=$(awk '/usage_usec/{print $2}' $cg)
  apptainer exec --nv -B /nvme $1 DNAscent detect -b $W/varied.sam $A -t $3 --GPU $2 -o $W/out.detect > /dev/null 2> $W/err
  t1=$(date +%s.%N); c1=$(awk '/usage_usec/{print $2}' $cg); kill $U
  tr '\r' '\n' < $W/err | grep -a 'Running\|Warning'
  grep -v '^#' $W/out.detect > $W/out.body
  [ -e $W/first.body ] || cp $W/out.body $W/first.body
  same=$(cmp -s $W/first.body $W/out.body && echo 1 || echo 0)
  awk -v i=$(basename $1 .sif) -v g=$2 -v T=$3 -v t0=$t0 -v t1=$t1 -v c0=$c0 -v c1=$c1 -v n=$(grep -c '^>' $W/out.detect) -v s=$same \
    -v u0=$(awk -F', ' '$1==0{s+=$2; n++} END{printf "%.0f", n ? s/n : 0}' $W/util) -v u1=$(awk -F', ' '$1==1{s+=$2; n++} END{printf "%.0f", n ? s/n : 0}' $W/util) \
    'BEGIN{printf "%s\t%s\t%d\t%.1f\t%.0f\t%d\t%.0f\t%s\t%s\t%s\n", i, g, T, t1-t0, (c1-c0)/1e6, n, n/(t1-t0), u0, u1, s}' >> mgpu.tsv
}
run $P/indexbench/rs10.sif 0 48
run $O/mgpu.sif 0 48
run $O/mgpu.sif 0,1 24
run $O/mgpu.sif 0,1 48
