#!/bin/bash
# Per-call latency of the detect model on one A40 with the C++ build's TF 2.4.1: same shape vs a new shape every call.
# Run from cppbundle/ inside GPU allocation $1. Output: ../gpu/<mode>.tsv (call L ms) and ../gpu/<mode>.util (nvidia-smi samples).
J=$1; shift
O=../gpu; mkdir -p $O
B="lib/ld-linux-x86-64.so.2 --library-path lib:../cudalib:/usr/lib64"
M=dnn_models/detect_model_BrdUEdU_DNAr10_4_1
for spec in "$@"; do  # spec = name:mode:ncalls:L0[:ENV=VAL]
  IFS=: read name mode n L0 env <<<"$spec"
  srun --jobid=$J --overlap -n 1 -c 16 bash -c "nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -lms 500 > $O/$name.util & P=\$!; env $env $B ../gpu/tfbench $M 16 $mode $n $L0 > $O/$name.tsv 2> $O/$name.err; kill \$P"
  awk -v n=$name 'NR>1{s+=$3; c++} END{printf "%s first=%s mean_rest=%.1f ms\n", n, f, s/c} NR==1{f=$3}' $O/$name.tsv
done
