#!/bin/bash
# C++ detect on the Remora reads inside GPU allocation $1, run from cppbundle/: CPU, GPU as shipped (cuDNN autotune on),
# GPU with TF_CUDNN_USE_AUTOTUNE=0 in the environment, and the patched binary (../gpu/DNAscent.fixed) that sets it itself.
# A second argument skips the first three runs. Writes ../gpu/e2e/<run>_<can|mod>.detect, .util (nvidia-smi samples) and prints wall seconds plus a compare_detect.py summary vs CPU.
J=$1
O=../gpu/e2e; mkdir -p $O
L="lib/ld-linux-x86-64.so.2 --library-path lib:../cudalib:/usr/lib64"
A="-r ../ref.fa -i ../out/cpp.index -t 16"
run() {  # name binary env extra-args
  for k in can mod; do
    srun --jobid=$J --overlap -n 1 -c 16 bash -c "nvidia-smi --query-gpu=timestamp,utilization.gpu --format=csv,noheader -lms 500 > $O/$1_$k.util & P=\$!; a=\$(date +%s%N); env $3 $L $2 detect -b ../remora/${k}_mappings.bam -o $O/$1_$k.detect $A $4 > /dev/null 2> $O/$1_$k.err; b=\$(date +%s%N); kill \$P; echo $1 $k \$(( (b-a)/1000000 )) ms"
  done
}
[ -z "$2" ] && {
run cpu bin/DNAscent "" ""
run gpu_shipped bin/DNAscent "" "--GPU 0"
run gpu_env bin/DNAscent TF_CUDNN_USE_AUTOTUNE=0 "--GPU 0"
}
run gpu_fixed ../gpu/DNAscent.fixed "" "--GPU 0"
run gpu_shipped2 bin/DNAscent "" "--GPU 0"
for p in cpu:gpu_shipped gpu_shipped:gpu_shipped2 gpu_shipped:gpu_env gpu_env:gpu_fixed; do for k in can mod; do echo "$p $k $(python3 ../compare_detect.py $O/${p%:*}_$k.detect $O/${p#*:}_$k.detect 1e-4)"; done; done
