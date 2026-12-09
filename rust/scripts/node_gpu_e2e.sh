#!/bin/bash
# detect and trainCNN end to end inside GPU allocation $1 (1 GPU): Rust --GPU vs Rust CPU vs C++ 4.2.1 CPU vs C++ GPU
# patched for cuDNN autotuning (../gpu/DNAscent.fixed, CUDA 11 libs in ../gpu/cudalib). Rust binary: cppbundle/rs/DNAscent.
# Each run gets ~/dnascent-port/gpu/e2e/<case>/ with stdout, stderr, rc, ms and util (nvidia-smi samples every 0.5 s).
# Output: ~/dnascent-port/gpu/e2e/e2e.tsv  case threads impl ms mean_util rc   and compare.tsv  case a b compare_detect.py json
J=$1
P=$HOME/dnascent-port; B=$P/cppbundle; W=$P/gpu/e2e; mkdir -p $W
T=$W/e2e.tsv; printf 'case\tthreads\timpl\tms\tmean_util\trc\n' > $T
C=$W/compare.tsv; printf 'case\ta\tb\tresult\n' > $C
# an index with absolute pod5 paths, since every run has its own cwd
(cd $B && ./run.sh index -f $P/pod5 -o $W/abs.index > /dev/null)
A="-r $P/ref.fa -i $W/abs.index"
RS=$B/rs/DNAscent
CPP=$B/run.sh
CPPG="$B/lib/ld-linux-x86-64.so.2 --library-path $B/lib:$P/gpu/cudalib $P/gpu/DNAscent.fixed"
run() { # case threads impl out cmd...
  local c=$1 t=$2 i=$3 o=$4; shift 4
  local d=$W/${c}_t$t/$i; rm -rf $d; mkdir -p $d; cd $d
  ln -s $B/pore_models $B/dnn_models .
  srun --jobid=$J --overlap -n 1 -c $t bash -c "nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -lms 500 > util & U=\$!; s=\$(date +%s%N); $* -o $o -t $t > stdout 2> stderr; echo \$? > rc; echo \$(( (\$(date +%s%N) - s) / 1000000 )) > ms; kill \$U"
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' $c $t $i $(cat ms) $(awk '{s+=$1; n++} END{printf "%.1f", n ? s/n : 0}' util) $(cat rc) >> $T
}
cmpd() { # case t a b
  printf '%s_t%s\t%s\t%s\t%s\n' $1 $2 $3 $4 "$(python3 $P/compare_detect.py $W/$1_t$2/$3/x.detect $W/$1_t$2/$4/x.detect 1e-5)" >> $C
}
for t in 16 32; do
  run detect $t rs_gpu x.detect $RS detect -b $P/big.sam $A --GPU 0
  run detect $t rs_cpu x.detect $RS detect -b $P/big.sam $A
  run detect $t cpp_gpu x.detect $CPPG detect -b $P/big.sam $A --GPU 0
  run detect $t cpp_cpu x.detect $CPP detect -b $P/big.sam $A
  cmpd detect $t rs_cpu rs_gpu; cmpd detect $t cpp_cpu rs_gpu; cmpd detect $t cpp_cpu cpp_gpu
done
run traincnn 16 rs_gpu x.trainCNN $RS trainCNN -b $P/remora/mod_mappings.bam $A --GPU 0
run traincnn 16 rs_cpu x.trainCNN $RS trainCNN -b $P/remora/mod_mappings.bam $A
run traincnn 16 cpp_cpu x.trainCNN $CPP trainCNN -b $P/remora/mod_mappings.bam $A
cmpt() { # case t a b
  printf '%s_t%s\t%s\t%s\t%s\n' $1 $2 $3 $4 "$(python3 $P/compare_traincnn.py $W/$1_t$2/$3/x.trainCNN $W/$1_t$2/$4/x.trainCNN 1e-5)" >> $C
}
cmpt traincnn 16 rs_cpu rs_gpu; cmpt traincnn 16 cpp_cpu rs_gpu
echo done > $W/DONE
