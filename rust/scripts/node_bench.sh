#!/bin/bash
# Wall time of every subcommand, C++ 4.2.1 (cppbundle/run.sh) vs the Rust port (cppbundle/rs/DNAscent), inside Slurm allocation $1.
# index and seeBreaks have no -t and run once. Each run gets its own dir under ~/dnascent-port/bench (forkSense writes beds to the cwd; the C++ loads models relative to it).
# same = 1 if outputs match: detect via compare_detect.py (tol 1e-5, no string diffs beyond that), others by cmp after dropping
# #SystemStartTime/#Software lines (sorted when threads > 1, since both write in completion order there); "-" when not checked.
# Output: ~/dnascent-port/bench/bench.tsv  case threads cpp_ms rs_ms speedup rc_cpp rc_rs same
J=$1
P=$HOME/dnascent-port; B=$P/cppbundle; W=$P/bench; mkdir -p $W
T=$W/bench.tsv; printf 'case\tthreads\tcpp_ms\trs_ms\tspeedup\trc_cpp\trc_rs\tsame\n' > $T
A="-r $P/ref.fa -i $W/index_t1/cpp/x.index"  # absolute pod5 paths, written by the index case below
SB="-l $P/synth/cpp_beds/leftForks_DNAscent_forkSense.bed -r $P/synth/cpp_beds/rightForks_DNAscent_forkSense.bed"
IOD="$SB --origin $P/iod/origins_empty.bed --termination $P/iod/terminations_empty.bed -d $P/synth/synth.detect --tPulse1 5 --tPulse2 10"
strip() { grep -v '^#SystemStartTime\|^#Software' "$1" | { [ $2 = 1 ] && cat || sort; }; }
run() { # case threads out-name compare-mode subcommand args...
  local c=$1 t=$2 o=$3 m=$4; shift 4
  for impl in cpp rs; do
    d=$W/${c}_t$t/$impl; rm -rf $d; mkdir -p $d; cd $d
    ln -s $B/pore_models $B/dnn_models .
    if [ $impl = cpp ]; then x=$B/run.sh; else x="$B/lib/ld-linux-x86-64.so.2 --library-path $B/lib $B/rs/DNAscent"; fi
    s=$(date +%s%N)
    srun --jobid=$J --overlap -n 1 -c $t $x "$@" -o $o > stdout 2> stderr
    echo $? > rc; echo $(( ($(date +%s%N) - s) / 1000000 )) > ms
  done
  local C=$W/${c}_t$t/cpp R=$W/${c}_t$t/rs same=-
  case $m in
    detect) same=$(python3 $P/compare_detect.py $C/$o $R/$o 1e-5 | python3 -c 'import json,sys; d=json.load(sys.stdin); print(int(d["n_diff_gt_tol"]==0 and d["coord_mismatch"]==0 and d["reads_a"]==d["reads_b"]))') ;;
    cmp) cmp -s <(strip $C/$o $t) <(strip $R/$o $t) && same=1 || same=0 ;;
  esac
  printf '%s\t%s\t%s\t%s\t%.1f\t%s\t%s\t%s\n' $c $t $(cat $C/ms) $(cat $R/ms) $(echo "$(cat $C/ms) $(cat $R/ms)" | awk '{print $1/$2}') $(cat $C/rc) $(cat $R/rc) $same >> $T
}
run index 1 x.index cmp index -f $P/pod5
run seebreaks 1 x.seeBreaks cmp seeBreaks $SB -a $P/synth/cpp_beds/BrdU_DNAscent_forkSense.bed -d $P/synth/synth.detect
for t in 1 16; do
  run detect_cnn $t x.detect detect detect -b $P/big.sam $A -t $t
  run detect_hmm $t x.detect cmp detect -b $P/remora/mod_mappings.bam $A --HMM -t $t
  run align $t x.align cmp align -b $P/remora/mod_mappings.bam $A -t $t
  run traincnn_cnn $t x.trainCNN - trainCNN -b $P/remora/mod_mappings.bam $A -t $t
  run traincnn_hmm $t x.trainCNN cmp trainCNN -b $P/remora/mod_mappings.bam $A --HMM -t $t
  run forksense $t x.forkSense cmp forkSense -d $P/synth/synth.detect --order EdU,BrdU --markAnalogues --markOrigins --markTerminations --markForks -t $t
  run traingmm $t x.gmm cmp trainGMM -d $P/rsout/cpp_mod_t1.align -t $t
done
run meiody 16 x.IOD - meIODy $IOD -t 16
echo done >> $T.done
