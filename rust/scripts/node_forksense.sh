#!/bin/sh
# Run C++ and Rust forkSense on each test case inside Slurm allocation 901, one scratch dir per case and binary.
# Usage (on gpu-node4): sh ~/dnascent-port/forksense/node_forksense.sh
# Output: ~/dnascent-port/forksense/<case>/{cpp,rs}/ with out.forkSense, beds, stdout, stderr, ms (wall time), rc.
P=$HOME/dnascent-port
W=$P/forksense
B=$P/cppbundle
FLAGS="--markAnalogues --markOrigins --markTerminations --markForks --makeSignatures"
run() { # case input order threads
  for impl in cpp rs; do
    d=$W/$1/$impl; rm -rf "$d"; mkdir -p "$d"; cd "$d" || exit 1
    # the C++ loads pore_models/ relative to the cwd at startup
    if [ $impl = cpp ]; then cmd="$B/run.sh"; ln -s $B/pore_models $B/dnn_models .; else cmd="$B/lib/ld-linux-x86-64.so.2 --library-path $B/lib $B/rs/DNAscent_forksense"; fi
    t0=$(date +%s%N)
    srun --jobid=901 --overlap -n 1 -c "$4" $cmd forkSense -d "$2" -o out.forkSense --order "$3" -t "$4" $FLAGS > stdout 2> stderr
    echo $? > rc
    echo $(( ($(date +%s%N) - t0) / 1000000 )) > ms
  done
}
run synth_eb_t1 $P/synth/synth.detect EdU,BrdU 1
run synth_eb_t16 $P/synth/synth.detect EdU,BrdU 16
run synth_be_t1 $P/synth/synth.detect BrdU,EdU 1
run synth_be_t16 $P/synth/synth.detect BrdU,EdU 16
run big_t1 $P/rsout/cpp_big_t32.detect EdU,BrdU 1
run big_t16 $P/rsout/cpp_big_t32.detect EdU,BrdU 16
run modbam_t1 $P/rsout/cpp_mod.bam EdU,BrdU 1
run modbam_t16 $P/rsout/cpp_mod.bam EdU,BrdU 16
echo done > $W/ALLDONE
