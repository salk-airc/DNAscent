#!/bin/sh
# Extra forkSense cases inside allocation 901: --markAnalogues only on the real inputs (no forks there), and
# argument errors. Output: ~/dnascent-port/forksense/<case>/{cpp,rs}/ like node_forksense.sh.
P=$HOME/dnascent-port
W=$P/forksense
B=$P/cppbundle
run() { # case args...
  c=$1; shift
  for impl in cpp rs; do
    d=$W/$c/$impl; rm -rf "$d"; mkdir -p "$d"; cd "$d" || exit 1
    # the C++ loads pore_models/ relative to the cwd at startup
    if [ $impl = cpp ]; then cmd="$B/run.sh"; ln -s $B/pore_models $B/dnn_models .; else cmd="$B/lib/ld-linux-x86-64.so.2 --library-path $B/lib $B/rs/DNAscent_forksense"; fi
    t0=$(date +%s%N)
    srun --jobid=901 --overlap -n 1 -c 4 $cmd forkSense "$@" > stdout 2> stderr
    echo $? > rc
    echo $(( ($(date +%s%N) - t0) / 1000000 )) > ms
  done
}
run big_analogues_t4 -d $P/rsout/cpp_big_t32.detect -o out.forkSense --order EdU,BrdU -t 4 --markAnalogues
run modbam_analogues_t4 -d $P/rsout/cpp_mod.bam -o out.forkSense --order BrdU,EdU -t 4 --markAnalogues
run err_help --help
run err_noargs
run err_few -d x.detect
run err_ext -d x.txt -o y --order EdU,BrdU
run err_order -d x.detect -o y --order EdU
run err_missing -d x.detect -o y -t 2
run err_badopt -d x.detect -o y --foo
run err_trailing -d x.detect -o y --order
run err_overwrite -d x.detect -o x.detect --order EdU,BrdU
run err_nofile -d nope.detect -o y --order EdU,BrdU
echo done > $W/EXTRADONE
