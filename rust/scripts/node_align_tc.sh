#!/bin/bash
# Run C++ and Rust align/trainCNN on the Remora mod sample and compare outputs (run from cppbundle/).
R="lib/ld-linux-x86-64.so.2 --library-path lib rs/DNAscent"
A="-b ../remora/mod_mappings.bam -r ../ref.fa -i ../out/cpp.index"
O=../rsout
tm() { local s=$(date +%s%N); "${@:2}" >/dev/null 2>$O/last.err; echo "$1 $(( ($(date +%s%N) - s) / 1000000 )) ms"; }
for t in 1 16; do
  tm "cpp align t$t" ./run.sh align $A -o $O/cpp_mod_t$t.align -t $t
  tm "rs align t$t" $R align $A -o $O/rs_mod_t$t.align -t $t
done
tm "cpp trainCNN t1" ./run.sh trainCNN $A -o $O/cpp_mod.trainCNN -t 1
tm "rs trainCNN t1" $R trainCNN $A -o $O/rs_mod.trainCNN -t 1
tm "cpp trainCNN HMM t1" ./run.sh trainCNN --HMM $A -o $O/cpp_mod_hmm.trainCNN -t 1
tm "rs trainCNN HMM t1" $R trainCNN --HMM $A -o $O/rs_mod_hmm.trainCNN -t 1
cd $O
cmp cpp_mod_t1.align rs_mod_t1.align && echo ALIGN_T1_SAME
cmp <(sort cpp_mod_t16.align) <(sort rs_mod_t16.align) && echo ALIGN_T16_SAME_SORTED
cmp cpp_mod_hmm.trainCNN rs_mod_hmm.trainCNN && echo TCHMM_SAME
cmp cpp_mod.trainCNN rs_mod.trainCNN && echo TC_SAME
wc -l cpp_mod_t1.align cpp_mod.trainCNN cpp_mod_hmm.trainCNN rs_mod.trainCNN
