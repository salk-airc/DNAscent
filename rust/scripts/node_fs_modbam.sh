#!/bin/bash
# C++ vs Rust forkSense on the synthetic modBAM (forks present), inside Slurm allocation $1. Run from ~/dnascent-port.
J=$1; D=$PWD/fs_modbam; rm -rf $D; mkdir -p $D/cpp $D/rs
for x in cpp rs; do ln -s $PWD/cppbundle/pore_models $D/$x/pore_models; ln -s $PWD/cppbundle/dnn_models $D/$x/dnn_models; done
F="--order EdU,BrdU --markAnalogues --markOrigins --markTerminations --markForks --makeSignatures"
tm() { local s=$(date +%s%N); "${@:2}" >stdout 2>stderr; echo "$1 $(( ($(date +%s%N) - s) / 1000000 )) ms" >> ../times; }
cd $D/cpp && tm "cpp t1" srun --jobid=$J --overlap -n 1 -c 1 $D/../cppbundle/run.sh forkSense -d ../../synth/synth.bam -o out.forkSense $F -t 1
cd $D/rs && tm "rs t1" srun --jobid=$J --overlap -n 1 -c 1 $D/../cppbundle/lib/ld-linux-x86-64.so.2 --library-path $D/../cppbundle/lib $D/../cppbundle/rs/DNAscent forkSense -d ../../synth/synth.bam -o out.forkSense $F -t 1
cd $D
for f in $(cd cpp && ls | grep -v _models); do
  if [ $f = stderr ]; then a=$(grep -v "Relink\|tensorflow\|cudart" cpp/$f); b=$(cat rs/$f); [ "$a" = "$b" ] && echo "SAME $f" || echo "DIFF $f"; continue; fi
  cmp -s <(grep -v "^#SystemStartTime\|^#Software" cpp/$f) <(grep -v "^#SystemStartTime\|^#Software" rs/$f) && echo "SAME $f $(wc -l < cpp/$f) lines" || echo "DIFF $f"
done
cmp <(tr "\r" "\n" < cpp/stdout | grep -v "sec  failed") <(tr "\r" "\n" < rs/stdout | grep -v "sec  failed") && echo "SAME stdout (progress bars dropped)"
cat times
