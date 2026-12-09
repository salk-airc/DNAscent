#!/bin/bash
# Question: do C++ and Rust seeBreaks give the same stdout and output file on the node, for synth/cpp_beds
# with -d synth.detect and with -d a BAM of the same reads, and how long does each take?
# Quantities: rc (exit code); ms = wall time of the run (date +%s%N difference / 1e6); "same" = cmp of stdout,
# and diff of the output file after dropping #SystemStartTime and #Software lines.
# Command (on gpu-node4): srun --jobid=901 --overlap -n 1 -c 12 bash ~/dnascent-port/seebreaks/node_seebreaks.sh
# Inputs: ~/dnascent-port/synth/cpp_beds/{leftForks,rightForks,BrdU}_DNAscent_forkSense.bed, synth/synth.detect,
#         seebreaks/in/synth_reads.bam; outputs in ~/dnascent-port/seebreaks/out/.
P=~/dnascent-port; cd $P/cppbundle; O=$P/seebreaks/out; mkdir -p $O
B=$P/synth/cpp_beds
for d in detect bam; do
  if [ $d = detect ]; then IN=$P/synth/synth.detect; else IN=$P/seebreaks/in/synth_reads.bam; fi
  for t in cpp rs; do
    if [ $t = cpp ]; then X="./run.sh"; else X="lib/ld-linux-x86-64.so.2 --library-path lib rs/DNAscent_seebreaks"; fi
    for rep in 1 2 3; do
      s=$(date +%s%N)
      $X seeBreaks -l $B/leftForks_DNAscent_forkSense.bed -r $B/rightForks_DNAscent_forkSense.bed -a $B/BrdU_DNAscent_forkSense.bed -d $IN -o $O/${t}_$d.seeBreaks > $O/${t}_$d.stdout 2> $O/${t}_$d.stderr
      echo "$t $d rep=$rep rc=$? ms=$(( ($(date +%s%N)-s)/1000000 ))"
    done
  done
  cmp -s $O/cpp_$d.stdout $O/rs_$d.stdout && echo "$d stdout same"
  cmp -s $O/cpp_$d.stderr $O/rs_$d.stderr && echo "$d stderr same"
  diff <(grep -v "SystemStartTime\|#Software" $O/cpp_$d.seeBreaks) <(grep -v "SystemStartTime\|#Software" $O/rs_$d.seeBreaks) > /dev/null && echo "$d file same"
done
cat $O/cpp_detect.stdout; diff $O/cpp_detect.seeBreaks $O/rs_detect.seeBreaks | head
