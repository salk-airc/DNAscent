#!/bin/bash
# seeBreaks on R9-style forkSense beds (8 columns: the synth beds with the 9th column dropped), C++ vs Rust, in allocation $1.
# Prints whether stdout, stderr and the output (minus #SystemStartTime/#Software) are identical.
J=$1
P=$HOME/dnascent-port; B=$P/cppbundle; W=$P/seebreaks/r9; rm -rf $W; mkdir -p $W
for f in leftForks rightForks BrdU; do
  awk 'BEGIN{OFS="\t"} /^#/{print; next} {NF=8; print}' $P/synth/cpp_beds/${f}_DNAscent_forkSense.bed > $W/$f.bed
done
head -n 3 $W/leftForks.bed | cut -c1-150
cd $B
for i in cpp rs; do
  if [ $i = cpp ]; then x=./run.sh; else x=rs/DNAscent; fi
  srun --jobid=$J --overlap -n 1 -c 1 $x seeBreaks -l $W/leftForks.bed -r $W/rightForks.bed -a $W/BrdU.bed -d $P/synth/synth.detect -o $W/$i.seeBreaks > $W/$i.stdout 2> $W/$i.stderr
  echo "$i rc=$?"
done
grep -v Relink $W/cpp.stderr > $W/cpp.stderr2; mv $W/cpp.stderr2 $W/cpp.stderr
cmp $W/cpp.stdout $W/rs.stdout && echo "stdout same"
cmp $W/cpp.stderr $W/rs.stderr && echo "stderr same"
cmp <(grep -v '^#SystemStartTime\|^#Software' $W/cpp.seeBreaks) <(grep -v '^#SystemStartTime\|^#Software' $W/rs.seeBreaks) && echo "output same"
cat $W/cpp.stdout | head -n 5
