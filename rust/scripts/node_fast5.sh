#!/bin/bash
# Compare C++ and Rust index + detect on fast5 input (plain and VBZ), inside Slurm allocation $1. Run from cppbundle/.
J=$1
# R overrides the Rust command, e.g. R=rs/DNAscent for a build with HDF5 linked in (no libhdf5 on the path)
R=${R:-"lib/ld-linux-x86-64.so.2 --library-path lib:../fast5/hdf5lib rs/DNAscent"}
O=../fast5/out; mkdir -p $O
export HDF5_PLUGIN_PATH=$PWD/../fast5/hdf5lib/plugin
s() { srun --jobid=$J --overlap -n 1 -c 4 "$@"; }
for m in plain vbz; do
  s ./run.sh index -f ../fast5/$m -o $O/cpp_$m.index >/dev/null 2>$O/cpp_${m}_index.err
  s $R index -f ../fast5/$m -o $O/rs_$m.index >/dev/null 2>$O/rs_${m}_index.err
  cmp $O/cpp_$m.index $O/rs_$m.index && echo "index $m SAME"
  for k in can mod; do
    s ./run.sh detect -b ../remora/${k}_mappings.bam -r ../ref.fa -i $O/cpp_$m.index -o $O/cpp_${m}_$k.detect -t 4 >/dev/null 2>$O/cpp_${m}_$k.err
    s $R detect -b ../remora/${k}_mappings.bam -r ../ref.fa -i $O/cpp_$m.index -o $O/rs_${m}_$k.detect -t 4 >/dev/null 2>$O/rs_${m}_$k.err
    echo "detect $m $k reads cpp=$(grep -c '^>' $O/cpp_${m}_$k.detect) rs=$(grep -c '^>' $O/rs_${m}_$k.detect) $(python3 ../compare_detect.py $O/cpp_${m}_$k.detect $O/rs_${m}_$k.detect 1e-5)"
  done
done
