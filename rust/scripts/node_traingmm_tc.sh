#!/bin/bash
# Question: does the Rust trainGMM match C++ DNAscent 4.2.1 trainGMM on rsout/cpp_mod_t1.align?
# Input: ../rsout/cpp_mod_t1.align. Outputs: ../traingmm/{cpp,rs}_<case>_t<T>.{gmm,out,err} and ../traingmm/results.tsv.
# Per case and thread count T, results.tsv has:
#   cpp_ms, rs_ms   = wall time of the run (date +%s%N difference / 1e6)
#   out_same        = cmp of the .gmm files (T=1), or cmp after `sort` (T=16, line order follows OpenMP scheduling)
#   stdout_same     = cmp of stdout after replacing the ETA field "<h>hr<m>min<s>sec" with "ETA";
#                     for T=16 the progress-bar records (split on \r) are also dropped, since their values race
#   rc_cpp, rc_rs   = exit codes
# Error cases compare stdout, stderr and exit codes the same way (no .gmm).
# stderr_same is a plain cmp; the C++ bundle also prints TensorFlow/loader lines ("Relink", "tensorflow/") there.
# Run with: cd ~/dnascent-port/cppbundle && srun --jobid=901 --overlap -n 1 -c 16 bash ../traingmm/node_traingmm_tc.sh
R="lib/ld-linux-x86-64.so.2 --library-path lib rs/DNAscent_traingmm"
IN=../rsout/cpp_mod_t1.align
O=../traingmm
RES=$O/results.tsv
printf 'case\tthreads\tcpp_ms\trs_ms\tout_same\tstdout_same\tstderr_same\trc_cpp\trc_rs\n' > $RES
norm() { sed -E 's/ *[0-9]+hr *[0-9]+min *[0-9]+sec/ETA/g' "$1"; }
nobar() { tr '\r' '\n' < "$1" | grep -v '^\[' | sed -E 's/ *[0-9]+hr *[0-9]+min *[0-9]+sec/ETA/g'; }
same() { "$@" >/dev/null 2>&1 && echo 1 || echo 0; }
run() { # name threads args...
  local n=$1 t=$2; shift 2
  local c=$O/cpp_${n}_t$t r=$O/rs_${n}_t$t s
  s=$(date +%s%N); ./run.sh trainGMM "$@" -o $c.gmm -t $t >$c.out 2>$c.err; local rcc=$?; local cms=$(( ($(date +%s%N) - s) / 1000000 ))
  s=$(date +%s%N); $R trainGMM "$@" -o $r.gmm -t $t >$r.out 2>$r.err; local rcr=$?; local rms=$(( ($(date +%s%N) - s) / 1000000 ))
  if [ $t = 1 ]; then
    os=$(same cmp $c.gmm $r.gmm); ss=$(same cmp <(norm $c.out) <(norm $r.out))
  else
    os=$(same cmp <(sort $c.gmm) <(sort $r.gmm)); ss=$(same cmp <(nobar $c.out) <(nobar $r.out))
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' $n $t $cms $rms $os $ss $(same cmp $c.err $r.err) $rcc $rcr >> $RES
}
for t in 1 16; do
  run default $t -d $IN
  run small $t -d $IN -m 20 -e 500
  run pi03 $t -d $IN -pi 0.3
  run small_pi07 $t -d $IN -m 50 -e 1000 -pi 0.7
  run cap3 $t -d $IN -m 3 -e 300
  run cap0 $t -d $IN -m 0 -e 250 -pi 0.9
done
err() { # name args...
  local n=$1; shift
  local c=$O/cpp_err_$n r=$O/rs_err_$n
  ./run.sh trainGMM "$@" >$c.out 2>$c.err; local rcc=$?
  $R trainGMM "$@" >$r.out 2>$r.err; local rcr=$?
  printf '%s\t-\t-\t-\t-\t%s\t%s\t%s\t%s\n' err_$n $(same cmp $c.out $r.out) $(same cmp $c.err $r.err) $rcc $rcr >> $RES
}
err noargs
err help -h
err badopt -x 1
err missingval -d
err overwrite -d $O/same -o $O/same
err noinput -d $O/does_not_exist -o $O/err_noinput.gmm
err nooutput -d $IN -o $O/no_such_dir/x.gmm
err badpi -d $IN -o $O/err_badpi.gmm -pi abc
err bigm -d $IN -o $O/err_bigm.gmm -m 99999999999
cat $RES
