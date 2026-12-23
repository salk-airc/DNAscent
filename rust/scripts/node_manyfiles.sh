#!/bin/bash
#SBATCH -J dnascent-many -p gpu -w gpu-node4 -c 16 --mem=32G -t 0:20:00 -o many-%j.out
# Question: when detect's reads come from 150 pod5 files in random order (as in a coordinate-sorted BAM), what does
# loading their signal cost in 4.2.1-rust.11 (rs11: up to 9 open files per thread) and with one shared open reader per
# file (shared)? No GPU is used: every read's ns tag is past its signal's end, so detect loads the signal and then
# skips the read.
# Input: data/ from node_manyfiles_gen.sh (gen_manyfiles.py) on /home, a plain NFS mount; rs11.sif is the released
# image, shared.sif the build of dnascent-src.tgz (node_manyfiles_build.sh).
# Output: manyfiles.tsv, one row per run in run order: build, mode, reads, wall_s, nfs_MB (bytes this node read from the
# storage server during the run / 1e6), opens_per_read and readcalls_per_read (open and read calls on the pod5 files,
# counted by strace, / reads). Modes:
#   startup  no reads (start-up and reference loading, part of every wall_s)
#   cold     after dropping the pod5 files from the node's page cache
#   warm     right after a cold run
#   delay    every open and read call on a pod5 file takes 5 ms longer (strace), to imitate slow storage
# It also compares the CPU calls of both builds on 200 reads, with the fix once more limited to 64 open files.
# Command: cd ~/dnascent-port/manyfiles && sbatch node_manyfiles.sh
set -u
P=$HOME/dnascent-port; B=$P/manyfiles; D=$B/data; cd $B; O=manyfiles.tsv
[ -e $O ] && { echo "$O exists"; exit 1; }
W=$(mktemp -d /nvme/sdraeger-many.XXXXXX); trap 'rm -rf "$W"' EXIT
skip() { awk -v n=$1 -F'\t' -v OFS='\t' '/^@/{print; next} i++ < n {print $1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,"ns:i:1000000000","ts:i:0"}' $D/reads.sam; }
skip 0 > $W/startup.sam; skip 6000 > $W/all.sam
awk '/^@/ || i++ < 200' $D/reads.sam > $W/call.sam
det() { local s=$P/mgpu/rs11.sif; [ $1 = shared ] && s=$B/shared.sif; shift; apptainer exec -B /nvme $s DNAscent detect -r $P/ref.fa -i $D/reads.index -l 100 -q 0 -t 16 "$@"; }
export -f det; export P B D
nfs() { awk '/^device/{on = / mounted on \/home /} on && /bytes:/{printf "%.0f", $6/1e6; exit}' /proc/self/mountstats; }
printf 'build\tmode\treads\twall_s\tnfs_MB\topens_per_read\treadcalls_per_read\n' > $O
run() {  # build mode reads command...
  local b=$1 m=$2 n=$3 c=$(nfs) s=$(date +%s.%N); shift 3
  "$@" > /dev/null 2> $W/err; local e=$(date +%s.%N) d=$(nfs) k="- -"
  [ $(grep -c 'Skipping read' $W/err) = $n ] || { echo "$b $m: not all reads loaded"; tail -2 $W/err | cut -c1-300; }
  [ $m = delay ] && k=$(awk -v n=$n '/openat\(/{o++} / (read|pread64)\(/{r++} END{printf "%.3f %.2f", o/n, r/n}' $W/tr)
  awk -v b=$b -v m=$m -v n=$n -v w=$(echo $s $e | awk '{print $2-$1}') -v x=$((d-c)) -v k="$k" 'BEGIN{split(k,a," "); printf "%s\t%s\t%d\t%.1f\t%d\t%s\t%s\n",b,m,n,w,x,a[1],a[2]}' >> $O
}
for b in rs11 shared; do run $b startup 0 det $b -b $W/startup.sam -o $W/x.detect; done
for b in shared rs11 shared rs11; do
  for f in $D/pod5/*.pod5; do dd if=$f iflag=nocache count=0 status=none; done
  for m in cold warm; do run $b $m 6000 det $b -b $W/all.sam -o $W/x.detect; done
done
for b in rs11 shared; do
  run $b delay 6000 strace -f --seccomp-bpf -o $W/tr -e trace=openat,read,pread64 -e inject=openat,read,pread64:delay_exit=5000 \
    $(printf -- '-P %s ' $D/pod5/*.pod5) bash -c "det $b -b $W/all.sam -o $W/x.detect"
done
cat $O
det rs11 -b $W/call.sam -o $W/a.detect > /dev/null 2>&1 & det shared -b $W/call.sam -o $W/b.detect > /dev/null 2>&1; wait
(ulimit -n 64; det shared -b $W/call.sam -o $W/c.detect > /dev/null 2>&1)
for x in b c; do cmp <(grep -v '^#' $W/a.detect) <(grep -v '^#' $W/$x.detect) && echo "$x: calls identical to rs11, $(grep -c '^>' $W/$x.detect) reads, $(grep -vc '^[#>]' $W/$x.detect) positions"; done
