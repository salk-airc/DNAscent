#!/bin/bash
#SBATCH -J dnascent-manygen -p gpu -c 16 --mem=48G -t 0:20:00 -o manygen-%j.out
# Test data for node_manyfiles.sh on /home, a plain NFS mount (/labs goes through bindfs, where dropping the page cache has no effect).
set -eu
D=$HOME/dnascent-port/manyfiles/data; mkdir $D $D/pod5
W=$(mktemp -d /nvme/sdraeger-manygen.XXXXXX); trap 'rm -rf "$W"' EXIT
export UV_CACHE_DIR=$W/cache UV_PYTHON_INSTALL_DIR=$W/py
uv venv -q $W/venv && uv pip install -q -p $W/venv/bin/python pod5
time $W/venv/bin/python gen_manyfiles.py $HOME/dnascent-port $D 150 500 6000
du -sh $D; wc -l $D/reads.index; grep -vc '^@' $D/reads.sam; head -2 $D/reads.index
