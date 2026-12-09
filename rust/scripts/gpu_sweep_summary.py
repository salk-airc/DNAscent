"""Summarize node_gpu_sweep.sh: where the detect --GPU device thread spends its time at each CPU thread count.

Question: is GPU use below 100% because the CPU threads do not deliver reads fast enough (the device thread waits),
or because the device thread's own copies and packing leave the GPU idle between batches?
Per thread count T (prof_t<T>.tsv, one line per batch, times in us; the first batch's wait is model load, dropped):
  total = sum over batches of wait + pack + upload + compute + download + unpack
  f_<part> = sum(<part>) / total, for each part; f_compute is the share of the device thread's time with kernels running
  rows_fill = mean(rows) / 65536 (batch capacity); queued = mean reads waiting when a batch is packed
  util_mean = mean nvidia-smi utilization.gpu over samples from the first to the last one above 0
  reads_per_s = reads / (ms / 1000), from runs.tsv
Command: python3 gpu_sweep_summary.py <dir with runs.tsv, prof_t*.tsv, util_t*.csv> > results/gpu_sweep.tsv
"""
import sys

d = sys.argv[1]
parts = ["wait", "pack", "upload", "compute", "download", "unpack"]
print("\t".join(["threads", "ms", "reads", "reads_per_s", "util_mean", "batches", "rows_fill", "queued"]
                + [f"f_{p}" for p in parts]))
for line in list(open(f"{d}/runs.tsv"))[1:]:
    t, ms, rc, reads = line.split()
    assert rc == "0", line
    rows = [list(map(int, l.split())) for l in open(f"{d}/prof_t{t}.tsv")][1:]
    sums = [sum(r[2 + i] for r in rows) for i in range(len(parts))]
    total = sum(sums)
    u = [float(l.split(",")[1]) for l in open(f"{d}/util_t{t}.csv")]
    nz = [i for i, x in enumerate(u) if x > 0]
    act = u[nz[0]: nz[-1] + 1]
    print("\t".join([t, ms, reads, f"{int(reads) / (int(ms) / 1000):.1f}", f"{sum(act) / len(act):.1f}", str(len(rows)),
                     f"{sum(r[0] for r in rows) / len(rows) / 65536:.3f}", f"{sum(r[1] for r in rows) / len(rows):.1f}"]
                    + [f"{x / total:.3f}" for x in sums]))
