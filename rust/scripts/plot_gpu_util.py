"""Plot GPU use over time for one detect --GPU run, in the style of the users' C++ 4.2.1 plot (raw % and moving average).

Question: does GPU use stay level over a long run in which nearly every read has a new length?
Input: nvidia-smi csv (timestamp, utilization.gpu, memory.used), one sample per second.
Reported (json): t_s = seconds since the first sample; ma(t) = mean utilization over the W samples ending at t;
  active = samples from the first to the last with utilization > 0; util_mean = mean utilization over active;
  util_quarters = mean utilization over each quarter of active; mem_max_mib = max memory.used.
Command: python3 plot_gpu_util.py results/gpu_lengths_util.csv 60 results/gpu_lengths
  writes results/gpu_lengths.pdf, results/gpu_lengths.png, results/gpu_lengths.json
"""
import json
import sys
from datetime import datetime

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, w, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
ts, u, mem = [], [], []
for line in open(src):
    a, b, c = [x.strip() for x in line.split(",")]
    ts.append(datetime.strptime(a, "%Y/%m/%d %H:%M:%S.%f"))
    u.append(float(b))
    mem.append(float(c))
u = np.array(u)
t = np.array([(x - ts[0]).total_seconds() for x in ts])
ma = np.convolve(u, np.ones(w) / w, mode="full")[: len(u)]
ma[: w - 1] = np.cumsum(u[: w - 1]) / np.arange(1, w)
nz = np.flatnonzero(u > 0)
act = u[nz[0] : nz[-1] + 1]
json.dump({"samples": len(u), "duration_s": t[-1], "window_s": w, "util_mean": act.mean(),
           "util_quarters": [q.mean() for q in np.array_split(act, 4)], "mem_max_mib": max(mem)},
          open(out + ".json", "w"), indent=1)

fig, ax = plt.subplots(figsize=(6.4, 4.8))
ax.plot(t / 60, u, color="tab:blue", alpha=0.5, lw=1, label="Raw GPU%")
ax.plot(t / 60, ma, color="red", lw=2, label="Moving Average")
ax.set(title="GPU Usage Over Time", xlabel="Time (min)", ylabel="GPU %", ylim=(-2, 102))
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(out + ".pdf")
fig.savefig(out + ".png", dpi=150)
