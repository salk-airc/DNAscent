"""Summarize the C++ DNAscent GPU tests (node_gpu_bench.sh, node_gpu_detect.sh) into one json.

Question: why does C++ detect --GPU leave the GPU mostly idle, and does TF_CUDNN_USE_AUTOTUNE=0 fix it without changing calls?
Reported:
  bench.<run>: first_ms (first TF_SessionRun), mean_ms (mean of later calls), calls, mean_util (mean nvidia-smi utilization.gpu %)
  detect.<run>_<can|mod>: wall_s (last minus first nvidia-smi timestamp), mean_util
  compare.<a>:<b>_<k>: compare_detect.py output for those two .detect files, tol 1e-4
Usage (on the node, from ~/dnascent-port): python3 gpu_summary.py gpu > gpu_autotune.json
"""
import json, os, subprocess, sys
from datetime import datetime

d = sys.argv[1]

def util(p):
    rows = [l.split(', ') for l in open(p) if l.strip()]
    t = [datetime.strptime(r[0], '%Y/%m/%d %H:%M:%S.%f') for r in rows]
    u = [float(r[1].split()[0]) for r in rows]
    return (t[-1] - t[0]).total_seconds(), sum(u) / len(u)

out = {'bench': {}, 'detect': {}, 'compare': {}}
for n in ['same', 'novel_partial', 'noat']:
    ms = [float(l.split('\t')[2]) for l in open(f'{d}/{n}.tsv')]
    out['bench'][n] = {'calls': len(ms), 'first_ms': ms[0], 'mean_ms': sum(ms[1:]) / (len(ms) - 1), 'mean_util': util(f'{d}/{n}.util')[1]}
e = f'{d}/e2e'
for r in ['cpu', 'gpu_shipped', 'gpu_shipped2', 'gpu_env', 'gpu_fixed']:
    for k in ['can', 'mod']:
        w, u = util(f'{e}/{r}_{k}.util')
        out['detect'][f'{r}_{k}'] = {'wall_s': w, 'mean_util': u}
for a, b in [('cpu', 'gpu_shipped'), ('gpu_shipped', 'gpu_shipped2'), ('gpu_shipped', 'gpu_env'), ('gpu_env', 'gpu_fixed'), ('cpu', 'gpu_fixed')]:
    for k in ['can', 'mod']:
        r = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), 'compare_detect.py'), f'{e}/{a}_{k}.detect', f'{e}/{b}_{k}.detect', '1e-4'], capture_output=True, text=True, check=True)
        out['compare'][f'{a}:{b}_{k}'] = json.loads(r.stdout)
json.dump(out, sys.stdout, indent=1)
