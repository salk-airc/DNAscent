"""Summarize node_container_gpu.sh into one json.

Question: does the DNAscent image (Rust build, run with Apptainer --nv) match the C++ 4.2.1 CPU calls, and does GPU
utilization hold steady over a long detect --GPU run instead of decaying as the C++ 4.2.1 GPU build did?
Reported:
  runs.<run>: ms (wall time of the apptainer/srun command), rc
  compare: compare_detect.py output, container GPU vs C++ CPU on big.sam, tol 1e-5
  long.reads: reads in long.detect; long.copies_differing: reads in long.detect whose header and rows differ from that
    read's block in gpu.detect (big.sam holds each of its 27 reads 25 times; long.sam repeats big.sam K times)
  long.util_quarters: mean nvidia-smi utilization.gpu (%) over each quarter of the samples taken between the first and
    last sample with utilization > 0; long.util_mean: mean over those samples; long.mem_max_mib: max memory.used
Usage (on the node): python3 container_summary.py ~/dnascent-port/container > container_gpu.json
"""
import json, sys

d = sys.argv[1]

def blocks(p):
    out, cur = [], None
    for line in open(p):
        if line.startswith('#'):
            continue
        if line.startswith('>'):
            cur = [line]
            out.append(cur)
        else:
            cur.append(line)
    return out

runs = {}
for l in list(open(f'{d}/runs.tsv'))[1:]:
    n, ms, rc = l.split()
    runs[n] = {'ms': int(ms), 'rc': int(rc)}
ref = {b[0].split()[0]: b for b in blocks(f'{d}/gpu.detect')}
long = blocks(f'{d}/long.detect')
util = [l.split(', ') for l in open(f'{d}/long.util') if l.strip()]
u = [float(r[1]) for r in util]
busy = [i for i, x in enumerate(u) if x > 0]
u = u[busy[0]:busy[-1] + 1]
q = len(u) // 4
out = {
    'runs': runs,
    'compare': json.load(open(f'{d}/compare.json')),
    'long': {
        'reads': len(long),
        'copies_differing': sum(b != ref.get(b[0].split()[0]) for b in long),
        'util_samples': len(u),
        'util_mean': sum(u) / len(u),
        'util_quarters': [sum(u[i * q:(i + 1) * q]) / q for i in range(4)],
        'mem_max_mib': max(float(r[2]) for r in util),
    },
}
print(json.dumps(out, indent=1))
