"""Compare two DNAscent .detect files read by read.

Question: do two detect outputs make the same calls?
Reported (json on stdout): reads_a, reads_b, reads_common, header_mismatch (read header lines that differ),
rows_a, rows_b, coord_mismatch (rows whose coord or k-mer differ), max_abs_diff (max |p_a - p_b| over
EdU and BrdU columns), n_diff_gt_tol (values with |p_a - p_b| > tol), n_str_diff (values whose printed
%f strings differ).
Usage: compare_detect.py A.detect B.detect [tol]
"""
import json, sys

def load(p):
    reads, counts, cur = {}, {}, None
    for line in open(p):
        if line.startswith('#'):
            continue
        if line.startswith('>'):
            rid = line.split()[0][1:]
            idx = counts.get(rid, 0)
            counts[rid] = idx + 1
            cur = (rid, idx)
            reads[cur] = [line.rstrip('\n'), []]
        else:
            reads[cur][1].append(line.rstrip('\n').split('\t'))
    return reads

a, b = load(sys.argv[1]), load(sys.argv[2])
tol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-5
res = dict(reads_a=len(a), reads_b=len(b), reads_common=len(set(a) & set(b)), header_mismatch=0,
           rows_a=sum(len(v[1]) for v in a.values()), rows_b=sum(len(v[1]) for v in b.values()),
           coord_mismatch=0, max_abs_diff=0.0, n_diff_gt_tol=0, n_str_diff=0)
for rid in set(a) & set(b):
    ha, ra = a[rid]; hb, rb = b[rid]
    if ha != hb:
        res['header_mismatch'] += 1
    if len(ra) != len(rb):
        res['coord_mismatch'] += abs(len(ra) - len(rb))
    for x, y in zip(ra, rb):
        if x[0] != y[0] or x[3:] != y[3:]:
            res['coord_mismatch'] += 1
            continue
        for i in (1, 2):
            d = abs(float(x[i]) - float(y[i]))
            res['max_abs_diff'] = max(res['max_abs_diff'], d)
            res['n_diff_gt_tol'] += d > tol
            res['n_str_diff'] += x[i] != y[i]
print(json.dumps(res))
