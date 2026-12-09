"""Compare two DNAscent .trainCNN files read by read (line order between reads follows thread completion).

Question: do two trainCNN outputs hold the same reads with the same rows?
Reported (json on stdout): reads_a, reads_b, reads_common (reads keyed by their full header line), rows (row
pairs compared), row_count_mismatch (sum over common reads of |rows_a - rows_b|), max_abs_diff (max |x_a - x_b|
over numeric fields), n_diff_gt_tol (numeric fields with |x_a - x_b| > tol), n_text_diff (non-numeric fields
that differ, plus rows with a different field count).
Usage: compare_traincnn.py A.trainCNN B.trainCNN [tol]
"""
import json, sys

def load(p):
    reads, cur = {}, None
    for line in open(p):
        if line.startswith('#'):
            continue
        if line.startswith('>'):
            cur = line.rstrip('\n')
            reads[cur] = []
        else:
            reads[cur].append(line.split())
    return reads

def num(s):
    try:
        return float(s)
    except ValueError:
        return None

a, b = load(sys.argv[1]), load(sys.argv[2])
tol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-5
common = set(a) & set(b)
res = dict(reads_a=len(a), reads_b=len(b), reads_common=len(common), rows=0, row_count_mismatch=0,
           max_abs_diff=0.0, n_diff_gt_tol=0, n_text_diff=0)
for k in common:
    res['row_count_mismatch'] += abs(len(a[k]) - len(b[k]))
    for x, y in zip(a[k], b[k]):
        res['rows'] += 1
        res['n_text_diff'] += len(x) != len(y)
        for u, v in zip(x, y):
            fu, fv = num(u), num(v)
            if fu is None or fv is None:
                res['n_text_diff'] += u != v
                continue
            d = abs(fu - fv)
            res['max_abs_diff'] = max(res['max_abs_diff'], d)
            res['n_diff_gt_tol'] += d > tol
print(json.dumps(res))
