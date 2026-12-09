"""Compare the MM/ML base-modification tags of two BAM files record by record.

Question: does the Rust detect write the same modBAM as the C++ detect?
Reported (json on stdout): records_a, records_b, header_equal, core_equal (records whose bytes outside
the MM/ML tags are equal), mm_equal (records with identical MM strings), ml_values (total ML entries),
ml_diff (entries that differ), ml_max_abs_diff (max |ML_a - ML_b|).
Usage: compare_modbam.py A.bam B.bam
"""
import gzip, json, struct, sys

def records(path):
    d = gzip.open(path).read()
    assert d[:4] == b'BAM\1'
    p = 4
    lt = struct.unpack_from('<i', d, p)[0]; header = d[p + 4:p + 4 + lt]; p += 4 + lt
    nref = struct.unpack_from('<i', d, p)[0]; p += 4
    for _ in range(nref):
        ln = struct.unpack_from('<i', d, p)[0]; p += 8 + ln
    out = []
    while p < len(d):
        bs = struct.unpack_from('<i', d, p)[0]
        rec = d[p + 4:p + 4 + bs]; p += 4 + bs
        lname, ncig, lseq = rec[8], struct.unpack_from('<H', rec, 12)[0], struct.unpack_from('<i', rec, 16)[0]
        q = 32 + lname + 4 * ncig + (lseq + 1) // 2 + lseq
        core, tags = rec[:q], {}
        other = b''
        while q < len(rec):
            tag, t = rec[q:q + 2], chr(rec[q + 2]); start = q; q += 3
            if t in 'AcC': q += 1
            elif t in 'sS': q += 2
            elif t in 'iIf': q += 4
            elif t in 'ZH': q = rec.index(b'\0', q) + 1
            elif t == 'B':
                st, n = chr(rec[q]), struct.unpack_from('<i', rec, q + 1)[0]
                q += 5 + n * {'c': 1, 'C': 1, 's': 2, 'S': 2, 'i': 4, 'I': 4, 'f': 4}[st]
            if tag in (b'MM', b'ML'): tags[tag] = rec[start:q]
            else: other += rec[start:q]
        out.append((core + other, tags))
    return header, out

ha, a = records(sys.argv[1]); hb, b = records(sys.argv[2])
res = dict(records_a=len(a), records_b=len(b), header_equal=ha == hb, core_equal=0, mm_equal=0, ml_values=0, ml_diff=0, ml_max_abs_diff=0)
for (ca, ta), (cb, tb) in zip(a, b):
    res['core_equal'] += ca == cb
    res['mm_equal'] += ta.get(b'MM') == tb.get(b'MM')
    la, lb = ta.get(b'ML', b'')[8:], tb.get(b'ML', b'')[8:]
    res['ml_values'] += len(la)
    for x, y in zip(la, lb):
        res['ml_diff'] += x != y
        res['ml_max_abs_diff'] = max(res['ml_max_abs_diff'], abs(x - y))
    res['ml_diff'] += abs(len(la) - len(lb))
print(json.dumps(res))
