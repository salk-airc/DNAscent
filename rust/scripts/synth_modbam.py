"""Turn a synthetic .detect file into an equivalent SAM with DNAscent modBAM tags, to test forkSense's modBAM path.

Question: do C++ and Rust forkSense agree on modBAM input that contains forks?
Per read (start S, end E, strand from the .detect header):
  reference span [S, E); CIGAR repeats the 2000 bp block "995M 5D 1000M 3I" (the last block is cut to fit),
  so query and reference coordinates differ; SEQ is 'T' at called positions, 'A' elsewhere; FLAG 16 for rev.
  a call at reference position p on an M base gets query index q(p); calls on deleted bases are dropped.
  For rev reads q is counted from the read's 5' end (q = qlen - 1 - SEQ index), as DNAscent detect writes MM.
  MM = "N+b?,d1,d2,...;N+e?,d1,d2,...;" with d_i = q_i - q_{i-1} - 1 (q_0 = -1) over ascending q,
  ML = floor(BrdU*255) for all calls, then floor(EdU*255) for all calls (DNAscent's writer layout).
Command: python3 synth_modbam.py testdata/work/synth/synth.detect testdata/work/synth/synth.sam
"""
import sys


def cigar_ops(length):
    ops, left = [], length
    pattern = [(995, "M"), (5, "D"), (1000, "M"), (3, "I")]
    while left > 0:
        for n, op in pattern:
            if op in "MD":
                n = min(n, left)
                if n == 0:
                    break
                left -= n
            ops.append((n, op))
            if left == 0:
                break
    while ops and ops[-1][1] in "DI":
        if ops[-1][1] == "D":
            ops[-2:] = [(ops[-2][0] + ops[-1][0], "M")] if ops[-2][1] == "M" else ops[-2:]
        ops = ops[:-1] if ops[-1][1] == "I" else ops
        if ops[-1][1] == "M":
            break
    return ops


def emit(out, name, chrom, start, end, strand, calls):
    ops = cigar_ops(end - start)
    ref2q, q, r = {}, 0, start
    for n, op in ops:
        if op == "M":
            for i in range(n):
                ref2q[r + i] = q + i
            q += n
            r += n
        elif op == "D":
            r += n
        else:
            q += n
    seq = ["A"] * q
    on_seq = [(ref2q[p], e, b) for p, e, b in calls if p in ref2q]
    for qi, _, _ in on_seq:
        seq[qi] = "T"
    if strand == "rev":
        on_seq = [(q - 1 - qi, e, b) for qi, e, b in on_seq]
    kept = sorted(on_seq)
    deltas, prev = [], -1
    for qi, _, _ in kept:
        deltas.append(str(qi - prev - 1))
        prev = qi
    d = "".join("," + x for x in deltas)
    mm = f"N+b?{d};N+e?{d};"
    ml = [int(b * 255) for _, _, b in kept] + [int(e * 255) for _, e, _ in kept]
    flag = 16 if strand == "rev" else 0
    cig = "".join(f"{n}{op}" for n, op in ops)
    mlstr = "ML:B:C" + "".join("," + str(x) for x in ml) if ml else "ML:B:C"
    out.write(f"{name}\t{flag}\t{chrom}\t{start + 1}\t60\t{cig}\t*\t0\t0\t{''.join(seq)}\t*\tMM:Z:{mm}\t{mlstr}\n")


def main():
    src, dst = sys.argv[1], sys.argv[2]
    with open(dst, "w") as out:
        out.write("@HD\tVN:1.6\tSO:unknown\n")
        for c in ("chr1", "chr2", "chr3"):
            out.write(f"@SQ\tSN:{c}\tLN:60000000\n")
        cur, calls = None, []
        for line in open(src):
            if line.startswith("#"):
                continue
            if line.startswith(">"):
                if cur:
                    emit(out, *cur, calls)
                f = line[1:].split()
                cur, calls = (f[0], f[1], int(f[2]), int(f[3]), f[4]), []
            else:
                p, e, b, _ = line.split("\t")
                calls.append((int(p), float(e), float(b)))
        if cur:
            emit(out, *cur, calls)


if __name__ == "__main__":
    main()
