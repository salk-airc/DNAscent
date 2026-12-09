"""Write a SAM whose alignments keep changing length, to load the GPU the way a real run does.

Question: does detect --GPU keep the GPU busy when nearly every read has a length it has not seen before?
(C++ 4.2.1 with TensorFlow stalls about 10 s on each new input length, which made GPU use ramp up over hours.)

Model: the input's alignments are written K times. In copy c (1..K) each alignment loses t = c mod floor(q / 2)
query bases from its 3' end on the reference (CIGAR end turned into a soft clip), where q is the aligned query length.
SEQ, QUAL and POS are unchanged, so each copy maps the same signal over a shorter reference span.

Command: python3 vary_lengths.py big.sam 400 > varied.sam
"""
import re
import sys

QUERY = set("MIS=X")


def trim(cigar, t):
    ops = [(int(n), o) for n, o in re.findall(r"(\d+)([MIDNSHP=X])", cigar)]
    tail = []
    while ops and ops[-1][1] in "SH":
        tail.insert(0, ops.pop())
    clip = 0
    while t > 0 and ops:
        n, o = ops.pop()
        if o in "DNP":
            continue
        if n <= t:
            clip += n
            t -= n
            continue
        ops.append((n - t, o))
        clip += t
        t = 0
    while ops and ops[-1][1] in "DNIP":
        n, o = ops.pop()
        clip += n if o == "I" else 0
    if tail and tail[0][1] == "S":
        clip += tail.pop(0)[0]
    out = ops + ([(clip, "S")] if clip else []) + tail
    return "".join(f"{n}{o}" for n, o in out)


def aligned_query(cigar):
    return sum(int(n) for n, o in re.findall(r"(\d+)([MIDNSHP=X])", cigar) if o in "M=XI")


def main():
    path, k = sys.argv[1], int(sys.argv[2])
    head, rows = [], []
    for line in open(path):
        (head if line.startswith("@") else rows).append(line.rstrip("\n").split("\t"))
    out = sys.stdout
    for h in head:
        out.write("\t".join(h) + "\n")
    for c in range(1, k + 1):
        for r in rows:
            q = aligned_query(r[5])
            t = c % (q // 2)
            new = trim(r[5], t)
            assert sum(int(n) for n, o in re.findall(r"(\d+)([MIDNSHP=X])", new) if o in QUERY) == \
                sum(int(n) for n, o in re.findall(r"(\d+)([MIDNSHP=X])", r[5]) if o in QUERY), (r[5], t, new)
            out.write("\t".join(r[:5] + [new] + r[6:]) + "\n")


if __name__ == "__main__":
    main()
