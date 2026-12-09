"""Rebuild reference bases covered by reads from SAM SEQ+CIGAR+MD; uncovered bases are N.

Usage: md_reference.py OUT.fa CONTIG LENGTH < reads.sam
"""
import re, sys

out, contig, length = sys.argv[1], sys.argv[2], int(sys.argv[3])
ref = bytearray(b"N" * length)
for line in sys.stdin:
    if line.startswith("@"):
        continue
    f = line.rstrip("\n").split("\t")
    if f[2] != contig:
        continue
    pos, cigar, seq = int(f[3]) - 1, f[5], f[9]
    md = next(t[5:] for t in f[11:] if t.startswith("MD:Z:"))
    # pass 1: ref positions from aligned query bases
    rpos, qpos = pos, 0
    for n, op in re.findall(r"(\d+)([MIDNSHP=X])", cigar):
        n = int(n)
        if op in "M=X":
            ref[rpos:rpos + n] = seq[qpos:qpos + n].encode(); rpos += n; qpos += n
        elif op in "IS":
            qpos += n
        elif op in "DN":
            rpos += n
    # pass 2: MD mismatches and deletions overwrite
    rpos = pos
    for num, dele, mm in re.findall(r"(\d+)|\^([A-Z]+)|([A-Z])", md):
        if num:
            rpos += int(num)
        elif dele:
            ref[rpos:rpos + len(dele)] = dele.encode(); rpos += len(dele)
        else:
            ref[rpos] = ord(mm); rpos += 1
with open(out, "w") as fh:
    fh.write(f">{contig}\n")
    for i in range(0, length, 80):
        fh.write(ref[i:i + 80].decode() + "\n")
