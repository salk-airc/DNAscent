"""Build seeBreaks test inputs from synth.detect when the node's C++ forkSense beds are out of reach.

Question: do the C++ and Rust seeBreaks agree on fork beds and a .detect / BAM that cover every
branch (duplicate read IDs, unpaired forks, forks near read ends, short reads, comment lines)?

Inputs: the read headers of synth.detect (">id chr refStart refEnd strand").
Outputs (in OUT_DIR):
  leftForks_DNAscent_forkSense.bed, rightForks_DNAscent_forkSense.bed  9 columns as forkSense writes:
      chr forkStart forkEnd readID refStart refEnd strand querySpan score
  BrdU_DNAscent_forkSense.bed  7 columns: chr segStart segEnd readID refStart refEnd strand
  synth_reads.sam  one record per read: pos = refStart + 1, CIGAR = (refEnd - refStart)M, flag 16 if rev.
Per read, with probabilities from a random.Random(SEED) stream:
  BrdU length = max(1000, round(gauss(9000, 3000))), EdU length 3000;
  a right fork is EdU then BrdU (fork end = BrdU end), a left fork BrdU then EdU (fork start = BrdU start);
  BrdU end lands within 0..600 bp of the read end with p = 0.3 (run-off candidates), else uniformly inside;
  p = 0.05 the read gets forks in both beds (a duplicate ID, excluded by seeBreaks);
  p = 0.05 the fork's leading end is shifted by 1 bp (unpaired with the BrdU segment).
Command: python3 seebreaks_inputs.py <synth.detect> <OUT_DIR>
"""
import random
import sys

SEED = 20261208


def headers(path):
    with open(path, "rb") as f:
        for line in f:
            if line.startswith(b">"):
                rid, chrom, s, e, strand = line.decode().split()
                yield rid, chrom, int(s), int(e), strand


def main(detect, out):
    rng = random.Random(SEED)
    left, right, brdu, sam = [], [], [], []
    chroms = {}
    for rid, chrom, s, e, strand in headers(detect):
        chroms[chrom] = max(chroms.get(chrom, 0), e + 1)
        sam.append(f"{rid}\t{16 if strand == 'rev' else 0}\t{chrom}\t{s + 1}\t60\t{e - s}M\t*\t0\t0\t*\t*")
        length = e - s
        b = max(1000, round(rng.gauss(9000, 3000)))
        edu = 3000
        if b + edu + 100 > length:
            continue
        is_right = rng.random() < 0.5
        near_end = rng.random() < 0.3
        if is_right:
            hi = e - rng.randint(0, 600) if near_end else rng.randint(s + edu + b, e)
            b5, b3 = hi - b, hi
            fork = (b5 - edu, b3)
        else:
            lo = s + rng.randint(0, 600) if near_end else rng.randint(s, e - edu - b)
            b5, b3 = lo, lo + b
            fork = (b5, b3 + edu)
        if rng.random() < 0.05:
            fork = (fork[0] + (0 if is_right else 1), fork[1] + (1 if is_right else 0))
        row = f"{chrom} {fork[0]} {fork[1]} {rid} {s} {e} {strand} {fork[1] - fork[0]} {rng.random():f}"
        (right if is_right else left).append(row)
        if rng.random() < 0.05:
            (left if is_right else right).append(row)
        brdu.append(f"{chrom} {b5} {b3} {rid} {s} {e} {strand}")
    head = "#DetectFile synth.detect\n#Software seebreaks_inputs.py\n"
    for name, rows in (("leftForks", left), ("rightForks", right), ("BrdU", brdu)):
        with open(f"{out}/{name}_DNAscent_forkSense.bed", "w") as f:
            f.write(head + "".join(r + "\n" for r in rows))
    with open(f"{out}/synth_reads.sam", "w") as f:
        f.write("@HD\tVN:1.6\tSO:unsorted\n")
        for c, n in chroms.items():
            f.write(f"@SQ\tSN:{c}\tLN:{n}\n")
        f.write("".join(r + "\n" for r in sam))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
