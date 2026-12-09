"""Write a synthetic DNAscent .detect file with EdU/BrdU fork tracks, for testing forkSense, seeBreaks and meIODy.

Question: do the Rust and C++ ports agree on reads that contain replication forks? The Remora sample has none.

Model (all draws from numpy default_rng(seed)):
  read length L ~ Uniform(min_len, max_len); start ~ Uniform(0, 50e6); strand fwd/rev with p = 0.5.
  thymidine positions: start + cumulative sum of steps ~ Geometric(0.3).
  origins per read ~ Poisson(L / ori_spacing), positions Uniform over the read.
  each origin fires two forks; with order EdU,BrdU a fork at distance d from its origin is
    EdU-labelled for d < edu_len, BrdU-labelled for edu_len <= d < edu_len + brdu_len, unlabelled beyond.
  probabilities: labelled analogue ~ Beta(6, 2), other analogue and unlabelled ~ Beta(1, 12).
Output rows: "pos\tEdU\tBrdU\tkmer" with %f formatting, ascending positions for both strands.

Command: python3 synth_detect.py --seed 7 --reads 400 --out testdata/work/synth/synth.detect --min-len 20000 \
    --max-len 150000 --ori-spacing 60000 --edu-len 3000 --brdu-len 9000
"""
import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--reads", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-len", type=int, required=True)
    ap.add_argument("--max-len", type=int, required=True)
    ap.add_argument("--ori-spacing", type=float, required=True)
    ap.add_argument("--edu-len", type=float, required=True)
    ap.add_argument("--brdu-len", type=float, required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    bases = np.array(list("ACGT"))
    with open(a.out, "w") as f:
        f.write("#Alignment synth.bam\n#Genome synth.fa\n#Index synth.index\n#Threads 1\n#Compute CPU\n#Mode CNN\n"
                "#MappingQuality 20\n#MappingLength 1000\n#SystemStartTime 08/12/2026 00:00:00\n#Software ./\n"
                "#Version 4.2.1\n#Commit e830fe7ba75392dfc0f4f7d4cd89f8509fec86df\n")
        for i in range(a.reads):
            L = int(rng.integers(a.min_len, a.max_len))
            start = int(rng.integers(0, 50_000_000))
            strand = "fwd" if rng.random() < 0.5 else "rev"
            chrom = f"chr{1 + i % 3}"
            pos = start + np.cumsum(rng.geometric(0.3, size=L // 2))
            pos = pos[pos < start + L]
            oris = rng.uniform(start, start + L, size=rng.poisson(L / a.ori_spacing))
            label = np.zeros(len(pos), dtype=int)  # 0 none, 1 EdU, 2 BrdU
            for o in oris:
                d = np.abs(pos - o)
                label[(d >= a.edu_len) & (d < a.edu_len + a.brdu_len) & (label == 0)] = 2
                label[d < a.edu_len] = 1
            hi = rng.beta(6, 2, size=len(pos))
            lo1 = rng.beta(1, 12, size=len(pos))
            lo2 = rng.beta(1, 12, size=len(pos))
            edu = np.where(label == 1, hi, lo1)
            brdu = np.where(label == 2, hi, lo2)
            kmers = rng.integers(0, 4, size=(len(pos), 9))
            kmers[:, 4] = 3
            f.write(f">synth{i:05d} {chrom} {start} {start + L} {strand}\n")
            for p, e, b, k in zip(pos, edu, brdu, kmers):
                f.write(f"{p}\t{e:f}\t{b:f}\t{''.join(bases[k])}\n")


if __name__ == "__main__":
    main()
