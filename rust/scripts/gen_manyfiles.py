"""Test data for node_manyfiles.sh: a run of FILES pod5 files whose reads are visited in random order.

Every read is a copy of one of the port's 28 test reads (pod5/can_reads.pod5, pod5/mod_reads.pod5) under a new read ID
(seed 1), so its signal is real and its alignment in big.sam is valid. The SAM names READS of them in random order, as
a coordinate-sorted BAM does.
Writes <out>/pod5/f<NNN>.pod5, <out>/reads.sam and <out>/reads.index (readID, batch, row, path).

    python gen_manyfiles.py <~/dnascent-port> <out> <files> <reads per file> <reads in the SAM>
"""
import dataclasses, random, sys, uuid
from concurrent.futures import ProcessPoolExecutor
import pod5

port, out, files, per, want = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:6])


def sources():
    s = {}
    for n in ("can_reads", "mod_reads"):
        with pod5.Reader(f"{port}/pod5/{n}.pod5") as r:
            for x in r.reads():
                s[str(x.read_id)] = x.to_read()
    return s


def write(k):
    rng, src, path, rows = random.Random(1000 + k), sources(), f"{out}/pod5/f{k:03d}.pod5", []
    names = sorted(src)
    with pod5.Writer(path) as w:
        for _ in range(per):
            n, u = rng.choice(names), uuid.UUID(int=rng.getrandbits(128), version=4)
            w.add_read(dataclasses.replace(src[n], read_id=u))
            rows.append((str(u), n))
    with pod5.Reader(path) as r:
        order = [str(x.read_id) for x in r.reads()]
        size = r.get_batch(0).num_reads
    src_of = dict(rows)
    return [(u, i // size, i % size, path, src_of[u]) for i, u in enumerate(order)]


if __name__ == "__main__":
    with ProcessPoolExecutor(16) as ex:
        reads = [r for rs in ex.map(write, range(files)) for r in rs]
    with open(f"{out}/reads.index", "w") as f:
        for u, b, i, p, _ in reads:
            f.write(f"{u}\t{b}\t{i}\t{p}\n")
    head, aln = [], {}
    for line in open(f"{port}/big.sam"):
        if line.startswith("@"):
            head.append(line)
        else:
            q, rest = line.split("\t", 1)
            aln.setdefault(q, []).append(rest)
    rng = random.Random(1)
    with open(f"{out}/reads.sam", "w") as f:
        f.writelines(head)
        for u, _, _, _, s in rng.sample([r for r in reads if r[4] in aln], want):
            f.write(u + "\t" + rng.choice(aln[s]))
