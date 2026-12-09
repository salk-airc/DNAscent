"""List tensors in a TF checkpoint index (key, dtype, shape, offset, size). Usage: list_ckpt.py variables.index"""
import struct, sys
d = open(sys.argv[1], 'rb').read()
def vi(b, p):
    r = s = 0
    while True:
        x = b[p]; p += 1; r |= (x & 0x7f) << s; s += 7
        if x < 0x80: return r, p
foot = d[-48:]
p = 0
_, p = vi(foot, p); _, p = vi(foot, p); io, p = vi(foot, p); isz, p = vi(foot, p)
def block(off, size):
    b = d[off:off + size]
    nr = struct.unpack('<I', b[-4:])[0]; end = len(b) - 4 - 4 * nr
    p = 0; key = b''; out = []
    while p < end:
        sh, p = vi(b, p); ns, p = vi(b, p); vl, p = vi(b, p)
        key = key[:sh] + b[p:p + ns]; p += ns; out.append((key, b[p:p + vl])); p += vl
    return out
def parse(v):
    p = 0; f = {}
    while p < len(v):
        t, p = vi(v, p); fn, wt = t >> 3, t & 7
        if wt == 0: x, p = vi(v, p)
        elif wt == 2: l, p = vi(v, p); x = v[p:p + l]; p += l
        elif wt == 5: x = v[p:p + 4]; p += 4
        elif wt == 1: x = v[p:p + 8]; p += 8
        f.setdefault(fn, []).append(x)
    return f
for k, v in block(io, isz):
    o, q = vi(v, 0); s, q = vi(v, q)
    for key, val in block(o, s):
        f = parse(val)
        dims = [parse(dm).get(1, [0])[0] for dm in parse(f[2][0]).get(2, [])] if 2 in f else []
        print(key.decode(), f.get(1, [0])[0], dims, f.get(4, [0])[0], f.get(5, [0])[0], sep='\t')
