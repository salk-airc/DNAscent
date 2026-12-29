#!/usr/bin/env python3
"""Convert DNAscent's TF 2.4 SavedModel into a 7.3 MB safetensors file (zero TF dependency)."""

import json
import struct
import sys
from pathlib import Path

BN_EPS = 0.001
HID = 16


def varint(buf: bytes, pos: int) -> tuple[int, int]:
    r, s = 0, 0
    while True:
        x = buf[pos]
        pos += 1
        r |= (x & 0x7F) << s
        s += 7
        if x < 0x80:
            return r, pos


def proto_fields(v: bytes) -> list[tuple[int, int, int, bytes]]:
    out, p = [], 0
    while p < len(v):
        t, p = varint(v, p)
        f, wt = t >> 3, t & 7
        if wt == 0:
            x, p = varint(v, p)
            out.append((f, wt, x, b""))
        elif wt == 1:
            out.append((f, wt, 0, v[p : p + 8]))
            p += 8
        elif wt == 2:
            l, p = varint(v, p)
            out.append((f, wt, 0, v[p : p + l]))
            p += l
        elif wt == 5:
            out.append((f, wt, 0, v[p : p + 4]))
            p += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wt}")
    return out


def sstable_block(d: bytes, off: int, size: int) -> list[tuple[bytes, bytes]]:
    assert d[off + size] == 0, "compressed checkpoint blocks are not supported"
    b = d[off : off + size]
    nr = struct.unpack_from("<I", b, len(b) - 4)[0]
    end = len(b) - 4 - 4 * nr
    p, key, out = 0, bytearray(), []
    while p < end:
        shared, p = varint(b, p)
        non_shared, p = varint(b, p)
        vlen, p = varint(b, p)
        del key[shared:]
        key.extend(b[p : p + non_shared])
        p += non_shared
        out.append((bytes(key), b[p : p + vlen]))
        p += vlen
    return out


def open_checkpoint(model_dir: Path) -> tuple[dict[str, tuple[list[int], int, int]], bytes]:
    d = (model_dir / "variables" / "variables.index").read_bytes()
    foot = d[-48:]
    assert struct.unpack_from("<Q", foot, 40)[0] == 0xDB4775248B80FB57
    p = 0
    _, p = varint(foot, p)
    _, p = varint(foot, p)
    io, p = varint(foot, p)
    isz, p = varint(foot, p)
    entries = {}
    for _, handle in sstable_block(d, io, isz):
        q = 0
        o, q = varint(handle, q)
        s, q = varint(handle, q)
        for key, val in sstable_block(d, o, s):
            dtype, dims, offset, size = 0, [], 0, 0
            for f, _, x, bs in proto_fields(val):
                if f == 1:
                    dtype = x
                elif f == 2:
                    for g, _, _, dim in proto_fields(bs):
                        if g == 2:
                            sz = next((e[2] for e in proto_fields(dim) if e[0] == 1), 0)
                            dims.append(sz)
                elif f == 4:
                    offset = x
                elif f == 5:
                    size = x
            if dtype == 1:
                entries[key.decode("utf-8")] = (dims, offset, size)
    data = (model_dir / "variables" / "variables.data-00000-of-00001").read_bytes()
    return entries, data


def pb_varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n > 0:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def find_f64_const(pb: bytes, rows: int, cols: int) -> bytes:
    def dim(v: int) -> bytes:
        inner = b"\x08" + pb_varint(v)
        return b"\x12" + pb_varint(len(inner)) + inner

    shape = dim(rows) + dim(cols)
    n = rows * cols * 8
    pat = b"\x08\x02\x12" + pb_varint(len(shape)) + shape + b"\x22" + pb_varint(n)
    idx = pb.find(pat)
    if idx < 0:
        raise ValueError(f"saved_model.pb missing float64 [{rows},{cols}] constant")
    raw = pb[idx + len(pat) : idx + len(pat) + n]
    vals = struct.unpack(f"<{rows * cols}d", raw)
    return struct.pack(f"<{rows * cols}f", *vals)


def write_safetensors(out_path: Path, tensors: dict[str, tuple[list[int], bytes]], metadata: dict[str, str]) -> None:
    header: dict[str, object] = {"__metadata__": metadata}
    payload = bytearray()
    for name, (shape, raw) in tensors.items():
        n_elem = 1
        for d in shape:
            n_elem *= d
        assert len(raw) == n_elem * 4, f"{name}: {len(raw)} != {n_elem * 4}"
        start = len(payload)
        payload.extend(raw)
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [start, len(payload)]}
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hb) % 8)) % 8
    hb += b" " * pad
    with out_path.open("wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(payload)


def main() -> None:
    model_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "dnn_models" / "detect_model_BrdUEdU_DNAr10_4_1"
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else model_dir / "model.safetensors"
    entries, data = open_checkpoint(model_dir)
    pb = (model_dir / "saved_model.pb").read_bytes()

    def get(key: str, shape: list[int]) -> bytes:
        full = f"{key}/.ATTRIBUTES/VARIABLE_VALUE"
        dims, off, size = entries[full]
        assert dims == shape, f"{full}: {dims} != {shape}"
        return data[off : off + size]

    def layer(n: int, name: str, shape: list[int]) -> bytes:
        return get(f"layer_with_weights-{n}/{name}", shape)

    tensors: dict[str, tuple[list[int], bytes]] = {}
    tensors["emb_core"] = ([1025, 32], find_f64_const(pb, 1025, 32))
    tensors["emb_res"] = ([257, 16], find_f64_const(pb, 257, 16))

    for idx, (base, din) in enumerate([(0, 1), (3, HID)], start=1):
        tensors[f"gru{idx}.w"] = ([din, 3 * HID], get(f"trainable_variables/{base}", [din, 3 * HID]))
        tensors[f"gru{idx}.u"] = ([HID, 3 * HID], get(f"trainable_variables/{base + 1}", [HID, 3 * HID]))
        b = get(f"trainable_variables/{base + 2}", [2, 3 * HID])
        half = 3 * HID * 4
        tensors[f"gru{idx}.bi"] = ([3 * HID], b[:half])
        tensors[f"gru{idx}.br"] = ([3 * HID], b[half:])

    def add_bn(prefix: str, n: int, c: int) -> None:
        for field in ("gamma", "beta", "moving_mean", "moving_variance"):
            tensors[f"{prefix}.{field}"] = ([c], layer(n, field, [c]))

    def add_conv(prefix: str, n: int, k: int, cin: int, cout: int) -> None:
        tensors[f"{prefix}.w"] = ([k, cin, cout], layer(n, "kernel", [k, cin, cout]))
        tensors[f"{prefix}.b"] = ([cout], layer(n, "bias", [cout]))

    def add_sep(prefix: str, n: int, k: int, cin: int, cout: int) -> None:
        tensors[f"{prefix}.dw"] = ([k, cin], layer(n, "depthwise_kernel", [k, cin, 1]))
        tensors[f"{prefix}.pw"] = ([cin, cout], layer(n, "pointwise_kernel", [1, cin, cout]))
        tensors[f"{prefix}.b"] = ([cout], layer(n, "bias", [cout]))

    n = 2
    add_conv("conv1", n, 3, 64, 64)
    add_bn("conv1.bn", n + 1, 64)
    n += 2
    for bi, (k, cin, cout) in enumerate([(5, 64, 64), (5, 64, 64), (9, 64, 128), (9, 128, 128), (17, 128, 256)]):
        for s in range(5):
            ci = cin if s == 0 else cout
            add_sep(f"block{bi}.sep{s}", n, k, ci, cout)
            add_bn(f"block{bi}.sep{s}.bn", n + 1, cout)
            n += 2
        add_sep(f"block{bi}.sep5", n, k, cout, cout)
        add_conv(f"block{bi}.short", n + 1, k, cin, cout)
        add_bn(f"block{bi}.sep5.bn", n + 2, cout)
        add_bn(f"block{bi}.short.bn", n + 3, cout)
        n += 4

    add_conv("conv2", n, 3, 256, 256)
    add_bn("conv2.bn", n + 1, 256)
    add_conv("conv3", n + 2, 3, 256, 128)
    add_bn("conv3.bn", n + 3, 128)
    add_conv("conv4", n + 4, 3, 128, 64)
    assert n + 4 == 78

    tensors["dense.w"] = ([64, 3], get("trainable_variables/190", [64, 3]))
    tensors["dense.b"] = ([3], get("trainable_variables/191", [3]))

    write_safetensors(
        out_path,
        tensors,
        {"arch": "dnascent_v4_cnn", "format_version": "1", "bn_eps": str(BN_EPS)},
    )
    total_params = sum(len(raw) // 4 for _, raw in tensors.values())
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB, {len(tensors)} tensors, {total_params:,} params)")


if __name__ == "__main__":
    main()
