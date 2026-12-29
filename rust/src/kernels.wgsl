// Optimized WGSL kernels for the wgpu backend (src/webgpu.rs):
// - Folded BatchNorm (weights and biases carry BN scale/offset)
// - Cooperative 16-threads-per-row gru_embed (zero thread-private 48-float arrays / register spills)
// - Shared-memory tiled 64x64 dwconv (reads each input row once instead of `taps` times)
// - Halo-reusing multi-tap conv (k0 outer, t inner: loads input halo once per k0 instead of `taps` times)
struct Prm { a: u32, b: u32, c: u32, m: u32, n: u32, k: u32, f: u32, g: u32 }
@group(0) @binding(0) var<uniform> p: Prm;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> inp: array<u32>;
@group(0) @binding(3) var<storage, read> src: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst: array<f32>;

// batch input layout (ROWS = 65536 rows): signal [ROWS, 20] as f32 bits, then core, res, valid
const CORE: u32 = 1310720u;
const RES: u32 = 1376256u;
const VALID: u32 = 1441792u;

fn tanh_fast(a: f32) -> f32 {
    let x = clamp(a, -7.905311, 7.905311);
    let x2 = x * x;
    var q0 = x2 * -2.7607685e-16 + 2.0001879e-13;
    q0 = x2 * q0 + -8.6046715e-11;
    q0 = x2 * q0 + 5.122297e-8;
    q0 = x2 * q0 + 1.4857224e-5;
    q0 = x2 * q0 + 6.3726193e-4;
    q0 = x2 * q0 + 4.8935246e-3;
    q0 = q0 * x;
    var d = x2 * 1.1982584e-6 + 1.1853471e-4;
    d = x2 * d + 2.2684346e-3;
    d = x2 * d + 4.893525e-3;
    return select(q0 / d, a, abs(a) < 0.0004);
}
fn sigm(x: f32) -> f32 { return 0.5 * tanh_fast(0.5 * x) + 0.5; }

// Cooperative gru_embed: 16 threads per row (16 rows per 256-thread workgroup).
// Each thread holds 1 unit of h1 and h2 in workgroup memory, eliminating 48-float private register spills.
const NP: u32 = 2544u;
const HID: u32 = 16u;
const GRU_ROWS: u32 = 16u;
var<workgroup> gru_w: array<f32, 2544>;
var<workgroup> gru_sig: array<f32, 320>;  // 16 * 20
var<workgroup> gru_h1: array<f32, 256>;   // 16 * 16
var<workgroup> gru_h2: array<f32, 256>;   // 16 * 16

@compute @workgroup_size(256)
fn gru_embed(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    for (var i = li; i < NP; i += 256u) { gru_w[i] = w[p.b + i]; }
    let r0 = wid.x * GRU_ROWS;
    let rem_rows = select(0u, min(GRU_ROWS, p.m - r0), r0 < p.m);
    let total_sig = rem_rows * 20u;
    for (var i = li; i < total_sig; i += 256u) {
        gru_sig[i] = bitcast<f32>(inp[r0 * 20u + i]);
    }
    gru_h1[li] = 0.0;
    gru_h2[li] = 0.0;
    workgroupBarrier();

    let row_local = li >> 4u;
    let lane = li & 15u;
    let r = r0 + row_local;
    let in_bounds = r < p.m;
    let is_valid = in_bounds && (inp[VALID + r] != 0u);
    let row_off = row_local * 16u;

    for (var t = 0u; t < 20u; t++) {
        var next_h1 = gru_h1[li];
        var v = 0.0;
        if (is_valid) {
            v = gru_sig[row_local * 20u + t];
            if (v != 0.0) {
                var rz = gru_w[96u + lane];
                var rr = gru_w[96u + HID + lane];
                var rh = gru_w[96u + 2u * HID + lane];
                for (var j = 0u; j < HID; j++) {
                    let hj = gru_h1[row_off + j];
                    let uo = 144u + j * 48u + lane;
                    rz += hj * gru_w[uo];
                    rr += hj * gru_w[uo + HID];
                    rh += hj * gru_w[uo + 2u * HID];
                }
                let z = sigm((v * gru_w[lane] + gru_w[48u + lane]) + rz);
                let g = sigm((v * gru_w[HID + lane] + gru_w[48u + HID + lane]) + rr);
                let hh = tanh_fast((v * gru_w[2u * HID + lane] + gru_w[48u + 2u * HID + lane]) + g * rh);
                next_h1 = z * next_h1 + (1.0 - z) * hh;
            }
        }
        workgroupBarrier();
        gru_h1[li] = next_h1;
        workgroupBarrier();

        var next_h2 = gru_h2[li];
        if (is_valid && v != 0.0) {
            var xz = gru_w[1680u + lane];
            var xr = gru_w[1680u + HID + lane];
            var xh = gru_w[1680u + 2u * HID + lane];
            var rz2 = gru_w[1728u + lane];
            var rr2 = gru_w[1728u + HID + lane];
            var rh2 = gru_w[1728u + 2u * HID + lane];
            for (var j = 0u; j < HID; j++) {
                let xj = gru_h1[row_off + j];
                let hj = gru_h2[row_off + j];
                let wo = j * 48u + lane;
                xz += xj * gru_w[912u + wo];
                xr += xj * gru_w[912u + wo + HID];
                xh += xj * gru_w[912u + wo + 2u * HID];
                rz2 += hj * gru_w[1776u + wo];
                rr2 += hj * gru_w[1776u + wo + HID];
                rh2 += hj * gru_w[1776u + wo + 2u * HID];
            }
            let z2 = sigm(xz + rz2);
            let g2 = sigm(xr + rr2);
            let hh2 = tanh_fast(xh + g2 * rh2);
            next_h2 = z2 * next_h2 + (1.0 - z2) * hh2;
        }
        workgroupBarrier();
        gru_h2[li] = next_h2;
        workgroupBarrier();
    }

    if (!in_bounds) { return; }
    let xo = r * 64u;
    if (!is_valid) {
        dst[xo + lane] = 0.0;
        dst[xo + 16u + lane] = 0.0;
        dst[xo + 32u + lane] = 0.0;
        dst[xo + 48u + lane] = 0.0;
        return;
    }
    let c = inp[CORE + r];
    let e = inp[RES + r];
    dst[xo + lane] = w[p.c + c * 32u + lane];
    dst[xo + 16u + lane] = w[p.c + c * 32u + 16u + lane];
    dst[xo + 32u + lane] = w[p.g + e * 16u + lane];
    dst[xo + 48u + lane] = gru_h2[li];
}

// Shared-memory tiled 1D depthwise conv: 64 rows x 64 channels per 256-thread workgroup.
// p.b: dw [k, c], p.m: rows, p.n: c (multiple of 64), p.k: taps (<= 17).
var<workgroup> DwX: array<f32, 5120>;  // 80 * 64
var<workgroup> DwW: array<f32, 1088>;  // 17 * 64
@compute @workgroup_size(256)
fn dwconv(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let m0 = i32(wid.y * 64u);
    let k0 = wid.x * 64u;
    let taps = p.k;
    let pad = i32((taps - 1u) / 2u);
    let halo = 64u + taps - 1u;

    for (var i = li; i < halo * 64u; i += 256u) {
        let r = i >> 6u;
        let ch = i & 63u;
        let q = m0 - pad + i32(r);
        var v = 0.0;
        if (q >= 0 && q < i32(p.m)) { v = src[u32(q) * p.n + k0 + ch]; }
        DwX[i] = v;
    }
    for (var i = li; i < taps * 64u; i += 256u) {
        let t = i >> 6u;
        let ch = i & 63u;
        DwW[i] = w[p.b + t * p.n + k0 + ch];
    }
    workgroupBarrier();

    let ch = li & 63u;
    let r_base = li >> 6u;  // 0..3 -> 16 rows per thread
    for (var step = 0u; step < 16u; step++) {
        let r = r_base + step * 4u;
        let q = u32(m0) + r;
        if (q >= p.m) { continue; }
        var acc = 0.0;
        for (var t = 0u; t < taps; t++) {
            acc += DwX[(r + t) * 64u + ch] * DwW[t * 64u + ch];
        }
        dst[q * p.n + k0 + ch] = acc;
    }
}

// 64 features -> softmax over 3 classes. p.b: w [64, 3], p.c: b, p.m: rows
@compute @workgroup_size(128)
fn dense_softmax(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let r = wid.x * 128u + li;
    if (r >= p.m) { return; }
    var l0 = w[p.c];
    var l1 = w[p.c + 1u];
    var l2 = w[p.c + 2u];
    for (var c = 0u; c < 64u; c++) {
        let v = src[r * 64u + c];
        l0 += v * w[p.b + c * 3u];
        l1 += v * w[p.b + c * 3u + 1u];
        l2 += v * w[p.b + c * 3u + 2u];
    }
    let m = max(max(l0, l1), l2);
    let e0 = exp(l0 - m);
    let e1 = exp(l1 - m);
    let e2 = exp(l2 - m);
    let t = e0 + e1 + e2;
    dst[r * 3u] = e0 / t;
    dst[r * 3u + 1u] = e1 / t;
    dst[r * 3u + 2u] = e2 / t;
}

// Halo-reusing multi-tap 1D conv (BM=64, BN=64, BK=16, 4x4 per thread, folded BN bias).
// Outer loop over k0 loads [64 + taps - 1, 16] halo ONCE per k0 tile instead of `taps` times.
// p.b: W [taps, K, N], p.a: b, p.m: rows, p.n: N (mult of 64), p.k: K (mult of 16), p.f: taps | (act<<8) | (res<<9).
var<workgroup> As: array<f32, 1344>;  // [16][84] (64 + 17 - 1 = 80, padded to 84)
var<workgroup> Bs: array<f32, 1024>;  // [16][64]
@compute @workgroup_size(256)
fn conv(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let tx = li & 15u;
    let ty = li >> 4u;
    let m0 = wid.y * 64u;
    let n0 = wid.x * 64u;
    let taps = p.f & 255u;
    let pad = i32((taps - 1u) / 2u);
    let halo = 64u + taps - 1u;
    let tap_stride = p.k * p.n;
    var acc: array<f32, 16>;
    for (var i = 0u; i < 16u; i++) { acc[i] = 0.0; }

    for (var k0 = 0u; k0 < p.k; k0 += 16u) {
        let total_a = halo * 16u;
        for (var i = li; i < total_a; i += 256u) {
            let r = i >> 4u;
            let c = i & 15u;
            let q = i32(m0) - pad + i32(r);
            var v = 0.0;
            if (q >= 0 && q < i32(p.m)) { v = src[u32(q) * p.k + k0 + c]; }
            As[c * 84u + r] = v;
        }
        for (var t = 0u; t < taps; t++) {
            let bo = p.b + t * tap_stride;
            for (var i = li; i < 1024u; i += 256u) {
                let r = i >> 6u;
                let c = i & 63u;
                Bs[r * 64u + c] = w[bo + (k0 + r) * p.n + n0 + c];
            }
            workgroupBarrier();
            let row_off = t + ty * 4u;
            for (var k = 0u; k < 16u; k++) {
                let a0 = As[k * 84u + row_off];
                let a1 = As[k * 84u + row_off + 1u];
                let a2 = As[k * 84u + row_off + 2u];
                let a3 = As[k * 84u + row_off + 3u];
                let b0 = Bs[k * 64u + tx * 4u];
                let b1 = Bs[k * 64u + tx * 4u + 1u];
                let b2 = Bs[k * 64u + tx * 4u + 2u];
                let b3 = Bs[k * 64u + tx * 4u + 3u];
                acc[0] += a0 * b0; acc[1] += a0 * b1; acc[2] += a0 * b2; acc[3] += a0 * b3;
                acc[4] += a1 * b0; acc[5] += a1 * b1; acc[6] += a1 * b2; acc[7] += a1 * b3;
                acc[8] += a2 * b0; acc[9] += a2 * b1; acc[10] += a2 * b2; acc[11] += a2 * b3;
                acc[12] += a3 * b0; acc[13] += a3 * b1; acc[14] += a3 * b2; acc[15] += a3 * b3;
            }
            workgroupBarrier();
        }
    }

    for (var i = 0u; i < 4u; i++) {
        let r = m0 + ty * 4u + i;
        if (r >= p.m) { continue; }
        let o = r * p.n + n0 + tx * 4u;
        let live = inp[VALID + r] != 0u;
        for (var j = 0u; j < 4u; j++) {
            let ch = n0 + tx * 4u + j;
            var v = 0.0;
            if (live) {
                v = acc[i * 4u + j] + w[p.a + ch];
                if ((p.f & 512u) != 0u) {
                    v = tanh_fast(dst[o + j] + v);
                } else if ((p.f & 256u) != 0u) {
                    v = tanh_fast(v);
                }
            }
            dst[o + j] = v;
        }
    }
}
