// WGSL port of src/kernels.cu for the wgpu backend (src/webgpu.rs). Every kernel binds the same five resources:
// per-dispatch parameters, all weights in one buffer, the packed batch input, one activation buffer read and one written.
struct Prm { a: u32, b: u32, c: u32, m: u32, n: u32, k: u32, f: u32, g: u32 }
@group(0) @binding(0) var<uniform> p: Prm;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> inp: array<u32>;
@group(0) @binding(3) var<storage, read> src: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst: array<f32>;

// batch input layout (ROWS = 65536 rows): signal [ROWS, 20] as f32 bits, then core, res and valid, one u32 per row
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

// index of this invocation over a 1D range dispatched as a 2D grid of 256-wide workgroups
fn flat(wid: vec3<u32>, nwg: vec3<u32>, lid: u32) -> u32 { return (wid.y * nwg.x + wid.x) * 256u + lid; }

// two stacked GRUs over each row's 20 signal steps plus the k-mer embeddings -> 64 features. p.b: GRU weights,
// p.c: core embedding, p.g: res embedding, p.m: rows
const NP: u32 = 2544u;
const HID: u32 = 16u;
var<workgroup> s: array<f32, 2544>;
@compute @workgroup_size(128)
fn gru_embed(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    for (var i = li; i < NP; i += 128u) { s[i] = w[p.b + i]; }
    workgroupBarrier();
    let r = wid.x * 128u + li;
    if (r >= p.m) { return; }
    let xo = r * 64u;
    if (inp[VALID + r] == 0u) {
        for (var i = 0u; i < 64u; i++) { dst[xo + i] = 0.0; }
        return;
    }
    // w1 0, bi1 48, br1 96, u1 144, w2 912, bi2 1680, br2 1728, u2 1776
    var h1: array<f32, 16>;
    var h2: array<f32, 16>;
    var hn: array<f32, 16>;
    for (var i = 0u; i < HID; i++) { h1[i] = 0.0; h2[i] = 0.0; }
    for (var t = 0u; t < 20u; t++) {
        let v = bitcast<f32>(inp[r * 20u + t]);
        if (v == 0.0) { continue; }  // masked step: both GRUs keep their state
        for (var i = 0u; i < HID; i++) {
            var rz = s[96u + i];
            var rr = s[96u + HID + i];
            var rh = s[96u + 2u * HID + i];
            for (var j = 0u; j < HID; j++) {
                rz += h1[j] * s[144u + j * 48u + i];
                rr += h1[j] * s[144u + j * 48u + HID + i];
                rh += h1[j] * s[144u + j * 48u + 2u * HID + i];
            }
            let z = sigm((v * s[i] + s[48u + i]) + rz);
            let g = sigm((v * s[HID + i] + s[48u + HID + i]) + rr);
            let hh = tanh_fast((v * s[2u * HID + i] + s[48u + 2u * HID + i]) + g * rh);
            hn[i] = z * h1[i] + (1.0 - z) * hh;
        }
        for (var i = 0u; i < HID; i++) { h1[i] = hn[i]; }
        for (var i = 0u; i < HID; i++) {
            var xz = s[1680u + i];
            var xr = s[1680u + HID + i];
            var xh = s[1680u + 2u * HID + i];
            var rz = s[1728u + i];
            var rr = s[1728u + HID + i];
            var rh = s[1728u + 2u * HID + i];
            for (var j = 0u; j < HID; j++) {
                xz += h1[j] * s[912u + j * 48u + i];
                xr += h1[j] * s[912u + j * 48u + HID + i];
                xh += h1[j] * s[912u + j * 48u + 2u * HID + i];
                rz += h2[j] * s[1776u + j * 48u + i];
                rr += h2[j] * s[1776u + j * 48u + HID + i];
                rh += h2[j] * s[1776u + j * 48u + 2u * HID + i];
            }
            let z = sigm(xz + rz);
            let g = sigm(xr + rr);
            let hh = tanh_fast(xh + g * rh);
            hn[i] = z * h2[i] + (1.0 - z) * hh;
        }
        for (var i = 0u; i < HID; i++) { h2[i] = hn[i]; }
    }
    let c = inp[CORE + r];
    let e = inp[RES + r];
    for (var i = 0u; i < 32u; i++) { dst[xo + i] = w[p.c + c * 32u + i]; }
    for (var i = 0u; i < 16u; i++) { dst[xo + 32u + i] = w[p.g + e * 16u + i]; }
    for (var i = 0u; i < 16u; i++) { dst[xo + 48u + i] = h2[i]; }
}

// depthwise 'same' convolution. p.b: dw [k, c], p.m: rows, p.n: c, p.k: k
@compute @workgroup_size(256)
fn dwconv(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let idx = flat(wid, nwg, li);
    if (idx >= p.m * p.n) { return; }
    let r = i32(idx / p.n);
    let ch = idx % p.n;
    let pad = i32((p.k - 1u) / 2u);
    var acc = 0.0;
    for (var j = 0; j < i32(p.k); j++) {
        let q = r + j - pad;
        if (q >= 0 && q < i32(p.m)) { acc += src[u32(q) * p.n + ch] * w[p.b + u32(j) * p.n + ch]; }
    }
    dst[idx] = acc;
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

// One dispatch per convolution over row-major src [rows, K]: dst [rows, N] = post(sum over taps j of src[r + j - pad] W[j])
// on rows holding a position and 0 on gap rows. Each tap's products are summed on their own and the taps added in order;
// post is v = (sum + b) * sc + of, then tanh(v) if asked, or tanh(dst + v) for the residual add.
// p.b: W [taps, K, N], p.a: b, p.c: sc, p.g: of, p.m: rows, p.n: N (a multiple of 64), p.k: K (a multiple of 16),
// p.f: taps, + 256 for tanh, + 512 for the residual add. 256 threads, 4x4 outputs each.
var<workgroup> As: array<f32, 1088>;  // [16][68]
var<workgroup> Bs: array<f32, 1024>;  // [16][64]
@compute @workgroup_size(256)
fn conv(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let tx = li % 16u;
    let ty = li / 16u;
    let m0 = wid.y * 64u;
    let n0 = wid.x * 64u;
    let taps = p.f & 255u;
    let pad = i32((taps - 1u) / 2u);
    var tot: array<f32, 16>;
    var acc: array<f32, 16>;
    for (var t = 0u; t < taps; t++) {
        let bo = p.b + t * p.k * p.n;
        let q0 = i32(m0) + i32(t) - pad;
        for (var i = 0u; i < 16u; i++) { acc[i] = 0.0; }
        for (var k0 = 0u; k0 < p.k; k0 += 16u) {
            for (var i = li; i < 1024u; i += 256u) {
                let r = i / 16u;
                let c = i % 16u;
                let q = q0 + i32(r);
                var v = 0.0;
                if (q >= 0 && q < i32(p.m)) { v = src[u32(q) * p.k + k0 + c]; }
                As[c * 68u + r] = v;
            }
            for (var i = li; i < 1024u; i += 256u) {
                let r = i / 64u;
                let c = i % 64u;
                Bs[r * 64u + c] = w[bo + (k0 + r) * p.n + n0 + c];
            }
            workgroupBarrier();
            for (var k = 0u; k < 16u; k++) {
                var a: array<f32, 4>;
                var b: array<f32, 4>;
                for (var i = 0u; i < 4u; i++) { a[i] = As[k * 68u + ty * 4u + i]; }
                for (var j = 0u; j < 4u; j++) { b[j] = Bs[k * 64u + tx * 4u + j]; }
                for (var i = 0u; i < 4u; i++) {
                    for (var j = 0u; j < 4u; j++) { acc[i * 4u + j] += a[i] * b[j]; }
                }
            }
            workgroupBarrier();
        }
        for (var i = 0u; i < 16u; i++) {
            if (t == 0u) { tot[i] = acc[i]; } else { tot[i] = tot[i] + acc[i]; }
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
                v = (tot[i * 4u + j] + w[p.a + ch]) * w[p.c + ch] + w[p.g + ch];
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
