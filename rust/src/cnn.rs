//! Native inference for the detect CNN (v4 ResNet/SepConv + v5 T-only ConvNeXt student).
//! Loads `model.safetensors` (7.4 MB FP32, with automatic fallback to legacy TF SavedModel) and folds
//! BatchNorm `(scale, offset)` into Conv/SepConv weights at load time across CPU, CUDA, and WebGPU.

use safetensors::SafeTensors;
use std::collections::HashMap;
use std::path::Path;

const BN_EPS: f32 = 0.001;
pub const HID: usize = 16;
pub const RAWDEPTH: usize = 20;

// ---------------------------------------------------------------------------
// Legacy TF SavedModel fallback reader (used only if model.safetensors absent)
// ---------------------------------------------------------------------------
struct Checkpoint {
    entries: HashMap<String, (Vec<usize>, u64, u64)>,
    data: Vec<u8>,
}

fn varint(b: &[u8], p: &mut usize) -> u64 {
    let mut r = 0u64;
    let mut s = 0;
    loop {
        let x = b[*p];
        *p += 1;
        r |= ((x & 0x7f) as u64) << s;
        s += 7;
        if x < 0x80 {
            return r;
        }
    }
}

fn proto_fields(v: &[u8]) -> Vec<(u64, u8, u64, &[u8])> {
    let mut out = Vec::new();
    let mut p = 0;
    while p < v.len() {
        let t = varint(v, &mut p);
        let (f, wt) = (t >> 3, (t & 7) as u8);
        match wt {
            0 => {
                let x = varint(v, &mut p);
                out.push((f, wt, x, &v[0..0]));
            }
            1 => {
                out.push((f, wt, 0, &v[p..p + 8]));
                p += 8;
            }
            2 => {
                let l = varint(v, &mut p) as usize;
                out.push((f, wt, 0, &v[p..p + l]));
                p += l;
            }
            5 => {
                out.push((f, wt, 0, &v[p..p + 4]));
                p += 4;
            }
            _ => crate::common::fail(format!("unsupported protobuf wire type {wt}")),
        }
    }
    out
}

fn sstable_block(d: &[u8], off: usize, size: usize) -> Vec<(Vec<u8>, &[u8])> {
    if d[off + size] != 0 {
        crate::common::fail("compressed checkpoint blocks are not supported");
    }
    let b = &d[off..off + size];
    let nr = u32::from_le_bytes(b[b.len() - 4..].try_into().unwrap()) as usize;
    let end = b.len() - 4 - 4 * nr;
    let mut p = 0;
    let mut key: Vec<u8> = Vec::new();
    let mut out = Vec::new();
    while p < end {
        let shared = varint(b, &mut p) as usize;
        let non_shared = varint(b, &mut p) as usize;
        let vlen = varint(b, &mut p) as usize;
        key.truncate(shared);
        key.extend_from_slice(&b[p..p + non_shared]);
        p += non_shared;
        out.push((key.clone(), &b[p..p + vlen]));
        p += vlen;
    }
    out
}

impl Checkpoint {
    fn open(dir: &str) -> Self {
        let idx_path = format!("{dir}/variables/variables.index");
        let d = std::fs::read(&idx_path).unwrap_or_else(|_| crate::common::fail(format!("Could not open {idx_path}")));
        let foot = &d[d.len() - 48..];
        assert_eq!(u64::from_le_bytes(foot[40..48].try_into().unwrap()), 0xdb4775248b80fb57);
        let mut p = 0;
        varint(foot, &mut p);
        varint(foot, &mut p);
        let io = varint(foot, &mut p) as usize;
        let isz = varint(foot, &mut p) as usize;
        let mut entries = HashMap::new();
        for (_, handle) in sstable_block(&d, io, isz) {
            let mut q = 0;
            let o = varint(handle, &mut q) as usize;
            let s = varint(handle, &mut q) as usize;
            for (key, val) in sstable_block(&d, o, s) {
                let mut dtype = 0;
                let mut dims = Vec::new();
                let (mut offset, mut size) = (0, 0);
                for (f, _, x, bytes) in proto_fields(val) {
                    match f {
                        1 => dtype = x,
                        2 => {
                            for (g, _, _, dim) in proto_fields(bytes) {
                                if g == 2 {
                                    let sz = proto_fields(dim).iter().find(|e| e.0 == 1).map(|e| e.2).unwrap_or(0);
                                    dims.push(sz as usize);
                                }
                            }
                        }
                        4 => offset = x,
                        5 => size = x,
                        _ => {}
                    }
                }
                if dtype == 1 {
                    entries.insert(String::from_utf8(key).unwrap(), (dims, offset, size));
                }
            }
        }
        let data_path = format!("{dir}/variables/variables.data-00000-of-00001");
        let data = std::fs::read(&data_path).unwrap_or_else(|_| crate::common::fail(format!("Could not open {data_path}")));
        Checkpoint { entries, data }
    }

    fn get(&self, key: &str, shape: &[usize]) -> Vec<f32> {
        let full = format!("{key}/.ATTRIBUTES/VARIABLE_VALUE");
        let (dims, off, size) = self.entries.get(&full).unwrap_or_else(|| crate::common::fail(format!("checkpoint missing {full}")));
        assert_eq!(dims.as_slice(), shape, "{full}");
        let b = &self.data[*off as usize..(*off + *size) as usize];
        b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    }
    fn layer(&self, n: usize, name: &str, shape: &[usize]) -> Vec<f32> {
        self.get(&format!("layer_with_weights-{n}/{name}"), shape)
    }
}

fn pb_varint(mut n: usize) -> Vec<u8> {
    let mut o = Vec::new();
    loop {
        let b = (n & 0x7f) as u8;
        n >>= 7;
        if n > 0 {
            o.push(b | 0x80);
        } else {
            o.push(b);
            return o;
        }
    }
}

fn find_f64_const(pb: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let dim = |v: usize| {
        let inner = [vec![0x08], pb_varint(v)].concat();
        [vec![0x12], pb_varint(inner.len()), inner].concat()
    };
    let shape = [dim(rows), dim(cols)].concat();
    let n = rows * cols * 8;
    let pat = [vec![0x08, 0x02, 0x12], pb_varint(shape.len()), shape, vec![0x22], pb_varint(n)].concat();
    let i = pb
        .windows(pat.len())
        .position(|w| w == pat.as_slice())
        .unwrap_or_else(|| crate::common::fail(format!("saved_model.pb missing float64 [{rows},{cols}] constant")));
    pb[i + pat.len()..i + pat.len() + n]
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32)
        .collect()
}

// ---------------------------------------------------------------------------
// Folded layers (BatchNorm folded into Conv/SepConv at load time)
// ---------------------------------------------------------------------------
struct Bn {
    scale: Vec<f32>,
    offset: Vec<f32>,
}

impl Bn {
    fn from_params(g: &[f32], b: &[f32], m: &[f32], v: &[f32]) -> Bn {
        let scale: Vec<f32> = (0..g.len()).map(|i| g[i] / (v[i] + BN_EPS).sqrt()).collect();
        let offset: Vec<f32> = (0..g.len()).map(|i| b[i] - m[i] * scale[i]).collect();
        Bn { scale, offset }
    }
    fn load_ck(ck: &Checkpoint, n: usize, c: usize) -> Bn {
        Bn::from_params(
            &ck.layer(n, "gamma", &[c]),
            &ck.layer(n, "beta", &[c]),
            &ck.layer(n, "moving_mean", &[c]),
            &ck.layer(n, "moving_variance", &[c]),
        )
    }
    fn load_st(st: &SafeTensors<'_>, prefix: &str, c: usize) -> Bn {
        Bn::from_params(
            &st_f32(st, &format!("{prefix}.gamma"), &[c]),
            &st_f32(st, &format!("{prefix}.beta"), &[c]),
            &st_f32(st, &format!("{prefix}.moving_mean"), &[c]),
            &st_f32(st, &format!("{prefix}.moving_variance"), &[c]),
        )
    }
}

#[derive(Clone)]
pub(crate) struct Conv {
    pub(crate) k: usize,
    pub(crate) cin: usize,
    pub(crate) cout: usize,
    pub(crate) w: Vec<f32>, // [k][cin][cout], BN scale folded in
    pub(crate) b: Vec<f32>, // [cout], BN scale+offset folded in
}

impl Conv {
    fn fold_bn(mut self, bn: &Bn) -> Self {
        for tap_ci in self.w.chunks_exact_mut(self.cout) {
            for (w, &sc) in tap_ci.iter_mut().zip(&bn.scale) {
                *w *= sc;
            }
        }
        for co in 0..self.cout {
            self.b[co] = self.b[co] * bn.scale[co] + bn.offset[co];
        }
        self
    }

    #[inline(always)]
    fn forward_into(&self, x: &[f32], n: usize, pad_buf: &mut Vec<f32>, out: &mut Vec<f32>, act: bool) {
        let pad = (self.k - 1) / 2;
        pad_buf.clear();
        pad_buf.resize((n + self.k - 1) * self.cin, 0.0);
        pad_buf[pad * self.cin..(pad + n) * self.cin].copy_from_slice(x);
        out.clear();
        out.reserve(n * self.cout);
        for _ in 0..n {
            out.extend_from_slice(&self.b);
        }
        for j in 0..self.k {
            gemm_acc(
                &pad_buf[j * self.cin..(j + n) * self.cin],
                &self.w[j * self.cin * self.cout..(j + 1) * self.cin * self.cout],
                out,
                n,
                self.cin,
                self.cout,
            );
        }
        if act {
            for v in out.iter_mut() {
                *v = tanh_fast(*v);
            }
        }
    }
}

/// c[m, n] += a[m, k] * b[k, n], all row-major, using `gemm` (faer's SIMD/AVX-512/NEON microkernels).
#[inline(always)]
fn gemm_acc(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    unsafe {
        gemm::gemm(
            m,
            n,
            k,
            c.as_mut_ptr(),
            1,
            n as isize,
            true,
            a.as_ptr(),
            1,
            k as isize,
            b.as_ptr(),
            1,
            n as isize,
            1.0f32,
            1.0f32,
            false,
            false,
            false,
            gemm::Parallelism::None,
        );
    }
}

#[derive(Clone)]
pub(crate) struct SepConv {
    pub(crate) k: usize,
    pub(crate) cin: usize,
    pub(crate) cout: usize,
    pub(crate) dw: Vec<f32>, // [k][cin]
    pub(crate) pw: Vec<f32>, // [cin][cout], BN scale folded in
    pub(crate) b: Vec<f32>,  // [cout], BN scale+offset folded in
}

impl SepConv {
    fn fold_bn(mut self, bn: &Bn) -> Self {
        for row in self.pw.chunks_exact_mut(self.cout) {
            for (w, &sc) in row.iter_mut().zip(&bn.scale) {
                *w *= sc;
            }
        }
        for co in 0..self.cout {
            self.b[co] = self.b[co] * bn.scale[co] + bn.offset[co];
        }
        self
    }

    #[inline(always)]
    fn forward_into(&self, x: &[f32], n: usize, tmp: &mut Vec<f32>, out: &mut Vec<f32>, act: bool) {
        let (k, c) = (self.k, self.cin);
        let pad = (k - 1) / 2;
        tmp.clear();
        tmp.resize(n * c, 0.0);
        for t in 0..n {
            let o = &mut tmp[t * c..(t + 1) * c];
            let j0 = pad.saturating_sub(t);
            let j1 = k.min(n + pad - t);
            for j in j0..j1 {
                let src = &x[(t + j - pad) * c..(t + j - pad + 1) * c];
                let w = &self.dw[j * c..(j + 1) * c];
                for ((o, s), w) in o.iter_mut().zip(src).zip(w) {
                    *o += s * w;
                }
            }
        }
        out.clear();
        out.reserve(n * self.cout);
        for _ in 0..n {
            out.extend_from_slice(&self.b);
        }
        gemm_acc(tmp, &self.pw, out, n, c, self.cout);
        if act {
            for v in out.iter_mut() {
                *v = tanh_fast(*v);
            }
        }
    }
}

#[derive(Clone)]
pub(crate) struct Gru {
    pub(crate) w: Vec<f32>,
    pub(crate) u: Vec<f32>,
    pub(crate) bi: Vec<f32>,
    pub(crate) br: Vec<f32>,
}

impl Gru {
    fn load_ck(ck: &Checkpoint, base: usize, din: usize) -> Gru {
        let g = |i: usize, s: &[usize]| ck.get(&format!("trainable_variables/{}", base + i), s);
        let b = g(2, &[2, 3 * HID]);
        Gru { w: g(0, &[din, 3 * HID]), u: g(1, &[HID, 3 * HID]), bi: b[..3 * HID].to_vec(), br: b[3 * HID..].to_vec() }
    }
    fn load_st(st: &SafeTensors<'_>, prefix: &str, din: usize) -> Gru {
        Gru {
            w: st_f32(st, &format!("{prefix}.w"), &[din, 3 * HID]),
            u: st_f32(st, &format!("{prefix}.u"), &[HID, 3 * HID]),
            bi: st_f32(st, &format!("{prefix}.bi"), &[3 * HID]),
            br: st_f32(st, &format!("{prefix}.br"), &[3 * HID]),
        }
    }
}

fn st_f32(st: &SafeTensors<'_>, name: &str, shape: &[usize]) -> Vec<f32> {
    let view = st.tensor(name).unwrap_or_else(|e| crate::common::fail(format!("safetensors missing {name}: {e}")));
    assert_eq!(view.shape(), shape, "safetensors shape mismatch for {name}");
    assert_eq!(view.dtype(), safetensors::Dtype::F32, "safetensors dtype mismatch for {name}");
    view.data().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// Eigen's float tanh (rational 13/6 approximation), the one TensorFlow's CPU kernels use.
#[inline(always)]
fn tanh_fast(a: f32) -> f32 {
    let x = a.max(-7.905_311).min(7.905_311);
    let x2 = x * x;
    let mut p = x2 * -2.760_768_5e-16 + 2.000_187_9e-13;
    p = x2 * p + -8.604_671_5e-11;
    p = x2 * p + 5.122_297e-8;
    p = x2 * p + 1.485_722_4e-5;
    p = x2 * p + 6.372_619_3e-4;
    p = x2 * p + 4.893_524_6e-3;
    p *= x;
    let mut q = x2 * 1.198_258_4e-6 + 1.185_347_1e-4;
    q = x2 * q + 2.268_434_6e-3;
    q = x2 * q + 4.893_525e-3;
    if a.abs() < 0.0004 { a } else { p / q }
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    0.5 * tanh_fast(0.5 * x) + 0.5
}

/// Runs one reset_after GRU step only on active (unmasked) rows, compacting them for the GEMM.
#[inline(always)]
fn gru_step_active(g: &Gru, xproj: &[f32], h: &mut [f32], active: &[usize], h_pack: &mut Vec<f32>, rec: &mut Vec<f32>) {
    let m = active.len();
    if m == 0 {
        return;
    }
    h_pack.clear();
    h_pack.reserve(m * HID);
    rec.clear();
    rec.reserve(m * 3 * HID);
    for &r in active {
        h_pack.extend_from_slice(&h[r * HID..(r + 1) * HID]);
        rec.extend_from_slice(&g.br);
    }
    gemm_acc(h_pack, &g.u, rec, m, HID, 3 * HID);
    for (idx, &r) in active.iter().enumerate() {
        let xp = &xproj[idx * 3 * HID..(idx + 1) * 3 * HID];
        let rp = &rec[idx * 3 * HID..(idx + 1) * 3 * HID];
        let hr = &mut h[r * HID..(r + 1) * HID];
        for i in 0..HID {
            let z = sigmoid(xp[i] + rp[i]);
            let rr = sigmoid(xp[HID + i] + rp[HID + i]);
            let hh = tanh_fast(xp[2 * HID + i] + rr * rp[2 * HID + i]);
            hr[i] = z * hr[i] + (1.0 - z) * hh;
        }
    }
}

#[derive(Clone)]
pub(crate) struct ResBlock {
    pub(crate) seps: Vec<SepConv>,
    pub(crate) short: Conv,
}

#[derive(Clone)]
pub struct Model {
    pub(crate) emb_core: Vec<f32>,
    pub(crate) emb_res: Vec<f32>,
    pub(crate) gru1: Gru,
    pub(crate) gru2: Gru,
    pub(crate) conv1: Conv,
    pub(crate) blocks: Vec<ResBlock>,
    pub(crate) conv2: Conv,
    pub(crate) conv3: Conv,
    pub(crate) conv4: Conv,
    pub(crate) dense_w: Vec<f32>,
    pub(crate) dense_b: Vec<f32>,
}

/// Optional v5 distilled T-only ConvNeXt student (loaded when a safetensors file has `arch=v5_t_convnext`).
#[derive(Clone)]
pub struct V5Block {
    pub dw: Vec<f32>,      // [c][k]
    pub dw_b: Vec<f32>,    // [c]
    pub ln_w: Vec<f32>,    // [c]
    pub ln_b: Vec<f32>,    // [c]
    pub pw1_w: Vec<f32>,   // [c][c*2]
    pub pw1_b: Vec<f32>,   // [c*2]
    pub pw2_w: Vec<f32>,   // [c*2][c]
    pub pw2_b: Vec<f32>,   // [c]
    pub k: usize,
    pub dilation: usize,
}

#[derive(Clone)]
pub struct StudentV5 {
    pub dim: usize,
    pub emb_core: Vec<f32>, // [1025, 16]
    pub emb_res: Vec<f32>,  // [257, 8]
    pub stem_w: Vec<f32>,   // [30, dim] (16 core + 8 res + 6 signal stats/spacing)
    pub stem_b: Vec<f32>,   // [dim]
    pub blocks: Vec<V5Block>,
    pub head_w: Vec<f32>,   // [dim, 3]
    pub head_b: Vec<f32>,   // [3]
}

impl StudentV5 {
    pub fn load(path: &Path) -> Self {
        let raw = std::fs::read(path).unwrap_or_else(|e| crate::common::fail(format!("Could not open {}: {e}", path.display())));
        let st = SafeTensors::deserialize(&raw).unwrap_or_else(|e| crate::common::fail(format!("Bad safetensors {}: {e}", path.display())));
        let head_w = st.tensor("head.w").unwrap_or_else(|e| crate::common::fail(format!("v5 model missing head.w: {e}")));
        let dim = head_w.shape()[0];
        let mut blocks = Vec::new();
        for (bi, &dil) in [1usize, 2, 4, 8].iter().enumerate() {
            let dw_t = st.tensor(&format!("block{bi}.dw.w")).unwrap_or_else(|e| crate::common::fail(format!("v5 missing block{bi}: {e}")));
            let k = dw_t.shape()[1];
            blocks.push(V5Block {
                dw: st_f32(&st, &format!("block{bi}.dw.w"), &[dim, k]),
                dw_b: st_f32(&st, &format!("block{bi}.dw.b"), &[dim]),
                ln_w: st_f32(&st, &format!("block{bi}.ln.w"), &[dim]),
                ln_b: st_f32(&st, &format!("block{bi}.ln.b"), &[dim]),
                pw1_w: st_f32(&st, &format!("block{bi}.pw1.w"), &[dim, dim * 2]),
                pw1_b: st_f32(&st, &format!("block{bi}.pw1.b"), &[dim * 2]),
                pw2_w: st_f32(&st, &format!("block{bi}.pw2.w"), &[dim * 2, dim]),
                pw2_b: st_f32(&st, &format!("block{bi}.pw2.b"), &[dim]),
                k,
                dilation: dil,
            });
        }
        Self {
            dim,
            emb_core: st_f32(&st, "emb_core", &[1025, 16]),
            emb_res: st_f32(&st, "emb_res", &[257, 8]),
            stem_w: st_f32(&st, "stem.w", &[30, dim]),
            stem_b: st_f32(&st, "stem.b", &[dim]),
            blocks,
            head_w: st_f32(&st, "head.w", &[dim, 3]),
            head_b: st_f32(&st, "head.b", &[3]),
        }
    }

    /// Runs T-only dilated ConvNeXt on `n_t` thymidines: `features` is `[n_t, 6]` (mean, std, q25, q50, q75, log_dx).
    pub fn predict_t(&self, core: &[u32], res: &[u32], stats: &[f32]) -> Vec<f32> {
        let n = core.len();
        if n == 0 {
            return Vec::new();
        }
        let d = self.dim;
        let mut inp = vec![0.0f32; n * 30];
        for i in 0..n {
            let c = core[i] as usize;
            let r = res[i] as usize;
            inp[i * 30..i * 30 + 16].copy_from_slice(&self.emb_core[c * 16..(c + 1) * 16]);
            inp[i * 30 + 16..i * 30 + 24].copy_from_slice(&self.emb_res[r * 8..(r + 1) * 8]);
            inp[i * 30 + 24..i * 30 + 30].copy_from_slice(&stats[i * 6..(i + 1) * 6]);
        }
        let mut x = Vec::with_capacity(n * d);
        for _ in 0..n {
            x.extend_from_slice(&self.stem_b);
        }
        gemm_acc(&inp, &self.stem_w, &mut x, n, 30, d);
        let mut tmp = vec![0.0f32; n * d];
        let mut hid = vec![0.0f32; n * d * 2];
        let mut proj = vec![0.0f32; n * d];
        for blk in &self.blocks {
            let half = ((blk.k - 1) / 2) as isize;
            let dil = blk.dilation as isize;
            for t in 0..n {
                for ch in 0..d {
                    let mut sum = blk.dw_b[ch];
                    for j in 0..blk.k {
                        let q = t as isize + (j as isize - half) * dil;
                        if q >= 0 && (q as usize) < n {
                            sum += x[(q as usize) * d + ch] * blk.dw[ch * blk.k + j];
                        }
                    }
                    tmp[t * d + ch] = sum;
                }
                // LayerNorm per position
                let row = &mut tmp[t * d..(t + 1) * d];
                let mean = row.iter().sum::<f32>() / d as f32;
                let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
                let inv = 1.0 / (var + 1e-5).sqrt();
                for ch in 0..d {
                    row[ch] = (row[ch] - mean) * inv * blk.ln_w[ch] + blk.ln_b[ch];
                }
            }
            hid.clear();
            for _ in 0..n {
                hid.extend_from_slice(&blk.pw1_b);
            }
            gemm_acc(&tmp, &blk.pw1_w, &mut hid, n, d, d * 2);
            for v in &mut hid {
                // SiLU / Swish
                *v = *v / (1.0 + (-*v).exp());
            }
            proj.clear();
            for _ in 0..n {
                proj.extend_from_slice(&blk.pw2_b);
            }
            gemm_acc(&hid, &blk.pw2_w, &mut proj, n, d * 2, d);
            for (dst, &delta) in x.iter_mut().zip(&proj) {
                *dst += delta;
            }
        }
        let mut out = Vec::with_capacity(n * 3);
        for _ in 0..n {
            out.extend_from_slice(&self.head_b);
        }
        gemm_acc(&x, &self.head_w, &mut out, n, d, 3);
        for row in out.chunks_exact_mut(3) {
            let m = row[0].max(row[1]).max(row[2]);
            let e = [(row[0] - m).exp(), (row[1] - m).exp(), (row[2] - m).exp()];
            let s = e[0] + e[1] + e[2];
            for i in 0..3 {
                row[i] = e[i] / s;
            }
        }
        out
    }
}

/// The detect CNN on CPU, work-stealing GPU pool, or distilled v5 student (CPU or CUDA).
pub enum Net {
    Cpu(Model),
    Gpu(crate::gpu::GpuPool),
    V5(StudentV5),
    V5Gpu(crate::gpu::V5GpuPool),
}

impl Net {
    pub fn load(dir: &str, gpu: Option<&str>) -> Net {
        let parse_ordinals = |list: &str| -> Vec<i32> {
            list.split(',')
                .filter_map(|d| match d.parse::<i32>() {
                    Ok(o) => Some(o),
                    Err(_) => {
                        eprintln!("Warning: ignoring invalid GPU device {d}.");
                        None
                    }
                })
                .collect()
        };
        let p = Path::new(dir);
        let st_file = if p.is_file() { p.to_path_buf() } else { p.join("model.safetensors") };
        if st_file.is_file() {
            if let Ok(bytes) = std::fs::read(&st_file) {
                if bytes.len() >= 8 {
                    let hlen = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
                    if let Some(hdr) = bytes.get(8..8 + hlen) {
                        if let Ok(s) = std::str::from_utf8(hdr) {
                            if s.contains("\"v5_t_convnext\"") {
                                eprintln!("Loaded v5 distilled T-only ConvNeXt student ({}).", st_file.display());
                                let student = StudentV5::load(&st_file);
                                if let Some(list) = gpu {
                                    let ordinals = parse_ordinals(list);
                                    match crate::gpu::V5GpuPool::new(&student, &ordinals) {
                                        Ok(pool) => return Net::V5Gpu(pool),
                                        Err(e) => eprintln!("Warning: could not initialize GPU for v5 student ({e}). Running on CPU."),
                                    }
                                }
                                return Net::V5(student);
                            }
                        }
                    }
                }
            }
        }
        let m = Model::load(dir);
        let Some(list) = gpu else { return Net::Cpu(m) };
        let ordinals = parse_ordinals(list);
        match crate::gpu::GpuPool::new(&m, &ordinals) {
            Ok(pool) => Net::Gpu(pool),
            Err(e) => {
                eprintln!("Warning: could not initialize GPU ({e}). Running the model on the CPU.");
                Net::Cpu(m)
            }
        }
    }

    pub fn predict_owned(&self, core: Vec<u32>, res: Vec<u32>, sig: Vec<f32>) -> Vec<f32> {
        match self {
            Net::Cpu(m) => m.predict(&core, &res, &sig),
            Net::Gpu(pool) => pool.predict_owned(core, res, sig),
            Net::V5(_) | Net::V5Gpu(_) => unreachable!("use predict_t for v5 student"),
        }
    }
}

impl Model {
    pub fn load(dir: &str) -> Model {
        let st_path = Path::new(dir).join("model.safetensors");
        if st_path.is_file() {
            Self::load_safetensors(&st_path)
        } else {
            Self::load_saved_model(dir)
        }
    }

    fn load_safetensors(path: &Path) -> Model {
        let raw = std::fs::read(path).unwrap_or_else(|e| crate::common::fail(format!("Could not open {}: {e}", path.display())));
        let st = SafeTensors::deserialize(&raw).unwrap_or_else(|e| crate::common::fail(format!("Bad safetensors {}: {e}", path.display())));
        let conv = |prefix: &str, k: usize, cin: usize, cout: usize, with_bn: bool| {
            let c = Conv {
                k,
                cin,
                cout,
                w: st_f32(&st, &format!("{prefix}.w"), &[k, cin, cout]),
                b: st_f32(&st, &format!("{prefix}.b"), &[cout]),
            };
            if with_bn {
                c.fold_bn(&Bn::load_st(&st, &format!("{prefix}.bn"), cout))
            } else {
                c
            }
        };
        let sep = |prefix: &str, k: usize, cin: usize, cout: usize| {
            let s = SepConv {
                k,
                cin,
                cout,
                dw: st_f32(&st, &format!("{prefix}.dw"), &[k, cin]),
                pw: st_f32(&st, &format!("{prefix}.pw"), &[cin, cout]),
                b: st_f32(&st, &format!("{prefix}.b"), &[cout]),
            };
            s.fold_bn(&Bn::load_st(&st, &format!("{prefix}.bn"), cout))
        };
        let conv1 = conv("conv1", 3, 64, 64, true);
        let mut blocks = Vec::with_capacity(5);
        for (bi, &(k, cin, cout)) in [(5, 64, 64), (5, 64, 64), (9, 64, 128), (9, 128, 128), (17, 128, 256)].iter().enumerate() {
            let mut seps = Vec::with_capacity(6);
            for s in 0..6 {
                let ci = if s == 0 { cin } else { cout };
                seps.push(sep(&format!("block{bi}.sep{s}"), k, ci, cout));
            }
            let short = conv(&format!("block{bi}.short"), k, cin, cout, true);
            blocks.push(ResBlock { seps, short });
        }
        Model {
            emb_core: st_f32(&st, "emb_core", &[1025, 32]),
            emb_res: st_f32(&st, "emb_res", &[257, 16]),
            gru1: Gru::load_st(&st, "gru1", 1),
            gru2: Gru::load_st(&st, "gru2", HID),
            conv1,
            blocks,
            conv2: conv("conv2", 3, 256, 256, true),
            conv3: conv("conv3", 3, 256, 128, true),
            conv4: conv("conv4", 3, 128, 64, false),
            dense_w: st_f32(&st, "dense.w", &[64, 3]),
            dense_b: st_f32(&st, "dense.b", &[3]),
        }
    }

    fn load_saved_model(dir: &str) -> Model {
        let ck = Checkpoint::open(dir);
        let pb_path = format!("{dir}/saved_model.pb");
        let pb = std::fs::read(&pb_path).unwrap_or_else(|_| crate::common::fail(format!("Could not open {pb_path}")));
        let load_conv = |n: usize, k: usize, cin: usize, cout: usize| Conv {
            k,
            cin,
            cout,
            w: ck.layer(n, "kernel", &[k, cin, cout]),
            b: ck.layer(n, "bias", &[cout]),
        };
        let load_sep = |n: usize, k: usize, cin: usize, cout: usize| SepConv {
            k,
            cin,
            cout,
            dw: ck.layer(n, "depthwise_kernel", &[k, cin, 1]),
            pw: ck.layer(n, "pointwise_kernel", &[1, cin, cout]),
            b: ck.layer(n, "bias", &[cout]),
        };
        let mut n = 2;
        let conv1 = load_conv(n, 3, 64, 64).fold_bn(&Bn::load_ck(&ck, n + 1, 64));
        n += 2;
        let mut blocks = Vec::new();
        for &(k, cin, cout) in &[(5, 64, 64), (5, 64, 64), (9, 64, 128), (9, 128, 128), (17, 128, 256)] {
            let mut seps = Vec::new();
            for s in 0..5 {
                let ci = if s == 0 { cin } else { cout };
                seps.push(load_sep(n, k, ci, cout).fold_bn(&Bn::load_ck(&ck, n + 1, cout)));
                n += 2;
            }
            let sep_f = load_sep(n, k, cout, cout);
            let short = load_conv(n + 1, k, cin, cout);
            let bn_f = Bn::load_ck(&ck, n + 2, cout);
            let bn_s = Bn::load_ck(&ck, n + 3, cout);
            n += 4;
            seps.push(sep_f.fold_bn(&bn_f));
            blocks.push(ResBlock { seps, short: short.fold_bn(&bn_s) });
        }
        let conv2 = load_conv(n, 3, 256, 256).fold_bn(&Bn::load_ck(&ck, n + 1, 256));
        let conv3 = load_conv(n + 2, 3, 256, 128).fold_bn(&Bn::load_ck(&ck, n + 3, 128));
        let conv4 = load_conv(n + 4, 3, 128, 64);
        assert_eq!(n + 4, 78);
        Model {
            emb_core: find_f64_const(&pb, 1025, 32),
            emb_res: find_f64_const(&pb, 257, 16),
            gru1: Gru::load_ck(&ck, 0, 1),
            gru2: Gru::load_ck(&ck, 3, HID),
            conv1,
            blocks,
            conv2,
            conv3,
            conv4,
            dense_w: ck.get("trainable_variables/190", &[64, 3]),
            dense_b: ck.get("trainable_variables/191", &[3]),
        }
    }

    pub fn predict(&self, core: &[u32], res: &[u32], sig: &[f32]) -> Vec<f32> {
        const TILE: usize = 4096;
        const MARGIN: usize = 128;
        let n = core.len();
        if n <= TILE + 2 * MARGIN {
            return self.predict_tile(core, res, sig);
        }
        let mut out = Vec::with_capacity(n * 3);
        let mut s = 0;
        while s < n {
            let e = (s + TILE).min(n);
            let (a, b) = (s.saturating_sub(MARGIN), (e + MARGIN).min(n));
            let o = self.predict_tile(&core[a..b], &res[a..b], &sig[a * RAWDEPTH..b * RAWDEPTH]);
            out.extend_from_slice(&o[(s - a) * 3..(e - a) * 3]);
            s = e;
        }
        out
    }

    fn predict_tile(&self, core: &[u32], res: &[u32], sig: &[f32]) -> Vec<f32> {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                return unsafe { self.predict_avx2(core, res, sig) };
            }
        }
        self.predict_impl(core, res, sig)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn predict_avx2(&self, core: &[u32], res: &[u32], sig: &[f32]) -> Vec<f32> {
        self.predict_impl(core, res, sig)
    }

    #[inline(always)]
    fn predict_impl(&self, core: &[u32], res: &[u32], sig: &[f32]) -> Vec<f32> {
        let n = core.len();
        assert_eq!(sig.len(), n * RAWDEPTH);
        let mut rec = Vec::new();
        let mut h_pack = Vec::new();
        let mut h1 = vec![0.0f32; n * HID];
        let mut h2 = vec![0.0f32; n * HID];
        let mut xp1 = Vec::with_capacity(n * 3 * HID);
        let mut xp2 = Vec::with_capacity(n * 3 * HID);
        let mut h1_act = Vec::with_capacity(n * HID);
        let mut active = Vec::with_capacity(n);

        for t in 0..RAWDEPTH {
            active.clear();
            xp1.clear();
            for r in 0..n {
                let x = sig[r * RAWDEPTH + t];
                if x != 0.0 {
                    active.push(r);
                    for i in 0..3 * HID {
                        xp1.push(x * self.gru1.w[i] + self.gru1.bi[i]);
                    }
                }
            }
            if active.is_empty() {
                continue;
            }
            gru_step_active(&self.gru1, &xp1, &mut h1, &active, &mut h_pack, &mut rec);
            let m = active.len();
            h1_act.clear();
            xp2.clear();
            for &r in &active {
                h1_act.extend_from_slice(&h1[r * HID..(r + 1) * HID]);
                xp2.extend_from_slice(&self.gru2.bi);
            }
            gemm_acc(&h1_act, &self.gru2.w, &mut xp2, m, HID, 3 * HID);
            gru_step_active(&self.gru2, &xp2, &mut h2, &active, &mut h_pack, &mut rec);
        }

        let mut x = Vec::with_capacity(n * 64);
        for r in 0..n {
            let c = core[r] as usize;
            let s = res[r] as usize;
            x.extend_from_slice(&self.emb_core[c * 32..(c + 1) * 32]);
            x.extend_from_slice(&self.emb_res[s * 16..(s + 1) * 16]);
            x.extend_from_slice(&h2[r * HID..(r + 1) * HID]);
        }

        // Reuse 4 scratch buffers across all 39 layers instead of allocating per layer.
        let mut pad_buf = Vec::new();
        let mut y = Vec::new();
        let mut a = Vec::new();
        let mut b = Vec::new();
        self.conv1.forward_into(&x, n, &mut pad_buf, &mut y, true);
        for blk in &self.blocks {
            blk.seps[0].forward_into(&y, n, &mut pad_buf, &mut a, true);
            for i in 1..blk.seps.len() {
                blk.seps[i].forward_into(&a, n, &mut pad_buf, &mut b, i < 5);
                std::mem::swap(&mut a, &mut b);
            }
            blk.short.forward_into(&y, n, &mut pad_buf, &mut b, false);
            for (dst, &s) in a.iter_mut().zip(&b) {
                *dst = tanh_fast(*dst + s);
            }
            std::mem::swap(&mut y, &mut a);
        }
        self.conv2.forward_into(&y, n, &mut pad_buf, &mut a, true);
        self.conv3.forward_into(&a, n, &mut pad_buf, &mut b, true);
        self.conv4.forward_into(&b, n, &mut pad_buf, &mut y, false);

        let mut out = Vec::with_capacity(n * 3);
        for _ in 0..n {
            out.extend_from_slice(&self.dense_b);
        }
        gemm_acc(&y, &self.dense_w, &mut out, n, 64, 3);
        for row in out.chunks_exact_mut(3) {
            let m = row[0].max(row[1]).max(row[2]);
            let e = [(row[0] - m).exp(), (row[1] - m).exp(), (row[2] - m).exp()];
            let s = e[0] + e[1] + e[2];
            for i in 0..3 {
                row[i] = e[i] / s;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_f32(p: &str) -> Vec<f32> {
        std::fs::read(p).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    }

    #[test]
    fn tanh_fast_accuracy() {
        let mut worst = 0.0f64;
        for i in -200000..=200000 {
            let x = i as f32 * 1e-4;
            let e = (tanh_fast(x) as f64 - (x as f64).tanh()).abs();
            worst = worst.max(e);
        }
        assert!(worst < 5e-7, "tanh_fast max abs error {worst}");
    }

    #[test]
    fn tiles_match_whole_sequence() {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
        let dir = format!("{root}/dnn_models/detect_model_BrdUEdU_DNAr10_4_1");
        if !Path::new(&dir).exists() {
            return;
        }
        let m = Model::load(&dir);
        let n = 9000;
        let mut x: u64 = 12345;
        let mut rnd = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let core: Vec<u32> = (0..n).map(|_| 1 + (rnd() % 1024) as u32).collect();
        let res: Vec<u32> = (0..n).map(|_| 1 + (rnd() % 256) as u32).collect();
        let sig: Vec<f32> = (0..n * RAWDEPTH).map(|i| if i % RAWDEPTH < 12 { (rnd() % 2000) as f32 / 1000.0 - 1.0 } else { 0.0 }).collect();
        let tiled = m.predict(&core, &res, &sig);
        let whole = m.predict_tile(&core, &res, &sig);
        assert!(tiled.iter().zip(&whole).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn matches_tensorflow() {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
        let ref_dir = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/cnnref");
        if !Path::new(ref_dir).exists() {
            return;
        }
        let dir = format!("{root}/dnn_models/detect_model_BrdUEdU_DNAr10_4_1");
        let m = Model::load(&dir);
        assert_eq!(m.emb_core, read_f32(&format!("{ref_dir}/emb_core.f32")));
        for case in ["a", "b"] {
            let core: Vec<u32> = read_f32(&format!("{ref_dir}/in_core_{case}.f32")).iter().map(|&v| v as u32).collect();
            let res: Vec<u32> = read_f32(&format!("{ref_dir}/in_res_{case}.f32")).iter().map(|&v| v as u32).collect();
            let sig = read_f32(&format!("{ref_dir}/in_sig_{case}.f32"));
            let want = read_f32(&format!("{ref_dir}/out_{case}.f32"));
            let got = m.predict(&core, &res, &sig);
            let max = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            eprintln!("case {case}: n={} max abs diff {max:e}", core.len());
            assert!(max < 1e-5, "case {case}: max diff {max}");
        }
    }
}
