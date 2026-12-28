//! Native inference for the detect CNN (Keras SavedModel "detect_model_BrdUEdU_DNAr10_4_1").
//! Weights come from the TF checkpoint (variables.index/.data); the two embedding tables are
//! float64 constants inside saved_model.pb.

use std::collections::HashMap;

const BN_EPS: f32 = 0.001;
pub const HID: usize = 16;
pub const RAWDEPTH: usize = 20;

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

/// Minimal protobuf field walk: (field number, wire type, varint value or byte range).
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
            _ => panic!("unsupported protobuf wire type {wt}"),
        }
    }
    out
}

fn sstable_block(d: &[u8], off: usize, size: usize) -> Vec<(Vec<u8>, &[u8])> {
    assert_eq!(d[off + size], 0, "compressed checkpoint blocks are not supported");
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
        let (dims, off, size) = self.entries.get(&full).unwrap_or_else(|| panic!("checkpoint is missing {full}"));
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

/// Finds a float64 TensorProto of shape [rows, cols] stored as tensor_content and casts it to f32.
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
        .unwrap_or_else(|| panic!("saved_model.pb has no float64 [{rows},{cols}] constant"));
    pb[i + pat.len()..i + pat.len() + n].chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32).collect()
}

#[derive(Clone)]
pub(crate) struct Bn {
    pub(crate) scale: Vec<f32>,
    pub(crate) offset: Vec<f32>,
}

impl Bn {
    fn load(ck: &Checkpoint, n: usize, c: usize) -> Bn {
        let g = ck.layer(n, "gamma", &[c]);
        let b = ck.layer(n, "beta", &[c]);
        let m = ck.layer(n, "moving_mean", &[c]);
        let v = ck.layer(n, "moving_variance", &[c]);
        let scale: Vec<f32> = (0..c).map(|i| g[i] / (v[i] + BN_EPS).sqrt()).collect();
        let offset = (0..c).map(|i| b[i] - m[i] * scale[i]).collect();
        Bn { scale, offset }
    }
    #[inline(always)]
    fn apply(&self, x: &mut [f32], tanh: bool) {
        let c = self.scale.len();
        for row in x.chunks_exact_mut(c) {
            let it = row.iter_mut().zip(&self.scale).zip(&self.offset);
            if tanh {
                it.for_each(|((v, s), o)| *v = tanh_fast(*v * s + o));
            } else {
                it.for_each(|((v, s), o)| *v = *v * s + o);
            }
        }
    }
}

#[derive(Clone)]
pub(crate) struct Conv {
    pub(crate) k: usize,
    pub(crate) cin: usize,
    pub(crate) cout: usize,
    pub(crate) w: Vec<f32>, // [k][cin][cout]
    pub(crate) b: Vec<f32>,
}

impl Conv {
    fn load(ck: &Checkpoint, n: usize, k: usize, cin: usize, cout: usize) -> Conv {
        Conv { k, cin, cout, w: ck.layer(n, "kernel", &[k, cin, cout]), b: ck.layer(n, "bias", &[cout]) }
    }
    /// 'same' padded 1D convolution over x [n, cin] -> [n, cout]
    #[inline(always)]
    fn forward(&self, x: &[f32], n: usize, buf: &mut Vec<f32>) -> Vec<f32> {
        let pad = (self.k - 1) / 2;
        buf.clear();
        buf.resize((n + self.k - 1) * self.cin, 0.0);
        buf[pad * self.cin..(pad + n) * self.cin].copy_from_slice(x);
        let mut out = Vec::with_capacity(n * self.cout);
        for _ in 0..n {
            out.extend_from_slice(&self.b);
        }
        for j in 0..self.k {
            gemm_acc(&buf[j * self.cin..(j + n) * self.cin], &self.w[j * self.cin * self.cout..(j + 1) * self.cin * self.cout], &mut out, n, self.cin, self.cout);
        }
        out
    }
}

/// c[m,n] += a[m,k] * b[k,n], all row-major.
fn gemm_acc(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    unsafe {
        matrixmultiply::sgemm(m, k, n, 1.0, a.as_ptr(), k as isize, 1, b.as_ptr(), n as isize, 1, 1.0, c.as_mut_ptr(), n as isize, 1);
    }
}

#[derive(Clone)]
pub(crate) struct SepConv {
    pub(crate) k: usize,
    pub(crate) cin: usize,
    pub(crate) cout: usize,
    pub(crate) dw: Vec<f32>, // [k][cin]
    pub(crate) pw: Vec<f32>, // [cin][cout]
    pub(crate) b: Vec<f32>,
}

impl SepConv {
    fn load(ck: &Checkpoint, n: usize, k: usize, cin: usize, cout: usize) -> SepConv {
        SepConv {
            k,
            cin,
            cout,
            dw: ck.layer(n, "depthwise_kernel", &[k, cin, 1]),
            pw: ck.layer(n, "pointwise_kernel", &[1, cin, cout]),
            b: ck.layer(n, "bias", &[cout]),
        }
    }
    #[inline(always)]
    fn forward(&self, x: &[f32], n: usize, tmp: &mut Vec<f32>) -> Vec<f32> {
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
        let mut out = Vec::with_capacity(n * self.cout);
        for _ in 0..n {
            out.extend_from_slice(&self.b);
        }
        gemm_acc(tmp, &self.pw, &mut out, n, c, self.cout);
        out
    }
}

#[derive(Clone)]
pub(crate) struct Gru {
    pub(crate) din: usize,
    pub(crate) w: Vec<f32>,  // [din][48]
    pub(crate) u: Vec<f32>,  // [16][48]
    pub(crate) bi: Vec<f32>, // [48]
    pub(crate) br: Vec<f32>, // [48]
}

impl Gru {
    fn load(ck: &Checkpoint, base: usize, din: usize) -> Gru {
        let g = |i: usize, s: &[usize]| ck.get(&format!("trainable_variables/{}", base + i), s);
        let b = g(2, &[2, 3 * HID]);
        Gru { din, w: g(0, &[din, 3 * HID]), u: g(1, &[HID, 3 * HID]), bi: b[..3 * HID].to_vec(), br: b[3 * HID..].to_vec() }
    }
}

/// Eigen's float tanh (rational 13/6 approximation), the one TensorFlow's CPU kernels use.
/// Plain mul/add so loops over it vectorize.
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

#[inline(always)]
/// Runs one reset_after GRU step for every row whose mask is set: h[n,16] updated in place.
fn gru_step(g: &Gru, xproj: &[f32], h: &mut [f32], mask: &[bool], n: usize, rec: &mut Vec<f32>) {
    rec.clear();
    for _ in 0..n {
        rec.extend_from_slice(&g.br);
    }
    gemm_acc(h, &g.u, rec, n, HID, 3 * HID);
    let rows = xproj.chunks_exact(3 * HID).zip(rec.chunks_exact(3 * HID)).zip(h.chunks_exact_mut(HID)).zip(mask);
    for (((xp, rp), hr), &m) in rows {
        if !m {
            continue;
        }
        let xp: &[f32; 3 * HID] = xp.try_into().unwrap();
        let rp: &[f32; 3 * HID] = rp.try_into().unwrap();
        let hr: &mut [f32; HID] = hr.try_into().unwrap();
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
    pub(crate) seps: Vec<(SepConv, Bn)>,
    pub(crate) short: (Conv, Bn),
}

#[derive(Clone)]
pub struct Model {
    pub(crate) emb_core: Vec<f32>,
    pub(crate) emb_res: Vec<f32>,
    pub(crate) gru1: Gru,
    pub(crate) gru2: Gru,
    pub(crate) conv1: (Conv, Bn),
    pub(crate) blocks: Vec<ResBlock>,
    pub(crate) conv2: (Conv, Bn),
    pub(crate) conv3: (Conv, Bn),
    pub(crate) conv4: Conv,
    pub(crate) dense_w: Vec<f32>,
    pub(crate) dense_b: Vec<f32>,
}

/// The detect CNN on the CPU or, with --GPU, on one or more GPUs.
pub enum Net {
    Cpu(Model),
    Gpu(Vec<crate::gpu::Gpu>),
}

impl Net {
    /// `gpu` is the --GPU argument: one device or a comma-separated list. Devices that cannot be used are left out; if
    /// none can be used the model runs on the CPU, as TensorFlow's soft placement does.
    pub fn load(dir: &str, gpu: Option<&str>) -> Net {
        let m = Model::load(dir);
        let Some(list) = gpu else { return Net::Cpu(m) };
        let mut backend_lock: Option<&'static str> = None;
        let mut gs = Vec::new();
        for d in list.split(',') {
            match d.parse::<i32>().map_err(|_| format!("invalid device {d}")).and_then(|o| crate::gpu::Gpu::new_with_backend(&m, o, backend_lock)) {
                Ok((g, kind)) => {
                    // Keep multi-GPU runs on one backend so an invalid CUDA ordinal cannot silently mix in a slow iGPU.
                    if backend_lock.is_none() {
                        backend_lock = Some(kind);
                    }
                    gs.push(g);
                }
                Err(e) => eprintln!("Warning: could not use GPU {d} ({e})."),
            }
        }
        if gs.is_empty() {
            eprintln!("Warning: running the model on the CPU.");
            return Net::Cpu(m);
        }
        Net::Gpu(gs)
    }
    pub fn predict_owned(&self, core: Vec<u32>, res: Vec<u32>, sig: Vec<f32>) -> Vec<f32> {
        match self {
            Net::Cpu(m) => m.predict(&core, &res, &sig),
            Net::Gpu(gs) => gs.iter().min_by_key(|g| g.pending()).unwrap().predict_owned(core, res, sig),
        }
    }
}

impl Model {
    pub fn load(dir: &str) -> Model {
        let ck = Checkpoint::open(dir);
        let pb_path = format!("{dir}/saved_model.pb");
        let pb = std::fs::read(&pb_path).unwrap_or_else(|_| crate::common::fail(format!("Could not open {pb_path}")));
        let mut n = 2;
        let conv1 = (Conv::load(&ck, n, 3, 64, 64), Bn::load(&ck, n + 1, 64));
        n += 2;
        let mut blocks = Vec::new();
        for &(k, cin, cout) in &[(5, 64, 64), (5, 64, 64), (9, 64, 128), (9, 128, 128), (17, 128, 256)] {
            let mut seps = Vec::new();
            for s in 0..5 {
                let ci = if s == 0 { cin } else { cout };
                seps.push((SepConv::load(&ck, n, k, ci, cout), Bn::load(&ck, n + 1, cout)));
                n += 2;
            }
            let sep_f = SepConv::load(&ck, n, k, cout, cout);
            let short = Conv::load(&ck, n + 1, k, cin, cout);
            let bn_f = Bn::load(&ck, n + 2, cout);
            let bn_s = Bn::load(&ck, n + 3, cout);
            n += 4;
            seps.push((sep_f, bn_f));
            blocks.push(ResBlock { seps, short: (short, bn_s) });
        }
        let conv2 = (Conv::load(&ck, n, 3, 256, 256), Bn::load(&ck, n + 1, 256));
        let conv3 = (Conv::load(&ck, n + 2, 3, 256, 128), Bn::load(&ck, n + 3, 128));
        let conv4 = Conv::load(&ck, n + 4, 3, 128, 64);
        assert_eq!(n + 4, 78);
        Model {
            emb_core: find_f64_const(&pb, 1025, 32),
            emb_res: find_f64_const(&pb, 257, 16),
            gru1: Gru::load(&ck, 0, 1),
            gru2: Gru::load(&ck, 3, HID),
            conv1,
            blocks,
            conv2,
            conv3,
            conv4,
            dense_w: ck.get("trainable_variables/190", &[64, 3]),
            dense_b: ck.get("trainable_variables/191", &[3]),
        }
    }

    /// core/res are embedding indices per position, sig is [n][RAWDEPTH]. Returns softmax [n][3].
    pub fn predict(&self, core: &[u32], res: &[u32], sig: &[f32]) -> Vec<f32> {
        // Each output depends on at most RADIUS positions either side, so tiles with that margin
        // give exactly the whole-sequence result while keeping activations small.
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

        // signal branch: masked GRU(16, sequences) -> masked GRU(16, last state)
        let mut h1 = vec![0.0f32; n * HID];
        let mut h2 = vec![0.0f32; n * HID];
        let mut xp1 = vec![0.0f32; n * 3 * HID];
        let mut xp2 = vec![0.0f32; n * 3 * HID];
        let mut mask = vec![false; n];
        for t in 0..RAWDEPTH {
            for r in 0..n {
                let x = sig[r * RAWDEPTH + t];
                mask[r] = x != 0.0;
                let o = &mut xp1[r * 3 * HID..(r + 1) * 3 * HID];
                for i in 0..3 * HID {
                    o[i] = x * self.gru1.w[i] + self.gru1.bi[i];
                }
            }
            gru_step(&self.gru1, &xp1, &mut h1, &mask, n, &mut rec);
            for r in 0..n {
                xp2[r * 3 * HID..(r + 1) * 3 * HID].copy_from_slice(&self.gru2.bi);
            }
            gemm_acc(&h1, &self.gru2.w, &mut xp2, n, HID, 3 * HID);
            gru_step(&self.gru2, &xp2, &mut h2, &mask, n, &mut rec);
        }
        debug_assert_eq!(self.gru2.din, HID);
        debug_assert_eq!(self.gru1.din, 1);

        let mut x = Vec::with_capacity(n * 64);
        for r in 0..n {
            let c = core[r] as usize;
            let s = res[r] as usize;
            x.extend_from_slice(&self.emb_core[c * 32..(c + 1) * 32]);
            x.extend_from_slice(&self.emb_res[s * 16..(s + 1) * 16]);
            x.extend_from_slice(&h2[r * HID..(r + 1) * HID]);
        }

        let mut buf = Vec::new();
        let mut y = self.conv1.0.forward(&x, n, &mut buf);
        self.conv1.1.apply(&mut y, true);
        for blk in &self.blocks {
            let mut z = y.clone();
            for (i, (sc, bn)) in blk.seps.iter().enumerate() {
                z = sc.forward(&z, n, &mut buf);
                bn.apply(&mut z, i < 5);
            }
            let mut s = blk.short.0.forward(&y, n, &mut buf);
            blk.short.1.apply(&mut s, false);
            for (a, b) in z.iter_mut().zip(&s) {
                *a = tanh_fast(*a + *b);
            }
            y = z;
        }
        y = self.conv2.0.forward(&y, n, &mut buf);
        self.conv2.1.apply(&mut y, true);
        y = self.conv3.0.forward(&y, n, &mut buf);
        self.conv3.1.apply(&mut y, true);
        y = self.conv4.forward(&y, n, &mut buf);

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
        if !std::path::Path::new(&dir).exists() {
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
        if !std::path::Path::new(ref_dir).exists() {
            return;
        }
        let m = Model::load(&format!("{root}/dnn_models/detect_model_BrdUEdU_DNAr10_4_1"));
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
