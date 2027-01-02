//! Viterbi event alignment (alignment.cpp): builtinViterbi, eventalign and `DNAscent align`.

use crate::common::{fmt_f, reverse_complement};
use crate::data_io::{config, kmer2index};
use crate::probability::{eln, ln_sum};
#[cfg(test)]
use crate::probability::ln_greater_than;
use crate::reads::{PoreParameters, Read};

#[cfg(test)]
#[inline]
fn ln_arg_max<const N: usize>(v: [f64; N]) -> (f64, usize) {
    let mut m = v[0];
    let mut a = 0;
    for (i, &x) in v.iter().enumerate().skip(1) {
        if ln_greater_than(x, m) {
            m = x;
            a = i;
        }
    }
    (m, a)
}

pub const LABEL_D: u8 = 0;
pub const LABEL_M: u8 = 1;
pub const LABEL_I: u8 = 2;

/// Precomputed normal-pdf constants for one state: matches C++ `eln(normalPDF(mu, sigma, x))` bit-for-bit.
#[derive(Clone, Copy)]
pub struct Gauss {
    mu: f64,
    norm: f64,
    denom: f64,
}

impl Gauss {
    #[inline]
    pub fn new(mu: f64, sigma: f64) -> Self {
        let s2 = sigma * sigma;
        let denom = 2.0 * s2;
        let norm = 1.0 / (denom * std::f64::consts::PI).sqrt();
        Gauss { mu, norm, denom }
    }
    /// eln(normalPDF(mu, sigma, x))
    #[inline(always)]
    pub fn ln_pdf(&self, x: f64) -> f64 {
        let d = x - self.mu;
        eln(self.norm * (-(d * d) / self.denom).exp())
    }
}

#[test]
fn gauss_matches_normal_pdf() {
    for &(mu, sg, x) in &[(1.0, 0.14, 1.1), (-0.5, 0.3, 2.0), (0.0, 1.0, 40.0)] {
        let got = Gauss::new(mu, sg).ln_pdf(x);
        let want = eln(crate::probability::normal_pdf(mu, sg, x));
        if want.is_nan() {
            assert!(got.is_nan(), "expected NaN for ({mu}, {sg}, {x}), got {got}");
        } else {
            assert!((got - want).abs() < 1e-13, "({mu}, {sg}, {x}): got {got} want {want}");
        }
    }
}

/// `ln_greater_than` without branches: true when x > y, or when y is log(0) (NaN) and x is not.
#[cfg(test)]
#[inline(always)]
fn ln_gt(x: f64, y: f64) -> bool {
    !(x <= y) & (x == x)
}

/// Working memory of `builtin_viterbi`, kept between calls so a read's windows do not each allocate it.
#[derive(Default)]
pub struct ViterbiScratch {
    mu: Vec<f64>,
    ln_norm: Vec<f64>,
    neg_inv_denom: Vec<f64>,
    min_z: Vec<f64>,
    /// Packed 5-bit backpointers at `back[t * n + i]` (t = 0..obs.len(), 1 byte/cell = 12x smaller than 3*i32):
    /// - bits 0..=1: M predecessor (i > 0: 0=I[i-1], 1=M[i-1], 2=M[i], 3=D[i-1]; i == 0: 0=M[0], 1=START)
    /// - bits 2..=3: I predecessor (i > 0: 0=I[i], 1=M[i]; i == 0: 0=I[0], 1=M[0], 2=START)
    /// - bit 4:      D predecessor (i > 0: 0=M[i-1], 1=D[i-1])
    back: Vec<u8>,
    cols: [Vec<f64>; 6],
    /// The best path of the last call, as (position, label) in path order.
    pub path: Vec<(u32, u8)>,
}

/// Threshold where `exp(e)` underflows IEEE-754 f64 to `0.0` (so `eln(0.0) == -inf` internally).
const LN_F64_UNDERFLOW: f64 = -745.1332191019412;

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn viterbi_im_pass_impl(
    n: usize,
    x: f64,
    mu: &[f64],
    ln_norm: &[f64],
    neg_inv_denom: &[f64],
    min_z: &[f64],
    ip: &[f64],
    mp_: &[f64],
    dp: &[f64],
    ic: &mut [f64],
    mc: &mut [f64],
    bp: &mut [u8],
    params: (f64, f64, f64, f64, f64, f64),
) {
    let (int_i2i, int_m2i, ext_i2m, ext_m2m, int_m2m, ext_d2m) = params;
    let m = n - 1;
    // Slice to exact lengths before the loop so LLVM eliminates all bounds checks and vectorizes to 4-wide AVX2.
    let mu = &mu[1..n];
    let ln_norm = &ln_norm[1..n];
    let neg_inv_denom = &neg_inv_denom[1..n];
    let min_z = &min_z[1..n];
    let ip_c = &ip[1..n];
    let ip_p = &ip[..m];
    let mp_c = &mp_[1..n];
    let mp_p = &mp_[..m];
    let dp_p = &dp[..m];
    let ic = &mut ic[1..n];
    let mc = &mut mc[1..n];
    let bp = &mut bp[1..n];

    for i in 0..m {
        let d = x - mu[i];
        let z = (d * d) * neg_inv_denom[i] + ln_norm[i];
        let valid = z >= min_z[i];
        let mp = if valid { z } else { f64::NEG_INFINITY };

        let v0 = ip_c[i] + int_i2i;
        let v1 = mp_c[i] + int_m2i;
        let take_m = v1 > v0;
        ic[i] = if take_m { v1 } else { v0 };
        let bi_bit: u8 = if take_m { 4 } else { 0 };

        let mut v = ip_p[i] + ext_i2m;
        let mut a: u8 = 0;
        let c1 = mp_p[i] + ext_m2m;
        let gt1 = c1 > v;
        v = if gt1 { c1 } else { v };
        a = if gt1 { 1 } else { a };

        let c2 = mp_c[i] + int_m2m;
        let gt2 = c2 > v;
        v = if gt2 { c2 } else { v };
        a = if gt2 { 2 } else { a };

        let c3 = dp_p[i] + ext_d2m;
        let gt3 = c3 > v;
        v = if gt3 { c3 } else { v };
        a = if gt3 { 3 } else { a };

        mc[i] = v + mp;
        bp[i] = bi_bit | (if valid { a } else { 0 });
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn viterbi_im_pass_avx2(
    n: usize,
    x: f64,
    mu: &[f64],
    ln_norm: &[f64],
    neg_inv_denom: &[f64],
    min_z: &[f64],
    ip: &[f64],
    mp_: &[f64],
    dp: &[f64],
    ic: &mut [f64],
    mc: &mut [f64],
    bp: &mut [u8],
    params: (f64, f64, f64, f64, f64, f64),
) {
    viterbi_im_pass_impl(n, x, mu, ln_norm, neg_inv_denom, min_z, ip, mp_, dp, ic, mc, bp, params);
}

/// Returns the score; the path is left in `sc.path`. Every sum and comparison is the one `builtin_viterbi_reference`
/// makes, in the same order, so score and path are identical to it.
pub fn builtin_viterbi(obs: &[f64], seq: &[u8], s: PoreParameters, flip: bool, sc: &mut ViterbiScratch) -> f64 {
    let cfg = config();
    let h = &cfg.hmm;
    let ext_d2d = eln(h.external_d2d);
    let ext_d2m = eln(h.external_d2m);
    let ext_i2m = eln(h.external_i2m);
    let ext_m2d = eln(h.external_m2d);
    let int_m2i = eln(h.internal_m2i);
    let int_i2i = eln(h.internal_i2i);
    let int_m2m = eln(1.0 - (1.0 / s.events_per_base));
    let ext_m2m = eln(1.0 - ext_m2d - int_m2i - int_m2m);
    let ext_m2m_or_d = ln_sum(ext_m2m, ext_m2d);
    let ext_or_int_m2m = ln_sum(ext_m2m, int_m2m);

    // Internally use -inf as log(0) so all comparisons are plain branchless `>` (no NaN checks);
    // convert any NaN transition constants (if any ever occurred) to -inf.
    let to_ninf = |v: f64| if v.is_nan() { f64::NEG_INFINITY } else { v };
    let (ext_d2d, ext_d2m, ext_i2m, ext_m2d) = (to_ninf(ext_d2d), to_ninf(ext_d2m), to_ninf(ext_i2m), to_ninf(ext_m2d));
    let (int_m2i, int_i2i, int_m2m, ext_m2m) = (to_ninf(int_m2i), to_ninf(int_i2i), to_ninf(int_m2m), to_ninf(ext_m2m));
    let (ext_m2m_or_d, ext_or_int_m2m) = (to_ninf(ext_m2m_or_d), to_ninf(ext_or_int_m2m));

    let k = cfg.kmer_len;
    let n = seq.len() - k + 1;
    sc.mu.clear();
    sc.ln_norm.clear();
    sc.neg_inv_denom.clear();
    sc.min_z.clear();
    sc.mu.reserve(n);
    sc.ln_norm.reserve(n);
    sc.neg_inv_denom.reserve(n);
    sc.min_z.reserve(n);
    for i in 0..n {
        let idx = if flip {
            let mut km = [0u8; 16];
            for j in 0..k {
                km[j] = seq[i + k - 1 - j];
            }
            kmer2index(&km[..k], k)
        } else {
            kmer2index(&seq[i..i + k], k)
        };
        let (mu, sg) = cfg.pore_model[idx];
        let g = Gauss::new(mu, sg);
        let lnn = g.norm.ln();
        sc.mu.push(g.mu);
        sc.ln_norm.push(lnn);
        sc.neg_inv_denom.push(-1.0 / g.denom);
        sc.min_z.push(LN_F64_UNDERFLOW + lnn.max(0.0));
    }
    let (mu, ln_norm, neg_inv_denom, min_z) = (&sc.mu[..n], &sc.ln_norm[..n], &sc.neg_inv_denom[..n], &sc.min_z[..n]);
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    let im_params = (int_i2i, int_m2i, ext_i2m, ext_m2m, int_m2m, ext_d2m);

    let n_obs = obs.len();
    let back_len = n_obs * n;
    if sc.back.len() < back_len {
        sc.back.resize(back_len, 0);
    }
    let back = &mut sc.back[..back_len];

    let ninf = f64::NEG_INFINITY;
    for c in &mut sc.cols {
        c.clear();
        c.resize(n, ninf);
    }
    let [i_prev, d_prev, m_prev, i_curr, d_curr, m_curr] = &mut sc.cols;
    let mut start_prev = 0.0f64;

    d_prev[0] = start_prev + ext_m2d;
    for i in 1..n {
        d_prev[i] = d_prev[i - 1] + ext_d2d;
    }

    for t in 0..n_obs {
        let x = (obs[t] - s.shift) / s.scale;
        {
            let (ip, mp_, dp) = (&i_prev[..n], &m_prev[..n], &d_prev[..n]);
            let (ic, mc, dc) = (&mut i_curr[..n], &mut m_curr[..n], &mut d_curr[..n]);
            let bp = &mut back[t * n..(t + 1) * n];

            let d0 = x - mu[0];
            let z0 = (d0 * d0) * neg_inv_denom[0] + ln_norm[0];
            let mp = if z0 >= min_z[0] { z0 } else { ninf };
            // I[0]: 0=I[0], 1=M[0], 2=START
            let (mut v, mut ai): (f64, u8) = (ip[0] + int_i2i, 0);
            let c = mp_[0] + int_m2i;
            if c > v {
                (v, ai) = (c, 1);
            }
            let c = start_prev + int_m2i;
            if c > v {
                (v, ai) = (c, 2);
            }
            ic[0] = v;
            // M[0]: 0=M[0], 1=START
            let (mut v, mut am): (f64, u8) = (mp_[0] + int_m2m + mp, 0);
            let c = start_prev + ext_or_int_m2m + mp;
            if c > v {
                (v, am) = (c, 1);
            }
            mc[0] = v;
            dc[0] = ninf;
            bp[0] = (ai << 2) | am;

            if n > 1 {
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    unsafe {
                        viterbi_im_pass_avx2(n, x, mu, ln_norm, neg_inv_denom, min_z, ip, mp_, dp, ic, mc, bp, im_params);
                    }
                } else {
                    viterbi_im_pass_impl(n, x, mu, ln_norm, neg_inv_denom, min_z, ip, mp_, dp, ic, mc, bp, im_params);
                }
                #[cfg(not(target_arch = "x86_64"))]
                viterbi_im_pass_impl(n, x, mu, ln_norm, neg_inv_denom, min_z, ip, mp_, dp, ic, mc, bp, im_params);

                let mut prev_d = dc[0];
                for i in 1..n {
                    let from_m = mc[i - 1] + ext_m2d;
                    let from_d = prev_d + ext_d2d;
                    let take_d = from_d > from_m;
                    prev_d = if take_d { from_d } else { from_m };
                    dc[i] = prev_d;
                    if take_d {
                        bp[i] |= 16;
                    }
                }
            }
        }
        std::mem::swap(i_prev, i_curr);
        std::mem::swap(m_prev, m_curr);
        std::mem::swap(d_prev, d_curr);
        start_prev = ninf;
    }

    let (d_last, m_last, i_last) = if n_obs == 0 { (ninf, ninf, ninf) } else { (d_prev[n - 1], m_prev[n - 1], i_prev[n - 1]) };
    let v0 = d_last;
    let v1 = m_last + ext_m2m_or_d;
    let v2 = i_last + ext_i2m;
    let (mut best, mut cur_lab) = (v0, LABEL_D);
    if v1 > best {
        best = v1;
        cur_lab = LABEL_M;
    }
    if v2 > best {
        best = v2;
        cur_lab = LABEL_I;
    }
    let score = if best == ninf { f64::NAN } else { best };

    sc.path.clear();
    let mut cur_pos = (n - 1) as i32;
    let mut tt = n_obs;
    while cur_pos >= 0 {
        sc.path.push((cur_pos as u32, cur_lab));
        if tt == 0 {
            if cur_lab == LABEL_D {
                cur_pos -= 1;
            } else {
                // Unreachable I/M at t == 0 matches the zero-initialized backpointer 0 -> D[0] -> START.
                sc.path.push((0, LABEL_D));
                break;
            }
            continue;
        }
        let code = back[(tt - 1) * n + cur_pos as usize];
        match cur_lab {
            LABEL_D => {
                if cur_pos == 0 {
                    break; // D[0] at t > 0 has predecessor START (-1)
                }
                cur_pos -= 1;
                cur_lab = if (code & 16) != 0 { LABEL_D } else { LABEL_M };
            }
            LABEL_M => {
                tt -= 1;
                if cur_pos == 0 {
                    if (code & 3) == 1 {
                        break; // START
                    }
                    cur_lab = LABEL_M;
                } else {
                    match code & 3 {
                        0 => { cur_pos -= 1; cur_lab = LABEL_I; }
                        1 => { cur_pos -= 1; cur_lab = LABEL_M; }
                        2 => { cur_lab = LABEL_M; }
                        _ => { cur_pos -= 1; cur_lab = LABEL_D; }
                    }
                }
            }
            _ => {
                // LABEL_I
                tt -= 1;
                if cur_pos == 0 {
                    match (code >> 2) & 3 {
                        0 => cur_lab = LABEL_I,
                        1 => cur_lab = LABEL_M,
                        _ => break, // START
                    }
                } else {
                    cur_lab = if (code & 4) != 0 { LABEL_M } else { LABEL_I };
                }
            }
        }
    }
    sc.path.reverse();
    score
}

/// The Viterbi as first ported from the C++, kept as the reference the faster `builtin_viterbi` is tested against.
#[cfg(test)]
fn builtin_viterbi_reference(obs: &[f64], seq: &[u8], s: PoreParameters, flip: bool) -> (f64, Vec<(u32, u8)>) {
    let cfg = config();
    let h = &cfg.hmm;
    let ext_d2d = eln(h.external_d2d);
    let ext_d2m = eln(h.external_d2m);
    let ext_i2m = eln(h.external_i2m);
    let ext_m2d = eln(h.external_m2d);
    let int_m2i = eln(h.internal_m2i);
    let int_i2i = eln(h.internal_i2i);
    let int_m2m = eln(1.0 - (1.0 / s.events_per_base));
    let ext_m2m = eln(1.0 - ext_m2d - int_m2i - int_m2m);
    let ext_m2m_or_d = ln_sum(ext_m2m, ext_m2d);
    let ext_or_int_m2m = ln_sum(ext_m2m, int_m2m);

    let k = cfg.kmer_len;
    let n = seq.len() - k + 1;
    let gauss: Vec<Gauss> = (0..n)
        .map(|i| {
            let idx = if flip {
                let mut km = seq[i..i + k].to_vec();
                km.reverse();
                kmer2index(&km, k)
            } else {
                kmer2index(&seq[i..i + k], k)
            };
            let (mu, sg) = cfg.pore_model[idx];
            Gauss::new(mu, sg)
        })
        .collect();

    let nt = obs.len() + 1;
    // backtrace[state][t]: previous state (-1 = start) and previous time
    let mut bs = vec![0i32; 3 * n * nt];
    let mut bt = vec![0u32; 3 * n * nt];
    let (d_off, m_off, i_off) = (0usize, n, 2 * n);
    let at = |state: usize, t: usize| state * nt + t;

    let nan = f64::NAN;
    let mut i_prev = vec![nan; n];
    let mut d_prev = vec![nan; n];
    let mut m_prev = vec![nan; n];
    let mut i_curr = vec![nan; n];
    let mut d_curr = vec![nan; n];
    let mut m_curr = vec![nan; n];
    let mut start_prev = 0.0f64;

    d_prev[0] = if start_prev.is_nan() { nan } else { start_prev + ext_m2d };
    bs[at(d_off, 0)] = -1;
    for i in 1..n {
        d_prev[i] = d_prev[i - 1] + ext_d2d;
        bs[at(i + d_off, 0)] = (i - 1 + d_off) as i32;
    }

    for t in 0..obs.len() {
        let x = (obs[t] - s.shift) / s.scale;
        let mp = gauss[0].ln_pdf(x);
        let ins = 0.0;

        let (v, a) = ln_arg_max([i_prev[0] + int_i2i + ins, m_prev[0] + int_m2i + ins, start_prev + int_m2i + ins]);
        i_curr[0] = v;
        bs[at(i_off, t + 1)] = match a { 0 => i_off as i32, 1 => m_off as i32, _ => -1 };
        bt[at(i_off, t + 1)] = t as u32;

        let (v, a) = ln_arg_max([m_prev[0] + int_m2m + mp, start_prev + ext_or_int_m2m + mp]);
        m_curr[0] = v;
        bs[at(m_off, t + 1)] = if a == 0 { m_off as i32 } else { -1 };
        bt[at(m_off, t + 1)] = t as u32;

        d_curr[0] = nan;
        bs[at(d_off, t + 1)] = -1;
        bt[at(d_off, t + 1)] = (t + 1) as u32;

        for i in 1..n {
            let mp = gauss[i].ln_pdf(x);
            let (v, a) = ln_arg_max([i_prev[i] + int_i2i + ins, m_prev[i] + int_m2i + ins]);
            i_curr[i] = v;
            bs[at(i + i_off, t + 1)] = if a == 0 { (i + i_off) as i32 } else { (i + m_off) as i32 };
            bt[at(i + i_off, t + 1)] = t as u32;

            let (v, a) = ln_arg_max([
                i_prev[i - 1] + ext_i2m + mp,
                m_prev[i - 1] + ext_m2m + mp,
                m_prev[i] + int_m2m + mp,
                d_prev[i - 1] + ext_d2m + mp,
            ]);
            m_curr[i] = v;
            bs[at(i + m_off, t + 1)] = match a {
                0 => (i - 1 + i_off) as i32,
                1 => (i - 1 + m_off) as i32,
                2 => (i + m_off) as i32,
                _ => (i - 1 + d_off) as i32,
            };
            bt[at(i + m_off, t + 1)] = t as u32;
        }
        for i in 1..n {
            let (v, a) = ln_arg_max([m_curr[i - 1] + ext_m2d, d_curr[i - 1] + ext_d2d]);
            d_curr[i] = v;
            bs[at(i + d_off, t + 1)] = if a == 0 { (i - 1 + m_off) as i32 } else { (i - 1 + d_off) as i32 };
            bt[at(i + d_off, t + 1)] = (t + 1) as u32;
        }
        std::mem::swap(&mut i_prev, &mut i_curr);
        std::mem::swap(&mut m_prev, &mut m_curr);
        std::mem::swap(&mut d_prev, &mut d_curr);
        i_curr.fill(nan);
        m_curr.fill(nan);
        d_curr.fill(nan);
        start_prev = nan;
    }
    // after the swap the latest column lives in *_prev
    let (d_last, m_last, i_last) = if obs.is_empty() {
        (d_curr[n - 1], m_curr[n - 1], i_curr[n - 1])
    } else {
        (d_prev[n - 1], m_prev[n - 1], i_prev[n - 1])
    };
    let (score, a) = ln_arg_max([d_last, m_last + ext_m2m_or_d, i_last + ext_i2m]);
    let mut old: i64 = match a { 0 => (d_off + n - 1) as i64, 1 => (m_off + n - 1) as i64, _ => (i_off + n - 1) as i64 };
    let mut tt = obs.len();
    let mut path = Vec::with_capacity(obs.len() + n);
    while old != -1 {
        let o = old as usize;
        let new = bs[at(o, tt)] as i64;
        tt = bt[at(o, tt)] as usize;
        if o < m_off {
            path.push((o as u32, LABEL_D));
        } else if o < i_off {
            path.push(((o - m_off) as u32, LABEL_M));
        } else {
            path.push(((o - i_off) as u32, LABEL_I));
        }
        old = new;
    }
    path.reverse();
    (score, path)
}

#[cfg(test)]
mod viterbi_tests {
    use super::*;

    #[test]
    fn ln_gt_matches_ln_greater_than() {
        let v = [f64::NAN, f64::NEG_INFINITY, -745.2, -1.0, -0.0, 0.0, 1e-300, 3.5, f64::INFINITY];
        for &x in &v {
            for &y in &v {
                assert_eq!(ln_gt(x, y), ln_greater_than(x, y), "{x} {y}");
            }
        }
    }

    /// Random windows, including observations far from any level (emission underflows to log(0)), no observations,
    /// and single-state sequences: same score bits and same path.
    #[test]
    fn matches_reference() {
        let cfg = config();
        let k = cfg.kmer_len;
        let mut x: u64 = 0x9e3779b97f4a7c15;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut sc = ViterbiScratch::default();
        let mut cases = 0;
        for case in 0..3000 {
            let n_states = match case % 7 {
                0 => 1,
                1 => 2,
                _ => 1 + (rnd() % 70) as usize,
            };
            let seq: Vec<u8> = (0..n_states + k - 1).map(|_| b"ACGT"[(rnd() % 4) as usize]).collect();
            let n_obs = match case % 11 {
                0 => 0,
                1 => 1,
                _ => (rnd() % 160) as usize,
            };
            let s = PoreParameters {
                shift: (rnd() % 400) as f64 / 10.0 - 20.0,
                scale: 0.5 + (rnd() % 300) as f64 / 100.0,
                events_per_base: [1.05, 1.3, 1.7, 2.5, 6.0][(rnd() % 5) as usize],
            };
            let obs: Vec<f64> = (0..n_obs)
                .map(|j| {
                    let level = if n_states > 0 { cfg.pore_model[kmer2index(&seq[(j * n_states / n_obs.max(1)).min(n_states - 1)..], k)].0 } else { 0.0 };
                    let noise = (rnd() % 2001) as f64 / 1000.0 - 1.0;
                    let v = match rnd() % 20 {
                        0 => level + 60.0 * noise, // far outlier
                        1 => 249.0 * noise.abs(),
                        _ => level + 0.4 * noise,
                    };
                    v * s.scale + s.shift
                })
                .collect();
            for flip in [false, true] {
                let (want_score, want_path) = builtin_viterbi_reference(&obs, &seq, s, flip);
                let got_score = builtin_viterbi(&obs, &seq, s, flip, &mut sc);
                if want_score.is_nan() {
                    assert!(got_score.is_nan(), "case {case} flip {flip}: got {got_score} want NaN");
                } else {
                    assert!((got_score - want_score).abs() < 1e-10, "case {case} flip {flip}: got {got_score} want {want_score}");
                }
                assert_eq!(sc.path, want_path, "case {case} flip {flip}");
                cases += 1;
            }
        }
        assert_eq!(cases, 6000);
    }
}

pub fn reference_defined(s: &[u8]) -> bool {
    s.iter().all(|&b| matches!(b, b'A' | b'T' | b'G' | b'C'))
}

thread_local! {
    static VITERBI_SCRATCH: std::cell::RefCell<ViterbiScratch> = std::cell::RefCell::new(ViterbiScratch::default());
}

/// eventalign. `emit_text` builds the human-readable `align` output; detect does not need it.
pub fn eventalign(r: &mut Read, total_window: usize, emit_text: bool) {
    VITERBI_SCRATCH.with(|cell| {
        let mut viterbi = cell.borrow_mut();
        eventalign_with_scratch(r, total_window, emit_text, &mut viterbi);
    });
}

fn eventalign_with_scratch(r: &mut Read, total_window: usize, emit_text: bool, viterbi: &mut ViterbiScratch) {
    let cfg = config();
    let k = cfg.kmer_len;
    let mut read_head: i32 = 0;
    let mut running_ins: i32 = 0;
    let mut out = String::new();
    if emit_text {
        out = format!(">{} {} {} {} {}\n", r.read_id, r.reference_mapped_to, r.ref_start, r.ref_end, r.strand);
    }
    let refseq = std::mem::take(&mut r.reference_seq);
    let ref_len = refseq.len();
    if ref_len < k || r.scalings.events_per_base <= 1.0 || !r.scalings.events_per_base.is_finite() {
        r.qc_passed = false;
        r.reference_seq = refseq;
        r.hr_eventalign_out = out;
        return;
    }
    let mut ri: usize = 0;
    let mut means: Vec<f64> = Vec::new();
    let mut evs: Vec<(usize, usize)> = Vec::new();
    while ri < ref_len - k + 1 {
        let ins_rate = running_ins as f64 / (read_head + 1) as f64;
        if ins_rate > 0.2 {
            r.qc_passed = false;
            r.reference_seq = refseq;
            r.hr_eventalign_out = out;
            return;
        }
        let bases_to_end = (ref_len - ri) as u32;
        let mut wl = bases_to_end.min(total_window as u32) as usize;
        if bases_to_end as f64 > 1.5 * total_window as f64 {
            let blen = (1.5 * wl as f64) as usize;
            let brk = &refseq[ri..(ri + blen).min(ref_len)];
            if !reference_defined(brk) {
                ri += wl;
                continue;
            }
            let lim = 1.5 * wl as f64 - k as f64 - 1.0;
            let mut i = wl;
            while (i as f64) < lim {
                let m = cfg.pore_model[kmer2index(&brk[i..], k)].0;
                let mb = cfg.pore_model[kmer2index(&brk[i - 1..], k)].0;
                let mf = cfg.pore_model[kmer2index(&brk[i + 1..], k)].0;
                if (m - mf).abs() > 0.75 && (m - mb).abs() > 0.75 {
                    wl = i + k;
                    break;
                }
                i += 1;
            }
        }
        let snippet = &refseq[ri..(ri + wl).min(ref_len)];
        if !reference_defined(snippet) {
            ri += wl;
            continue;
        }

        means.clear();
        evs.clear();
        let lo_q = r.ref_to_query.get_or_insert_default(ri);
        let hi_q = r.ref_to_query.get_or_insert_default(ri + wl - k + 1);
        let mut first = true;
        let mut j = read_head as usize;
        while j < r.event_alignment.len() {
            let (e, q) = r.event_alignment[j];
            if lo_q <= q && q < hi_q {
                if first {
                    read_head = j as i32;
                    first = false;
                }
                let ev = r.events[e as usize];
                if 0.0 < ev.mean && ev.mean < 250.0 {
                    means.push(ev.mean);
                    evs.push((ev.raw_lo, ev.raw_hi));
                }
            }
            if q >= hi_q {
                break;
            }
            j += 1;
        }
        if means.len() < 2 {
            ri += wl;
            continue;
        }
        let reference_coord: i32 =
            if r.is_reverse { r.ref_end - ri as i32 - (k / 2) as i32 } else { r.ref_start + ri as i32 + (k / 2) as i32 };
        builtin_viterbi(&means, snippet, r.scalings, false, viterbi);
        let labels = &viterbi.path;

        let mut last_m_ev = 0usize;
        let mut last_m_ref = 0usize;
        let mut ev_idx = 0usize;
        for &(pos, lab) in labels {
            if lab == LABEL_M {
                last_m_ev = ev_idx;
                last_m_ref = pos as usize;
            }
            if lab != LABEL_D {
                ev_idx += 1;
            }
        }
        // a path that doesn't emit each collected event once (e.g. from nan emissions) would index past evs
        if ev_idx != evs.len() {
            r.qc_passed = false;
            r.reference_seq = refseq;
            r.hr_eventalign_out = out;
            return;
        }

        ev_idx = 0;
        for &(pos, lab) in labels {
            if lab == LABEL_D {
                continue;
            }
            let pos = pos as usize;
            let kmer_strand = &refseq[ri + pos..(ri + pos + k).min(ref_len)];
            let event_coord: u32 =
                if r.is_reverse { (reference_coord - pos as i32 - 1) as u32 } else { (reference_coord + pos as i32) as u32 };
            let kmer_ref: Vec<u8> = if emit_text {
                if r.is_reverse {
                    reverse_complement(std::str::from_utf8(kmer_strand).unwrap()).into_bytes()
                } else {
                    kmer_strand.to_vec()
                }
            } else {
                Vec::new()
            };
            let idx_ref = (ri + pos + k / 2) as u32;
            let idx_query = r.ref_to_query.at(idx_ref as usize);
            let (lo, hi) = evs[ev_idx];
            if lab == LABEL_M {
                if !emit_text && r.ref_coord_to_calls.is_empty() {
                    r.add_signal_slice(kmer_strand, event_coord, idx_query, idx_ref, lo, hi, r.scalings.shift, r.scalings.scale);
                } else {
                    let level = if emit_text { cfg.pore_model[kmer2index(kmer_strand, k)].0 } else { 0.0 };
                    let calls = if r.ref_coord_to_calls.is_empty() { None } else { r.ref_coord_to_calls.get(&event_coord).copied() };
                    for raw_i in lo..hi {
                        let scaled = (r.raw[raw_i] - r.scalings.shift) / r.scalings.scale;
                        if emit_text {
                            push_line(&mut out, event_coord, &kmer_ref, scaled, kmer_strand, level);
                        }
                        match calls {
                            Some((a, b)) => {
                                if emit_text {
                                    out.pop();
                                    out.push('\t');
                                    out.push_str(&fmt_f(a));
                                    out.push('\t');
                                    out.push_str(&fmt_f(b));
                                    out.push('\n');
                                }
                            }
                            None => r.add_signal(kmer_strand, event_coord, idx_query, idx_ref, scaled),
                        }
                    }
                }
            } else if lab == LABEL_I && ev_idx < last_m_ev {
                if emit_text {
                    for raw_i in lo..hi {
                        let scaled = (r.raw[raw_i] - r.scalings.shift) / r.scalings.scale;
                        out.push_str(&event_coord.to_string());
                        out.push('\t');
                        out.push_str(std::str::from_utf8(&kmer_ref).unwrap());
                        out.push('\t');
                        out.push_str(&fmt_f(scaled));
                        out.push('\t');
                        out.extend(std::iter::repeat('N').take(k));
                        out.push_str("\t0\n");
                    }
                }
                running_ins += 1;
            }
            ev_idx += 1;
        }
        read_head += last_m_ev as i32 + 1;
        ri += last_m_ref + 1;
    }
    r.reference_seq = refseq;
    r.hr_eventalign_out = out;
    // a short read can have every window skipped and no aligned positions, which run_cnn can't take
    r.qc_passed = r.ref_coord_to_ap.len() > 0;
}

fn push_line(out: &mut String, coord: u32, kmer_ref: &[u8], scaled: f64, kmer_strand: &[u8], level: f64) {
    out.push_str(&coord.to_string());
    out.push('\t');
    out.push_str(std::str::from_utf8(kmer_ref).unwrap());
    out.push('\t');
    out.push_str(&fmt_f(scaled));
    out.push('\t');
    out.push_str(std::str::from_utf8(kmer_strand).unwrap());
    out.push('\t');
    out.push_str(&fmt_f(level));
    out.push('\n');
}

const ALIGN_HELP: &str = "align: DNAscent executable that generates a BrdU- and EdU-aware event alignment.
To run DNAscent align, do:
   DNAscent align -b /path/to/alignment.bam -r /path/to/reference.fasta -i /path/to/index.dnascent -o /path/to/output.align
Required arguments are:
  -b,--bam                  path to alignment BAM file,
  -r,--reference            path to genome reference in fasta format,
  -i,--index                path to DNAscent index,
  -o,--output               path to output file that will be generated.
Optional arguments are:
  -t,--threads              number of threads (default is 1 thread),
  -m,--maxReads             maximum number of reads to consider,
  -q,--quality              minimum mapping quality (default is 20),
  -l,--length               minimum read length in bp (default is 100).
DNAscent is under active development by the Boemo Group, Department of Pathology, University of Cambridge (https://www.boemogroup.org/).
Please submit bug reports to GitHub Issues (https://github.com/MBoemo/DNAscent/issues).";

pub enum Outcome {
    Missing(String),
    Failed,
    DoneText(String),
}

/// Appends `\t{a}\t{b}` to eventalign match lines whose coordinate appears in `calls`, avoiding a second Viterbi pass in `trainCNN`.
pub fn annotate_eventalign(raw_text: &str, calls: &std::collections::BTreeMap<u32, (f64, f64)>) -> String {
    if calls.is_empty() {
        return raw_text.to_string();
    }
    use std::fmt::Write as _;
    let mut out = String::with_capacity(raw_text.len() + calls.len() * 20);
    for line in raw_text.lines() {
        out.push_str(line);
        if !line.starts_with('>') {
            if let Some(tab) = line.find('\t') {
                if let Ok(coord) = line[..tab].parse::<u32>() {
                    // Insertion lines end with "N\t0.000000" (or kmer "NNNNNNNNN") and never receive calls.
                    let is_ins = line.split('\t').nth(1).is_some_and(|km| km.starts_with('N'));
                    if !is_ins {
                        if let Some(&(a, b)) = calls.get(&coord) {
                            let _ = write!(out, "\t{}\t{}", fmt_f(a), fmt_f(b));
                        }
                    }
                }
            }
        }
        out.push('\n');
    }
    out
}

pub fn align_main(argv: &[String]) -> i32 {
    use crate::detect::{load_signal, open_log, passing_records, ref_mismatch_exit};
    use std::io::Write;
    let a = crate::runargs::parse(argv, ALIGN_HELP, &[]);
    let index = crate::data_io::parse_index(&a.index);
    let reference = crate::data_io::import_reference_pfasta(&a.reference);
    let f = std::fs::File::create(&a.output).unwrap_or_else(|_| crate::common::throw("IOerror", format!("Could not open file: {}", a.output)));
    let mut out = std::io::BufWriter::with_capacity(1 << 20, f);
    print!("Opening bam file... ");
    let reader = crate::hts::BamReader::open(&a.bam, a.threads.min(4)).unwrap_or_else(|_| crate::common::throw("IOerror", format!("Could not open file: {}", a.bam)));
    println!("ok.");
    let mut log = open_log(&a.output, ".align.log");
    let buffer = if a.threads <= 4 { a.threads } else { 4 * a.threads };
    let cap = a.max_reads.map(|m| (m.max(0) as usize / buffer + 1) * buffer);
    let names = reader.target_names();
    let (mut prog, mut failed) = (0u32, 0u32);
    let records = passing_records(reader, a.min_q, a.min_l).take(cap.unwrap_or(usize::MAX));
    let work = |rec| {
        let mut r = Read::new(rec, &names, &index, &reference);
        if r.ref_mismatch {
            ref_mismatch_exit(&r);
        }
        if r.missing {
            return Outcome::Missing(r.read_id);
        }
        load_signal(&mut r);
        crate::events::normalise_events(&mut r, false);
        if r.event_alignment.is_empty() {
            return Outcome::Failed;
        }
        eventalign(&mut r, config().window_length_align, true);
        if !r.qc_passed {
            return Outcome::Failed;
        }
        Outcome::DoneText(r.hr_eventalign_out)
    };
    crate::pipeline::run_ordered(a.threads, records, work, |o| {
        prog += 1;
        match o {
            Outcome::Missing(id) => writeln!(log, "ReadID {id} missing from index. Skipping.").unwrap(),
            Outcome::Failed => failed += 1,
            Outcome::DoneText(text) => out.write_all(text.as_bytes()).unwrap(),
        }
        if prog % 100 == 0 {
            let _ = write!(std::io::stdout(), "\rProcessed {prog} reads (failed: {failed})...");
            let _ = std::io::stdout().flush();
        }
    });
    out.flush().unwrap();
    if !a.max_reads.is_some_and(|m| prog as i64 > m as i64) {
        println!();
    }
    0
}
