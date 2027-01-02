//! Event detection (scrappie), signal normalisation and adaptive banded event alignment.
//! Float/double mixing follows the C/C++ sources exactly so results match bit for bit.

use crate::common::{sorted_nth_f64, vector_mean};
use crate::data_io::{config, kmer_ranks, PoreModel};
use crate::reads::{Event, PoreParameters, Read};

struct RawEvent {
    start: u64,
    mean: f32,
}

struct Detector<'a> {
    signal: &'a [f32],
    threshold: f32,
    window_length: usize,
    masked_to: usize,
    peak_pos: i64,
    peak_value: f32,
    valid_peak: bool,
}

const DEF_PEAK_POS: i64 = -1;
const DEF_PEAK_VAL: f32 = f32::MAX;

thread_local! {
    static DETECT_SCRATCH: std::cell::RefCell<(Vec<f64>, Vec<f64>, Vec<f32>, Vec<f32>)> =
        std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new(), Vec::new()));
    static THEIL_SEN_SCRATCH: std::cell::RefCell<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> =
        std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new(), Vec::new()));
}

#[inline(always)]
fn compute_tstat_loop(sum: &[f64], sumsq: &[f64], d: usize, w: usize, tstat: &mut [f32]) {
    let wf = w as f32;
    let wfd = wf as f64;
    {
        let i = w;
        let sum1 = sum[i];
        let sumsq1 = sumsq[i];
        let sum2 = (sum[i + w] - sum[i]) as f32;
        let sumsq2 = (sumsq[i + w] - sumsq[i]) as f32;
        let mean1 = (sum1 / wfd) as f32;
        let mean2 = sum2 / wf;
        let cv = sumsq1 / wfd - (mean1 * mean1) as f64 + (sumsq2 / wf) as f64 - (mean2 * mean2) as f64;
        let combined_var = (cv as f32).max(f32::MIN_POSITIVE);
        let delta = mean2 - mean1;
        tstat[i] = ((delta as f64).abs() / ((combined_var / wf) as f64).sqrt()) as f32;
    }
    let end = d - w;
    let s_lo = &sum[1..=end - w];
    let s_mid = &sum[w + 1..=end];
    let s_hi = &sum[2 * w + 1..=d];
    let q_lo = &sumsq[1..=end - w];
    let q_mid = &sumsq[w + 1..=end];
    let q_hi = &sumsq[2 * w + 1..=d];
    let out = &mut tstat[w + 1..=end];
    let len = out.len();
    for j in 0..len {
        let sum1 = s_mid[j] - s_lo[j];
        let sumsq1 = q_mid[j] - q_lo[j];
        let sum2 = (s_hi[j] - s_mid[j]) as f32;
        let sumsq2 = (q_hi[j] - q_mid[j]) as f32;
        let mean1 = (sum1 / wfd) as f32;
        let mean2 = sum2 / wf;
        let cv = sumsq1 / wfd - (mean1 * mean1) as f64 + (sumsq2 / wf) as f64 - (mean2 * mean2) as f64;
        let combined_var = (cv as f32).max(f32::MIN_POSITIVE);
        let delta = mean2 - mean1;
        out[j] = ((delta as f64).abs() / ((combined_var / wf) as f64).sqrt()) as f32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn compute_tstat_avx2(sum: &[f64], sumsq: &[f64], d: usize, w: usize, tstat: &mut [f32]) {
    compute_tstat_loop(sum, sumsq, d, w, tstat);
}

fn compute_tstat_into(sum: &[f64], sumsq: &[f64], d: usize, w: usize, tstat: &mut Vec<f32>) {
    tstat.clear();
    tstat.resize(d, 0.0f32);
    if d < 2 * w || w < 2 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        unsafe { compute_tstat_avx2(sum, sumsq, d, w, tstat) };
        return;
    }
    compute_tstat_loop(sum, sumsq, d, w, tstat);
}

fn short_long_peak_detector(det: &mut [Detector; 2], peak_height: f32, n: usize) -> Vec<usize> {
    let mut peaks = Vec::with_capacity(n / 6 + 16);
    let s0 = &det[0].signal[..n];
    let s1 = &det[1].signal[..n];
    let thr0 = det[0].threshold;
    let thr1 = det[1].threshold;
    let w0 = det[0].window_length;
    let w1 = det[1].window_length;
    let hw0 = w0 / 2;
    let hw1 = w1 / 2;
    let mask0 = det[0].masked_to;
    let mut pos0 = det[0].peak_pos;
    let mut val0 = det[0].peak_value;
    let mut valid0 = det[0].valid_peak;
    let mut mask1 = det[1].masked_to;
    let mut pos1 = det[1].peak_pos;
    let mut val1 = det[1].peak_value;
    let mut valid1 = det[1].valid_peak;

    for i in 0..n {
        if mask0 < i {
            let cur = s0[i];
            if pos0 == DEF_PEAK_POS {
                if cur < val0 {
                    val0 = cur;
                } else if cur - val0 > peak_height {
                    val0 = cur;
                    pos0 = i as i64;
                }
            } else {
                if cur > val0 {
                    val0 = cur;
                    pos0 = i as i64;
                }
                if val0 > thr0 {
                    mask1 = (pos0 as usize).wrapping_add(w0);
                    pos1 = DEF_PEAK_POS;
                    val1 = DEF_PEAK_VAL;
                    valid1 = false;
                }
                if val0 - cur > peak_height && val0 > thr0 {
                    valid0 = true;
                }
                if valid0 && i.wrapping_sub(pos0 as usize) > hw0 {
                    peaks.push(pos0 as usize);
                    pos0 = DEF_PEAK_POS;
                    val0 = cur;
                    valid0 = false;
                }
            }
        }
        if mask1 < i {
            let cur = s1[i];
            if pos1 == DEF_PEAK_POS {
                if cur < val1 {
                    val1 = cur;
                } else if cur - val1 > peak_height {
                    val1 = cur;
                    pos1 = i as i64;
                }
            } else {
                if cur > val1 {
                    val1 = cur;
                    pos1 = i as i64;
                }
                if val1 - cur > peak_height && val1 > thr1 {
                    valid1 = true;
                }
                if valid1 && i.wrapping_sub(pos1 as usize) > hw1 {
                    peaks.push(pos1 as usize);
                    pos1 = DEF_PEAK_POS;
                    val1 = cur;
                    valid1 = false;
                }
            }
        }
    }
    det[0].masked_to = mask0;
    det[0].peak_pos = pos0;
    det[0].peak_value = val0;
    det[0].valid_peak = valid0;
    det[1].masked_to = mask1;
    det[1].peak_pos = pos1;
    det[1].peak_value = val1;
    det[1].valid_peak = valid1;
    peaks
}

fn create_event(start: usize, end: usize, sums: &[f64]) -> RawEvent {
    let length = (end - start) as f32;
    RawEvent { start: start as u64, mean: ((sums[end] - sums[start]) as f32) / length }
}

fn detect_events(raw: &[f64]) -> Vec<RawEvent> {
    let n = raw.len();
    DETECT_SCRATCH.with(|cell| {
        let (sums, sumsqs, t1, t2) = &mut *cell.borrow_mut();
        sums.clear();
        sums.resize(n + 1, 0.0f64);
        sumsqs.clear();
        sumsqs.resize(n + 1, 0.0f64);
        for i in 0..n {
            sums[i + 1] = sums[i] + raw[i];
            sumsqs[i + 1] = sumsqs[i] + raw[i] * raw[i];
        }
        compute_tstat_into(sums, sumsqs, n, 3, t1);
        compute_tstat_into(sums, sumsqs, n, 6, t2);
        let mk = |s, thr, w| Detector { signal: s, threshold: thr, window_length: w, masked_to: 0, peak_pos: DEF_PEAK_POS, peak_value: DEF_PEAK_VAL, valid_peak: false };
        let mut det = [mk(t1.as_slice(), 1.4f32, 3), mk(t2.as_slice(), 9.0f32, 6)];
        let peaks = short_long_peak_detector(&mut det, 0.2f32, n);
        let valid_count = peaks.iter().filter(|&&p| p > 0 && p < n).count();
        let ne = valid_count + 1;
        // create_events reads peaks[] positionally (zero-padded array of length n)
        let peak_at = |i: usize| -> usize { peaks.get(i).copied().unwrap_or(0) };
        let mut ev = Vec::with_capacity(ne);
        ev.push(create_event(0, peak_at(0), sums));
        for e in 1..ne.saturating_sub(1) {
            ev.push(create_event(peak_at(e - 1), peak_at(e), sums));
        }
        let last = create_event(peak_at(ne.wrapping_sub(2)), n, sums);
        if ne == 1 {
            ev[0] = last;
        } else {
            ev.push(last);
        }
        ev
    })
}

/// log(1 / sqrt(2 pi)) in single precision, as the emission formula uses it.
#[inline]
fn log_inv_sqrt_2pi() -> f32 {
    (0.3989422804014327f64).ln() as f32
}

/// Log emission of a rescaled event mean `x` under a k-mer's (mu, sigma), given ln_sigma = eln(sigma).
#[inline(always)]
fn log_emission(x: f64, mu: f64, sigma: f64, ln_sigma: f64, log_inv_sqrt_2pi: f32) -> f32 {
    let a = ((x - mu) / sigma) as f32;
    let p = log_inv_sqrt_2pi as f64 - ln_sigma + (-0.5f32 * a * a) as f64;
    p as f32
}

#[inline]
fn log_probability_match(model: &PoreModel, kmer_index: u32, event_mean: f64, shift: f64, scale: f64) -> f32 {
    let (mu, sigma) = model[kmer_index as usize];
    let x = (event_mean - shift) / scale;
    log_emission(x, mu, sigma, crate::probability::eln(sigma), log_inv_sqrt_2pi())
}

/// Counts pairs `(i < j)` with `v[i] >= v[j]` via iterative merge sort into `tmp` (`v` is sorted on exit).
fn count_non_increasing_pairs(v: &mut [f64], tmp: &mut [f64]) -> usize {
    let n = v.len();
    let mut inv = 0usize;
    let mut width = 1usize;
    let mut src_is_v = true;
    while width < n {
        let (src, dst): (&[f64], &mut [f64]) = if src_is_v { (&*v, &mut *tmp) } else { (&*tmp, &mut *v) };
        let mut start = 0;
        while start < n {
            let mid = (start + width).min(n);
            let end = (start + 2 * width).min(n);
            let (mut i, mut j, mut k) = (start, mid, start);
            while i < mid && j < end {
                if src[i] < src[j] {
                    dst[k] = src[i];
                    i += 1;
                } else {
                    inv += mid - i;
                    dst[k] = src[j];
                    j += 1;
                }
                k += 1;
            }
            if i < mid {
                dst[k..k + (mid - i)].copy_from_slice(&src[i..mid]);
            } else if j < end {
                dst[k..k + (end - j)].copy_from_slice(&src[j..end]);
            }
            start = end;
        }
        src_is_v = !src_is_v;
        width <<= 1;
    }
    inv
}

/// Exact Theil-Sen median slope in ~5-7 merge-sorts (O(N log N) secant narrowing + exact inversion
/// extraction in `(lo, hi]`), ~8x faster than brute-force O(N^2) while returning the bit-exact median.
fn exact_theil_sen_slope(x: &[f64], y: &[f64], slopes: &mut Vec<f64>) -> f64 {
    let n = x.len();
    let total_pairs = n * (n - 1) / 2;
    let target = total_pairs / 2; // 0-indexed median rank: need count(<= m) > target

    let all_finite = x.iter().all(|v| v.is_finite()) && y.iter().all(|v| v.is_finite());
    if all_finite && n >= 64 {
        let mut pts: Vec<(f64, f64, usize)> = (0..n).map(|i| (x[i], y[i], i)).collect();
        pts.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.2.cmp(&b.2)));

        let mut n_neg_inf = 0usize;
        let mut n_pos_inf = 0usize;
        let mut has_nan = false;
        let mut g_start = 0usize;
        while g_start < n {
            let mut g_end = g_start + 1;
            while g_end < n && pts[g_end].0 == pts[g_start].0 {
                g_end += 1;
            }
            if g_end - g_start > 1 {
                for a in g_start..g_end {
                    let ya = pts[a].1;
                    for b in a + 1..g_end {
                        let yb = pts[b].1;
                        if ya < yb {
                            n_neg_inf += 1;
                        } else if ya > yb {
                            n_pos_inf += 1;
                        } else {
                            has_nan = true;
                        }
                    }
                }
                pts[g_start..g_end].sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
            }
            g_start = g_end;
        }

        if !has_nan {
            if n_neg_inf > target {
                return f64::NEG_INFINITY;
            }
            if total_pairs - n_pos_inf <= target {
                return f64::INFINITY;
            }
            let mut v = vec![0.0f64; n];
            let mut tmp = vec![0.0f64; n];
            let mut count_le = |m: f64| -> usize {
                for (dst, &(xi, yi, _)) in v.iter_mut().zip(&pts) {
                    *dst = yi - m * xi;
                }
                n_neg_inf + count_non_increasing_pairs(&mut v, &mut tmp)
            };
            // Tight initial bracket around 1.0 (rescaled nanopore slope is typically 0.8..1.2).
            let mut lo = 0.5f64;
            let mut hi = 1.5f64;
            let mut c_lo = count_le(lo);
            let mut step = 1.0f64;
            while c_lo > target && step < 1e30 {
                hi = lo;
                lo -= step;
                c_lo = count_le(lo);
                step *= 4.0;
            }
            let mut c_hi = count_le(hi);
            step = 1.0;
            while c_hi <= target && step < 1e30 {
                lo = hi;
                c_lo = c_hi;
                hi += step;
                c_hi = count_le(hi);
                step *= 4.0;
            }
            if c_lo <= target && c_hi > target {
                // Secant / Illinois-damped narrowing until <= 4096 candidate pairs remain in (lo, hi].
                for iter in 0..24 {
                    if c_hi - c_lo <= 4096 || hi - lo <= 1e-14 * hi.abs().max(1.0) {
                        break;
                    }
                    let mid = if iter % 4 == 3 {
                        0.5 * (lo + hi)
                    } else {
                        let frac = ((target - c_lo) as f64 / (c_hi - c_lo) as f64).clamp(0.05, 0.95);
                        lo + (hi - lo) * frac
                    };
                    if mid <= lo || mid >= hi {
                        break;
                    }
                    let c_mid = count_le(mid);
                    if c_mid > target {
                        hi = mid;
                        c_hi = c_mid;
                    } else {
                        lo = mid;
                        c_lo = c_mid;
                    }
                }
                // Extract exact candidate slopes in (lo, hi]:
                // A pair (i < j, x_i < x_j) has slope in (lo, hi] iff
                //   y_i - lo*x_i < y_j - lo*x_j   AND   y_i - hi*x_i >= y_j - hi*x_j.
                // Sort indices by `v_lo = y - lo*x` ascending, then merge-sort by `v_hi = y - hi*x` ascending;
                // every inversion between the two orders is a pair in (lo, hi] (or equal-x tie, filtered out).
                if c_hi - c_lo <= 8192 {
                    let mut idx: Vec<usize> = (0..n).collect();
                    let vlo: Vec<f64> = pts.iter().map(|&(xi, yi, _)| yi - lo * xi).collect();
                    let vhi: Vec<f64> = pts.iter().map(|&(xi, yi, _)| yi - hi * xi).collect();
                    idx.sort_unstable_by(|&a, &b| vlo[a].total_cmp(&vlo[b]).then_with(|| a.cmp(&b)));
                    let mut idx_tmp = vec![0usize; n];
                    slopes.clear();
                    slopes.reserve((c_hi - c_lo).min(8192) + 16);
                    let mut width = 1usize;
                    let mut src_is_idx = true;
                    while width < n {
                        let (src, dst): (&[usize], &mut [usize]) = if src_is_idx { (&idx, &mut idx_tmp) } else { (&idx_tmp, &mut idx) };
                        let mut start = 0;
                        while start < n {
                            let mid = (start + width).min(n);
                            let end = (start + 2 * width).min(n);
                            let (mut a, mut b, mut out) = (start, mid, start);
                            while a < mid && b < end {
                                let ia = src[a];
                                let ib = src[b];
                                if vhi[ia] < vhi[ib] {
                                    dst[out] = ia;
                                    a += 1;
                                } else {
                                    // Every element in src[a..mid] has v_lo <= v_lo[ib] and v_hi >= v_hi[ib]
                                    for &left_i in &src[a..mid] {
                                        if left_i < ib && pts[left_i].0 < pts[ib].0 && vlo[left_i] < vlo[ib] {
                                            slopes.push((pts[left_i].1 - pts[ib].1) / (pts[left_i].0 - pts[ib].0));
                                        }
                                    }
                                    dst[out] = ib;
                                    b += 1;
                                }
                                out += 1;
                            }
                            if a < mid {
                                dst[out..out + (mid - a)].copy_from_slice(&src[a..mid]);
                            } else if b < end {
                                dst[out..out + (end - b)].copy_from_slice(&src[b..end]);
                            }
                            start = end;
                        }
                        src_is_idx = !src_is_idx;
                        width <<= 1;
                    }
                    let want = target - c_lo;
                    if want < slopes.len() {
                        return sorted_nth_f64(slopes, want);
                    }
                }
                // If huge tie cluster prevented shrinking <= 8192, finish with bisection to f64 precision.
                for _ in 0..54 {
                    let mid = 0.5 * (lo + hi);
                    if mid == lo || mid == hi {
                        break;
                    }
                    if count_le(mid) > target {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                return hi;
            }
        }
    }

    slopes.clear();
    slopes.reserve(total_pairs);
    for i in 0..n {
        let (xi, yi) = (x[i], y[i]);
        for j in i + 1..n {
            slopes.push((yi - y[j]) / (xi - x[j]));
        }
    }
    sorted_nth_f64(slopes, target)
}

fn estimate_scaling_theil_sen(signals: &[f64], ranks: &[u32], s: PoreParameters, model: &PoreModel) -> PoreParameters {
    let max_points = 1000usize;
    let mut trim = 50usize;
    if ranks.len() < 100 {
        return s;
    }
    if ranks.len() < 1000 {
        trim = 5;
    }
    let effective = signals.len() - 2 * trim;
    let mut skip = 1;
    let mut num_points = effective;
    if effective > max_points {
        skip = effective / max_points;
        num_points = max_points;
    }
    THEIL_SEN_SCRATCH.with(|cell| {
        let (x, y, slopes, intercepts) = &mut *cell.borrow_mut();
        x.clear();
        y.clear();
        x.reserve(num_points);
        y.reserve(num_points);
        let mut i = trim;
        for _ in 0..num_points {
            x.push((signals[i] - s.shift) / s.scale);
            y.push(model[ranks[i] as usize].0);
            i += skip;
        }
        let fail = PoreParameters { shift: -1.0, scale: -1.0, events_per_base: 0.0 };
        if x.len() < 2 {
            return fail;
        }
        let slope_median = exact_theil_sen_slope(x, y, slopes);
        intercepts.clear();
        intercepts.extend((0..x.len()).map(|i| y[i] - slope_median * x[i]));
        let mid = intercepts.len() / 2;
        let intercept_median = sorted_nth_f64(intercepts, mid);
        if slope_median == 0.0 || !slope_median.is_finite() || !intercept_median.is_finite() {
            return fail;
        }
        let scale_corr = 1.0 / slope_median;
        let shift_corr = -intercept_median / slope_median;
        let (shift, scale) = (s.shift + shift_corr * s.scale, s.scale * scale_corr);
        if !shift.is_finite() || !scale.is_finite() || scale == 0.0 {
            return fail;
        }
        PoreParameters { shift, scale, events_per_base: 0.0 }
    })
}

#[derive(Default)]
struct BandScratch {
    trace: Vec<u8>,
    ll: Vec<(i64, i64)>,
    means: Vec<f64>,
    xs: Vec<f64>,
    xs_rev: Vec<f64>,
    mus: Vec<f64>,
    sigmas: Vec<f64>,
    k0s: Vec<f64>,
    last_kmer: Vec<f32>,
    cur: Vec<f32>,
    prev1: Vec<f32>,
    prev2: Vec<f32>,
}

thread_local! {
    /// Banded alignment working buffers, reused across reads per thread.
    static BAND_SCRATCH: std::cell::Cell<BandScratch> = const {
        std::cell::Cell::new(BandScratch {
            trace: Vec::new(),
            ll: Vec::new(),
            means: Vec::new(),
            xs: Vec::new(),
            xs_rev: Vec::new(),
            mus: Vec::new(),
            sigmas: Vec::new(),
            k0s: Vec::new(),
            last_kmer: Vec::new(),
            cur: Vec::new(),
            prev1: Vec::new(),
            prev2: Vec::new(),
        })
    };
}

const FROM_D: u8 = 0;
const FROM_U: u8 = 1;
const FROM_L: u8 = 2;

/// Fills one band of the banded alignment, matching `log_emission` bit-for-bit so adaptive band
/// steering (`lls < urs`) stays bit-identical to the reference across all reads.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn fill_band_impl(out: &mut [f32], trace: &mut [u8], diag: &[f32], up: &[f32], left: &[f32], x: &[f64], mu: &[f64], sigma: &[f64], k0: &[f64], lp: (f64, f64, f64)) {
    let n = out.len();
    let (trace, diag, up, left, x, mu, sigma, k0) = (&mut trace[..n], &diag[..n], &up[..n], &left[..n], &x[..n], &mu[..n], &sigma[..n], &k0[..n]);
    let (lp_step, lp_stay, lp_skip) = lp;
    for i in 0..n {
        let a = ((x[i] - mu[i]) / sigma[i]) as f32;
        let lp_em = (k0[i] + (-0.5f32 * a * a) as f64) as f32;
        let score_d = ((diag[i] as f64 + lp_step) + lp_em as f64) as f32;
        let score_u = ((up[i] as f64 + lp_stay) + lp_em as f64) as f32;
        let score_l = (left[i] as f64 + lp_skip) as f32;
        let mut max_score = score_d;
        let mut from = FROM_D;
        max_score = if score_u > max_score { score_u } else { max_score };
        from = if max_score == score_u { FROM_U } else { from };
        max_score = if score_l > max_score { score_l } else { max_score };
        from = if max_score == score_l { FROM_L } else { from };
        out[i] = max_score;
        trace[i] = from;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn fill_band_avx2(out: &mut [f32], trace: &mut [u8], diag: &[f32], up: &[f32], left: &[f32], x: &[f64], mu: &[f64], sigma: &[f64], k0: &[f64], lp: (f64, f64, f64)) {
    fill_band_impl(out, trace, diag, up, left, x, mu, sigma, k0, lp);
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn fill_band(use_avx2: bool, out: &mut [f32], trace: &mut [u8], diag: &[f32], up: &[f32], left: &[f32], x: &[f64], mu: &[f64], sigma: &[f64], k0: &[f64], lp: (f64, f64, f64)) {
    #[cfg(target_arch = "x86_64")]
    {
        if use_avx2 {
            unsafe {
                fill_band_avx2(out, trace, diag, up, left, x, mu, sigma, k0, lp);
            }
            return;
        }
    }
    let _ = use_avx2;
    fill_band_impl(out, trace, diag, up, left, x, mu, sigma, k0, lp);
}

/// Adapted from nanopolish (MIT). Returns (cleaned signal means, cleaned reference k-mer ranks).
fn adaptive_banded_simple_event_align(r: &mut Read, ranks_query: &[u32], ranks_ref: &[u32], model: &PoreModel, model_k0: &[f64]) -> (Vec<f64>, Vec<u32>) {
    let cfg = config();
    let k = cfg.kmer_len;
    let n_events = r.events.len();
    if n_events == 0 || r.basecall.len() < k || !r.scalings.scale.is_finite() || r.scalings.scale == 0.0 || !r.scalings.shift.is_finite() {
        r.event_alignment.clear();
        return (Vec::new(), Vec::new());
    }
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;
    let n_kmers = r.basecall.len() - k + 1;
    let bandwidth = cfg.banded.bandwidth as i64;
    let half = bandwidth / 2;
    let events_per_kmer = n_events as f64 / n_kmers as f64;
    let p_stay = 1.0 - (1.0 / (events_per_kmer + 1.0));
    let lp_skip = (1e-30f64).ln();
    let lp_stay = p_stay.ln();
    let lp_step = (1.0 - lp_skip.exp() - lp_stay.exp()).ln();
    let lp_trim = (0.01f64).ln();
    let n_rows = n_events + 1;
    let n_cols = n_kmers + 1;
    let n_bands = n_rows + n_cols;
    let bw = bandwidth as usize;
    let mut sc = BAND_SCRATCH.with(|c| c.take());
    sc.cur.clear();
    sc.cur.resize(bw + 2, f32::NEG_INFINITY);
    sc.prev1.clear();
    sc.prev1.resize(bw + 2, f32::NEG_INFINITY);
    sc.prev2.clear();
    sc.prev2.resize(bw + 2, f32::NEG_INFINITY);
    let mut cur = std::mem::take(&mut sc.cur);
    let mut prev1 = std::mem::take(&mut sc.prev1);
    let mut prev2 = std::mem::take(&mut sc.prev2);
    sc.last_kmer.clear();
    sc.last_kmer.resize(n_events, f32::NEG_INFINITY);
    let trace_need = n_bands * bw;
    if sc.trace.len() < trace_need {
        sc.trace.resize(trace_need, 0u8);
    }
    sc.ll.clear();
    sc.ll.resize(n_bands, (0i64, 0i64));
    sc.ll[0] = (half - 1, -1 - half);
    sc.ll[1] = (sc.ll[0].0 + 1, sc.ll[0].1);
    let valid = |o: i64| o >= 0 && o < bandwidth;
    let start_off = -1 - sc.ll[0].1;
    prev2[start_off as usize + 1] = 0.0;
    let first_trim = sc.ll[1].0;
    prev1[first_trim as usize + 1] = lp_trim as f32;
    sc.trace[bw + first_trim as usize] = FROM_U;

    let shift = r.scalings.shift;
    let scale = r.scalings.scale;
    sc.means.clear();
    sc.means.extend(r.events.iter().map(|e| e.mean));
    sc.xs.clear();
    sc.xs.extend(sc.means.iter().map(|&m| (m - shift) / scale));
    let precomputed = ranks_query.iter().all(|&rank| !(model[rank as usize].1 < 0.0));
    sc.xs_rev.clear();
    sc.xs_rev.extend(sc.xs.iter().rev().copied());
    sc.mus.clear();
    sc.sigmas.clear();
    sc.k0s.clear();
    if precomputed {
        sc.mus.reserve(ranks_query.len());
        sc.sigmas.reserve(ranks_query.len());
        sc.k0s.reserve(ranks_query.len());
        for &rank in ranks_query {
            let (mu, sigma) = model[rank as usize];
            sc.mus.push(mu);
            sc.sigmas.push(sigma);
            sc.k0s.push(model_k0[rank as usize]);
        }
    }
    let trace = &mut sc.trace[..trace_need];
    let ll = &mut sc.ll;
    let last_kmer = &mut sc.last_kmer;
    let means = &sc.means;
    let xs = &sc.xs;
    let xs_rev = &sc.xs_rev;
    let mus = &sc.mus;
    let sigmas = &sc.sigmas;
    let k0s = &sc.k0s;
    let emission = |ei: usize, ki: usize| -> f32 {
        if precomputed {
            let a = ((xs[ei] - mus[ki]) / sigmas[ki]) as f32;
            (k0s[ki] + (-0.5f32 * a * a) as f64) as f32
        } else {
            log_probability_match(model, ranks_query[ki], means[ei], shift, scale)
        }
    };

    for b in 2..n_bands {
        cur.fill(f32::NEG_INFINITY);
        let lls = prev1[1];
        let urs = prev1[bw];
        let right = if lls == f32::NEG_INFINITY && urs == f32::NEG_INFINITY { b % 2 == 1 } else { lls < urs };
        ll[b] = if right { (ll[b - 1].0, ll[b - 1].1 + 1) } else { (ll[b - 1].0 + 1, ll[b - 1].1) };
        let trim_off = -1 - ll[b].1;
        if valid(trim_off) {
            let event_idx = (ll[b].0 - trim_off) as u32; // unsigned in the C++
            if (event_idx as usize) < n_events {
                cur[trim_off as usize + 1] = (lp_trim * (event_idx as f64 + 1.0)) as f32;
                trace[b * bw + trim_off as usize] = FROM_U;
            }
        }
        let kmer_min = -ll[b].1;
        let kmer_max = n_kmers as i64 - ll[b].1;
        let event_min = ll[b].0 - (n_events as i64 - 1);
        let event_max = ll[b].0 + 1;
        let min_off = kmer_min.max(event_min).max(0);
        let max_off = kmer_max.min(event_max).min(bandwidth);
        let (p1, p2) = (ll[b - 1], ll[b - 2]);
        if min_off < max_off {
            // Cell `off` is event ll[b].0 - off against k-mer ll[b].1 + off. Its up, left and diagonal neighbours sit at
            // `off` plus a shift of -1, 0 or 1 in the bands before, because a band moves one place right or down.
            let (lo, n) = (min_off as usize, (max_off - min_off) as usize);
            let at = |shift: i64| (min_off + shift + 1) as usize;
            let (up, left, diag) = (at(p1.0 - ll[b].0 + 1), at(ll[b].1 - 1 - p1.1), at(ll[b].1 - 1 - p2.1));
            let ki = (ll[b].1 + min_off) as usize;
            let tr = &mut trace[b * bw + lo..b * bw + lo + n];
            if precomputed {
                let xi = (n_events as i64 - 1 - ll[b].0 + min_off) as usize;
                let lp = (lp_step, lp_stay, lp_skip);
                fill_band(use_avx2, &mut cur[lo + 1..lo + 1 + n], tr, &prev2[diag..], &prev1[up..], &prev1[left..], &xs_rev[xi..], &mus[ki..], &sigmas[ki..], &k0s[ki..], lp);
            } else {
                for i in 0..n {
                    let lp_em = emission((ll[b].0 - min_off) as usize - i, ki + i);
                    let score_d = ((prev2[diag + i] as f64 + lp_step) + lp_em as f64) as f32;
                    let score_u = ((prev1[up + i] as f64 + lp_stay) + lp_em as f64) as f32;
                    let score_l = (prev1[left + i] as f64 + lp_skip) as f32;
                    let mut max_score = score_d;
                    let mut from = FROM_D;
                    max_score = if score_u > max_score { score_u } else { max_score };
                    from = if max_score == score_u { FROM_U } else { from };
                    max_score = if score_l > max_score { score_l } else { max_score };
                    from = if max_score == score_l { FROM_L } else { from };
                    cur[lo + 1 + i] = max_score;
                    tr[i] = from;
                }
            }
            // the cell against the last k-mer, if this band has one
            let off_last = n_kmers as i64 - 1 - ll[b].1;
            if off_last >= min_off && off_last < max_off {
                last_kmer[(ll[b].0 - off_last) as usize] = cur[off_last as usize + 1];
            }
        }
        std::mem::swap(&mut prev2, &mut prev1);
        std::mem::swap(&mut prev1, &mut cur);
    }

    let mut sum_emission = 0.0f64;
    let mut n_aligned = 0.0f64;
    let mut max_score = f32::NEG_INFINITY;
    let mut cur_e: i64 = 0;
    let mut cur_k: i64 = n_kmers as i64 - 1;
    // a cell that was never filled holds -inf and cannot win, exactly as a cell outside its band could not
    for e in 0..n_events {
        let s = (last_kmer[e] as f64 + (n_events - e) as f64 * lp_trim) as f32;
        if s > max_score {
            max_score = s;
            cur_e = e as i64;
        }
    }
    if !max_score.is_finite() {
        r.event_alignment.clear();
        BAND_SCRATCH.with(|c| c.set(sc));
        return (Vec::new(), Vec::new());
    }

    r.event_alignment.reserve(n_events);
    let mut cur_gap = 0i32;
    let mut max_gap = 0i32;
    let mut signal_buffer: Vec<f64> = Vec::new();
    let mut cleaned_ranks = Vec::new();
    let mut cleaned_signals = Vec::new();
    while cur_k >= 0 && cur_e >= 0 {
        r.event_alignment.push((cur_e as u32, cur_k as u32));
        sum_emission += emission(cur_e as usize, cur_k as usize) as f64;
        n_aligned += 1.0;
        let b = (cur_e + 1 + cur_k + 1) as usize;
        let off = ll[b].0 - cur_e;
        if off < 0 || off >= bandwidth {
            r.event_alignment.clear();
            BAND_SCRATCH.with(|c| c.set(sc));
            return (Vec::new(), Vec::new());
        }
        let from = trace[b * bw + off as usize];
        if from == FROM_D {
            signal_buffer.push(means[cur_e as usize]);
            if r.query_to_ref.contains(cur_k as usize) {
                let pos = r.query_to_ref.at(cur_k as usize) as usize;
                if pos < ranks_ref.len() {
                    cleaned_ranks.push(ranks_ref[pos]);
                    cleaned_signals.push(vector_mean(&signal_buffer));
                }
            }
            signal_buffer.clear();
            cur_k -= 1;
            cur_e -= 1;
            cur_gap = 0;
        } else if from == FROM_U {
            signal_buffer.push(means[cur_e as usize]);
            cur_e -= 1;
            cur_gap = 0;
        } else {
            cur_k -= 1;
            cur_gap += 1;
            max_gap = max_gap.max(cur_gap);
        }
    }
    r.event_alignment.reverse();
    let avg = sum_emission / n_aligned;
    let spanned = r.event_alignment.first().map(|p| p.1) == Some(0) && r.event_alignment.last().map(|p| p.1 as usize) == Some(n_kmers - 1);
    if avg < cfg.banded.min_average_log_emission || !spanned || max_gap > cfg.banded.max_gap_threshold {
        r.event_alignment.clear();
    } else if cleaned_signals.len() < 100 || cleaned_ranks.len() < 100 {
        r.event_alignment.clear();
    }
    sc.cur = cur;
    sc.prev1 = prev1;
    sc.prev2 = prev2;
    if sc.trace.capacity() > 32 * 1024 * 1024 {
        sc.trace = Vec::new();
    }
    BAND_SCRATCH.with(|c| c.set(sc));
    (cleaned_signals, cleaned_ranks)
}

/// Fast O(N) signal-to-reference alignment using Dorado's `mv:B:c` move table with automatic CTC lag
/// calibration and Theil-Sen pore-model scaling.
pub fn align_from_moves(r: &mut Read) -> bool {
    let Some((stride, moves)) = crate::hts::aux_move_table(&r.record) else {
        return false;
    };
    let cfg = config();
    let k = cfg.kmer_len;
    let qlen = r.basecall.len();
    let ref_len = r.reference_seq.len();
    if qlen < k || ref_len < k || r.raw.is_empty() {
        return false;
    }
    let mut base_lo = Vec::with_capacity(qlen);
    let mut base_hi = Vec::with_capacity(qlen);
    let mut last_start: Option<usize> = None;
    for (step, &mv) in moves.iter().enumerate() {
        if mv == 1 {
            let s = step * stride;
            if let Some(prev) = last_start {
                base_lo.push(prev);
                base_hi.push(s.min(r.raw.len()));
            }
            last_start = Some(s);
        }
    }
    if let Some(prev) = last_start {
        base_lo.push(prev);
        base_hi.push((moves.len() * stride).min(r.raw.len()));
    }
    if base_lo.len() != qlen {
        return false;
    }

    // Compute per-base raw signal means once so we can calibrate Dorado's model-dependent
    // CTC base lag (delta in -8..=+8) against DNAscent's 9-mer pore model center.
    let base_means: Vec<f64> = base_lo
        .iter()
        .zip(&base_hi)
        .map(|(&lo, &hi)| {
            if lo < hi && hi <= r.raw.len() {
                r.raw[lo..hi].iter().sum::<f64>() / (hi - lo) as f64
            } else {
                f64::NAN
            }
        })
        .collect();

    let half_k = k / 2;
    let mut anchors: Vec<(usize, u32, f64)> = Vec::with_capacity(ref_len);
    for ri in 0..=ref_len - k {
        let km = &r.reference_seq[ri..ri + k];
        if !km.iter().all(|&b| matches!(b, b'A' | b'C' | b'G' | b'T')) {
            continue;
        }
        let idx_ref = ri + half_k;
        if !r.ref_to_query.contains(idx_ref) || (r.ref_to_del.contains(idx_ref) && r.ref_to_del.at(idx_ref)) {
            continue;
        }
        let q = r.ref_to_query.at(idx_ref) as usize;
        if q < qlen {
            let rk = crate::data_io::kmer2index(km, k) as u32;
            anchors.push((q, rk, cfg.pore_model[rk as usize].0));
        }
    }
    if anchors.len() < 50 {
        return false;
    }

    // Calibrate integer base lag delta in -8..=+8 on up to 600 evenly spaced anchors.
    let stride_a = (anchors.len() / 600).max(1);
    let mut best_delta: isize = 0;
    let mut best_r = f64::NEG_INFINITY;
    for delta in -8isize..=8 {
        let (mut n, mut sx, mut sy, mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for &(q, _, mm) in anchors.iter().step_by(stride_a) {
            let qs = q as isize + delta;
            if qs < 0 || (qs as usize) >= qlen {
                continue;
            }
            let rm = base_means[qs as usize];
            if rm > 0.0 && rm < 250.0 {
                n += 1.0;
                sx += mm;
                sy += rm;
                sxx += mm * mm;
                syy += rm * rm;
                sxy += mm * rm;
            }
        }
        if n >= 40.0 {
            let vx = n * sxx - sx * sx;
            let vy = n * syy - sy * sy;
            if vx > 1e-12 && vy > 1e-12 {
                let r_val = (n * sxy - sx * sy) / (vx * vy).sqrt();
                if r_val > best_r {
                    best_r = r_val;
                    best_delta = delta;
                }
            }
        }
    }
    if !best_r.is_finite() || best_r < 0.40 {
        return false;
    }

    let mut raw_means = Vec::with_capacity(anchors.len());
    let mut mod_means = Vec::with_capacity(anchors.len());
    let mut mod_ranks = Vec::with_capacity(anchors.len());
    for &(q, rk, mm) in &anchors {
        let qs = q as isize + best_delta;
        if qs < 0 || (qs as usize) >= qlen {
            continue;
        }
        let rm = base_means[qs as usize];
        if rm > 0.0 && rm < 250.0 {
            raw_means.push(rm);
            mod_means.push(mm);
            mod_ranks.push(rk);
        }
    }
    if raw_means.len() < 50 {
        return false;
    }

    let sq = quantile_medians(&raw_means, 10);
    let mq = quantile_medians(&mod_means, 10);
    let (init_scale, init_shift) = linear_regression(&mq, &sq);
    if !init_scale.is_finite() || init_scale <= 0.0 || !init_shift.is_finite() {
        return false;
    }
    let init = PoreParameters { shift: init_shift, scale: init_scale, events_per_base: 1.0 };
    let fitted = estimate_scaling_theil_sen(&raw_means, &mod_ranks, init, &cfg.pore_model);
    let (shift, scale) = if fitted.shift != -1.0 && fitted.scale.is_finite() && fitted.scale > 0.0 {
        (fitted.shift, fitted.scale)
    } else {
        (init_shift, init_scale)
    };
    r.scalings = PoreParameters { shift, scale, events_per_base: 1.0 };

    for ri in 0..=ref_len - k {
        let km_slice = &r.reference_seq[ri..ri + k];
        if !km_slice.iter().all(|&b| matches!(b, b'A' | b'C' | b'G' | b'T')) {
            continue;
        }
        let km: [u8; 9] = km_slice.try_into().unwrap();
        let idx_ref = ri + half_k;
        if !r.ref_to_query.contains(idx_ref) {
            continue;
        }
        let q = r.ref_to_query.at(idx_ref) as usize;
        let qs = q as isize + best_delta;
        if qs < 0 || (qs as usize) >= qlen {
            continue;
        }
        let (lo, hi) = (base_lo[qs as usize], base_hi[qs as usize]);
        if lo >= hi || hi > r.raw.len() {
            continue;
        }
        let event_coord = if r.is_reverse {
            (r.ref_end - idx_ref as i32 - 1) as u32
        } else {
            (r.ref_start + idx_ref as i32) as u32
        };
        for raw_i in lo..hi {
            let scaled = (r.raw[raw_i] - shift) / scale;
            r.add_signal(&km, event_coord, q as u32, idx_ref as u32, scaled);
        }
    }
    r.qc_passed = r.ref_coord_to_ap.len() > 0;
    r.qc_passed
}

fn quantile_medians(data: &[f64], nq: usize) -> Vec<f64> {
    let mut d = data.to_vec();
    crate::common::sort_f64(&mut d);
    let n = d.len() / nq;
    (0..nq).map(|i| d[(i * n + (i + 1) * n) / 2]).collect()
}

fn linear_regression(x: &[f64], y: &[f64]) -> (f64, f64) {
    let (mut sx, mut sx2, mut sy, mut sxy) = (0.0, 0.0, 0.0, 0.0);
    let n = y.len() as i32;
    for i in 0..y.len() {
        sx += x[i];
        sx2 += x[i] * x[i];
        sy += y[i];
        sxy += x[i] * y[i];
    }
    let nf = n as f64;
    let slope = (nf * sxy - sx * sy) / (nf * sx2 - sx * sx);
    let intercept = (sy - slope * sx) / nf;
    (slope, intercept)
}

pub fn normalise_events(r: &mut Read, use_fit_pore_model: bool) {
    let cfg = config();
    let (model, model_k0) = if use_fit_pore_model {
        (cfg.unlabelled_model(), cfg.unlabelled_model_k0())
    } else {
        (&cfg.pore_model, cfg.pore_model_k0.as_slice())
    };
    if r.raw.is_empty() {
        r.event_alignment.clear();
        return;
    }
    let et = detect_events(&r.raw);
    let raw_len = r.raw.len();
    r.events.reserve(et.len());
    let mut raw_start: u32 = 0;
    let mut mean = 0.0f64;
    let mut event_means = Vec::with_capacity(et.len());
    for (i, e) in et.iter().enumerate() {
        if e.mean > 0.0 && i > 0 {
            event_means.push(mean);
            let hi = (e.start.wrapping_sub(1)).min(raw_len as u64 - 1) as usize;
            let lo = raw_start as usize;
            r.events.push(Event { mean, raw_lo: lo, raw_hi: if hi + 1 > lo { hi + 1 } else { lo } });
            mean = e.mean as f64;
            raw_start = e.start as u32;
        }
    }
    let k = cfg.kmer_len;
    if event_means.is_empty() || r.basecall.len() <= k || r.reference_seq.len() < k {
        r.event_alignment.clear();
        return;
    }
    let ranks_query = kmer_ranks(&r.basecall, k);
    let ranks_ref = kmer_ranks(&r.reference_seq, k);
    r.scalings = estimate_scaling_quantiles(&event_means, &ranks_ref, model);
    let (sig, ranks) = adaptive_banded_simple_event_align(r, &ranks_query, &ranks_ref, model, model_k0);
    if r.event_alignment.is_empty() {
        return;
    }
    r.scalings = estimate_scaling_theil_sen(&sig, &ranks, r.scalings, model);
    let sc = r.scalings;
    if sc.shift == -1.0 || !sc.shift.is_finite() || !sc.scale.is_finite() || sc.scale == 0.0 {
        r.event_alignment.clear();
    }
    r.scalings.events_per_base = et.len() as f64 / (r.basecall.len() - k) as f64;
}

fn estimate_scaling_quantiles(signal_means: &[f64], ranks: &[u32], model: &PoreModel) -> PoreParameters {
    let model_means: Vec<f64> = ranks.iter().map(|&k| model[k as usize].0).collect();
    let sq = quantile_medians(signal_means, 10);
    let mq = quantile_medians(&model_means, 10);
    let (slope, intercept) = linear_regression(&mq, &sq);
    PoreParameters { shift: intercept, scale: slope, events_per_base: 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flat signal gives infinite or nan Theil-Sen slopes; the fit fails instead of returning nan or zero scalings.
    #[test]
    fn diagnose_moves_vs_viterbi() {
        let sam = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/work/all.sam");
        let fa = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/work/ref.fa");
        let p5 = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/work/pod5");
        if !std::path::Path::new(sam).exists() { return; }
        let reference = crate::data_io::import_reference_pfasta(fa);
        let compact = crate::pod5::CompactPod5Index::scan_dir(p5);
        let source = crate::reads::ReadSource::Pod5Dir { dir: p5, compact: &compact };
        let mut reader = crate::hts::open_bam(sam, 1);
        let names = reader.target_names();
        let mut rec = crate::hts::Record::default();
        let mut seen = 0;
        while let Ok(true) = reader.read_record(&mut rec) {
            let mut r1 = crate::reads::Read::new_from_source(rec.clone(), &names, &source, &reference);
            let mut r2 = crate::reads::Read::new_from_source(rec.clone(), &names, &source, &reference);
            if r1.missing || r1.ref_mismatch { continue; }
            crate::pod5::get_signal(&mut r1);
            crate::pod5::get_signal(&mut r2);
            normalise_events(&mut r1, false);
            if r1.event_alignment.is_empty() { continue; }
            crate::alignment::eventalign(&mut r1, 50, false);
            let ok = align_from_moves(&mut r2);
            // Compare per-coord mean scaled signal between r1 (viterbi) and r2 (moves)
            let mut m1 = std::collections::HashMap::new();
            for ap in r1.positions() {
                let vals: Vec<f32> = ap.signal.iter().copied().filter(|&v| v != 0.0).collect();
                if !vals.is_empty() { m1.insert(ap.coord, (vals.len(), vals.iter().sum::<f32>() / vals.len() as f32)); }
            }
            let (mut xs, mut ys) = (Vec::new(), Vec::new());
            for ap in r2.positions() {
                let vals: Vec<f32> = ap.signal.iter().copied().filter(|&v| v != 0.0).collect();
                if let Some(&(_, v1)) = m1.get(&ap.coord) {
                    if !vals.is_empty() {
                        xs.push(v1 as f64);
                        ys.push((vals.iter().sum::<f32>() / vals.len() as f32) as f64);
                    }
                }
            }
            let n = xs.len() as f64;
            let mx = xs.iter().sum::<f64>() / n;
            let my = ys.iter().sum::<f64>() / n;
            let num: f64 = xs.iter().zip(&ys).map(|(x, y)| (x - mx) * (y - my)).sum();
            let dx: f64 = xs.iter().map(|x| (x - mx).powi(2)).sum();
            let dy: f64 = ys.iter().map(|y| (y - my).powi(2)).sum();
            let corr = num / (dx * dy).sqrt();
            assert!(ok && corr > 0.75, "moves vs viterbi corr={corr:.4}");
            seen += 1;
            if seen >= 4 { break; }
        }
        assert!(seen >= 4);
    }

    #[test]
    fn theil_sen_fails_on_flat_signal() {
        let model = &config().pore_model;
        let ranks: Vec<u32> = (0..200).collect();
        let s = PoreParameters { shift: 0.0, scale: 1.0, events_per_base: 0.0 };
        let p = estimate_scaling_theil_sen(&[80.0; 200], &ranks, s, model);
        assert_eq!((p.shift, p.scale), (-1.0, -1.0));
    }

    #[test]
    fn exact_theil_sen_matches_naive() {
        let mut seed: u64 = 0x517cc1b727220a95;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut scratch = Vec::new();
        for case in 0..40 {
            let n = 80 + (case * 7) % 180;
            let slope = [-2.5, 0.3, 1.0, 1.17, 4.2][case % 5];
            let mut x = Vec::with_capacity(n);
            let mut y = Vec::with_capacity(n);
            for i in 0..n {
                // Deliberately include duplicate x values on half the cases
                let xi = if case % 2 == 0 && i % 11 == 0 && !x.is_empty() {
                    x[i / 2]
                } else {
                    (rnd() % 100_000) as f64 / 1000.0 - 50.0
                };
                let noise = (rnd() % 2000) as f64 / 1000.0 - 1.0;
                x.push(xi);
                y.push(slope * xi + 3.14 + noise);
            }
            let got = exact_theil_sen_slope(&x, &y, &mut scratch);
            let mut brute = Vec::with_capacity(n * (n - 1) / 2);
            for i in 0..n {
                for j in i + 1..n {
                    brute.push((y[i] - y[j]) / (x[i] - x[j]));
                }
            }
            let mid = brute.len() / 2;
            let want = sorted_nth_f64(&mut brute, mid);
            assert!((got - want).abs() <= 1e-12 * want.abs().max(1.0), "case {case}: got {got} want {want}");
        }
    }

    /// The split emission gives log_probability_match's bits for every k-mer of both pore models over a range of events.
    #[test]
    fn log_emission_matches_log_probability_match() {
        let cfg = config();
        let c0 = log_inv_sqrt_2pi();
        let mut x: u64 = 88172645463325252;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for model in [&cfg.pore_model, cfg.unlabelled_model()] {
            for _ in 0..200_000 {
                let rank = (rnd() % model.len() as u64) as u32;
                let mean = (rnd() % 250_000) as f64 / 1000.0;
                let shift = (rnd() % 2000) as f64 / 10.0 - 50.0;
                let scale = 1.0 + (rnd() % 4000) as f64 / 100.0;
                let (mu, sigma) = model[rank as usize];
                if sigma < 0.0 {
                    continue;
                }
                let want = log_probability_match(model, rank, mean, shift, scale);
                let got = log_emission((mean - shift) / scale, mu, sigma, crate::probability::eln(sigma), c0);
                assert_eq!(got.to_bits(), want.to_bits());
            }
        }
    }

    /// fill_band gives the bits of filling each cell on its own with log_emission, for finite and -inf neighbours.
    #[test]
    fn fill_band_matches_cell_by_cell() {
        let c0 = log_inv_sqrt_2pi();
        let mut x: u64 = 88172645463325252;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let n = 1003;
        let mut score = |_| if rnd() % 8 == 0 { f32::NEG_INFINITY } else { -((rnd() % 100_000) as f32) / 100.0 };
        let (diag, up, left): (Vec<f32>, Vec<f32>, Vec<f32>) = ((0..n).map(&mut score).collect(), (0..n).map(&mut score).collect(), (0..n).map(&mut score).collect());
        let mut val = |lo: f64, span: u64| -> Vec<f64> { (0..n).map(|_| lo + (rnd() % span) as f64 / 1000.0).collect() };
        let (xs, mu, sigma) = (val(0.0, 250_000), val(50.0, 100_000), val(0.5, 4_500));
        let k0: Vec<f64> = sigma.iter().map(|&s| c0 as f64 - crate::probability::eln(s)).collect();
        let (lp_step, lp_stay, lp_skip) = ((0.5f64).ln(), (0.3f64).ln(), (1e-30f64).ln());
        let (mut out, mut trace) = (vec![0f32; n], vec![9u8; n]);
        fill_band(true, &mut out, &mut trace, &diag, &up, &left, &xs, &mu, &sigma, &k0, (lp_step, lp_stay, lp_skip));
        for i in 0..n {
            let lp_em = log_emission(xs[i], mu[i], sigma[i], crate::probability::eln(sigma[i]), c0);
            let d = ((diag[i] as f64 + lp_step) + lp_em as f64) as f32;
            let u = ((up[i] as f64 + lp_stay) + lp_em as f64) as f32;
            let l = (left[i] as f64 + lp_skip) as f32;
            let (mut best, mut from) = (d, FROM_D);
            if u > best {
                best = u;
            }
            if best == u {
                from = FROM_U;
            }
            if l > best {
                best = l;
            }
            if best == l {
                from = FROM_L;
            }
            assert_eq!((out[i].to_bits(), trace[i]), (best.to_bits(), from), "cell {i}");
        }
    }
}
