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

fn compute_tstat(sum: &[f64], sumsq: &[f64], d: usize, w: usize) -> Vec<f32> {
    let mut tstat = vec![0.0f32; d];
    let wf = w as f32;
    if d < 2 * w || w < 2 {
        return tstat;
    }
    for i in w..=d - w {
        let mut sum1 = sum[i];
        let mut sumsq1 = sumsq[i];
        if i > w {
            sum1 -= sum[i - w];
            sumsq1 -= sumsq[i - w];
        }
        let sum2 = (sum[i + w] - sum[i]) as f32;
        let sumsq2 = (sumsq[i + w] - sumsq[i]) as f32;
        let mean1 = (sum1 / wf as f64) as f32;
        let mean2 = sum2 / wf;
        let cv = sumsq1 / wf as f64 - (mean1 * mean1) as f64 + (sumsq2 / wf) as f64 - (mean2 * mean2) as f64;
        let combined_var = (cv as f32).max(f32::MIN_POSITIVE);
        let delta = mean2 - mean1;
        tstat[i] = ((delta as f64).abs() / ((combined_var / wf) as f64).sqrt()) as f32;
    }
    tstat
}

fn short_long_peak_detector(det: &mut [Detector; 2], peak_height: f32, n: usize) -> Vec<usize> {
    let mut peaks = Vec::new();
    for i in 0..n {
        for k in 0..2 {
            if det[k].masked_to >= i {
                continue;
            }
            let cur = det[k].signal[i];
            if det[k].peak_pos == DEF_PEAK_POS {
                if cur < det[k].peak_value {
                    det[k].peak_value = cur;
                } else if cur - det[k].peak_value > peak_height {
                    det[k].peak_value = cur;
                    det[k].peak_pos = i as i64;
                }
            } else {
                if cur > det[k].peak_value {
                    det[k].peak_value = cur;
                    det[k].peak_pos = i as i64;
                }
                if k == 0 && det[0].peak_value > det[0].threshold {
                    det[1].masked_to = (det[0].peak_pos as usize).wrapping_add(det[0].window_length);
                    det[1].peak_pos = DEF_PEAK_POS;
                    det[1].peak_value = DEF_PEAK_VAL;
                    det[1].valid_peak = false;
                }
                let d = &mut det[k];
                if d.peak_value - cur > peak_height && d.peak_value > d.threshold {
                    d.valid_peak = true;
                }
                if d.valid_peak && i.wrapping_sub(d.peak_pos as usize) > d.window_length / 2 {
                    peaks.push(d.peak_pos as usize);
                    d.peak_pos = DEF_PEAK_POS;
                    d.peak_value = cur;
                    d.valid_peak = false;
                }
            }
        }
    }
    peaks
}

fn create_event(start: usize, end: usize, sums: &[f64]) -> RawEvent {
    let length = (end - start) as f32;
    RawEvent { start: start as u64, mean: ((sums[end] - sums[start]) as f32) / length }
}

fn detect_events(raw: &[f64]) -> Vec<RawEvent> {
    let n = raw.len();
    let mut sums = vec![0.0f64; n + 1];
    let mut sumsqs = vec![0.0f64; n + 1];
    for i in 0..n {
        sums[i + 1] = sums[i] + raw[i];
        sumsqs[i + 1] = sumsqs[i] + raw[i] * raw[i];
    }
    let t1 = compute_tstat(&sums, &sumsqs, n, 3);
    let t2 = compute_tstat(&sums, &sumsqs, n, 6);
    let mk = |s, thr, w| Detector { signal: s, threshold: thr, window_length: w, masked_to: 0, peak_pos: DEF_PEAK_POS, peak_value: DEF_PEAK_VAL, valid_peak: false };
    let mut det = [mk(&t1, 1.4f32, 3), mk(&t2, 9.0f32, 6)];
    let peaks = short_long_peak_detector(&mut det, 0.2f32, n);
    let valid: Vec<usize> = peaks.iter().copied().filter(|&p| p > 0 && p < n).collect();
    let ne = valid.len() + 1;
    // create_events reads peaks[] positionally (zero-padded array of length n)
    let peak_at = |i: usize| -> usize { peaks.get(i).copied().unwrap_or(0) };
    let mut ev = Vec::with_capacity(ne);
    ev.push(create_event(0, peak_at(0), &sums));
    for e in 1..ne.saturating_sub(1) {
        ev.push(create_event(peak_at(e - 1), peak_at(e), &sums));
    }
    let last = create_event(peak_at(ne.wrapping_sub(2)), n, &sums);
    if ne == 1 {
        ev[0] = last;
    } else {
        ev.push(last);
    }
    ev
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
    let mut x = Vec::with_capacity(num_points);
    let mut y = Vec::with_capacity(num_points);
    let mut i = trim;
    for _ in 0..num_points {
        x.push((signals[i] - s.shift) / s.scale);
        y.push(model[ranks[i] as usize].0);
        i += skip;
    }
    let mut slopes = Vec::with_capacity(x.len() * x.len() / 2);
    for i in 0..x.len() {
        for j in i + 1..x.len() {
            slopes.push((y[i] - y[j]) / (x[i] - x[j]));
        }
    }
    let mid = slopes.len() / 2;
    let slope_median = sorted_nth_f64(&mut slopes, mid);
    let mut intercepts: Vec<f64> = (0..x.len()).map(|i| y[i] - slope_median * x[i]).collect();
    let mid = intercepts.len() / 2;
    let intercept_median = sorted_nth_f64(&mut intercepts, mid);
    let fail = PoreParameters { shift: -1.0, scale: -1.0, events_per_base: 0.0 };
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
}

thread_local! {
    /// The banded alignment's trace matrix and band corners, kept between reads so each read does not allocate them.
    static BAND_SCRATCH: std::cell::Cell<(Vec<u8>, Vec<(i64, i64)>)> = const { std::cell::Cell::new((Vec::new(), Vec::new())) };
}

const FROM_D: u8 = 0;
const FROM_U: u8 = 1;
const FROM_L: u8 = 2;

/// Adapted from nanopolish (MIT). Returns (cleaned signal means, cleaned reference k-mer ranks).
fn adaptive_banded_simple_event_align(r: &mut Read, ranks_query: &[u32], ranks_ref: &[u32], model: &PoreModel) -> (Vec<f64>, Vec<u32>) {
    let cfg = config();
    let k = cfg.kmer_len;
    let n_events = r.events.len();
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
    // Scores are needed only for the two bands before the one being filled, so three rows are kept and reused in turn
    // (band b lives in row b % 3). The scan for the best end point reads one more cell per event, the one against the
    // last k-mer; `last_kmer` keeps those. The trace and the band corners are needed whole, in memory kept per thread.
    let mut bands = vec![f32::NEG_INFINITY; 3 * bw];
    let mut last_kmer = vec![f32::NEG_INFINITY; n_events];
    let (mut trace, mut ll) = BAND_SCRATCH.with(|c| c.take());
    trace.clear();
    trace.resize(n_bands * bw, 0u8);
    // lower-left (event_idx, kmer_idx) of each band
    ll.clear();
    ll.resize(n_bands, (0i64, 0i64));
    ll[0] = (half - 1, -1 - half);
    ll[1] = (ll[0].0 + 1, ll[0].1);
    let valid = |o: i64| o >= 0 && o < bandwidth;
    let start_off = -1 - ll[0].1;
    bands[start_off as usize] = 0.0;
    let first_trim = ll[1].0;
    bands[bw + first_trim as usize] = lp_trim as f32;
    trace[bw + first_trim as usize] = FROM_U;

    let shift = r.scalings.shift;
    let scale = r.scalings.scale;
    let means: Vec<f64> = r.events.iter().map(|e| e.mean).collect();
    // log_probability_match's per-event and per-k-mer terms, worked out once instead of in every cell: the rescaled event
    // mean, and each k-mer's (mu, sigma, eln(sigma)). A negative sigma makes eln panic, so then every cell calls
    // log_probability_match as before and the panic comes where it always did.
    let xs: Vec<f64> = means.iter().map(|&m| (m - shift) / scale).collect();
    let precomputed = ranks_query.iter().all(|&rank| !(model[rank as usize].1 < 0.0));
    let kmers: Vec<(f64, f64, f64)> = if precomputed {
        ranks_query.iter().map(|&rank| { let (mu, sigma) = model[rank as usize]; (mu, sigma, crate::probability::eln(sigma)) }).collect()
    } else {
        Vec::new()
    };
    let c0 = log_inv_sqrt_2pi();
    let emission = |ei: usize, ki: usize| -> f32 {
        if precomputed {
            let (mu, sigma, ln_sigma) = kmers[ki];
            log_emission(xs[ei], mu, sigma, ln_sigma, c0)
        } else {
            log_probability_match(model, ranks_query[ki], means[ei], shift, scale)
        }
    };

    for b in 2..n_bands {
        let (row, row1, row2) = ((b % 3) * bw, ((b - 1) % 3) * bw, ((b - 2) % 3) * bw);
        bands[row..row + bw].fill(f32::NEG_INFINITY);
        let lls = bands[row1];
        let urs = bands[row1 + bw - 1];
        let right = if lls == f32::NEG_INFINITY && urs == f32::NEG_INFINITY { b % 2 == 1 } else { lls < urs };
        ll[b] = if right { (ll[b - 1].0, ll[b - 1].1 + 1) } else { (ll[b - 1].0 + 1, ll[b - 1].1) };
        let trim_off = -1 - ll[b].1;
        if valid(trim_off) {
            let event_idx = (ll[b].0 - trim_off) as u32; // unsigned in the C++
            if (event_idx as usize) < n_events {
                bands[row + trim_off as usize] = (lp_trim * (event_idx as f64 + 1.0)) as f32;
                trace[b * bw + trim_off as usize] = FROM_U;
            } else {
                bands[row + trim_off as usize] = f32::NEG_INFINITY;
            }
        }
        let kmer_min = -ll[b].1;
        let kmer_max = n_kmers as i64 - ll[b].1;
        let event_min = ll[b].0 - (n_events as i64 - 1);
        let event_max = ll[b].0 + 1;
        let min_off = kmer_min.max(event_min).max(0);
        let max_off = kmer_max.min(event_max).min(bandwidth);
        let (p1, p2) = (ll[b - 1], ll[b - 2]);
        for off in min_off..max_off {
            let ei = ll[b].0 - off;
            let ki = ll[b].1 + off;
            let off_up = p1.0 - (ei - 1);
            let off_left = (ki - 1) - p1.1;
            let off_diag = (ki - 1) - p2.1;
            let up = if valid(off_up) { bands[row1 + off_up as usize] } else { f32::NEG_INFINITY };
            let left = if valid(off_left) { bands[row1 + off_left as usize] } else { f32::NEG_INFINITY };
            let diag = if valid(off_diag) { bands[row2 + off_diag as usize] } else { f32::NEG_INFINITY };
            let lp_em = emission(ei as usize, ki as usize);
            let score_d = ((diag as f64 + lp_step) + lp_em as f64) as f32;
            let score_u = ((up as f64 + lp_stay) + lp_em as f64) as f32;
            let score_l = (left as f64 + lp_skip) as f32;
            let mut max_score = score_d;
            let mut from = FROM_D;
            max_score = if score_u > max_score { score_u } else { max_score };
            from = if max_score == score_u { FROM_U } else { from };
            max_score = if score_l > max_score { score_l } else { max_score };
            from = if max_score == score_l { FROM_L } else { from };
            bands[row + off as usize] = max_score;
            if ki == n_kmers as i64 - 1 {
                last_kmer[ei as usize] = max_score;
            }
            trace[b * bw + off as usize] = from;
        }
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
    BAND_SCRATCH.with(|c| c.set((trace, ll)));
    (cleaned_signals, cleaned_ranks)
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
    let model = if use_fit_pore_model { &cfg.unlabelled_model } else { &cfg.pore_model };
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
    let ranks_query = kmer_ranks(&r.basecall, k);
    let ranks_ref = kmer_ranks(&r.reference_seq, k);
    r.scalings = estimate_scaling_quantiles(&event_means, &ranks_ref, model);
    let (sig, ranks) = adaptive_banded_simple_event_align(r, &ranks_query, &ranks_ref, model);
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
    fn theil_sen_fails_on_flat_signal() {
        let model = &config().pore_model;
        let ranks: Vec<u32> = (0..200).collect();
        let s = PoreParameters { shift: 0.0, scale: 1.0, events_per_base: 0.0 };
        let p = estimate_scaling_theil_sen(&[80.0; 200], &ranks, s, model);
        assert_eq!((p.shift, p.scale), (-1.0, -1.0));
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
        for model in [&cfg.pore_model, &cfg.unlabelled_model] {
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
}
