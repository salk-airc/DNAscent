//! meIODy: inter-origin distance from a Gillespie model of replication (port of src/iod.cpp).

use crate::common::{fail, get_ext, local_time, sort_f64, split, stod, stoi, throw, vector_mean, VERSION};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashSet};
use std::io::Write;

const HELP: &str = "meIODy: DNAscent executable that estimates inter-origin distance.\n\
To run DNAscent meIODy, do:\n\
\x20  DNAscent meIODy -l /path/to/leftForks_DNAscent_forksense.bed \n\
\x20                  -r /path/to/rightForks_DNAscent_forksense.bed \n\
\x20                  --origin /path/to/origins_DNAscent_forkSense.bed \n\
\x20                  --termination /path/to/terminations_DNAscent_forkSense.bed\n\
\x20                  -d /path/to/detectOutput.bam -o /path/to/output.IOD\n\
\x20                  --tPulse1 5. \n\
\x20                  --tPulse2 10. \n\
\x20                  -o /path/to/output.IOD \n\
Required arguments are:\n\
\x20 -l,--left                 path to leftForks file from forkSense detect with `bed` extension,\n\
\x20 -r,--right                path to rightFork file from forkSense detect with `bed` extension,\n\
\x20    --origin               path to origin file from forkSense detect with `bed` extension,\n\
\x20    --termination          path to termination file from forkSense detect with `bed` extension,\n\
\x20 -d,--detect               path to output from detect with `detect` or `bam` extension,\n\
\x20    --tPulse1              duration (in minutes) of the first analogue pulse,\n\
\x20    --tPulse2              duration (in minutes) of the second analogue pulse,\n\
\x20 -o,--output               path to output file or directory for IOD.\n\
Optional arguments are:\n\
\x20 --manifest <tsv>          lightweight read-span TSV from `detect --manifest` (skips BAM scan),\n\
\x20 --legacy                  use 4.2.1 discrete Gillespie + energy-distance search instead of exact 1D KJMA likelihood,\n\
\x20 -t,--threads              number of threads (default is 1 thread).\n\
DNAscent is under active development by the Boemo Group, Department of Pathology, University of Cambridge (https://www.boemogroup.org/).\n\
Please submit bug reports to GitHub Issues (https://github.com/MBoemo/DNAscent/issues).";

const CHR_LEN: i32 = 1000;
const MODEL_RES: f64 = 10.0;
// shortcut: compile-time override only so tests can build a fast variant; the C++ hard-codes 50000
const N_SIMS: u32 = match option_env!("IOD_NSIMS") {
    Some(s) => parse_u32(s),
    None => 50000,
};
const fn parse_u32(s: &str) -> u32 {
    let b = s.as_bytes();
    let mut i = 0;
    let mut v = 0u32;
    while i < b.len() {
        v = v * 10 + (b[i] - b'0') as u32;
        i += 1;
    }
    v
}

/// libstdc++ (GCC 9) <random> pieces used by iod.cpp.
mod rng {
    pub struct Mt19937 {
        s: [u32; 624],
        i: usize,
    }

    impl Mt19937 {
        pub fn new(seed: u32) -> Self {
            let mut s = [0u32; 624];
            s[0] = seed;
            for i in 1..624 {
                s[i] = 1812433253u32.wrapping_mul(s[i - 1] ^ (s[i - 1] >> 30)).wrapping_add(i as u32);
            }
            Mt19937 { s, i: 624 }
        }

        pub fn next_u32(&mut self) -> u32 {
            if self.i >= 624 {
                for k in 0..624 {
                    let y = (self.s[k] & 0x8000_0000) | (self.s[(k + 1) % 624] & 0x7fff_ffff);
                    self.s[k] = self.s[(k + 397) % 624] ^ (y >> 1) ^ if y & 1 != 0 { 0x9908_b0df } else { 0 };
                }
                self.i = 0;
            }
            let mut y = self.s[self.i];
            self.i += 1;
            y ^= y >> 11;
            y ^= (y << 7) & 0x9d2c_5680;
            y ^= (y << 15) & 0xefc6_0000;
            y ^ (y >> 18)
        }

        /// generate_canonical<double, 53>
        pub fn canonical(&mut self) -> f64 {
            let a = self.next_u32() as f64;
            let b = self.next_u32() as f64;
            let r = (a + b * 4294967296.0) / 18446744073709551616.0;
            if r >= 1.0 {
                1.0 - f64::EPSILON / 2.0
            } else {
                r
            }
        }

        /// uniform_real_distribution(a, b)
        pub fn uniform_real(&mut self, a: f64, b: f64) -> f64 {
            self.canonical() * (b - a) + a
        }

        /// uniform_int_distribution(0, hi) for hi <= 2^32 - 1 (GCC 9 downscaling by division)
        pub fn uniform_int(&mut self, hi: u64) -> u64 {
            const URNG_RANGE: u64 = 0xffff_ffff;
            if hi == URNG_RANGE {
                return self.next_u32() as u64;
            }
            assert!(hi < URNG_RANGE);
            let uerange = hi + 1;
            let scaling = URNG_RANGE / uerange;
            let past = uerange * scaling;
            loop {
                let r = self.next_u32() as u64;
                if r < past {
                    return r / scaling;
                }
            }
        }
    }

    /// normal_distribution (Marsaglia polar; `saved` is the distribution object's cached value)
    pub fn normal(g: &mut Mt19937, saved: &mut Option<f64>, mean: f64, sd: f64) -> f64 {
        let ret = match saved.take() {
            Some(v) => v,
            None => {
                let (mut x, mut y, mut r2);
                loop {
                    x = 2.0 * g.canonical() - 1.0;
                    y = 2.0 * g.canonical() - 1.0;
                    r2 = x * x + y * y;
                    if !(r2 > 1.0 || r2 == 0.0) {
                        break;
                    }
                }
                let mult = (-2.0 * r2.ln() / r2).sqrt();
                *saved = Some(x * mult);
                y * mult
            }
        };
        ret * sd + mean
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn mt19937_10000th() {
            let mut g = Mt19937::new(5489);
            for _ in 0..9999 {
                g.next_u32();
            }
            assert_eq!(g.next_u32(), 4123659995);
        }
    }
}
use rng::Mt19937;

/// printf-style formatting of one double through the C library, so rounding matches iostream.
fn cfmt(fmt: &std::ffi::CStr, x: f64) -> String {
    let mut buf = [0u8; 400];
    let n = unsafe { libc::snprintf(buf.as_mut_ptr() as *mut libc::c_char, buf.len(), fmt.as_ptr(), x) };
    String::from_utf8_lossy(&buf[..(n.max(0) as usize).min(buf.len() - 1)]).into_owned()
}

struct Args {
    l_fork: String,
    r_fork: String,
    origin: String,
    termination: String,
    detect: String,
    manifest: String,
    output: String,
    human_readable: bool,
    legacy: bool,
    threads: i64,
    edu_pulse: f64,
    brdu_pulse: f64,
}

fn parse_args(argv: &[String]) -> Args {
    if argv.len() < 2 {
        println!("Exiting with error.  Insufficient arguments passed to DNAscent IOD.\n{HELP}");
        std::process::exit(1);
    }
    if argv[1] == "-h" || argv[1] == "--help" {
        println!("{HELP}");
        std::process::exit(0);
    }
    let mut a = Args {
        l_fork: String::new(),
        r_fork: String::new(),
        origin: String::new(),
        termination: String::new(),
        detect: String::new(),
        manifest: String::new(),
        output: String::new(),
        human_readable: false,
        legacy: false,
        threads: 1,
        edu_pulse: 0.0,
        brdu_pulse: 0.0,
    };
    let (mut sl, mut sr, mut so, mut st, mut sout, mut sd, mut sm, mut p1, mut p2) = (false, false, false, false, false, false, false, false, false);
    let mut i = 1;
    while i < argv.len() {
        let flag = argv[i].as_str();
        let next = || -> &String {
            if i == argv.len() - 1 {
                throw("TrailingFlag", format!("Expected input for flag: {flag}"));
            }
            &argv[i + 1]
        };
        let bed = |s: &String| {
            let ext = get_ext(s);
            if ext != "bed" {
                throw("InvalidExtension", format!("Output extension should be bed. Received: {ext}"));
            }
            s.clone()
        };
        let mut step = 2;
        match flag {
            "-l" | "--left" => {
                a.l_fork = bed(next());
                sl = true;
            }
            "-r" | "--right" => {
                a.r_fork = bed(next());
                sr = true;
            }
            "--origin" => {
                a.origin = bed(next());
                so = true;
            }
            "--termination" => {
                a.termination = bed(next());
                st = true;
            }
            "--tPulse1" => {
                a.edu_pulse = stod(next());
                p1 = true;
            }
            "--tPulse2" => {
                a.brdu_pulse = stod(next());
                p2 = true;
            }
            "-h" | "--help" => {
                println!("{HELP}");
                std::process::exit(0);
            }
            "-d" | "--detect" => {
                let s = next();
                match get_ext(s) {
                    "bam" => a.human_readable = false,
                    "detect" => a.human_readable = true,
                    ext => throw("InvalidExtension", format!("Output extension should be detect or bam. Received: {ext}")),
                }
                sd = true;
                a.detect = s.clone();
            }
            "--manifest" => {
                a.manifest = next().clone();
                sm = true;
            }
            "--legacy" => {
                a.legacy = true;
                step = 1;
            }
            "-o" | "--output" => {
                a.output = next().clone();
                sout = true;
            }
            "-t" | "--threads" => a.threads = stoi(next()),
            _ => throw("InvalidOption", format!("Invalid option passed: {flag}")),
        }
        i += step;
    }
    if !sout || !p1 || !p2 || !so || !st || (!sd && !sm) || (!sl && !sr) {
        println!("Exiting with error.  Insufficient arguments passed to DNAscent IOD.");
        std::process::exit(1);
    }
    a
}

/// Non-empty, non-comment lines of a bed file split on whitespace; exits like the C++ when unreadable.
fn data_lines(path: &str) -> Vec<Vec<String>> {
    let Ok(b) = std::fs::read(path) else {
        let _ = std::io::stdout().flush();
        eprint!("Error: Could not open file {path}\n");
        std::process::exit(1);
    };
    String::from_utf8_lossy(&b).split('\n').filter(|l| !l.is_empty() && !l.starts_with('#')).map(|l| split(l, ' ')).collect()
}

fn parse_fork_bed(path: &str, ignore: &HashSet<String>) -> Vec<f64> {
    let mut out = Vec::new();
    for c in data_lines(path) {
        if ignore.contains(&c[3]) {
            continue;
        }
        let p5 = stoi(&c[1]) as i32;
        let p3 = stoi(&c[2]) as i32;
        let r5 = stoi(&c[4]) as i32;
        let r3 = stoi(&c[5]) as i32;
        if !(r5 <= p3 && p3 <= r3) || !(r5 <= p5 && p5 <= r3) {
            fail("Assertion `read5Prime <= pulse3Prime && pulse3Prime <= read3Prime' or `read5Prime <= pulse5Prime && pulse5Prime <= read3Prime' failed.");
        }
        if (p5 - r5).abs() < 3000 || (r3 - p3).abs() < 3000 || (p5 - r3).abs() < 3000 || (p3 - r5).abs() < 3000 {
            continue;
        }
        out.push((p3 - p5) as f64 / 1000.0);
    }
    out
}

/// (behind, ahead) distances in kb for reads with exactly one fork call, in read ID order.
fn single_fork_distances(left: &str, right: &str) -> (Vec<f64>, Vec<f64>) {
    let mut reads: BTreeMap<String, Vec<(i32, i32, i32, i32, i32)>> = BTreeMap::new();
    for (path, dir) in [(left, -1), (right, 1)] {
        for c in data_lines(path) {
            let p5 = stoi(&c[1]) as i32;
            let p3 = stoi(&c[2]) as i32;
            let r5 = stoi(&c[4]) as i32;
            let r3 = stoi(&c[5]) as i32;
            if (p3 - r3).abs() < 2000 || (p5 - r5).abs() < 2000 {
                continue;
            }
            reads.entry(c[3].clone()).or_default().push((p5, p3, dir, r5, r3));
        }
    }
    let (mut behind, mut ahead) = (Vec::new(), Vec::new());
    for forks in reads.values() {
        if forks.len() != 1 {
            continue;
        }
        let (p5, p3, dir, r5, r3) = forks[0];
        if dir == 1 {
            behind.push((p5 - r5) as f64 / 1000.0);
            ahead.push((r3 - p3) as f64 / 1000.0);
        } else {
            behind.push((r3 - p3) as f64 / 1000.0);
            ahead.push((p5 - r5) as f64 / 1000.0);
        }
    }
    (behind, ahead)
}

fn progress(prog: u32) {
    if prog % 1000 == 0 {
        print!("\rProcessed {prog} reads...");
        let _ = std::io::stdout().flush();
    }
}

/// Active-read summary for exact all-read 1D KJMA likelihood:
/// - `singles`: `(behind_kb, ahead_kb, eff_len_kb)` for 1-fork reads
/// - `multi_lens`: `eff_len_kb` for reads with >= 2 forks
fn active_read_observations(left: &str, right: &str) -> (Vec<(f64, f64, f64)>, Vec<f64>) {
    let mut reads: BTreeMap<String, Vec<(i32, i32, i32, i32, i32)>> = BTreeMap::new();
    for (path, dir) in [(left, -1), (right, 1)] {
        if path.is_empty() {
            continue;
        }
        for c in data_lines(path) {
            let p5 = stoi(&c[1]) as i32;
            let p3 = stoi(&c[2]) as i32;
            let r5 = stoi(&c[4]) as i32;
            let r3 = stoi(&c[5]) as i32;
            if (p3 - r3).abs() < 2000 || (p5 - r5).abs() < 2000 {
                continue;
            }
            reads.entry(c[3].clone()).or_default().push((p5, p3, dir, r5, r3));
        }
    }
    let (mut singles, mut multis) = (Vec::new(), Vec::new());
    for forks in reads.values() {
        if forks.len() == 1 {
            let (p5, p3, dir, r5, r3) = forks[0];
            let (b, a) = if dir == 1 {
                ((p5 - r5) as f64 / 1000.0, (r3 - p3) as f64 / 1000.0)
            } else {
                ((r3 - p3) as f64 / 1000.0, (p5 - r5) as f64 / 1000.0)
            };
            let eff = (b + a).max(0.1);
            singles.push((b.max(0.0), a.max(0.0), eff));
        } else if forks.len() >= 2 {
            let (_, _, _, r5, r3) = forks[0];
            let eff = (((r3 - r5) as f64 / 1000.0) - 4.0).max(0.5);
            multis.push(eff);
        }
    }
    (singles, multis)
}

fn manifest_read_lengths(path: &str) -> Vec<i32> {
    use std::io::{BufRead, BufReader};
    let f = std::fs::File::open(path).unwrap_or_else(|e| fail(format!("meIODy: could not open manifest {path}: {e}")));
    let mut reader = BufReader::with_capacity(256 * 1024, f);
    let mut line = String::new();
    let mut out = Vec::new();
    let mut prog = 0;
    loop {
        line.clear();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let mut cols = line.split_ascii_whitespace();
        let (_id, _chr, Some(s), Some(e)) = (cols.next(), cols.next(), cols.next(), cols.next()) else { continue };
        out.push((stoi(e) as i32 - stoi(s) as i32) / 1000);
        prog += 1;
        progress(prog);
    }
    println!(" Done.");
    out
}

fn detect_read_lengths(path: &str) -> Vec<i32> {
    use std::io::{BufRead, BufReader};
    let f = std::fs::File::open(path).unwrap_or_else(|e| fail(format!("meIODy: could not open detect file {path}: {e}")));
    let mut out = Vec::new();
    let mut prog = 0;
    let mut reader = BufReader::with_capacity(256 * 1024, f);
    let mut buf = Vec::with_capacity(256);
    loop {
        buf.clear();
        match reader.read_until(b'\n', &mut buf) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        if buf.first() != Some(&b'>') {
            continue;
        }
        let line = String::from_utf8_lossy(&buf);
        let line = line.trim_end_matches(['\r', '\n']);
        let c = split(line, ' ');
        if c.len() != 5 {
            fail("Assertion `columns.size() == 5' failed.");
        }
        out.push((stoi(&c[3]) as i32 - stoi(&c[2]) as i32) / 1000);
        prog += 1;
        progress(prog);
    }
    println!(" Done.");
    out
}

fn bam_read_lengths(path: &str, threads: usize) -> Vec<i32> {
    let mut reader = crate::hts::BamReader::open(path, threads.clamp(1, 4)).unwrap_or_else(|_| throw("IOerror", format!("Could not open file: {path}")));
    let mut rec = crate::hts::Record::default();
    let mut out = Vec::new();
    let mut prog = 0;
    while let Ok(true) = reader.read_record(&mut rec) {
        let (s, e) = crate::hts::ref_span(&rec);
        out.push((e - s) / 1000);
        prog += 1;
        progress(prog);
    }
    println!(" Done.");
    out
}

/// 16-point positive half of 32-point Gauss-Legendre nodes/weights on [-1, 1] (mirrored for 32 pts).
const GL16_X: [f64; 16] = [
    0.048307665687738316, 0.14447196158279649, 0.23928736225213707, 0.33186860228212765,
    0.42135127613063535, 0.5068999089322294, 0.5877157572407623, 0.6630442669302152,
    0.7321821187402897, 0.7944837959679424, 0.84936761373257, 0.8963211557660521,
    0.9349060759377397, 0.9647622555875064, 0.9856115115452683, 0.9972638618494816,
];
const GL16_W: [f64; 16] = [
    0.0965400885147278, 0.09563872007927486, 0.09384439908080457, 0.09117387869576388,
    0.08765209300440381, 0.08331192422694676, 0.0781938957870703, 0.0723457941088485,
    0.06582222277636185, 0.05868409347853555, 0.05099805926237618, 0.04283589802222668,
    0.03427386291302143, 0.02539206530926206, 0.01627439473090567, 0.007018610009470097,
];

/// Exact 1D KJMA mean IOD (kb) for firing rate `fr` (kb^-1 min^-1) and fork speed `v` (kb/min).
/// `n_origins = sqrt(pi * I / (4 * v))`, so `IOD_mean = 2 / sqrt(pi) * sqrt(v / I)`.
fn kjma_mean_iod(fr: f64, v: f64) -> f64 {
    2.0 / std::f64::consts::PI.sqrt() * (v / fr).sqrt()
}

/// Compressed histogram `(effective_span_kb, count)` of qualifying read lengths for O(1) Z(I) integration.
fn eff_len_histogram(read_lengths: &[i32], track_w_kb: f64) -> Vec<(f64, f64)> {
    let mut counts: BTreeMap<i32, usize> = BTreeMap::new();
    for &len in read_lengths {
        if len as f64 > track_w_kb + 4.0 {
            *counts.entry(len).or_insert(0) += 1;
        }
    }
    counts.into_iter().map(|(l, c)| (l as f64 - track_w_kb - 4.0, c as f64)).collect()
}

/// Exact 1D KJMA conditional log-likelihood over single-fork `(behind, ahead)` reads and
/// multi-fork reads, accounting for finite pulse duration `dt` (forks must survive `[t0, t0+dt]`)
/// and normalized against the dataset's empirical read-length distribution `len_hist`.
/// Completely invariant to the unknown G1/G2 (non-S-phase) read fraction.
fn kjma_log_likelihood(
    fr: f64,
    v: f64,
    dt: f64,
    singles: &[(f64, f64)],
    multis: &[f64],
    len_hist: &[(f64, f64)],
    include_multi_counts: bool,
) -> f64 {
    if fr <= 0.0 || v <= 0.0 || len_hist.is_empty() {
        return f64::NEG_INFINITY;
    }
    // Integrate pulse start t0 over [0, T_S] where S(T_S + dt) = 1e-4.
    let t_end = (9.210340371976184 / (fr * v)).sqrt();
    let t_max = (t_end - dt).max(0.1 * t_end);
    let half = 0.5 * t_max;
    let mut nodes = [(0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64); 32]; // (w, s_t, alpha_det, beta_det, two_rho_det)
    for k in 0..16 {
        for (slot, x) in [(k, -GL16_X[15 - k]), (16 + k, GL16_X[k])] {
            let w = half * GL16_W[if slot < 16 { 15 - k } else { k }] / t_max;
            let t0 = half * (x + 1.0);
            let t1 = t0 + dt;
            let u0 = fr * v * t0 * t0;
            let u1 = fr * v * t1 * t1;
            let s0 = (-u0).exp();
            let p_surv = (-(u1 - u0)).exp();
            let alpha0 = fr * t0;
            let beta0 = alpha0 / u0.exp_m1().max(1e-12);
            let alpha_det = alpha0 * p_surv;
            let beta_det = beta0 * p_surv;
            let two_rho_det = 2.0 * alpha0 * (-u1).exp();
            nodes[slot] = (w, s0, alpha_det, beta_det, two_rho_det);
        }
    }
    // Global dataset-wide probability of observing a 1-fork read (and 2+-fork read) from len_hist.
    let mut z_single = 0.0;
    let mut z_multi = 0.0;
    let mut total_reads = 0.0;
    for &(eff, cnt) in len_hist {
        total_reads += cnt;
        let (mut p1_avg, mut p2p_avg) = (0.0, 0.0);
        for &(w, s0, alpha, beta, two_rho) in &nodes {
            let e_a = (-alpha * eff).exp();
            let e_b = (-beta * eff).exp();
            let p1 = if (alpha - beta).abs() < 1e-8 {
                two_rho * eff * e_a
            } else {
                two_rho * (e_b - e_a) / (alpha - beta)
            };
            p1_avg += w * p1.max(0.0);
            if include_multi_counts {
                let p0 = s0 * e_a + (1.0 - s0) * e_b;
                p2p_avg += w * (1.0 - p0 - p1).max(0.0);
            }
        }
        z_single += cnt * p1_avg;
        z_multi += cnt * p2p_avg;
    }
    z_single = (z_single / total_reads).max(1e-30);
    z_multi = (z_multi / total_reads).max(1e-30);

    let mut ll = 0.0;
    for &(b, a) in singles {
        let be = (b - 2.0).max(0.0);
        let ae = (a - 2.0).max(0.0);
        let mut num = 0.0;
        for &(w, _s0, alpha, beta, two_rho) in &nodes {
            num += w * two_rho * (-beta * be - alpha * ae).exp();
        }
        ll += (num / z_single).max(1e-300).ln();
    }
    if include_multi_counts && !multis.is_empty() {
        // Exact active-class split likelihood: N_single vs N_multi + length density of multi-fork reads.
        let z_act = (z_single + z_multi).max(1e-30);
        ll += singles.len() as f64 * (z_single / z_act).ln();
        for &eff in multis {
            let mut p2p_avg = 0.0;
            for &(w, s0, alpha, beta, two_rho) in &nodes {
                let e_a = (-alpha * eff).exp();
                let e_b = (-beta * eff).exp();
                let p0 = s0 * e_a + (1.0 - s0) * e_b;
                let p1 = if (alpha - beta).abs() < 1e-8 {
                    two_rho * eff * e_a
                } else {
                    two_rho * (e_b - e_a) / (alpha - beta)
                };
                p2p_avg += w * (1.0 - p0 - p1).max(0.0);
            }
            ll += (p2p_avg / z_act).max(1e-300).ln();
        }
    }
    ll
}

/// Exact continuous-space 1D light-cone simulator (zero grid discretization, O(K log K)):
/// returns `(fired_origins_sorted, completion_time)` on `[0, chr_len_kb]`.
fn light_cone_sim(chr_len: f64, v: f64, fr: f64, g: &mut Mt19937) -> (Vec<(f64, f64)>, f64) {
    // Draw Poisson(fr * chr_len * t_max) candidate origins in (x, t) space; t_max covers S(t) < 1e-8.
    let t_max = (18.42 / (fr * v)).sqrt();
    let lambda = fr * chr_len * t_max;
    // Knuth / Gaussian Poisson draw
    let k: usize = if lambda < 30.0 {
        let l = (-lambda).exp();
        let (mut p, mut n) = (1.0, 0usize);
        loop {
            p *= g.uniform_real(0.0, 1.0);
            if p <= l {
                break n;
            }
            n += 1;
        }
    } else {
        let mut saved = None;
        rng::normal(g, &mut saved, lambda, lambda.sqrt()).round().max(1.0) as usize
    };
    let mut cands: Vec<(f64, f64)> = (0..k)
        .map(|_| (g.uniform_real(0.0, chr_len), g.uniform_real(0.0, t_max)))
        .collect();
    cands.sort_unstable_by(|a, b| a.1.total_cmp(&b.1)); // ascending firing time

    // Maintain fired origins sorted by x; an origin fires iff not covered by its immediate left/right fired neighbors.
    let mut fired: Vec<(f64, f64)> = Vec::new();
    for (x, t) in cands {
        let pos = fired.partition_point(|&(fx, _)| fx < x);
        let covered_left = pos > 0 && {
            let (lx, lt) = fired[pos - 1];
            lt + (x - lx) / v <= t
        };
        let covered_right = pos < fired.len() && {
            let (rx, rt) = fired[pos];
            rt + (rx - x) / v <= t
        };
        if !covered_left && !covered_right {
            fired.insert(pos, (x, t));
        }
    }
    if fired.is_empty() {
        return (fired, t_max);
    }
    let mut comp = (fired[0].1 + fired[0].0 / v).max(fired.last().unwrap().1 + (chr_len - fired.last().unwrap().0) / v);
    for w in fired.windows(2) {
        let t_term = 0.5 * (w[0].1 + w[1].1 + (w[1].0 - w[0].0) / v);
        if t_term > comp {
            comp = t_term;
        }
    }
    (fired, comp)
}

/// Sample single-fork `(behind, ahead)` distances from continuous light-cone trajectories for diagnostics.
fn sample_light_cone_distances(
    fr: f64,
    v: f64,
    read_lengths: &[i32],
    edu: f64,
    brdu: f64,
    n_chroms: usize,
) -> (Vec<f64>, Vec<f64>, f64) {
    let mut g = Mt19937::new(42);
    let dt = edu + brdu;
    let w = v * dt;
    let mut behind = Vec::new();
    let mut ahead = Vec::new();
    let mut iods = Vec::new();
    for _ in 0..n_chroms {
        let (fired, comp) = light_cone_sim(CHR_LEN as f64, v, fr, &mut g);
        for pair in fired.windows(2) {
            iods.push(pair[1].0 - pair[0].0);
        }
        if fired.is_empty() || comp <= dt || read_lengths.is_empty() {
            continue;
        }
        // Precompute termination positions/times between adjacent origins.
        let m = fired.len();
        let mut r_term = vec![(CHR_LEN as f64, comp); m];
        let mut l_term = vec![(0.0f64, comp); m];
        for j in 0..m - 1 {
            let (x0, t0) = fired[j];
            let (x1, t1) = fired[j + 1];
            let xt = 0.5 * (x0 + x1 + v * (t1 - t0));
            let tt = 0.5 * (t0 + t1 + (x1 - x0) / v);
            r_term[j] = (xt, tt);
            l_term[j + 1] = (xt, tt);
        }
        for _ in 0..40 {
            let t0 = g.uniform_real(0.0, comp - dt);
            let t1 = t0 + dt;
            let rlen = read_lengths[g.uniform_int(read_lengths.len() as u64 - 1) as usize] as f64;
            if rlen <= w + 4.0 {
                continue;
            }
            let mid = CHR_LEN as f64 * 0.5;
            let (rs, re) = (mid - rlen * 0.5, mid + rlen * 0.5);
            let mut single: Option<(f64, f64)> = None;
            let mut count = 0usize;
            for j in 0..m {
                let (xj, tj) = fired[j];
                // Rightward fork active across full pulse [t0, t1]
                if tj <= t0 && t1 <= r_term[j].1 {
                    let s = xj + v * (t0 - tj);
                    let e = s + w;
                    if s >= rs + 2.0 && e <= re - 2.0 {
                        count += 1;
                        single = Some((s - rs, re - e));
                    }
                }
                // Leftward fork active across full pulse [t0, t1]
                if tj <= t0 && t1 <= l_term[j].1 {
                    let s = xj - v * (t0 - tj);
                    let e = s - w;
                    if e >= rs + 2.0 && s <= re - 2.0 {
                        count += 1;
                        single = Some((re - s, e - rs));
                    }
                }
                if count > 1 {
                    break;
                }
            }
            if count == 1 {
                if let Some((b, a)) = single {
                    behind.push(b);
                    ahead.push(a);
                }
            }
        }
    }
    sort_f64(&mut iods);
    let med = if iods.is_empty() { kjma_mean_iod(fr, v) } else { iods[iods.len() / 2] };
    (behind, ahead, med)
}

/// Exact analytical 1D KJMA MLE via golden-section search in log10(fr) + profile-likelihood 95% CI.
fn fit_kjma_exact(
    v: f64,
    dt: f64,
    singles: &[(f64, f64)],
    multis: &[f64],
    len_hist: &[(f64, f64)],
    include_multi_counts: bool,
) -> (f64, f64, f64, f64, Vec<(f64, f64, f64)>) {
    let (lo_g, hi_g) = (-6.0f64, -2.0f64);
    let n_grid = 41usize;
    let mut grid = Vec::with_capacity(n_grid);
    let mut best_idx = 0usize;
    let mut best_ll = f64::NEG_INFINITY;
    for i in 0..n_grid {
        let lg = lo_g + (hi_g - lo_g) * i as f64 / (n_grid - 1) as f64;
        let fr = 10f64.powf(lg);
        let ll = kjma_log_likelihood(fr, v, dt, singles, multis, len_hist, include_multi_counts);
        grid.push((fr, kjma_mean_iod(fr, v), -ll));
        if ll > best_ll {
            best_ll = ll;
            best_idx = i;
        }
    }
    // Golden-section refinement around best grid bracket
    let mut a = lo_g + (hi_g - lo_g) * best_idx.saturating_sub(1) as f64 / (n_grid - 1) as f64;
    let mut b = lo_g + (hi_g - lo_g) * (best_idx + 1).min(n_grid - 1) as f64 / (n_grid - 1) as f64;
    let phi = 0.6180339887498949;
    let mut c = b - phi * (b - a);
    let mut d = a + phi * (b - a);
    let mut fc = kjma_log_likelihood(10f64.powf(c), v, dt, singles, multis, len_hist, include_multi_counts);
    let mut fd = kjma_log_likelihood(10f64.powf(d), v, dt, singles, multis, len_hist, include_multi_counts);
    for _ in 0..45 {
        if fc > fd {
            b = d;
            d = c;
            fd = fc;
            c = b - phi * (b - a);
            fc = kjma_log_likelihood(10f64.powf(c), v, dt, singles, multis, len_hist, include_multi_counts);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + phi * (b - a);
            fd = kjma_log_likelihood(10f64.powf(d), v, dt, singles, multis, len_hist, include_multi_counts);
        }
    }
    let best_lg = 0.5 * (a + b);
    let best_fr = 10f64.powf(best_lg);
    let max_ll = kjma_log_likelihood(best_fr, v, dt, singles, multis, len_hist, include_multi_counts);
    // Profile-likelihood 95% CI: ll(fr) = max_ll - 1.92072941 (chi2_{1, 0.95} / 2)
    let target = max_ll - 1.92072941;
    let bisect = |mut x_in: f64, mut x_out: f64| -> f64 {
        for _ in 0..40 {
            let m = 0.5 * (x_in + x_out);
            if kjma_log_likelihood(10f64.powf(m), v, dt, singles, multis, len_hist, include_multi_counts) >= target {
                x_in = m;
            } else {
                x_out = m;
            }
        }
        10f64.powf(0.5 * (x_in + x_out))
    };
    let fr_lo = bisect(best_lg, lo_g);
    let fr_hi = bisect(best_lg, hi_g);
    // Higher fr -> lower IOD
    let iod_mle = kjma_mean_iod(best_fr, v);
    let iod_ci_lo = kjma_mean_iod(fr_hi, v);
    let iod_ci_hi = kjma_mean_iod(fr_lo, v);
    (best_fr, iod_mle, iod_ci_lo, iod_ci_hi, grid)
}

/// sortedSelfTerm: E|X-X'| for sorted a.
fn sorted_self_term(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 2 {
        return 0.0;
    }
    let mut s = 0.0;
    for (i, x) in a.iter().enumerate() {
        s += x * (2.0 * i as f64 + 1.0 - n as f64);
    }
    2.0 * s / (n as f64 * n as f64)
}

fn energy_distance(sim: &[f64], sim_self: f64, data: &[f64], data_self: f64, data_total: f64) -> f64 {
    let (n, m) = (sim.len(), data.len());
    if n == 0 || m == 0 {
        return 0.0;
    }
    let mut cross = 0.0;
    let mut prefix = 0.0;
    let mut k = 0usize;
    for &s in sim {
        while k < m && data[k] <= s {
            prefix += data[k];
            k += 1;
        }
        cross += k as f64 * s - prefix + (data_total - prefix) - (m - k) as f64 * s;
    }
    let cross_term = cross / (n as f64 * m as f64);
    2.0 * cross_term - sim_self - data_self
}

#[derive(Default)]
struct SimResult {
    left: Vec<f64>,
    right: Vec<f64>,
    fired: Vec<i32>,
    completion: f64,
    left_runs: Vec<Run>,
    right_runs: Vec<Run>,
}

/// Maximal run lo..=hi of positions with time >= 0; `mono` when times never decrease in the
/// direction parseForkCalls scans (downwards for left forks, upwards for right forks).
#[derive(Clone, Copy)]
struct Run {
    lo: i32,
    hi: i32,
    mono: bool,
    min_t: f64,
    max_t: f64,
}

fn fill_runs(t: &[f64], down: bool, v: &mut Vec<Run>) {
    v.clear();
    let mut p = 0;
    while p < t.len() {
        if t[p] < 0.0 {
            p += 1;
            continue;
        }
        let lo = p;
        let mut mono = true;
        let (mut min_t, mut max_t) = (t[p], t[p]);
        p += 1;
        while p < t.len() && t[p] >= 0.0 {
            let x = t[p];
            mono &= if down { x <= t[p - 1] } else { x >= t[p - 1] };
            if x < min_t {
                min_t = x;
            }
            if x > max_t {
                max_t = x;
            }
            p += 1;
        }
        v.push(Run { lo: lo as i32, hi: p as i32 - 1, mono, min_t, max_t });
    }
}

#[derive(Default)]
struct GillespieScratch {
    unrep: Vec<u64>,
    forks: Vec<(i32, i32)>,
    res: SimResult,
}

fn run_gillespie_into(m: i32, v: f64, fr: f64, g: &mut Mt19937, sc: &mut GillespieScratch) {
    let m = (m as f64 * MODEL_RES) as i32;
    let v = v * MODEL_RES;
    let fr = fr / MODEL_RES;
    let n = (m + 1) as usize;
    let words = n.div_ceil(64);
    sc.unrep.clear();
    sc.unrep.resize(words, !0u64);
    if n % 64 != 0 {
        *sc.unrep.last_mut().unwrap() = (1u64 << (n % 64)) - 1;
    }
    sc.forks.clear();
    sc.res.fired.clear();
    let mut n_unrep = m + 1;
    let mut t = 0.0f64;
    sc.res.left.clear();
    sc.res.left.resize(n, -1.0f64);
    sc.res.right.clear();
    sc.res.right.resize(n, -1.0f64);

    let unrep = &mut sc.unrep;
    let forks = &mut sc.forks;
    let left = &mut sc.res.left;
    let right = &mut sc.res.right;
    let fired = &mut sc.res.fired;

    while n_unrep > 0 || !forks.is_empty() {
        let n_forks = forks.len() as i32;
        let fire_rate = n_unrep as f64 * fr;
        let fork_rate = n_forks as f64 * v;
        let total = fire_rate + fork_rate;
        if total <= 0.0 {
            break;
        }
        let mut u1 = g.uniform_real(0.0, 1.0);
        if u1 == 0.0 {
            u1 = f64::MIN_POSITIVE;
        }
        t += -u1.ln() / total;
        let r = g.uniform_real(0.0, 1.0) * total;

        if r < fire_rate {
            let mut k = (r / fr) as i32;
            if k >= n_unrep {
                k = n_unrep - 1;
            }
            // k-th (0-based) unreplicated position
            let mut k = k as u32;
            let mut w = 0;
            while unrep[w].count_ones() <= k {
                k -= unrep[w].count_ones();
                w += 1;
            }
            let mut word = unrep[w];
            for _ in 0..k {
                word &= word - 1;
            }
            let pos = w * 64 + word.trailing_zeros() as usize;
            unrep[w] &= !(1u64 << (pos % 64));
            n_unrep -= 1;
            left[pos] = t;
            right[pos] = t;
            fired.push(pos as i32);
            forks.push((pos as i32, 1));
            forks.push((pos as i32, -1));
        } else {
            if v <= 0.0 || n_forks <= 0 {
                break;
            }
            let mut k = ((r - fire_rate) / v) as i32;
            if k < 0 {
                k = 0;
            } else if k >= n_forks {
                k = n_forks - 1;
            }
            let k = k as usize;
            let (pos, dir) = forks[k];
            let np = pos + dir;
            if np < 0 || np > m || unrep[np as usize / 64] >> (np % 64) & 1 == 0 {
                forks.swap_remove(k);
            } else {
                let p = np as usize;
                unrep[p / 64] &= !(1u64 << (p % 64));
                n_unrep -= 1;
                forks[k].0 = np;
                if dir == -1 {
                    left[p] = t;
                } else {
                    right[p] = t;
                }
            }
        }
    }
    fill_runs(&sc.res.left, true, &mut sc.res.left_runs);
    fill_runs(&sc.res.right, false, &mut sc.res.right_runs);
    sc.res.completion = t;
}

/// Labelled-segment bounds (eduStart, eduEnd, brduStart, brduEnd) over positions in scan order.
fn label_bounds(times: &[f64], idx: impl Iterator<Item = i32>, p0: f64, edu_end: f64, p1: f64) -> (i32, i32, i32, i32) {
    let (mut es, mut ee, mut bs, mut be) = (-1, -1, -1, -1);
    for j in idx {
        let t = times[j as usize];
        if t >= p0 && t < edu_end {
            if es == -1 {
                es = j;
            }
            ee = j;
        }
        if t >= edu_end && t < p1 {
            if bs == -1 {
                bs = j;
            }
            be = j;
        }
    }
    (es, ee, bs, be)
}

/// label_bounds over cl..=ch of a monotone run, by binary search.
fn label_bounds_mono(times: &[f64], cl: i32, ch: i32, down: bool, p0: f64, edu_end: f64, p1: f64) -> (i32, i32, i32, i32) {
    let s = &times[cl as usize..=ch as usize];
    // positions (in scan order: first, last) whose time lies in [a, b)
    let block = |a: f64, b: f64| {
        if down {
            // times do not increase with position
            let (na, nb) = (s.partition_point(|&x| x >= a) as i32, s.partition_point(|&x| x >= b) as i32);
            if na <= nb {
                (-1, -1)
            } else {
                (cl + na - 1, cl + nb)
            }
        } else {
            let (na, nb) = (s.partition_point(|&x| x < a) as i32, s.partition_point(|&x| x < b) as i32);
            if nb <= na {
                (-1, -1)
            } else {
                (cl + na, cl + nb - 1)
            }
        }
    };
    let (es, ee) = block(p0, edu_end);
    let (bs, be) = block(edu_end, p1);
    (es, ee, bs, be)
}

/// parseForkCalls reduced to what runPulseChase uses: (EdU_start, BrdU_end, direction) of the
/// only fork call, or None unless there is exactly one. Segments are the precomputed runs clipped
/// to the read, exactly as the C++ scans find them.
fn single_fork_call(res: &SimResult, p0: f64, edu_end: f64, p1: f64, rs: i32, re: i32) -> Option<(i32, i32, i32)> {
    let req = (1.0 * MODEL_RES) as i32;
    let near = 2.0 * MODEL_RES;
    let seg_len = |s: i32, e: i32| if s != -1 && e != -1 { (e - s + 1).abs() } else { 0 };
    let mut found = None;
    let mut count = 0;

    for (times, rr, down) in [(&res.left, &res.left_runs, true), (&res.right, &res.right_runs, false)] {
        let top = (re + 1).min(times.len() as i32) - 1;
        let first = rr.partition_point(|r| r.hi < rs);
        for r in &rr[first..] {
            if r.lo > top {
                break;
            }
            if r.max_t < p0 || r.min_t >= p1 {
                continue;
            }
            let (cl, ch) = (r.lo.max(rs), r.hi.min(top));
            // the left scan only starts segments above readStart
            if down && ch <= rs {
                continue;
            }
            let (es, ee, bs, be) = if r.mono {
                label_bounds_mono(times, cl, ch, down, p0, edu_end, p1)
            } else if down {
                label_bounds(times, (cl..=ch).rev(), p0, edu_end, p1)
            } else {
                label_bounds(times, cl..=ch, p0, edu_end, p1)
            };
            let ok = if down {
                ((es - re).abs() as f64) >= near && ((be - rs).abs() as f64) >= near
            } else {
                ((es - rs).abs() as f64) >= near && ((be - re).abs() as f64) >= near
            };
            if es != -1 && bs != -1 && seg_len(es, ee) >= req && seg_len(bs, be) >= req && ok {
                count += 1;
                if count > 1 {
                    return None;
                }
                found = Some((es, be, if down { -1 } else { 1 }));
            }
        }
    }
    found
}

fn run_pulse_chase(res: &SimResult, g: &mut Mt19937, read_lengths: &[i32], edu: f64, brdu: f64) -> Option<(f64, f64)> {
    if res.completion <= edu + brdu || read_lengths.is_empty() {
        return None;
    }
    let pulse_start = g.uniform_real(0.0, res.completion - edu - brdu);
    let edu_end = pulse_start + edu;
    let pulse_end = edu_end + brdu;
    let idx = g.uniform_int(read_lengths.len() as u64 - 1) as usize;
    let mid = ((CHR_LEN / 2) as f64 * MODEL_RES) as i32;
    let len = (read_lengths[idx] as f64 * MODEL_RES) as i32;
    if len <= 0 {
        return None;
    }
    let (rs, re) = (mid - len / 2, mid + len / 2);
    if rs < 0 || rs >= re || re as f64 >= CHR_LEN as f64 * MODEL_RES {
        return None;
    }
    let (es, be, dir) = single_fork_call(res, pulse_start, edu_end, pulse_end, rs, re)?;
    Some(if dir == 1 {
        ((es - rs) as f64 / MODEL_RES, (re - be) as f64 / MODEL_RES)
    } else {
        ((re - es) as f64 / MODEL_RES, (be - rs) as f64 / MODEL_RES)
    })
}

struct Entry {
    sorted_max: Vec<f64>,
    median_iod: f64,
    self_term: f64,
}

/// The sorted data sample the objective compares against.
struct Data {
    sorted: Vec<f64>,
    self_term: f64,
    total: f64,
    mean: f64,
}

/// Landscape keyed by fr, iterated in ascending fr like std::map<double, ...>.
#[derive(Default)]
struct Landscape(Vec<(f64, Entry)>);

impl Landscape {
    fn set(&mut self, fr: f64, e: Entry) {
        match self.0.binary_search_by(|(k, _)| k.partial_cmp(&fr).unwrap()) {
            Ok(i) => self.0[i].1 = e,
            Err(i) => self.0.insert(i, (fr, e)),
        }
    }
}

struct Ctx<'a> {
    speed: f64,
    read_lengths: &'a [i32],
    edu: f64,
    brdu: f64,
    data: &'a Data,
}

/// One objective evaluation: nSims Gillespie runs at fr, results concatenated in simulation order
/// (the C++ -t 1 order). Stores the landscape entry and point; returns (D, sim behind, sim ahead).
fn objective(fr: f64, c: &Ctx, land: &mut Landscape, points: &mut Vec<(f64, f64, f64)>) -> (f64, Vec<f64>, Vec<f64>) {
    let per_sim: Vec<(Vec<f64>, Vec<f64>, Vec<i32>)> = (0..N_SIMS)
        .into_par_iter()
        .map_init(GillespieScratch::default, |sc, sim| {
            let mut g = Mt19937::new(42u32.wrapping_add(sim));
            run_gillespie_into(CHR_LEN, c.speed, fr, &mut g, sc);
            let (mut b, mut ah) = (Vec::new(), Vec::new());
            for _ in 0..100 {
                if let Some((x, y)) = run_pulse_chase(&sc.res, &mut g, c.read_lengths, c.edu, c.brdu) {
                    b.push(x);
                    ah.push(y);
                }
            }
            sc.res.fired.sort_unstable();
            let iods = sc.res.fired.windows(2).map(|w| ((w[1] - w[0]) as f64 / MODEL_RES) as i32).collect();
            (b, ah, iods)
        })
        .collect();

    // the C++ pushes each simulation's IOD list 100 times; a histogram gives the same median
    let mut hist = vec![0u64; (CHR_LEN + 1) as usize];
    let mut behind = Vec::new();
    let mut ahead = Vec::new();
    for (b, ah, iods) in per_sim {
        behind.extend_from_slice(&b);
        ahead.extend_from_slice(&ah);
        for v in iods {
            hist[v as usize] += 100;
        }
    }
    let median_iod = hist_median(&hist);

    let maxd: Vec<f64> = behind.iter().zip(&ahead).map(|(&b, &a)| if b < a { a } else { b }).collect();
    const MAX_SAMPLES: usize = 50000;
    let mut sorted_max = if maxd.len() > MAX_SAMPLES {
        let mut g = Mt19937::new(42);
        (0..MAX_SAMPLES).map(|_| maxd[g.uniform_int(maxd.len() as u64 - 1) as usize]).collect()
    } else {
        maxd
    };
    sort_f64(&mut sorted_max);
    let self_term = sorted_self_term(&sorted_max);
    let d = c.data;
    let e = if !sorted_max.is_empty() && !d.sorted.is_empty() {
        energy_distance(&sorted_max, self_term, &d.sorted, d.self_term, d.total) / d.mean
    } else {
        0.0
    };
    land.set(fr, Entry { sorted_max, median_iod, self_term });
    points.push((fr, median_iod, e));
    (e, behind, ahead)
}

fn hist_median(h: &[u64]) -> f64 {
    let n: u64 = h.iter().sum();
    if n == 0 {
        return 0.0;
    }
    let nth = |k: u64| {
        let mut c = 0;
        for (v, &cnt) in h.iter().enumerate() {
            c += cnt;
            if c > k {
                return v as f64;
            }
        }
        unreachable!()
    };
    if n % 2 == 1 {
        nth(n / 2)
    } else {
        (nth(n / 2 - 1) + nth(n / 2)) / 2.0
    }
}

/// One bootstrap replicate: x* of the (log-parabola refined) landscape minimum for sorted sample s.
fn boot_iod(s: &[f64], land: &Landscape, log_frs: &[f64], mean: f64, slope: f64, intercept: f64) -> f64 {
    let st = sorted_self_term(s);
    let tot = s.iter().fold(0.0, |acc, x| acc + x);
    let w: Vec<f64> = land.0.iter().map(|(_, e)| energy_distance(&e.sorted_max, e.self_term, s, st, tot) / mean).collect();
    let mut mi = 0;
    for i in 1..w.len() {
        if w[i] < w[mi] {
            mi = i;
        }
    }
    let mut x_star = log_frs[mi];
    if mi > 0 && mi < w.len() - 1 && w[mi - 1] > 0.0 && w[mi] > 0.0 && w[mi + 1] > 0.0 {
        let (x0, w0) = (log_frs[mi - 1], w[mi - 1].ln());
        let (x1, w1) = (log_frs[mi], w[mi].ln());
        let (x2, w2) = (log_frs[mi + 1], w[mi + 1].ln());
        let den = (x0 - x1) * (x0 - x2) * (x1 - x2);
        let aq = (x2 * (w1 - w0) + x1 * (w0 - w2) + x0 * (w2 - w1)) / den;
        if aq > 0.0 {
            let bq = (x2 * x2 * (w0 - w1) + x1 * x1 * (w2 - w0) + x0 * x0 * (w1 - w2)) / den;
            let v = -bq / (2.0 * aq);
            let v = if x2 < v { x2 } else { v };
            x_star = if x0 < v { v } else { x0 };
        }
    }
    10f64.powf(intercept + slope * x_star)
}

pub fn main(argv: &[String]) -> i32 {
    let a = parse_args(argv);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(a.threads.max(1) as usize).build().unwrap();

    let mut ignore = HashSet::new();
    for p in [&a.origin, &a.termination] {
        ignore.extend(data_lines(p).into_iter().map(|c| c[3].clone()));
    }
    let mut fork_lengths = parse_fork_bed(&a.l_fork, &ignore);
    fork_lengths.extend(parse_fork_bed(&a.r_fork, &ignore));
    if fork_lengths.is_empty() {
        fail("meIODy: no qualifying isolated forks (outside origin/termination reads and >= 3 kb from read ends) to estimate fork speed.");
    }
    let speed = vector_mean(&fork_lengths) / (a.edu_pulse + a.brdu_pulse);
    if !speed.is_finite() || speed <= 0.0 {
        fail("meIODy: estimated fork speed must be positive and finite.");
    }
    println!("Mean fork speed = {} kb/min", cfmt(c"%.3f", speed));

    let (data_behind, data_ahead) = single_fork_distances(&a.l_fork, &a.r_fork);
    println!("Single-fork reads: {} distances", data_behind.len());

    let read_lengths = if !a.manifest.is_empty() {
        manifest_read_lengths(&a.manifest)
    } else if a.human_readable {
        detect_read_lengths(&a.detect)
    } else {
        bam_read_lengths(&a.detect, a.threads.max(1) as usize)
    };

    if !a.legacy {
        let (singles_3, multis) = active_read_observations(&a.l_fork, &a.r_fork);
        let singles: Vec<(f64, f64)> = singles_3.iter().map(|&(b, a, _)| (b, a)).collect();
        if singles.len() + multis.len() < 2 {
            fail("meIODy: need at least 2 qualifying active-fork reads to estimate IOD.");
        }
        let dt = a.edu_pulse + a.brdu_pulse;
        let len_hist = eff_len_histogram(&read_lengths, speed * dt);
        if len_hist.is_empty() {
            fail("meIODy: no reads long enough for the pulse track length + 4 kb margin.");
        }
        let (best_fr, mean_iod, ci_low, ci_high, points) = fit_kjma_exact(speed, dt, &singles, &multis, &len_hist, !multis.is_empty());
        let (sim_behind, sim_ahead, med_iod) = sample_light_cone_distances(best_fr, speed, &read_lengths, a.edu_pulse, a.brdu_pulse, 200);
        eprint!("Exact 1D KJMA likelihood fit complete ({} single-fork, {} multi-fork reads).\n\nSummary:\n--------- \n", singles.len(), multis.len());
        eprintln!("Optimal fr = {}", cfmt(c"%.3e", best_fr));
        eprintln!("Mean IOD (exact KJMA) = {} kb", cfmt(c"%.1f", mean_iod));
        eprintln!("Median IOD (light-cone) = {} kb", cfmt(c"%.1f", med_iod));
        eprintln!("95% profile-likelihood CI (mean IOD): [{} kb , {} kb]", cfmt(c"%.1f", ci_low), cfmt(c"%.1f", ci_high));

        let start_time = local_time("%d/%m/%Y %H:%M:%S");
        let f = std::fs::File::create(&a.output)
            .unwrap_or_else(|e| fail(format!("meIODy: could not create output {}: {e}", a.output)));
        let src = if !a.manifest.is_empty() { &a.manifest } else { &a.detect };
        let mut o = std::io::BufWriter::with_capacity(1 << 20, f);
        let mut s = format!("#DetectFile {src}\n#ForkFiles {} {}\n#OriginFile {}\n#TerminationFile {}\n#Mode ExactKJMA\n", a.l_fork, a.r_fork, a.origin, a.termination);
        s += &format!("#SystemStartTime {start_time}\n#Software {}\n#Version {VERSION}\n#Commit {}\n", crate::data_io::exe_path(), crate::data_io::git_commit());
        s += &format!("#MeanForkSpeed {}\n#OptimalFiringRate {}\n", cfmt(c"%.3f", speed), cfmt(c"%.6e", best_fr));
        s += &format!("#MeanIOD {}\n#MedianIOD {}\n", cfmt(c"%.1f", mean_iod), cfmt(c"%.1f", med_iod));
        s += &format!("#95ConfidenceInterval {} {}\n", cfmt(c"%.1f", ci_low), cfmt(c"%.1f", ci_high));
        if let Err(e) = o.write_all(s.as_bytes()) {
            fail(format!("meIODy: write failed: {e}"));
        }
        for (name, vals) in [("DataBehindDistances", &data_behind), ("SimBehindDistances", &sim_behind), ("DataAheadDistances", &data_ahead), ("SimAheadDistances", &sim_ahead)] {
            let _ = writeln!(o, ">{name}:");
            for v in vals.iter() {
                let _ = writeln!(o, "{}", cfmt(c"%.1f", *v));
            }
        }
        let _ = writeln!(o, ">Landscape:");
        for (fr, iod, nll) in &points {
            let _ = writeln!(o, "{}\t{}\t{}", cfmt(c"%.6e", *fr), cfmt(c"%.1f", *iod), cfmt(c"%.4f", *nll));
        }
        if let Err(e) = o.flush() {
            fail(format!("meIODy: flush failed: {e}"));
        }
        return 0;
    }

    let data_max: Vec<f64> = data_behind.iter().zip(&data_ahead).map(|(&b, &a)| if b < a { a } else { b }).collect();
    let mut sorted = data_max.clone();
    sort_f64(&mut sorted);
    let data = Data { self_term: sorted_self_term(&sorted), total: sorted.iter().fold(0.0, |s, x| s + x), mean: vector_mean(&data_max), sorted };

    let ctx = Ctx { speed, read_lengths: &read_lengths, edu: a.edu_pulse, brdu: a.brdu_pulse, data: &data };
    let mut land = Landscape::default();
    let mut points: Vec<(f64, f64, f64)> = Vec::new();

    let log_min = 1e-5f64.log10();
    let log_max = 1e-3f64.log10();
    eprintln!("Coarse grid search for optimal firing rate...");
    let n_coarse = 20;
    let mut coarse_best_w = f64::MAX;
    let mut best_log = log_min;
    let mut best_cached: (f64, f64, Vec<f64>, Vec<f64>) = (f64::MAX, 0.0, Vec::new(), Vec::new());
    for i in 0..n_coarse {
        let log_fr = log_min + i as f64 * (log_max - log_min) / (n_coarse - 1) as f64;
        let fr = 10f64.powf(log_fr);
        let (w, sb, sa) = pool.install(|| objective(fr, &ctx, &mut land, &mut points));
        eprintln!("[Coarse {:>2}/{n_coarse}] fr = {}  D = {}", i + 1, cfmt(c"%9.3e", fr), cfmt(c"%5.5f", w));
        if w < coarse_best_w {
            coarse_best_w = w;
            best_log = log_fr;
        }
        if w < best_cached.0 {
            best_cached = (w, fr, sb, sa);
        }
    }

    eprintln!("Fine grid search around coarse minimum...");
    let n_fine = 20;
    let lo = if log_min < best_log - 0.5 { best_log - 0.5 } else { log_min };
    let hi = if best_log + 0.5 < log_max { best_log + 0.5 } else { log_max };
    for i in 0..n_fine {
        let log_fr = lo + i as f64 * (hi - lo) / (n_fine - 1) as f64;
        if land.0.iter().any(|(k, _)| (k.log10() - log_fr).abs() < 0.02) {
            continue;
        }
        let fr = 10f64.powf(log_fr);
        let (w, sb, sa) = pool.install(|| objective(fr, &ctx, &mut land, &mut points));
        eprintln!("[Fine  {:>2}/{n_fine}] fr = {}  D = {}", i + 1, cfmt(c"%9.3e", fr), cfmt(c"%5.5f", w));
        if w < best_cached.0 {
            best_cached = (w, fr, sb, sa);
        }
    }

    let (mut best_fr, mut best_w, mut best_iod) = (0.0, f64::MAX, 0.0);
    for (fr, e) in &land.0 {
        let w = energy_distance(&e.sorted_max, e.self_term, &data.sorted, data.self_term, data.total) / data.mean;
        if w < best_w {
            best_w = w;
            best_fr = *fr;
            best_iod = e.median_iod;
        }
    }
    eprintln!("Optimal: fr = {}  IOD = {}  D = {}", cfmt(c"%.3e", best_fr), cfmt(c"%.0f", best_iod), cfmt(c"%.5f", best_w));

    let (sim_behind, sim_ahead) = if (best_cached.1 - best_fr).abs() <= 1e-18 {
        (best_cached.2, best_cached.3)
    } else {
        let (_, sb, sa) = pool.install(|| objective(best_fr, &ctx, &mut land, &mut points));
        (sb, sa)
    };

    // log10(IOD) ~ log10(fr) least squares over the landscape
    let (mut slope, mut intercept) = (-1.0, 0.0);
    {
        let (mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0);
        let mut n = 0;
        for (fr, e) in &land.0 {
            if e.median_iod > 0.0 {
                let lx = fr.log10();
                let ly = e.median_iod.log10();
                sx += lx;
                sy += ly;
                sxx += lx * lx;
                sxy += lx * ly;
                n += 1;
            }
        }
        if n >= 2 {
            let den = n as f64 * sxx - sx * sx;
            if den != 0.0 {
                slope = (n as f64 * sxy - sx * sy) / den;
                intercept = (sy - slope * sx) / n as f64;
            }
        }
    }

    // smoothed bootstrap parameters of data_max
    let nd = data_max.len();
    if nd < 2 {
        fail("meIODy: need at least 2 qualifying single-fork reads to estimate IOD.");
    }
    let mut mean = 0.0;
    for v in &data_max {
        mean += v;
    }
    mean /= nd as f64;
    let mut sd = 0.0;
    for v in &data_max {
        sd += (v - mean) * (v - mean);
    }
    let sd = (sd / (nd as f64 - 1.0)).sqrt();
    let bw = sd * (nd as f64).powf(-0.2) * 0.5;
    let shrink = 1.0 / (1.0 + (bw * bw) / (sd * sd)).sqrt();

    let n_boot = 10000usize;
    let log_frs: Vec<f64> = land.0.iter().map(|(fr, _)| fr.log10()).collect();
    let mut boot_gen = Mt19937::new(42);
    let mut boot_iods = Vec::with_capacity(n_boot);
    // resamples come from one generator in order; sorting and scoring run in parallel
    for c0 in (0..n_boot).step_by(256) {
        let mut samples: Vec<Vec<f64>> = (c0..(c0 + 256).min(n_boot))
            .map(|_| {
                let mut saved = None;
                (0..nd)
                    .map(|_| {
                        let idx = boot_gen.uniform_int(nd as u64 - 1) as usize;
                        let m = data_max[idx] + rng::normal(&mut boot_gen, &mut saved, 0.0, bw);
                        let m = mean + (m - mean) * shrink;
                        if 0.0 < m { m } else { 0.0 }
                    })
                    .collect()
            })
            .collect();
        let land = &land;
        let log_frs = &log_frs;
        boot_iods.extend(pool.install(|| {
            samples
                .par_iter_mut()
                .map(|s| {
                    sort_f64(s);
                    boot_iod(s, land, log_frs, data.mean, slope, intercept)
                })
                .collect::<Vec<f64>>()
        }));
    }
    sort_f64(&mut boot_iods);
    let ci_low = boot_iods[(0.025 * n_boot as f64).floor() as usize];
    let ci_high = boot_iods[(0.975 * n_boot as f64).ceil() as usize - 1];

    eprint!("Parameter search complete.\n\nSummary:\n--------- \n");
    eprintln!("Optimal fr = {}", cfmt(c"%.3e", best_fr));
    eprintln!("Energy distance = {}", cfmt(c"%.3f", best_w));
    eprintln!("Median IOD = {} kb", cfmt(c"%.0f", best_iod));
    eprintln!("95% confidence interval: [{} kb , {} kb]", cfmt(c"%.0f", ci_low), cfmt(c"%.0f", ci_high));

    let start_time = local_time("%d/%m/%Y %H:%M:%S");
    let f = std::fs::File::create(&a.output)
        .unwrap_or_else(|e| fail(format!("meIODy: could not create output {}: {e}", a.output)));
    let src = if !a.manifest.is_empty() { &a.manifest } else { &a.detect };
    let mut o = std::io::BufWriter::with_capacity(1 << 20, f);
    let mut s = format!("#DetectFile {src}\n#ForkFiles {} {}\n#OriginFile {}\n#TerminationFile {}\n", a.l_fork, a.r_fork, a.origin, a.termination);
    s += &format!("#SystemStartTime {start_time}\n#Software {}\n#Version {VERSION}\n#Commit {}\n", crate::data_io::exe_path(), crate::data_io::git_commit());
    s += &format!("#MeanForkSpeed {}\n#OptimalFiringRate {}\n", cfmt(c"%.3f", speed), cfmt(c"%.6e", best_fr));
    s += &format!("#EnergyDistance {}\n#MedianIOD {}\n", cfmt(c"%.6f", best_w), cfmt(c"%.1f", best_iod));
    s += &format!("#95ConfidenceInterval {} {}\n", cfmt(c"%.1f", ci_low), cfmt(c"%.1f", ci_high));
    let _ = o.write_all(s.as_bytes());
    for (name, vals) in [("DataBehindDistances", &data_behind), ("SimBehindDistances", &sim_behind), ("DataAheadDistances", &data_ahead), ("SimAheadDistances", &sim_ahead)] {
        let _ = writeln!(o, ">{name}:");
        for v in vals.iter() {
            let _ = writeln!(o, "{}", cfmt(c"%.1f", *v));
        }
    }
    crate::common::cxx_sort(&mut points, |x, y| x < y);
    let _ = writeln!(o, ">Landscape:");
    for (fr, iod, e) in &points {
        let _ = writeln!(o, "{}\t{}\t{}", cfmt(c"%.6e", *fr), cfmt(c"%.1f", *iod), cfmt(c"%.4f", *e));
    }
    let _ = o.flush();
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mono_bounds_match_scan() {
        let mut g = Mt19937::new(7);
        for _ in 0..2000 {
            let n = 1 + g.uniform_int(40) as usize;
            let mut t: Vec<f64> = (0..n).map(|_| (g.uniform_int(20)) as f64).collect();
            let down = g.uniform_int(1) == 1;
            t.sort_by(|a, b| if down { b.partial_cmp(a).unwrap() } else { a.partial_cmp(b).unwrap() });
            let (p0, e) = (g.uniform_int(20) as f64, g.uniform_int(20) as f64);
            let p1 = g.uniform_int(25) as f64;
            let (cl, ch) = (g.uniform_int(n as u64 - 1) as i32, n as i32 - 1);
            let fast = label_bounds_mono(&t, cl, ch, down, p0, e, p1);
            let slow = if down { label_bounds(&t, (cl..=ch).rev(), p0, e, p1) } else { label_bounds(&t, cl..=ch, p0, e, p1) };
            assert_eq!(fast, slow);
        }
    }

    #[test]
    fn light_cone_matches_exact_kjma_iod_and_mle() {
        let true_fr = 1.5e-4; // kb^-1 min^-1
        let v = 1.5; // kb/min -> exact mean IOD = 2/sqrt(pi) * sqrt(1.5 / 1.5e-4) = 112.84 kb
        let exact_mean = kjma_mean_iod(true_fr, v);
        let mut g = Mt19937::new(12345);
        let mut iods = Vec::new();
        for _ in 0..200 {
            let (fired, _) = light_cone_sim(2000.0, v, true_fr, &mut g);
            for w in fired.windows(2) {
                iods.push(w[1].0 - w[0].0);
            }
        }
        let sim_mean = vector_mean(&iods);
        assert!(
            ((sim_mean - exact_mean) / exact_mean).abs() < 0.05,
            "light-cone sim mean IOD {sim_mean:.2} should match exact KJMA {exact_mean:.2}"
        );

        // Generate active reads from light-cone sim and check KJMA MLE recovers true IOD in milliseconds.
        let read_lens = vec![40, 60, 80, 100, 120, 160, 200];
        let (behind, ahead, _) = sample_light_cone_distances(true_fr, v, &read_lens, 5.0, 5.0, 600);
        let singles: Vec<(f64, f64)> = behind.iter().zip(&ahead).map(|(&b, &a)| (b, a)).collect();
        let len_hist = eff_len_histogram(&read_lens, v * 10.0);
        assert!(singles.len() > 200);
        let (_, est_iod, ci_lo, ci_hi, _) = fit_kjma_exact(v, 10.0, &singles, &[], &len_hist, false);
        assert!(
            ((est_iod - exact_mean) / exact_mean).abs() < 0.20,
            "KJMA MLE {est_iod:.1} kb vs exact {exact_mean:.1} kb (CI [{ci_lo:.1}, {ci_hi:.1}])"
        );
        assert!(ci_lo < est_iod && est_iod < ci_hi);
    }
}
