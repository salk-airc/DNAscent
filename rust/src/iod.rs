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
    output: String,
    human_readable: bool,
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
        output: String::new(),
        human_readable: false,
        threads: 1,
        edu_pulse: 0.0,
        brdu_pulse: 0.0,
    };
    let (mut sl, mut sr, mut so, mut st, mut sout, mut sd, mut p1, mut p2) = (false, false, false, false, false, false, false, false);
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
                throw("InvalidExtension", format!("Output extension should be detect or bam. Received: {ext}"));
            }
            s.clone()
        };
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
            "-o" | "--output" => {
                a.output = next().clone();
                sout = true;
            }
            "-t" | "--threads" => a.threads = stoi(next()),
            _ => throw("InvalidOption", format!("Invalid option passed: {flag}")),
        }
        i += 2;
    }
    if !sout || !p1 || !p2 || !so || !st || !sd || (!sl && !sr) {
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

fn detect_read_lengths(path: &str) -> Vec<i32> {
    use std::io::{BufRead, BufReader};
    let mut out = Vec::new();
    let mut prog = 0;
    // an unreadable file reads as empty, like an unopened ifstream
    if let Ok(f) = std::fs::File::open(path) {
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
    }
    println!(" Done.");
    out
}

fn bam_read_lengths(path: &str) -> Vec<i32> {
    use rust_htslib::bam::{self, Read};
    let mut reader = bam::Reader::from_path(path).unwrap_or_else(|_| throw("IOerror", format!("Could not open file: {path}")));
    let mut rec = bam::Record::new();
    let mut out = Vec::new();
    let mut prog = 0;
    while let Some(Ok(())) = reader.read(&mut rec) {
        let (s, e) = crate::hts::ref_span(&rec);
        out.push((e - s) / 1000);
        prog += 1;
        progress(prog);
    }
    println!(" Done.");
    out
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
    let speed = vector_mean(&fork_lengths) / (a.edu_pulse + a.brdu_pulse);
    println!("Mean fork speed = {} kb/min", cfmt(c"%.3f", speed));

    let (data_behind, data_ahead) = single_fork_distances(&a.l_fork, &a.r_fork);
    println!("Single-fork reads: {} distances", data_behind.len());
    let data_max: Vec<f64> = data_behind.iter().zip(&data_ahead).map(|(&b, &a)| if b < a { a } else { b }).collect();
    let mut sorted = data_max.clone();
    sort_f64(&mut sorted);
    let data = Data { self_term: sorted_self_term(&sorted), total: sorted.iter().fold(0.0, |s, x| s + x), mean: vector_mean(&data_max), sorted };

    let read_lengths = if a.human_readable { detect_read_lengths(&a.detect) } else { bam_read_lengths(&a.detect) };

    let ctx = Ctx { speed, read_lengths: &read_lengths, edu: a.edu_pulse, brdu: a.brdu_pulse, data: &data };
    let mut land = Landscape::default();
    let mut points: Vec<(f64, f64, f64)> = Vec::new();

    let log_min = 1e-5f64.log10();
    let log_max = 1e-3f64.log10();
    eprintln!("Coarse grid search for optimal firing rate...");
    let n_coarse = 20;
    let mut coarse_best_w = f64::MAX;
    let mut best_log = log_min;
    for i in 0..n_coarse {
        let log_fr = log_min + i as f64 * (log_max - log_min) / (n_coarse - 1) as f64;
        let fr = 10f64.powf(log_fr);
        let w = pool.install(|| objective(fr, &ctx, &mut land, &mut points)).0;
        eprintln!("[Coarse {:>2}/{n_coarse}] fr = {}  D = {}", i + 1, cfmt(c"%9.3e", fr), cfmt(c"%5.5f", w));
        if w < coarse_best_w {
            coarse_best_w = w;
            best_log = log_fr;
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
        let w = pool.install(|| objective(fr, &ctx, &mut land, &mut points)).0;
        eprintln!("[Fine  {:>2}/{n_fine}] fr = {}  D = {}", i + 1, cfmt(c"%9.3e", fr), cfmt(c"%5.5f", w));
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

    let (_, sim_behind, sim_ahead) = pool.install(|| objective(best_fr, &ctx, &mut land, &mut points));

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
    // resamples come from one generator in order; scoring them against the landscape runs in parallel
    for c0 in (0..n_boot).step_by(256) {
        let samples: Vec<Vec<f64>> = (c0..(c0 + 256).min(n_boot))
            .map(|_| {
                let mut saved = None;
                let mut s: Vec<f64> = (0..nd)
                    .map(|_| {
                        let idx = boot_gen.uniform_int(nd as u64 - 1) as usize;
                        let m = data_max[idx] + rng::normal(&mut boot_gen, &mut saved, 0.0, bw);
                        let m = mean + (m - mean) * shrink;
                        if 0.0 < m {
                            m
                        } else {
                            0.0
                        }
                    })
                    .collect();
                sort_f64(&mut s);
                s
            })
            .collect();
        let land = &land;
        let log_frs = &log_frs;
        boot_iods.extend(pool.install(|| samples.par_iter().map(|s| boot_iod(s, land, log_frs, data.mean, slope, intercept)).collect::<Vec<f64>>()));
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
    // an ofstream that fails to open swallows every write
    let Ok(f) = std::fs::File::create(&a.output) else { return 0 };
    let mut o = std::io::BufWriter::with_capacity(1 << 20, f);
    let mut s = format!("#DetectFile {}\n#ForkFiles {} {}\n#OriginFile {}\n#TerminationFile {}\n", a.detect, a.l_fork, a.r_fork, a.origin, a.termination);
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
}
