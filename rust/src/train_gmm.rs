//! DNAscent trainGMM (trainGMM.cpp): fits a two-component Gaussian mixture to the events of each 9-mer.

use crate::common::{atof, stoi, throw, ProgressBar};
use crate::data_io::{config, kmer2index};
use rayon::prelude::*;
use std::io::{BufRead, BufReader, Read, Write};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Mutex;

const HELP: &str = "trainGMM: DNAscent executable that determines the mean and standard deviation of a base analogue's current.
Note: This executable is geared towards developers and advanced users.
To run DNAscent trainGMM, do:
   DNAscent trainGMM -d /path/to/DNAscent.align -o output.model
Required arguments are:
  -d,--trainingData         path to training data from DNAscent align,
  -o,--output               path to the output trained pore model file.
Optional arguments are:
  -pi,                      mixing parameter for BrdU (default is 0.5),
  -m,--max-reads            maximum number of reads to consider (default is 100000),
  -e,--max-events           maximum number of events per 6mer to consider (default is 10000),
  -t,--threads              number of threads (default is 1 thread).
DNAscent is under active development by the Boemo Group, Department of Pathology, University of Cambridge (https://www.boemogroup.org/).
Please submit bug reports to GitHub Issues (https://github.com/MBoemo/DNAscent/issues).";

struct Args {
    output: String,
    input: String,
    threads: i32,
    max_reads: u32,
    cap_reads: bool,
    max_events: u32,
    pi: f32,
}

/// std::stoi: int range, unlike common::stoi.
fn stoi32(s: &str) -> i32 {
    let v = stoi(s);
    if v < i32::MIN as i64 || v > i32::MAX as i64 {
        throw("std::out_of_range", "stoi");
    }
    v as i32
}

/// std::stof is strtof plus these two checks.
fn stof(s: &str) -> f32 {
    #[cfg(target_os = "linux")]
    let errno = || unsafe { libc::__errno_location() };
    #[cfg(not(target_os = "linux"))]
    let errno = || unsafe { libc::__error() };
    let c = std::ffi::CString::new(s).unwrap();
    let mut end: *mut libc::c_char = std::ptr::null_mut();
    unsafe {
        *errno() = 0;
        let v = libc::strtof(c.as_ptr(), &mut end);
        if end as *const libc::c_char == c.as_ptr() {
            throw("std::invalid_argument", "stof");
        }
        if *errno() == libc::ERANGE {
            throw("std::out_of_range", "stof");
        }
        v
    }
}

fn parse_args(argv: &[String]) -> Args {
    if argv.len() < 2 {
        println!("Exiting with error.  Insufficient arguments passed to DNAscent train.\n{HELP}");
        std::process::exit(1);
    }
    if argv[1] == "-h" || argv[1] == "--help" {
        println!("{HELP}");
        std::process::exit(0);
    }
    let mut a = Args {
        output: String::new(),
        input: String::new(),
        threads: 1,
        max_reads: 100000,
        cap_reads: false,
        max_events: 10000,
        pi: 0.5,
    };
    let mut i = 1;
    while i < argv.len() {
        let flag = argv[i].as_str();
        if !matches!(flag, "-d" | "--trainingData" | "-o" | "--output" | "-m" | "--max-reads" | "-e" | "--max-events" | "-pi" | "-t" | "--threads") {
            throw("InvalidOption", format!("Invalid option passed: {flag}"));
        }
        // std::string(argv[argc]) is built from a null pointer
        let v = argv.get(i + 1).unwrap_or_else(|| throw("std::logic_error", "basic_string::_M_construct null not valid"));
        match flag {
            "-d" | "--trainingData" => a.input = v.clone(),
            "-o" | "--output" => a.output = v.clone(),
            "-m" | "--max-reads" => {
                a.max_reads = stoi32(v) as u32;
                a.cap_reads = true;
            }
            "-e" | "--max-events" => a.max_events = stoi32(v) as u32,
            "-pi" => a.pi = stof(v),
            _ => a.threads = stoi32(v),
        }
        i += 2;
    }
    if a.output == a.input {
        throw("OverwriteFailure", "Output filename would overwrite one of the input files.");
    }
    a
}

fn io_error(path: &str) -> ! {
    throw("IOerror", format!("Could not open file: {path}"))
}

/// kmer2index on a std::string: substr(k-1, 1) throws when the k-mer is shorter than k-1, and an
/// empty substr maps to A.
fn kmer_index(kmer: &[u8], k: usize) -> usize {
    if kmer.len() + 1 < k {
        throw(
            "std::out_of_range",
            format!("basic_string::substr: __pos (which is {}) > this->size() (which is {})", k - 1, kmer.len()),
        );
    }
    if kmer.len() >= k {
        return kmer2index(kmer, k);
    }
    let mut b = kmer.to_vec();
    b.resize(k, b'A');
    kmer2index(&b, k)
}

/// Which events DBSCAN (trainGMM.cpp) does not label noise. That labelling keeps exactly the core
/// points (>= min_points neighbours within eps, self included) and the neighbours of core points,
/// so it is computed here from sorted values instead of the O(n^2) seed-set expansion.
fn dbscan_keep(events: &[f64], eps: f64, min_points: u32) -> Vec<bool> {
    // a non-finite value is nobody's neighbour, not even its own
    let mut s: Vec<f64> = events.iter().copied().filter(|x| x.is_finite()).collect();
    s.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
    // fl(v - x) is non-increasing in x, so the neighbours of v form one range of s
    let mut prefix = Vec::with_capacity(s.len() + 1);
    prefix.push(0u32);
    // O(N) two-pointer window over sorted `s` replaces 2*N binary searches.
    let (mut lo, mut hi) = (0usize, 0usize);
    for &v in &s {
        while lo < s.len() && v - s[lo] > eps {
            lo += 1;
        }
        while hi < s.len() && v - s[hi] >= -eps {
            hi += 1;
        }
        let core = hi.saturating_sub(lo) >= min_points as usize;
        prefix.push(prefix.last().unwrap() + core as u32);
    }
    let range = |v: f64| (s.partition_point(|&x| v - x > eps), s.partition_point(|&x| v - x >= -eps));
    events
        .iter()
        .map(|&v| {
            if !v.is_finite() {
                return false;
            }
            let (lo, hi) = range(v);
            prefix[hi] > prefix[lo]
        })
        .collect()
}

/// eln() from probability.cpp; Err is its NegativeLog (also thrown for NaN).
fn eln(x: f64) -> Result<f64, ()> {
    if x == 0.0 {
        Ok(f64::NAN)
    } else if x > 0.0 {
        Ok(x.ln())
    } else {
        Err(())
    }
}

/// gaussianMixtureEM_PRIOR: only N(mu2, sigma2) is trained. Same operations in the same order as the
/// C++; N(mu1, sigma1) densities are computed once and the N(mu2, sigma2) densities of the likelihood
/// pass are reused by the next E step (both are bit-identical recomputations in the C++).
#[allow(clippy::too_many_arguments)]
fn gaussian_mixture_em_prior(pi: f64, mu1: f64, sigma1: f64, mut mu2: f64, mut sigma2: f64, data: &[f64], tolerance: f64, max_iter: i32) -> Result<[f64; 6], ()> {
    let n = data.len();
    let eval_normal = |mu: f64, sigma: f64, out: &mut [f64]| {
        let s2 = sigma * sigma;
        let denom = 2.0 * s2;
        let norm = 1.0 / (denom * std::f64::consts::PI).sqrt();
        for (dst, &x) in out.iter_mut().zip(data) {
            let d = x - mu;
            *dst = norm * (-(d * d) / denom).exp();
        }
    };
    let mut p1 = vec![0.0; n];
    let mut p2 = vec![0.0; n];
    eval_normal(mu1, sigma1, &mut p1);
    eval_normal(mu2, sigma2, &mut p2);
    let mut z2 = vec![0.0; n];
    let mut pi1 = 1.0 - pi;
    let mut pi2 = pi;
    let mut ll_old = 0.0;
    for j in 0..n {
        ll_old += eln(pi1 * p1[j] + pi2 * p2[j])?;
    }
    let mut improvement = f64::MAX;
    let mut iterations = 0;
    while improvement > tolerance {
        let (mut nk1, mut nk2, mut total2) = (0.0, 0.0, 0.0);
        for j in 0..n {
            let a = pi1 * p1[j];
            let b = pi2 * p2[j];
            let z = b / (a + b);
            nk1 += a / (a + b);
            nk2 += z;
            z2[j] = z;
        }
        pi1 = nk1 / n as f64;
        pi2 = nk2 / n as f64;
        for j in 0..n {
            total2 += z2[j] * data[j];
        }
        mu2 = total2 / nk2;
        let mut t = 0.0;
        for j in 0..n {
            t += z2[j] * (data[j] - mu2) * (data[j] - mu2);
        }
        sigma2 = (t / nk2).sqrt();
        eval_normal(mu2, sigma2, &mut p2);
        let mut ll_new = 0.0;
        for j in 0..n {
            ll_new += eln(pi1 * p1[j] + pi2 * p2[j])?;
        }
        improvement = ll_new - ll_old;
        ll_old = ll_new;
        iterations += 1;
        if iterations > max_iter {
            break;
        }
    }
    Ok([pi1, mu1, sigma1, pi2, mu2, sigma2])
}

/// iostream << double: %g.
fn g(x: f64) -> String {
    let mut b = [0u8; 40];
    let n = unsafe { libc::snprintf(b.as_mut_ptr() as *mut libc::c_char, b.len(), b"%g\0".as_ptr() as *const libc::c_char, x) };
    String::from_utf8_lossy(&b[..n as usize]).into_owned()
}

fn index_to_kmer(mut i: usize, k: usize) -> String {
    let mut b = vec![b'A'; k];
    for c in b.iter_mut().rev() {
        *c = b"ATGC"[i % 4];
        i /= 4;
    }
    String::from_utf8(b).unwrap()
}

pub fn main(argv: &[String]) -> i32 {
    let cfg = config();
    let a = parse_args(argv);
    let out = std::fs::File::create(&a.output).unwrap_or_else(|_| io_error(&a.output));
    let k = cfg.kmer_len;
    let mut imported: Vec<Vec<f64>> = vec![Vec::new(); 4usize.pow(k as u32)];

    let open_input = || std::fs::File::open(&a.input).unwrap_or_else(|_| io_error(&a.input));
    let read_count = if a.cap_reads {
        a.max_reads
    } else {
        let mut f = open_input();
        let mut buf = vec![0u8; 1 << 20];
        let (mut prev, mut n) = (b'\n', 0u32);
        // a read error ends std::getline like EOF
        while let Ok(r) = f.read(&mut buf) {
            if r == 0 {
                break;
            }
            for &c in &buf[..r] {
                n += (prev == b'\n' && c == b'>') as u32;
                prev = c;
            }
        }
        n
    };

    let pb_read = ProgressBar::new(read_count, true);
    let mut reads_read = 0u32;
    let mut rd = BufReader::with_capacity(1 << 20, open_input());
    let mut line = Vec::new();
    loop {
        line.clear();
        if !matches!(rd.read_until(b'\n', &mut line), Ok(n) if n > 0) {
            break;
        }
        if line.last() == Some(&b'\n') {
            line.pop();
        }
        match line.first() {
            None | Some(b'#') => continue,
            Some(b'>') => {
                reads_read += 1;
                pb_read.display(reads_read, 0);
                continue;
            }
            _ => {}
        }
        let mut cols = line.split(|&c| c == b'\t');
        let mean = cols.nth(2).map(|c| atof(&String::from_utf8_lossy(c))).unwrap_or(0.0);
        let kmer = cols.next().unwrap_or(&[]);
        let v = &mut imported[kmer_index(kmer, k)];
        if (v.len() as u64) < a.max_events as u64 {
            v.push(mean);
        }
        if reads_read > a.max_reads {
            break;
        }
    }
    println!("ok.");
    println!("Fitting...");

    let mut out = std::io::BufWriter::new(out);
    let _ = writeln!(out, "6mer\tONT_mean\tONT_stdv\tpi_1\tmean_1\tstdv_1\tpi_2\tmean_2\tstdv_2\timported_events\tfiltered_events");
    let pb_fit = ProgressBar::new(imported.len() as u32, true);
    let prog = AtomicU32::new(0);
    let failed = AtomicU32::new(0);
    let display = Mutex::new(());
    let pi = a.pi as f64;
    let fit = |i: usize| -> Option<String> {
        let ev = &imported[i];
        let skip = || {
            prog.fetch_add(1, Ordering::Relaxed);
            None
        };
        if ev.len() < 200 {
            return skip();
        }
        let keep = dbscan_keep(ev, 0.5, (0.025 * ev.len() as f64) as u32);
        let filtered: Vec<f64> = ev.iter().zip(&keep).filter(|(_, &k)| k).map(|(&x, _)| x).collect();
        if filtered.len() < 50 {
            return skip();
        }
        let (mean, std) = cfg.pore_model[i];
        let Ok(p) = gaussian_mixture_em_prior(pi, mean, std, mean, 2.0 * std, &filtered, 0.01, 100) else {
            failed.fetch_add(1, Ordering::Relaxed);
            return skip();
        };
        let s = format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            index_to_kmer(i, k),
            g(mean),
            g(std),
            g(p[0]),
            g(p[1]),
            g(p[2]),
            g(p[3]),
            g(p[4]),
            g(p[5]),
            ev.len(),
            filtered.len()
        );
        let done = prog.fetch_add(1, Ordering::Relaxed) + 1;
        if done % 4096 == 0 || done as usize == imported.len() {
            if let Ok(_l) = display.try_lock() {
                pb_fit.display(done, failed.load(Ordering::Relaxed));
            }
        }
        Some(s)
    };
    let pool = rayon::ThreadPoolBuilder::new().num_threads(a.threads.max(1) as usize).build().unwrap();
    // results are written in k-mer order; the C++ order is that order only with -t 1
    let lines: Vec<Option<String>> = pool.install(|| (0..imported.len()).into_par_iter().map(fit).collect());
    for s in lines.into_iter().flatten() {
        let _ = out.write_all(s.as_bytes());
    }
    let _ = out.flush();
    println!("\nDone.");
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Literal port of the C++ DBSCAN, returning the non-noise mask.
    fn dbscan_naive(ev: &[f64], eps: f64, min_points: usize) -> Vec<bool> {
        let nb = |v: f64| (0..ev.len()).filter(|&j| (v - ev[j]).abs() <= eps).collect::<Vec<_>>();
        let mut label = vec![-2i32; ev.len()];
        let mut c = 0;
        for i in 0..ev.len() {
            if label[i] != -2 {
                continue;
            }
            let n = nb(ev[i]);
            if n.len() < min_points {
                label[i] = -1;
                continue;
            }
            c += 1;
            label[i] = c;
            let mut seed: Vec<usize> = n.into_iter().filter(|&j| j != i).collect();
            let mut j = 0;
            while j < seed.len() {
                let q = seed[j];
                j += 1;
                if label[q] == -1 {
                    label[q] = c;
                }
                if label[q] != -2 {
                    continue;
                }
                label[q] = c;
                let inner = nb(ev[q]);
                if inner.len() >= min_points {
                    seed.extend(inner);
                }
            }
        }
        label.iter().map(|&l| l != -1).collect()
    }

    #[test]
    fn dbscan_matches_naive() {
        let mut seed = 7u64;
        for n in [1usize, 10, 200, 600] {
            for spread in [2.0, 10.0, 40.0] {
                let ev: Vec<f64> = (0..n)
                    .map(|_| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        ((seed >> 33) % 4000) as f64 / 4000.0 * spread
                    })
                    .collect();
                for mp in [1, 3, 5, 15] {
                    assert_eq!(dbscan_keep(&ev, 0.5, mp as u32), dbscan_naive(&ev, 0.5, mp), "n={n} spread={spread} mp={mp}");
                }
            }
        }
    }

    #[test]
    fn kmer_order() {
        assert_eq!(index_to_kmer(0, 9), "AAAAAAAAA");
        for i in [1usize, 77, 4095, 262143] {
            assert_eq!(kmer2index(index_to_kmer(i, 9).as_bytes(), 9), i);
        }
        assert_eq!(g(1.360436), "1.36044");
        assert_eq!(g(0.14), "0.14");
    }
}
