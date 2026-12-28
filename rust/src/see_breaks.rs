//! seeBreaks: compares the observed fraction of fork tracks that run off read ends with the fraction
//! expected from bootstrap simulation (port of src/seeBreaks.cpp).

use crate::common::{get_ext, stoi, throw, vector_mean, vector_stdv, VERSION};
use crate::data_io::{exe_path, git_commit};
use std::collections::{HashMap, HashSet};
use std::io::Write;

const HELP: &str = "seeBreaks: DNAscent executable that detects an elevated frequency of DNA breaks at replication forks.\n\
To run DNAscent seeBreaks, do:\n   DNAscent seeBreaks -l /path/to/leftForks_DNAscent_forksense.bed -r /path/to/rightForks_DNAscent_forksense.bed -a /path/to/BrdU_DNAscent_forkSense.bed -d /path/to/detectOutput.bam -o /path/to/output.seeBreaks \n\
Required arguments are:\n  -l,--left                 path to leftForks file from forkSense detect with `bed` extension,\n  -r,--right                path to rightFork file from forkSense detect with `bed` extension,\n  -a,--analogue             path to second pulsed analogue file from forkSense with `bed` extension,\n  -d,--detect               path to output from detect with `detect` or `bam` extension,\n  -o,--output               path to output file or directory for seeBreaks,\n\
DNAscent is under active development by the Boemo Group, Department of Pathology, University of Cambridge (https://www.boemogroup.org/).\n\
Please submit bug reports to GitHub Issues (https://github.com/MBoemo/DNAscent/issues).";

const BS_ITERATIONS: usize = 5000;
const SEED: u32 = 221005;

#[derive(Default)]
struct Args {
    l_fork: String,
    r_fork: String,
    analogue: String,
    detect: String,
    output: String,
    left: bool,
    right: bool,
    analogue_set: bool,
    detect_set: bool,
    output_set: bool,
    human_readable: bool,
}

struct Track {
    is_right: bool,
    gap5: i32,
    gap3: i32,
}

/// std::mt19937
struct Mt19937 {
    mt: [u32; 624],
    i: usize,
}

impl Mt19937 {
    fn new(seed: u32) -> Self {
        let mut mt = [0u32; 624];
        mt[0] = seed;
        for i in 1..624 {
            mt[i] = 1812433253u32.wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_add(i as u32);
        }
        Mt19937 { mt, i: 624 }
    }

    fn next(&mut self) -> u32 {
        if self.i >= 624 {
            for k in 0..624 {
                let y = (self.mt[k] & 0x8000_0000) | (self.mt[(k + 1) % 624] & 0x7fff_ffff);
                self.mt[k] = self.mt[(k + 397) % 624] ^ (y >> 1) ^ if y & 1 != 0 { 0x9908_b0df } else { 0 };
            }
            self.i = 0;
        }
        let mut y = self.mt[self.i];
        self.i += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// std::uniform_int_distribution<int>(a, b)(gen) as built by GCC 9 (the 4.2.1 release binary):
    /// division downscaling with rejection, not GCC 11's Lemire method.
    fn uniform_int(&mut self, a: i32, b: i32) -> i32 {
        let urange = (b as i64 as u64).wrapping_sub(a as i64 as u64);
        let ret = if urange < 0xffff_ffff {
            let uerange = urange + 1;
            let scaling = 0xffff_ffffu64 / uerange;
            let past = uerange * scaling;
            loop {
                let r = self.next() as u64;
                if r < past {
                    break r / scaling;
                }
            }
        } else if urange == 0xffff_ffff {
            self.next() as u64
        } else {
            crate::common::fail(format!(
                "seeBreaks: invalid sampling range [{a}, {b}] (no qualifying reads or analogue tracks long enough for boundary window)."
            ));
        };
        (ret as i64 + a as i64) as i32
    }

    /// std::generate_canonical<double, 53>
    fn canonical(&mut self) -> f64 {
        let mut sum = 0.0f64;
        let mut tmp = 1.0f64;
        for _ in 0..2 {
            sum += self.next() as f64 * tmp;
            tmp *= 4294967296.0;
        }
        let r = sum / tmp;
        if r >= 1.0 {
            1.0f64 - f64::EPSILON / 2.0
        } else {
            r
        }
    }

    /// A fresh std::normal_distribution<double>(mean, sd) called once (Marsaglia polar; the cached
    /// second value dies with the distribution).
    fn normal_once(&mut self, mean: f64, sd: f64) -> f64 {
        let (mut x, mut y, mut r2);
        loop {
            x = 2.0 * self.canonical() - 1.0;
            y = 2.0 * self.canonical() - 1.0;
            r2 = x * x + y * y;
            if !(r2 > 1.0 || r2 == 0.0) {
                break;
            }
        }
        let mult = (-2.0 * r2.ln() / r2).sqrt();
        y * mult * sd + mean
    }
}

/// iostream << double: %g with precision 6.
fn g(x: f64) -> String {
    let mut buf = [0u8; 64];
    let n = unsafe { libc::snprintf(buf.as_mut_ptr() as *mut libc::c_char, buf.len(), c"%g".as_ptr(), x) };
    String::from_utf8_lossy(&buf[..n as usize]).into_owned()
}

fn parse_args(argv: &[String]) -> Args {
    if argv.len() < 2 {
        println!("Exiting with error.  Insufficient arguments passed to DNAscent seeBreaks.\n{HELP}");
        std::process::exit(1);
    }
    if argv[1] == "-h" || argv[1] == "--help" {
        println!("{HELP}");
        std::process::exit(0);
    }
    let mut a = Args::default();
    let mut i = 1;
    while i < argv.len() {
        let flag = argv[i].as_str();
        let value = || {
            if i == argv.len() - 1 {
                throw("TrailingFlag", format!("Expected input for flag: {flag}"));
            }
            argv[i + 1].clone()
        };
        let bed = |s: String| {
            let ext = get_ext(&s);
            if ext != "bed" {
                throw("InvalidExtension", format!("Output extension should be detect or bam. Received: {ext}"));
            }
            s
        };
        match flag {
            "-l" | "--left" => {
                a.l_fork = bed(value());
                a.left = true;
            }
            "-r" | "--right" => {
                a.r_fork = bed(value());
                a.right = true;
            }
            "-a" | "--analogue" => {
                a.analogue = bed(value());
                a.analogue_set = true;
            }
            "-h" | "--help" => {
                println!("{HELP}");
                std::process::exit(0);
            }
            "-d" | "--detect" => {
                let s = value();
                match get_ext(&s) {
                    "bam" => a.human_readable = false,
                    "detect" => a.human_readable = true,
                    ext => throw("InvalidExtension", format!("Output extension should be detect or bam. Received: {ext}")),
                }
                a.detect = s;
                a.detect_set = true;
            }
            "-o" | "--output" => {
                a.output = value();
                a.output_set = true;
            }
            _ => throw("InvalidOption", format!("Invalid option passed: {flag}")),
        }
        i += 2;
    }
    if !a.output_set || !a.analogue_set || !a.detect_set || (!a.left && !a.right) {
        println!("Exiting with error.  Insufficient arguments passed to DNAscent seeBreaks.");
        std::process::exit(1);
    }
    a
}

/// Non-comment, non-empty lines of a bed file, split on whitespace.
fn bed_rows(path: &str) -> Vec<Vec<String>> {
    let bytes = std::fs::read(path).unwrap_or_else(|_| {
        let _ = std::io::stdout().flush();
        eprintln!("Error: Could not open file {path}");
        std::process::exit(1);
    });
    String::from_utf8_lossy(&bytes)
        .split('\n')
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| l.split_ascii_whitespace().map(str::to_string).collect())
        .collect()
}

fn int(s: &str) -> i32 {
    stoi(s) as i32
}

/// The analogue track (5', 3') paired with a fork call: the one whose leading end the call shares.
fn paired(is_right: bool, cols: &[String], an: &HashMap<String, (i32, i32)>) -> Option<(i32, i32)> {
    // operator[] on a missing key yields (0,0)
    let p = an.get(&cols[3]).copied().unwrap_or((0, 0));
    let (p5, p3) = (int(&cols[1]), int(&cols[2]));
    if (is_right && p3 == p.1) || (!is_right && p5 == p.0) {
        Some(p)
    } else {
        None
    }
}

fn progress(prog: usize, out: &mut impl Write) {
    if prog % 1000 == 0 {
        let _ = write!(out, "\rProcessed {prog} reads...");
        let _ = out.flush();
    }
}

fn detect_unpack(path: &str, min_len: i32, v5: &mut Vec<i32>, v3: &mut Vec<i32>, out: &mut impl Write) {
    use std::io::{BufRead, BufReader};
    let Ok(f) = std::fs::File::open(path) else { return };
    let mut reader = BufReader::with_capacity(256 * 1024, f);
    let mut buf = Vec::with_capacity(256);
    let mut prog = 0;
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
        let cols: Vec<&str> = line.split_ascii_whitespace().collect();
        if cols.len() < 4 {
            continue;
        }
        let (start, end) = (int(cols[2]), int(cols[3]));
        if end - start < min_len {
            continue;
        }
        v5.push(start);
        v3.push(end);
        prog += 1;
        progress(prog, out);
    }
}

fn bam_unpack(path: &str, min_len: i32, v5: &mut Vec<i32>, v3: &mut Vec<i32>, out: &mut impl Write) {
    use rust_htslib::bam::Read;
    if let Err(e) = std::fs::File::open(path) {
        // the line htslib's sam_open logs before the C++ throws IOerror
        let _ = out.flush();
        eprintln!("[E::hts_open_format] Failed to open file \"{path}\" : {}", crate::common::strerror(&e));
    }
    let mut reader = crate::hts::open_bam(path);
    let mut rec = rust_htslib::bam::Record::new();
    let mut prog = 0;
    while let Some(Ok(())) = reader.read(&mut rec) {
        let (start, end) = crate::hts::ref_span(&rec);
        if end - start < min_len {
            continue;
        }
        v5.push(start);
        v3.push(end);
        prog += 1;
        progress(prog, out);
    }
}

fn simulation(v5: &[i32], v3: &[i32], fork_len: &[i32], n_forks: usize, fs: i32, tol: i32) -> Vec<f64> {
    let mut gen = Mt19937::new(SEED);
    let last_read = (v5.len() as u64).wrapping_sub(1) as i32;
    let last_track = (fork_len.len() as u64).wrapping_sub(1) as i32;
    (0..BS_ITERATIONS)
        .map(|_| {
            let mut run_off = 0i32;
            for _ in 0..n_forks {
                let r = gen.uniform_int(0, last_read) as usize;
                let (r5, r3) = (v5[r], v3[r]);
                let len = fork_len[gen.uniform_int(0, last_track) as usize];
                let start = gen.uniform_int(r5 + fs, r3 - fs);
                if r3 - tol - start < len {
                    run_off += 1;
                }
            }
            run_off as f64 / n_forks as u32 as f64
        })
        .collect()
}

fn observation(run_off: &[bool]) -> Vec<f64> {
    let mut gen = Mt19937::new(SEED);
    let last = (run_off.len() as u64).wrapping_sub(1) as i32;
    (0..BS_ITERATIONS)
        .map(|_| {
            let mut obs = 0i32;
            let mut no_obs = 0i32;
            for _ in 0..run_off.len() {
                if run_off[gen.uniform_int(0, last) as usize] {
                    obs += 1;
                } else {
                    no_obs += 1;
                }
            }
            obs as f64 / (obs + no_obs) as f64
        })
        .collect()
}

pub fn main(argv: &[String]) -> i32 {
    let args = parse_args(argv);
    let fs = 2000;
    let mut is_r9 = false;
    let stdout = std::io::stdout();
    let mut out = stdout.lock();

    let left_rows = if args.left { bed_rows(&args.l_fork) } else { Vec::new() };
    let right_rows = if args.right { bed_rows(&args.r_fork) } else { Vec::new() };

    let mut read_ids: HashSet<&str> = HashSet::new();
    let mut dups: HashSet<&str> = HashSet::new();
    for cols in left_rows.iter().chain(&right_rows) {
        if cols.len() < 4 {
            let _ = out.flush();
            crate::common::fail("Error: Incorrect number of columns in forkSense bed file");
        }
        if !read_ids.insert(&cols[3]) {
            dups.insert(&cols[3]);
        }
    }

    let mut an: HashMap<String, (i32, i32)> = HashMap::new();
    for cols in bed_rows(&args.analogue) {
        if cols.len() < 4 {
            let _ = out.flush();
            crate::common::fail(format!("Error: Incorrect number of columns in analogue bed file {}", args.analogue));
        }
        if !dups.contains(cols[3].as_str()) {
            let v = (int(&cols[1]), int(&cols[2]));
            an.insert(cols[3].clone(), v);
        }
    }

    let mut track_lens: Vec<i32> = Vec::new();
    for (rows, is_right, path) in [(&left_rows, false, &args.l_fork), (&right_rows, true, &args.r_fork)] {
        for cols in rows {
            match cols.len() {
                8 => is_r9 = true,
                9 => is_r9 = false,
                _ => {
                    let _ = out.flush();
                    eprintln!("Error: Incorrect number of columns in forkSense bed file {path}");
                    std::process::exit(1);
                }
            }
            if dups.contains(cols[3].as_str()) {
                continue;
            }
            let Some((s5, s3)) = paired(is_right, cols, &an) else { continue };
            let gap3 = int(&cols[5]) - s3;
            let gap5 = s5 - int(&cols[4]);
            if gap3 > fs && gap5 > fs {
                track_lens.push(s3 - s5);
            }
        }
    }

    let lens_f: Vec<f64> = track_lens.iter().map(|&x| x as f64).collect();
    let mean_len = vector_mean(&lens_f);
    let sd_len = vector_stdv(&lens_f, mean_len);
    // C++: (int) meanAnalogueLen + 3 * stdvAnalogueLen, truncated again on assignment to int
    let min_len = ((mean_len as i32) as f64 + 3.0 * sd_len) as i32;

    let mut v5 = Vec::new();
    let mut v3 = Vec::new();
    if args.human_readable {
        detect_unpack(&args.detect, min_len, &mut v5, &mut v3, &mut out);
    } else {
        bam_unpack(&args.detect, min_len, &mut v5, &mut v3, &mut out);
    }

    let mut n_forks = 0i32;
    let mut fork_unpack = |rows: &Vec<Vec<String>>, is_right: bool| -> Vec<Track> {
        let mut tracks = Vec::new();
        for cols in rows {
            if dups.contains(cols[3].as_str()) {
                continue;
            }
            let (r5, r3) = (int(&cols[4]), int(&cols[5]));
            if r3 - r5 < min_len {
                continue;
            }
            let Some((s5, s3)) = paired(is_right, cols, &an) else { continue };
            let (gap3, gap5) = (r3 - s3, s5 - r5);
            if (is_right && gap5 > fs) || (!is_right && gap3 > fs) {
                n_forks += 1;
            }
            tracks.push(Track { is_right, gap5, gap3 });
        }
        tracks
    };
    let left_tracks = fork_unpack(&left_rows, false);
    let right_tracks = fork_unpack(&right_rows, true);

    let end_tol = if is_r9 { 500 } else { 250 };
    let tols: Vec<i32> = (0..6).map(|k| end_tol + 50 * k).collect();
    let run_offs: Vec<Vec<bool>> = tols
        .iter()
        .map(|&tol| {
            right_tracks
                .iter()
                .chain(&left_tracks)
                .filter_map(|t| {
                    if t.is_right && t.gap5 > fs {
                        Some(t.gap3 < tol)
                    } else if !t.is_right && t.gap3 > fs {
                        Some(t.gap5 < tol)
                    } else {
                        None
                    }
                })
                .collect()
        })
        .collect();

    // release stdout lock before spawning worker threads so worker diagnostics never deadlock
    let _ = out.flush();
    drop(out);

    // every simulation/observation call reseeds its own generator, so the 12 runs are independent
    let (sims, obss): (Vec<Vec<f64>>, Vec<Vec<f64>>) = std::thread::scope(|s| {
        let (v5, v3, track_lens) = (&v5, &v3, &track_lens);
        let handles: Vec<_> = tols
            .iter()
            .zip(&run_offs)
            .map(|(&tol, ro)| {
                let sim = s.spawn(move || simulation(v5, v3, track_lens, ro.len(), fs, tol));
                let obs = s.spawn(move || observation(ro));
                (sim, obs)
            })
            .collect();
        handles.into_iter().map(|(a, b)| (a.join().unwrap(), b.join().unwrap())).unzip()
    });
    let mut out = stdout.lock();
    let total_sim: Vec<f64> = sims.concat();
    let total_obs: Vec<f64> = obss.concat();

    let sim_mean = vector_mean(&total_sim);
    let sim_sd = vector_stdv(&total_sim, sim_mean);
    let obs_mean = vector_mean(&total_obs);
    let obs_sd = vector_stdv(&total_obs, obs_mean);

    let mut gen = Mt19937::new(SEED);
    let diff: Vec<f64> = (0..total_sim.len())
        .map(|_| {
            let o = gen.normal_once(obs_mean, obs_sd);
            o - gen.normal_once(sim_mean, sim_sd)
        })
        .collect();
    let dif_mean = vector_mean(&diff);
    let dif_sd = vector_stdv(&diff, dif_mean);
    let lo = dif_mean - 1.96 * dif_sd;
    let hi = dif_mean + 1.96 * dif_sd;

    let _ = write!(
        out,
        "\nNumber of forks: {n_forks}\nExpected number of analogue tracks at read ends\n   Estimate: {}\n   StandardError: {}\n\
Observed number of analogue tracks at read ends\n   Estimate: {}\n   StandardError: {}\n\
Difference between observed and expected\n   Estimate: {}\n   StandardError: {}\n   95% Confidence Interval: [{}, {}]\n",
        g(sim_mean),
        g(sim_sd),
        g(obs_mean),
        g(obs_sd),
        g(dif_mean),
        g(dif_sd),
        g(lo),
        g(hi)
    );
    let _ = out.flush();

    let start_time = crate::common::local_time("%d/%m/%Y %H:%M:%S");
    // std::ofstream silently writes nothing when the file cannot be opened
    if let Ok(f) = std::fs::File::create(&args.output) {
        let mut s = format!(
            "#DetectFile {}\n#ForkFiles {} {}\n#SystemStartTime {start_time}\n#Software {}\n#Version {VERSION}\n#Commit {}\n#nForks {n_forks}\n\
#ExpectedReadEndFraction {}\n#ExpectedReadEndFraction_StdErr {}\n#ObservedReadEndFraction {}\n#ObservedReadEndFraction_StdErr {}\n\
#Difference {}\n#Difference_StdErr {}\n#95ConfidenceInterval {} {}\n>ExpectedReadEndFractions:\n",
            args.detect,
            args.l_fork,
            args.r_fork,
            exe_path(),
            git_commit(),
            g(sim_mean),
            g(sim_sd),
            g(obs_mean),
            g(obs_sd),
            g(dif_mean),
            g(dif_sd),
            g(lo),
            g(hi)
        );
        for v in &total_sim {
            s += &g(*v);
            s.push('\n');
        }
        s += ">ObservedReadEndFractions:\n";
        for v in &total_obs {
            s += &g(*v);
            s.push('\n');
        }
        let _ = std::io::BufWriter::new(f).write_all(s.as_bytes());
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mt19937_10000th() {
        let mut g = Mt19937::new(5489);
        let mut x = 0;
        for _ in 0..10000 {
            x = g.next();
        }
        assert_eq!(x, 4123659995);
    }

    #[test]
    fn fmt_g() {
        assert_eq!(g(0.123456789), "0.123457");
        assert_eq!(g(1e-7), "1e-07");
        assert_eq!(g(0.0), "0");
    }
}
