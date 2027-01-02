use crate::common::{atof, exit_failure_stdout, fail};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::sync::OnceLock;

pub type PoreModel = Vec<(f64, f64)>;

pub struct HmmTransitionProbs {
    pub external_d2d: f64,
    pub external_d2m: f64,
    pub external_i2m: f64,
    pub external_m2d: f64,
    pub internal_m2i: f64,
    pub internal_i2i: f64,
}

pub struct AdaptiveBandedParams {
    pub min_average_log_emission: f64,
    pub max_gap_threshold: i32,
    pub bandwidth: i32,
}

pub struct Config {
    pub kmer_len: usize,
    pub window_length_align: usize,
    pub fn_dnn_model: &'static str,
    pub pore_model: PoreModel,
    pub pore_model_k0: Vec<f64>,
    analogue_model: OnceLock<PoreModel>,
    unlabelled_model: OnceLock<(PoreModel, Vec<f64>)>,
    pub hmm: HmmTransitionProbs,
    pub banded: AdaptiveBandedParams,
}

fn precompute_k0(m: &PoreModel) -> Vec<f64> {
    let c0 = (0.3989422804014327f64).ln() as f32 as f64;
    m.iter().map(|&(_, s)| if s > 0.0 { c0 - s.ln() } else { f64::NAN }).collect()
}

impl Config {
    pub fn unlabelled_model(&self) -> &PoreModel {
        &self.unlabelled_model.get_or_init(|| {
            let m = import_pore_model_fit_stdv("r10.4.1_unlabelled_gaussian.model", self.kmer_len);
            let k0 = precompute_k0(&m);
            (m, k0)
        }).0
    }
    pub fn unlabelled_model_k0(&self) -> &[f64] {
        &self.unlabelled_model.get_or_init(|| {
            let m = import_pore_model_fit_stdv("r10.4.1_unlabelled_gaussian.model", self.kmer_len);
            let k0 = precompute_k0(&m);
            (m, k0)
        }).1
    }
    pub fn analogue_model(&self) -> &PoreModel {
        self.analogue_model.get_or_init(|| import_pore_model_fit_stdv("r10.4.1_BrdU_gaussian.model", self.kmer_len))
    }
}

static CONFIG: OnceLock<Config> = OnceLock::new();

pub fn config() -> &'static Config {
    CONFIG.get_or_init(|| {
        let k = 9;
        let pore_model = import_pore_model_static_stdv("r10.4.1_400bps.nucleotide.9mer.model", k);
        let pore_model_k0 = precompute_k0(&pore_model);
        Config {
            kmer_len: k,
            window_length_align: 50,
            fn_dnn_model: "dnn_models/detect_model_BrdUEdU_DNAr10_4_1/",
            pore_model,
            pore_model_k0,
            analogue_model: OnceLock::new(),
            unlabelled_model: OnceLock::new(),
            hmm: HmmTransitionProbs {
                external_d2d: 0.3,
                external_d2m: 0.7,
                external_i2m: 0.999,
                external_m2d: 0.0025,
                internal_m2i: 0.001,
                internal_i2i: 0.001,
            },
            banded: AdaptiveBandedParams { min_average_log_emission: -6.0, max_gap_threshold: 5, bandwidth: 100 },
        }
    })
}

/// Root of the DNAscent tree (holds pore_models/ and dnn_models/), with a trailing slash like the
/// C++ build's executablePath. Found by walking up from the executable.
pub fn exe_path() -> &'static str {
    static P: OnceLock<String> = OnceLock::new();
    P.get_or_init(|| {
        let mut dir: Option<PathBuf> = std::env::current_exe().ok().and_then(|p| p.canonicalize().ok());
        while let Some(d) = dir {
            if d.join("pore_models").is_dir() && d.join("dnn_models").is_dir() {
                return format!("{}/", d.display());
            }
            dir = d.parent().map(|p| p.to_path_buf());
        }
        concat!(env!("CARGO_MANIFEST_DIR"), "/../").to_string()
    })
}

pub fn git_commit() -> &'static str {
    option_env!("DNASCENT_COMMIT").filter(|s| !s.is_empty()).unwrap_or("e830fe7ba75392dfc0f4f7d4cd89f8509fec86df")
}

#[inline]
pub fn base_index(b: u8) -> u32 {
    // std::map operator[] inserts 0 for any other character
    match b {
        b'T' => 1,
        b'G' => 2,
        b'C' => 3,
        _ => 0,
    }
}

#[inline]
pub fn kmer2index(kmer: &[u8], k: usize) -> usize {
    let mut r = 0u32;
    for &b in &kmer[..k] {
        r = r.wrapping_mul(4).wrapping_add(base_index(b));
    }
    r as usize
}

/// Ranks of every k-mer of `seq`, computed incrementally.
pub fn kmer_ranks(seq: &[u8], k: usize) -> Vec<u32> {
    if seq.len() < k {
        return Vec::new();
    }
    let mask: u32 = if 2 * k >= 32 { u32::MAX } else { (1u32 << (2 * k)) - 1 };
    let mut out = Vec::with_capacity(seq.len() - k + 1);
    let mut r = 0u32;
    for (i, &b) in seq.iter().enumerate() {
        r = ((r << 2) | base_index(b)) & mask;
        if i + 1 >= k {
            out.push(r);
        }
    }
    out
}

fn io_error(path: &str) -> ! {
    fail(format!("terminate called after throwing an instance of 'IOerror'\n  what():  Could not open file: {path}"))
}

#[inline]
fn padded_kmer_index(key: &[u8], k: usize) -> usize {
    let mut r = 0u32;
    let take = key.len().min(k);
    for &b in &key[..take] {
        r = r.wrapping_mul(4).wrapping_add(base_index(b));
    }
    // Missing trailing bases map to A (0)
    for _ in take..k {
        r = r.wrapping_mul(4);
    }
    r as usize
}

pub fn import_pore_model_static_stdv(filename: &str, k: usize) -> PoreModel {
    let path = format!("{}/pore_models/{}", exe_path(), filename);
    let data = std::fs::read(&path).unwrap_or_else(|_| io_error(&path));
    let mut model = vec![(0.0, 0.0); 4usize.pow(k as u32)];
    for raw in data.split(|&b| b == b'\n') {
        let line = raw.strip_suffix(b"\r").unwrap_or(raw);
        if line.is_empty() || line[0] == b'#' {
            continue;
        }
        let (key, rest) = match line.iter().position(|&b| b == b'\t') {
            Some(i) => (&line[..i], &line[i + 1..]),
            None => (line, &line[..0]),
        };
        let rest_s = std::str::from_utf8(rest).unwrap_or("");
        model[padded_kmer_index(key, k)] = (atof(rest_s), 0.14);
    }
    model
}

pub fn import_pore_model_fit_stdv(filename: &str, k: usize) -> PoreModel {
    let path = format!("{}/pore_models/{}", exe_path(), filename);
    let data = std::fs::read(&path).unwrap_or_else(|_| io_error(&path));
    let mut model = vec![(0.0, 0.0); 4usize.pow(k as u32)];
    for raw in data.split(|&b| b == b'\n') {
        let line = raw.strip_suffix(b"\r").unwrap_or(raw);
        if line.is_empty() || line[0] == b'#' {
            continue;
        }
        let mut it = line.splitn(3, |&b| b == b'\t');
        let key = it.next().unwrap_or(&[]);
        let mean = std::str::from_utf8(it.next().unwrap_or(&[])).unwrap_or("");
        let std = std::str::from_utf8(it.next().unwrap_or(&[])).unwrap_or("");
        model[padded_kmer_index(key, k)] = (atof(mean), atof(std));
    }
    model
}

/// FASTA import with pfasta semantics: name is the header up to whitespace, sequence uppercased.
pub fn import_reference_pfasta(path: &str) -> HashMap<String, String> {
    print!("Importing reference... ");
    let _ = std::io::stdout().flush();
    let mut reference = HashMap::new();
    let mut name: Option<String> = None;
    let mut seq: Vec<u8> = Vec::new();
    if path != "-" {
        let raw = std::fs::read(path).unwrap_or_else(|e| fail(format!("DNAscent: {path}: {e}")));
        seq.reserve(raw.len().min(64 * 1024 * 1024));
        for line in raw.split(|&b| b == b'\n') {
            if line.first() == Some(&b'>') {
                if let Some(n) = name.take() {
                    let s = String::from_utf8(std::mem::take(&mut seq)).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned());
                    reference.insert(n, s);
                }
                let h = &line[1..];
                let end = h.iter().position(|c| c.is_ascii_whitespace()).unwrap_or(h.len());
                name = Some(String::from_utf8_lossy(&h[..end]).into_owned());
            } else if name.is_some() {
                let mut l = line;
                if l.last() == Some(&b'\r') {
                    l = &l[..l.len() - 1];
                }
                // Fast path: standard FASTA sequence lines contain no internal whitespace
                if l.iter().all(|&b| b > b' ') {
                    let start = seq.len();
                    seq.extend_from_slice(l);
                    seq[start..].make_ascii_uppercase();
                } else {
                    seq.extend(l.iter().filter(|c| !c.is_ascii_whitespace()).map(|c| c.to_ascii_uppercase()));
                }
            } else if line.iter().any(|c| !c.is_ascii_whitespace()) {
                fail(format!("DNAscent: {path}: Expected '>' at the start of the first record"));
            }
        }
        if let Some(n) = name {
            let s = String::from_utf8(seq).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned());
            reference.insert(n, s);
        }
        println!("ok.");
        return reference;
    }
    let mut reader = BufReader::with_capacity(256 * 1024, std::io::stdin());
    let mut line = Vec::with_capacity(1024);
    loop {
        line.clear();
        let n = reader.read_until(b'\n', &mut line).unwrap_or_else(|e| fail(format!("DNAscent: {path}: {e}")));
        if n == 0 {
            break;
        }
        if line.first() == Some(&b'>') {
            if let Some(n) = name.take() {
                reference.insert(n, String::from_utf8_lossy(&std::mem::take(&mut seq)).into_owned());
            }
            let h = &line[1..];
            let end = h.iter().position(|c| c.is_ascii_whitespace()).unwrap_or(h.len());
            name = Some(String::from_utf8_lossy(&h[..end]).into_owned());
        } else if name.is_some() {
            seq.extend(line.iter().filter(|c| !c.is_ascii_whitespace()).map(|c| c.to_ascii_uppercase()));
        } else if line.iter().any(|c| !c.is_ascii_whitespace()) {
            fail(format!("DNAscent: {path}: Expected '>' at the start of the first record"));
        }
    }
    if let Some(n) = name {
        reference.insert(n, String::from_utf8_lossy(&seq).into_owned());
    }
    println!("ok.");
    reference
}

/// Line-based FASTA import (import_reference in the C++), used by trainGMM.
#[allow(dead_code)]
pub fn import_reference(path: &str) -> HashMap<String, String> {
    let f = std::fs::File::open(path).unwrap_or_else(|_| io_error(path));
    let mut reference: HashMap<String, String> = HashMap::new();
    let mut current = String::new();
    let mut n = 0;
    for line in BufReader::new(f).lines() {
        let line = line.unwrap();
        if line.starts_with('>') {
            current = line[1..].split(' ').next().unwrap().to_string();
            reference.insert(current.clone(), String::new());
            n += 1;
        } else {
            let up = line.to_ascii_uppercase();
            for c in up.chars() {
                if c == '\r' {
                    continue;
                }
                if !"ATGCNURYKMSWBDHV".contains(c) {
                    exit_failure_stdout(format!("Exiting with error.  Illegal character in reference file: {c}"));
                }
            }
            reference.entry(current.clone()).or_default().push_str(&up);
        }
    }
    if n == 0 {
        exit_failure_stdout("Exiting with error.  No fasta header (>) found in reference file.");
    }
    reference
}

#[derive(Clone)]
pub struct IndexEntry {
    pub batch_index: usize,
    pub row_index: usize,
    pub filepath: String,
}

pub fn parse_index(path: &str) -> HashMap<String, IndexEntry> {
    print!("Loading DNAscent index... ");
    let _ = std::io::stdout().flush();
    let f = std::fs::File::open(path).unwrap_or_else(|_| io_error(path));
    let mut out = HashMap::new();
    for line in BufReader::new(f).lines() {
        let line = line.unwrap();
        let mut it = line.splitn(4, '\t');
        let id = it.next().unwrap_or("").to_string();
        let b = it.next().unwrap_or("");
        let r = it.next().unwrap_or("");
        let p = it.next().unwrap_or("").to_string();
        // stoul("-1") wraps to ULONG_MAX
        let parse = |s: &str| -> usize { crate::common::stoi(s) as usize };
        out.insert(id, IndexEntry { batch_index: parse(b), row_index: parse(r), filepath: p });
    }
    println!("ok.");
    out
}

pub fn io_fail(path: &str) -> ! {
    io_error(path)
}
