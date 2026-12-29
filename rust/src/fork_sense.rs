//! `DNAscent forkSense` (forkSense.cpp): segments EdU and BrdU tracks on detect output (.detect or
//! modBAM) and calls forks, origins and terminations. The C++ includes a TensorFlow header but runs no model.

use crate::common::{fmt_f, get_ext, stoi, throw, vector_mean, ProgressBar, VERSION};
use crate::data_io::{exe_path, git_commit, io_fail};
use crate::hts::{aux_b_ints, aux_str, is_reverse, parse_cigar, qname, tid, BamReader, DenseMap, Record};
use crate::pipeline::run_ordered;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};

const HELP: &str = "forkSense: DNAscent executable that calls replication origins, termination sites, and fork movement.
To run DNAscent forkSense, do:
   DNAscent forkSense -d /path/to/detectOutput.bam -o /path/to/output.forkSense --order EdU,BrdU
Required arguments are:
  -d,--detect               path to output file from DNAscent detect with `detect` or `bam` extension,
  -o,--output               path to output file for forkSense,
     --order                order in which the analogues were pulsed (EdU,BrdU or BrdU,EdU).
Optional arguments are:
  -t,--threads              number of threads (default: 1 thread),
  --markAnalogues           writes analogue incorporation locations to a bed file (default: off),
  --markOrigins             writes replication origin locations to a bed file (default: off),
  --markTerminations        writes replication termination locations to a bed file (default: off),
  --markForks               writes replication fork locations to a bed file (default: off),
  --makeSignatures          writes replication stress signatures to a bed files (default: off),
  --hsmm                    use continuous-probability 5-state HSMM caller and calibrated stall Bayes factor (default: legacy DBSCAN).
DNAscent is under active development by the Boemo Group, Department of Pathology, University of Cambridge (https://www.boemogroup.org/).
Please submit bug reports to GitHub Issues (https://github.com/MBoemo/DNAscent/issues).";

#[derive(Default)]
struct Args {
    detect: String,
    output: String,
    order: String,
    mark_origins: bool,
    mark_terms: bool,
    mark_forks: bool,
    mark_analogues: bool,
    make_signatures: bool,
    hsmm: bool,
    human_readable: bool,
    threads: u32,
}

fn parse_args(argv: &[String]) -> Args {
    if argv.len() < 2 {
        println!("Exiting with error.  Insufficient arguments passed to DNAscent forkSense.\n{HELP}");
        std::process::exit(1);
    }
    if argv[1] == "-h" || argv[1] == "--help" {
        println!("{HELP}");
        std::process::exit(0);
    }
    if argv.len() < 4 {
        println!("Exiting with error.  Insufficient arguments passed to DNAscent forkSense.");
        std::process::exit(1);
    }
    let mut a = Args { threads: 1, ..Default::default() };
    let (mut has_d, mut has_o, mut has_order) = (false, false, false);
    let mut i = 1;
    while i < argv.len() {
        let flag = argv[i].as_str();
        let val = || {
            if i == argv.len() - 1 {
                throw("TrailingFlag", format!("Expected input for flag: {flag}"));
            }
            argv[i + 1].clone()
        };
        let mut step = 2;
        match flag {
            "-d" | "--detect" => {
                let s = val();
                match get_ext(&s) {
                    "bam" => a.human_readable = false,
                    "detect" => a.human_readable = true,
                    ext => throw("InvalidExtension", format!("Output extension should be detect or bam. Received: {ext}")),
                }
                a.detect = s;
                has_d = true;
            }
            "-o" | "--output" => {
                a.output = val();
                has_o = true;
            }
            "--order" => {
                a.order = val();
                has_order = true;
            }
            "-t" | "--threads" => a.threads = stoi(&val()).max(1) as u32,
            "--markOrigins" => (a.mark_origins, step) = (true, 1),
            "--markTerminations" => (a.mark_terms, step) = (true, 1),
            "--markForks" => (a.mark_forks, step) = (true, 1),
            "--markAnalogues" => (a.mark_analogues, step) = (true, 1),
            "--makeSignatures" => (a.make_signatures, step) = (true, 1),
            "--hsmm" => (a.hsmm, step) = (true, 1),
            _ => throw("InvalidOption", format!("Invalid option passed: {flag}")),
        }
        i += step;
    }
    if a.output == a.detect {
        throw("OverwriteFailure", "Output filename would overwrite one of the input files.");
    }
    if !(has_d && has_o && has_order) {
        println!("Exiting with error.  Missing required arguments.\n{HELP}");
        std::process::exit(1);
    }
    if a.order != "EdU,BrdU" && a.order != "BrdU,EdU" {
        println!("Exiting with error.  Analogue order should be EdU,BrdU or BrdU,EdU.\n{HELP}");
        std::process::exit(1);
    }
    a
}

/// iostream `<< double` with default precision 6 (%g).
fn fmt_g(x: f64) -> String {
    if x.is_nan() {
        return if x.is_sign_negative() { "-nan" } else { "nan" }.into();
    }
    if x.is_infinite() {
        return if x < 0.0 { "-inf" } else { "inf" }.into();
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0" } else { "0" }.into();
    }
    let e = format!("{x:.5e}");
    let (m, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let strip = |s: &str| if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s.to_string() };
    if !(-4..6).contains(&exp) {
        format!("{}e{}{:02}", strip(m), if exp < 0 { '-' } else { '+' }, exp.abs())
    } else {
        strip(&format!("{:.*}", (5 - exp) as usize, x))
    }
}

/// std::stof: numeric prefix parsed as float.
fn stof(s: &str) -> f32 {
    if let Ok(v) = s.parse::<f32>() {
        return v;
    }
    let t = s.trim_start();
    for end in (1..=t.len()).rev() {
        if t.is_char_boundary(end) {
            if let Ok(v) = t[..end].parse::<f32>() {
                return v;
            }
        }
    }
    throw("std::invalid_argument", "stof")
}

/// std::getline tokens: no trailing empty token.
fn getline_split(s: &str, d: char) -> Vec<&str> {
    let mut v: Vec<&str> = s.split(d).collect();
    if v.last() == Some(&"") {
        v.pop();
    }
    v
}

/// Estimated incorporation: (BrdU centroid, BrdU lower bound, EdU centroid, EdU lower bound).
struct KMeans {
    brdu: f64,
    brdu_lb: f64,
    edu: f64,
    edu_lb: f64,
}

/// twoMeans_fs, returning (centroid, lower bound) of the higher cluster (zero allocations).
fn two_means(obs: &[f64]) -> (f64, f64) {
    let (mut c1_new, mut c2_new) = (0.01, 0.5);
    let tol = 0.0001;
    let (mut min1, mut min2) = (0.0, 0.0);
    for _ in 0..100 {
        let (c1_old, c2_old) = (c1_new, c2_new);
        let (mut s1, mut n1, mut s2, mut n2) = (0.0, 0usize, 0.0, 0usize);
        let (mut m1, mut m2) = (f64::INFINITY, f64::INFINITY);
        for &x in obs {
            if (x - c1_old).abs() < (x - c2_old).abs() {
                s1 += x;
                n1 += 1;
                if x < m1 {
                    m1 = x;
                }
            } else {
                s2 += x;
                n2 += 1;
                if x < m2 {
                    m2 = x;
                }
            }
        }
        c1_new = if n1 > 0 { s1 / n1 as f64 } else { f64::NAN };
        c2_new = if n2 > 0 { s2 / n2 as f64 } else { f64::NAN };
        min1 = if n1 > 0 { m1 } else { 0.0 };
        min2 = if n2 > 0 { m2 } else { 0.0 };
        if !((c1_old - c1_new).abs() > tol || (c2_old - c2_new).abs() > tol) {
            break;
        }
    }
    if c1_new > c2_new {
        (c1_new, min1)
    } else {
        (c2_new, min2)
    }
}

fn estimate_incorporation(brdu: &[f64], edu: &[f64]) -> KMeans {
    let (b_p, b_lb) = two_means(brdu);
    let (e_p, e_lb) = two_means(edu);
    eprintln!("Estimated fraction of BrdU substitution in BrdU-positive regions: {}", fmt_g(b_p));
    eprintln!("Estimated BrdU substitution lower bound in BrdU-positive regions: {}", fmt_g(b_lb));
    eprintln!("Estimated fraction of EdU substitution in EdU-positive regions: {}", fmt_g(e_p));
    eprintln!("Estimated EdU substitution lower bound in EdU-positive regions: {}", fmt_g(e_lb));
    KMeans { brdu: b_p, brdu_lb: b_lb, edu: e_p, edu_lb: e_lb }
}

struct DetRead {
    id: String,
    chrom: String,
    ref_start: i32,
    ref_end: i32,
    strand: String,
    is_reverse: bool,
    coords: Vec<i32>,
    brdu: Vec<f64>,
    edu: Vec<f64>,
    ref_to_query: DenseMap<u32>,
}

impl DetRead {
    fn from_bam(rec: &Record, names: &[String]) -> DetRead {
        let cm = parse_cigar(rec);
        let rev = is_reverse(rec);
        let mut coords = Vec::new();
        let (mut brdu_rng, mut edu_rng) = ((0usize, 0usize), (0usize, 0usize));
        let mut offset = 0usize;
        let mut prev: u32 = 0;
        if let Some(mm) = aux_str(rec, b"MM") {
            for field in getline_split(&mm, ';') {
                let mut toks = getline_split(field, ',').into_iter();
                let key = match toks.next().unwrap_or("") {
                    "N+b?" => "BrdU",
                    "N+e?" => "EdU",
                    k => k,
                };
                let start = offset;
                for skip in toks {
                    if key == "BrdU" {
                        let q = prev.wrapping_add(stoi(skip) as i32 as u32);
                        if !cm.query_to_ref.contains(q as usize) {
                            eprintln!("issue in read");
                        }
                        let on_ref = cm.query_to_ref.at(q as usize) as i32;
                        coords.push(if rev { cm.ref_end - on_ref } else { cm.ref_start + on_ref });
                        prev = q.wrapping_add(1);
                    }
                    offset += 1;
                }
                match key {
                    "BrdU" => brdu_rng = (start, offset),
                    "EdU" => edu_rng = (start, offset),
                    _ => {}
                }
            }
        }
        let probs: Vec<f64> = aux_b_ints(rec, b"ML").unwrap_or_default().into_iter().map(|v| v as f64 / 255.0).collect();
        if brdu_rng.1 > probs.len() || edu_rng.1 > probs.len() {
            crate::common::fail(format!(
                "Malformed modBAM ML tag on read {}: expected at least {} values, found {}.",
                String::from_utf8_lossy(qname(rec)),
                brdu_rng.1.max(edu_rng.1),
                probs.len()
            ));
        }
        let mut brdu = probs[brdu_rng.0..brdu_rng.1].to_vec();
        let mut edu = probs[edu_rng.0..edu_rng.1].to_vec();
        if brdu.len() != coords.len() || edu.len() != coords.len() {
            crate::common::fail(format!(
                "Malformed modBAM MM/ML tag on read {}: BrdU ({}) / EdU ({}) / coords ({}) length mismatch.",
                String::from_utf8_lossy(qname(rec)),
                brdu.len(),
                edu.len(),
                coords.len()
            ));
        }
        if rev {
            brdu.reverse();
            edu.reverse();
            coords.reverse();
        }
        let t = tid(rec);
        let chrom = if t >= 0 { names.get(t as usize).cloned().unwrap_or_else(|| "*".to_string()) } else { "*".to_string() };
        DetRead {
            id: String::from_utf8_lossy(qname(rec)).into_owned(),
            chrom,
            ref_start: cm.ref_start,
            ref_end: cm.ref_end,
            strand: if rev { "rev" } else { "fwd" }.into(),
            is_reverse: rev,
            coords,
            brdu,
            edu,
            ref_to_query: cm.ref_to_query,
        }
    }

    fn call_fractions(&self) -> (Vec<f64>, Vec<f64>) {
        let (mut bf, mut ef) = (Vec::new(), Vec::new());
        let (mut b, mut e, mut att, mut start) = (0, 0, 0, -1);
        for i in 0..self.coords.len() {
            if self.brdu[i] > 0.5 {
                b += 1;
            } else if self.edu[i] > 0.5 {
                e += 1;
            }
            att += 1;
            if start == -1 {
                start = self.coords[i];
            }
            if self.coords[i] - start > 2000 && att >= 200 {
                bf.push(b as f64 / att as f64);
                ef.push(e as f64 / att as f64);
                (b, e, att, start) = (0, 0, 0, -1);
            }
        }
        (bf, ef)
    }

    fn bed(&self, lc: i32, rc: i32) -> String {
        format!("{} {} {} {} {} {} {}", self.chrom, lc, rc, self.id, self.ref_start, self.ref_end, self.strand)
    }
}

#[derive(Clone, Default)]
struct Seg {
    lc: i32,
    li: i32,
    rc: i32,
    ri: i32,
    partners: i32,
    score: f64,
    sig: [f64; 7],
    qspan: i32,
}

fn seg(lc: i32, li: i32, rc: i32, ri: i32) -> Seg {
    Seg { lc, li, rc, ri, ..Default::default() }
}

/// Positions with prefix counts of calls (pc) and competing calls (pa) above 0.5.
struct Calls<'a> {
    pos: &'a [i32],
    pc: &'a [u32],
    pa: &'a [u32],
    sorted: bool,
}

impl<'a> Calls<'a> {
    fn sub(&self, s: usize, e: usize) -> Calls<'a> {
        Calls { pos: &self.pos[s..=e], pc: &self.pc[s..=e + 1], pa: &self.pa[s..=e + 1], sorted: self.sorted }
    }

    /// Over indices lo..hi: (count, calls, competing calls) at positions in [vmin, vmax].
    fn range(&self, lo: usize, hi: usize, vmin: i32, vmax: i32) -> (usize, i64, i64) {
        if !self.sorted {
            let (mut n, mut c, mut a) = (0, 0, 0);
            for j in lo..hi {
                if self.pos[j] >= vmin && self.pos[j] <= vmax {
                    n += 1;
                    c += (self.pc[j + 1] - self.pc[j]) as i64;
                    a += (self.pa[j + 1] - self.pa[j]) as i64;
                }
            }
            return (n, c, a);
        }
        let w = &self.pos[lo..hi];
        let (l, r) = (lo + w.partition_point(|&p| p < vmin), lo + w.partition_point(|&p| p <= vmax));
        (r - l, self.pc[r] as i64 - self.pc[l] as i64, self.pa[r] as i64 - self.pa[l] as i64)
    }
}

fn prefix(v: &[f64]) -> Vec<u32> {
    let mut out = Vec::with_capacity(v.len() + 1);
    let mut n = 0;
    out.push(0);
    for &x in v {
        n += (x > 0.5) as u32;
        out.push(n);
    }
    out
}

/// DBSCAN_mod: true where the index is not noise. O(N) two-pointer scan when sorted.
fn dbscan(v: &Calls, eps: i32, min_density: f64) -> Vec<bool> {
    let n = v.pos.len();
    if !v.sorted {
        return (0..n as i32)
            .map(|i| {
                let lo = (i - eps).max(0) as usize;
                let hi = (i + eps).min(n as i32 - 1) as usize;
                let ev = v.pos[i as usize];
                let (cnt, c, a) = v.range(lo, hi + 1, ev - eps, ev + eps);
                let min_points = (cnt as f64 * min_density) as i32;
                (c - a).max(0) >= min_points as i64
            })
            .collect();
    }
    let eps_u = eps.max(0) as usize;
    let mut out = Vec::with_capacity(n);
    let (mut l, mut r) = (0usize, 0usize);
    for i in 0..n {
        let ev = v.pos[i];
        let vmin = ev.saturating_sub(eps);
        let vmax = ev.saturating_add(eps);
        let lo = i.saturating_sub(eps_u);
        let hi_excl = (i + eps_u + 1).min(n);
        if l < lo {
            l = lo;
        }
        while l < hi_excl && v.pos[l] < vmin {
            l += 1;
        }
        if r < l {
            r = l;
        }
        while r < hi_excl && v.pos[r] <= vmax {
            r += 1;
        }
        let cnt = r - l;
        let c = v.pc[r] as i64 - v.pc[l] as i64;
        let a = v.pa[r] as i64 - v.pa[l] as i64;
        let min_points = (cnt as f64 * min_density) as i32;
        out.push((c - a).max(0) >= min_points as i64);
    }
    out
}

fn segmentation_trim(v: &Calls, s: usize, e: usize) -> (usize, usize) {
    let eps = 500;
    if v.pos[e] - v.pos[s] < 10 * eps {
        return (0, 0);
    }
    let w = v.sub(s, e);
    let n = w.pos.len() as i32;
    let mut dens = Vec::new();
    let mut i = (0.33 * n as f64) as i32;
    while (i as f64) < 0.66 * n as f64 {
        let lb = (i - eps).max(0) as usize;
        let ub = (i + eps).min(n) as usize;
        let ev = w.pos[i as usize];
        let (cnt, c, a) = w.range(lb, ub, ev - eps + 1, ev + eps - 1);
        dens.push((c - a) as f64 / cnt as f64);
        i += 1;
    }
    let labels = dbscan(&w, eps, vector_mean(&dens));
    let left = labels.iter().take_while(|l| !**l).count();
    let right = labels[1..].iter().rev().take_while(|l| !**l).count();
    (left, right)
}

/// One pass of callSegmentation: segments of `prim` closed by thymidine or the other analogue.
fn segments(coords: &[i32], prim: &[u8], other: &[u8], thym: &[u8], v: &Calls) -> Vec<Seg> {
    let min_len = 1000;
    let mut out = Vec::new();
    let push = |out: &mut Vec<Seg>, mut si: usize, mut ei: usize| {
        let (l, r) = segmentation_trim(v, si, ei);
        if si + l > ei.saturating_sub(r) || si + l >= coords.len() {
            return;
        }
        si += l;
        ei -= r;
        out.push(seg(coords[si], si as i32, coords[ei], ei as i32));
    };
    let (mut in_seg, mut sc, mut si) = (false, -1, 0usize);
    for i in 0..coords.len() {
        if prim[i] == 1 && !in_seg {
            sc = coords[i];
            si = i;
            in_seg = true;
        } else if in_seg && (thym[i] == 1 || other[i] == 1) {
            if (coords[i] - sc).abs() >= min_len {
                push(&mut out, si, i);
            }
            in_seg = false;
        }
    }
    if in_seg {
        let ei = coords.len() - 1;
        if (coords[ei] - sc).abs() >= min_len {
            push(&mut out, si, ei);
        }
    }
    out
}

fn stitch(p: &[Seg], s: &[Seg]) -> Vec<Seg> {
    let n = p.len();
    let mut conn: Vec<Option<usize>> = vec![None; n];
    for i in 0..n {
        for j in i + 1..n {
            if p[j].lc - p[i].rc < 3000 && !s.iter().any(|k| p[i].rc <= k.lc && k.rc <= p[j].lc) {
                conn[i] = Some(j);
                break;
            }
        }
    }
    let mut ignore = vec![false; n];
    let mut out = Vec::new();
    for i in 0..n {
        if ignore[i] {
            continue;
        }
        let (mut ec, mut ei, mut t) = (p[i].rc, p[i].ri, i);
        while let Some(m) = conn[t] {
            ec = p[m].rc;
            ei = p[m].ri;
            ignore[m] = true;
            t = m;
        }
        out.push(seg(p[i].lc, p[i].li, ec, ei));
    }
    out
}

/// (BrdU calls, EdU calls, attempts) over indices from..to.
fn count_calls(r: &DetRead, from: i32, to: i32) -> (i32, i32, i32) {
    let (mut b, mut e, mut n) = (0, 0, 0);
    for j in from..to {
        b += (r.brdu[j as usize] > 0.5) as i32;
        e += (r.edu[j as usize] > 0.5) as i32;
        n += 1;
    }
    (b, e, n)
}

fn query_span(r: &DetRead, lc: i32, rc: i32) -> i32 {
    let (l, rr) = if r.is_reverse { (r.ref_end - lc, r.ref_end - rc) } else { (lc - r.ref_start, rc - r.ref_start) };
    let ql = r.ref_to_query.at(l as u32 as usize) as i32;
    let qr = r.ref_to_query.at(rr as u32 as usize) as i32;
    (qr - ql).abs()
}

fn mid(s: &Seg) -> (i32, i32) {
    ((s.lc + s.rc) / 2, (s.li + s.ri) / 2)
}

/// For each x in xs, the closest y in ys (`gap` is None when y is on the wrong side of x), kept
/// when no other x is closer to that y. Returns (x index, y index).
fn closest_pairs(xs: &[Seg], ys: &[Seg], max_gap: i32, gap: impl Fn(&Seg, &Seg) -> Option<i32>) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    for xi in 0..xs.len() {
        let (mut min_dist, mut best) = (i32::MAX, None);
        for (yi, y) in ys.iter().enumerate() {
            if let Some(d) = gap(&xs[xi], y) {
                if d < min_dist {
                    min_dist = d;
                    best = Some(yi);
                }
            }
        }
        let Some(b) = best else { continue };
        let failed = (0..xs.len()).any(|x2| x2 != xi && gap(&xs[x2], &ys[b]).is_some_and(|d| d < min_dist));
        if !failed && min_dist < max_gap {
            pairs.push((xi, b));
        }
    }
    pairs
}

/// callForks: returns (left forks, right forks); a1/a2 are the first/second pulse segments.
fn call_forks(r: &DetRead, a1: &mut [Seg], a2: &mut [Seg], hr: bool) -> (Vec<Seg>, Vec<Seg>) {
    // pairing never reads partners, so counting after both passes matches the C++
    let right_pairs = closest_pairs(a1, a2, 5000, |x, y| if y.lc < x.rc { None } else { Some(y.lc - x.rc) });
    let left_pairs = closest_pairs(a1, a2, 5000, |x, y| if x.lc < y.rc { None } else { Some(x.lc - y.rc) });
    for &(i1, i2) in right_pairs.iter().chain(&left_pairs) {
        a1[i1].partners += 1;
        a2[i2].partners += 1;
    }
    let fork = |lc: i32, li: i32, rc: i32, ri: i32, tip: i32, an1: f64, an2: f64, in_a1: (i32, i32, i32), in_a2: (i32, i32, i32)| {
        let mut s = seg(lc, li, rc, ri);
        s.partners = tip;
        s.qspan = if hr { -1 } else { query_span(r, lc, rc) };
        let (b_in_1, e_in_1, att_1) = in_a1;
        let (b_in_2, e_in_2, att_2) = in_a2;
        s.sig = [
            (rc - lc) as f64,
            an1,
            an2,
            b_in_1 as f64 / att_1 as f64,
            e_in_1 as f64 / att_1 as f64,
            e_in_2 as f64 / att_2 as f64,
            b_in_2 as f64 / att_2 as f64,
        ];
        s
    };
    let mut right = Vec::new();
    for &(i1, i2) in &right_pairs {
        let (s1, s2) = (&a1[i1], &a2[i2]);
        let (lc, li) = if s1.partners == 2 { mid(s1) } else { (s1.lc, s1.li) };
        let ((rc, ri), tip) = if s2.partners == 2 { (mid(s2), 1) } else { ((s2.rc, s2.ri), 0) };
        right.push(fork(lc, li, rc, ri, tip, (s1.rc - lc) as f64, (rc - s2.lc) as f64, count_calls(r, li, s1.ri), count_calls(r, s2.li, ri)));
    }
    let mut left = Vec::new();
    for &(i1, i2) in &left_pairs {
        let (s1, s2) = (&a1[i1], &a2[i2]);
        let ((lc, li), tip) = if s2.partners == 2 { (mid(s2), 1) } else { ((s2.lc, s2.li), 0) };
        let (rc, ri) = if s1.partners == 2 { mid(s1) } else { (s1.rc, s1.ri) };
        left.push(fork(lc, li, rc, ri, tip, (rc - s1.lc) as f64, (s2.rc - lc) as f64, count_calls(r, s1.li, ri), count_calls(r, li, s2.ri)));
    }
    (left, right)
}

fn call_stalls(r: &DetRead, order: &str, left: &mut [Seg], right: &mut [Seg]) {
    let filt = 2000;
    let second = if order == "EdU,BrdU" { &r.brdu } else { &r.edu };
    let beta = 1.0f64;
    let alpha = 1.0 / (2.0 / (1.0 + (-1.0 * beta).exp())).ln();
    let n = r.coords.len() as i32;
    let frac = |tip: i32, from: i32, to: i32| -> Option<f64> {
        let (mut pos, mut att) = (0, 0);
        for j in from..to {
            if (r.coords[tip as usize] - r.coords[j as usize]).abs() < filt {
                pos += (second[j as usize] > 0.5) as i32;
                att += 1;
            }
        }
        (att >= 50).then(|| pos as f64 / att as f64)
    };
    let scale = |s: f64| alpha * (1.0 + (beta * (s - 1.0)).exp()).ln() - alpha * (1.0 + (beta * (-1.0)).exp()).ln();
    for (forks, is_right) in [(right, true), (left, false)] {
        for s in forks.iter_mut() {
            if s.partners > 0 {
                s.score = -1.0;
                continue;
            }
            let tip = if is_right { s.ri } else { s.li };
            let mut max_score = -3.0;
            // each `continue` below leaves the score at 0, as in the C++
            if tip > filt && tip < n - filt {
                let Some(lhs) = frac(tip, tip - filt, tip) else { continue };
                if is_right && lhs < 0.2 {
                    continue;
                }
                let Some(rhs) = frac(tip, tip, tip + filt) else { continue };
                if !is_right && rhs < 0.2 {
                    continue;
                }
                let (hi, lo) = if is_right { (lhs, rhs) } else { (rhs, lhs) };
                let score = if hi - lo > 0.0 { scale((hi - lo) / hi) } else { -2.0 };
                if score > max_score {
                    max_score = score;
                }
            }
            s.score = max_score;
        }
    }
}

/// callOrigins (terms = false) and callTerminations (terms = true) as bed lines.
fn call_ori_term(r: &DetRead, left: &[Seg], right: &[Seg], terms: bool) -> String {
    let gap = |l: &Seg, rf: &Seg| -> Option<i32> {
        if terms {
            (l.rc >= rf.rc).then_some(l.rc - rf.lc)
        } else {
            (rf.rc >= l.rc).then_some(rf.rc - l.lc)
        }
    };
    let mut out = String::new();
    for (li, bi) in closest_pairs(left, right, i32::MAX, gap) {
        let (x, y) = if terms { (left[li].lc, right[bi].rc) } else { (left[li].rc, right[bi].lc) };
        out += &r.bed(x.min(y), x.max(y));
        out.push('\n');
    }
    out
}

/// Continuous-probability 5-state HSMM (implemented as an exact O(T) 17-substate minimum-dwell
/// chain) over 250 bp genomic bins with Empirical Bayes per-read incorporation adaptation.
/// Macro states: 0=U, 1=P1R, 2=P2R, 3=P1L, 4=P2L. Pulse states have 4 substates (min dwell 1 kb).
fn hsmm_segment(r: &DetRead, order: &str, km: &KMeans, hr: bool) -> (Vec<Seg>, Vec<Seg>, Vec<Seg>, Vec<Seg>) {
    let n = r.coords.len();
    if n < 20 {
        return (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    }
    let (p1_vec, p2_vec, g_mu1, g_mu2) = if order == "EdU,BrdU" {
        (&r.edu, &r.brdu, km.edu.clamp(0.12, 0.85), km.brdu.clamp(0.12, 0.85))
    } else {
        (&r.brdu, &r.edu, km.brdu.clamp(0.12, 0.85), km.edu.clamp(0.12, 0.85))
    };

    // Bin calls into contiguous 250 bp genomic windows.
    struct Bin {
        s_idx: usize,
        e_idx: usize, // inclusive
        s1: f64,
        s2: f64,
        n: f64,
    }
    let bin_bp = 250;
    let mut bins: Vec<Bin> = Vec::new();
    let mut start = 0usize;
    while start < n {
        let c0 = r.coords[start];
        let (mut s1, mut s2, mut cnt) = (0.0, 0.0, 0.0);
        let mut end = start;
        while end < n && (r.coords[end] - c0).abs() < bin_bp {
            let a = p1_vec[end].clamp(0.0, 1.0);
            let b = p2_vec[end].clamp(0.0, 1.0);
            let sum = a + b;
            let (a, b) = if sum > 1.0 { (a / sum, b / sum) } else { (a, b) };
            s1 += a;
            s2 += b;
            cnt += 1.0;
            end += 1;
        }
        bins.push(Bin { s_idx: start, e_idx: end - 1, s1, s2, n: cnt });
        start = end;
    }
    let t_len = bins.len();
    if t_len < 8 {
        return (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    }

    // Empirical Bayes per-read adaptation of analogue incorporation rates (shrunk toward global KMeans).
    let bg1 = 0.02f64;
    let bg2 = 0.02f64;
    let mut th1 = g_mu1;
    let mut th2 = g_mu2;
    let rho = 0.06f64; // overdispersion factor accounting for correlated neighboring calls
    let bin_ll = |b: &Bin, q1: f64, q2: f64| -> f64 {
        let q0 = (1.0 - q1 - q2).max(1e-4);
        let w = b.n / (1.0 + rho * (b.n - 1.0).max(0.0));
        let f1 = b.s1 / b.n;
        let f2 = b.s2 / b.n;
        let f0 = (1.0 - f1 - f2).max(0.0);
        w * (f1 * q1.ln() + f2 * q2.ln() + f0 * q0.ln())
    };
    for _ in 0..2 {
        let (mut num1, mut den1) = (200.0 * g_mu1, 200.0);
        let (mut num2, mut den2) = (200.0 * g_mu2, 200.0);
        for b in &bins {
            let l0 = bin_ll(b, bg1, bg2);
            let l1 = bin_ll(b, th1, bg2);
            let l2 = bin_ll(b, bg1, th2);
            let m = l0.max(l1).max(l2);
            let (e0, e1, e2) = ((l0 - m).exp(), (l1 - m).exp(), (l2 - m).exp());
            let z = e0 + e1 + e2;
            let (r1, r2) = (e1 / z, e2 / z);
            num1 += r1 * b.s1;
            den1 += r1 * b.n;
            num2 += r2 * b.s2;
            den2 += r2 * b.n;
        }
        th1 = (num1 / den1).clamp(0.10, 0.90);
        th2 = (num2 / den2).clamp(0.10, 0.90);
    }

    // 17 substates:
    //  0: U
    //  1..=4: P1R (min dwell 4 bins = 1 kb)
    //  5..=8: P2R
    //  9..=12: P1L
    // 13..=16: P2L
    const S: usize = 17;
    let neg_inf = f64::NEG_INFINITY;
    let mut trans = [[neg_inf; S]; S];
    let stay_u = (0.985f64).ln();
    let stay_p = (0.94f64).ln();
    let enter_fork = (0.004f64).ln();
    let switch_pulse = (0.055f64).ln();
    let exit_u = (0.045f64).ln();
    let ori_term_jump = (0.015f64).ln();
    let partial_enter = (0.0005f64).ln();

    // U transitions
    trans[0][0] = stay_u;
    trans[0][1] = enter_fork; // U -> P1R (start rightward fork)
    trans[0][13] = enter_fork; // U -> P2L (start leftward fork)
    trans[0][5] = partial_enter; // U -> P2R (partial / gap)
    trans[0][9] = partial_enter; // U -> P1L (partial / gap)

    // Minimum-dwell chains
    for base in [1usize, 5, 9, 13] {
        trans[base][base + 1] = 0.0;
        trans[base + 1][base + 2] = 0.0;
        trans[base + 2][base + 3] = 0.0;
        trans[base + 3][base + 3] = stay_p;
    }
    // Pulse-to-pulse and exit transitions (from dwell-satisfied state base + 3)
    trans[4][5] = switch_pulse; // P1R -> P2R (rightward fork)
    trans[4][0] = exit_u; // P1R -> U (gap before P2R or orphan)
    trans[8][0] = exit_u; // P2R -> U (fork ends / stalls)
    trans[8][13] = ori_term_jump; // P2R -> P2L (termination)

    trans[16][9] = switch_pulse; // P2L -> P1L (leftward fork)
    trans[16][0] = exit_u; // P2L -> U
    trans[12][0] = exit_u; // P1L -> U (origin fired pre-pulse or end)
    trans[12][1] = ori_term_jump; // P1L -> P1R (origin fired during pulse 1)

    let mut dp = [neg_inf; S];
    // Allow reads to start mid-track in any state (with slight preference for U)
    dp[0] = 0.0;
    for s in 1..S {
        dp[s] = -1.5;
    }
    let mut back = vec![[0u8; S]; t_len];

    for (t, b) in bins.iter().enumerate() {
        let e_u = bin_ll(b, bg1, bg2);
        let e_p1 = bin_ll(b, th1, bg2);
        let e_p2 = bin_ll(b, bg1, th2);
        let emit = [
            e_u, e_p1, e_p1, e_p1, e_p1, e_p2, e_p2, e_p2, e_p2, e_p1, e_p1, e_p1, e_p1, e_p2, e_p2, e_p2, e_p2,
        ];
        if t == 0 {
            for s in 0..S {
                dp[s] += emit[s];
            }
            continue;
        }
        let mut next = [neg_inf; S];
        for s_to in 0..S {
            let (mut best_v, mut best_p) = (neg_inf, 0u8);
            for s_from in 0..S {
                let tr = trans[s_from][s_to];
                if tr.is_finite() {
                    let v = dp[s_from] + tr;
                    if v > best_v {
                        best_v = v;
                        best_p = s_from as u8;
                    }
                }
            }
            next[s_to] = best_v + emit[s_to];
            back[t][s_to] = best_p;
        }
        dp = next;
    }

    let mut cur = (0..S).max_by(|&a, &b| dp[a].total_cmp(&dp[b])).unwrap_or(0);
    let mut states = vec![0u8; t_len];
    for t in (0..t_len).rev() {
        states[t] = match cur {
            0 => 0,
            1..=4 => 1,   // P1R
            5..=8 => 2,   // P2R
            9..=12 => 3,  // P1L
            13..=16 => 4, // P2L
            _ => 0,
        };
        cur = back[t][cur] as usize;
    }

    // Collapse into macro runs (state, start_bin, end_bin_inclusive).
    let mut runs: Vec<(u8, usize, usize)> = Vec::new();
    let mut i = 0;
    while i < t_len {
        let st = states[i];
        let mut j = i;
        while j + 1 < t_len && states[j + 1] == st {
            j += 1;
        }
        if st != 0 {
            runs.push((st, i, j));
        }
        i = j + 1;
    }

    let make_seg = |b_lo: usize, b_hi: usize| -> Seg {
        let li = bins[b_lo].s_idx as i32;
        let ri = bins[b_hi].e_idx as i32;
        seg(r.coords[li as usize], li, r.coords[ri as usize], ri)
    };

    // Emit directional forks directly from HSMM state transitions so P2R -> U -> P1R is never
    // falsely paired as a leftward fork. Also populate a1/a2 partner counts for BED output.
    let mut a1_segs: Vec<Seg> = Vec::new();
    let mut a2_segs: Vec<Seg> = Vec::new();
    let mut left_forks: Vec<Seg> = Vec::new();
    let mut right_forks: Vec<Seg> = Vec::new();

    // Collapse runs into segments while preserving macro state (1=P1R, 2=P2R, 3=P1L, 4=P2L).
    let mut typed_runs: Vec<(u8, Seg)> = Vec::new();
    for &(st, lo, hi) in &runs {
        let s = make_seg(lo, hi);
        if s.rc - s.lc < 900 {
            continue;
        }
        if let Some((prev_st, prev_seg)) = typed_runs.last_mut() {
            if *prev_st == st && s.lc - prev_seg.rc <= 3000 {
                prev_seg.rc = s.rc;
                prev_seg.ri = s.ri;
                continue;
            }
        }
        typed_runs.push((st, s));
    }

    let make_fork = |lc: i32, li: i32, rc: i32, ri: i32, tip: i32, an1: f64, an2: f64, in_a1: (i32, i32, i32), in_a2: (i32, i32, i32)| {
        let mut s = seg(lc, li, rc, ri);
        s.partners = tip;
        s.qspan = if hr { -1 } else { query_span(r, lc, rc) };
        let (b_in_1, e_in_1, att_1) = in_a1;
        let (b_in_2, e_in_2, att_2) = in_a2;
        s.sig = [
            (rc - lc) as f64,
            an1,
            an2,
            b_in_1 as f64 / att_1.max(1) as f64,
            e_in_1 as f64 / att_1.max(1) as f64,
            e_in_2 as f64 / att_2.max(1) as f64,
            b_in_2 as f64 / att_2.max(1) as f64,
        ];
        s
    };

    for idx in 0..typed_runs.len() {
        let (st, ref s) = typed_runs[idx];
        match st {
            1 => {
                // Rightward fork: P1R followed by P2R within 5 kb
                if let Some((2, s2)) = typed_runs.get(idx + 1) {
                    if s2.lc - s.rc < 5000 {
                        let converged = matches!(typed_runs.get(idx + 2), Some((4, s3)) if s3.lc - s2.rc <= 1000);
                        let f = make_fork(
                            s.lc,
                            s.li,
                            s2.rc,
                            s2.ri,
                            converged as i32,
                            (s.rc - s.lc) as f64,
                            (s2.rc - s2.lc) as f64,
                            count_calls(r, s.li, s.ri),
                            count_calls(r, s2.li, s2.ri),
                        );
                        right_forks.push(f);
                        let mut p1 = s.clone();
                        p1.partners = 1;
                        let mut p2 = s2.clone();
                        p2.partners = 1;
                        a1_segs.push(p1);
                        a2_segs.push(p2);
                    }
                }
            }
            4 => {
                // Leftward fork: P2L followed by P1L within 5 kb
                if let Some((3, s1)) = typed_runs.get(idx + 1) {
                    if s1.lc - s.rc < 5000 {
                        let converged = idx > 0 && matches!(typed_runs.get(idx - 1), Some((2, s0)) if s.lc - s0.rc <= 1000);
                        let f = make_fork(
                            s.lc,
                            s.li,
                            s1.rc,
                            s1.ri,
                            converged as i32,
                            (s1.rc - s1.lc) as f64,
                            (s.rc - s.lc) as f64,
                            count_calls(r, s1.li, s1.ri),
                            count_calls(r, s.li, s.ri),
                        );
                        left_forks.push(f);
                        let mut p2 = s.clone();
                        p2.partners = 1;
                        let mut p1 = s1.clone();
                        p1.partners = 1;
                        a2_segs.push(p2);
                        a1_segs.push(p1);
                    }
                }
            }
            _ => {}
        }
    }
    if order == "EdU,BrdU" {
        (a2_segs, a1_segs, left_forks, right_forks) // (brdu, edu, left, right)
    } else {
        (a1_segs, a2_segs, left_forks, right_forks)
    }
}

/// Calibrated Beta-Binomial log Bayes factor stall score down to 500 bp from read ends,
/// using continuous analogue probabilities instead of 0.5 binarization.
fn call_stalls_hsmm(r: &DetRead, order: &str, left: &mut [Seg], right: &mut [Seg]) {
    let second = if order == "EdU,BrdU" { &r.brdu } else { &r.edu };
    let n = r.coords.len();
    let window_bp = 2000;
    let min_end_bp = 500;
    let lbeta = |a: f64, b: f64| -> f64 {
        // Stirling / Lanczos log-gamma for Beta(a, b) normalization
        fn lgamma(z: f64) -> f64 {
            let mut x = z;
            let mut acc = 0.0;
            while x < 7.0 {
                acc -= x.ln();
                x += 1.0;
            }
            let inv = 1.0 / (x * x);
            acc + (x - 0.5) * x.ln() - x + 0.5 * (2.0 * std::f64::consts::PI).ln()
                + (1.0 / 12.0 - (1.0 / 360.0 - inv / 1260.0) * inv) / x
        }
        lgamma(a) + lgamma(b) - lgamma(a + b)
    };
    let sum_window = |tip_coord: i32, lo_bp: i32, hi_bp: i32, tip_idx: usize, forward: bool| -> (f64, f64) {
        let (mut s, mut cnt) = (0.0, 0.0);
        if forward {
            for j in tip_idx..n {
                let d = r.coords[j] - tip_coord;
                if d > hi_bp {
                    break;
                }
                if d >= lo_bp {
                    s += second[j].clamp(0.0, 1.0);
                    cnt += 1.0;
                }
            }
        } else {
            for j in (0..=tip_idx).rev() {
                let d = tip_coord - r.coords[j];
                if d > hi_bp {
                    break;
                }
                if d >= lo_bp {
                    s += second[j].clamp(0.0, 1.0);
                    cnt += 1.0;
                }
            }
        }
        (s, cnt)
    };

    for (forks, is_right) in [(right, true), (left, false)] {
        for s in forks.iter_mut() {
            if s.partners > 0 {
                s.score = -1.0;
                continue;
            }
            let tip_idx = (if is_right { s.ri } else { s.li }).clamp(0, n as i32 - 1) as usize;
            let tip_c = r.coords[tip_idx];
            let dist_ahead = if is_right { r.ref_end - tip_c } else { tip_c - r.ref_start };
            let dist_behind = if is_right { tip_c - r.ref_start } else { r.ref_end - tip_c };
            if dist_ahead < min_end_bp || dist_behind < min_end_bp {
                s.score = -3.0;
                continue;
            }
            let (s_in, n_in) = sum_window(tip_c, 0, window_bp, tip_idx, !is_right);
            let (s_out, n_out) = sum_window(tip_c, 1, window_bp, tip_idx, is_right);
            if n_in < 15.0 || n_out < 15.0 {
                s.score = -3.0;
                continue;
            }
            let p_in = s_in / n_in;
            let p_out = s_out / n_out;
            if p_in < 0.15 || p_in <= p_out {
                s.score = -2.0;
                continue;
            }
            // Effective independent calls (adjusting for ~4-call autocorrelation)
            let eff = 0.25;
            let (k1, m1) = (s_in * eff, n_in * eff);
            let (k2, m2) = (s_out * eff, n_out * eff);
            // Log Bayes factor: M1 (independent Beta(1,1) rates) vs M0 (shared Beta(1,1) rate)
            let l_m1 = lbeta(1.0 + k1, 1.0 + m1 - k1) + lbeta(1.0 + k2, 1.0 + m2 - k2);
            let l_m0 = lbeta(1.0 + k1 + k2, 1.0 + (m1 + m2) - (k1 + k2));
            let log_bf = (l_m1 - l_m0).max(0.0);
            // Map log_bf smoothly into (0, 1] matching DNAscent's stall score scale
            s.score = 1.0 - (-log_bf / 6.0).exp();
        }
    }
}

/// Per-read outputs: main, terminations, origins, left forks, right forks, left/right signatures, BrdU, EdU.
fn process(r: DetRead, a: &Args, km: &KMeans) -> [String; 9] {
    let n = r.coords.len();
    let (mut brdu_seg, mut edu_seg, hsmm_forks) = if a.hsmm {
        let (b, e, l, ri) = hsmm_segment(&r, &a.order, km, a.human_readable);
        (b, e, Some((l, ri)))
    } else {
        let (pe, pb) = (prefix(&r.edu), prefix(&r.brdu));
        let sorted = r.coords.windows(2).all(|w| w[0] <= w[1]);
        let edu_v = Calls { pos: &r.coords, pc: &pe, pa: &pb, sorted };
        let brdu_v = Calls { pos: &r.coords, pc: &pb, pa: &pe, sorted };

        let at_least = |x: f64| if 0.1 < x { x } else { 0.1 };
        let edu_lab = dbscan(&edu_v, 500, at_least(km.edu_lb));
        let brdu_lab = dbscan(&brdu_v, 500, at_least(km.brdu_lb));
        let (mut el, mut bl, mut tl) = (vec![0u8; n], vec![0u8; n], vec![0u8; n]);
        for i in 0..n {
            match (edu_lab[i], brdu_lab[i]) {
                (true, false) => el[i] = 1,
                (false, true) => bl[i] = 1,
                (false, false) => tl[i] = 1,
                _ => {}
            }
        }
        let edu_raw = segments(&r.coords, &el, &bl, &tl, &edu_v);
        let brdu_raw = segments(&r.coords, &bl, &el, &tl, &brdu_v);
        (stitch(&brdu_raw, &edu_raw), stitch(&edu_raw, &brdu_raw), None)
    };

    let mut o: [String; 9] = Default::default();
    let mut to_forks = false;
    if a.mark_origins || a.mark_terms || a.mark_forks {
        let (left, right) = if let Some((mut l, mut ri)) = hsmm_forks {
            call_stalls_hsmm(&r, &a.order, &mut l, &mut ri);
            (l, ri)
        } else {
            let (a1, a2) = if a.order == "EdU,BrdU" { (&mut edu_seg, &mut brdu_seg) } else { (&mut brdu_seg, &mut edu_seg) };
            let (mut left, mut right) = call_forks(&r, a1, a2, a.human_readable);
            call_stalls(&r, &a.order, &mut left, &mut right);
            (left, right)
        };
        for (forks, k) in [(&left, 3), (&right, 4)] {
            for f in forks {
                o[k] += &format!("{} {} {}\n", r.bed(f.lc, f.rc), f.qspan, fmt_f(f.score));
            }
        }
        if a.make_signatures {
            for (forks, k) in [(&left, 5), (&right, 6)] {
                for f in forks {
                    o[k] += &r.bed(f.lc, f.rc);
                    o[k].push(' ');
                    for x in f.sig {
                        o[k] += &fmt_f(x);
                        o[k].push(' ');
                    }
                    o[k] += &fmt_f(f.score);
                    o[k].push('\n');
                }
            }
        }
        if a.mark_origins {
            o[2] = call_ori_term(&r, &left, &right, false);
        }
        if a.mark_terms {
            o[1] = call_ori_term(&r, &left, &right, true);
        }
        to_forks = true;
    }
    if a.mark_analogues {
        for (segs, k) in [(&brdu_seg, 7), (&edu_seg, 8)] {
            for s in segs.iter().filter(|s| !(to_forks && s.partners == 0)) {
                o[k] += &r.bed(s.lc, s.rc);
                o[k].push('\n');
            }
        }
    }

    let (mut eo, mut bo) = (vec![0u8; n], vec![0u8; n]);
    let mut write = false;
    for (segs, out) in [(&edu_seg, &mut eo), (&brdu_seg, &mut bo)] {
        for s in segs.iter().filter(|s| s.partners != 0) {
            out[s.li as usize..=s.ri as usize].fill(1);
            write = true;
        }
    }
    if write {
        use std::fmt::Write as _;
        let m = &mut o[0];
        let _ = writeln!(m, ">{} {} {} {} {}", r.id, r.chrom, r.ref_start, r.ref_end, r.strand);
        for i in 0..n {
            let _ = writeln!(m, "{}\t{}\t{}", r.coords[i], eo[i], bo[i]);
        }
    }
    o
}

const BED_NAMES: [&str; 8] = [
    "terminations_DNAscent_forkSense.bed",
    "origins_DNAscent_forkSense.bed",
    "leftForks_DNAscent_forkSense.bed",
    "rightForks_DNAscent_forkSense.bed",
    "leftForks_DNAscent_forkSense_stressSignatures.bed",
    "rightForks_DNAscent_forkSense_stressSignatures.bed",
    "BrdU_DNAscent_forkSense.bed",
    "EdU_DNAscent_forkSense.bed",
];

/// fs_fileManager: output files in the order the C++ opens them, indexed like process()'s outputs.
fn open_outputs(a: &Args, km: &KMeans) -> Vec<Option<BufWriter<File>>> {
    let time = crate::common::local_time("%d/%m/%Y %H:%M:%S");
    let mut files: Vec<Option<BufWriter<File>>> = (0..9).map(|_| None).collect();
    let mut main = BufWriter::with_capacity(1 << 20, File::create(&a.output).unwrap_or_else(|_| io_fail(&a.output)));
    let _ = write!(
        main,
        "#DetectFile {}\n#Threads {}\n#Compute CPU\n#SystemStartTime {}\n#Software {}\n#Version {}\n#Commit {}\n#EstimatedRegionBrdU {}\n#EstimatedRegionEdU {}\n",
        a.detect,
        a.threads,
        time,
        exe_path(),
        VERSION,
        git_commit(),
        fmt_f(km.brdu),
        fmt_f(km.edu)
    );
    files[0] = Some(main);
    let bed_header = format!(
        "#DetectFile {}\n#ForkSenseFile {}\n#AnalogueOrder {}\n#Threads {}\n#Compute CPU\n#SystemStartTime {}\n#Software {}\n#Version {}\n#Commit {}\n",
        a.detect,
        a.output,
        a.order,
        a.threads,
        time,
        exe_path(),
        VERSION,
        git_commit()
    );
    let wanted = [a.mark_terms, a.mark_origins, a.mark_forks, a.mark_forks, a.make_signatures, a.make_signatures, a.mark_analogues, a.mark_analogues];
    for k in 0..8 {
        if wanted[k] {
            let mut f = BufWriter::new(File::create(BED_NAMES[k]).unwrap_or_else(|_| io_fail(BED_NAMES[k])));
            let _ = f.write_all(bed_header.as_bytes());
            files[k + 1] = Some(f);
        }
    }
    files
}

fn line_str(buf: &[u8]) -> &str {
    let b = buf.strip_suffix(b"\n").unwrap_or(buf);
    std::str::from_utf8(b).unwrap_or_else(|_| throw("DetectParsing", "Parsing error on DNAscent detect output."))
}

/// A detect row: position, EdU and BrdU (std::stof, widened to double).
fn parse_row(line: &str) -> (i32, f64, f64) {
    let (mut pos, mut e, mut b) = (-1, 0.0, 0.0);
    for (c, col) in getline_split(line, '\t').into_iter().enumerate().take(3) {
        match c {
            0 => pos = stoi(col) as i32,
            1 => e = stof(col) as f64,
            _ => b = stof(col) as f64,
        }
    }
    (pos, e, b)
}

/// callFractions_HR: returns the read count.
fn call_fractions_hr(path: &str, bf: &mut Vec<f64>, ef: &mut Vec<f64>) -> u32 {
    let mut rd = BufReader::with_capacity(1 << 20, File::open(path).unwrap_or_else(|_| io_fail(path)));
    let (mut reads, mut b, mut e, mut att, mut start) = (0u32, 0, 0, 0, -1);
    let mut buf = Vec::new();
    loop {
        buf.clear();
        if rd.read_until(b'\n', &mut buf).unwrap_or(0) == 0 {
            return reads;
        }
        let line = line_str(&buf);
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('>') {
            reads += 1;
            (b, e, att, start) = (0, 0, 0, -1);
            continue;
        }
        let (pos, ev, bv) = parse_row(line);
        if bv > 0.5 {
            b += 1;
        } else if ev > 0.5 {
            e += 1;
        }
        att += 1;
        if pos == -1 {
            continue;
        }
        if start == -1 {
            start = pos;
        }
        if pos - start > 2000 && att >= 200 {
            bf.push(b as f64 / att as f64);
            ef.push(e as f64 / att as f64);
            (b, e, att, start) = (0, 0, 0, -1);
        }
    }
}

#[derive(Default)]
struct HrHeader {
    id: String,
    chrom: String,
    lo: i32,
    hi: i32,
    strand: String,
}

/// The read accumulated so far, if it has more than 2000 positions.
fn hr_take(h: &HrHeader, coords: &mut Vec<i32>, brdu: &mut Vec<f64>, edu: &mut Vec<f64>) -> Option<DetRead> {
    (coords.len() > 2000).then(|| DetRead {
        id: h.id[1..].to_string(),
        chrom: h.chrom.clone(),
        ref_start: h.lo,
        ref_end: h.hi,
        strand: h.strand.clone(),
        is_reverse: h.strand == "rev",
        coords: std::mem::take(coords),
        brdu: std::mem::take(brdu),
        edu: std::mem::take(edu),
        ref_to_query: DenseMap::default(),
    })
}

/// iterateOnHumanReadable's reader: reads in file order, progress shown at each header line.
fn hr_reads(path: &str, total: u32) -> impl Iterator<Item = DetRead> + Send {
    let pb = ProgressBar::new(total, true);
    let mut rd = BufReader::with_capacity(1 << 20, File::open(path).unwrap_or_else(|_| io_fail(path)));
    let mut buf = Vec::new();
    let mut h = HrHeader::default();
    let (mut coords, mut brdu, mut edu) = (Vec::new(), Vec::new(), Vec::new());
    let (mut progress, mut done) = (0u32, false);
    std::iter::from_fn(move || {
        while !done {
            buf.clear();
            if rd.read_until(b'\n', &mut buf).unwrap_or(0) == 0 {
                done = true;
                return hr_take(&h, &mut coords, &mut brdu, &mut edu);
            }
            let line = line_str(&buf);
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if line.starts_with('>') {
                progress += 1;
                pb.display(progress, 0);
                let prev = hr_take(&h, &mut coords, &mut brdu, &mut edu);
                for (c, col) in getline_split(line, ' ').into_iter().enumerate() {
                    match c {
                        0 => h.id = col.to_string(),
                        1 => h.chrom = col.to_string(),
                        2 => h.lo = stoi(col) as i32,
                        3 => h.hi = stoi(col) as i32,
                        4 => h.strand = col.to_string(),
                        _ => throw("DetectParsing", "Parsing error on DNAscent detect output."),
                    }
                }
                coords.clear();
                brdu.clear();
                edu.clear();
                if prev.is_some() {
                    return prev;
                }
                continue;
            }
            let (pos, e, b) = parse_row(line);
            coords.push(pos);
            brdu.push(b);
            edu.push(e);
        }
        None
    })
}

fn bam_records(path: &str, threads: usize) -> (impl Iterator<Item = Record> + Send, Vec<String>) {
    let mut reader = BamReader::open(path, threads.min(4)).unwrap_or_else(|_| io_fail(path));
    let names = reader.target_names();
    let it = std::iter::from_fn(move || {
        let mut rec = Record::default();
        match reader.read_record(&mut rec) {
            Ok(true) => Some(rec),
            _ => None,
        }
    });
    (it, names)
}

pub fn main(argv: &[String]) -> i32 {
    let a = parse_args(argv);
    let threads = a.threads.max(1) as usize;

    let (mut bf, mut ef) = (Vec::new(), Vec::new());
    let read_count = if a.human_readable {
        call_fractions_hr(&a.detect, &mut bf, &mut ef)
    } else {
        let (recs, names) = bam_records(&a.detect, threads);
        let batch = 20 * threads;
        let mut out = BufWriter::new(std::io::stdout());
        let mut seen = 0usize;
        // the C++ prints, after every record, the number of reads in its completed buffers
        let recs = recs.inspect(move |_| {
            seen += 1;
            let _ = write!(out, "\rProcessed {} reads...", seen / batch * batch);
        });
        let mut n = 0u32;
        run_ordered(threads, recs, |rec| DetRead::from_bam(&rec, &names).call_fractions(), |(b, e)| {
            n += 1;
            bf.extend(b);
            ef.extend(e);
        });
        println!();
        n
    };
    if bf.len() < 10 || ef.len() < 10 {
        throw("ForkSenseData", "Not enough data was passed to forkSense to reliably segment analogue regions. Data passed in bam or detect format and should include at least several hundred reads.");
    }
    let km = estimate_incorporation(&bf, &ef);
    let mut files = open_outputs(&a, &km);
    let sink = |o: [String; 9]| {
        for (f, s) in files.iter_mut().zip(&o) {
            if let Some(f) = f {
                let _ = f.write_all(s.as_bytes());
            }
        }
    };
    if a.human_readable {
        run_ordered(threads, hr_reads(&a.detect, read_count), |r| process(r, &a, &km), sink);
    } else {
        print!("Opening bam file... ");
        let _ = std::io::stdout().flush();
        let (recs, names) = bam_records(&a.detect, threads);
        let pb = ProgressBar::new(read_count, true);
        let mut progress = 0u32;
        let recs = recs.inspect(move |_| {
            progress += 1;
            pb.display(progress, 0);
        });
        run_ordered(threads, recs, |rec| process(DetRead::from_bam(&rec, &names), &a, &km), sink);
    }
    for f in files.iter_mut().flatten() {
        if f.flush().is_err() {
            crate::common::fail("forkSense: write failed");
        }
    }
    println!();
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g_format() {
        assert_eq!(fmt_g(0.123456789), "0.123457");
        assert_eq!(fmt_g(0.5), "0.5");
        assert_eq!(fmt_g(1e-5), "1e-05");
        assert_eq!(fmt_g(0.000123456), "0.000123456");
        assert_eq!(fmt_g(1234567.0), "1.23457e+06");
    }

    #[test]
    fn range_sorted_matches_brute() {
        let pos: Vec<i32> = (0..300).map(|i| i * 7 / 3).collect();
        let c: Vec<f64> = (0..300).map(|i| ((i * 37) % 10) as f64 / 10.0).collect();
        let al: Vec<f64> = (0..300).map(|i| ((i * 13) % 10) as f64 / 10.0).collect();
        let (pc, pa) = (prefix(&c), prefix(&al));
        let s = Calls { pos: &pos, pc: &pc, pa: &pa, sorted: true };
        let u = Calls { pos: &pos, pc: &pc, pa: &pa, sorted: false };
        for (lo, hi, a, b) in [(0, 300, 10, 50), (20, 120, 0, 1000), (5, 6, 11, 11), (100, 200, 300, 400)] {
            assert_eq!(s.range(lo, hi, a, b), u.range(lo, hi, a, b));
        }
    }

    #[test]
    fn dbscan_sorted_matches_unsorted() {
        let pos: Vec<i32> = (0..1200).map(|i| i * 4 + (i % 3)).collect();
        let c: Vec<f64> = (0..1200).map(|i| if (200..600).contains(&i) { 0.8 } else { 0.1 }).collect();
        let al: Vec<f64> = (0..1200).map(|i| if (700..1000).contains(&i) { 0.8 } else { 0.05 }).collect();
        let (pc, pa) = (prefix(&c), prefix(&al));
        let s = Calls { pos: &pos, pc: &pc, pa: &pa, sorted: true };
        let u = Calls { pos: &pos, pc: &pc, pa: &pa, sorted: false };
        assert_eq!(dbscan(&s, 500, 0.25), dbscan(&u, 500, 0.25));
    }

    #[test]
    fn hsmm_calls_origin_forks_and_near_end_stall() {
        // 30 kb synthetic read (1 call every 4 bp = 7500 T calls):
        //   [0, 5000): U
        //   [5000, 9000): BrdU (P2L)
        //   [9000, 15000): EdU (P1L + P1R bidirectional origin at 12000)
        //   [15000, 19000): BrdU (P2R)
        //   [19000, 23000): U
        //   [23000, 26000): EdU (P1R)
        //   [26000, 29100): BrdU (P2R stalling 900 bp before read end 30000!)
        //   [29100, 30000): U
        let mut coords = Vec::new();
        let mut edu = Vec::new();
        let mut brdu = Vec::new();
        for k in 0..7500 {
            let p = k * 4;
            coords.push(p);
            let (e, b) = if (5000..9000).contains(&p) || (15000..19000).contains(&p) || (26000..29100).contains(&p) {
                (0.02, 0.45)
            } else if (9000..15000).contains(&p) || (23000..26000).contains(&p) {
                (0.45, 0.02)
            } else {
                (0.02, 0.02)
            };
            edu.push(e);
            brdu.push(b);
        }
        let read = DetRead {
            id: "syn1".into(),
            chrom: "chr1".into(),
            ref_start: 0,
            ref_end: 30000,
            strand: "fwd".into(),
            is_reverse: false,
            coords,
            brdu,
            edu,
            ref_to_query: DenseMap::default(),
        };
        let km = KMeans { brdu: 0.45, brdu_lb: 0.25, edu: 0.45, edu_lb: 0.25 };
        let (_, _, mut left, mut right) = hsmm_segment(&read, "EdU,BrdU", &km, true);
        assert_eq!(left.len(), 1, "expected 1 left fork, got {}", left.len());
        assert_eq!(right.len(), 2, "expected 2 right forks, got {}", right.len());
        let origins = call_ori_term(&read, &left, &right, false);
        assert_eq!(origins.lines().count(), 1, "expected 1 bidirectional origin");
        call_stalls_hsmm(&read, "EdU,BrdU", &mut left, &mut right);
        assert!(right[1].score > 0.8, "expected strong stall Bayes factor near read end, got {}", right[1].score);
    }
}
