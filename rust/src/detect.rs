//! `DNAscent detect`: BrdU and EdU calling per read via v4 CNN, v5 distilled T-only student, or HMM.
//! Supports direct POD5 directory input (`-p/--pod5`, no `index.dnascent` needed), POD5-order bucketing
//! (`--reorder-by-pod5`), Dorado move-table fast alignment (`--use-moves`), stdin streaming (`-b -`),
//! lightweight read manifests (`--manifest`), and single-pass `detect + forkSense` streaming.

use crate::alignment::{eventalign, Gauss};
use crate::cnn::{Net, StudentV5, RAWDEPTH};
use crate::common::{fmt_f, get_ext, reverse_complement, stoi, strip_extension, throw, VERSION};
use crate::data_io::{config, exe_path, git_commit, import_reference_pfasta, kmer2index, parse_index};
use crate::events::{align_from_moves, normalise_events};
use crate::hts::{aux_str, mapq, ref_span, seq_len, BamReader, BamWriter, Record};
use crate::pod5::CompactPod5Index;
use crate::probability::{eln, ln_prod, ln_sum};
use crate::reads::{PoreParameters, Read, ReadSource};
use std::collections::HashMap;
use std::io::Write;

const HELP: &str = "detect: DNAscent executable that detects BrdU and EdU in Oxford Nanopore reads.
To run DNAscent detect, do:
   DNAscent detect -b /path/to/alignment.bam -r /path/to/reference.fasta -p /path/to/pod5/ -o /path/to/output.bam --GPU 0 -t $(nproc)
Required arguments are:
  -b,--bam                  path to alignment BAM/SAM file (or `-` for stdin),
  -r,--reference            path to genome reference in fasta format,
  -p,--pod5                 path to POD5 directory (replaces -i/--index; scans POD5 headers in parallel),
  -i,--index                (optional if -p given) path to legacy DNAscent index,
  -o,--output               path to output file with extension `detect` or `bam`.
Optional arguments are:
  -t,--threads              number of threads (default is 1 thread),
  --GPU                     GPU device ordinal or comma-separated list, e.g. 0,1 (default is CPU),
  -q,--quality              minimum mapping quality (default is 20),
  -l,--length               minimum read length in bp (default is 1000),
  --use-moves               use Dorado `mv` move table + O(N) Huber/MAD scaling when present (faster CPU prep),
  --reorder-by-pod5         group coordinate-sorted BAM reads by POD5 file for sequential I/O,
  --manifest <path>         write lightweight read-span TSV sidecar for fast seeBreaks/meIODy,
  --model <path>            custom model directory or `.safetensors` file (v4 CNN or v5 distilled student),
  --HMM                     use legacy HMM mode.
DNAscent is under active development by the Boemo Group, Department of Pathology, University of Cambridge (https://www.boemogroup.org/).
Please submit bug reports to GitHub Issues (https://github.com/MBoemo/DNAscent/issues).";

struct Args {
    bam: String,
    reference: String,
    output: String,
    index: String,
    pod5_dir: String,
    manifest: String,
    model_path: String,
    human_readable: bool,
    use_hmm: bool,
    use_moves: bool,
    reorder_by_pod5: bool,
    min_q: i32,
    min_l: i32,
    threads: usize,
    gpu: Option<String>,
}

fn parse_args(argv: &[String]) -> Args {
    if argv.len() < 2 {
        println!("Exiting with error.  Insufficient arguments passed to DNAscent detect.\n{HELP}");
        std::process::exit(1);
    }
    if argv[1] == "-h" || argv[1] == "--help" {
        println!("{HELP}");
        std::process::exit(0);
    }
    if argv.len() < 4 {
        println!("Exiting with error.  Insufficient arguments passed to DNAscent detect.");
        std::process::exit(1);
    }
    let mut a = Args {
        bam: String::new(),
        reference: String::new(),
        output: String::new(),
        index: String::new(),
        pod5_dir: String::new(),
        manifest: String::new(),
        model_path: String::new(),
        human_readable: false,
        use_hmm: false,
        use_moves: false,
        reorder_by_pod5: false,
        min_q: 20,
        min_l: 1000,
        threads: 1,
        gpu: None,
    };
    let mut i = 1;
    while i < argv.len() {
        let flag = argv[i].as_str();
        let val = || {
            if i == argv.len() - 1 {
                throw("TrailingFlag", format!("Expected input for flag: {flag}"));
            }
            argv[i + 1].clone()
        };
        match flag {
            "-b" | "--bam" => a.bam = val(),
            "-r" | "--reference" => a.reference = val(),
            "-t" | "--threads" => a.threads = stoi(&val()).max(1) as usize,
            "-q" | "--quality" => {
                a.min_q = stoi(&val()) as i32;
                if a.min_q < 0 {
                    throw("InvalidMappingThreshold", "Mapping quality passed with -q must be an integer >= 0.");
                }
            }
            "-l" | "--length" => {
                a.min_l = stoi(&val()) as i32;
                if a.min_l < 100 {
                    throw("InvalidLengthThreshold", "Minimum read mapping length passed with -l must be an integer >= 100.");
                }
                if a.min_l < 1000 {
                    eprintln!("Warning: DNAscent detect may show inaccuracies or high fail rates on short reads (< 1 kb).");
                }
            }
            "-i" | "--index" => a.index = val(),
            "-p" | "--pod5" => a.pod5_dir = val(),
            "--manifest" => a.manifest = val(),
            "--model" => a.model_path = val(),
            "-o" | "--output" => {
                let s = val();
                match get_ext(&s) {
                    "bam" => a.human_readable = false,
                    "detect" => a.human_readable = true,
                    ext => throw("InvalidExtension", format!("Output extension should be detect or bam. Received: {ext}")),
                }
                a.output = s;
            }
            "--HMM" => {
                a.use_hmm = true;
                i += 1;
                continue;
            }
            "--use-moves" => {
                a.use_moves = true;
                i += 1;
                continue;
            }
            "--reorder-by-pod5" => {
                a.reorder_by_pod5 = true;
                i += 1;
                continue;
            }
            "--GPU" => {
                let s = val();
                let mut seen = std::collections::HashSet::new();
                for d in s.split(',') {
                    if d.is_empty() || !d.bytes().all(|b| b.is_ascii_digit()) || d.parse::<i32>().is_err() || !seen.insert(d) {
                        throw("InvalidDevice", format!("Invalid GPU device ID (expected non-negative int or comma-separated unique ints): {s}"));
                    }
                }
                a.gpu = Some(s);
            }
            _ => throw("InvalidOption", format!("Invalid option passed: {flag}")),
        }
        i += 2;
    }
    if a.index.is_empty() && a.pod5_dir.is_empty() {
        crate::common::fail("Exiting with error. Provide either -p/--pod5 <dir> or -i/--index <index.dnascent>.");
    }
    if a.output == a.index || a.output == a.reference || a.output == a.bam {
        throw("OverwriteFailure", "Output filename would overwrite one of the input files.");
    }
    a.threads = a.threads.max(1);
    if a.gpu.is_some() && a.threads == 1 {
        eprintln!("Warning: --GPU with 1 CPU thread (the default) leaves the GPU mostly idle, because CPU threads prepare the reads it runs on. Set -t to the number of CPUs, for example -t $(nproc).");
    }
    a
}

fn header(a: &Args, compute: &str) -> String {
    let idx_label = if !a.index.is_empty() { &a.index } else { &a.pod5_dir };
    format!(
        "#Alignment {}\n#Genome {}\n#Index {}\n#Threads {}\n#Compute {}\n#Mode CNN\n#MappingQuality {}\n#MappingLength {}\n#SystemStartTime {}\n#Software {}\n#Version {}\n#Commit {}\n",
        a.bam,
        a.reference,
        idx_label,
        a.threads,
        compute,
        a.min_q as u32,
        a.min_l as u32,
        crate::common::local_time("%d/%m/%Y %H:%M:%S"),
        exe_path(),
        VERSION,
        git_commit()
    )
}

pub fn sequence_probability(obs: &[f64], seq: &[u8], window: usize, use_brdu: bool, s: PoreParameters, brdu_start: usize, brdu_end: usize) -> f64 {
    let cfg = config();
    let k = cfg.kmer_len;
    let h = &cfg.hmm;
    let ext_d2d = eln(h.external_d2d);
    let ext_d2m = eln(h.external_d2m);
    let ext_i2m = eln(h.external_i2m);
    let ext_m2d = eln(h.external_m2d);
    let int_m2i = eln(h.internal_m2i);
    let int_i2i = eln(h.internal_i2i);
    let int_m2m = eln(1.0 - (1.0 / s.events_per_base));
    let ext_m2m = eln(1.0 - ext_m2d - int_m2i - int_m2m);
    let q = eln(0.25);
    let half = eln(0.5);

    let n = 2 * window;
    let gauss: Vec<Gauss> = (0..n)
        .map(|i| {
            let kmer = &seq[i..i + k];
            let (mu, sg) = if i > 0 && use_brdu && brdu_start <= i && i <= brdu_end && kmer.contains(&b'T') {
                cfg.analogue_model()[kmer2index(kmer, k)]
            } else {
                cfg.unlabelled_model()[kmer2index(kmer, k)]
            };
            Gauss::new(mu, sg)
        })
        .collect();

    let nan = f64::NAN;
    let (mut i_curr, mut d_curr, mut m_curr) = (vec![nan; n], vec![nan; n], vec![nan; n]);
    let (mut i_prev, mut d_prev, mut m_prev) = (vec![nan; n], vec![nan; n], vec![nan; n]);
    let mut first_i_prev = nan;
    let mut start_prev = 0.0f64;
    let start_curr = nan;
    d_prev[0] = ln_prod(start_prev, q);
    for i in 1..n {
        d_prev[i] = ln_prod(d_prev[i - 1], ext_d2d);
    }
    for &o in obs {
        i_curr.fill(nan);
        m_curr.fill(nan);
        d_curr.fill(nan);
        let x = (o - s.shift) / s.scale;
        let mp = gauss[0].ln_pdf(x);
        let ins = 0.0;
        let mut first_i_curr = nan;

        first_i_curr = ln_sum(first_i_curr, ln_prod(ln_prod(start_prev, q), ins));
        first_i_curr = ln_sum(first_i_curr, ln_prod(ln_prod(first_i_prev, q), ins));

        i_curr[0] = ln_sum(i_curr[0], ln_prod(ln_prod(i_prev[0], int_i2i), ins));
        i_curr[0] = ln_sum(i_curr[0], ln_prod(ln_prod(m_prev[0], int_m2i), ins));

        m_curr[0] = ln_sum(m_curr[0], ln_prod(ln_prod(first_i_prev, half), mp));
        m_curr[0] = ln_sum(m_curr[0], ln_prod(ln_prod(m_prev[0], int_m2m), mp));
        m_curr[0] = ln_sum(m_curr[0], ln_prod(ln_prod(start_prev, half), mp));

        d_curr[0] = ln_sum(d_curr[0], ln_prod(nan, q));
        d_curr[0] = ln_sum(d_curr[0], ln_prod(first_i_curr, q));

        for i in 1..n {
            let mp = gauss[i].ln_pdf(x);
            i_curr[i] = ln_sum(i_curr[i], ln_prod(ln_prod(i_prev[i], int_i2i), ins));
            i_curr[i] = ln_sum(i_curr[i], ln_prod(ln_prod(m_prev[i], int_m2i), ins));
            m_curr[i] = ln_sum(m_curr[i], ln_prod(ln_prod(i_prev[i - 1], ext_i2m), mp));
            m_curr[i] = ln_sum(m_curr[i], ln_prod(ln_prod(m_prev[i - 1], ext_m2m), mp));
            m_curr[i] = ln_sum(m_curr[i], ln_prod(ln_prod(m_prev[i], int_m2m), mp));
            m_curr[i] = ln_sum(m_curr[i], ln_prod(ln_prod(d_prev[i - 1], ext_d2m), mp));
        }
        for i in 1..n {
            d_curr[i] = ln_sum(d_curr[i], ln_prod(m_curr[i - 1], ext_m2d));
            d_curr[i] = ln_sum(d_curr[i], ln_prod(d_curr[i - 1], ext_d2d));
        }
        i_prev.copy_from_slice(&i_curr);
        m_prev.copy_from_slice(&m_curr);
        d_prev.copy_from_slice(&d_curr);
        first_i_prev = first_i_curr;
        start_prev = start_curr;
    }
    let mut f = nan;
    f = ln_sum(f, ln_prod(d_curr[n - 1], eln(1.0)));
    f = ln_sum(f, ln_prod(m_curr[n - 1], ln_sum(ext_m2m, ext_m2d)));
    f = ln_sum(f, ln_prod(i_curr[n - 1], ext_i2m));
    f
}

pub fn get_pois(seq: &[u8], window: usize) -> Vec<usize> {
    let end = seq.len().saturating_sub(2 * window);
    (2 * window..end).filter(|&i| seq[i] == b'T').collect()
}

pub fn ll_across_read(r: &mut Read, window: usize) {
    let k = config().kmer_len;
    let refseq = std::mem::take(&mut r.reference_seq);
    let mut pois = get_pois(&refseq, window);
    let mut read_head: usize;
    let strand;
    if r.is_reverse {
        strand = "rev";
        read_head = r.event_alignment.len().wrapping_sub(1);
        pois.reverse();
    } else {
        strand = "fwd";
        read_head = 0;
    }
    let mut out = format!(">{} {} {} {} {}\n", r.read_id, r.reference_mapped_to, r.ref_start, r.ref_end, strand);
    for &pos in &pois {
        let pos_q = r.ref_to_query.at(pos) as usize;
        let snip = &refseq[pos - window..(pos - window + 2 * window + k).min(refseq.len())];
        if !snip.iter().all(|&b| matches!(b, b'A' | b'T' | b'G' | b'C')) {
            continue;
        }
        let lo = r.ref_to_query.get_or_insert_default(pos - window);
        let hi = r.ref_to_query.get_or_insert_default(pos + window);
        let mut ev: Vec<f64> = Vec::new();
        let mut first = true;
        if r.is_reverse {
            let mut j = read_head as i64;
            while j >= 0 {
                let (e, q) = r.event_alignment[j as usize];
                if lo <= q && q < hi {
                    if first {
                        read_head = j as usize;
                        first = false;
                    }
                    let m = r.events[e as usize].mean;
                    if m > 0.0 && m < 250.0 {
                        ev.push(m);
                    }
                }
                if q < lo {
                    ev.reverse();
                    break;
                }
                j -= 1;
            }
        } else {
            let mut j = read_head;
            while j < r.event_alignment.len() {
                let (e, q) = r.event_alignment[j];
                if lo <= q && q < hi {
                    if first {
                        read_head = j;
                        first = false;
                    }
                    let m = r.events[e as usize].mean;
                    if m > 0.0 && m < 250.0 {
                        ev.push(m);
                    }
                }
                if q >= hi {
                    break;
                }
                j += 1;
            }
        }
        if ev.len() < 2 * window - k || pos_q < k / 2 {
            continue;
        }
        let mut kmer_query = r.basecall[pos_q - k / 2..(pos_q - k / 2 + k).min(r.basecall.len())].to_vec();
        let mut kmer_ref = refseq[pos - k / 2..pos - k / 2 + k].to_vec();
        let global: i32 = if r.is_reverse {
            kmer_query = reverse_complement(std::str::from_utf8(&kmer_query).unwrap()).into_bytes();
            kmer_ref = reverse_complement(std::str::from_utf8(&kmer_ref).unwrap()).into_bytes();
            r.ref_end - pos as i32 - 1
        } else {
            r.ref_start + pos as i32
        };
        let bs = window - k / 2;
        let be = window + k / 2;
        let la = sequence_probability(&ev, snip, window, true, r.scalings, bs, be);
        let lt = sequence_probability(&ev, snip, window, false, r.scalings, 0, 0);
        let llr = la - lt;
        out.push_str(&format!(
            "{}\t{}\t{}\t{}\n",
            global,
            fmt_f(llr),
            std::str::from_utf8(&kmer_ref).unwrap(),
            std::str::from_utf8(&kmer_query).unwrap()
        ));
        r.ref_coord_to_calls.insert(global as u32, (llr, 0.0));
    }
    r.reference_seq = refseq;
    r.hr_detect_out = out;
}

/// Fast 6-decimal formatting for probabilities in `[0.0, 1.0]` without invoking general Dragonbox/Grisu.
#[inline(always)]
fn push_prob6(out: &mut String, p: f64) {
    if p >= 0.0 && p <= 1.0 {
        let mut n = (p * 1_000_000.0).round_ties_even() as u32;
        if n > 1_000_000 {
            n = 1_000_000;
        }
        let int_part = (n / 1_000_000) as u8;
        let frac = n % 1_000_000;
        let mut buf = [b'0'; 8];
        buf[0] = b'0' + int_part;
        buf[1] = b'.';
        let hi = frac / 1000;
        let lo = frac % 1000;
        buf[2] = b'0' + (hi / 100) as u8;
        buf[3] = b'0' + ((hi / 10) % 10) as u8;
        buf[4] = b'0' + (hi % 10) as u8;
        buf[5] = b'0' + (lo / 100) as u8;
        buf[6] = b'0' + ((lo / 10) % 10) as u8;
        buf[7] = b'0' + (lo % 10) as u8;
        out.push_str(unsafe { std::str::from_utf8_unchecked(&buf) });
    } else {
        use std::fmt::Write as _;
        let _ = write!(out, "{p:.6}");
    }
}

#[inline(always)]
fn push_u32(out: &mut String, mut v: u32) {
    let mut buf = [0u8; 10];
    let mut i = 10;
    loop {
        i -= 1;
        buf[i] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    out.push_str(unsafe { std::str::from_utf8_unchecked(&buf[i..]) });
}

fn emit_detect_line(out_str: &mut String, coord: u32, edu: f64, brdu: f64, kmer: &[u8; 9], is_rev: bool) {
    let mut rev = [0u8; 9];
    let km_bytes: &[u8] = if is_rev {
        for i in 0..9 {
            rev[i] = match kmer[8 - i] {
                b'A' => b'T',
                b'T' => b'A',
                b'G' => b'C',
                b'C' => b'G',
                b'a' => b't',
                b't' => b'a',
                b'g' => b'c',
                b'c' => b'g',
                b => b,
            };
        }
        &rev
    } else {
        kmer
    };
    push_u32(out_str, coord);
    out_str.push('\t');
    push_prob6(out_str, edu);
    out_str.push('\t');
    push_prob6(out_str, brdu);
    out_str.push('\t');
    out_str.push_str(std::str::from_utf8(km_bytes).unwrap());
    out_str.push('\n');
}

/// Computes compact 6-dim signal summary `(mean, std, q25, q50, q75, log_dx)` for the v5 T-only student.
fn extract_v5_features(r: &Read) -> (Vec<u32>, Vec<u32>, Vec<f32>, Vec<(u32, u32, u32, [u8; 9])>) {
    let mut t_core = Vec::new();
    let mut t_res = Vec::new();
    let mut t_stats = Vec::new();
    let mut t_info = Vec::new();
    let mut prev_coord: Option<u32> = None;
    let mut vals = [0.0f32; RAWDEPTH];
    for ap in r.positions() {
        if ap.kmer[4] != b'T' {
            continue;
        }
        let mut cnt = 0usize;
        for &v in ap.signal {
            if v != 0.0 {
                vals[cnt] = v;
                cnt += 1;
            }
        }
        let (mean, std, q25, q50, q75) = if cnt == 0 {
            (0.0, 0.0, 0.0, 0.0, 0.0)
        } else {
            let s = &mut vals[..cnt];
            let m = s.iter().sum::<f32>() / cnt as f32;
            let var = s.iter().map(|&v| (v - m) * (v - m)).sum::<f32>() / cnt as f32;
            s.sort_unstable_by(|a, b| a.total_cmp(b));
            (m, var.sqrt(), s[cnt / 4], s[cnt / 2], s[(3 * cnt) / 4])
        };
        let dx = prev_coord.map(|p| ap.coord.abs_diff(p) as f32).unwrap_or(4.0);
        prev_coord = Some(ap.coord);
        t_core.push(ap.core_index());
        t_res.push(ap.residual_index());
        t_stats.extend_from_slice(&[mean, std, q25, q50, q75, (dx + 1.0).ln()]);
        t_info.push((ap.coord, ap.ref_idx, ap.query_idx, ap.kmer));
    }
    (t_core, t_res, t_stats, t_info)
}

fn finish_v5_output(r: &mut Read, t_info: &[(u32, u32, u32, [u8; 9])], out: &[f32], human_readable: bool, record_ref_calls: bool) {
    if human_readable {
        use std::fmt::Write as _;
        r.hr_detect_out.reserve(t_info.len() * 34 + 96);
        let _ = writeln!(r.hr_detect_out, ">{} {} {} {} {}", r.read_id, r.reference_mapped_to, r.ref_start, r.ref_end, r.strand);
        if r.is_reverse {
            for p in (0..t_info.len()).rev() {
                let (coord, _, _, kmer) = t_info[p];
                let (edu, brdu) = (out[3 * p + 2] as f64, out[3 * p + 1] as f64);
                if record_ref_calls {
                    r.ref_coord_to_calls.insert(coord, (edu, brdu));
                }
                emit_detect_line(&mut r.hr_detect_out, coord, edu, brdu, &kmer, true);
            }
        } else {
            for (p, &(coord, _, _, kmer)) in t_info.iter().enumerate() {
                let (edu, brdu) = (out[3 * p + 2] as f64, out[3 * p + 1] as f64);
                if record_ref_calls {
                    r.ref_coord_to_calls.insert(coord, (edu, brdu));
                }
                emit_detect_line(&mut r.hr_detect_out, coord, edu, brdu, &kmer, false);
            }
        }
    } else {
        let mut mod_calls = Vec::with_capacity(t_info.len());
        for (p, &(coord, ref_idx, query_idx, _)) in t_info.iter().enumerate() {
            let (edu, brdu) = (out[3 * p + 2] as f64, out[3 * p + 1] as f64);
            if record_ref_calls {
                r.ref_coord_to_calls.insert(coord, (edu, brdu));
            } else if !r.ref_to_del.at(ref_idx as usize) {
                mod_calls.push((query_idx, edu, brdu));
            }
        }
        if !record_ref_calls {
            r.write_mod_bam_calls(&mut mod_calls);
        }
    }
}

fn run_v5_student(r: &mut Read, student: &StudentV5, human_readable: bool, record_ref_calls: bool) {
    let (t_core, t_res, t_stats, t_info) = extract_v5_features(r);
    let out = student.predict_t(&t_core, &t_res, &t_stats);
    finish_v5_output(r, &t_info, &out, human_readable, record_ref_calls);
}

pub fn run_cnn(r: &mut Read, model: &Net, human_readable: bool, record_ref_calls: bool) {
    match model {
        Net::V5(student) => {
            run_v5_student(r, student, human_readable, record_ref_calls);
            return;
        }
        Net::V5Gpu(pool) => {
            let (t_core, t_res, t_stats, t_info) = extract_v5_features(r);
            let out = pool.predict_t(t_core, t_res, t_stats);
            finish_v5_output(r, &t_info, &out, human_readable, record_ref_calls);
            return;
        }
        _ => {}
    }
    let n = r.ref_coord_to_ap.len();
    if n == 0 {
        crate::common::fail("DNAscent: detect.cpp: runCNN: Assertion `sizeSequence > 0' failed.");
    }
    let mut core = Vec::with_capacity(n);
    let mut res = Vec::with_capacity(n);
    let mut sig = Vec::with_capacity(n * RAWDEPTH);
    let mut info = Vec::with_capacity(n);
    for ap in r.positions() {
        core.push(ap.core_index());
        res.push(ap.residual_index());
        sig.extend_from_slice(ap.signal);
        info.push((ap.coord, ap.ref_idx, ap.query_idx, ap.kmer));
    }
    let out = model.predict_owned(core, res, sig);
    if human_readable {
        use std::fmt::Write as _;
        r.hr_detect_out.reserve(n * 10 + 96);
        let _ = writeln!(r.hr_detect_out, ">{} {} {} {} {}", r.read_id, r.reference_mapped_to, r.ref_start, r.ref_end, r.strand);
        if r.is_reverse {
            for p in (0..info.len()).rev() {
                let (coord, _, _, kmer) = info[p];
                if kmer[4] != b'T' {
                    continue;
                }
                let edu = out[3 * p + 2] as f64;
                let brdu = out[3 * p + 1] as f64;
                if record_ref_calls {
                    r.ref_coord_to_calls.insert(coord, (edu, brdu));
                }
                emit_detect_line(&mut r.hr_detect_out, coord, edu, brdu, &kmer, true);
            }
        } else {
            for (p, &(coord, _, _, kmer)) in info.iter().enumerate() {
                if kmer[4] != b'T' {
                    continue;
                }
                let edu = out[3 * p + 2] as f64;
                let brdu = out[3 * p + 1] as f64;
                if record_ref_calls {
                    r.ref_coord_to_calls.insert(coord, (edu, brdu));
                }
                emit_detect_line(&mut r.hr_detect_out, coord, edu, brdu, &kmer, false);
            }
        }
    } else {
        let mut mod_calls = Vec::with_capacity(n / 4 + 16);
        for (p, &(coord, ref_idx, query_idx, kmer)) in info.iter().enumerate() {
            if kmer[4] != b'T' {
                continue;
            }
            let edu = out[3 * p + 2] as f64;
            let brdu = out[3 * p + 1] as f64;
            if record_ref_calls {
                r.ref_coord_to_calls.insert(coord, (edu, brdu));
            } else if !r.ref_to_del.at(ref_idx as usize) {
                mod_calls.push((query_idx, edu, brdu));
            }
        }
        if !record_ref_calls {
            r.write_mod_bam_calls(&mut mod_calls);
        }
    }
}

pub fn load_signal(r: &mut Read) {
    match get_ext(&r.filename) {
        "pod5" => crate::pod5::get_signal(r),
        "fast5" => crate::common::fail(format!(
            "FAST5 input was removed in DNAscent 5 ({}). Convert legacy files with `pod5 convert fast5`.",
            r.filename
        )),
        _ => {}
    }
}

struct ManifestRow {
    read_id: String,
    chrom: String,
    ref_start: i32,
    ref_end: i32,
    strand: &'static str,
}

enum Outcome {
    Missing(String),
    Failed,
    DoneText(String, ManifestRow),
    DoneBam(Box<Record>, ManifestRow),
}

pub fn passing_records(mut reader: BamReader, min_q: i32, min_l: i32) -> impl Iterator<Item = Record> + Send {
    std::iter::from_fn(move || loop {
        let mut rec = Record::default();
        match reader.read_record(&mut rec) {
            Ok(true) => {
                let (s, e) = ref_span(&rec);
                if mapq(&rec) as i32 >= min_q && e - s >= min_l && seq_len(&rec) != 0 {
                    return Some(rec);
                }
            }
            Ok(false) => return None,
            Err(_) => crate::common::throw("ParsingError", "Parsing error reading BAM file."),
        }
    })
}

pub fn ref_mismatch_exit(r: &Read) -> ! {
    eprintln!("\nError: contig '{}' found in BAM file but not in the reference genome.", r.reference_mapped_to);
    eprintln!("Please check that the reference genome passed with -r matches the one used for alignment.");
    std::process::exit(1);
}

fn process(rec: Record, names: &[String], source: &ReadSource<'_>, reference: &HashMap<String, String>, model: Option<&Net>, a: &Args) -> Outcome {
    let mut r = Read::new_from_source(rec, names, source, reference);
    if r.ref_mismatch {
        ref_mismatch_exit(&r);
    }
    if r.missing {
        return Outcome::Missing(r.read_id);
    }
    load_signal(&mut r);
    if r.raw.is_empty() {
        return Outcome::Failed;
    }
    if a.use_hmm {
        normalise_events(&mut r, false);
        if r.event_alignment.is_empty() {
            return Outcome::Failed;
        }
        ll_across_read(&mut r, 12);
        let mr = ManifestRow { read_id: r.read_id, chrom: r.reference_mapped_to, ref_start: r.ref_start, ref_end: r.ref_end, strand: r.strand };
        Outcome::DoneText(r.hr_detect_out, mr)
    } else {
        let used_moves = a.use_moves && align_from_moves(&mut r);
        if !used_moves {
            normalise_events(&mut r, false);
            if r.event_alignment.is_empty() {
                return Outcome::Failed;
            }
            eventalign(&mut r, config().window_length_align, false);
        }
        if !r.qc_passed || r.ref_coord_to_ap.len() == 0 {
            return Outcome::Failed;
        }
        run_cnn(&mut r, model.unwrap(), a.human_readable, false);
        let mr = ManifestRow { read_id: r.read_id, chrom: r.reference_mapped_to, ref_start: r.ref_start, ref_end: r.ref_end, strand: r.strand };
        if a.human_readable {
            Outcome::DoneText(r.hr_detect_out, mr)
        } else {
            Outcome::DoneBam(Box::new(r.record), mr)
        }
    }
}

pub fn open_log(output: &str, suffix: &str) -> std::fs::File {
    print!("Opening log file... ");
    let name = format!("{}{}", strip_extension(output), suffix);
    match std::fs::File::create(&name) {
        Ok(f) => {
            println!("ok.");
            f
        }
        Err(_) => throw("IOerror", format!("Could not open file: {name}")),
    }
}

/// Groups BAM records by POD5 file + batch + row in memory batches so POD5 reads are 100% sequential.
fn reorder_records_by_pod5(
    records: impl Iterator<Item = Record> + Send + 'static,
    source_map: HashMap<String, (u32, u32, u32)>,
) -> impl Iterator<Item = Record> + Send {
    const WINDOW: usize = 50_000;
    let mut src = records;
    let mut buf: Vec<((u32, u32, u32), Record)> = Vec::new();
    let mut pos = 0usize;
    std::iter::from_fn(move || {
        if pos >= buf.len() {
            buf.clear();
            pos = 0;
            for _ in 0..WINDOW {
                let Some(rec) = src.next() else { break };
                let id = aux_str(&rec, b"pi").filter(|s| !s.is_empty()).unwrap_or_else(|| String::from_utf8_lossy(crate::hts::qname(&rec)).into_owned());
                let key = source_map.get(&id).copied().unwrap_or((u32::MAX, u32::MAX, u32::MAX));
                buf.push((key, rec));
            }
            if buf.is_empty() {
                return None;
            }
            buf.sort_unstable_by_key(|(k, _)| *k);
        }
        let rec = std::mem::take(&mut buf[pos].1);
        pos += 1;
        Some(rec)
    })
}

struct PreparedGpu {
    read: Read,
    info: Vec<(u32, u32, u32, [u8; 9])>,
    t_only: bool,
    rx: std::sync::mpsc::Receiver<Vec<f32>>,
}

enum Stage1Out {
    Done(Outcome),
    Pending(Box<PreparedGpu>),
}

/// CPU-only Stage 1 for GPU runs: loads signal, aligns events, submits tensors non-blocking to GPU,
/// and returns immediately so the CPU worker thread never sleeps waiting for GPU completion.
fn prepare_and_submit_gpu(
    rec: Record,
    names: &[String],
    source: &ReadSource<'_>,
    reference: &HashMap<String, String>,
    model: &Net,
    a: &Args,
) -> Stage1Out {
    let mut r = Read::new_from_source(rec, names, source, reference);
    if r.ref_mismatch {
        ref_mismatch_exit(&r);
    }
    if r.missing {
        return Stage1Out::Done(Outcome::Missing(r.read_id));
    }
    load_signal(&mut r);
    if r.raw.is_empty() {
        return Stage1Out::Done(Outcome::Failed);
    }
    let used_moves = a.use_moves && align_from_moves(&mut r);
    if !used_moves {
        normalise_events(&mut r, false);
        if r.event_alignment.is_empty() {
            return Stage1Out::Done(Outcome::Failed);
        }
        eventalign(&mut r, config().window_length_align, false);
    }
    if !r.qc_passed || r.ref_coord_to_ap.len() == 0 {
        return Stage1Out::Done(Outcome::Failed);
    }
    // Release heavy alignment buffers before queueing behind GPU so in-flight memory stays small.
    r.raw = Vec::new();
    r.events = Vec::new();
    r.event_alignment = Vec::new();
    r.reference_seq = Vec::new();
    r.basecall = Vec::new();
    match model {
        Net::Gpu(pool) => {
            let n = r.ref_coord_to_ap.len();
            let mut core = Vec::with_capacity(n);
            let mut res = Vec::with_capacity(n);
            let mut sig = Vec::with_capacity(n * RAWDEPTH);
            let mut info = Vec::with_capacity(n);
            for ap in r.positions() {
                core.push(ap.core_index());
                res.push(ap.residual_index());
                sig.extend_from_slice(ap.signal);
                info.push((ap.coord, ap.ref_idx, ap.query_idx, ap.kmer));
            }
            r.ref_coord_to_ap = Default::default();
            let rx = pool.submit_owned(core, res, sig);
            Stage1Out::Pending(Box::new(PreparedGpu { read: r, info, t_only: false, rx }))
        }
        Net::V5Gpu(pool) => {
            let (t_core, t_res, t_stats, info) = extract_v5_features(&r);
            r.ref_coord_to_ap = Default::default();
            let rx = pool.submit_t(t_core, t_res, t_stats);
            Stage1Out::Pending(Box::new(PreparedGpu { read: r, info, t_only: true, rx }))
        }
        _ => unreachable!(),
    }
}

fn finish_gpu_outcome(mut p: Box<PreparedGpu>, human_readable: bool) -> Outcome {
    let out = p.rx.recv().expect("GPU thread stopped");
    let r = &mut p.read;
    if human_readable {
        use std::fmt::Write as _;
        r.hr_detect_out.reserve(p.info.len() * (if p.t_only { 34 } else { 10 }) + 96);
        let _ = writeln!(r.hr_detect_out, ">{} {} {} {} {}", r.read_id, r.reference_mapped_to, r.ref_start, r.ref_end, r.strand);
        if r.is_reverse {
            for idx in (0..p.info.len()).rev() {
                let (coord, _, _, kmer) = p.info[idx];
                if !p.t_only && kmer[4] != b'T' {
                    continue;
                }
                emit_detect_line(&mut r.hr_detect_out, coord, out[3 * idx + 2] as f64, out[3 * idx + 1] as f64, &kmer, true);
            }
        } else {
            for (idx, &(coord, _, _, kmer)) in p.info.iter().enumerate() {
                if !p.t_only && kmer[4] != b'T' {
                    continue;
                }
                emit_detect_line(&mut r.hr_detect_out, coord, out[3 * idx + 2] as f64, out[3 * idx + 1] as f64, &kmer, false);
            }
        }
        let mr = ManifestRow { read_id: r.read_id.clone(), chrom: r.reference_mapped_to.clone(), ref_start: r.ref_start, ref_end: r.ref_end, strand: r.strand };
        Outcome::DoneText(std::mem::take(&mut r.hr_detect_out), mr)
    } else {
        let mut mod_calls = Vec::with_capacity(if p.t_only { p.info.len() } else { p.info.len() / 4 + 16 });
        for (idx, &(_, ref_idx, query_idx, kmer)) in p.info.iter().enumerate() {
            if !p.t_only && kmer[4] != b'T' {
                continue;
            }
            if !r.ref_to_del.at(ref_idx as usize) {
                mod_calls.push((query_idx, out[3 * idx + 2] as f64, out[3 * idx + 1] as f64));
            }
        }
        r.write_mod_bam_calls(&mut mod_calls);
        let mr = ManifestRow { read_id: r.read_id.clone(), chrom: r.reference_mapped_to.clone(), ref_start: r.ref_start, ref_end: r.ref_end, strand: r.strand };
        Outcome::DoneBam(Box::new(std::mem::take(&mut r.record)), mr)
    }
}

/// Decoupled 2-stage ordered GPU pipeline: `threads` CPU workers align & submit non-blocking to GPU
/// while dedicated formatter workers collect GPU outputs and write in strict input order.
fn run_gpu_decoupled(
    threads: usize,
    input: impl Iterator<Item = Record> + Send,
    names: &[String],
    source: &ReadSource<'_>,
    reference: &HashMap<String, String>,
    model: &Net,
    a: &Args,
    mut sink: impl FnMut(Outcome),
) {
    use std::collections::BTreeMap;
    use std::sync::mpsc::sync_channel;
    use std::sync::{Arc, Mutex};

    let workers = threads.max(1);
    let fmt_workers = (workers / 4).clamp(2, 8);
    let inflight_cap = (8 * workers).clamp(64, 512);
    let (tx_in, rx_in) = sync_channel::<(usize, Record)>(4 * workers);
    let (tx_mid, rx_mid) = sync_channel::<(usize, Stage1Out)>(inflight_cap);
    let (tx_out, rx_out) = sync_channel::<(usize, Outcome)>(inflight_cap);

    std::thread::scope(|sc| {
        let rx_in = Arc::new(Mutex::new(rx_in));
        let rx_mid = Arc::new(Mutex::new(rx_mid));

        sc.spawn(move || {
            for (i, rec) in input.enumerate() {
                if tx_in.send((i, rec)).is_err() {
                    break;
                }
            }
        });

        for _ in 0..workers {
            let rx_in = Arc::clone(&rx_in);
            let tx_mid = tx_mid.clone();
            sc.spawn(move || loop {
                let next = rx_in.lock().unwrap().recv();
                match next {
                    Ok((i, rec)) => {
                        let item = prepare_and_submit_gpu(rec, names, source, reference, model, a);
                        if tx_mid.send((i, item)).is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            });
        }
        drop(rx_in);
        drop(tx_mid);

        for _ in 0..fmt_workers {
            let rx_mid = Arc::clone(&rx_mid);
            let tx_out = tx_out.clone();
            let hr = a.human_readable;
            sc.spawn(move || loop {
                let next = rx_mid.lock().unwrap().recv();
                match next {
                    Ok((i, item)) => {
                        let outcome = match item {
                            Stage1Out::Done(o) => o,
                            Stage1Out::Pending(p) => finish_gpu_outcome(p, hr),
                        };
                        if tx_out.send((i, outcome)).is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            });
        }
        drop(rx_mid);
        drop(tx_out);

        let mut next = 0usize;
        let mut pending = BTreeMap::new();
        for (i, o) in rx_out {
            pending.insert(i, o);
            while let Some(o) = pending.remove(&next) {
                sink(o);
                next += 1;
            }
        }
    });
}

pub fn detect_main(argv: &[String]) -> i32 {
    let a = parse_args(argv);
    let model_dir = if !a.model_path.is_empty() {
        a.model_path.clone()
    } else {
        format!("{}{}", exe_path(), config().fn_dnn_model)
    };

    // Load index, reference FASTA, pore model config, and GPU/CPU model in parallel to hide startup latency.
    let (legacy_index, compact_index, reference, model) = std::thread::scope(|sc| {
        let h_model = sc.spawn(|| if a.use_hmm { None } else { Some(Net::load(&model_dir, a.gpu.as_deref())) });
        let h_ref = sc.spawn(|| import_reference_pfasta(&a.reference));
        let h_cfg = sc.spawn(|| { let _ = config(); });
        let (leg, cmp) = if !a.index.is_empty() {
            (Some(parse_index(&a.index)), None)
        } else {
            print!("Scanning POD5 directory... ");
            let _ = std::io::stdout().flush();
            let idx = CompactPod5Index::scan_dir(&a.pod5_dir);
            println!("ok ({} files, {} reads).", idx.files.len(), idx.map.len());
            (None, Some(idx))
        };
        let _ = h_cfg.join();
        (leg, cmp, h_ref.join().unwrap(), h_model.join().unwrap())
    });

    print!("Opening bam file... ");
    let reader = BamReader::open(&a.bam, a.threads.min(4)).unwrap_or_else(|_| throw("IOerror", format!("Could not open file: {}", a.bam)));
    let hdr = reader.header().clone();
    let names = reader.target_names();
    println!("ok.");

    enum Out {
        Text(std::io::BufWriter<std::fs::File>),
        Bam(BamWriter),
    }
    let mut out = if a.human_readable {
        let f = std::fs::File::create(&a.output).unwrap_or_else(|_| throw("IOerror", format!("Could not open file: {}", a.output)));
        let mut w = std::io::BufWriter::with_capacity(1 << 20, f);
        let compute = if matches!(model, Some(Net::Gpu(_) | Net::V5Gpu(_))) { "GPU" } else { "CPU" };
        w.write_all(header(&a, compute).as_bytes()).unwrap();
        Out::Text(w)
    } else {
        let w = BamWriter::create(&a.output, &hdr, a.threads.min(4)).unwrap_or_else(|_| throw("IOerror", format!("Could not open file: {}", a.output)));
        Out::Bam(w)
    };
    let mut manifest = if !a.manifest.is_empty() {
        let f = std::fs::File::create(&a.manifest).unwrap_or_else(|_| throw("IOerror", format!("Could not open file: {}", a.manifest)));
        let mut w = std::io::BufWriter::with_capacity(256 * 1024, f);
        let _ = writeln!(w, "#read_id\tchrom\tref_start\tref_end\tstrand");
        Some(w)
    } else {
        None
    };
    let mut log = open_log(&a.output, ".detect.log");

    let source = match (&legacy_index, &compact_index) {
        (Some(idx), _) => ReadSource::Index(idx),
        (None, Some(c)) => ReadSource::Pod5Dir { dir: &a.pod5_dir, compact: c },
        _ => unreachable!(),
    };
    let model_ref = model.as_ref();
    let (mut prog, mut failed) = (0u32, 0u32);
    let base_records = passing_records(reader, a.min_q, a.min_l);

    let mut sink = |o: Outcome| {
        prog += 1;
        match o {
            Outcome::Missing(id) => {
                let _ = writeln!(log, "ReadID {id} missing from index. Skipping.");
            }
            Outcome::Failed => failed += 1,
            Outcome::DoneText(text, mr) => {
                if let Out::Text(w) = &mut out {
                    w.write_all(text.as_bytes()).unwrap();
                }
                if let Some(mw) = &mut manifest {
                    let _ = writeln!(mw, "{}\t{}\t{}\t{}\t{}", mr.read_id, mr.chrom, mr.ref_start, mr.ref_end, mr.strand);
                }
            }
            Outcome::DoneBam(rec, mr) => {
                if let Out::Bam(w) = &mut out {
                    if w.write(&rec).is_err() {
                        throw("BamWriteError", format!("Write error on filename: {}", a.output));
                    }
                }
                if let Some(mw) = &mut manifest {
                    let _ = writeln!(mw, "{}\t{}\t{}\t{}\t{}", mr.read_id, mr.chrom, mr.ref_start, mr.ref_end, mr.strand);
                }
            }
        }
        if prog % 200 == 0 {
            let _ = write!(std::io::stdout(), "\rProcessed {prog} reads (failed: {failed})...");
            let _ = std::io::stdout().flush();
        }
    };

    let is_gpu_async = matches!(model_ref, Some(Net::Gpu(_) | Net::V5Gpu(_)));
    if a.reorder_by_pod5 {
        let mut key_map: HashMap<String, (u32, u32, u32)> = HashMap::new();
        if let Some(idx) = &legacy_index {
            let mut file_ids: HashMap<&str, u32> = HashMap::new();
            for (rid, e) in idx {
                let next_id = file_ids.len() as u32;
                let fid = *file_ids.entry(e.filepath.as_str()).or_insert(next_id);
                key_map.insert(rid.clone(), (fid, e.batch_index as u32, e.row_index as u32));
            }
        } else if let Some(c) = &compact_index {
            for (u, &(fi, bi, row)) in &c.map {
                let mut s = String::with_capacity(36);
                crate::pod5::format_uuid_into(u, &mut s);
                key_map.insert(s, (fi, bi, row));
            }
        }
        let reordered = reorder_records_by_pod5(base_records, key_map);
        if is_gpu_async {
            run_gpu_decoupled(a.threads, reordered, &names, &source, &reference, model_ref.unwrap(), &a, &mut sink);
        } else {
            let work = |rec| process(rec, &names, &source, &reference, model_ref, &a);
            crate::pipeline::run_ordered(a.threads, reordered, work, &mut sink);
        }
    } else if is_gpu_async {
        run_gpu_decoupled(a.threads, base_records, &names, &source, &reference, model_ref.unwrap(), &a, &mut sink);
    } else {
        let work = |rec| process(rec, &names, &source, &reference, model_ref, &a);
        crate::pipeline::run_ordered(a.threads, base_records, work, &mut sink);
    }

    if let Some(mut mw) = manifest {
        mw.flush().unwrap();
    }
    match out {
        Out::Text(mut w) => w.flush().unwrap(),
        Out::Bam(w) => w.finish().unwrap_or_else(|_| throw("BamWriteError", format!("Write error on filename: {}", a.output))),
    }
    println!("\rProcessed {prog} reads (failed: {failed}).");
    0
}
