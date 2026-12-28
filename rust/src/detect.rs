//! `DNAscent detect` (detect.cpp): CNN (default) or HMM calls of BrdU and EdU per read.

use crate::alignment::{eventalign, Gauss};
use crate::cnn::{Net, RAWDEPTH};
use crate::common::{fmt_f, get_ext, reverse_complement, stoi, strip_extension, throw, ProgressBar, VERSION};
use crate::data_io::{config, exe_path, git_commit, import_reference_pfasta, kmer2index, parse_index, IndexEntry};
use crate::events::normalise_events;
use crate::hts::{count_records, ref_span};
use crate::probability::{eln, ln_prod, ln_sum};
use crate::reads::{PoreParameters, Read};
use rust_htslib::bam::{self, Read as _};
use std::collections::HashMap;
use std::io::Write;

const HELP: &str = "detect: DNAscent executable that detects BrdU and EdU in Oxford Nanopore reads.
To run DNAscent detect, do:
   DNAscent detect -b /path/to/alignment.bam -r /path/to/reference.fasta -i /path/to/index.dnascent -o /path/to/output.detect
Required arguments are:
  -b,--bam                  path to alignment BAM file,
  -r,--reference            path to genome reference in fasta format,
  -i,--index                path to DNAscent index,
  -o,--output               path to output file with extension `detect` (for human-readable format) or `bam` (for modbam format).
Optional arguments are:
  -t,--threads              number of threads (default is 1 thread),
  --GPU                     use the GPU device indicated for prediction, or several separated by commas, e.g. 0,1 (default is CPU),
  -q,--quality              minimum mapping quality (default is 20),
  -l,--length               minimum read length in bp (default is 1000).
DNAscent is under active development by the Boemo Group, Department of Pathology, University of Cambridge (https://www.boemogroup.org/).
Please submit bug reports to GitHub Issues (https://github.com/MBoemo/DNAscent/issues).";

struct Args {
    bam: String,
    reference: String,
    output: String,
    index: String,
    human_readable: bool,
    use_hmm: bool,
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
        human_readable: false,
        use_hmm: false,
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
    if a.output == a.index || a.output == a.reference || a.output == a.bam {
        throw("OverwriteFailure", "Output filename would overwrite one of the input files.");
    }
    a.threads = a.threads.max(1);
    if a.gpu.is_some() && a.threads == 1 {
        eprintln!("Warning: --GPU with 1 CPU thread (the default) leaves the GPU mostly idle, because CPU threads prepare the reads it runs on. Set -t to the number of CPUs, for example -t $(nproc).");
    }
    a
}

/// `compute` is where the model ran: "GPU" or "CPU".
fn header(a: &Args, compute: &str) -> String {
    format!(
        "#Alignment {}\n#Genome {}\n#Index {}\n#Threads {}\n#Compute {}\n#Mode CNN\n#MappingQuality {}\n#MappingLength {}\n#SystemStartTime {}\n#Software {}\n#Version {}\n#Commit {}\n",
        a.bam,
        a.reference,
        a.index,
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

/// Forward probability of `obs` under the HMM for `seq` (sequenceProbability).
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
                cfg.analogue_model[kmer2index(kmer, k)]
            } else {
                cfg.unlabelled_model[kmer2index(kmer, k)]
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

pub fn run_cnn(r: &mut Read, model: &Net, human_readable: bool, record_ref_calls: bool) {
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
        let emit = |out_str: &mut String, coord: u32, edu: f64, brdu: f64, kmer: &[u8; 9], is_rev: bool| {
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
            let km = std::str::from_utf8(km_bytes).unwrap();
            let _ = writeln!(out_str, "{coord}\t{edu:.6}\t{brdu:.6}\t{km}");
        };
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
                emit(&mut r.hr_detect_out, coord, edu, brdu, &kmer, true);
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
                emit(&mut r.hr_detect_out, coord, edu, brdu, &kmer, false);
            }
        }
    } else {
        for (p, &(coord, ref_idx, query_idx, kmer)) in info.iter().enumerate() {
            if kmer[4] != b'T' {
                continue;
            }
            let edu = out[3 * p + 2] as f64;
            let brdu = out[3 * p + 1] as f64;
            if record_ref_calls {
                r.ref_coord_to_calls.insert(coord, (edu, brdu));
            } else if !r.ref_to_del.at(ref_idx as usize) {
                r.query_index_to_calls.insert(query_idx, (edu, brdu));
            }
        }
        if !record_ref_calls {
            r.write_mod_bam_tag();
        }
    }
}

pub fn load_signal(r: &mut Read) {
    match get_ext(&r.filename) {
        "pod5" => crate::pod5::get_signal(r),
        "fast5" => crate::fast5::get_signal(r),
        _ => {}
    }
}

enum Outcome {
    Missing(String),
    Failed,
    DoneText(String),
    DoneBam(Box<bam::Record>),
}

/// Records that pass -q/-l and have a sequence (the C++ buffer filter).
pub fn passing_records(mut reader: bam::Reader, min_q: i32, min_l: i32) -> impl Iterator<Item = bam::Record> + Send {
    std::iter::from_fn(move || loop {
        let mut rec = bam::Record::new();
        match reader.read(&mut rec) {
            Some(Ok(())) => {
                let (s, e) = ref_span(&rec);
                if rec.mapq() as i32 >= min_q && e - s >= min_l && rec.seq_len() != 0 {
                    return Some(rec);
                }
            }
            Some(Err(_)) => crate::common::throw("ParsingError", "Parsing error reading BAM file."),
            None => return None,
        }
    })
}

pub fn target_names(h: &bam::HeaderView) -> Vec<String> {
    h.target_names().iter().map(|n| String::from_utf8_lossy(n).into_owned()).collect()
}

pub fn ref_mismatch_exit(r: &Read) -> ! {
    eprintln!("\nError: contig '{}' found in BAM file but not in the reference genome.", r.reference_mapped_to);
    eprintln!("Please check that the reference genome passed with -r matches the one used for alignment.");
    std::process::exit(1);
}

fn process(rec: bam::Record, names: &[String], index: &HashMap<String, IndexEntry>, reference: &HashMap<String, String>, model: Option<&Net>, a: &Args) -> Outcome {
    let mut r = Read::new(rec, names, index, reference);
    if r.ref_mismatch {
        ref_mismatch_exit(&r);
    }
    if r.missing {
        return Outcome::Missing(r.read_id);
    }
    load_signal(&mut r);
    normalise_events(&mut r, false);
    if r.event_alignment.is_empty() {
        return Outcome::Failed;
    }
    if a.use_hmm {
        ll_across_read(&mut r, 12);
        Outcome::DoneText(r.hr_detect_out)
    } else {
        eventalign(&mut r, config().window_length_align, false);
        if !r.qc_passed {
            return Outcome::Failed;
        }
        run_cnn(&mut r, model.unwrap(), a.human_readable, false);
        if a.human_readable {
            Outcome::DoneText(r.hr_detect_out)
        } else {
            Outcome::DoneBam(Box::new(r.record))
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

pub fn detect_main(argv: &[String]) -> i32 {
    let a = parse_args(argv);
    let index = parse_index(&a.index);
    let model = if a.use_hmm { None } else { Some(Net::load(&format!("{}{}", exe_path(), config().fn_dnn_model), a.gpu.as_deref())) };
    let reference = import_reference_pfasta(&a.reference);

    print!("Opening bam file... ");
    let mut reader = bam::Reader::from_path(&a.bam).unwrap_or_else(|_| throw("IOerror", format!("Could not open file: {}", a.bam)));
    if a.threads > 1 {
        let _ = reader.set_threads(a.threads.min(4));
    }
    let hdr = reader.header().clone();
    println!("ok.");

    enum Out {
        Text(std::io::BufWriter<std::fs::File>),
        Bam(bam::Writer),
    }
    let mut out = if a.human_readable {
        let f = std::fs::File::create(&a.output).unwrap_or_else(|_| throw("IOerror", format!("Could not open file: {}", a.output)));
        let mut w = std::io::BufWriter::with_capacity(1 << 20, f);
        // the device the model is on, which is the CPU when --GPU was given but the device could not be used
        let compute = if matches!(model, Some(Net::Gpu(_))) { "GPU" } else { "CPU" };
        w.write_all(header(&a, compute).as_bytes()).unwrap();
        Out::Text(w)
    } else {
        let h = bam::Header::from_template(&hdr);
        let mut w = bam::Writer::from_path(&a.output, &h, bam::Format::Bam).unwrap_or_else(|_| throw("IOerror", format!("Could not open file: {}", a.output)));
        if a.threads > 1 {
            let _ = w.set_threads(a.threads.min(4));
        }
        Out::Bam(w)
    };
    let mut log = open_log(&a.output, ".detect.log");

    let total = count_records(&a.bam, a.min_q, a.min_l);
    let pb = ProgressBar::new(total, true);
    let names = target_names(&hdr);
    let model_ref = model.as_ref();
    let (mut prog, mut failed) = (0u32, 0u32);
    let work = |rec| process(rec, &names, &index, &reference, model_ref, &a);
    crate::pipeline::run_ordered(a.threads, passing_records(reader, a.min_q, a.min_l), work, |o| {
        prog += 1;
        match o {
            Outcome::Missing(id) => writeln!(log, "ReadID {id} missing from index. Skipping.").unwrap(),
            Outcome::Failed => failed += 1,
            Outcome::DoneText(text) => {
                if let Out::Text(w) = &mut out {
                    w.write_all(text.as_bytes()).unwrap();
                }
            }
            Outcome::DoneBam(rec) => {
                if let Out::Bam(w) = &mut out {
                    if w.write(&rec).is_err() {
                        throw("BamWriteError", format!("Write error on filename: {}", a.output));
                    }
                }
            }
        }
        pb.display(prog, failed);
    });
    if let Out::Text(w) = &mut out {
        w.flush().unwrap();
    }
    drop(out);
    println!();
    0
}
