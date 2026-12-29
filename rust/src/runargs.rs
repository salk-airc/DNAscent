//! Argument parsing shared by `align` and `trainCNN` (same flags and messages in the C++).

use crate::common::{stoi, throw};

pub struct RunArgs {
    pub bam: String,
    pub reference: String,
    pub output: String,
    pub index: String,
    pub threads: usize,
    pub min_q: i32,
    pub min_l: i32,
    pub max_reads: Option<i32>,
    pub use_hmm: bool,
    pub gpu: Option<String>,
}

/// `extra` lists the optional flags this executable accepts beyond -b -r -i -o -t -q -l -m.
pub fn parse(argv: &[String], help: &str, extra: &[&str]) -> RunArgs {
    let subcmd = argv.first().map(|s| s.as_str()).unwrap_or("DNAscent");
    if argv.len() < 2 {
        println!("Exiting with error.  Insufficient arguments passed to DNAscent {subcmd}.\n{help}");
        std::process::exit(1);
    }
    if argv[1] == "-h" || argv[1] == "--help" {
        println!("{help}");
        std::process::exit(0);
    }
    if argv.len() < 4 {
        println!("Exiting with error.  Insufficient arguments passed to DNAscent {subcmd}.");
        std::process::exit(1);
    }
    let mut a = RunArgs {
        bam: String::new(),
        reference: String::new(),
        output: String::new(),
        index: String::new(),
        threads: 1,
        min_q: 20,
        min_l: 100,
        max_reads: None,
        use_hmm: false,
        gpu: None,
    };
    let mut i = 1;
    while i < argv.len() {
        let flag = argv[i].as_str();
        if flag == "--HMM" && extra.contains(&"--HMM") {
            a.use_hmm = true;
            i += 1;
            continue;
        }
        let known = matches!(flag, "-b" | "--bam" | "-r" | "--reference" | "-t" | "--threads" | "-q" | "--quality" | "-l" | "--length" | "-i" | "--index" | "-o" | "--output" | "-m" | "--maxReads")
            || (flag == "--GPU" && extra.contains(&"--GPU"));
        if !known {
            throw("InvalidOption", format!("Invalid option passed: {flag}"));
        }
        if i == argv.len() - 1 {
            throw("TrailingFlag", format!("Expected input for flag: {flag}"));
        }
        let v = argv[i + 1].clone();
        match flag {
            "-b" | "--bam" => a.bam = v,
            "-r" | "--reference" => a.reference = v,
            "-t" | "--threads" => a.threads = stoi(&v).max(1) as usize,
            "-q" | "--quality" => a.min_q = stoi(&v) as i32,
            "-l" | "--length" => a.min_l = stoi(&v) as i32,
            "-i" | "--index" => a.index = v,
            "-o" | "--output" => a.output = v,
            "-m" | "--maxReads" => a.max_reads = Some(stoi(&v) as i32),
            _ => {
                let mut seen = std::collections::HashSet::new();
                for d in v.split(',') {
                    if d.is_empty() || !d.bytes().all(|b| b.is_ascii_digit()) || d.parse::<i32>().is_err() || !seen.insert(d) {
                        throw("InvalidDevice", format!("Invalid GPU device ID (expected non-negative int or comma-separated unique ints): {v}"));
                    }
                }
                a.gpu = Some(v);
            }
        }
        i += 2;
    }
    if a.output == a.index || a.output == a.reference || a.output == a.bam {
        throw("OverwriteFailure", "Output filename would overwrite one of the input files.");
    }
    a
}
