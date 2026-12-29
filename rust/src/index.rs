//! `DNAscent index` (index.cpp): maps read IDs to POD5 files in parallel.

use crate::common::{fail, get_ext, throw};
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

const HELP: &str = "index: DNAscent executable that builds an index file for DNAscent detect.
Note: DNAscent 5 detect can also read POD5 directories directly with -p/--pod5 without running index.
To run DNAscent index, do:
  DNAscent index -f /path/to/pod5Directory
Required arguments are:
  -f,--files                full path to pod5 files.
Optional arguments are:
  -s,--sequencing-summary   (legacy) path to sequencing summary file,
  -o,--output               output file name (default is index.dnascent).
DNAscent is under active development by the Boemo Group, Department of Pathology, University of Cambridge (https://www.boemogroup.org/).
Please submit bug reports to GitHub Issues (https://github.com/MBoemo/DNAscent/issues).";

fn missing_file(f: &str) -> ! {
    throw("MissingPod5", format!("In specified directory, couldn't find pod5 file: {f}"))
}

fn collect_signal_files(dir: &Path, out: &mut Vec<(String, String)>) {
    let Ok(rd) = fs::read_dir(dir) else {
        throw("IOerror", format!("Could not open directory: {}", dir.display()));
    };
    let mut entries: Vec<_> = rd.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        if path.is_dir() {
            collect_signal_files(&path, out);
        } else if matches!(get_ext(&name), "pod5" | "fast5") {
            out.push((name, path.to_string_lossy().into_owned()));
        }
    }
}

pub fn index_main(argv: &[String]) -> i32 {
    if argv.len() < 2 {
        println!("Exiting with error.  Insufficient arguments passed to DNAscent index.\n{HELP}");
        return 1;
    }
    if argv[1] == "-h" || argv[1] == "--help" {
        println!("{HELP}");
        return 0;
    }
    let mut files_dir = String::new();
    let mut seqsum = String::new();
    let mut output = "index.dnascent".to_string();
    let mut i = 1;
    while i < argv.len() {
        let flag = argv[i].as_str();
        if i == argv.len() - 1 {
            throw("TrailingFlag", format!("Expected input for flag: {flag}"));
        }
        let val = argv[i + 1].clone();
        match flag {
            "-f" | "--files" => files_dir = val,
            "-s" | "--sequencing-summary" => seqsum = val,
            "-o" | "--output" => output = val,
            _ => throw("InvalidOption", format!("Invalid option passed: {flag}")),
        }
        i += 2;
    }
    if files_dir.is_empty() {
        fail("Exiting with error.  Required argument -f/--files was not provided.");
    }

    let mut found = Vec::new();
    collect_signal_files(Path::new(&files_dir), &mut found);
    if found.iter().any(|(name, _)| get_ext(name) == "fast5") {
        fail("FAST5 input was removed in DNAscent 5 (ONT deprecated FAST5). Convert legacy files with `pod5 convert fast5 <dir> -o reads.pod5`.");
    }

    let out_file = File::create(&output).unwrap_or_else(|_| throw("IOerror", format!("Could not open file: {output}")));
    let mut out = BufWriter::with_capacity(1 << 20, out_file);

    if !seqsum.is_empty() {
        let by_name: HashMap<String, String> = found.into_iter().collect();
        let f = File::open(&seqsum).unwrap_or_else(|_| throw("IOerror", format!("Could not open file: {seqsum}")));
        let mut lines = BufReader::new(f).lines();
        let header = lines.next().and_then(Result::ok).unwrap_or_default();
        let mut fn_col = None;
        let mut id_col = None;
        for (c, h) in header.split('\t').enumerate() {
            if h == "filename" || h == "filename_pod5" || h == "filename_fast5" {
                fn_col = Some(c);
            } else if h == "read_id" {
                id_col = Some(c);
            }
        }
        let (fn_col, id_col) = match (fn_col, id_col) {
            (Some(a), Some(b)) => (a, b),
            _ => throw("SeqSummaryError", "Sequencing summary file missing filename or read_id column."),
        };
        for line in lines.flatten() {
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() <= fn_col.max(id_col) {
                continue;
            }
            let fname = cols[fn_col];
            if get_ext(fname) != "pod5" {
                fail(format!("FAST5 input is no longer supported ({fname}). Convert with `pod5 convert fast5`."));
            }
            let full = by_name.get(fname).unwrap_or_else(|| missing_file(fname));
            let _ = writeln!(out, "{}\t-1\t-1\t{}", cols[id_col], full);
        }
        return 0;
    }

    // Parallel POD5 footer + read_id scan across all discovered POD5 files.
    let per_file: Vec<(String, Vec<String>)> = found
        .par_iter()
        .map(|(_, path)| (path.clone(), crate::pod5::Pod5::read_ids_only(path)))
        .collect();
    for (path, ids) in per_file {
        for entry in ids {
            let _ = writeln!(out, "{entry}\t{path}");
        }
    }
    let _ = out.flush();
    0
}
