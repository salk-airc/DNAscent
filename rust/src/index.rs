//! `DNAscent index` (index.cpp): map read IDs to the signal files that hold them.

use crate::common::{get_ext, throw, ProgressBar};
use std::collections::BTreeMap;
use std::io::{BufRead, Write};

const HELP: &str = "index: DNAscent executable that builds an index file for DNAscent detect.
To run DNAscent index, do:
   DNAscent index -f /path/to/directory
Required arguments are:
  -f,--files                full path to fast5 or pod5 files.
Optional arguments are:
  -s,--sequencing-summary   (legacy) path to sequencing summary file from using Guppy on fast5 files,
  -o,--output               output file name (default is index.dnascent).
DNAscent is under active development by the Boemo Group, Department of Pathology, University of Cambridge (https://www.boemogroup.org/).
Please submit bug reports to GitHub Issues (https://github.com/MBoemo/DNAscent/issues).";

fn missing(f: &str) -> ! {
    throw("MissingFast5", format!("In specified directory, couldn't find fast5 or pod5 file: {f}"))
}

/// tinydir_open_sorted order: directories first, then byte order of the name.
fn sorted_entries(path: &str) -> Vec<(bool, String)> {
    let rd = match std::fs::read_dir(path) {
        Ok(rd) => rd,
        Err(e) => {
            eprintln!("Error opening directory: {path}: {}", crate::common::strerror(&e));
            return Vec::new();
        }
    };
    let mut v: Vec<(bool, String)> = rd
        .filter_map(|e| e.ok())
        .map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            (std::fs::metadata(e.path()).map(|m| m.is_dir()).unwrap_or(false), name)
        })
        .collect();
    v.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.as_bytes().cmp(b.1.as_bytes())));
    v
}

fn read_directory(path: &str, out: &mut Vec<String>) {
    let path = path.strip_suffix('/').unwrap_or(path);
    for (is_dir, name) in sorted_entries(path) {
        if is_dir {
            read_directory(&format!("{path}/{name}"), out);
        } else if matches!(get_ext(&name), "fast5" | "pod5") {
            out.push(format!("{path}/{name}"));
        }
    }
}

fn parse_sequencing_summary(path: &str) -> BTreeMap<String, String> {
    let f = std::fs::File::open(path).unwrap_or_else(|_| throw("IOerror", format!("Could not open file: {path}")));
    let mut lines = std::io::BufReader::new(f).split(b'\n').map(|l| String::from_utf8_lossy(&l.unwrap()).into_owned());
    let header = lines.next().unwrap_or_default();
    let (mut col_file, mut col_id) = (None, None);
    for (i, h) in header.split('\t').enumerate() {
        if h == "filename" || h == "filename_fast5" {
            col_file = Some(i);
        } else if h == "read_id" {
            col_id = Some(i);
        }
    }
    let (Some(col_file), Some(col_id)) = (col_file, col_id) else {
        eprintln!("Failed to parse sequencing summary file.");
        eprintln!("Please raise this as an issue on GitHub (https://github.com/MBoemo/DNAscent/issues) and paste the first few lines of the sequencing summary file.");
        throw("IOerror", format!("Could not open file: {path}"));
    };
    let mut m = BTreeMap::new();
    for line in lines {
        let (mut id, mut file) = (String::new(), String::new());
        // getline with '\t' yields no trailing empty field
        let line = line.strip_suffix('\t').unwrap_or(&line);
        if !line.is_empty() {
            for (i, c) in line.split('\t').enumerate() {
                if i == col_file {
                    file = c.to_string();
                } else if i == col_id {
                    id = c.to_string();
                }
            }
        }
        m.insert(id, file);
    }
    m
}

pub fn index_main(argv: &[String]) -> i32 {
    if argv.len() < 2 {
        println!("Exiting with error.  Insufficient arguments passed to DNAscent index.\n{HELP}");
        std::process::exit(1);
    }
    if argv[1] == "-h" || argv[1] == "--help" {
        println!("{HELP}");
        std::process::exit(0);
    }
    let (mut files, mut seqsum, mut outfile) = (String::new(), None, "index.dnascent".to_string());
    let mut i = 1;
    while i < argv.len() {
        let flag = argv[i].as_str();
        if !matches!(flag, "-f" | "--files" | "-s" | "--sequencing-summary" | "-o" | "--output") {
            throw("InvalidOption", format!("Invalid option passed: {flag}"));
        }
        if i == argv.len() - 1 {
            throw("TrailingFlag", format!("Expected input for flag: {flag}"));
        }
        let v = argv[i + 1].clone();
        match flag {
            "-f" | "--files" => files = v.strip_suffix('/').map(str::to_string).unwrap_or(v),
            "-s" | "--sequencing-summary" => seqsum = Some(v),
            _ => outfile = v,
        }
        i += 2;
    }

    let mut paths = Vec::new();
    read_directory(&files, &mut paths);
    let pb = ProgressBar::new(paths.len() as u32, false);
    let f = std::fs::File::create(&outfile).unwrap_or_else(|_| throw("IOerror", format!("Could not open file: {outfile}")));
    let mut out = std::io::BufWriter::new(f);
    let mut progress = 0u32;
    if let Some(ss) = seqsum {
        let mut by_name: std::collections::HashMap<&str, &str> = std::collections::HashMap::with_capacity(paths.len());
        for p in &paths {
            if let Some(name) = p.rsplit(['/', '\\']).next() {
                by_name.entry(name).or_insert(p.as_str());
            }
        }
        for (id, fname) in parse_sequencing_summary(&ss) {
            let Some(&p) = by_name.get(fname.as_str()) else {
                if get_ext(&fname) != "fast5" {
                    eprintln!("This isn't a fast5 file: {fname}");
                }
                out.flush().unwrap();
                missing(&fname);
            };
            progress += 1;
            pb.display(progress, 0);
            writeln!(out, "{id}\t-1\t-1\t{p}").unwrap();
        }
    } else {
        for p in &paths {
            match get_ext(p) {
                "fast5" => {
                    for id in crate::fast5::read_ids(p) {
                        writeln!(out, "{id}\t-1\t-1\t{p}").unwrap();
                    }
                }
                "pod5" => {
                    for id in crate::pod5::Pod5::read_ids_only(p) {
                        writeln!(out, "{id}\t{p}").unwrap();
                    }
                }
                _ => {
                    eprintln!("This doesn't look like a fast5 or pod5 file: {p}");
                    missing(p);
                }
            }
            progress += 1;
            pb.display(progress, 0);
        }
    }
    out.flush().unwrap();
    println!();
    0
}
