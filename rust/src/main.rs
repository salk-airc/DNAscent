mod alignment;
mod cnn;
mod common;
mod data_io;
mod detect;
mod events;
mod fast5;
mod fork_sense;
mod gpu;
mod hts;
mod index;
mod iod;
mod pipeline;
mod pod5;
mod probability;
mod reads;
mod runargs;
mod see_breaks;
mod train_cnn;
mod train_gmm;
mod webgpu;

/// Sorted like the C++ std::map of executables.
const EXECUTABLES: [&str; 12] =
    ["--help", "--version", "-h", "-v", "align", "detect", "forkSense", "index", "meIODy", "seeBreaks", "trainCNN", "trainGMM"];

fn show_options() -> i32 {
    println!("DNAscent is a software tool for detecting regions of base analogue incorporation in Oxford Nanopore reads.\nTo run DNAscent, do: ");
    println!("  ./DNAscent [executable] [arguments]");
    println!("The executables that DNAscent can run are:");
    for e in EXECUTABLES {
        println!("  {e}");
    }
    println!("Version: {}", common::VERSION);
    println!("DNAscent is under active development by the Boemo Group, Department of Pathology, University of Cambridge (https://www.boemogroup.org/).");
    println!("Please submit bug reports to GitHub Issues (https://github.com/MBoemo/DNAscent/issues).");
    0
}

fn main() {
    let argv: Vec<String> = std::env::args().collect();
    let exe = argv.get(1).map(String::as_str).unwrap_or("");
    if argv.len() < 2 || !EXECUTABLES.contains(&exe) {
        let what = if argv.len() < 2 { "No" } else { "Unknown" };
        println!("Exiting with error.  {what} DNAscent executable specified.");
        // the C++ streams show_options' return value after its output
        print!("{}", show_options());
        std::process::exit(1);
    }
    let sub = &argv[1..];
    let code = match exe {
        "index" => index::index_main(sub),
        "detect" => detect::detect_main(sub),
        "forkSense" => fork_sense::main(sub),
        "align" => alignment::align_main(sub),
        "seeBreaks" => see_breaks::main(sub),
        "trainCNN" => train_cnn::train_cnn_main(sub),
        "trainGMM" => train_gmm::main(sub),
        "meIODy" => iod::main(sub),
        "--help" | "-h" => show_options(),
        _ => common::show_version(sub),
    };
    std::process::exit(code);
}
