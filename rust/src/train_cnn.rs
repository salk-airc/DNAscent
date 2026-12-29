//! `DNAscent trainCNN` (trainCNN.cpp): eventalign output annotated with CNN or HMM calls in a single Viterbi pass.

use crate::alignment::{annotate_eventalign, eventalign, Outcome};
use crate::cnn::Net;
use crate::data_io::{config, exe_path};
use crate::detect::{ll_across_read, load_signal, open_log, passing_records, run_cnn};
use crate::reads::Read;
use std::io::Write;

const HELP: &str = "trainCNN: DNAscent executable that generates HMM or CNN bootstrapped calls to build training data for DNAscent training.
Note: This executable is geared towards developers.
To run DNAscent trainCNN, do:
   DNAscent trainCNN -b /path/to/alignment.bam -r /path/to/reference.fasta -i /path/to/index.dnascent -o /path/to/output.trainCNN
Required arguments are:
  -b,--bam                  path to alignment BAM file,
  -r,--reference            path to genome reference in fasta format,
  -i,--index                path to DNAscent index,
  -o,--output               path to output file that will be generated.
Optional arguments are:
  -t,--threads              number of threads (default is 1 thread),
  --GPU                     use the GPU device indicated for prediction (default is CPU),
  -m,--maxReads             maximum number of reads to consider,
  -q,--quality              minimum mapping quality (default is 20),
  -l,--length               minimum read length in bp (default is 100),
     --HMM                  use HMM bootstrapping (default is CNN).
DNAscent is under active development by the Boemo Group, Department of Pathology, University of Cambridge (https://www.boemogroup.org/).
Please submit bug reports to GitHub Issues (https://github.com/MBoemo/DNAscent/issues).";

pub fn train_cnn_main(argv: &[String]) -> i32 {
    let a = crate::runargs::parse(argv, HELP, &["--HMM", "--GPU"]);
    let index = crate::data_io::parse_index(&a.index);
    let model = if a.use_hmm { None } else { Some(Net::load(&format!("{}{}", exe_path(), config().fn_dnn_model), a.gpu.as_deref())) };
    let reference = crate::data_io::import_reference_pfasta(&a.reference);
    let f = std::fs::File::create(&a.output).unwrap_or_else(|_| crate::common::throw("IOerror", format!("Could not open file: {}", a.output)));
    let mut out = std::io::BufWriter::with_capacity(1 << 20, f);
    print!("Opening bam file... ");
    let reader = crate::hts::BamReader::open(&a.bam, a.threads.min(4)).unwrap_or_else(|_| crate::common::throw("IOerror", format!("Could not open file: {}", a.bam)));
    println!("ok.");
    let mut log = open_log(&a.output, ".trainCNN.log");
    let cap = a.max_reads.map(|m| m.max(0) as usize);
    let names = reader.target_names();
    let model_ref = model.as_ref();
    let (mut prog, mut failed) = (0u32, 0u32);
    let records = passing_records(reader, a.min_q, a.min_l).take(cap.unwrap_or(usize::MAX));
    let work = |rec| {
        let mut r = Read::new(rec, &names, &index, &reference);
        if r.ref_mismatch {
            crate::detect::ref_mismatch_exit(&r);
        }
        if r.missing {
            return Outcome::Missing(r.read_id);
        }
        load_signal(&mut r);
        crate::events::normalise_events(&mut r, false);
        if r.event_alignment.is_empty() {
            return Outcome::Failed;
        }
        if a.use_hmm {
            ll_across_read(&mut r, 12);
            eventalign(&mut r, config().window_length_align, true);
            if !r.qc_passed {
                return Outcome::Failed;
            }
            Outcome::DoneText(r.hr_eventalign_out)
        } else {
            // Single Viterbi pass: emit text + fill ref_coord_to_ap, run CNN, then annotate in one linear pass.
            eventalign(&mut r, config().window_length_align, true);
            if !r.qc_passed {
                return Outcome::Failed;
            }
            run_cnn(&mut r, model_ref.unwrap(), false, true);
            Outcome::DoneText(annotate_eventalign(&r.hr_eventalign_out, &r.ref_coord_to_calls))
        }
    };
    crate::pipeline::run_ordered(a.threads, records, work, |o| {
        prog += 1;
        match o {
            Outcome::Missing(id) => writeln!(log, "ReadID {id} missing from index. Skipping.").unwrap(),
            Outcome::Failed => failed += 1,
            Outcome::DoneText(text) => out.write_all(text.as_bytes()).unwrap(),
        }
        if prog % 100 == 0 {
            let _ = write!(std::io::stdout(), "\rProcessed {prog} reads (failed: {failed})...");
            let _ = std::io::stdout().flush();
        }
    });
    out.flush().unwrap();
    println!();
    0
}
