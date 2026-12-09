use crate::common::reverse_complement;
use crate::data_io::{base_index, IndexEntry};
use crate::hts::{aux_b_ints, aux_int, aux_str, parse_cigar, query_sequence, DenseMap};
use rust_htslib::bam::record::{Aux, AuxArray, Record};
use std::collections::{BTreeMap, HashMap};

pub const RAWDEPTH: usize = 20;

#[derive(Clone, Copy, Default, Debug)]
pub struct PoreParameters {
    pub shift: f64,
    pub scale: f64,
    pub events_per_base: f64,
}

/// One event: its mean and the half-open range of raw samples it covers in `Read::raw`.
#[derive(Clone, Copy)]
pub struct Event {
    pub mean: f64,
    pub raw_lo: usize,
    pub raw_hi: usize,
}

pub struct AlignedPosition {
    pub kmer: [u8; 9],
    pub query_idx: u32,
    pub ref_idx: u32,
    pub signal: Vec<f64>,
    pub quality: f64,
}

impl AlignedPosition {
    fn index(bases: &[u8]) -> u32 {
        let mut r = 0u32;
        for &b in bases {
            r = r * 4 + base_index(b);
        }
        r + 1
    }
    pub fn core_index(&self) -> u32 {
        Self::index(&self.kmer[2..7])
    }
    pub fn residual_index(&self) -> u32 {
        Self::index(&[self.kmer[0], self.kmer[1], self.kmer[7], self.kmer[8]])
    }
    pub fn signal_feature(&self, out: &mut Vec<f32>) {
        let n = self.signal.len().min(RAWDEPTH);
        out.extend(self.signal[..n].iter().map(|&s| s as f32));
        out.extend(std::iter::repeat(0.0f32).take(RAWDEPTH - n));
    }
}

pub struct Read {
    pub record: Record,
    pub basecall: Vec<u8>,
    pub reference_seq: Vec<u8>,
    pub reference_mapped_to: String,
    pub filename: String,
    pub hr_detect_out: String,
    pub hr_eventalign_out: String,
    pub read_id: String,
    pub read_id_fetch: String,
    pub scalings: PoreParameters,
    pub events: Vec<Event>,
    pub raw: Vec<f64>,
    pub ref_to_query: DenseMap<u32>,
    pub query_to_ref: DenseMap<u32>,
    pub ref_to_del: DenseMap<bool>,
    pub event_alignment: Vec<(u32, u32)>,
    pub ref_start: i32,
    pub ref_end: i32,
    pub is_reverse: bool,
    pub strand: &'static str,
    pub qc_passed: bool,
    pub signal_start_coord: i64,
    pub signal_length: i64,
    pub signal_trim: i64,
    pub ref_coord_to_ap: BTreeMap<u32, AlignedPosition>,
    pub ref_coord_to_calls: BTreeMap<u32, (f64, f64)>,
    pub query_index_to_calls: BTreeMap<u32, (f64, f64)>,
    pub pod5_batch: usize,
    pub pod5_row: usize,
    pub missing: bool,
    pub ref_mismatch: bool,
}

impl Read {
    pub fn new(record: Record, target_names: &[String], index: &HashMap<String, IndexEntry>, reference: &HashMap<String, String>) -> Read {
        let read_id = String::from_utf8_lossy(record.qname()).into_owned();
        let mut read_id_fetch = read_id.clone();
        let signal_length = aux_int(&record, b"ns").unwrap_or(-1);
        let signal_trim = aux_int(&record, b"ts").unwrap_or(0);
        let mut signal_start_coord = 0;
        if let Some(parent) = aux_str(&record, b"pi") {
            match aux_int(&record, b"sp") {
                Some(v) => signal_start_coord = v,
                None => eprintln!("Missing sp tag on readID: {read_id}. Continuing but this read might fail."),
            }
            if !parent.is_empty() {
                read_id_fetch = parent;
            }
        }
        let m = parse_cigar(&record);
        let reference_mapped_to = target_names[record.tid() as usize].clone();
        let (filename, pod5_batch, pod5_row, missing) = match index.get(&read_id_fetch) {
            Some(e) => (e.filepath.clone(), e.batch_index, e.row_index, false),
            None => (String::new(), 0, 0, true),
        };
        let mut r = Read {
            basecall: Vec::new(),
            reference_seq: Vec::new(),
            reference_mapped_to,
            filename,
            hr_detect_out: String::new(),
            hr_eventalign_out: String::new(),
            read_id,
            read_id_fetch,
            scalings: PoreParameters::default(),
            events: Vec::new(),
            raw: Vec::new(),
            ref_to_query: m.ref_to_query,
            query_to_ref: m.query_to_ref,
            ref_to_del: m.ref_to_del,
            event_alignment: Vec::new(),
            ref_start: m.ref_start,
            ref_end: m.ref_end,
            is_reverse: false,
            strand: "fwd",
            qc_passed: false,
            signal_start_coord,
            signal_length,
            signal_trim,
            ref_coord_to_ap: BTreeMap::new(),
            ref_coord_to_calls: BTreeMap::new(),
            query_index_to_calls: BTreeMap::new(),
            pod5_batch,
            pod5_row,
            missing,
            ref_mismatch: false,
            record,
        };
        let Some(contig) = reference.get(&r.reference_mapped_to) else {
            r.ref_mismatch = true;
            return r;
        };
        let cb = contig.as_bytes();
        let s = (r.ref_start as usize).min(cb.len());
        let e = (r.ref_start as usize + (r.ref_end - r.ref_start) as usize).min(cb.len());
        r.reference_seq = cb[s..e].to_vec();
        r.basecall = query_sequence(&r.record).into_bytes();
        if r.record.is_reverse() {
            r.basecall = reverse_complement(std::str::from_utf8(&r.basecall).unwrap()).into_bytes();
            r.reference_seq = reverse_complement(std::str::from_utf8(&r.reference_seq).unwrap()).into_bytes();
            r.is_reverse = true;
            r.strand = "rev";
        }
        r
    }

    pub fn add_signal(&mut self, kmer: &[u8], ref_pos: u32, query_idx: u32, ref_idx: u32, sig: f64, quality: i32) {
        self.ref_coord_to_ap
            .entry(ref_pos)
            .or_insert_with(|| AlignedPosition {
                kmer: kmer[..9].try_into().unwrap(),
                query_idx,
                ref_idx,
                signal: Vec::new(),
                quality: quality as f64,
            })
            .signal
            .push(sig);
    }

    /// Aligned positions in strand order (reference order for fwd, reversed for rev).
    pub fn positions(&self) -> Box<dyn Iterator<Item = (&u32, &AlignedPosition)> + '_> {
        if self.strand == "fwd" {
            Box::new(self.ref_coord_to_ap.iter())
        } else {
            Box::new(self.ref_coord_to_ap.iter().rev())
        }
    }

    pub fn write_mod_bam_tag(&mut self) {
        let mut existing_mm = String::new();
        if let Ok(Aux::String(s)) = self.record.aux(b"MM") {
            existing_mm = s.to_string();
            let _ = self.record.remove_aux(b"MM");
        }
        let mut field_brdu = String::from("N+b?");
        let mut field_edu = String::from("N+e?");
        let mut brdu = Vec::with_capacity(self.query_index_to_calls.len());
        let mut edu = Vec::with_capacity(self.query_index_to_calls.len());
        let mut prev: u32 = 0;
        for (&q, &(e, b)) in &self.query_index_to_calls {
            let delta = q.wrapping_sub(prev);
            field_brdu.push(',');
            field_brdu.push_str(&delta.to_string());
            field_edu.push(',');
            field_edu.push_str(&delta.to_string());
            prev = q + 1;
            edu.push((e * 255.0) as u8);
            brdu.push((b * 255.0) as u8);
        }
        let mm = format!("{existing_mm}{field_brdu};{field_edu};");
        self.record.push_aux(b"MM", Aux::String(&mm)).unwrap();
        let mut probs: Vec<u8> = Vec::new();
        if let Some(v) = aux_b_ints(&self.record, b"ML") {
            probs.extend(v.iter().map(|&x| x as u8));
            let _ = self.record.remove_aux(b"ML");
        }
        probs.extend_from_slice(&brdu);
        probs.extend_from_slice(&edu);
        self.record.push_aux(b"ML", Aux::ArrayU8(AuxArray::from(&probs[..]))).unwrap();
    }
}

/// Dorado signal slicing (ns/ts tags, plus sp for split reads), as in pod5_getSignal/fast5_getSignal.
pub fn trim_dorado(r: &mut Read) {
    if r.signal_length > 0 {
        let (start, end) = if r.read_id != r.read_id_fetch {
            (r.signal_start_coord + r.signal_trim, r.signal_start_coord + r.signal_length)
        } else {
            (r.signal_trim, r.signal_length)
        };
        let (start, end) = (start as i32 as usize, end as i32 as usize);
        let s = start.min(r.raw.len());
        r.raw.drain(..s);
        r.raw.truncate(end.wrapping_sub(start));
    }
}
