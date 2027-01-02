use crate::common::reverse_complement;
use crate::data_io::{base_index, IndexEntry};
use crate::hts::{append_mod_bam_tags, aux_int, aux_str, is_reverse, parse_cigar, qname, query_sequence, tid, DenseMap, Record};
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

fn bases_index(bases: &[u8]) -> u32 {
    let mut r = 0u32;
    for &b in bases {
        r = r * 4 + base_index(b);
    }
    r + 1
}

pub struct AlignedPosition<'a> {
    pub coord: u32,
    pub kmer: [u8; 9],
    pub query_idx: u32,
    pub ref_idx: u32,
    pub signal: &'a [f32],
}

impl AlignedPosition<'_> {
    pub fn core_index(&self) -> u32 {
        bases_index(&self.kmer[2..7])
    }
    pub fn residual_index(&self) -> u32 {
        bases_index(&[self.kmer[0], self.kmer[1], self.kmer[7], self.kmer[8]])
    }
}

#[derive(Default)]
pub struct AlignedPositions {
    base: u32,
    kept: Vec<u8>,
    meta: Vec<([u8; 9], u32, u32)>,
    signal: Vec<f32>,
    present: usize,
}

impl AlignedPositions {
    fn add(&mut self, base: u32, span: usize, kmer: &[u8], coord: u32, query_idx: u32, ref_idx: u32, sig: f64) {
        if self.kept.is_empty() {
            self.base = base;
            self.kept = vec![0; span];
            self.meta = vec![([0; 9], 0, 0); span];
            self.signal = vec![0.0; span * RAWDEPTH];
        }
        let slot = (coord - self.base) as usize;
        if slot >= self.kept.len() {
            return;
        }
        let n = self.kept[slot] as usize;
        if n == 0 {
            self.meta[slot] = (kmer[..9].try_into().unwrap(), query_idx, ref_idx);
            self.present += 1;
        }
        if n < RAWDEPTH {
            self.signal[slot * RAWDEPTH + n] = sig as f32;
            self.kept[slot] = (n + 1) as u8;
        }
    }

    fn add_slice(&mut self, base: u32, span: usize, kmer: &[u8], coord: u32, query_idx: u32, ref_idx: u32, raw: &[f64], shift: f64, scale: f64) {
        if self.kept.is_empty() {
            self.base = base;
            self.kept = vec![0; span];
            self.meta = vec![([0; 9], 0, 0); span];
            self.signal = vec![0.0; span * RAWDEPTH];
        }
        let slot = (coord - self.base) as usize;
        if slot >= self.kept.len() {
            return;
        }
        let mut n = self.kept[slot] as usize;
        if n == 0 && !raw.is_empty() {
            self.meta[slot] = (kmer[..9].try_into().unwrap(), query_idx, ref_idx);
            self.present += 1;
        }
        let take = raw.len().min(RAWDEPTH - n);
        if take > 0 {
            let dst = &mut self.signal[slot * RAWDEPTH + n..slot * RAWDEPTH + n + take];
            for (d, &v) in dst.iter_mut().zip(&raw[..take]) {
                *d = ((v - shift) / scale) as f32;
            }
            n += take;
            self.kept[slot] = n as u8;
        }
    }

    pub fn len(&self) -> usize {
        self.present
    }

    fn get(&self, slot: usize) -> Option<AlignedPosition<'_>> {
        if self.kept[slot] == 0 {
            return None;
        }
        let (kmer, query_idx, ref_idx) = self.meta[slot];
        Some(AlignedPosition {
            coord: self.base + slot as u32,
            kmer,
            query_idx,
            ref_idx,
            signal: &self.signal[slot * RAWDEPTH..(slot + 1) * RAWDEPTH],
        })
    }
}

pub enum ReadSource<'a> {
    Index(&'a HashMap<String, IndexEntry>),
    Pod5Dir {
        dir: &'a str,
        compact: &'a crate::pod5::CompactPod5Index,
    },
}

impl<'a> ReadSource<'a> {
    pub fn lookup(&self, read_id: &str, record: &Record) -> Option<(String, usize, usize)> {
        match self {
            ReadSource::Index(idx) => idx.get(read_id).map(|e| (e.filepath.clone(), e.batch_index, e.row_index)),
            ReadSource::Pod5Dir { dir, compact } => {
                if let Some(u) = crate::pod5::parse_uuid(read_id) {
                    if let Some(&(fi, bi, row)) = compact.map.get(&u) {
                        return Some((compact.files[fi as usize].clone(), bi as usize, row as usize));
                    }
                }
                if let Some(fname) = aux_str(record, b"fn") {
                    if !fname.is_empty() {
                        let p = std::path::Path::new(dir).join(&fname);
                        if p.exists() {
                            let ps = p.to_string_lossy().into_owned();
                            if let Some((bi, row)) = crate::pod5::resolve_read_in_file(&ps, read_id) {
                                return Some((ps, bi, row));
                            }
                        }
                    }
                }
                None
            }
        }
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
    pub ref_coord_to_ap: AlignedPositions,
    pub ref_coord_to_calls: BTreeMap<u32, (f64, f64)>,
    pub pod5_batch: usize,
    pub pod5_row: usize,
    pub missing: bool,
    pub ref_mismatch: bool,
}

impl Read {
    pub fn new(record: Record, target_names: &[String], index: &HashMap<String, IndexEntry>, reference: &HashMap<String, String>) -> Read {
        Self::new_from_source(record, target_names, &ReadSource::Index(index), reference)
    }

    pub fn new_from_source(record: Record, target_names: &[String], source: &ReadSource<'_>, reference: &HashMap<String, String>) -> Read {
        let read_id = String::from_utf8_lossy(qname(&record)).into_owned();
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
        let t = tid(&record);
        let reference_mapped_to = if t >= 0 && (t as usize) < target_names.len() {
            target_names[t as usize].clone()
        } else {
            String::new()
        };
        let (filename, pod5_batch, pod5_row, missing) = match source.lookup(&read_id_fetch, &record) {
            Some((f, b, row)) => (f, b, row, false),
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
            ref_coord_to_ap: AlignedPositions::default(),
            ref_coord_to_calls: BTreeMap::new(),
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
        let s = (r.ref_start.max(0) as usize).min(cb.len());
        let e = (r.ref_end.max(0) as usize).min(cb.len());
        r.reference_seq = cb[s..e].to_vec();
        r.basecall = query_sequence(&r.record);
        if is_reverse(&r.record) {
            r.basecall = reverse_complement(std::str::from_utf8(&r.basecall).unwrap()).into_bytes();
            r.reference_seq = reverse_complement(std::str::from_utf8(&r.reference_seq).unwrap()).into_bytes();
            r.is_reverse = true;
            r.strand = "rev";
        }
        r
    }

    pub fn add_signal(&mut self, kmer: &[u8], ref_pos: u32, query_idx: u32, ref_idx: u32, sig: f64) {
        let span = (self.ref_end - self.ref_start).max(0) as usize;
        self.ref_coord_to_ap.add(self.ref_start as u32, span, kmer, ref_pos, query_idx, ref_idx, sig);
    }

    pub fn add_signal_slice(&mut self, kmer: &[u8], ref_pos: u32, query_idx: u32, ref_idx: u32, raw_lo: usize, raw_hi: usize, shift: f64, scale: f64) {
        let span = (self.ref_end - self.ref_start).max(0) as usize;
        self.ref_coord_to_ap.add_slice(
            self.ref_start as u32,
            span,
            kmer,
            ref_pos,
            query_idx,
            ref_idx,
            &self.raw[raw_lo..raw_hi],
            shift,
            scale,
        );
    }

    pub fn positions(&self) -> Box<dyn Iterator<Item = AlignedPosition<'_>> + '_> {
        let ap = &self.ref_coord_to_ap;
        let slots = 0..ap.kept.len();
        if self.strand == "fwd" {
            Box::new(slots.filter_map(|i| ap.get(i)))
        } else {
            Box::new(slots.rev().filter_map(|i| ap.get(i)))
        }
    }

    /// Writes BrdU and EdU `MM`/`ML` tags from `(query_idx, edu, brdu)` pairs (sorted by `query_idx`).
    pub fn write_mod_bam_calls(&mut self, calls: &mut [(u32, f64, f64)]) {
        calls.sort_unstable_by_key(|c| c.0);
        append_mod_bam_tags(&mut self.record, calls);
    }
}
