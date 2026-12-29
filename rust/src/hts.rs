//! Pure-Rust BAM/SAM I/O via `noodles-bam`, `noodles-sam`, and `noodles-bgzf` (with `zlib-rs`).

use bstr::{BStr, BString, ByteSlice};
use flate2 as _;
use noodles_bam as bam;
use noodles_bgzf as bgzf;
use noodles_core::Position;
use noodles_sam as sam;
use noodles_sam::alignment::io::Write as SamAlignmentWrite;
use noodles_sam::alignment::record::cigar::op::Kind;
use noodles_sam::alignment::record::data::field::Tag;
use noodles_sam::alignment::record_buf::data::field::value::Array;
use noodles_sam::alignment::record_buf::data::field::Value;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::num::NonZeroUsize;

pub use noodles_sam::alignment::RecordBuf as Record;
pub use noodles_sam::Header;

/// Dense replacement for C++ std::map<unsigned, T> coordinate maps; keys are small and dense.
#[derive(Clone, Default)]
pub struct DenseMap<T: Copy + Default> {
    vals: Vec<T>,
    present: Vec<bool>,
}

impl<T: Copy + Default> DenseMap<T> {
    #[inline]
    pub fn insert(&mut self, k: usize, v: T) {
        if k >= self.vals.len() {
            self.vals.resize(k + 1, T::default());
            self.present.resize(k + 1, false);
        }
        self.vals[k] = v;
        self.present[k] = true;
    }
    #[inline]
    pub fn contains(&self, k: usize) -> bool {
        k < self.present.len() && self.present[k]
    }
    #[inline]
    pub fn at(&self, k: usize) -> T {
        if !self.contains(k) {
            crate::common::fail("terminate called after throwing an instance of 'std::out_of_range'\n  what():  map::at");
        }
        self.vals[k]
    }
    #[inline]
    pub fn get_or_insert_default(&mut self, k: usize) -> T {
        if !self.contains(k) {
            self.insert(k, T::default());
        }
        self.vals[k]
    }
}

/// Reader that transparently reads BGZF BAM (multi-threaded) or plain SAM from a file path or `-` (stdin).
enum ReaderInner {
    Bam(bam::io::Reader<bgzf::io::MultithreadedReader<Box<dyn Read + Send>>>),
    Sam(sam::io::Reader<Box<dyn BufRead + Send>>),
}

pub struct BamReader {
    inner: ReaderInner,
    header: Header,
}

impl BamReader {
    pub fn open(path: &str, threads: usize) -> io::Result<Self> {
        let raw: Box<dyn Read + Send> = if path == "-" {
            Box::new(io::stdin())
        } else {
            Box::new(File::open(path)?)
        };
        let mut br = BufReader::with_capacity(256 * 1024, raw);
        let peek = br.fill_buf()?;
        let is_gzip = peek.len() >= 2 && peek[0] == 0x1f && peek[1] == 0x8b;
        if is_gzip {
            let workers = NonZeroUsize::new(threads.clamp(1, 8)).unwrap();
            let bgzf_r = bgzf::io::MultithreadedReader::with_worker_count(workers, Box::new(br) as Box<dyn Read + Send>);
            let mut r = bam::io::Reader::from(bgzf_r);
            let header = r.read_header()?;
            Ok(Self { inner: ReaderInner::Bam(r), header })
        } else {
            let mut r = sam::io::Reader::new(Box::new(br) as Box<dyn BufRead + Send>);
            let header = r.read_header()?;
            Ok(Self { inner: ReaderInner::Sam(r), header })
        }
    }

    pub fn header(&self) -> &Header {
        &self.header
    }

    pub fn target_names(&self) -> Vec<String> {
        target_names(&self.header)
    }

    /// Reads the next record into `rec`. Returns `Ok(true)` if a record was read, `Ok(false)` at EOF.
    pub fn read_record(&mut self, rec: &mut Record) -> io::Result<bool> {
        let n = match &mut self.inner {
            ReaderInner::Bam(r) => r.read_record_buf(&self.header, rec)?,
            ReaderInner::Sam(r) => r.read_record_buf(&self.header, rec)?,
        };
        Ok(n != 0)
    }
}

pub struct BamWriter {
    writer: bam::io::Writer<bgzf::io::MultithreadedWriter<File>>,
    header: Header,
}

impl BamWriter {
    pub fn create(path: &str, header: &Header, threads: usize) -> io::Result<Self> {
        let f = File::create(path)?;
        let workers = NonZeroUsize::new(threads.clamp(1, 8)).unwrap();
        let bgzf_w = bgzf::io::MultithreadedWriter::with_worker_count(workers, f);
        let mut writer = bam::io::Writer::from(bgzf_w);
        writer.write_header(header)?;
        Ok(Self { writer, header: header.clone() })
    }

    pub fn write(&mut self, rec: &Record) -> io::Result<()> {
        self.writer.write_alignment_record(&self.header, rec)
    }

    pub fn finish(self) -> io::Result<()> {
        let mut inner = self.writer.into_inner();
        inner.try_finish()?;
        inner.flush()?;
        Ok(())
    }
}

pub fn open_bam(path: &str, threads: usize) -> BamReader {
    BamReader::open(path, threads).unwrap_or_else(|_| crate::data_io::io_fail(path))
}

pub fn target_names(header: &Header) -> Vec<String> {
    header
        .reference_sequences()
        .keys()
        .map(|k| String::from_utf8_lossy(k.as_ref()).into_owned())
        .collect()
}

#[inline]
pub fn qname(rec: &Record) -> &[u8] {
    rec.name().map(|n: &BStr| n.as_bytes()).unwrap_or(&[])
}

#[inline]
pub fn tid(rec: &Record) -> i32 {
    rec.reference_sequence_id().map(|id| id as i32).unwrap_or(-1)
}

/// 0-based alignment start position (matching htslib `record.pos()`, or -1 when unmapped).
#[inline]
pub fn pos0(rec: &Record) -> i32 {
    rec.alignment_start().map(|p: Position| usize::from(p) as i32 - 1).unwrap_or(-1)
}

#[inline]
pub fn mapq(rec: &Record) -> u8 {
    rec.mapping_quality().map(u8::from).unwrap_or(255)
}

#[inline]
pub fn is_reverse(rec: &Record) -> bool {
    rec.flags().is_reverse_complemented()
}

#[inline]
pub fn seq_len(rec: &Record) -> usize {
    rec.sequence().len()
}

pub struct CigarMaps {
    pub ref_to_query: DenseMap<u32>,
    pub query_to_ref: DenseMap<u32>,
    pub ref_to_del: DenseMap<bool>,
    pub ref_start: i32,
    pub ref_end: i32,
}

pub fn parse_cigar(record: &Record) -> CigarMaps {
    let mut m = CigarMaps {
        ref_to_query: DenseMap::default(),
        query_to_ref: DenseMap::default(),
        ref_to_del: DenseMap::default(),
        ref_start: pos0(record),
        ref_end: 0,
    };
    let mut qpos: u32 = 0;
    let mut rpos: i32 = 0;
    let ops_slice = record.cigar().as_ref();
    let rev = is_reverse(record);
    let n = ops_slice.len();
    for idx in 0..n {
        let op = ops_slice[if rev { n - 1 - idx } else { idx }];
        let ol = op.len() as i32;
        match op.kind() {
            Kind::Match | Kind::SequenceMatch | Kind::SequenceMismatch => {
                for j in rpos..rpos + ol {
                    m.ref_to_query.insert(j as usize, qpos);
                    m.query_to_ref.insert(qpos as usize, j as u32);
                    m.ref_to_del.insert(j as usize, false);
                    qpos += 1;
                }
                rpos += ol;
            }
            Kind::Deletion | Kind::Skip => {
                for j in rpos..rpos + ol {
                    m.ref_to_query.insert(j as usize, qpos);
                    m.query_to_ref.insert(qpos as usize, j as u32);
                    m.ref_to_del.insert(j as usize, true);
                }
                rpos += ol;
            }
            Kind::SoftClip | Kind::Insertion => {
                for j in rpos..rpos + ol {
                    m.ref_to_query.insert(j as usize, qpos);
                    m.query_to_ref.insert(qpos as usize, j as u32);
                    m.ref_to_del.insert(j as usize, false);
                    qpos += 1;
                }
            }
            _ => {}
        }
    }
    m.ref_end = m.ref_start + rpos;
    m
}

/// (refStart, refEnd) in 0-based half-open reference coordinates.
pub fn ref_span(record: &Record) -> (i32, i32) {
    let mut rpos = 0i32;
    for op in record.cigar().as_ref() {
        if matches!(
            op.kind(),
            Kind::Match | Kind::SequenceMatch | Kind::SequenceMismatch | Kind::Deletion | Kind::Skip
        ) {
            rpos += op.len() as i32;
        }
    }
    let start = pos0(record);
    (start, start + rpos)
}

pub fn query_sequence(record: &Record) -> Vec<u8> {
    let raw = record.sequence().as_ref();
    let mut out = Vec::with_capacity(raw.len());
    for &b in raw {
        let u = b.to_ascii_uppercase();
        if !matches!(u, b'A' | b'C' | b'G' | b'T' | b'N') {
            crate::common::fail("terminate called after throwing an instance of 'ParsingError'\n  what():  Parsing error reading BAM file.");
        }
        out.push(u);
    }
    out
}

#[inline]
fn make_tag(tag: &[u8; 2]) -> Tag {
    Tag::new(tag[0], tag[1])
}

pub fn aux_int(record: &Record, tag: &[u8; 2]) -> Option<i64> {
    let v = record.data().get(&make_tag(tag))?;
    Some(match v {
        Value::Int8(x) => *x as i64,
        Value::UInt8(x) => *x as i64,
        Value::Int16(x) => *x as i64,
        Value::UInt16(x) => *x as i64,
        Value::Int32(x) => *x as i64,
        Value::UInt32(x) => *x as i64,
        Value::Float(x) => *x as i64,
        _ => 0,
    })
}

pub fn aux_str(record: &Record, tag: &[u8; 2]) -> Option<String> {
    let v = record.data().get(&make_tag(tag))?;
    Some(match v {
        Value::String(s) => String::from_utf8_lossy(s.as_ref()).into_owned(),
        _ => String::new(),
    })
}

pub fn aux_b_ints(record: &Record, tag: &[u8; 2]) -> Option<Vec<i64>> {
    let v = record.data().get(&make_tag(tag))?;
    let out = match v {
        Value::Array(Array::UInt8(a)) => a.iter().map(|&x| x as i64).collect(),
        Value::Array(Array::Int8(a)) => a.iter().map(|&x| x as i64).collect(),
        Value::Array(Array::UInt16(a)) => a.iter().map(|&x| x as i64).collect(),
        Value::Array(Array::Int16(a)) => a.iter().map(|&x| x as i64).collect(),
        Value::Array(Array::UInt32(a)) => a.iter().map(|&x| x as i64).collect(),
        Value::Array(Array::Int32(a)) => a.iter().map(|&x| x as i64).collect(),
        Value::Array(Array::Float(a)) => a.iter().map(|&x| x as i64).collect(),
        _ => Vec::new(),
    };
    Some(out)
}

/// Dorado move table (`mv:B:c,stride,m0,m1,...`): returns `(stride, moves_slice)` if present and valid.
pub fn aux_move_table(record: &Record) -> Option<(usize, &[i8])> {
    match record.data().get(&make_tag(b"mv"))? {
        Value::Array(Array::Int8(a)) if a.len() >= 2 && a[0] > 0 => Some((a[0] as usize, &a[1..])),
        _ => None,
    }
}

/// Appends DNAscent's `N+b?;N+e?;` MM/ML tags onto `record` without per-base String allocations.
pub fn append_mod_bam_tags(record: &mut Record, calls: &[(u32, f64, f64)]) {
    use std::fmt::Write as _;
    let mm_tag = make_tag(b"MM");
    let ml_tag = make_tag(b"ML");

    let mut mm = match record.data().get(&mm_tag) {
        Some(Value::String(s)) => String::from_utf8_lossy(s.as_ref()).into_owned(),
        _ => String::new(),
    };
    let n = calls.len();
    let mut field_brdu = String::with_capacity(n * 3 + 8);
    let mut field_edu = String::with_capacity(n * 3 + 8);
    field_brdu.push_str("N+b?");
    field_edu.push_str("N+e?");
    let mut brdu = Vec::with_capacity(n);
    let mut edu = Vec::with_capacity(n);
    let mut prev: u32 = 0;
    for &(q, e, b) in calls {
        let delta = q.wrapping_sub(prev);
        let _ = write!(field_brdu, ",{delta}");
        let _ = write!(field_edu, ",{delta}");
        prev = q + 1;
        edu.push((e * 255.0) as u8);
        brdu.push((b * 255.0) as u8);
    }
    mm.push_str(&field_brdu);
    mm.push(';');
    mm.push_str(&field_edu);
    mm.push(';');
    record.data_mut().insert(mm_tag, Value::String(BString::from(mm)));

    let mut probs: Vec<u8> = match record.data().get(&ml_tag) {
        Some(Value::Array(Array::UInt8(v))) => v.clone(),
        Some(_) => aux_b_ints(record, b"ML").unwrap_or_default().into_iter().map(|x| x as u8).collect(),
        None => Vec::with_capacity(n * 2),
    };
    probs.extend_from_slice(&brdu);
    probs.extend_from_slice(&edu);
    record.data_mut().insert(ml_tag, Value::Array(Array::UInt8(probs)));
}
