//! Native pod5 reader: footer flatbuffer -> embedded Arrow IPC tables, VBZ (zstd + svb16) signal.
//! Open readers are cached per thread, so a pod5 file is opened once per worker instead of once per read.

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Int16Type, UInt32Type, UInt64Type};
use arrow_array::{Array, RecordBatch};
use arrow_ipc::reader::FileReader;
use arrow_schema::DataType;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::rc::Rc;

const SIGNATURE: [u8; 8] = [0x8b, b'P', b'O', b'D', b'\r', b'\n', 0x1a, b'\n'];

/// A window [base, base+len) of a file, seen as its own file.
struct SubFile {
    f: File,
    base: u64,
    len: u64,
    pos: u64,
}

impl Read for SubFile {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let left = self.len.saturating_sub(self.pos) as usize;
        let n = buf.len().min(left);
        if n == 0 {
            return Ok(0);
        }
        self.f.seek(SeekFrom::Start(self.base + self.pos))?;
        let r = self.f.read(&mut buf[..n])?;
        self.pos += r as u64;
        Ok(r)
    }
}

impl Seek for SubFile {
    fn seek(&mut self, p: SeekFrom) -> std::io::Result<u64> {
        let np = match p {
            SeekFrom::Start(x) => x as i64,
            SeekFrom::End(x) => self.len as i64 + x,
            SeekFrom::Current(x) => self.pos as i64 + x,
        };
        if np < 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "seek before start"));
        }
        self.pos = np as u64;
        Ok(self.pos)
    }
}

fn u16_at(b: &[u8], p: usize) -> u16 {
    u16::from_le_bytes([b[p], b[p + 1]])
}
fn u32_at(b: &[u8], p: usize) -> u32 {
    u32::from_le_bytes(b[p..p + 4].try_into().unwrap())
}
fn i64_at(b: &[u8], p: usize) -> i64 {
    i64::from_le_bytes(b[p..p + 8].try_into().unwrap())
}
/// Position of field `i` in the flatbuffer table at `t`, if present.
fn fb_field(b: &[u8], t: usize, i: usize) -> Option<usize> {
    let vt = (t as i64 - i32::from_le_bytes(b[t..t + 4].try_into().unwrap()) as i64) as usize;
    let vsize = u16_at(b, vt) as usize;
    if 4 + 2 * i >= vsize {
        return None;
    }
    match u16_at(b, vt + 4 + 2 * i) {
        0 => None,
        o => Some(t + o as usize),
    }
}

fn bad_pod5(path: &str, what: &str) -> ! {
    eprintln!("Failed to open file {path}: {what}");
    crate::common::fail("terminate called after throwing an instance of 'BadPod5Field'\n  what():  pod5 field could not be opened.")
}

/// (offset, length) of the embedded reads (content type 0) and signal (1) tables.
fn embedded_tables(f: &mut File, path: &str) -> [(u64, u64); 2] {
    let size = f.metadata().map(|m| m.len()).unwrap_or(0);
    if size < 64 {
        bad_pod5(path, "file too small");
    }
    let mut tail = [0u8; 32];
    f.seek(SeekFrom::Start(size - 32)).unwrap();
    f.read_exact(&mut tail).unwrap();
    if tail[24..32] != SIGNATURE {
        bad_pod5(path, "missing pod5 signature");
    }
    let flen = i64_at(&tail, 0) as u64;
    let mut fb = vec![0u8; flen as usize];
    f.seek(SeekFrom::Start(size - 32 - flen)).unwrap();
    f.read_exact(&mut fb).unwrap();
    let root = u32_at(&fb, 0) as usize;
    let cp = fb_field(&fb, root, 3).unwrap_or_else(|| bad_pod5(path, "footer has no contents"));
    let v = cp + u32_at(&fb, cp) as usize;
    let n = u32_at(&fb, v) as usize;
    let mut out = [(0u64, 0u64); 2];
    let mut found = [false; 2];
    for e in 0..n {
        let ep = v + 4 + 4 * e;
        let t = ep + u32_at(&fb, ep) as usize;
        let off = fb_field(&fb, t, 0).map(|p| i64_at(&fb, p)).unwrap_or(0) as u64;
        let len = fb_field(&fb, t, 1).map(|p| i64_at(&fb, p)).unwrap_or(0) as u64;
        let ct = fb_field(&fb, t, 3).map(|p| u16_at(&fb, p)).unwrap_or(0) as usize;
        if ct < 2 {
            out[ct] = (off, len);
            found[ct] = true;
        }
    }
    if !found[0] || !found[1] {
        bad_pod5(path, "missing reads or signal table");
    }
    out
}

fn open_table(path: &str, (base, len): (u64, u64)) -> FileReader<SubFile> {
    let f = File::open(path).unwrap_or_else(|e| bad_pod5(path, &e.to_string()));
    FileReader::try_new(SubFile { f, base, len, pos: 0 }, None).unwrap_or_else(|e| bad_pod5(path, &e.to_string()))
}

/// Row count of the first record batch, from the Arrow footer and its message header only. As in
/// libpod5, every signal batch but the last has this many rows. Reading every batch's header
/// instead made the kernel read ahead through the whole file, minutes per file on NFS.
fn first_batch_rows(path: &str, (base, len): (u64, u64)) -> u64 {
    let mut f = SubFile { f: File::open(path).unwrap(), base, len, pos: 0 };
    let mut t = [0u8; 10];
    f.seek(SeekFrom::End(-10)).unwrap();
    f.read_exact(&mut t).unwrap();
    let flen = arrow_ipc::reader::read_footer_length(t).unwrap_or_else(|e| bad_pod5(path, &e.to_string()));
    let mut fb = vec![0u8; flen];
    f.seek(SeekFrom::End(-10 - flen as i64)).unwrap();
    f.read_exact(&mut fb).unwrap();
    let footer = arrow_ipc::root_as_footer(&fb).unwrap_or_else(|e| bad_pod5(path, &e.to_string()));
    let blocks = footer.recordBatches().map(|b| b.iter().copied().collect::<Vec<_>>()).unwrap_or_default();
    blocks
        .first()
        .map(|b| {
            let mut meta = vec![0u8; b.metaDataLength() as usize];
            f.seek(SeekFrom::Start(b.offset() as u64)).unwrap();
            f.read_exact(&mut meta).unwrap();
            let start = if meta[..4] == [0xff; 4] { 8 } else { 4 };
            let msg = arrow_ipc::root_as_message(&meta[start..]).unwrap_or_else(|e| bad_pod5(path, &e.to_string()));
            msg.header_as_record_batch().map(|r| r.length() as u64).unwrap_or(0)
        })
        .unwrap_or(0)
}

pub struct Pod5 {
    path: String,
    reads: FileReader<SubFile>,
    signal: FileReader<SubFile>,
    signal_batch_rows: u64,
    reads_cache: Option<(usize, RecordBatch)>,
    signal_cache: Option<(usize, RecordBatch)>,
}

fn column<'a>(b: &'a RecordBatch, name: &str, path: &str) -> &'a dyn Array {
    b.column_by_name(name).unwrap_or_else(|| bad_pod5(path, &format!("missing column {name}"))).as_ref()
}

impl Pod5 {
    pub fn open(path: &str) -> Pod5 {
        let mut f = File::open(path).unwrap_or_else(|e| bad_pod5(path, &e.to_string()));
        let [rt, st] = embedded_tables(&mut f, path);
        Pod5 {
            path: path.to_string(),
            reads: open_table(path, rt),
            signal: open_table(path, st),
            signal_batch_rows: first_batch_rows(path, st),
            reads_cache: None,
            signal_cache: None,
        }
    }

    pub fn read_batch_count(&self) -> usize {
        self.reads.num_batches()
    }

    fn reads_batch(&mut self, i: usize) -> &RecordBatch {
        if self.reads_cache.as_ref().map(|c| c.0) != Some(i) {
            if self.reads.set_index(i).is_err() {
                bad_pod5(&self.path, "batch index out of range");
            }
            let b = self.reads.next().unwrap().unwrap_or_else(|e| bad_pod5(&self.path, &e.to_string()));
            self.reads_cache = Some((i, b));
        }
        &self.reads_cache.as_ref().unwrap().1
    }

    fn signal_batch(&mut self, i: usize) -> &RecordBatch {
        if self.signal_cache.as_ref().map(|c| c.0) != Some(i) {
            self.signal.set_index(i).unwrap();
            let b = self.signal.next().unwrap().unwrap_or_else(|e| bad_pod5(&self.path, &e.to_string()));
            self.signal_cache = Some((i, b));
        }
        &self.signal_cache.as_ref().unwrap().1
    }

    /// "readID\tbatch\trow" for every read, like pod5_extract_readIDs.
    pub fn read_ids(&mut self) -> Vec<String> {
        let mut out = Vec::new();
        for bi in 0..self.read_batch_count() {
            let path = self.path.clone();
            let b = self.reads_batch(bi);
            let ids = column(b, "read_id", &path).as_fixed_size_binary();
            for row in 0..b.num_rows() {
                out.push(format!("{}\t{}\t{}", format_uuid(ids.value(row)), bi, row));
            }
        }
        out
    }

    /// Calibrated signal in pA: ((float)sample + (float)offset) * (float)scale.
    pub fn signal_pa(&mut self, batch: usize, row: usize) -> Vec<f64> {
        let path = self.path.clone();
        let b = self.reads_batch(batch);
        if row >= b.num_rows() {
            eprintln!("Failed to get read {row}");
            bad_pod5(&path, "row out of range");
        }
        let off = column(b, "calibration_offset", &path).as_primitive::<Float32Type>().value(row);
        let scale = column(b, "calibration_scale", &path).as_primitive::<Float32Type>().value(row);
        let rows: Vec<u64> = column(b, "signal", &path).as_list::<i32>().value(row).as_primitive::<UInt64Type>().values().to_vec();
        let mut samples: Vec<i16> = Vec::new();
        for r in rows {
            if self.signal_batch_rows == 0 {
                bad_pod5(&path, "no signal rows");
            }
            let bi = (r / self.signal_batch_rows) as usize;
            let local = (r % self.signal_batch_rows) as usize;
            if bi >= self.signal.num_batches() {
                bad_pod5(&path, "signal row out of range");
            }
            let sb = self.signal_batch(bi);
            if local >= sb.num_rows() {
                bad_pod5(&path, "signal row out of range");
            }
            let sig = column(sb, "signal", &path);
            match sig.data_type() {
                DataType::LargeBinary => {
                    let n = column(sb, "samples", &path).as_primitive::<UInt32Type>().value(local) as usize;
                    vbz_decode(sig.as_binary::<i64>().value(local), n, &mut samples, &path);
                }
                DataType::LargeList(_) => {
                    samples.extend_from_slice(sig.as_list::<i64>().value(local).as_primitive::<Int16Type>().values());
                }
                t => bad_pod5(&path, &format!("unsupported signal type {t}")),
            }
        }
        samples.iter().map(|&s| ((s as f32 + off) * scale) as f64).collect()
    }
}

fn format_uuid(b: &[u8]) -> String {
    let h: String = b.iter().map(|x| format!("{x:02x}")).collect();
    format!("{}-{}-{}-{}-{}", &h[0..8], &h[8..12], &h[12..16], &h[16..20], &h[20..32])
}

/// zstd, then svb16 with 1-bit keys, zigzag and delta coding.
fn vbz_decode(comp: &[u8], n: usize, out: &mut Vec<i16>, path: &str) {
    let raw = zstd::bulk::decompress(comp, 2 * n + (n + 7) / 8 + 16).unwrap_or_else(|e| bad_pod5(path, &e.to_string()));
    let nkeys = (n + 7) / 8;
    let (keys, data) = raw.split_at(nkeys);
    let mut p = 0usize;
    let mut prev: u16 = 0;
    out.reserve(n);
    for i in 0..n {
        let v = if (keys[i >> 3] >> (i & 7)) & 1 == 1 {
            let v = u16::from_le_bytes([data[p], data[p + 1]]);
            p += 2;
            v
        } else {
            let v = data[p] as u16;
            p += 1;
            v
        };
        let z = (v >> 1) ^ (0u16.wrapping_sub(v & 1));
        prev = prev.wrapping_add(z);
        out.push(prev as i16);
    }
}

thread_local! {
    static OPEN: RefCell<HashMap<String, Rc<RefCell<Pod5>>>> = RefCell::new(HashMap::new());
}

/// The calling thread's open reader for `path`.
pub fn with_file<T>(path: &str, f: impl FnOnce(&mut Pod5) -> T) -> T {
    let h = OPEN.with(|m| {
        let mut m = m.borrow_mut();
        if m.len() > 8 && !m.contains_key(path) {
            m.clear();
        }
        m.entry(path.to_string()).or_insert_with(|| Rc::new(RefCell::new(Pod5::open(path)))).clone()
    });
    let mut g = h.borrow_mut();
    f(&mut g)
}

/// pod5_getSignal: fills r.raw and applies Dorado ns/ts/sp trimming.
pub fn get_signal(r: &mut crate::reads::Read) {
    let (batch, row) = (r.pod5_batch, r.pod5_row);
    let path = r.filename.clone();
    r.raw = with_file(&path, |p| p.signal_pa(batch, row));
    if r.raw.is_empty() {
        eprintln!("Empty signal found in pod5 file.");
        eprintln!("   ReadID: {}", r.read_id);
        eprintln!("   Filename: {}", r.filename);
        eprintln!("   Pod5 batch: {}", r.pod5_batch);
        eprintln!("   Pod5 row: {}", r.pod5_row);
        std::process::exit(1);
    }
    crate::reads::trim_dorado(r);
}

#[cfg(test)]
mod tests {
    #[test]
    fn svb16_roundtrip() {
        // values 3, -2 (zigzag 6, 3 -> deltas 6 then 3... ) encoded by hand
        let samples: Vec<i16> = vec![3, 1, 300, -5];
        let mut keys = 0u8;
        let mut data = Vec::new();
        let mut prev = 0i16;
        for (i, &s) in samples.iter().enumerate() {
            let d = s.wrapping_sub(prev) as u16;
            prev = s;
            let z = (d << 1) ^ (0u16.wrapping_sub(d >> 15));
            if z > 0xff {
                keys |= 1 << i;
                data.extend_from_slice(&z.to_le_bytes());
            } else {
                data.push(z as u8);
            }
        }
        let raw = [vec![keys], data].concat();
        let comp = zstd::bulk::compress(&raw, 1).unwrap();
        let mut out = Vec::new();
        super::vbz_decode(&comp, samples.len(), &mut out, "test");
        assert_eq!(out, samples);
    }
}
