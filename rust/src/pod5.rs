//! Native pod5 reader: footer flatbuffer -> embedded Arrow IPC tables, VBZ (zstd + svb16) signal.
//! All threads share one open reader per pod5 file. Reads in genome order jump between all files of a run, so a small
//! cache per thread would open a file again for almost every read, which is slow on network storage.

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, UInt64Type};
use arrow_array::{Array, RecordBatch};
use arrow_ipc::reader::FileReader;
use arrow_schema::DataType;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::os::unix::fs::FileExt;
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

const SIGNATURE: [u8; 8] = [0x8b, b'P', b'O', b'D', b'\r', b'\n', 0x1a, b'\n'];

/// A window [base, base+len) of a file, seen as its own file.
struct SubFile {
    f: Arc<File>,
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
        let r = self.f.read_at(&mut buf[..n], self.base + self.pos)?;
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

fn u16_at(b: &[u8], p: usize, path: &str) -> u16 {
    b.get(p..p + 2)
        .map(|s| u16::from_le_bytes([s[0], s[1]]))
        .unwrap_or_else(|| bad_pod5(path, "truncated pod5 footer"))
}
fn u32_at(b: &[u8], p: usize, path: &str) -> u32 {
    b.get(p..p + 4)
        .map(|s| u32::from_le_bytes(s.try_into().unwrap()))
        .unwrap_or_else(|| bad_pod5(path, "truncated pod5 footer"))
}
fn i64_at(b: &[u8], p: usize, path: &str) -> i64 {
    b.get(p..p + 8)
        .map(|s| i64::from_le_bytes(s.try_into().unwrap()))
        .unwrap_or_else(|| bad_pod5(path, "truncated pod5 footer"))
}
/// Position of field `i` in the flatbuffer table at `t`, if present.
fn fb_field(b: &[u8], t: usize, i: usize, path: &str) -> Option<usize> {
    let rel = i32::from_le_bytes(b.get(t..t + 4)?.try_into().unwrap()) as i64;
    let vt = usize::try_from(t as i64 - rel).ok()?;
    let vsize = u16_at(b, vt, path) as usize;
    if 4 + 2 * i >= vsize {
        return None;
    }
    match u16_at(b, vt + 4 + 2 * i, path) {
        0 => None,
        o => t.checked_add(o as usize).filter(|&p| p < b.len()),
    }
}

fn bad_pod5(path: &str, what: &str) -> ! {
    eprintln!("Failed to open file {path}: {what}");
    crate::common::fail("terminate called after throwing an instance of 'BadPod5Field'\n  what():  pod5 field could not be opened.")
}

/// (offset, length) of the embedded reads (content type 0) and signal (1) tables.
fn embedded_tables(f: &File, path: &str) -> [(u64, u64); 2] {
    let size = f.metadata().map(|m| m.len()).unwrap_or(0);
    if size < 64 {
        bad_pod5(path, "file too small");
    }
    let mut tail = [0u8; 32];
    f.read_exact_at(&mut tail, size - 32).unwrap();
    if tail[24..32] != SIGNATURE {
        bad_pod5(path, "missing pod5 signature");
    }
    let flen_i = i64_at(&tail, 0, path);
    if flen_i <= 0 || flen_i as u64 > size - 32 || flen_i > 64 * 1024 * 1024 {
        bad_pod5(path, "invalid pod5 footer length");
    }
    let flen = flen_i as u64;
    let mut fb = vec![0u8; flen as usize];
    f.read_exact_at(&mut fb, size - 32 - flen).unwrap_or_else(|e| bad_pod5(path, &e.to_string()));
    let root = u32_at(&fb, 0, path) as usize;
    let cp = fb_field(&fb, root, 3, path).unwrap_or_else(|| bad_pod5(path, "footer has no contents"));
    let v = cp.checked_add(u32_at(&fb, cp, path) as usize).unwrap_or_else(|| bad_pod5(path, "bad pod5 contents offset"));
    let n = u32_at(&fb, v, path) as usize;
    let mut out = [(0u64, 0u64); 2];
    let mut found = [false; 2];
    for e in 0..n {
        let ep = v.checked_add(4 + 4 * e).unwrap_or_else(|| bad_pod5(path, "bad pod5 entry offset"));
        let t = ep.checked_add(u32_at(&fb, ep, path) as usize).unwrap_or_else(|| bad_pod5(path, "bad pod5 entry table"));
        let off = fb_field(&fb, t, 0, path).map(|p| i64_at(&fb, p, path)).unwrap_or(0) as u64;
        let len = fb_field(&fb, t, 1, path).map(|p| i64_at(&fb, p, path)).unwrap_or(0) as u64;
        let ct = fb_field(&fb, t, 3, path).map(|p| u16_at(&fb, p, path)).unwrap_or(0) as usize;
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

fn open_table(f: Arc<File>, path: &str, (base, len): (u64, u64)) -> FileReader<SubFile> {
    FileReader::try_new(SubFile { f, base, len, pos: 0 }, None).unwrap_or_else(|e| bad_pod5(path, &e.to_string()))
}

/// One signal batch's row index: where each row's bytes sit in the file, without the signal itself.
struct SignalBatch {
    rows: usize,
    /// Arrow offsets of the signal column, rows + 1 of them: bytes for VBZ, samples for raw int16.
    offsets: Vec<i64>,
    /// Sample count per row (VBZ only).
    samples: Vec<u32>,
    /// File position and length in bytes of the signal column's data.
    data: (u64, u64),
}

/// The signal table, read by byte range. A read's signal is a few rows of a batch that holds megabytes, so loading
/// whole batches (as arrow's FileReader does) read about 100 times more than detect uses when reads come in genome
/// order. libpod5 gets the same effect by memory-mapping the file.
struct SignalTable {
    f: Arc<File>,
    /// (file position of the batch's message, message length), from the Arrow footer.
    blocks: Vec<(u64, usize)>,
    /// Positions of the signal offsets, signal data and samples buffers in a batch's buffer list.
    bufs: (usize, usize, usize),
    vbz: bool,
    /// Rows in batch 0. As in libpod5, every batch but the last has this many.
    batch_rows: u64,
    index: Vec<OnceLock<SignalBatch>>,
}

fn read_at(f: &File, pos: u64, len: usize, path: &str) -> Vec<u8> {
    let mut v = vec![0u8; len];
    f.read_exact_at(&mut v, pos).unwrap_or_else(|e| bad_pod5(path, &e.to_string()));
    v
}

impl SignalTable {
    fn open(f: Arc<File>, path: &str, (base, len): (u64, u64)) -> SignalTable {
        if len < 10 {
            bad_pod5(path, "signal table too small");
        }
        let t: [u8; 10] = read_at(&f, base + len - 10, 10, path).try_into().unwrap();
        let flen = arrow_ipc::reader::read_footer_length(t).unwrap_or_else(|e| bad_pod5(path, &e.to_string()));
        if flen as u64 + 10 > len {
            bad_pod5(path, "bad signal table footer");
        }
        let fb = read_at(&f, base + len - 10 - flen as u64, flen, path);
        let footer = arrow_ipc::root_as_footer(&fb).unwrap_or_else(|e| bad_pod5(path, &e.to_string()));
        let blocks: Vec<(u64, usize)> =
            footer.recordBatches().map(|b| b.iter().map(|b| (base + b.offset() as u64, b.metaDataLength() as usize)).collect()).unwrap_or_default();
        let schema = footer.schema().unwrap_or_else(|| bad_pod5(path, "signal table has no schema"));
        let schema = arrow_ipc::convert::try_fb_to_schema(schema).unwrap_or_else(|e| bad_pod5(path, &e.to_string()));
        // Arrow lists each column's buffers in order: validity, then offsets for variable-size types, then data.
        let (mut n, mut sig, mut samples) = (0usize, None, None);
        for fld in schema.fields() {
            let own = match fld.data_type() {
                DataType::LargeBinary => 3,
                DataType::LargeList(c) if c.data_type() == &DataType::Int16 => 4,
                DataType::FixedSizeBinary(_) => 2,
                t if t.is_primitive() => 2,
                t => bad_pod5(path, &format!("unsupported signal table column type {t}")),
            };
            match (fld.name().as_str(), fld.data_type()) {
                ("signal", DataType::LargeBinary) => sig = Some((n + 1, n + 2, true)),
                ("signal", DataType::LargeList(_)) => sig = Some((n + 1, n + 3, false)),
                ("signal", t) => bad_pod5(path, &format!("unsupported signal type {t}")),
                ("samples", DataType::UInt32) => samples = Some(n + 1),
                _ => {}
            }
            n += own;
        }
        let (offs, data, vbz) = sig.unwrap_or_else(|| bad_pod5(path, "missing column signal"));
        let samples = match samples {
            Some(s) => s,
            None if vbz => bad_pod5(path, "missing column samples"),
            None => 0,
        };
        let mut t = SignalTable { f, index: blocks.iter().map(|_| OnceLock::new()).collect(), blocks, bufs: (offs, data, samples), vbz, batch_rows: 0 };
        if !t.blocks.is_empty() {
            t.batch_rows = t.batch(0, path).rows as u64;
        }
        t
    }

    fn batch(&self, i: usize, path: &str) -> &SignalBatch {
        self.index[i].get_or_init(|| self.load_batch(i, path))
    }

    fn load_batch(&self, i: usize, path: &str) -> SignalBatch {
        let (pos, mlen) = self.blocks[i];
        let meta = read_at(&self.f, pos, mlen, path);
        if meta.len() < 8 {
            bad_pod5(path, "bad signal batch header");
        }
        let start = if meta[..4] == [0xff; 4] { 8 } else { 4 };
        let msg = arrow_ipc::root_as_message(&meta[start..]).unwrap_or_else(|e| bad_pod5(path, &e.to_string()));
        let rb = msg.header_as_record_batch().unwrap_or_else(|| bad_pod5(path, "signal batch is not a record batch"));
        if rb.compression().is_some() {
            bad_pod5(path, "compressed Arrow buffers are not supported");
        }
        let bufs = rb.buffers().unwrap_or_else(|| bad_pod5(path, "signal batch has no buffers"));
        let body = pos + mlen as u64;
        let buf = |k: usize| -> (u64, u64) {
            if k >= bufs.len() {
                bad_pod5(path, "signal batch has too few buffers");
            }
            let b = bufs.get(k);
            if b.offset() < 0 || b.length() < 0 {
                bad_pod5(path, "negative signal buffer offset or length");
            }
            (body + b.offset() as u64, b.length() as u64)
        };
        if rb.length() < 0 {
            bad_pod5(path, "negative signal batch row count");
        }
        let rows = rb.length() as usize;
        // Verify constant batch row count assumption for non-final batches so variable-batch pod5s fail loudly instead of returning wrong rows.
        if i > 0 && i + 1 < self.blocks.len() && self.batch_rows > 0 && rows as u64 != self.batch_rows {
            bad_pod5(path, &format!("variable signal batch size ({rows} != {}) is unsupported", self.batch_rows));
        }
        let (op, ol) = buf(self.bufs.0);
        if (ol as usize) < (rows + 1) * 8 {
            bad_pod5(path, "signal offsets too short");
        }
        let offsets: Vec<i64> = read_at(&self.f, op, (rows + 1) * 8, path).chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect();
        let samples: Vec<u32> = if self.vbz {
            let (sp, sl) = buf(self.bufs.2);
            if (sl as usize) < rows * 4 {
                bad_pod5(path, "signal sample counts too short");
            }
            read_at(&self.f, sp, rows * 4, path).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
        } else {
            Vec::new()
        };
        SignalBatch { rows, offsets, samples, data: buf(self.bufs.1) }
    }

    /// Appends the samples of signal rows `rows` (table-wide row numbers) to `out`. Neighbouring rows of one batch, as a
    /// read's chunks are, come from a single file read.
    fn read_rows(&self, rows: &[u64], out: &mut Vec<i16>, path: &str) {
        if self.batch_rows == 0 && !rows.is_empty() {
            bad_pod5(path, "no signal rows");
        }
        let mut i = 0;
        while i < rows.len() {
            let bi = (rows[i] / self.batch_rows) as usize;
            if bi >= self.blocks.len() {
                bad_pod5(path, "signal row out of range");
            }
            let mut j = i + 1;
            while j < rows.len() && rows[j] == rows[j - 1] + 1 && (rows[j] / self.batch_rows) as usize == bi {
                j += 1;
            }
            let b = self.batch(bi, path);
            let first = (rows[i] % self.batch_rows) as usize;
            let last = first + (j - i) - 1;
            if last >= b.rows {
                bad_pod5(path, "signal row out of range");
            }
            // bytes per offset unit
            let w: i64 = if self.vbz { 1 } else { 2 };
            let (lo, hi) = (b.offsets[first], b.offsets[last + 1]);
            let hi_bytes = hi.checked_mul(w).unwrap_or_else(|| bad_pod5(path, "signal offset overflow"));
            if lo < 0 || hi < lo || hi_bytes as u64 > b.data.1 || b.offsets[first..=last + 1].windows(2).any(|p| p[1] < p[0]) {
                bad_pod5(path, "bad signal offsets");
            }
            let bytes = read_at(&self.f, b.data.0 + (lo * w) as u64, ((hi - lo) * w) as usize, path);
            for l in first..=last {
                let chunk = &bytes[((b.offsets[l] - lo) * w) as usize..((b.offsets[l + 1] - lo) * w) as usize];
                if self.vbz {
                    vbz_decode(chunk, b.samples[l] as usize, out, path);
                } else {
                    out.extend(chunk.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])));
                }
            }
            i = j;
        }
    }

    /// Reads only the signal rows overlapping `[want_start, want_end)` samples and returns the starting sample index of `out`.
    fn read_rows_window(&self, rows: &[u64], want_start: usize, want_end: usize, out: &mut Vec<i16>, path: &str) -> (usize, usize) {
        if self.batch_rows == 0 && !rows.is_empty() {
            bad_pod5(path, "no signal rows");
        }
        let mut total_samples = 0usize;
        let mut first_row = None;
        let mut last_row = 0usize;
        let mut slice_origin = 0usize;
        for (idx, &row) in rows.iter().enumerate() {
            let bi = (row / self.batch_rows) as usize;
            if bi >= self.blocks.len() {
                bad_pod5(path, "signal row out of range");
            }
            let b = self.batch(bi, path);
            let local = (row % self.batch_rows) as usize;
            if local >= b.rows {
                bad_pod5(path, "signal row out of range");
            }
            let n = if self.vbz {
                b.samples[local] as usize
            } else {
                (b.offsets[local + 1] - b.offsets[local]).max(0) as usize
            };
            let chunk_lo = total_samples;
            let chunk_hi = total_samples + n;
            if chunk_hi > want_start && chunk_lo < want_end {
                if first_row.is_none() {
                    first_row = Some(idx);
                    slice_origin = chunk_lo;
                }
                last_row = idx;
            }
            total_samples = chunk_hi;
        }
        if let Some(a) = first_row {
            self.read_rows(&rows[a..=last_row], out, path);
        }
        (slice_origin, total_samples)
    }
}

/// What detect needs from one batch of the reads table.
struct ReadsBatch {
    /// Calibration offset and scale per read.
    cal: Vec<(f32, f32)>,
    /// Read i's signal rows are rows[ends[i]..ends[i + 1]].
    ends: Vec<i32>,
    rows: Vec<u64>,
}

pub struct Pod5 {
    path: String,
    reads: Mutex<FileReader<SubFile>>,
    signal: SignalTable,
    index: Vec<OnceLock<ReadsBatch>>,
}

fn column<'a>(b: &'a RecordBatch, name: &str, path: &str) -> &'a dyn Array {
    b.column_by_name(name).unwrap_or_else(|| bad_pod5(path, &format!("missing column {name}"))).as_ref()
}

impl Pod5 {
    pub fn open(path: &str) -> Pod5 {
        let f = Arc::new(File::open(path).unwrap_or_else(|e| bad_pod5(path, &e.to_string())));
        let [rt, st] = embedded_tables(&f, path);
        let reads = open_table(f.clone(), path, rt);
        Pod5 {
            path: path.to_string(),
            index: (0..reads.num_batches()).map(|_| OnceLock::new()).collect(),
            reads: Mutex::new(reads),
            signal: SignalTable::open(f, path, st),
        }
    }

    fn record_batch(&self, i: usize) -> RecordBatch {
        let mut r = self.reads.lock().unwrap();
        if r.set_index(i).is_err() {
            bad_pod5(&self.path, "batch index out of range");
        }
        r.next().unwrap().unwrap_or_else(|e| bad_pod5(&self.path, &e.to_string()))
    }

    fn reads_batch(&self, i: usize) -> &ReadsBatch {
        let slot = self.index.get(i).unwrap_or_else(|| bad_pod5(&self.path, "batch index out of range"));
        slot.get_or_init(|| {
            let b = self.record_batch(i);
            let off = column(&b, "calibration_offset", &self.path).as_primitive::<Float32Type>();
            let scale = column(&b, "calibration_scale", &self.path).as_primitive::<Float32Type>();
            let sig = column(&b, "signal", &self.path).as_list::<i32>();
            ReadsBatch {
                cal: off.values().iter().copied().zip(scale.values().iter().copied()).collect(),
                ends: sig.value_offsets().to_vec(),
                rows: sig.values().as_primitive::<UInt64Type>().values().to_vec(),
            }
        })
    }

    /// "readID\tbatch\trow" for every read, like pod5_extract_readIDs.
    #[allow(dead_code)]
    pub fn read_ids(&self) -> Vec<String> {
        let mut out = Vec::new();
        for bi in 0..self.index.len() {
            let b = self.record_batch(bi);
            let ids = column(&b, "read_id", &self.path).as_fixed_size_binary();
            for row in 0..b.num_rows() {
                out.push(format!("{}\t{}\t{}", format_uuid(ids.value(row)), bi, row));
            }
        }
        out
    }

    /// Fast path for `DNAscent index`: skips opening the signal table.
    pub fn read_ids_only(path: &str) -> Vec<String> {
        let f = Arc::new(File::open(path).unwrap_or_else(|e| bad_pod5(path, &e.to_string())));
        let [rt, _] = embedded_tables(&f, path);
        let mut reads = open_table(f, path, rt);
        let mut out = Vec::new();
        for bi in 0..reads.num_batches() {
            if reads.set_index(bi).is_err() {
                bad_pod5(path, "batch index out of range");
            }
            let b = reads.next().unwrap().unwrap_or_else(|e| bad_pod5(path, &e.to_string()));
            let ids = column(&b, "read_id", path).as_fixed_size_binary();
            for row in 0..b.num_rows() {
                out.push(format!("{}\t{}\t{}", format_uuid(ids.value(row)), bi, row));
            }
        }
        out
    }

    /// Calibrated signal in pA: ((float)sample + (float)offset) * (float)scale.
    pub fn signal_pa(&self, batch: usize, row: usize) -> Vec<f64> {
        let b = self.reads_batch(batch);
        let Some(&(off, scale)) = b.cal.get(row) else {
            eprintln!("Failed to get read {row}");
            bad_pod5(&self.path, "row out of range");
        };
        let (r0, r1) = (b.ends[row] as usize, b.ends[row + 1] as usize);
        if r0 > r1 || r1 > b.rows.len() {
            bad_pod5(&self.path, "bad signal row range in reads table");
        }
        let mut samples: Vec<i16> = Vec::new();
        self.signal.read_rows(&b.rows[r0..r1], &mut samples, &self.path);
        samples.iter().map(|&s| ((s as f32 + off) * scale) as f64).collect()
    }

    /// Calibrated signal sliced to Dorado `[start, end)` without decompressing out-of-window chunks.
    /// Returns `Ok(raw)` on valid slice, `Err(total_samples)` when `[start, end)` is out of range.
    pub fn signal_pa_window(&self, batch: usize, row: usize, start: i64, end: i64) -> Result<Vec<f64>, usize> {
        let b = self.reads_batch(batch);
        let Some(&(off, scale)) = b.cal.get(row) else {
            eprintln!("Failed to get read {row}");
            bad_pod5(&self.path, "row out of range");
        };
        let (r0, r1) = (b.ends[row] as usize, b.ends[row + 1] as usize);
        if r0 > r1 || r1 > b.rows.len() {
            bad_pod5(&self.path, "bad signal row range in reads table");
        }
        let want_start = if start < 0 { 0 } else { start as usize };
        let want_end = if end < 0 { 0 } else { end as usize };
        let mut samples: Vec<i16> = Vec::new();
        let (origin, total) = self.signal.read_rows_window(&b.rows[r0..r1], want_start, want_end, &mut samples, &self.path);
        if total == 0 {
            return Ok(Vec::new());
        }
        if start < 0 || want_start >= total || want_end > total || end <= start {
            return Err(total);
        }
        let lo = want_start - origin;
        let hi = want_end - origin;
        if hi > samples.len() {
            bad_pod5(&self.path, "truncated signal window");
        }
        Ok(samples[lo..hi].iter().map(|&s| ((s as f32 + off) * scale) as f64).collect())
    }
}

fn format_uuid(b: &[u8]) -> String {
    let h: String = b.iter().map(|x| format!("{x:02x}")).collect();
    format!("{}-{}-{}-{}-{}", &h[0..8], &h[8..12], &h[12..16], &h[16..20], &h[20..32])
}

thread_local! {
    static VBZ_SCRATCH: std::cell::RefCell<(zstd::bulk::Decompressor<'static>, Vec<u8>)> =
        std::cell::RefCell::new((zstd::bulk::Decompressor::new().unwrap(), Vec::new()));
}

/// zstd, then svb16 with 1-bit keys, zigzag and delta coding.
fn vbz_decode(comp: &[u8], n: usize, out: &mut Vec<i16>, path: &str) {
    VBZ_SCRATCH.with(|cell| {
        let (dec, raw) = &mut *cell.borrow_mut();
        let cap = 2 * n + (n + 7) / 8 + 16;
        raw.clear();
        raw.reserve(cap);
        // zstd::bulk::Decompressor::decompress_to_buffer writes directly into the spare capacity slice
        if raw.len() < cap {
            raw.resize(cap, 0);
        }
        let written = dec.decompress_to_buffer(comp, raw).unwrap_or_else(|e| bad_pod5(path, &e.to_string()));
        let raw = &raw[..written];
        let nkeys = (n + 7) / 8;
        if raw.len() < nkeys {
            bad_pod5(path, "truncated vbz key stream");
        }
        let (keys, data) = raw.split_at(nkeys);
        let mut p = 0usize;
        let mut prev: u16 = 0;
        out.reserve(n);
        for i in 0..n {
            let v = if (keys[i >> 3] >> (i & 7)) & 1 == 1 {
                if p + 2 > data.len() {
                    bad_pod5(path, "truncated vbz payload");
                }
                let v = u16::from_le_bytes([data[p], data[p + 1]]);
                p += 2;
                v
            } else {
                if p >= data.len() {
                    bad_pod5(path, "truncated vbz payload");
                }
                let v = data[p] as u16;
                p += 1;
                v
            };
            let z = (v >> 1) ^ (0u16.wrapping_sub(v & 1));
            prev = prev.wrapping_add(z);
            out.push(prev as i16);
        }
    });
}

/// How many pod5 files to keep open: half of the process's file limit, capped at 2048 to bound cached Arrow index RAM.
static MAX_OPEN: LazyLock<usize> = LazyLock::new(|| unsafe {
    let mut l = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    libc::getrlimit(libc::RLIMIT_NOFILE, &mut l);
    let want = libc::rlimit { rlim_cur: l.rlim_max.min(65536).max(l.rlim_cur), ..l };
    if libc::setrlimit(libc::RLIMIT_NOFILE, &want) == 0 {
        l = want;
    }
    ((l.rlim_cur.min(65536) / 2) as usize).clamp(16, 2048)
});

type Slot = Arc<OnceLock<Pod5>>;

struct OpenCache {
    tick: u64,
    map: HashMap<String, (u64, Slot)>,
}

/// The process's open reader for `path` (LRU eviction when over MAX_OPEN instead of clearing the whole cache).
fn open_file(path: &str) -> Slot {
    static OPEN: LazyLock<Mutex<OpenCache>> = LazyLock::new(|| Mutex::new(OpenCache { tick: 0, map: HashMap::new() }));
    let slot = {
        let mut c = OPEN.lock().unwrap();
        c.tick += 1;
        let now = c.tick;
        if let Some(entry) = c.map.get_mut(path) {
            entry.0 = now;
            entry.1.clone()
        } else {
            if c.map.len() >= *MAX_OPEN {
                if let Some(oldest) = c.map.iter().min_by_key(|(_, (t, _))| *t).map(|(k, _)| k.clone()) {
                    c.map.remove(&oldest);
                }
            }
            let slot: Slot = Arc::default();
            c.map.insert(path.to_string(), (now, slot.clone()));
            slot
        }
    };
    // opened outside the map's lock, so a slow open holds up only the threads that need this file
    slot.get_or_init(|| Pod5::open(path));
    slot
}

/// pod5_getSignal: fills r.raw and applies Dorado ns/ts/sp trimming.
pub fn get_signal(r: &mut crate::reads::Read) {
    let (batch, row) = (r.pod5_batch, r.pod5_row);
    let path = r.filename.clone();
    let slot = open_file(&path);
    let pod5 = slot.get().unwrap();
    if r.signal_length > 0 {
        let split = r.read_id != r.read_id_fetch;
        let (start, end) = if split {
            (r.signal_start_coord + r.signal_trim, r.signal_start_coord + r.signal_length)
        } else {
            (r.signal_trim, r.signal_length)
        };
        match pod5.signal_pa_window(batch, row, start, end) {
            Ok(raw) => {
                if raw.is_empty() {
                    eprintln!("Empty signal found in pod5 file.");
                    eprintln!("   ReadID: {}", r.read_id);
                    eprintln!("   Filename: {}", r.filename);
                    eprintln!("   Pod5 batch: {}", r.pod5_batch);
                    eprintln!("   Pod5 row: {}", r.pod5_row);
                    std::process::exit(1);
                }
                r.raw = raw;
            }
            Err(total) => {
                let tags = if split { format!("sp={}, ", r.signal_start_coord) } else { String::new() };
                eprintln!(
                    "Warning: {}signal bounds out of range for readID {} ({tags}ns={}, ts={}, {}signal length={}). Skipping read.",
                    if split { "split-read " } else { "" },
                    r.read_id,
                    r.signal_length,
                    r.signal_trim,
                    if split { "parent " } else { "" },
                    total
                );
                r.raw.clear();
                r.qc_passed = false;
            }
        }
    } else {
        r.raw = pod5.signal_pa(batch, row);
        if r.raw.is_empty() {
            eprintln!("Empty signal found in pod5 file.");
            eprintln!("   ReadID: {}", r.read_id);
            eprintln!("   Filename: {}", r.filename);
            eprintln!("   Pod5 batch: {}", r.pod5_batch);
            eprintln!("   Pod5 row: {}", r.pod5_row);
            std::process::exit(1);
        }
    }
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
