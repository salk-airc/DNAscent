//! Pure-Rust Arrow-free POD5 reader: POD5 footer flatbuffer + direct Arrow IPC flatbuffer tables + VBZ (zstd + svb16).
//! Supports POD5 schema v0-v7 (both modern `calibration_scale` and legacy `calibration_range`/`digitisation`, both
//! `List` and `LargeList` signal indices, and variable signal batch row counts) without pulling in any `arrow-*` crates.

use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

const SIGNATURE: [u8; 8] = [0x8b, b'P', b'O', b'D', b'\r', b'\n', 0x1a, b'\n'];
const ARROW_MAGIC: &[u8; 6] = b"ARROW1";

fn u16_at(b: &[u8], p: usize, path: &str) -> u16 {
    b.get(p..p + 2)
        .map(|s| u16::from_le_bytes([s[0], s[1]]))
        .unwrap_or_else(|| bad_pod5(path, "truncated flatbuffer"))
}
fn i32_at(b: &[u8], p: usize, path: &str) -> i32 {
    b.get(p..p + 4)
        .map(|s| i32::from_le_bytes(s.try_into().unwrap()))
        .unwrap_or_else(|| bad_pod5(path, "truncated flatbuffer"))
}
fn u32_at(b: &[u8], p: usize, path: &str) -> u32 {
    b.get(p..p + 4)
        .map(|s| u32::from_le_bytes(s.try_into().unwrap()))
        .unwrap_or_else(|| bad_pod5(path, "truncated flatbuffer"))
}
fn i64_at(b: &[u8], p: usize, path: &str) -> i64 {
    b.get(p..p + 8)
        .map(|s| i64::from_le_bytes(s.try_into().unwrap()))
        .unwrap_or_else(|| bad_pod5(path, "truncated flatbuffer"))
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

fn fb_table(b: &[u8], field_pos: usize, path: &str) -> usize {
    field_pos
        .checked_add(u32_at(b, field_pos, path) as usize)
        .filter(|&p| p < b.len())
        .unwrap_or_else(|| bad_pod5(path, "bad flatbuffer table offset"))
}

/// Returns `(data_start, len)` for a flatbuffer vector at field position `field_pos`.
fn fb_vec(b: &[u8], field_pos: usize, path: &str) -> (usize, usize) {
    let v = fb_table(b, field_pos, path);
    let len = u32_at(b, v, path) as usize;
    (v + 4, len)
}

fn fb_str<'a>(b: &'a [u8], field_pos: usize, path: &str) -> &'a str {
    let (start, len) = fb_vec(b, field_pos, path);
    let slice = b.get(start..start + len).unwrap_or_else(|| bad_pod5(path, "truncated flatbuffer string"));
    std::str::from_utf8(slice).unwrap_or_else(|_| bad_pod5(path, "invalid utf8 in schema"))
}

fn bad_pod5(path: &str, what: &str) -> ! {
    eprintln!("Failed to open file {path}: {what}");
    crate::common::fail("terminate called after throwing an instance of 'BadPod5Field'\n  what():  pod5 field could not be opened.")
}

fn read_at(f: &File, pos: u64, len: usize, path: &str) -> Vec<u8> {
    let mut v = vec![0u8; len];
    f.read_exact_at(&mut v, pos).unwrap_or_else(|e| bad_pod5(path, &e.to_string()));
    v
}

/// (offset, length) of the embedded reads (content type 0) and signal (1) tables.
fn embedded_tables(f: &File, path: &str) -> [(u64, u64); 2] {
    let size = f.metadata().map(|m| m.len()).unwrap_or(0);
    if size < 64 {
        bad_pod5(path, "file too small");
    }
    let mut tail = [0u8; 32];
    f.read_exact_at(&mut tail, size - 32).unwrap_or_else(|e| bad_pod5(path, &e.to_string()));
    if tail[24..32] != SIGNATURE {
        bad_pod5(path, "missing pod5 signature");
    }
    let flen_i = i64_at(&tail, 0, path);
    if flen_i <= 0 || flen_i as u64 > size - 32 || flen_i > 64 * 1024 * 1024 {
        bad_pod5(path, "invalid pod5 footer length");
    }
    let flen = flen_i as u64;
    let fb = read_at(f, size - 32 - flen, flen as usize, path);
    let root = u32_at(&fb, 0, path) as usize;
    let cp = fb_field(&fb, root, 3, path).unwrap_or_else(|| bad_pod5(path, "footer has no contents"));
    let (v_start, n) = fb_vec(&fb, cp, path);
    let mut out = [(0u64, 0u64); 2];
    let mut found = [false; 2];
    for e in 0..n {
        let ep = v_start + 4 * e;
        let t = fb_table(&fb, ep, path);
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

/// Arrow IPC Type union tags (Schema.fbs).
const ARROW_NULL: u8 = 1;
const ARROW_INT: u8 = 2;
const ARROW_FLOAT: u8 = 3;
const ARROW_BINARY: u8 = 4;
const ARROW_UTF8: u8 = 5;
const ARROW_BOOL: u8 = 6;
const ARROW_DECIMAL: u8 = 7;
const ARROW_DATE: u8 = 8;
const ARROW_TIME: u8 = 9;
const ARROW_TIMESTAMP: u8 = 10;
const ARROW_INTERVAL: u8 = 11;
const ARROW_LIST: u8 = 12;
const ARROW_STRUCT: u8 = 13;
const ARROW_FIXED_SIZE_BINARY: u8 = 15;
const ARROW_FIXED_SIZE_LIST: u8 = 16;
const ARROW_MAP: u8 = 17;
const ARROW_DURATION: u8 = 18;
const ARROW_LARGE_BINARY: u8 = 19;
const ARROW_LARGE_UTF8: u8 = 20;
const ARROW_LARGE_LIST: u8 = 21;

/// Counts how many Arrow IPC buffers a Schema `Field` occupies in each RecordBatch.
fn arrow_field_bufs(fb: &[u8], field_t: usize, path: &str) -> usize {
    // Dictionary-encoded fields store only validity + index buffer in RecordBatches.
    if fb_field(fb, field_t, 4, path).is_some() {
        return 2;
    }
    let ty = fb_field(fb, field_t, 2, path).and_then(|p| fb.get(p).copied()).unwrap_or(0);
    let children_bufs = || -> usize {
        let Some(cp) = fb_field(fb, field_t, 5, path) else { return 0 };
        let (start, n) = fb_vec(fb, cp, path);
        let mut total = 0;
        for i in 0..n {
            let ct = fb_table(fb, start + 4 * i, path);
            total += arrow_field_bufs(fb, ct, path);
        }
        total
    };
    match ty {
        ARROW_NULL => 0,
        ARROW_INT | ARROW_FLOAT | ARROW_BOOL | ARROW_DECIMAL | ARROW_DATE | ARROW_TIME | ARROW_TIMESTAMP | ARROW_INTERVAL
        | ARROW_FIXED_SIZE_BINARY | ARROW_DURATION => 2,
        ARROW_BINARY | ARROW_UTF8 | ARROW_LARGE_BINARY | ARROW_LARGE_UTF8 => 3,
        ARROW_LIST | ARROW_LARGE_LIST | ARROW_MAP => 2 + children_bufs(),
        ARROW_FIXED_SIZE_LIST | ARROW_STRUCT => 1 + children_bufs(),
        other => bad_pod5(path, &format!("unsupported Arrow column type tag {other}")),
    }
}

struct ArrowTableFooter {
    blocks: Vec<(u64, usize)>,
    /// Top-level fields: `(name, type_tag, first_buf_idx, is_dict)`.
    fields: Vec<(String, u8, usize, bool)>,
}

fn parse_arrow_footer(f: &File, path: &str, (base, len): (u64, u64)) -> ArrowTableFooter {
    if len < 10 {
        bad_pod5(path, "Arrow table too small");
    }
    let tail = read_at(f, base + len - 10, 10, path);
    if &tail[4..10] != ARROW_MAGIC {
        bad_pod5(path, "missing ARROW1 footer magic");
    }
    let flen = i32_at(&tail, 0, path);
    if flen <= 0 || flen as u64 + 10 > len {
        bad_pod5(path, "bad Arrow footer length");
    }
    let fb = read_at(f, base + len - 10 - flen as u64, flen as usize, path);
    let root = u32_at(&fb, 0, path) as usize;

    // RecordBatch blocks (Footer field 3): vector of 24-byte Block structs { offset: i64, metaDataLength: i32, pad: i32, bodyLength: i64 }
    let mut blocks = Vec::new();
    if let Some(rbp) = fb_field(&fb, root, 3, path) {
        let (start, n) = fb_vec(&fb, rbp, path);
        blocks.reserve(n);
        for i in 0..n {
            let p = start + 24 * i;
            let off = i64_at(&fb, p, path);
            let mlen = i32_at(&fb, p + 8, path);
            if off < 0 || mlen <= 0 {
                bad_pod5(path, "invalid Arrow record batch block");
            }
            blocks.push((base + off as u64, mlen as usize));
        }
    }

    // Schema (Footer field 1) -> fields (Schema field 1)
    let sp = fb_field(&fb, root, 1, path).unwrap_or_else(|| bad_pod5(path, "Arrow footer missing schema"));
    let schema_t = fb_table(&fb, sp, path);
    let fp = fb_field(&fb, schema_t, 1, path).unwrap_or_else(|| bad_pod5(path, "Arrow schema missing fields"));
    let (f_start, nf) = fb_vec(&fb, fp, path);
    let mut fields = Vec::with_capacity(nf);
    let mut buf_idx = 0usize;
    for i in 0..nf {
        let ft = fb_table(&fb, f_start + 4 * i, path);
        let name = fb_field(&fb, ft, 0, path).map(|p| fb_str(&fb, p, path).to_string()).unwrap_or_default();
        let ty = fb_field(&fb, ft, 2, path).and_then(|p| fb.get(p).copied()).unwrap_or(0);
        let is_dict = fb_field(&fb, ft, 4, path).is_some();
        let count = arrow_field_bufs(&fb, ft, path);
        fields.push((name, ty, buf_idx, is_dict));
        buf_idx += count;
    }
    ArrowTableFooter { blocks, fields }
}

/// Parses an Arrow IPC RecordBatch message header at `(pos, mlen)`, returning `(rows, buffers)` as absolute `(file_pos, len)`.
fn read_record_batch_meta(f: &File, pos: u64, mlen: usize, path: &str) -> (usize, Vec<(u64, u64)>) {
    let meta = read_at(f, pos, mlen, path);
    if meta.len() < 8 {
        bad_pod5(path, "bad Arrow batch header");
    }
    let start = if meta[..4] == [0xff; 4] { 8 } else { 4 };
    let msg = &meta[start..];
    let root = u32_at(msg, 0, path) as usize;
    let hty = fb_field(msg, root, 1, path).and_then(|p| msg.get(p).copied()).unwrap_or(0);
    if hty != 3 {
        bad_pod5(path, "Arrow message is not a RecordBatch");
    }
    let hp = fb_field(msg, root, 2, path).unwrap_or_else(|| bad_pod5(path, "Arrow message missing RecordBatch header"));
    let rb = fb_table(msg, hp, path);
    if fb_field(msg, rb, 3, path).is_some() {
        bad_pod5(path, "compressed Arrow IPC buffers are not supported");
    }
    let len_i = fb_field(msg, rb, 0, path).map(|p| i64_at(msg, p, path)).unwrap_or(0);
    if len_i < 0 {
        bad_pod5(path, "negative Arrow RecordBatch row count");
    }
    let bp = fb_field(msg, rb, 2, path).unwrap_or_else(|| bad_pod5(path, "Arrow RecordBatch missing buffers"));
    let (b_start, nb) = fb_vec(msg, bp, path);
    let body = pos + mlen as u64;
    let mut bufs = Vec::with_capacity(nb);
    for i in 0..nb {
        let p = b_start + 16 * i;
        let off = i64_at(msg, p, path);
        let blen = i64_at(msg, p + 8, path);
        if off < 0 || blen < 0 {
            bad_pod5(path, "negative Arrow buffer offset or length");
        }
        bufs.push((body + off as u64, blen as u64));
    }
    (len_i as usize, bufs)
}

struct SignalBatch {
    rows: usize,
    offsets: Vec<i64>,
    samples: Vec<u32>,
    data: (u64, u64),
}

struct SignalTable {
    f: Arc<File>,
    blocks: Vec<(u64, usize)>,
    bufs: (usize, usize, usize),
    vbz: bool,
    batch_rows: u64,
    /// Populated lazily only if a POD5 file has non-uniform non-final batch sizes.
    batch_ends: OnceLock<Vec<u64>>,
    index: Vec<OnceLock<SignalBatch>>,
}

impl SignalTable {
    fn open(f: Arc<File>, path: &str, span: (u64, u64)) -> SignalTable {
        let foot = parse_arrow_footer(&f, path, span);
        let mut sig = None;
        let mut samples = None;
        for (name, ty, bidx, _) in &foot.fields {
            match (name.as_str(), *ty) {
                ("signal", ARROW_LARGE_BINARY) => sig = Some((bidx + 1, bidx + 2, true)),
                ("signal", ARROW_LARGE_LIST) => sig = Some((bidx + 1, bidx + 3, false)),
                ("signal", other) => bad_pod5(path, &format!("unsupported signal column type {other}")),
                ("samples", ARROW_INT) => samples = Some(bidx + 1),
                _ => {}
            }
        }
        let (offs, data, vbz) = sig.unwrap_or_else(|| bad_pod5(path, "missing column signal"));
        let samples = match samples {
            Some(s) => s,
            None if vbz => bad_pod5(path, "missing column samples"),
            None => 0,
        };
        let mut t = SignalTable {
            f,
            index: foot.blocks.iter().map(|_| OnceLock::new()).collect(),
            blocks: foot.blocks,
            bufs: (offs, data, samples),
            vbz,
            batch_rows: 0,
            batch_ends: OnceLock::new(),
        };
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
        let (rows, bufs) = read_record_batch_meta(&self.f, pos, mlen, path);
        let get = |k: usize| -> (u64, u64) { *bufs.get(k).unwrap_or_else(|| bad_pod5(path, "signal batch too few buffers")) };
        let (op, ol) = get(self.bufs.0);
        if (ol as usize) < (rows + 1) * 8 {
            bad_pod5(path, "signal offsets too short");
        }
        let offsets: Vec<i64> = read_at(&self.f, op, (rows + 1) * 8, path)
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let samples: Vec<u32> = if self.vbz {
            let (sp, sl) = get(self.bufs.2);
            if (sl as usize) < rows * 4 {
                bad_pod5(path, "signal sample counts too short");
            }
            read_at(&self.f, sp, rows * 4, path)
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        } else {
            Vec::new()
        };
        SignalBatch { rows, offsets, samples, data: get(self.bufs.1) }
    }

    /// Maps table-wide row number to `(batch_idx, local_row)`, falling back to prefix sums on variable-batch POD5s.
    fn locate_row(&self, row: u64, path: &str) -> (usize, usize) {
        if let Some(ends) = self.batch_ends.get() {
            let bi = ends.partition_point(|&e| e <= row);
            if bi >= self.blocks.len() {
                bad_pod5(path, "signal row out of range");
            }
            let base = if bi == 0 { 0 } else { ends[bi - 1] };
            return (bi, (row - base) as usize);
        }
        if self.batch_rows == 0 {
            bad_pod5(path, "no signal rows");
        }
        let bi = (row / self.batch_rows) as usize;
        if bi < self.blocks.len() {
            let b = self.batch(bi, path);
            let local = (row % self.batch_rows) as usize;
            // Fast path valid if batch 0..bi-1 have uniform size and local fits; detect non-final size mismatch.
            if (bi + 1 == self.blocks.len() || b.rows as u64 == self.batch_rows) && local < b.rows {
                return (bi, local);
            }
        }
        // Slow fallback: populate exact cumulative row ends across all batches.
        let ends = self.batch_ends.get_or_init(|| {
            let mut acc = 0u64;
            (0..self.blocks.len())
                .map(|k| {
                    acc += self.batch(k, path).rows as u64;
                    acc
                })
                .collect()
        });
        let bi = ends.partition_point(|&e| e <= row);
        if bi >= self.blocks.len() {
            bad_pod5(path, "signal row out of range");
        }
        let base = if bi == 0 { 0 } else { ends[bi - 1] };
        (bi, (row - base) as usize)
    }

    fn read_rows(&self, rows: &[u64], out: &mut Vec<i16>, path: &str) {
        let mut i = 0;
        while i < rows.len() {
            let (bi, first) = self.locate_row(rows[i], path);
            let mut j = i + 1;
            let mut last = first;
            while j < rows.len() && rows[j] == rows[j - 1] + 1 {
                let (bj, lj) = self.locate_row(rows[j], path);
                if bj != bi || lj != last + 1 {
                    break;
                }
                last = lj;
                j += 1;
            }
            let b = self.batch(bi, path);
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

    fn read_rows_window(&self, rows: &[u64], want_start: usize, want_end: usize, out: &mut Vec<i16>, path: &str) -> (usize, usize) {
        let mut total_samples = 0usize;
        let mut first_row = None;
        let mut last_row = 0usize;
        let mut slice_origin = 0usize;
        for (idx, &row) in rows.iter().enumerate() {
            let (bi, local) = self.locate_row(row, path);
            let b = self.batch(bi, path);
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

/// Calibration layout in the reads table (v3+ uses `calibration_scale`, legacy v0-v2 uses `calibration_range / digitisation`).
#[derive(Clone, Copy)]
enum CalCols {
    Scale { off: usize, scale: usize },
    Legacy { off: usize, range: usize, dig: usize },
}

struct ReadsSchema {
    blocks: Vec<(u64, usize)>,
    read_id_buf: usize,
    cal: CalCols,
    sig_offs_buf: usize,
    sig_vals_buf: usize,
    sig_large_list: bool,
}

impl ReadsSchema {
    fn open(f: &File, path: &str, span: (u64, u64)) -> Self {
        let foot = parse_arrow_footer(f, path, span);
        let mut read_id_buf = None;
        let mut cal_off = None;
        let mut cal_scale = None;
        let mut cal_range = None;
        let mut cal_dig = None;
        let mut sig = None;
        for (name, ty, bidx, _) in &foot.fields {
            match name.as_str() {
                "read_id" => read_id_buf = Some(bidx + 1),
                "calibration_offset" => cal_off = Some(bidx + 1),
                "calibration_scale" => cal_scale = Some(bidx + 1),
                "calibration_range" => cal_range = Some(bidx + 1),
                "calibration_digitisation" => cal_dig = Some(bidx + 1),
                "signal" => sig = Some((bidx + 1, bidx + 3, *ty == ARROW_LARGE_LIST)),
                _ => {}
            }
        }
        let read_id_buf = read_id_buf.unwrap_or_else(|| bad_pod5(path, "missing column read_id"));
        let off = cal_off.unwrap_or_else(|| bad_pod5(path, "missing column calibration_offset"));
        let cal = match (cal_scale, cal_range, cal_dig) {
            (Some(scale), _, _) => CalCols::Scale { off, scale },
            (None, Some(range), Some(dig)) => CalCols::Legacy { off, range, dig },
            _ => bad_pod5(path, "missing calibration_scale (or legacy calibration_range/digitisation)"),
        };
        let (sig_offs_buf, sig_vals_buf, sig_large_list) = sig.unwrap_or_else(|| bad_pod5(path, "missing column signal"));
        Self { blocks: foot.blocks, read_id_buf, cal, sig_offs_buf, sig_vals_buf, sig_large_list }
    }
}

struct ReadsBatch {
    cal: Vec<(f32, f32)>,
    ends: Vec<usize>,
    rows: Vec<u64>,
}

pub struct Pod5 {
    path: String,
    f: Arc<File>,
    reads: ReadsSchema,
    signal: SignalTable,
    index: Vec<OnceLock<ReadsBatch>>,
}

impl Pod5 {
    pub fn open(path: &str) -> Pod5 {
        let f = Arc::new(File::open(path).unwrap_or_else(|e| bad_pod5(path, &e.to_string())));
        let [rt, st] = embedded_tables(&f, path);
        let reads = ReadsSchema::open(&f, path, rt);
        let nb = reads.blocks.len();
        Pod5 {
            path: path.to_string(),
            f: f.clone(),
            reads,
            signal: SignalTable::open(f, path, st),
            index: (0..nb).map(|_| OnceLock::new()).collect(),
        }
    }

    fn reads_batch(&self, i: usize) -> &ReadsBatch {
        let slot = self.index.get(i).unwrap_or_else(|| bad_pod5(&self.path, "batch index out of range"));
        slot.get_or_init(|| {
            let (pos, mlen) = self.reads.blocks[i];
            let (rows, bufs) = read_record_batch_meta(&self.f, pos, mlen, &self.path);
            let get = |k: usize| -> (u64, u64) { *bufs.get(k).unwrap_or_else(|| bad_pod5(&self.path, "reads batch too few buffers")) };

            let cal = match self.reads.cal {
                CalCols::Scale { off, scale } => {
                    let (op, ol) = get(off);
                    let (sp, sl) = get(scale);
                    if (ol as usize) < rows * 4 || (sl as usize) < rows * 4 {
                        bad_pod5(&self.path, "calibration column too short");
                    }
                    let ob = read_at(&self.f, op, rows * 4, &self.path);
                    let sb = read_at(&self.f, sp, rows * 4, &self.path);
                    ob.chunks_exact(4)
                        .zip(sb.chunks_exact(4))
                        .map(|(o, s)| (f32::from_le_bytes(o.try_into().unwrap()), f32::from_le_bytes(s.try_into().unwrap())))
                        .collect()
                }
                CalCols::Legacy { off, range, dig } => {
                    let (op, ol) = get(off);
                    let (rp, rl) = get(range);
                    let (dp, dl) = get(dig);
                    if (ol as usize) < rows * 4 || (rl as usize) < rows * 4 || (dl as usize) < rows * 2 {
                        bad_pod5(&self.path, "legacy calibration column too short");
                    }
                    let ob = read_at(&self.f, op, rows * 4, &self.path);
                    let rb = read_at(&self.f, rp, rows * 4, &self.path);
                    let db = read_at(&self.f, dp, rows * 2, &self.path);
                    (0..rows)
                        .map(|r| {
                            let o = f32::from_le_bytes(ob[r * 4..r * 4 + 4].try_into().unwrap());
                            let rng = f32::from_le_bytes(rb[r * 4..r * 4 + 4].try_into().unwrap());
                            let d = u16::from_le_bytes(db[r * 2..r * 2 + 2].try_into().unwrap()) as f32;
                            (o, if d > 0.0 { rng / d } else { 0.0 })
                        })
                        .collect()
                }
            };

            let (ep, el) = get(self.reads.sig_offs_buf);
            let ends: Vec<usize> = if self.reads.sig_large_list {
                if (el as usize) < (rows + 1) * 8 {
                    bad_pod5(&self.path, "signal list offsets too short");
                }
                read_at(&self.f, ep, (rows + 1) * 8, &self.path)
                    .chunks_exact(8)
                    .map(|c| i64::from_le_bytes(c.try_into().unwrap()) as usize)
                    .collect()
            } else {
                if (el as usize) < (rows + 1) * 4 {
                    bad_pod5(&self.path, "signal list offsets too short");
                }
                read_at(&self.f, ep, (rows + 1) * 4, &self.path)
                    .chunks_exact(4)
                    .map(|c| i32::from_le_bytes(c.try_into().unwrap()) as usize)
                    .collect()
            };
            let nvals = *ends.last().unwrap_or(&0);
            let (vp, vl) = get(self.reads.sig_vals_buf);
            if (vl as usize) < nvals * 8 {
                bad_pod5(&self.path, "signal list values too short");
            }
            let sig_rows: Vec<u64> = read_at(&self.f, vp, nvals * 8, &self.path)
                .chunks_exact(8)
                .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            ReadsBatch { cal, ends, rows: sig_rows }
        })
    }

    /// Reads only `(read_id_uuid16, batch, row)` without touching calibration or signal tables.
    pub fn read_id_bytes_only(path: &str) -> Vec<([u8; 16], u32, u32)> {
        let f = File::open(path).unwrap_or_else(|e| bad_pod5(path, &e.to_string()));
        let [rt, _] = embedded_tables(&f, path);
        let schema = ReadsSchema::open(&f, path, rt);
        let mut out = Vec::new();
        for (bi, &(pos, mlen)) in schema.blocks.iter().enumerate() {
            let (rows, bufs) = read_record_batch_meta(&f, pos, mlen, path);
            let (ip, il) = *bufs.get(schema.read_id_buf).unwrap_or_else(|| bad_pod5(path, "missing read_id buffer"));
            if (il as usize) < rows * 16 {
                bad_pod5(path, "read_id buffer too short");
            }
            let raw = read_at(&f, ip, rows * 16, path);
            out.reserve(rows);
            for (row, chunk) in raw.chunks_exact(16).enumerate() {
                out.push((chunk.try_into().unwrap(), bi as u32, row as u32));
            }
        }
        out
    }

    /// `"readID\tbatch\trow"` for every read, without opening the signal table.
    pub fn read_ids_only(path: &str) -> Vec<String> {
        let raw = Self::read_id_bytes_only(path);
        raw.into_iter()
            .map(|(u, bi, row)| {
                let mut s = String::with_capacity(48);
                format_uuid_into(&u, &mut s);
                use std::fmt::Write as _;
                let _ = write!(s, "\t{bi}\t{row}");
                s
            })
            .collect()
    }

    /// Looks up a single read ID inside this POD5 (used when BAM has `fn:Z:<file.pod5>` without an index).
    pub fn find_read(&self, uuid: &[u8; 16]) -> Option<(usize, usize)> {
        for (bi, &(pos, mlen)) in self.reads.blocks.iter().enumerate() {
            let (rows, bufs) = read_record_batch_meta(&self.f, pos, mlen, &self.path);
            let (ip, il) = *bufs.get(self.reads.read_id_buf)?;
            if (il as usize) < rows * 16 {
                return None;
            }
            let raw = read_at(&self.f, ip, rows * 16, &self.path);
            for (row, chunk) in raw.chunks_exact(16).enumerate() {
                if chunk == uuid {
                    return Some((bi, row));
                }
            }
        }
        None
    }

    pub fn signal_pa(&self, batch: usize, row: usize) -> Vec<f64> {
        let b = self.reads_batch(batch);
        let Some(&(off, scale)) = b.cal.get(row) else {
            eprintln!("Failed to get read {row}");
            bad_pod5(&self.path, "row out of range");
        };
        let (r0, r1) = (b.ends[row], b.ends[row + 1]);
        if r0 > r1 || r1 > b.rows.len() {
            bad_pod5(&self.path, "bad signal row range in reads table");
        }
        let mut samples: Vec<i16> = Vec::new();
        self.signal.read_rows(&b.rows[r0..r1], &mut samples, &self.path);
        samples.iter().map(|&s| ((s as f32 + off) * scale) as f64).collect()
    }

    /// Reads only the signal chunks overlapping `[start, end)` samples (fewer VBZ decodes on trimmed/split reads).
    pub fn signal_pa_window(&self, batch: usize, row: usize, start: usize, end: usize) -> Result<Vec<f64>, usize> {
        let b = self.reads_batch(batch);
        let Some(&(off, scale)) = b.cal.get(row) else {
            eprintln!("Failed to get read {row}");
            bad_pod5(&self.path, "row out of range");
        };
        let (r0, r1) = (b.ends[row], b.ends[row + 1]);
        if r0 > r1 || r1 > b.rows.len() {
            bad_pod5(&self.path, "bad signal row range in reads table");
        }
        let mut samples: Vec<i16> = Vec::new();
        let (origin, total) = self.signal.read_rows_window(&b.rows[r0..r1], start, end, &mut samples, &self.path);
        if start >= total || end > total || end <= start {
            return Err(total);
        }
        let lo = start - origin;
        let hi = end - origin;
        if hi > samples.len() {
            return Err(total);
        }
        Ok(samples[lo..hi].iter().map(|&s| ((s as f32 + off) * scale) as f64).collect())
    }
}

/// Compact in-memory POD5 index (24 bytes/read) built directly from a directory in parallel.
pub struct CompactPod5Index {
    pub files: Vec<String>,
    /// UUID16 -> `(file_idx, batch_idx, row_idx)`.
    pub map: HashMap<[u8; 16], (u32, u32, u32)>,
}

impl CompactPod5Index {
    pub fn scan_dir(dir: &str) -> Self {
        let mut files = Vec::new();
        collect_pod5_files(std::path::Path::new(dir), &mut files);
        files.sort();
        let per_file: Vec<(u32, Vec<([u8; 16], u32, u32)>)> = files
            .par_iter()
            .enumerate()
            .map(|(fi, p)| (fi as u32, Pod5::read_id_bytes_only(p)))
            .collect();
        let total: usize = per_file.iter().map(|(_, v)| v.len()).sum();
        let mut map = HashMap::with_capacity(total);
        for (fi, entries) in per_file {
            for (u, bi, row) in entries {
                map.insert(u, (fi, bi, row));
            }
        }
        Self { files, map }
    }
}

pub fn collect_pod5_files(dir: &std::path::Path, out: &mut Vec<String>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_pod5_files(&p, out);
        } else if p.extension().and_then(|e| e.to_str()) == Some("pod5") {
            out.push(p.to_string_lossy().into_owned());
        }
    }
}

pub fn format_uuid_into(b: &[u8; 16], out: &mut String) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; 36];
    let mut k = 0;
    for (i, &byte) in b.iter().enumerate() {
        if matches!(i, 4 | 6 | 8 | 10) {
            buf[k] = b'-';
            k += 1;
        }
        buf[k] = HEX[(byte >> 4) as usize];
        buf[k + 1] = HEX[(byte & 0xf) as usize];
        k += 2;
    }
    out.push_str(std::str::from_utf8(&buf).unwrap());
}

/// Parses a standard hyphenated 36-char UUID string into 16 raw bytes.
pub fn parse_uuid(s: &str) -> Option<[u8; 16]> {
    let b = s.as_bytes();
    if b.len() != 36 || b[8] != b'-' || b[13] != b'-' || b[18] != b'-' || b[23] != b'-' {
        return None;
    }
    let hex = |c: u8| -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        }
    };
    let mut out = [0u8; 16];
    let mut p = 0;
    for slot in &mut out {
        if matches!(p, 8 | 13 | 18 | 23) {
            p += 1;
        }
        *slot = (hex(b[p])? << 4) | hex(b[p + 1])?;
        p += 2;
    }
    Some(out)
}

struct VbzScratch {
    decompressor: zstd::bulk::Decompressor<'static>,
    raw: Vec<u8>,
}

thread_local! {
    static VBZ_SCRATCH: std::cell::RefCell<VbzScratch> = std::cell::RefCell::new(VbzScratch {
        decompressor: zstd::bulk::Decompressor::new().unwrap(),
        raw: Vec::new(),
    });
}

/// VBZ: zstd frame over StreamVByte16-zigzag-delta encoded i16 samples.
fn vbz_decode(compressed: &[u8], n: usize, out: &mut Vec<i16>, path: &str) {
    if n == 0 {
        return;
    }
    let cap = n.div_ceil(8) + 2 * n + 16;
    VBZ_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        let VbzScratch { decompressor, raw } = &mut *sc;
        raw.clear();
        if raw.capacity() < cap {
            raw.reserve(cap);
        }
        decompressor
            .decompress_to_buffer(compressed, raw)
            .unwrap_or_else(|e| bad_pod5(path, &format!("vbz zstd decode failed: {e}")));
        let keys_len = n.div_ceil(8);
        if raw.len() < keys_len {
            bad_pod5(path, "vbz stream truncated (keys)");
        }
        let keys = &raw[..keys_len];
        let mut d = &raw[keys_len..];
        let mut prev = 0i16;
        out.reserve(n);
        let full_groups = n / 8;
        for &kb in &keys[..full_groups] {
            if kb == 0 {
                // Fast path: all 8 deltas are 1-byte (common in quiet signal stretches).
                if d.len() < 8 {
                    bad_pod5(path, "vbz stream truncated (data)");
                }
                for &zz in &d[..8] {
                    let v = zz as u16;
                    let delta = ((v >> 1) as i16) ^ -((v & 1) as i16);
                    prev = prev.wrapping_add(delta);
                    out.push(prev);
                }
                d = &d[8..];
            } else {
                for bit in 0..8 {
                    let zz: u16 = if (kb >> bit) & 1 == 0 {
                        if d.is_empty() {
                            bad_pod5(path, "vbz stream truncated (data)");
                        }
                        let v = d[0] as u16;
                        d = &d[1..];
                        v
                    } else {
                        if d.len() < 2 {
                            bad_pod5(path, "vbz stream truncated (data)");
                        }
                        let v = u16::from_le_bytes([d[0], d[1]]);
                        d = &d[2..];
                        v
                    };
                    let delta = ((zz >> 1) as i16) ^ -((zz & 1) as i16);
                    prev = prev.wrapping_add(delta);
                    out.push(prev);
                }
            }
        }
        let rem = n & 7;
        if rem > 0 {
            let kb = keys[full_groups];
            for bit in 0..rem {
                let zz: u16 = if (kb >> bit) & 1 == 0 {
                    if d.is_empty() {
                        bad_pod5(path, "vbz stream truncated (data)");
                    }
                    let v = d[0] as u16;
                    d = &d[1..];
                    v
                } else {
                    if d.len() < 2 {
                        bad_pod5(path, "vbz stream truncated (data)");
                    }
                    let v = u16::from_le_bytes([d[0], d[1]]);
                    d = &d[2..];
                    v
                };
                let delta = ((zz >> 1) as i16) ^ -((zz & 1) as i16);
                prev = prev.wrapping_add(delta);
                out.push(prev);
            }
        }
        // Shrink scratch if an abnormally huge chunk grew it past 4 MiB.
        if raw.capacity() > 4 * 1024 * 1024 {
            *raw = Vec::new();
        }
    });
}

/// Cap on simultaneously open POD5 files (bounded cleanly without mutating process RLIMIT_NOFILE).
static MAX_OPEN: LazyLock<usize> = LazyLock::new(|| {
    let mut rl = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut rl) } == 0 && rl.rlim_cur > 128 {
        ((rl.rlim_cur as usize) / 2).clamp(16, 2048)
    } else {
        64
    }
});

struct OpenCache {
    map: HashMap<String, (u64, Arc<Pod5>)>,
    tick: u64,
}

static OPEN: LazyLock<Mutex<OpenCache>> = LazyLock::new(|| Mutex::new(OpenCache { map: HashMap::new(), tick: 0 }));

fn open_cached(path: &str) -> Arc<Pod5> {
    let mut cache = OPEN.lock().unwrap();
    cache.tick += 1;
    let tick = cache.tick;
    if let Some(entry) = cache.map.get_mut(path) {
        entry.0 = tick;
        return entry.1.clone();
    }
    let limit = *MAX_OPEN;
    if cache.map.len() >= limit {
        if let Some(oldest) = cache.map.iter().min_by_key(|(_, (t, _))| *t).map(|(k, _)| k.clone()) {
            cache.map.remove(&oldest);
        }
    }
    drop(cache);
    let p = Arc::new(Pod5::open(path));
    let mut cache = OPEN.lock().unwrap();
    cache.tick += 1;
    let tick = cache.tick;
    cache.map.entry(path.to_string()).or_insert((tick, p)).1.clone()
}

/// Fills `r.raw` in pA, applying Dorado's ns/ts/sp slicing during chunk decode when present.
pub fn get_signal(r: &mut crate::reads::Read) {
    let p = open_cached(&r.filename);
    if r.signal_length > 0 {
        let split = r.read_id != r.read_id_fetch;
        let (start, end) = if split {
            (r.signal_start_coord + r.signal_trim, r.signal_start_coord + r.signal_length)
        } else {
            (r.signal_trim, r.signal_length)
        };
        if start < 0 || end <= start {
            let tags = if split { format!("sp={}, ", r.signal_start_coord) } else { String::new() };
            eprintln!(
                "Warning: {}signal bounds out of range for readID {} ({tags}ns={}, ts={}). Skipping read.",
                if split { "split-read " } else { "" },
                r.read_id,
                r.signal_length,
                r.signal_trim
            );
            r.raw.clear();
            r.qc_passed = false;
            return;
        }
        match p.signal_pa_window(r.pod5_batch, r.pod5_row, start as usize, end as usize) {
            Ok(raw) => r.raw = raw,
            Err(total) => {
                let tags = if split { format!("sp={}, ", r.signal_start_coord) } else { String::new() };
                eprintln!(
                    "Warning: {}signal bounds out of range for readID {} ({tags}ns={}, ts={}, {}signal length={total}). Skipping read.",
                    if split { "split-read " } else { "" },
                    r.read_id,
                    r.signal_length,
                    r.signal_trim,
                    if split { "parent " } else { "" }
                );
                r.raw.clear();
                r.qc_passed = false;
            }
        }
        return;
    }
    r.raw = p.signal_pa(r.pod5_batch, r.pod5_row);
    if r.raw.is_empty() {
        eprintln!("Empty signal found in pod5 file.");
        eprintln!("   ReadID: {}", r.read_id);
        eprintln!("   Filename: {}", r.filename);
        std::process::exit(1);
    }
}

/// Resolves `(batch, row)` inside `path` when using Dorado's `fn:Z:` tag without an index.
pub fn resolve_read_in_file(path: &str, read_id: &str) -> Option<(usize, usize)> {
    let uuid = parse_uuid(read_id)?;
    let p = open_cached(path);
    p.find_read(&uuid)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn svb16_roundtrip() {
        let orig: Vec<i16> = (0..1000).map(|i| ((i * 73) % 900) as i16 - 450).collect();
        let mut keys = vec![0u8; orig.len().div_ceil(8)];
        let mut data = Vec::new();
        let mut prev = 0i16;
        for (i, &v) in orig.iter().enumerate() {
            let d = v.wrapping_sub(prev);
            prev = v;
            let zz = ((d << 1) ^ (d >> 15)) as u16;
            if zz < 256 {
                data.push(zz as u8);
            } else {
                keys[i / 8] |= 1 << (i % 8);
                data.extend_from_slice(&zz.to_le_bytes());
            }
        }
        let mut buf = keys;
        buf.extend_from_slice(&data);
        let compressed = zstd::bulk::compress(&buf, 1).unwrap();
        let mut dec = Vec::new();
        vbz_decode(&compressed, orig.len(), &mut dec, "test");
        assert_eq!(dec, orig);
    }

    #[test]
    fn uuid_roundtrip() {
        let raw = [0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10];
        let mut s = String::new();
        format_uuid_into(&raw, &mut s);
        assert_eq!(s, "01234567-89ab-cdef-fedc-ba9876543210");
        assert_eq!(parse_uuid(&s), Some(raw));
    }

    #[test]
    fn arrow_free_reads_real_pod5() {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/remora/can_reads.pod5");
        if !std::path::Path::new(p).exists() {
            return;
        }
        let ids = Pod5::read_ids_only(p);
        assert!(!ids.is_empty());
        let reader = Pod5::open(p);
        let sig = reader.signal_pa(0, 0);
        assert!(sig.len() > 100);
    }
}
