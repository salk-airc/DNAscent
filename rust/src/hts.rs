use rust_htslib::bam::record::{Aux, Cigar, Record};
use rust_htslib::bam::{self, Read as _};

/// Dense replacement for the C++ std::map<unsigned, T> coordinate maps; keys are small and dense.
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
    /// map.at(k)
    #[inline]
    pub fn at(&self, k: usize) -> T {
        if !self.contains(k) {
            crate::common::fail("terminate called after throwing an instance of 'std::out_of_range'\n  what():  map::at");
        }
        self.vals[k]
    }
    /// map[k] read: absent keys read as T::default()
    #[allow(dead_code)]
    #[inline]
    pub fn get_or_default(&self, k: usize) -> T {
        if self.contains(k) {
            self.vals[k]
        } else {
            T::default()
        }
    }
    /// map[k] as an lvalue: absent keys are inserted with T::default()
    #[inline]
    pub fn get_or_insert_default(&mut self, k: usize) -> T {
        if !self.contains(k) {
            self.insert(k, T::default());
        }
        self.vals[k]
    }
    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.present.iter().filter(|p| **p).count()
    }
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
        ref_start: record.pos() as i32,
        ref_end: 0,
    };
    let mut qpos: u32 = 0;
    let mut rpos: i32 = 0;
    let cigar = record.raw_cigar();
    let n = cigar.len();
    let ops: Box<dyn Iterator<Item = usize>> = if record.is_reverse() { Box::new((0..n).rev()) } else { Box::new(0..n) };
    for i in ops {
        let op = cigar[i] & 0xf;
        let ol = (cigar[i] >> 4) as i32;
        match op {
            // M, =, X
            0 | 7 | 8 => {
                for j in rpos..rpos + ol {
                    m.ref_to_query.insert(j as usize, qpos);
                    m.query_to_ref.insert(qpos as usize, j as u32);
                    m.ref_to_del.insert(j as usize, false);
                    qpos += 1;
                }
                rpos += ol;
            }
            // D, N
            2 | 3 => {
                for j in rpos..rpos + ol {
                    m.ref_to_query.insert(j as usize, qpos);
                    m.query_to_ref.insert(qpos as usize, j as u32);
                    m.ref_to_del.insert(j as usize, true);
                }
                rpos += ol;
            }
            // S, I: the C++ writes ref keys ahead of rpos without advancing it
            4 | 1 => {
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

/// getRefEnd: (refStart, refEnd)
pub fn ref_span(record: &Record) -> (i32, i32) {
    let mut rpos = 0i32;
    for c in record.raw_cigar() {
        let op = c & 0xf;
        if matches!(op, 0 | 7 | 8 | 2 | 3) {
            rpos += (c >> 4) as i32;
        }
    }
    (record.pos() as i32, record.pos() as i32 + rpos)
}

#[allow(dead_code)]
pub fn indel_fast_fail(record: &Record, max_i: i32, max_d: i32) -> bool {
    for c in record.cigar().iter() {
        match c {
            Cigar::Del(l) | Cigar::RefSkip(l) if *l as i32 >= max_d => return true,
            Cigar::Ins(l) if *l as i32 >= max_i => return true,
            _ => {}
        }
    }
    false
}

pub fn query_sequence(record: &Record) -> String {
    let seq = record.seq();
    let enc = seq.encoded;
    let n = seq.len();
    let mut s = String::with_capacity(n);
    for i in 0..n {
        let b = (enc[i / 2] >> ((1 - (i % 2)) * 4)) & 0xf;
        s.push(match b {
            1 => 'A',
            2 => 'C',
            4 => 'G',
            8 => 'T',
            15 => 'N',
            _ => crate::common::fail("terminate called after throwing an instance of 'ParsingError'\n  what():  Parsing error reading BAM file."),
        });
    }
    s
}

pub fn aux_int(record: &Record, tag: &[u8]) -> Option<i64> {
    match record.aux(tag) {
        Ok(Aux::I8(v)) => Some(v as i64),
        Ok(Aux::U8(v)) => Some(v as i64),
        Ok(Aux::I16(v)) => Some(v as i64),
        Ok(Aux::U16(v)) => Some(v as i64),
        Ok(Aux::I32(v)) => Some(v as i64),
        Ok(Aux::U32(v)) => Some(v as i64),
        Ok(Aux::Float(v)) => Some(v as i64),
        Ok(Aux::Double(v)) => Some(v as i64),
        Ok(_) => Some(0),
        Err(_) => None,
    }
}

pub fn aux_str(record: &Record, tag: &[u8]) -> Option<String> {
    match record.aux(tag) {
        Ok(Aux::String(s)) => Some(s.to_string()),
        Ok(_) => Some(String::new()),
        Err(_) => None,
    }
}

/// ML-style B-array values as integers (bam_auxB2i)
pub fn aux_b_ints(record: &Record, tag: &[u8]) -> Option<Vec<i64>> {
    let v = match record.aux(tag) {
        Ok(Aux::ArrayU8(a)) => a.iter().map(|x| x as i64).collect(),
        Ok(Aux::ArrayI8(a)) => a.iter().map(|x| x as i64).collect(),
        Ok(Aux::ArrayU16(a)) => a.iter().map(|x| x as i64).collect(),
        Ok(Aux::ArrayI16(a)) => a.iter().map(|x| x as i64).collect(),
        Ok(Aux::ArrayU32(a)) => a.iter().map(|x| x as i64).collect(),
        Ok(Aux::ArrayI32(a)) => a.iter().map(|x| x as i64).collect(),
        Ok(Aux::ArrayFloat(a)) => a.iter().map(|x| x as i64).collect(),
        Ok(_) => Vec::new(),
        Err(_) => return None,
    };
    Some(v)
}

pub fn open_bam(path: &str) -> bam::Reader {
    bam::Reader::from_path(path).unwrap_or_else(|_| crate::data_io::io_fail(path))
}

/// countRecords
pub fn count_records(path: &str, min_q: i32, min_l: i32) -> u32 {
    print!("Scanning bam file...");
    let _ = std::io::Write::flush(&mut std::io::stdout());
    let mut reader = open_bam(path);
    let mut rec = Record::new();
    let mut n = 0;
    while let Some(Ok(())) = reader.read(&mut rec) {
        let (s, e) = ref_span(&rec);
        if rec.mapq() as i32 >= min_q && e - s >= min_l && rec.seq_len() != 0 {
            n += 1;
        }
    }
    println!("ok.");
    n
}
