use std::io::Write;
use std::time::Instant;

pub const VERSION: &str = "5.0.0";

pub fn show_version(_args: &[String]) -> i32 {
    println!("Version: {VERSION}");
    println!("Written by Michael Boemo, Department of Pathology, University of Cambridge.");
    println!("Please submit bug reports to GitHub Issues.");
    0
}

/// Print an error the way an uncaught C++ exception surfaces it, then exit non-zero.
pub fn fail(msg: impl std::fmt::Display) -> ! {
    let _ = std::io::stdout().flush();
    eprintln!("{msg}");
    std::process::exit(1);
}

pub fn exit_failure_stdout(msg: impl std::fmt::Display) -> ! {
    println!("{msg}");
    std::process::exit(1);
}

pub struct ProgressBar {
    start: Instant,
    max: u32,
    digits: usize,
    with_fail: bool,
}

impl ProgressBar {
    pub fn new(max: u32, with_fail: bool) -> Self {
        ProgressBar { start: Instant::now(), max, digits: max.to_string().len() + 1, with_fail }
    }

    pub fn display(&self, current: u32, failed: u32) {
        let elapsed = self.start.elapsed().as_secs_f64();
        let progress = current as f64 / self.max as f64;
        if progress <= 1.0 {
            let bar_width = 35u32;
            let mut s = String::with_capacity(96);
            s.push('[');
            let pos = (bar_width as f64 * progress) as u32;
            for i in 0..bar_width {
                s.push(if i < pos { '=' } else if i == pos { '>' } else { ' ' });
            }
            s.push_str(&format!("] {:>3}%  ", (progress * 100.0) as i32));
            s.push_str(&format!("{:>w$}/{}  ", current, self.max, w = self.digits));
            let est = (elapsed * (self.max as f64 / current as f64 - 1.0)) as u32;
            let (h, m, sec) = (est / 3600, (est % 3600) / 60, (est % 3600) % 60);
            s.push_str(&format!("{:>2}hr{:>2}min{:>2}sec  ", h, m, sec));
            if self.with_fail {
                s.push_str(&format!("failed: {:>w$}{:>3}", failed, "\r", w = self.digits));
            } else {
                s.push('\r');
            }
            let mut out = std::io::stdout().lock();
            let _ = out.write_all(s.as_bytes());
            let _ = out.flush();
        }
    }
}

pub fn reverse_complement(seq: &str) -> String {
    seq.bytes()
        .rev()
        .map(|c| match c {
            b'A' => 'T',
            b'T' => 'A',
            b'G' => 'C',
            b'C' => 'G',
            b'U' => 'A',
            b'Y' => 'R',
            b'R' => 'Y',
            b'K' => 'M',
            b'M' => 'K',
            b'B' => 'V',
            b'D' => 'H',
            b'H' => 'D',
            b'V' => 'B',
            b'N' => 'N',
            b'W' => 'W',
            b'S' => 'S',
            _ => exit_failure_stdout(format!(
                "Exiting with error.  Invalid character {} passed to reverse complement function - must be IUPAC character.",
                c as char
            )),
        })
        .collect()
}

pub fn vector_mean(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut t = 0.0;
    for x in v {
        t += *x;
    }
    t / v.len() as f64
}

pub fn vector_stdv(v: &[f64], mean: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut t = 0.0;
    for x in v {
        t += (*x - mean).powf(2.0);
    }
    (t / v.len() as f64).sqrt()
}

/// Port of DNAscent's split(): whitespace delimiters collapse runs, other delimiters trim tokens.
pub fn split(s: &str, delim: char) -> Vec<String> {
    if delim.is_ascii_whitespace() {
        return s.split_ascii_whitespace().map(str::to_string).collect();
    }
    let mut out: Vec<String> = s.split(delim).map(|t| t.trim_matches([' ', '\t', '\n', '\r']).to_string()).collect();
    // std::getline does not yield a trailing empty token
    if s.is_empty() || s.ends_with(delim) {
        out.pop();
    }
    out
}

pub fn get_ext(filename: &str) -> &str {
    match filename.rfind('.') {
        Some(0) | None => "",
        Some(i) => &filename[i + 1..],
    }
}

pub fn strip_extension(filename: &str) -> String {
    match filename.rfind('.') {
        Some(i) => filename[..i].to_string(),
        None => filename.to_string(),
    }
}

/// printf("%f") formatting as std::to_string(double) produces it.
pub fn fmt_f(x: f64) -> String {
    if x.is_nan() {
        return if x.is_sign_negative() { "-nan".into() } else { "nan".into() };
    }
    if x.is_infinite() {
        return if x < 0.0 { "-inf".into() } else { "inf".into() };
    }
    format!("{x:.6}")
}

/// C++ std::stoi/stoul/stod accept a leading numeric prefix and ignore trailing junk.
pub fn stoi(s: &str) -> i64 {
    let t = s.trim_start();
    let b = t.as_bytes();
    let mut end = 0;
    if end < b.len() && (b[end] == b'-' || b[end] == b'+') {
        end += 1;
    }
    let digits_start = end;
    while end < b.len() && b[end].is_ascii_digit() {
        end += 1;
    }
    if end == digits_start {
        fail("terminate called after throwing an instance of 'std::invalid_argument'\n  what():  stoi");
    }
    t[..end].parse().unwrap_or_else(|_| fail("terminate called after throwing an instance of 'std::out_of_range'\n  what():  stoi"))
}

/// Parses a leading floating-point prefix in O(L) time (C++ std::stod / atof semantics).
fn float_prefix_end(t: &str) -> usize {
    let b = t.as_bytes();
    let mut i = 0;
    if i < b.len() && matches!(b[i], b'+' | b'-') {
        i += 1;
    }
    let start_digits = i;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    if i < b.len() && b[i] == b'.' {
        i += 1;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
    }
    if i == start_digits || (i == start_digits + 1 && b[start_digits] == b'.') {
        // Check nan / inf
        let rest = t[start_digits..].as_bytes();
        if rest.len() >= 3 && (rest[..3].eq_ignore_ascii_case(b"nan") || rest[..3].eq_ignore_ascii_case(b"inf")) {
            let mut end = start_digits + 3;
            if rest.len() >= 8 && rest[..8].eq_ignore_ascii_case(b"infinity") {
                end = start_digits + 8;
            }
            return end;
        }
        return 0;
    }
    if i < b.len() && matches!(b[i], b'e' | b'E') {
        let save = i;
        i += 1;
        if i < b.len() && matches!(b[i], b'+' | b'-') {
            i += 1;
        }
        let exp_start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        if i == exp_start {
            i = save;
        }
    }
    i
}

pub fn stod(s: &str) -> f64 {
    let t = s.trim_start();
    let end = float_prefix_end(t);
    if end > 0 {
        if let Ok(v) = t[..end].parse::<f64>() {
            return v;
        }
    }
    fail("terminate called after throwing an instance of 'std::invalid_argument'\n  what():  stod")
}

/// C atof(): numeric prefix, 0.0 when none.
pub fn atof(s: &str) -> f64 {
    let t = s.trim_start();
    let end = float_prefix_end(t);
    if end > 0 {
        t[..end].parse::<f64>().unwrap_or(0.0)
    } else {
        0.0
    }
}

/// Exact port of libstdc++ std::sort (introsort + final insertion sort). Used wherever a
/// C++ std::sort may see NaNs, where the resulting order depends on the algorithm.
pub fn cxx_sort<T: Copy>(v: &mut [T], less: impl Fn(&T, &T) -> bool + Copy) {
    let n = v.len();
    if n == 0 {
        return;
    }
    let depth = (usize::BITS - 1 - n.leading_zeros()) as usize * 2;
    introsort_loop(v, 0, n, depth, less);
    final_insertion_sort(v, 0, n, less);
}

const S_THRESHOLD: usize = 16;

fn introsort_loop<T: Copy>(v: &mut [T], first: usize, mut last: usize, mut depth: usize, less: impl Fn(&T, &T) -> bool + Copy) {
    while last - first > S_THRESHOLD {
        if depth == 0 {
            partial_sort_all(v, first, last, less);
            return;
        }
        depth -= 1;
        let cut = unguarded_partition_pivot(v, first, last, less);
        introsort_loop(v, cut, last, depth, less);
        last = cut;
    }
}

fn unguarded_partition_pivot<T: Copy>(v: &mut [T], first: usize, last: usize, less: impl Fn(&T, &T) -> bool + Copy) -> usize {
    let mid = first + (last - first) / 2;
    move_median_to_first(v, first, first + 1, mid, last - 1, less);
    unguarded_partition(v, first + 1, last, first, less)
}

fn move_median_to_first<T: Copy>(v: &mut [T], result: usize, a: usize, b: usize, c: usize, less: impl Fn(&T, &T) -> bool) {
    if less(&v[a], &v[b]) {
        if less(&v[b], &v[c]) {
            v.swap(result, b)
        } else if less(&v[a], &v[c]) {
            v.swap(result, c)
        } else {
            v.swap(result, a)
        }
    } else if less(&v[a], &v[c]) {
        v.swap(result, a)
    } else if less(&v[b], &v[c]) {
        v.swap(result, c)
    } else {
        v.swap(result, b)
    }
}

fn unguarded_partition<T: Copy>(v: &mut [T], mut first: usize, mut last: usize, pivot: usize, less: impl Fn(&T, &T) -> bool) -> usize {
    loop {
        while less(&v[first], &v[pivot]) {
            first += 1;
        }
        last -= 1;
        while less(&v[pivot], &v[last]) {
            last -= 1;
        }
        if first >= last {
            return first;
        }
        v.swap(first, last);
        first += 1;
    }
}

fn final_insertion_sort<T: Copy>(v: &mut [T], first: usize, last: usize, less: impl Fn(&T, &T) -> bool + Copy) {
    if last - first > S_THRESHOLD {
        insertion_sort(v, first, first + S_THRESHOLD, less);
        for i in first + S_THRESHOLD..last {
            unguarded_linear_insert(v, i, less);
        }
    } else {
        insertion_sort(v, first, last, less);
    }
}

fn insertion_sort<T: Copy>(v: &mut [T], first: usize, last: usize, less: impl Fn(&T, &T) -> bool + Copy) {
    if first == last {
        return;
    }
    for i in first + 1..last {
        if less(&v[i], &v[first]) {
            let val = v[i];
            v.copy_within(first..i, first + 1);
            v[first] = val;
        } else {
            unguarded_linear_insert(v, i, less);
        }
    }
}

fn unguarded_linear_insert<T: Copy>(v: &mut [T], mut last: usize, less: impl Fn(&T, &T) -> bool) {
    let val = v[last];
    while last > 0 && less(&val, &v[last - 1]) {
        v[last] = v[last - 1];
        last -= 1;
    }
    v[last] = val;
}

fn partial_sort_all<T: Copy>(v: &mut [T], first: usize, last: usize, less: impl Fn(&T, &T) -> bool + Copy) {
    let s = &mut v[first..last];
    make_heap(s, less);
    let mut end = s.len();
    while end > 1 {
        end -= 1;
        let value = s[end];
        s[end] = s[0];
        adjust_heap(s, 0, end, value, less);
    }
}

fn make_heap<T: Copy>(s: &mut [T], less: impl Fn(&T, &T) -> bool + Copy) {
    let len = s.len();
    if len < 2 {
        return;
    }
    let mut parent = (len - 2) / 2;
    loop {
        let value = s[parent];
        adjust_heap(s, parent, len, value, less);
        if parent == 0 {
            return;
        }
        parent -= 1;
    }
}

fn adjust_heap<T: Copy>(s: &mut [T], mut hole: usize, len: usize, value: T, less: impl Fn(&T, &T) -> bool) {
    let top = hole;
    let mut second = hole;
    while second < (len - 1) / 2 {
        second = 2 * (second + 1);
        if less(&s[second], &s[second - 1]) {
            second -= 1;
        }
        s[hole] = s[second];
        hole = second;
    }
    if len & 1 == 0 && second == (len - 2) / 2 {
        second = 2 * (second + 1);
        s[hole] = s[second - 1];
        hole = second - 1;
    }
    let mut parent = if hole > 0 { (hole - 1) / 2 } else { 0 };
    while hole > top && less(&s[parent], &value) {
        s[hole] = s[parent];
        hole = parent;
        parent = if hole > 0 { (hole - 1) / 2 } else { 0 };
    }
    s[hole] = value;
}

pub fn sort_f64(v: &mut [f64]) {
    if v.iter().any(|x| x.is_nan()) {
        cxx_sort(v, |a, b| a < b);
    } else {
        v.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
    }
}

/// Element at sorted position k, matching std::sort + index (O(n) when no NaN).
pub fn sorted_nth_f64(v: &mut [f64], k: usize) -> f64 {
    if v.iter().any(|x| x.is_nan()) {
        cxx_sort(v, |a, b| a < b);
        v[k]
    } else {
        *v.select_nth_unstable_by(k, |a, b| a.partial_cmp(b).unwrap()).1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cxx_sort_handles_nan_without_panic() {
        for n in [1usize, 2, 16, 17, 32, 64, 200] {
            let mut v: Vec<f64> = (0..n).map(|i| (n - i) as f64).collect();
            v[0] = 1e9;
            if n > 1 {
                v[1] = f64::NAN;
            }
            if n > 17 {
                v[17] = -1e9;
            }
            sort_f64(&mut v);
            let mut v2 = vec![f64::NAN; n];
            if n > 20 {
                v2[20] = -5.0;
                v2[0] = 5.0;
            }
            sort_f64(&mut v2);
        }
    }

    #[test]
    fn cxx_sort_matches_std_without_nan() {
        let mut seed = 12345u64;
        for n in [0usize, 1, 2, 5, 16, 17, 100, 1000] {
            let mut v: Vec<f64> = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((seed >> 33) % 50) as f64
                })
                .collect();
            let mut w = v.clone();
            cxx_sort(&mut v, |a, b| a < b);
            w.sort_by(|a, b| a.partial_cmp(b).unwrap());
            assert_eq!(v, w);
        }
    }

    #[test]
    fn printf_format() {
        assert_eq!(fmt_f(0.0119775), "0.011978");
        assert_eq!(fmt_f(-0.0), "-0.000000");
        assert_eq!(fmt_f(f64::NAN), "nan");
        assert_eq!(get_ext("a/b.pod5"), "pod5");
        assert_eq!(get_ext(".bam"), "");
    }
}

/// An uncaught C++ exception: libstdc++ prints this and aborts.
pub fn throw(name: &str, what: impl std::fmt::Display) -> ! {
    eprintln!("terminate called after throwing an instance of '{name}'\n  what():  {what}");
    std::process::abort()
}

/// strftime of the local time, e.g. "%d/%m/%Y %H:%M:%S".
pub fn local_time(fmt: &str) -> String {
    unsafe {
        let t = libc::time(std::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        libc::localtime_r(&t, &mut tm);
        let mut buf = [0u8; 128];
        let f = std::ffi::CString::new(fmt).unwrap();
        let n = libc::strftime(buf.as_mut_ptr() as *mut libc::c_char, buf.len(), f.as_ptr(), &tm);
        String::from_utf8_lossy(&buf[..n]).into_owned()
    }
}

/// Thread-safe error message formatter (replaces non-thread-safe libc::strerror).
#[allow(dead_code)]
pub fn strerror(e: &std::io::Error) -> String {
    e.to_string()
}
