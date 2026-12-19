//! GPU inference for the detect CNN: the layers of cnn.rs in FP32, batched across reads on one device.
//! NVIDIA GPUs run through CUDA: kernels (src/kernels.cu) ship as PTX that the driver JIT-compiles, and only libcuda is
//! loaded at run time, so the binary builds without CUDA and needs nothing on the GPU machine beyond the NVIDIA driver.
//! Other GPUs (AMD, Intel, Apple) run the same network through wgpu on Vulkan or Metal (src/webgpu.rs). One thread owns
//! the device; workers queue reads and block for their result, and the GPU takes every read waiting at each batch.

use crate::cnn::{Model, HID, RAWDEPTH};
use libloading::os::unix::Library;
use std::collections::VecDeque;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};

/// Rows (positions plus zero gaps) per batch. Activations take ROWS * 256 floats per buffer.
pub(crate) const ROWS: usize = 1 << 16;
/// Zero rows before, between and after segments; at least the widest 'same' padding (k = 17).
pub(crate) const GAP: usize = 8;
/// Reads longer than TILE + 2 * MARGIN run as tiles; each output depends on at most 124 positions either side.
const TILE: usize = 16384;
const MARGIN: usize = 128;

const PTX: &str = include_str!("kernels.ptx");

pub(crate) type Res = Result<(), String>;

/// One device that runs the network over a packed batch: `rows` rows of signal, k-mer indices and the valid mask in,
/// [rows, 3] probabilities out.
pub(crate) trait Backend {
    fn run(&mut self, rows: usize, sig: &[f32], core: &[i32], res: &[i32], valid: &[u8], out: &mut [f32]) -> Res;
}
type Ptr = u64;

struct Api {
    _libs: Vec<Library>,
    cu_get_error_string: unsafe extern "C" fn(c_int, *mut *const c_char) -> c_int,
    cu_mem_alloc: unsafe extern "C" fn(*mut Ptr, usize) -> c_int,
    cu_memcpy_htod: unsafe extern "C" fn(Ptr, *const c_void, usize) -> c_int,
    cu_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, Ptr, usize) -> c_int,
    cu_launch_kernel: unsafe extern "C" fn(*mut c_void, u32, u32, u32, u32, u32, u32, u32, *mut c_void, *mut *mut c_void, *mut *mut c_void) -> c_int,
    cu_ctx_synchronize: unsafe extern "C" fn() -> c_int,
}

fn open(names: &[&str]) -> Result<Library, String> {
    for n in names {
        if let Ok(l) = unsafe { Library::open(Some(*n), libc::RTLD_NOW) } {
            return Ok(l);
        }
    }
    Err(format!("could not load {} (NVIDIA driver)", names[0]))
}

macro_rules! sym {
    ($lib:expr, $name:literal) => {
        *unsafe { $lib.get(concat!($name, "\0").as_bytes()) }.map_err(|e| format!("{}: {e}", $name))?
    };
}

impl Api {
    fn check(&self, r: c_int, what: &str) -> Res {
        if r == 0 {
            return Ok(());
        }
        let mut s: *const c_char = std::ptr::null();
        unsafe { (self.cu_get_error_string)(r, &mut s) };
        let msg = if s.is_null() { format!("error {r}") } else { unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned() };
        Err(format!("{what}: {msg}"))
    }
    fn alloc(&self, bytes: usize) -> Result<Ptr, String> {
        let mut p = 0;
        self.check(unsafe { (self.cu_mem_alloc)(&mut p, bytes.max(4)) }, "cuMemAlloc")?;
        Ok(p)
    }
    fn upload<T>(&self, d: Ptr, v: &[T]) -> Res {
        self.check(unsafe { (self.cu_memcpy_htod)(d, v.as_ptr() as *const c_void, std::mem::size_of_val(v)) }, "cuMemcpyHtoD")
    }
    fn to_device<T>(&self, v: &[T]) -> Result<Ptr, String> {
        let d = self.alloc(std::mem::size_of_val(v))?;
        self.upload(d, v)?;
        Ok(d)
    }
    fn launch(&self, f: *mut c_void, n: usize, block: u32, args: &mut [*mut c_void]) -> Res {
        self.launch2(f, (n.div_ceil(block as usize) as u32, 1), block, args)
    }
    fn launch2(&self, f: *mut c_void, grid: (u32, u32), block: u32, args: &mut [*mut c_void]) -> Res {
        let r = unsafe { (self.cu_launch_kernel)(f, grid.0, grid.1, 1, block, 1, 1, 0, std::ptr::null_mut(), args.as_mut_ptr(), std::ptr::null_mut()) };
        self.check(r, "cuLaunchKernel")
    }
}

/// Raw kernel-argument list: pointers to each argument value, as cuLaunchKernel takes them.
macro_rules! args {
    ($($a:expr),*) => {{
        [$((&$a) as *const _ as *mut c_void),*]
    }};
}

struct DConv {
    k: usize,
    cin: usize,
    cout: usize,
    w: Ptr,
    b: Ptr,
}
struct DSep {
    k: usize,
    cin: usize,
    cout: usize,
    dw: Ptr,
    pw: Ptr,
    b: Ptr,
}
struct DBn {
    sc: Ptr,
    of: Ptr,
}

struct Device {
    name: String,
    api: Api,
    f_conv: *mut c_void,
    f_gru: *mut c_void,
    f_dw: *mut c_void,
    f_dense: *mut c_void,
    gru: Ptr,
    ec: Ptr,
    er: Ptr,
    conv1: (DConv, DBn),
    blocks: Vec<(Vec<(DSep, DBn)>, (DConv, DBn))>,
    conv2: (DConv, DBn),
    conv3: (DConv, DBn),
    conv4: DConv,
    ones: Ptr,
    zeros: Ptr,
    dense_w: Ptr,
    dense_b: Ptr,
    sig: Ptr,
    core: Ptr,
    res: Ptr,
    valid: Ptr,
    x: Ptr,
    buf: [Ptr; 5],
    out: Ptr,
}

impl Device {
    fn new(m: &Model, ordinal: i32) -> Result<Device, String> {
        let cuda = open(&["libcuda.so.1", "libcuda.so"])?;
        let cu_init: unsafe extern "C" fn(u32) -> c_int = sym!(cuda, "cuInit");
        let cu_device_get: unsafe extern "C" fn(*mut c_int, c_int) -> c_int = sym!(cuda, "cuDeviceGet");
        let cu_primary_ctx_retain: unsafe extern "C" fn(*mut *mut c_void, c_int) -> c_int = sym!(cuda, "cuDevicePrimaryCtxRetain");
        let cu_ctx_set_current: unsafe extern "C" fn(*mut c_void) -> c_int = sym!(cuda, "cuCtxSetCurrent");
        let cu_module_load_data: unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> c_int = sym!(cuda, "cuModuleLoadData");
        let cu_module_get_function: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> c_int = sym!(cuda, "cuModuleGetFunction");
        let api = Api {
            cu_get_error_string: sym!(cuda, "cuGetErrorString"),
            cu_mem_alloc: sym!(cuda, "cuMemAlloc_v2"),
            cu_memcpy_htod: sym!(cuda, "cuMemcpyHtoD_v2"),
            cu_memcpy_dtoh: sym!(cuda, "cuMemcpyDtoH_v2"),
            cu_launch_kernel: sym!(cuda, "cuLaunchKernel"),
            cu_ctx_synchronize: sym!(cuda, "cuCtxSynchronize"),
            _libs: vec![cuda],
        };

        api.check(unsafe { cu_init(0) }, "cuInit")?;
        let mut dev = 0;
        api.check(unsafe { cu_device_get(&mut dev, ordinal) }, &format!("cuDeviceGet({ordinal})"))?;
        let mut ctx = std::ptr::null_mut();
        api.check(unsafe { cu_primary_ctx_retain(&mut ctx, dev) }, "cuDevicePrimaryCtxRetain")?;
        api.check(unsafe { cu_ctx_set_current(ctx) }, "cuCtxSetCurrent")?;
        let ptx = CString::new(PTX).unwrap();
        let mut module = std::ptr::null_mut();
        api.check(unsafe { cu_module_load_data(&mut module, ptx.as_ptr() as *const c_void) }, "cuModuleLoadData")?;
        let func = |name: &CStr| -> Result<*mut c_void, String> {
            let mut f = std::ptr::null_mut();
            api.check(unsafe { cu_module_get_function(&mut f, module, name.as_ptr()) }, "cuModuleGetFunction")?;
            Ok(f)
        };
        let (f_gru, f_dw, f_dense, f_conv) = (func(c"gru_embed")?, func(c"dwconv")?, func(c"dense_softmax")?, func(c"conv")?);

        let mut p = Vec::with_capacity(2544);
        for v in [&m.gru1.w, &m.gru1.bi, &m.gru1.br, &m.gru1.u, &m.gru2.w, &m.gru2.bi, &m.gru2.br, &m.gru2.u] {
            p.extend_from_slice(v);
        }
        assert_eq!(p.len(), 2544);
        let conv = |c: &crate::cnn::Conv| -> Result<DConv, String> { Ok(DConv { k: c.k, cin: c.cin, cout: c.cout, w: api.to_device(&c.w)?, b: api.to_device(&c.b)? }) };
        let bn = |b: &crate::cnn::Bn| -> Result<DBn, String> { Ok(DBn { sc: api.to_device(&b.scale)?, of: api.to_device(&b.offset)? }) };
        let sep = |s: &crate::cnn::SepConv| -> Result<DSep, String> {
            Ok(DSep { k: s.k, cin: s.cin, cout: s.cout, dw: api.to_device(&s.dw)?, pw: api.to_device(&s.pw)?, b: api.to_device(&s.b)? })
        };
        let mut blocks = Vec::new();
        for blk in &m.blocks {
            let seps = blk.seps.iter().map(|(s, b)| Ok((sep(s)?, bn(b)?))).collect::<Result<Vec<_>, String>>()?;
            blocks.push((seps, (conv(&blk.short.0)?, bn(&blk.short.1)?)));
        }
        Ok(Device {
            name: device_name(&api._libs[0], dev),
            f_conv,
            f_gru,
            f_dw,
            f_dense,
            gru: api.to_device(&p)?,
            ec: api.to_device(&m.emb_core)?,
            er: api.to_device(&m.emb_res)?,
            conv1: (conv(&m.conv1.0)?, bn(&m.conv1.1)?),
            blocks,
            conv2: (conv(&m.conv2.0)?, bn(&m.conv2.1)?),
            conv3: (conv(&m.conv3.0)?, bn(&m.conv3.1)?),
            conv4: conv(&m.conv4)?,
            ones: api.to_device(&[1.0f32; 64])?,
            zeros: api.to_device(&[0.0f32; 64])?,
            dense_w: api.to_device(&m.dense_w)?,
            dense_b: api.to_device(&m.dense_b)?,
            sig: api.alloc(ROWS * RAWDEPTH * 4)?,
            core: api.alloc(ROWS * 4)?,
            res: api.alloc(ROWS * 4)?,
            valid: api.alloc(ROWS)?,
            x: api.alloc(ROWS * 64 * 4)?,
            buf: [api.alloc(ROWS * 256 * 4)?, api.alloc(ROWS * 256 * 4)?, api.alloc(ROWS * 256 * 4)?, api.alloc(ROWS * 256 * 4)?, api.alloc(ROWS * 256 * 4)?],
            out: api.alloc(ROWS * 3 * 4)?,
            api,
        })
    }

    /// One launch: y [rows, cout] = the k-tap convolution of x [rows, cin] with w [k, cin, cout], then bias, batch norm
    /// (sc, of) and tanh if act, on rows holding a position and 0 on gap rows. With res, y = tanh(res + that) instead:
    /// the block's residual add.
    #[allow(clippy::too_many_arguments)]
    fn conv(&self, x: Ptr, w: Ptr, k: usize, cin: usize, cout: usize, b: Ptr, bn: (Ptr, Ptr), act: bool, res: Ptr, y: Ptr, rows: usize) -> Res {
        let (rows_i, n_i, k_i, taps, act_i) = (rows as c_int, cout as c_int, cin as c_int, k as c_int, act as c_int);
        let grid = ((cout / 64) as u32, rows.div_ceil(64) as u32);
        self.api.launch2(self.f_conv, grid, 256, &mut args!(x, w, y, b, bn.0, bn.1, self.valid, res, rows_i, n_i, k_i, taps, act_i))
    }

    /// Runs the network over `rows` uploaded rows; result in self.out as [rows, 3].
    fn forward(&self, rows: usize) -> Res {
        let rows_i = rows as c_int;
        self.api.launch(self.f_gru, rows, 128, &mut args!(self.sig, self.core, self.res, self.valid, rows_i, self.gru, self.ec, self.er, self.x))?;
        let full = |c: &DConv, bn: (Ptr, Ptr), act: bool, res: Ptr, x: Ptr, y: Ptr| self.conv(x, c.w, c.k, c.cin, c.cout, c.b, bn, act, res, y, rows);
        let [mut y, mut a, mut b, t, mut s] = self.buf;
        full(&self.conv1.0, (self.conv1.1.sc, self.conv1.1.of), true, 0, self.x, y)?;
        for (seps, (short, sbn)) in &self.blocks {
            let mut cur = y;
            for (i, (sp, bn)) in seps.iter().enumerate() {
                let (c_i, k_i) = (sp.cin as c_int, sp.k as c_int);
                self.api.launch(self.f_dw, rows * sp.cin, 256, &mut args!(cur, sp.dw, t, rows_i, c_i, k_i))?;
                self.conv(t, sp.pw, 1, sp.cin, sp.cout, sp.b, (bn.sc, bn.of), i < 5, 0, a, rows)?;
                cur = a;
                std::mem::swap(&mut a, &mut b);
            }
            // the block output, tanh(cur + shortcut(y)), goes to s and becomes y; the old y is the next block's s
            full(short, (sbn.sc, sbn.of), false, cur, y, s)?;
            std::mem::swap(&mut y, &mut s);
        }
        full(&self.conv2.0, (self.conv2.1.sc, self.conv2.1.of), true, 0, y, a)?;
        full(&self.conv3.0, (self.conv3.1.sc, self.conv3.1.of), true, 0, a, b)?;
        full(&self.conv4, (self.ones, self.zeros), false, 0, b, a)?;
        self.api.launch(self.f_dense, rows, 128, &mut args!(a, self.dense_w, self.dense_b, self.out, rows_i))
    }
}

struct Job {
    core: Vec<u32>,
    res: Vec<u32>,
    sig: Vec<f32>,
    out: Vec<f32>,
    tiles: Vec<(usize, usize, usize, usize)>, // computed [a, b), kept [s, e)
    next: usize,
    done: usize,
    tx: Sender<Vec<f32>>,
}

fn tiles(n: usize) -> Vec<(usize, usize, usize, usize)> {
    if n <= TILE + 2 * MARGIN {
        return vec![(0, n, 0, n)];
    }
    (0..n).step_by(TILE).map(|s| {
        let e = (s + TILE).min(n);
        (s.saturating_sub(MARGIN), (e + MARGIN).min(n), s, e)
    }).collect()
}

impl Backend for Device {
    fn run(&mut self, rows: usize, sig: &[f32], core: &[i32], res: &[i32], valid: &[u8], out: &mut [f32]) -> Res {
        self.api.upload(self.sig, sig)?;
        self.api.upload(self.core, core)?;
        self.api.upload(self.res, res)?;
        self.api.upload(self.valid, valid)?;
        self.forward(rows)?;
        self.api.check(unsafe { (self.api.cu_memcpy_dtoh)(out.as_mut_ptr() as *mut c_void, self.out, rows * 12) }, "cuMemcpyDtoH")?;
        self.api.check(unsafe { (self.api.cu_ctx_synchronize)() }, "cuCtxSynchronize")
    }
}

fn device_name(cuda: &Library, dev: c_int) -> String {
    let mut buf = [0 as c_char; 256];
    let get: Result<unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int, _> = unsafe { cuda.get(b"cuDeviceGetName\0") }.map(|f| *f);
    match get {
        Ok(f) if unsafe { f(buf.as_mut_ptr(), 256, dev) } == 0 => unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned(),
        _ => "NVIDIA GPU".into(),
    }
}

fn serve(mut dev: Box<dyn Backend>, rx: Receiver<Job>) {
    let mut sig = vec![0f32; ROWS * RAWDEPTH];
    let mut core = vec![0i32; ROWS];
    let mut res = vec![0i32; ROWS];
    let mut valid = vec![0u8; ROWS];
    let mut out = vec![0f32; ROWS * 3];
    let mut queue: VecDeque<Job> = VecDeque::new();
    loop {
        if queue.is_empty() {
            match rx.recv() {
                Ok(j) => queue.push_back(j),
                Err(_) => return,
            }
        }
        while let Ok(j) = rx.try_recv() {
            queue.push_back(j);
        }
        // pack tiles from the front of the queue until the batch is full
        let mut rows = GAP;
        let mut placed = Vec::new(); // (job index, tile index, base row)
        'fill: for (ji, job) in queue.iter_mut().enumerate() {
            while job.next < job.tiles.len() {
                let (a, b, _, _) = job.tiles[job.next];
                if rows + (b - a) + GAP > ROWS {
                    break 'fill;
                }
                valid[rows - GAP..rows].fill(0);
                for p in a..b {
                    let r = rows + p - a;
                    sig[r * RAWDEPTH..(r + 1) * RAWDEPTH].copy_from_slice(&job.sig[p * RAWDEPTH..(p + 1) * RAWDEPTH]);
                    core[r] = job.core[p] as i32;
                    res[r] = job.res[p] as i32;
                    valid[r] = 1;
                }
                placed.push((ji, job.next, rows));
                rows += b - a + GAP;
                job.next += 1;
            }
        }
        valid[rows - GAP..rows].fill(0);
        if let Err(e) = dev.run(rows, &sig[..rows * RAWDEPTH], &core[..rows], &res[..rows], &valid[..rows], &mut out[..rows * 3]) {
            crate::common::fail(format!("GPU error: {e}"));
        }
        for (ji, ti, base) in placed {
            let job = &mut queue[ji];
            let (a, _, s, e) = job.tiles[ti];
            job.out[s * 3..e * 3].copy_from_slice(&out[(base + s - a) * 3..(base + e - a) * 3]);
            job.done += 1;
        }
        queue.retain_mut(|j| {
            if j.done < j.tiles.len() {
                return true;
            }
            let _ = j.tx.send(std::mem::take(&mut j.out));
            false
        });
    }
}

pub struct Gpu {
    tx: Option<Sender<Job>>,
    thread: Option<std::thread::JoinHandle<()>>,
    pending: AtomicUsize,
}

impl Drop for Gpu {
    /// Closes the queue and waits for the device thread to release the device: the NVIDIA Vulkan driver crashes if
    /// process exit tears it down while a device is still alive.
    fn drop(&mut self) {
        self.tx.take();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Opens GPU `ordinal`: CUDA device `ordinal` (after CUDA_VISIBLE_DEVICES) if the NVIDIA driver is present, otherwise
/// the `ordinal`-th hardware Vulkan or Metal adapter. DNASCENT_GPU_BACKEND=cuda or wgpu allows only that backend.
fn open_backend(m: &Model, ordinal: i32) -> Result<(Box<dyn Backend>, String), String> {
    let only = std::env::var("DNASCENT_GPU_BACKEND").unwrap_or_default();
    let mut errs = Vec::new();
    if only != "wgpu" {
        match Device::new(m, ordinal) {
            Ok(d) => {
                let name = format!("{} (CUDA)", d.name);
                return Ok((Box::new(d), name));
            }
            Err(e) => errs.push(format!("CUDA: {e}")),
        }
    }
    if only != "cuda" {
        match crate::webgpu::Device::new(m, ordinal) {
            Ok(d) => {
                let name = d.name.clone();
                return Ok((Box::new(d), name));
            }
            Err(e) => errs.push(format!("wgpu: {e}")),
        }
    }
    Err(errs.join("; "))
}

impl Gpu {
    /// Opens GPU `ordinal` (see open_backend) and starts the thread that owns it.
    pub fn new(m: &Model, ordinal: i32) -> Result<Gpu, String> {
        let (ready_tx, ready_rx) = channel();
        let (tx, rx) = channel::<Job>();
        // the device thread loads the weights itself: CUDA contexts are current per thread
        let weights = m.clone();
        let thread = std::thread::spawn(move || match open_backend(&weights, ordinal) {
            Ok((d, name)) => {
                eprintln!("Running the model on {name}.");
                let _ = ready_tx.send(Ok(()));
                serve(d, rx);
            }
            Err(e) => {
                let _ = ready_tx.send(Err(e));
            }
        });
        ready_rx.recv().map_err(|e| e.to_string())??;
        Ok(Gpu { tx: Some(tx), thread: Some(thread), pending: AtomicUsize::new(0) })
    }

    pub fn predict(&self, core: &[u32], res: &[u32], sig: &[f32]) -> Vec<f32> {
        let n = core.len();
        assert_eq!(sig.len(), n * RAWDEPTH);
        let (tx, rx) = channel();
        let job = Job { core: core.to_vec(), res: res.to_vec(), sig: sig.to_vec(), out: vec![0.0; n * 3], tiles: tiles(n), next: 0, done: 0, tx };
        self.pending.fetch_add(n, Ordering::Relaxed);
        self.tx.as_ref().unwrap().send(job).expect("GPU thread stopped");
        let out = rx.recv().expect("GPU thread stopped");
        self.pending.fetch_sub(n, Ordering::Relaxed);
        out
    }

    /// Positions sent to this GPU and not yet returned. With several GPUs each read goes to the one with the fewest.
    pub fn pending(&self) -> usize {
        self.pending.load(Ordering::Relaxed)
    }
}

const _: () = assert!(HID == 16 && RAWDEPTH == 20);

#[cfg(test)]
mod tests {
    use super::*;

    /// GPU against the CPU model on random inputs: short, tiled and concurrent reads. Skips without a usable GPU.
    #[test]
    fn matches_cpu() {
        let dir = std::env::var("DNASCENT_MODEL").unwrap_or(concat!(env!("CARGO_MANIFEST_DIR"), "/../dnn_models/detect_model_BrdUEdU_DNAr10_4_1").into());
        if !std::path::Path::new(&dir).exists() {
            eprintln!("skipped: no model at {dir}");
            return;
        }
        let m = Model::load(&dir);
        let g = match Gpu::new(&m, 0) {
            Ok(g) => g,
            Err(e) => return eprintln!("skipped: {e}"),
        };
        let mut x: u64 = 99;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let reads: Vec<(Vec<u32>, Vec<u32>, Vec<f32>)> = [1, 7, 300, 16640, 16641, 50001, 4000, 4000, 9000, 120]
            .iter()
            .map(|&n| {
                let core = (0..n).map(|_| (rnd() % 1025) as u32).collect();
                let res = (0..n).map(|_| (rnd() % 257) as u32).collect();
                // some zero (masked) signal steps, as short events give
                let sig = (0..n * RAWDEPTH).map(|_| if rnd() % 5 == 0 { 0.0 } else { (rnd() % 4000) as f32 / 1000.0 - 2.0 }).collect();
                (core, res, sig)
            })
            .collect();
        let got: Vec<Vec<f32>> = std::thread::scope(|s| {
            let hs: Vec<_> = reads.iter().map(|(c, r, sg)| s.spawn(|| g.predict(c, r, sg))).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for ((c, r, sg), got) in reads.iter().zip(&got) {
            let want = m.predict(c, r, sg);
            let max = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            eprintln!("n={} max abs diff GPU vs CPU {max:e}", c.len());
            assert!(max < 1e-5, "n={}: {max}", c.len());
        }
    }
}
