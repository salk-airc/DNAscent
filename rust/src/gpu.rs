//! GPU inference for the detect CNN: the layers of cnn.rs in FP32, batched across reads on one device.
//! NVIDIA GPUs run through CUDA: kernels (src/kernels.cu) ship as PTX that the driver JIT-compiles, and only libcuda is
//! loaded at run time, so the binary builds without CUDA and needs nothing on the GPU machine beyond the NVIDIA driver.
//! Other GPUs (AMD, Intel, Apple) run the same network through wgpu on Vulkan or Metal (src/webgpu.rs). One thread owns
//! the device; workers queue reads and block for their result, and the GPU overlaps host packing/transfers with compute.

use crate::cnn::{Model, HID, RAWDEPTH};
use libloading::os::unix::Library;
use std::collections::{HashMap, VecDeque};
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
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
const CU_EVENT_DISABLE_TIMING: c_uint = 0x2;
const CU_STREAM_NON_BLOCKING: c_uint = 0x1;

pub(crate) type Res = Result<(), String>;

/// One device that runs the network over a packed batch: `rows` rows of signal, k-mer indices and the valid mask in,
/// [rows, 3] probabilities out.
pub(crate) trait Backend {
    fn run(&mut self, rows: usize, sig: &[f32], core: &[i32], res: &[i32], valid: &[u8], out: &mut [f32]) -> Res;
}
type Ptr = u64;
type Handle = *mut c_void;

struct Api {
    cu_get_error_string: unsafe extern "C" fn(c_int, *mut *const c_char) -> c_int,
    cu_mem_alloc: unsafe extern "C" fn(*mut Ptr, usize) -> c_int,
    cu_mem_free: unsafe extern "C" fn(Ptr) -> c_int,
    cu_mem_alloc_host: unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int,
    cu_mem_free_host: unsafe extern "C" fn(*mut c_void) -> c_int,
    cu_memcpy_htod: unsafe extern "C" fn(Ptr, *const c_void, usize) -> c_int,
    cu_memcpy_htod_async: unsafe extern "C" fn(Ptr, *const c_void, usize, Handle) -> c_int,
    cu_memcpy_dtoh_async: unsafe extern "C" fn(*mut c_void, Ptr, usize, Handle) -> c_int,
    cu_launch_kernel: unsafe extern "C" fn(Handle, u32, u32, u32, u32, u32, u32, u32, Handle, *mut *mut c_void, *mut *mut c_void) -> c_int,
    cu_stream_create: unsafe extern "C" fn(*mut Handle, c_uint) -> c_int,
    cu_stream_destroy: unsafe extern "C" fn(Handle) -> c_int,
    cu_stream_wait_event: unsafe extern "C" fn(Handle, Handle, c_uint) -> c_int,
    cu_stream_synchronize: unsafe extern "C" fn(Handle) -> c_int,
    cu_event_create: unsafe extern "C" fn(*mut Handle, c_uint) -> c_int,
    cu_event_destroy: unsafe extern "C" fn(Handle) -> c_int,
    cu_event_record: unsafe extern "C" fn(Handle, Handle) -> c_int,
    cu_event_synchronize: unsafe extern "C" fn(Handle) -> c_int,
    cu_module_unload: unsafe extern "C" fn(Handle) -> c_int,
    cu_primary_ctx_release: unsafe extern "C" fn(c_int) -> c_int,
    _libs: Vec<Library>,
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
    fn upload<T>(&self, d: Ptr, v: &[T]) -> Res {
        self.check(unsafe { (self.cu_memcpy_htod)(d, v.as_ptr() as *const c_void, std::mem::size_of_val(v)) }, "cuMemcpyHtoD")
    }
    fn launch2(&self, f: Handle, grid: (u32, u32), block: u32, stream: Handle, args: &mut [*mut c_void]) -> Res {
        let r = unsafe { (self.cu_launch_kernel)(f, grid.0, grid.1, 1, block, 1, 1, 0, stream, args.as_mut_ptr(), std::ptr::null_mut()) };
        self.check(r, "cuLaunchKernel")
    }
}

/// Owns all CUDA resources for one device and frees them deterministically on drop (including partial-init failure).
struct CudaAlloc {
    api: Api,
    dev: Option<c_int>,
    module: Handle,
    streams: Vec<Handle>,
    events: Vec<Handle>,
    dev_ptrs: Vec<Ptr>,
    host_ptrs: Vec<*mut c_void>,
}

impl CudaAlloc {
    fn new(api: Api) -> Self {
        Self { api, dev: None, module: std::ptr::null_mut(), streams: Vec::new(), events: Vec::new(), dev_ptrs: Vec::new(), host_ptrs: Vec::new() }
    }
    fn alloc_dev(&mut self, bytes: usize) -> Result<Ptr, String> {
        let mut p = 0;
        self.api.check(unsafe { (self.api.cu_mem_alloc)(&mut p, bytes.max(4)) }, "cuMemAlloc")?;
        self.dev_ptrs.push(p);
        Ok(p)
    }
    fn to_device<T>(&mut self, v: &[T]) -> Result<Ptr, String> {
        let d = self.alloc_dev(std::mem::size_of_val(v))?;
        self.api.upload(d, v)?;
        Ok(d)
    }
    fn alloc_host(&mut self, bytes: usize) -> Result<*mut c_void, String> {
        let mut p = std::ptr::null_mut();
        self.api.check(unsafe { (self.api.cu_mem_alloc_host)(&mut p, bytes.max(4)) }, "cuMemAllocHost")?;
        self.host_ptrs.push(p);
        Ok(p)
    }
    fn new_stream(&mut self) -> Result<Handle, String> {
        let mut s = std::ptr::null_mut();
        self.api.check(unsafe { (self.api.cu_stream_create)(&mut s, CU_STREAM_NON_BLOCKING) }, "cuStreamCreate")?;
        self.streams.push(s);
        Ok(s)
    }
    fn new_event(&mut self) -> Result<Handle, String> {
        let mut e = std::ptr::null_mut();
        self.api.check(unsafe { (self.api.cu_event_create)(&mut e, CU_EVENT_DISABLE_TIMING) }, "cuEventCreate")?;
        self.events.push(e);
        Ok(e)
    }
}

impl Drop for CudaAlloc {
    fn drop(&mut self) {
        unsafe {
            for &s in &self.streams {
                let _ = (self.api.cu_stream_synchronize)(s);
            }
            for &e in &self.events {
                let _ = (self.api.cu_event_destroy)(e);
            }
            for &s in &self.streams {
                let _ = (self.api.cu_stream_destroy)(s);
            }
            for &p in &self.host_ptrs {
                let _ = (self.api.cu_mem_free_host)(p);
            }
            for &p in &self.dev_ptrs {
                let _ = (self.api.cu_mem_free)(p);
            }
            if !self.module.is_null() {
                let _ = (self.api.cu_module_unload)(self.module);
            }
            if let Some(dev) = self.dev {
                let _ = (self.api.cu_primary_ctx_release)(dev);
            }
        }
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

struct IoSlot {
    h_sig: *mut f32,
    h_core: *mut i32,
    h_res: *mut i32,
    h_valid: *mut u8,
    h_out: *mut f32,
    d_sig: Ptr,
    d_core: Ptr,
    d_res: Ptr,
    d_valid: Ptr,
    d_out: Ptr,
    htod_done: Handle,
    comp_done: Handle,
    dtoh_done: Handle,
}

struct Device {
    name: String,
    res: CudaAlloc,
    s_copy: Handle,
    s_comp: Handle,
    f_conv: Handle,
    f_conv_sep: Handle,
    f_dwconv: Handle,
    f_gemm_1x1: Handle,
    f_gru: Handle,
    f_dense: Handle,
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
    x: Ptr,
    buf: [Ptr; 4],
    slots: [IoSlot; 2],
}

impl Device {
    fn new(m: &Model, ordinal: i32) -> Result<Device, String> {
        let cuda = open(&["libcuda.so.1", "libcuda.so"])?;
        let cu_init: unsafe extern "C" fn(u32) -> c_int = sym!(cuda, "cuInit");
        let cu_device_get: unsafe extern "C" fn(*mut c_int, c_int) -> c_int = sym!(cuda, "cuDeviceGet");
        let cu_primary_ctx_retain: unsafe extern "C" fn(*mut Handle, c_int) -> c_int = sym!(cuda, "cuDevicePrimaryCtxRetain");
        let cu_ctx_set_current: unsafe extern "C" fn(Handle) -> c_int = sym!(cuda, "cuCtxSetCurrent");
        let cu_module_load_data: unsafe extern "C" fn(*mut Handle, *const c_void) -> c_int = sym!(cuda, "cuModuleLoadData");
        let cu_module_get_function: unsafe extern "C" fn(*mut Handle, Handle, *const c_char) -> c_int = sym!(cuda, "cuModuleGetFunction");
        let api = Api {
            cu_get_error_string: sym!(cuda, "cuGetErrorString"),
            cu_mem_alloc: sym!(cuda, "cuMemAlloc_v2"),
            cu_mem_free: sym!(cuda, "cuMemFree_v2"),
            cu_mem_alloc_host: sym!(cuda, "cuMemAllocHost_v2"),
            cu_mem_free_host: sym!(cuda, "cuMemFreeHost"),
            cu_memcpy_htod: sym!(cuda, "cuMemcpyHtoD_v2"),
            cu_memcpy_htod_async: sym!(cuda, "cuMemcpyHtoDAsync_v2"),
            cu_memcpy_dtoh_async: sym!(cuda, "cuMemcpyDtoHAsync_v2"),
            cu_launch_kernel: sym!(cuda, "cuLaunchKernel"),
            cu_stream_create: sym!(cuda, "cuStreamCreate"),
            cu_stream_destroy: sym!(cuda, "cuStreamDestroy_v2"),
            cu_stream_wait_event: sym!(cuda, "cuStreamWaitEvent"),
            cu_stream_synchronize: sym!(cuda, "cuStreamSynchronize"),
            cu_event_create: sym!(cuda, "cuEventCreate"),
            cu_event_destroy: sym!(cuda, "cuEventDestroy_v2"),
            cu_event_record: sym!(cuda, "cuEventRecord"),
            cu_event_synchronize: sym!(cuda, "cuEventSynchronize"),
            cu_module_unload: sym!(cuda, "cuModuleUnload"),
            cu_primary_ctx_release: sym!(cuda, "cuDevicePrimaryCtxRelease"),
            _libs: vec![cuda],
        };

        let mut res = CudaAlloc::new(api);
        res.api.check(unsafe { cu_init(0) }, "cuInit")?;
        let mut dev = 0;
        res.api.check(unsafe { cu_device_get(&mut dev, ordinal) }, &format!("cuDeviceGet({ordinal})"))?;
        let mut ctx = std::ptr::null_mut();
        res.api.check(unsafe { cu_primary_ctx_retain(&mut ctx, dev) }, "cuDevicePrimaryCtxRetain")?;
        res.dev = Some(dev);
        res.api.check(unsafe { cu_ctx_set_current(ctx) }, "cuCtxSetCurrent")?;

        let name = device_name(&res.api._libs[0], dev);
        let ptx = CString::new(PTX).unwrap();
        let mut module = std::ptr::null_mut();
        res.api.check(unsafe { cu_module_load_data(&mut module, ptx.as_ptr() as *const c_void) }, "cuModuleLoadData")?;
        res.module = module;
        let func = |api: &Api, name: &CStr| -> Result<Handle, String> {
            let mut f = std::ptr::null_mut();
            api.check(unsafe { cu_module_get_function(&mut f, module, name.as_ptr()) }, "cuModuleGetFunction")?;
            Ok(f)
        };
        let f_gru = func(&res.api, c"gru_embed")?;
        let f_conv_sep = func(&res.api, c"conv_sep")?;
        let f_dwconv = func(&res.api, c"dwconv_smem")?;
        let f_gemm_1x1 = func(&res.api, c"gemm_1x1")?;
        let f_conv = func(&res.api, c"conv")?;
        let f_dense = func(&res.api, c"dense_softmax")?;

        let s_copy = res.new_stream()?;
        let s_comp = res.new_stream()?;

        let mut p = Vec::with_capacity(2544);
        for v in [&m.gru1.w, &m.gru1.bi, &m.gru1.br, &m.gru1.u, &m.gru2.w, &m.gru2.bi, &m.gru2.br, &m.gru2.u] {
            p.extend_from_slice(v);
        }
        assert_eq!(p.len(), 2544);
        let gru = res.to_device(&p)?;
        let ec = res.to_device(&m.emb_core)?;
        let er = res.to_device(&m.emb_res)?;
        let conv = |res: &mut CudaAlloc, c: &crate::cnn::Conv| -> Result<DConv, String> {
            Ok(DConv { k: c.k, cin: c.cin, cout: c.cout, w: res.to_device(&c.w)?, b: res.to_device(&c.b)? })
        };
        let bn = |res: &mut CudaAlloc, b: &crate::cnn::Bn| -> Result<DBn, String> {
            Ok(DBn { sc: res.to_device(&b.scale)?, of: res.to_device(&b.offset)? })
        };
        let sep = |res: &mut CudaAlloc, s: &crate::cnn::SepConv| -> Result<DSep, String> {
            Ok(DSep { k: s.k, cin: s.cin, cout: s.cout, dw: res.to_device(&s.dw)?, pw: res.to_device(&s.pw)?, b: res.to_device(&s.b)? })
        };
        let conv1 = (conv(&mut res, &m.conv1.0)?, bn(&mut res, &m.conv1.1)?);
        let mut blocks = Vec::new();
        for blk in &m.blocks {
            let mut seps = Vec::with_capacity(blk.seps.len());
            for (s, b) in &blk.seps {
                seps.push((sep(&mut res, s)?, bn(&mut res, b)?));
            }
            blocks.push((seps, (conv(&mut res, &blk.short.0)?, bn(&mut res, &blk.short.1)?)));
        }
        let conv2 = (conv(&mut res, &m.conv2.0)?, bn(&mut res, &m.conv2.1)?);
        let conv3 = (conv(&mut res, &m.conv3.0)?, bn(&mut res, &m.conv3.1)?);
        let conv4 = conv(&mut res, &m.conv4)?;
        let ones = res.to_device(&[1.0f32; 64])?;
        let zeros = res.to_device(&[0.0f32; 64])?;
        let dense_w = res.to_device(&m.dense_w)?;
        let dense_b = res.to_device(&m.dense_b)?;
        let x = res.alloc_dev(ROWS * 64 * 4)?;
        let buf = [
            res.alloc_dev(ROWS * 256 * 4)?,
            res.alloc_dev(ROWS * 256 * 4)?,
            res.alloc_dev(ROWS * 256 * 4)?,
            res.alloc_dev(ROWS * 256 * 4)?,
        ];
        let mk_slot = |res: &mut CudaAlloc| -> Result<IoSlot, String> {
            Ok(IoSlot {
                h_sig: res.alloc_host(ROWS * RAWDEPTH * 4)? as *mut f32,
                h_core: res.alloc_host(ROWS * 4)? as *mut i32,
                h_res: res.alloc_host(ROWS * 4)? as *mut i32,
                h_valid: res.alloc_host(ROWS)? as *mut u8,
                h_out: res.alloc_host(ROWS * 3 * 4)? as *mut f32,
                d_sig: res.alloc_dev(ROWS * RAWDEPTH * 4)?,
                d_core: res.alloc_dev(ROWS * 4)?,
                d_res: res.alloc_dev(ROWS * 4)?,
                d_valid: res.alloc_dev(ROWS)?,
                d_out: res.alloc_dev(ROWS * 3 * 4)?,
                htod_done: res.new_event()?,
                comp_done: res.new_event()?,
                dtoh_done: res.new_event()?,
            })
        };
        let slots = [mk_slot(&mut res)?, mk_slot(&mut res)?];
        Ok(Device {
            name,
            res,
            s_copy,
            s_comp,
            f_conv,
            f_conv_sep,
            f_dwconv,
            f_gemm_1x1,
            f_gru,
            f_dense,
            gru,
            ec,
            er,
            conv1,
            blocks,
            conv2,
            conv3,
            conv4,
            ones,
            zeros,
            dense_w,
            dense_b,
            x,
            buf,
            slots,
        })
    }

    fn host_in_mut(&mut self, slot: usize) -> (&mut [f32], &mut [i32], &mut [i32], &mut [u8]) {
        let s = &self.slots[slot];
        unsafe {
            (
                std::slice::from_raw_parts_mut(s.h_sig, ROWS * RAWDEPTH),
                std::slice::from_raw_parts_mut(s.h_core, ROWS),
                std::slice::from_raw_parts_mut(s.h_res, ROWS),
                std::slice::from_raw_parts_mut(s.h_valid, ROWS),
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(&self, x: Ptr, w: Ptr, k: usize, cin: usize, cout: usize, b: Ptr, bn: (Ptr, Ptr), act: bool, res: Ptr, y: Ptr, valid: Ptr, rows: usize) -> Res {
        let (rows_i, n_i, k_i, taps, act_i) = (rows as c_int, cout as c_int, cin as c_int, k as c_int, act as c_int);
        let grid = ((cout / 64) as u32, rows.div_ceil(128) as u32);
        self.res.api.launch2(self.f_conv, grid, 256, self.s_comp, &mut args!(x, w, y, b, bn.0, bn.1, valid, res, rows_i, n_i, k_i, taps, act_i))
    }

    #[allow(clippy::too_many_arguments)]
    fn conv_sep(&self, x: Ptr, tmp: Ptr, sp: &DSep, bn: &DBn, act: bool, y: Ptr, valid: Ptr, rows: usize) -> Res {
        let (rows_i, n_i, k_i, taps, act_i) = (rows as c_int, sp.cout as c_int, sp.cin as c_int, sp.k as c_int, act as c_int);
        if sp.cout == 64 {
            let grid = (1u32, rows.div_ceil(128) as u32);
            self.res.api.launch2(
                self.f_conv_sep,
                grid,
                256,
                self.s_comp,
                &mut args!(x, sp.dw, sp.pw, y, sp.b, bn.sc, bn.of, valid, rows_i, n_i, k_i, taps, act_i),
            )
        } else {
            let dw_grid = ((sp.cin / 64) as u32, rows.div_ceil(64) as u32);
            self.res.api.launch2(self.f_dwconv, dw_grid, 256, self.s_comp, &mut args!(x, sp.dw, tmp, rows_i, k_i, taps))?;
            let pw_grid = ((sp.cout / 64) as u32, rows.div_ceil(128) as u32);
            self.res.api.launch2(
                self.f_gemm_1x1,
                pw_grid,
                256,
                self.s_comp,
                &mut args!(tmp, sp.pw, y, sp.b, bn.sc, bn.of, valid, rows_i, n_i, k_i, act_i),
            )
        }
    }

    /// Queues HtoDAsync -> forward -> DtoHAsync for `slot`. Call `finish_async(slot)` before reading `host_out` or reusing `slot`.
    fn submit_async(&self, slot: usize, rows: usize) -> Res {
        let s = &self.slots[slot];
        let api = &self.res.api;
        api.check(unsafe { (api.cu_memcpy_htod_async)(s.d_sig, s.h_sig as *const c_void, rows * RAWDEPTH * 4, self.s_copy) }, "cuMemcpyHtoDAsync(sig)")?;
        api.check(unsafe { (api.cu_memcpy_htod_async)(s.d_core, s.h_core as *const c_void, rows * 4, self.s_copy) }, "cuMemcpyHtoDAsync(core)")?;
        api.check(unsafe { (api.cu_memcpy_htod_async)(s.d_res, s.h_res as *const c_void, rows * 4, self.s_copy) }, "cuMemcpyHtoDAsync(res)")?;
        api.check(unsafe { (api.cu_memcpy_htod_async)(s.d_valid, s.h_valid as *const c_void, rows, self.s_copy) }, "cuMemcpyHtoDAsync(valid)")?;
        api.check(unsafe { (api.cu_event_record)(s.htod_done, self.s_copy) }, "cuEventRecord(htod)")?;

        api.check(unsafe { (api.cu_stream_wait_event)(self.s_comp, s.htod_done, 0) }, "cuStreamWaitEvent(htod)")?;
        let rows_i = rows as c_int;
        api.launch2(
            self.f_gru,
            (rows.div_ceil(16) as u32, 1),
            256,
            self.s_comp,
            &mut args!(s.d_sig, s.d_core, s.d_res, s.d_valid, rows_i, self.gru, self.ec, self.er, self.x),
        )?;
        let full = |c: &DConv, bn: (Ptr, Ptr), act: bool, res: Ptr, x: Ptr, y: Ptr| self.conv(x, c.w, c.k, c.cin, c.cout, c.b, bn, act, res, y, s.d_valid, rows);
        let [mut y, mut a, mut b, tmp] = self.buf;
        full(&self.conv1.0, (self.conv1.1.sc, self.conv1.1.of), true, 0, self.x, y)?;
        for (seps, (short, sbn)) in &self.blocks {
            let mut cur = y;
            for (i, (sp, bn)) in seps.iter().enumerate() {
                self.conv_sep(cur, tmp, sp, bn, i < 5, a, s.d_valid, rows)?;
                cur = a;
                std::mem::swap(&mut a, &mut b);
            }
            // in-place residual add into cur: tanh(cur + shortcut(y)), then cur becomes y
            full(short, (sbn.sc, sbn.of), false, cur, y, cur)?;
            if cur == b {
                b = y;
            } else {
                a = y;
            }
            y = cur;
        }
        full(&self.conv2.0, (self.conv2.1.sc, self.conv2.1.of), true, 0, y, a)?;
        full(&self.conv3.0, (self.conv3.1.sc, self.conv3.1.of), true, 0, a, b)?;
        full(&self.conv4, (self.ones, self.zeros), false, 0, b, a)?;
        api.launch2(
            self.f_dense,
            (rows.div_ceil(128) as u32, 1),
            128,
            self.s_comp,
            &mut args!(a, self.dense_w, self.dense_b, s.d_out, rows_i),
        )?;
        api.check(unsafe { (api.cu_event_record)(s.comp_done, self.s_comp) }, "cuEventRecord(comp)")?;

        api.check(unsafe { (api.cu_stream_wait_event)(self.s_copy, s.comp_done, 0) }, "cuStreamWaitEvent(comp)")?;
        api.check(unsafe { (api.cu_memcpy_dtoh_async)(s.h_out as *mut c_void, s.d_out, rows * 12, self.s_copy) }, "cuMemcpyDtoHAsync")?;
        api.check(unsafe { (api.cu_event_record)(s.dtoh_done, self.s_copy) }, "cuEventRecord(dtoh)")
    }

    fn finish_async(&self, slot: usize, rows: usize) -> Result<&[f32], String> {
        let s = &self.slots[slot];
        self.res.api.check(unsafe { (self.res.api.cu_event_synchronize)(s.dtoh_done) }, "cuEventSynchronize(dtoh)")?;
        Ok(unsafe { std::slice::from_raw_parts(s.h_out, rows * 3) })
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
    (0..n)
        .step_by(TILE)
        .map(|s| {
            let e = (s + TILE).min(n);
            (s.saturating_sub(MARGIN), (e + MARGIN).min(n), s, e)
        })
        .collect()
}

fn device_name(cuda: &Library, dev: c_int) -> String {
    let mut buf = [0 as c_char; 256];
    let get: Result<unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int, _> = unsafe { cuda.get(b"cuDeviceGetName\0") }.map(|f| *f);
    match get {
        Ok(f) if unsafe { f(buf.as_mut_ptr(), 256, dev) } == 0 => unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned(),
        _ => "NVIDIA GPU".into(),
    }
}

struct InFlight {
    slot: usize,
    rows: usize,
    placed: Vec<(u64, usize, usize)>, // (job_id, tile_idx, base_row)
}

fn pack_batch(
    ready: &mut VecDeque<u64>,
    jobs: &mut HashMap<u64, Job>,
    sig: &mut [f32],
    core: &mut [i32],
    res: &mut [i32],
    valid: &mut [u8],
) -> (usize, Vec<(u64, usize, usize)>) {
    let mut rows = GAP;
    let mut placed = Vec::new();
    while let Some(&jid) = ready.front() {
        let job = jobs.get_mut(&jid).unwrap();
        let mut fit = true;
        while job.next < job.tiles.len() {
            let (a, b, _, _) = job.tiles[job.next];
            if rows + (b - a) + GAP > ROWS {
                fit = false;
                break;
            }
            valid[rows - GAP..rows].fill(0);
            let len = b - a;
            sig[rows * RAWDEPTH..(rows + len) * RAWDEPTH].copy_from_slice(&job.sig[a * RAWDEPTH..b * RAWDEPTH]);
            for k in 0..len {
                core[rows + k] = job.core[a + k] as i32;
                res[rows + k] = job.res[a + k] as i32;
            }
            valid[rows..rows + len].fill(1);
            placed.push((jid, job.next, rows));
            rows += len + GAP;
            job.next += 1;
        }
        if job.next >= job.tiles.len() {
            ready.pop_front();
        }
        if !fit {
            break;
        }
    }
    valid[rows - GAP..rows].fill(0);
    (rows, placed)
}

fn complete_batch(placed: Vec<(u64, usize, usize)>, out: &[f32], jobs: &mut HashMap<u64, Job>) {
    for (jid, ti, base) in placed {
        let done_all = {
            let job = jobs.get_mut(&jid).unwrap();
            let (a, _, s, e) = job.tiles[ti];
            job.out[s * 3..e * 3].copy_from_slice(&out[(base + s - a) * 3..(base + e - a) * 3]);
            job.done += 1;
            job.done >= job.tiles.len()
        };
        if done_all {
            let job = jobs.remove(&jid).unwrap();
            let _ = job.tx.send(job.out);
        }
    }
}

fn job_rows(j: &Job) -> usize {
    j.tiles[j.next..].iter().map(|&(a, b, _, _)| (b - a) + GAP).sum()
}

fn serve_cuda(mut dev: Device, rx: Receiver<Job>) {
    // Only overlap a new batch while one is in flight once enough rows have queued to fill the GPU;
    // otherwise finish the in-flight batch first so arriving reads coalesce into a larger batch.
    const MIN_OVERLAP_ROWS: usize = ROWS / 2;

    let mut jobs: HashMap<u64, Job> = HashMap::new();
    let mut ready: VecDeque<u64> = VecDeque::new();
    let mut ready_rows = 0usize;
    let mut next_id = 0u64;
    let mut next_slot = 0usize;
    let mut inflight: Option<InFlight> = None;
    let mut closed = false;

    loop {
        while !closed {
            match rx.try_recv() {
                Ok(j) => {
                    let id = next_id;
                    next_id += 1;
                    ready_rows += job_rows(&j);
                    jobs.insert(id, j);
                    ready.push_back(id);
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => closed = true,
            }
        }

        if ready.is_empty() || (inflight.is_some() && !closed && ready_rows < MIN_OVERLAP_ROWS) {
            if let Some(prev) = inflight.take() {
                let out = dev.finish_async(prev.slot, prev.rows).unwrap_or_else(|e| crate::common::fail(format!("GPU error: {e}")));
                complete_batch(prev.placed, out, &mut jobs);
                continue;
            }
            if ready.is_empty() {
                if closed {
                    return;
                }
                match rx.recv() {
                    Ok(j) => {
                        let id = next_id;
                        next_id += 1;
                        ready_rows += job_rows(&j);
                        jobs.insert(id, j);
                        ready.push_back(id);
                        continue;
                    }
                    Err(_) => return,
                }
            }
        }

        let slot = next_slot;
        next_slot ^= 1;
        let (rows, placed) = {
            let (sig, core, res, valid) = dev.host_in_mut(slot);
            pack_batch(&mut ready, &mut jobs, sig, core, res, valid)
        };
        ready_rows = ready_rows.saturating_sub(rows.saturating_sub(GAP));
        if let Err(e) = dev.submit_async(slot, rows) {
            crate::common::fail(format!("GPU error: {e}"));
        }

        if let Some(prev) = inflight.replace(InFlight { slot, rows, placed }) {
            let out = dev.finish_async(prev.slot, prev.rows).unwrap_or_else(|e| crate::common::fail(format!("GPU error: {e}")));
            complete_batch(prev.placed, out, &mut jobs);
        }
    }
}

fn serve_sync(mut dev: Box<dyn Backend>, rx: Receiver<Job>) {
    let mut sig = vec![0f32; ROWS * RAWDEPTH];
    let mut core = vec![0i32; ROWS];
    let mut res = vec![0i32; ROWS];
    let mut valid = vec![0u8; ROWS];
    let mut out = vec![0f32; ROWS * 3];
    let mut jobs: HashMap<u64, Job> = HashMap::new();
    let mut ready: VecDeque<u64> = VecDeque::new();
    let mut next_id = 0u64;
    loop {
        if ready.is_empty() {
            match rx.recv() {
                Ok(j) => {
                    let id = next_id;
                    next_id += 1;
                    jobs.insert(id, j);
                    ready.push_back(id);
                }
                Err(_) => return,
            }
        }
        while let Ok(j) = rx.try_recv() {
            let id = next_id;
            next_id += 1;
            jobs.insert(id, j);
            ready.push_back(id);
        }
        let (rows, placed) = pack_batch(&mut ready, &mut jobs, &mut sig, &mut core, &mut res, &mut valid);
        if let Err(e) = dev.run(rows, &sig[..rows * RAWDEPTH], &core[..rows], &res[..rows], &valid[..rows], &mut out[..rows * 3]) {
            crate::common::fail(format!("GPU error: {e}"));
        }
        complete_batch(placed, &out[..rows * 3], &mut jobs);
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

enum Opened {
    Cuda(Device),
    Wgpu(Box<dyn Backend>),
}

/// Opens GPU `ordinal`: CUDA device `ordinal` (after CUDA_VISIBLE_DEVICES) if the NVIDIA driver is present, otherwise
/// the `ordinal`-th hardware Vulkan or Metal adapter. DNASCENT_GPU_BACKEND=cuda or wgpu (or `force_backend`) restricts the backend.
fn open_backend(m: &Model, ordinal: i32, force_backend: Option<&'static str>) -> Result<(Opened, String, &'static str), String> {
    let env_only = std::env::var("DNASCENT_GPU_BACKEND").unwrap_or_default();
    let only = force_backend.unwrap_or(env_only.as_str());
    let mut errs = Vec::new();
    if only != "wgpu" {
        match Device::new(m, ordinal) {
            Ok(d) => {
                let name = format!("{} (CUDA)", d.name);
                return Ok((Opened::Cuda(d), name, "cuda"));
            }
            Err(e) => errs.push(format!("CUDA: {e}")),
        }
    }
    if only != "cuda" {
        match crate::webgpu::Device::new(m, ordinal) {
            Ok(d) => {
                let name = d.name.clone();
                return Ok((Opened::Wgpu(Box::new(d)), name, "wgpu"));
            }
            Err(e) => errs.push(format!("wgpu: {e}")),
        }
    }
    Err(errs.join("; "))
}

impl Gpu {
    /// Opens GPU `ordinal` (see open_backend) and starts the thread that owns it.
    #[allow(dead_code)]
    pub fn new(m: &Model, ordinal: i32) -> Result<Gpu, String> {
        Self::new_with_backend(m, ordinal, None).map(|(g, _)| g)
    }

    pub fn new_with_backend(m: &Model, ordinal: i32, force_backend: Option<&'static str>) -> Result<(Gpu, &'static str), String> {
        let (ready_tx, ready_rx) = channel();
        let (tx, rx) = channel::<Job>();
        // the device thread loads the weights itself: CUDA contexts are current per thread
        let weights = m.clone();
        let thread = std::thread::spawn(move || match open_backend(&weights, ordinal, force_backend) {
            Ok((opened, name, kind)) => {
                eprintln!("Running the model on {name}.");
                let _ = ready_tx.send(Ok(kind));
                match opened {
                    Opened::Cuda(d) => serve_cuda(d, rx),
                    Opened::Wgpu(d) => serve_sync(d, rx),
                }
            }
            Err(e) => {
                let _ = ready_tx.send(Err(e));
            }
        });
        let kind = ready_rx.recv().map_err(|e| e.to_string())??;
        Ok((Gpu { tx: Some(tx), thread: Some(thread), pending: AtomicUsize::new(0) }, kind))
    }

    pub fn predict_owned(&self, core: Vec<u32>, res: Vec<u32>, sig: Vec<f32>) -> Vec<f32> {
        let n = core.len();
        assert_eq!(res.len(), n);
        assert_eq!(sig.len(), n * RAWDEPTH);
        assert!(core.iter().all(|&c| c < 1025), "core embedding index out of range");
        assert!(res.iter().all(|&r| r < 257), "residual embedding index out of range");
        let (tx, rx) = channel();
        let job = Job { core, res, sig, out: vec![0.0; n * 3], tiles: tiles(n), next: 0, done: 0, tx };
        self.pending.fetch_add(n, Ordering::Relaxed);
        self.tx.as_ref().unwrap().send(job).expect("GPU thread stopped");
        let out = rx.recv().expect("GPU thread stopped");
        self.pending.fetch_sub(n, Ordering::Relaxed);
        out
    }

    #[allow(dead_code)]
    pub fn predict(&self, core: &[u32], res: &[u32], sig: &[f32]) -> Vec<f32> {
        self.predict_owned(core.to_vec(), res.to_vec(), sig.to_vec())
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
