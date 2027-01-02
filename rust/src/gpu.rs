//! Detect CNN on GPU: NVIDIA CUDA driver (PTX + 2-slot async pipeline + CUDA Graphs) or wgpu (Vulkan/Metal).
//! Multi-GPU runs use a shared work-stealing job queue pulled on demand by all GPU device threads, initialized in parallel.

use crate::cnn::{Model, StudentV5, HID, RAWDEPTH};
use libloading::Library;
use std::collections::{HashMap, VecDeque};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};

const PTX: &str = include_str!("kernels.ptx");
pub(crate) const ROWS: usize = 65536;
const SLOTS: usize = 3;
const TILE: usize = 16384;
const MARGIN: usize = 128;
const GAP: usize = 8;
const V5_MARGIN: usize = 64;
const V5_GAP: usize = 25;
const V5_STATS: usize = 6;
const CU_STREAM_NON_BLOCKING: u32 = 1;
const CU_EVENT_DISABLE_TIMING: u32 = 2;
const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: u32 = 1;

type Ptr = u64;
type Handle = *mut c_void;
pub(crate) type Res = Result<(), String>;

pub(crate) trait Backend {
    fn run(&mut self, rows: usize, sig: &[f32], core: &[i32], res: &[i32], valid: &[u8], out: &mut [f32]) -> Res;
}

macro_rules! args {
    ($($x:expr),+ $(,)?) => { [$(&($x) as *const _ as *mut c_void),+] };
}

fn open(names: &[&str]) -> Result<Library, String> {
    for n in names {
        if let Ok(l) = unsafe { Library::new(*n) } {
            return Ok(l);
        }
    }
    Err(format!("could not open {}", names.join(" or ")))
}

struct GraphApi {
    begin_capture: unsafe extern "C" fn(Handle, u32) -> c_int,
    end_capture: unsafe extern "C" fn(Handle, *mut Handle) -> c_int,
    instantiate: unsafe extern "C" fn(*mut Handle, Handle, u64) -> c_int,
    launch: unsafe extern "C" fn(Handle, Handle) -> c_int,
    destroy_exec: unsafe extern "C" fn(Handle) -> c_int,
    destroy_graph: unsafe extern "C" fn(Handle) -> c_int,
}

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
    cu_stream_create: unsafe extern "C" fn(*mut Handle, u32) -> c_int,
    cu_stream_destroy: unsafe extern "C" fn(Handle) -> c_int,
    cu_stream_wait_event: unsafe extern "C" fn(Handle, Handle, u32) -> c_int,
    cu_stream_synchronize: unsafe extern "C" fn(Handle) -> c_int,
    cu_event_create: unsafe extern "C" fn(*mut Handle, u32) -> c_int,
    cu_event_destroy: unsafe extern "C" fn(Handle) -> c_int,
    cu_event_record: unsafe extern "C" fn(Handle, Handle) -> c_int,
    cu_event_synchronize: unsafe extern "C" fn(Handle) -> c_int,
    cu_module_unload: unsafe extern "C" fn(Handle) -> c_int,
    cu_primary_ctx_release: unsafe extern "C" fn(c_int) -> c_int,
    graphs: Option<GraphApi>,
    _libs: Vec<Library>,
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

struct CudaAlloc {
    api: Api,
    dev: Option<c_int>,
    module: Handle,
    streams: Vec<Handle>,
    events: Vec<Handle>,
    graph_execs: Vec<Handle>,
    dev_ptrs: Vec<Ptr>,
    host_ptrs: Vec<*mut c_void>,
}

impl CudaAlloc {
    fn new(api: Api) -> Self {
        Self {
            api,
            dev: None,
            module: std::ptr::null_mut(),
            streams: Vec::new(),
            events: Vec::new(),
            graph_execs: Vec::new(),
            dev_ptrs: Vec::new(),
            host_ptrs: Vec::new(),
        }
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
            if let Some(g) = &self.api.graphs {
                for &ge in &self.graph_execs {
                    let _ = (g.destroy_exec)(ge);
                }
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
    s_htod: Handle,
    s_comp: Handle,
    s_dtoh: Handle,
    f_conv: Handle,
    f_conv_sep: Handle,
    f_dwconv: Handle,
    f_gemm_1x1: Handle,
    f_gru: Handle,
    f_dense: Handle,
    gru: Ptr,
    ec: Ptr,
    er: Ptr,
    conv1: DConv,
    blocks: Vec<(Vec<DSep>, DConv)>,
    conv2: DConv,
    conv3: DConv,
    conv4: DConv,
    dense_w: Ptr,
    dense_b: Ptr,
    x: Ptr,
    buf: [Ptr; 4],
    slots: [IoSlot; SLOTS],
    /// Captured CUDA Graphs keyed by `(slot, bucketed_rows)`.
    graph_cache: HashMap<(usize, usize), Handle>,
}

fn bucket_rows(rows: usize) -> usize {
    if rows <= 256 {
        256
    } else if rows <= 512 {
        512
    } else if rows <= 1024 {
        1024
    } else if rows <= 16384 {
        rows.next_multiple_of(1024)
    } else {
        rows.next_multiple_of(2048).min(ROWS)
    }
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

        let graphs = (|| -> Result<GraphApi, String> {
            Ok(GraphApi {
                begin_capture: sym!(cuda, "cuStreamBeginCapture_v2"),
                end_capture: sym!(cuda, "cuStreamEndCapture"),
                instantiate: sym!(cuda, "cuGraphInstantiateWithFlags"),
                launch: sym!(cuda, "cuGraphLaunch"),
                destroy_exec: sym!(cuda, "cuGraphExecDestroy"),
                destroy_graph: sym!(cuda, "cuGraphDestroy"),
            })
        })()
        .ok();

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
            graphs,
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

        let s_htod = res.new_stream()?;
        let s_comp = res.new_stream()?;
        let s_dtoh = res.new_stream()?;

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
        let sep = |res: &mut CudaAlloc, s: &crate::cnn::SepConv| -> Result<DSep, String> {
            Ok(DSep { k: s.k, cin: s.cin, cout: s.cout, dw: res.to_device(&s.dw)?, pw: res.to_device(&s.pw)?, b: res.to_device(&s.b)? })
        };
        let conv1 = conv(&mut res, &m.conv1)?;
        let mut blocks = Vec::new();
        for blk in &m.blocks {
            let mut seps = Vec::with_capacity(blk.seps.len());
            for s in &blk.seps {
                seps.push(sep(&mut res, s)?);
            }
            blocks.push((seps, conv(&mut res, &blk.short)?));
        }
        let conv2 = conv(&mut res, &m.conv2)?;
        let conv3 = conv(&mut res, &m.conv3)?;
        let conv4 = conv(&mut res, &m.conv4)?;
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
        let slots = [mk_slot(&mut res)?, mk_slot(&mut res)?, mk_slot(&mut res)?];
        Ok(Device {
            name,
            res,
            s_htod,
            s_comp,
            s_dtoh,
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
            dense_w,
            dense_b,
            x,
            buf,
            slots,
            graph_cache: HashMap::new(),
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
    fn launch_conv(&self, x: Ptr, c: &DConv, act: bool, res_ptr: Ptr, y: Ptr, valid: Ptr, rows: usize) -> Res {
        let (rows_i, n_i, k_i, taps, act_i) = (rows as c_int, c.cout as c_int, c.cin as c_int, c.k as c_int, act as c_int);
        let grid = ((c.cout / 64) as u32, rows.div_ceil(128) as u32);
        self.res.api.launch2(
            self.f_conv,
            grid,
            256,
            self.s_comp,
            &mut args!(x, c.w, y, c.b, valid, res_ptr, rows_i, n_i, k_i, taps, act_i),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_sep(&self, x: Ptr, tmp: Ptr, sp: &DSep, act: bool, y: Ptr, valid: Ptr, rows: usize) -> Res {
        let (rows_i, n_i, k_i, taps, act_i) = (rows as c_int, sp.cout as c_int, sp.cin as c_int, sp.k as c_int, act as c_int);
        if sp.cout == 64 {
            let grid = (1u32, rows.div_ceil(128) as u32);
            self.res.api.launch2(
                self.f_conv_sep,
                grid,
                256,
                self.s_comp,
                &mut args!(x, sp.dw, sp.pw, y, sp.b, valid, rows_i, n_i, k_i, taps, act_i),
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
                &mut args!(tmp, sp.pw, y, sp.b, valid, rows_i, n_i, k_i, act_i),
            )
        }
    }

    fn enqueue_forward_kernels(&self, slot: usize, rows: usize) -> Res {
        let s = &self.slots[slot];
        let api = &self.res.api;
        let rows_i = rows as c_int;
        api.launch2(
            self.f_gru,
            (rows.div_ceil(16) as u32, 1),
            256,
            self.s_comp,
            &mut args!(s.d_sig, s.d_core, s.d_res, s.d_valid, rows_i, self.gru, self.ec, self.er, self.x),
        )?;
        let [mut y, mut a, mut b, tmp] = self.buf;
        self.launch_conv(self.x, &self.conv1, true, 0, y, s.d_valid, rows)?;
        for (seps, short) in &self.blocks {
            let mut cur = y;
            for (i, sp) in seps.iter().enumerate() {
                self.launch_sep(cur, tmp, sp, i < 5, a, s.d_valid, rows)?;
                cur = a;
                std::mem::swap(&mut a, &mut b);
            }
            self.launch_conv(y, short, false, cur, cur, s.d_valid, rows)?;
            if cur == b {
                b = y;
            } else {
                a = y;
            }
            y = cur;
        }
        self.launch_conv(y, &self.conv2, true, 0, a, s.d_valid, rows)?;
        self.launch_conv(a, &self.conv3, true, 0, b, s.d_valid, rows)?;
        self.launch_conv(b, &self.conv4, false, 0, a, s.d_valid, rows)?;
        api.launch2(
            self.f_dense,
            (rows.div_ceil(128) as u32, 1),
            128,
            self.s_comp,
            &mut args!(a, self.dense_w, self.dense_b, s.d_out, rows_i),
        )
    }

    fn get_or_capture_graph(&mut self, slot: usize, brows: usize) -> Result<Option<Handle>, String> {
        if let Some(&ge) = self.graph_cache.get(&(slot, brows)) {
            return Ok(Some(ge));
        }
        let Some(g) = &self.res.api.graphs else { return Ok(None) };
        let (begin, end, inst, destroy_g) = (g.begin_capture, g.end_capture, g.instantiate, g.destroy_graph);
        self.res.api.check(unsafe { begin(self.s_comp, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) }, "cuStreamBeginCapture")?;
        let enq_res = self.enqueue_forward_kernels(slot, brows);
        let mut graph = std::ptr::null_mut();
        let end_rc = unsafe { end(self.s_comp, &mut graph) };
        enq_res?;
        self.res.api.check(end_rc, "cuStreamEndCapture")?;
        let mut exec = std::ptr::null_mut();
        let inst_rc = unsafe { inst(&mut exec, graph, 0) };
        unsafe {
            let _ = destroy_g(graph);
        }
        self.res.api.check(inst_rc, "cuGraphInstantiateWithFlags")?;
        self.res.graph_execs.push(exec);
        self.graph_cache.insert((slot, brows), exec);
        Ok(Some(exec))
    }

    fn submit_async(&mut self, slot: usize, rows: usize) -> Res {
        let brows = if self.res.api.graphs.is_some() { bucket_rows(rows) } else { rows };
        if brows > rows {
            unsafe {
                std::slice::from_raw_parts_mut(self.slots[slot].h_valid.add(rows), brows - rows).fill(0);
            }
        }
        let graph_exec = self.get_or_capture_graph(slot, brows)?;
        let s = &self.slots[slot];
        let api = &self.res.api;
        api.check(unsafe { (api.cu_memcpy_htod_async)(s.d_sig, s.h_sig as *const c_void, rows * RAWDEPTH * 4, self.s_htod) }, "cuMemcpyHtoDAsync(sig)")?;
        api.check(unsafe { (api.cu_memcpy_htod_async)(s.d_core, s.h_core as *const c_void, rows * 4, self.s_htod) }, "cuMemcpyHtoDAsync(core)")?;
        api.check(unsafe { (api.cu_memcpy_htod_async)(s.d_res, s.h_res as *const c_void, rows * 4, self.s_htod) }, "cuMemcpyHtoDAsync(res)")?;
        api.check(unsafe { (api.cu_memcpy_htod_async)(s.d_valid, s.h_valid as *const c_void, brows, self.s_htod) }, "cuMemcpyHtoDAsync(valid)")?;
        api.check(unsafe { (api.cu_event_record)(s.htod_done, self.s_htod) }, "cuEventRecord(htod)")?;

        api.check(unsafe { (api.cu_stream_wait_event)(self.s_comp, s.htod_done, 0) }, "cuStreamWaitEvent(htod)")?;
        if let Some(ge) = graph_exec {
            let launch = api.graphs.as_ref().unwrap().launch;
            api.check(unsafe { launch(ge, self.s_comp) }, "cuGraphLaunch")?;
        } else {
            self.enqueue_forward_kernels(slot, rows)?;
        }
        api.check(unsafe { (api.cu_event_record)(s.comp_done, self.s_comp) }, "cuEventRecord(comp)")?;

        api.check(unsafe { (api.cu_stream_wait_event)(self.s_dtoh, s.comp_done, 0) }, "cuStreamWaitEvent(comp)")?;
        api.check(unsafe { (api.cu_memcpy_dtoh_async)(s.h_out as *mut c_void, s.d_out, rows * 12, self.s_dtoh) }, "cuMemcpyDtoHAsync")?;
        api.check(unsafe { (api.cu_event_record)(s.dtoh_done, self.s_dtoh) }, "cuEventRecord(dtoh)")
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
    tiles: Vec<(usize, usize, usize, usize)>,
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

struct SharedQueue {
    state: Mutex<(VecDeque<Job>, bool)>,
    cv: Condvar,
}

impl SharedQueue {
    fn new() -> Self {
        Self { state: Mutex::new((VecDeque::new(), false)), cv: Condvar::new() }
    }
    fn push(&self, job: Job) {
        let mut g = self.state.lock().unwrap();
        g.0.push_back(job);
        self.cv.notify_one();
    }
    fn close(&self) {
        let mut g = self.state.lock().unwrap();
        g.1 = true;
        self.cv.notify_all();
    }
    /// Pulls up to `max_rows` of jobs without blocking; returns `(pulled, closed)`.
    fn try_pull_up_to(&self, max_rows: usize, out: &mut Vec<Job>) -> bool {
        let mut g = self.state.lock().unwrap();
        let mut pulled_rows = 0usize;
        while pulled_rows < max_rows {
            if let Some(j) = g.0.pop_front() {
                pulled_rows += job_rows(&j);
                out.push(j);
            } else {
                break;
            }
        }
        g.1
    }
    /// Blocks until at least one job is available or the queue is closed.
    fn recv_one(&self) -> Option<Job> {
        let mut g = self.state.lock().unwrap();
        loop {
            if let Some(j) = g.0.pop_front() {
                return Some(j);
            }
            if g.1 {
                return None;
            }
            g = self.cv.wait(g).unwrap();
        }
    }
}

struct InFlight {
    slot: usize,
    rows: usize,
    placed: Vec<(u64, usize, usize)>,
}

fn job_rows(j: &Job) -> usize {
    j.tiles[j.next..].iter().map(|&(a, b, _, _)| (b - a) + GAP).sum()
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
            // core/res indices are <= 1024, so u32 and i32 share identical bit patterns; copy in bulk.
            let core_i32: &[i32] = unsafe { std::slice::from_raw_parts(job.core[a..b].as_ptr() as *const i32, len) };
            let res_i32: &[i32] = unsafe { std::slice::from_raw_parts(job.res[a..b].as_ptr() as *const i32, len) };
            core[rows..rows + len].copy_from_slice(core_i32);
            res[rows..rows + len].copy_from_slice(res_i32);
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

fn serve_cuda(mut dev: Device, q: Arc<SharedQueue>) {
    // Overlap early once >= 16k rows are queued; otherwise retire the oldest in-flight batch first to coalesce fuller batches.
    const MIN_OVERLAP_ROWS: usize = ROWS / 4;
    let prof = std::env::var_os("DNASCENT_GPU_PROFILE").is_some();
    let (mut n_batches, mut sum_rows, mut wait_ns, mut pack_ns, mut sync_ns) = (0u64, 0u64, 0u128, 0u128, 0u128);

    let mut jobs: HashMap<u64, Job> = HashMap::new();
    let mut ready: VecDeque<u64> = VecDeque::new();
    let mut pulled = Vec::new();
    let mut ready_rows = 0usize;
    let mut next_id = 0u64;
    let mut next_slot = 0usize;
    let mut inflight: VecDeque<InFlight> = VecDeque::with_capacity(SLOTS);

    loop {
        let want = (2 * ROWS).saturating_sub(ready_rows);
        pulled.clear();
        let closed = if want > 0 { q.try_pull_up_to(want, &mut pulled) } else { false };
        for j in pulled.drain(..) {
            let id = next_id;
            next_id += 1;
            ready_rows += job_rows(&j);
            jobs.insert(id, j);
            ready.push_back(id);
        }

        if inflight.len() == SLOTS || ready.is_empty() || (!inflight.is_empty() && !closed && ready_rows < MIN_OVERLAP_ROWS) {
            if let Some(prev) = inflight.pop_front() {
                let t0 = if prof { Some(std::time::Instant::now()) } else { None };
                let out = dev.finish_async(prev.slot, prev.rows).unwrap_or_else(|e| crate::common::fail(format!("GPU error: {e}")));
                complete_batch(prev.placed, out, &mut jobs);
                if let Some(t0) = t0 {
                    sync_ns += t0.elapsed().as_nanos();
                }
                continue;
            }
            if ready.is_empty() {
                let t0 = if prof { Some(std::time::Instant::now()) } else { None };
                let item = q.recv_one();
                if let Some(t0) = t0 {
                    wait_ns += t0.elapsed().as_nanos();
                }
                match item {
                    Some(j) => {
                        let id = next_id;
                        next_id += 1;
                        ready_rows += job_rows(&j);
                        jobs.insert(id, j);
                        ready.push_back(id);
                        continue;
                    }
                    None => {
                        if prof && n_batches > 0 {
                            eprintln!(
                                "gpuprof_summary\tbatches={n_batches}\tavg_rows={:.0}\tfill={:.3}\twait_ms={:.1}\tpack_ms={:.1}\tsync_ms={:.1}",
                                sum_rows as f64 / n_batches as f64,
                                sum_rows as f64 / (n_batches as f64 * ROWS as f64),
                                wait_ns as f64 / 1e6,
                                pack_ns as f64 / 1e6,
                                sync_ns as f64 / 1e6,
                            );
                        }
                        return;
                    }
                }
            }
        }

        let slot = next_slot;
        next_slot = (next_slot + 1) % SLOTS;
        let t0 = if prof { Some(std::time::Instant::now()) } else { None };
        let (rows, placed) = {
            let (sig, core, res, valid) = dev.host_in_mut(slot);
            pack_batch(&mut ready, &mut jobs, sig, core, res, valid)
        };
        if let Some(t0) = t0 {
            pack_ns += t0.elapsed().as_nanos();
        }
        ready_rows = ready_rows.saturating_sub(rows.saturating_sub(GAP));
        n_batches += 1;
        sum_rows += rows as u64;
        if let Err(e) = dev.submit_async(slot, rows) {
            crate::common::fail(format!("GPU error: {e}"));
        }
        inflight.push_back(InFlight { slot, rows, placed });
    }
}

fn serve_sync(mut dev: Box<dyn Backend>, q: Arc<SharedQueue>) {
    let mut sig = vec![0f32; ROWS * RAWDEPTH];
    let mut core = vec![0i32; ROWS];
    let mut res = vec![0i32; ROWS];
    let mut valid = vec![0u8; ROWS];
    let mut out = vec![0f32; ROWS * 3];
    let mut jobs: HashMap<u64, Job> = HashMap::new();
    let mut ready: VecDeque<u64> = VecDeque::new();
    let mut pulled = Vec::new();
    let mut ready_rows = 0usize;
    let mut next_id = 0u64;
    loop {
        if ready.is_empty() {
            match q.recv_one() {
                Some(j) => {
                    let id = next_id;
                    next_id += 1;
                    ready_rows += job_rows(&j);
                    jobs.insert(id, j);
                    ready.push_back(id);
                }
                None => return,
            }
        }
        let want = ROWS.saturating_sub(ready_rows);
        pulled.clear();
        if want > 0 {
            let _ = q.try_pull_up_to(want, &mut pulled);
        }
        for j in pulled.drain(..) {
            let id = next_id;
            next_id += 1;
            ready_rows += job_rows(&j);
            jobs.insert(id, j);
            ready.push_back(id);
        }
        let (rows, placed) = pack_batch(&mut ready, &mut jobs, &mut sig, &mut core, &mut res, &mut valid);
        ready_rows = ready_rows.saturating_sub(rows.saturating_sub(GAP));
        if let Err(e) = dev.run(rows, &sig[..rows * RAWDEPTH], &core[..rows], &res[..rows], &valid[..rows], &mut out[..rows * 3]) {
            crate::common::fail(format!("GPU error: {e}"));
        }
        complete_batch(placed, &out[..rows * 3], &mut jobs);
    }
}

enum Opened {
    Cuda(Device),
    Wgpu(Box<dyn Backend>),
}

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

/// Work-stealing pool of one or more GPUs initialized in parallel.
pub struct GpuPool {
    queue: Arc<SharedQueue>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl Drop for GpuPool {
    fn drop(&mut self) {
        self.queue.close();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

impl GpuPool {
    pub fn new(m: &Model, ordinals: &[i32]) -> Result<GpuPool, String> {
        if ordinals.is_empty() {
            return Err("no GPU devices specified".into());
        }
        let queue = Arc::new(SharedQueue::new());
        let weights = Arc::new(m.clone());

        // Probe first device to lock backend (prevents mixing CUDA GPU 0 with a slow Vulkan iGPU on ordinal 1),
        // then initialize remaining devices in parallel so multi-GPU PTX JIT does not serialize.
        let mut threads = Vec::new();
        let mut backend_lock: Option<&'static str> = None;
        let mut last_err = String::new();

        let spawn_one = |ord: i32, lock: Option<&'static str>, weights: Arc<Model>, q: Arc<SharedQueue>| {
            let (ready_tx, ready_rx) = channel();
            let handle = std::thread::spawn(move || match open_backend(&weights, ord, lock) {
                Ok((opened, name, kind)) => {
                    eprintln!("Running the model on {name}.");
                    let _ = ready_tx.send(Ok(kind));
                    match opened {
                        Opened::Cuda(d) => serve_cuda(d, q),
                        Opened::Wgpu(d) => serve_sync(d, q),
                    }
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                }
            });
            (handle, ready_rx)
        };

        let mut remaining = Vec::new();
        for (idx, &ord) in ordinals.iter().enumerate() {
            if backend_lock.is_none() {
                let (handle, rx) = spawn_one(ord, None, weights.clone(), queue.clone());
                match rx.recv().map_err(|e| e.to_string()).and_then(|r| r) {
                    Ok(kind) => {
                        backend_lock = Some(kind);
                        threads.push(handle);
                        remaining.extend_from_slice(&ordinals[idx + 1..]);
                        break;
                    }
                    Err(e) => {
                        let _ = handle.join();
                        eprintln!("Warning: could not use GPU {ord} ({e}).");
                        last_err = e;
                    }
                }
            }
        }

        if !remaining.is_empty() {
            let pending: Vec<_> = remaining
                .into_iter()
                .map(|ord| (ord, spawn_one(ord, backend_lock, weights.clone(), queue.clone())))
                .collect();
            for (ord, (handle, rx)) in pending {
                match rx.recv().map_err(|e| e.to_string()).and_then(|r| r) {
                    Ok(_) => threads.push(handle),
                    Err(e) => {
                        let _ = handle.join();
                        eprintln!("Warning: could not use GPU {ord} ({e}).");
                    }
                }
            }
        }

        if threads.is_empty() {
            return Err(if last_err.is_empty() { "no usable GPU found".into() } else { last_err });
        }
        Ok(GpuPool { queue, threads })
    }

    pub fn submit_owned(&self, core: Vec<u32>, res: Vec<u32>, sig: Vec<f32>) -> Receiver<Vec<f32>> {
        let n = core.len();
        assert_eq!(res.len(), n);
        assert_eq!(sig.len(), n * RAWDEPTH);
        assert!(core.iter().all(|&c| c < 1025), "core embedding index out of range");
        assert!(res.iter().all(|&r| r < 257), "residual embedding index out of range");
        let (tx, rx) = channel();
        let job = Job { core, res, sig, out: vec![0.0; n * 3], tiles: tiles(n), next: 0, done: 0, tx };
        self.queue.push(job);
        rx
    }

    pub fn predict_owned(&self, core: Vec<u32>, res: Vec<u32>, sig: Vec<f32>) -> Vec<f32> {
        self.submit_owned(core, res, sig).recv().expect("GPU thread stopped")
    }
}

// ---------------------------------------------------------------------------
// Native CUDA GPU pool for v5 distilled T-only ConvNeXt student (`StudentV5`)
// ---------------------------------------------------------------------------

struct DV5Block {
    dw: Ptr,
    dw_b: Ptr,
    ln_w: Ptr,
    ln_b: Ptr,
    pw1_w: Ptr,
    pw1_b: Ptr,
    pw2_w: Ptr,
    pw2_b: Ptr,
    k: usize,
    dilation: usize,
}

struct V5IoSlot {
    h_stats: *mut f32,
    h_core: *mut i32,
    h_res: *mut i32,
    h_valid: *mut u8,
    h_out: *mut f32,
    d_stats: Ptr,
    d_core: Ptr,
    d_res: Ptr,
    d_valid: Ptr,
    d_out: Ptr,
    htod_done: Handle,
    comp_done: Handle,
    dtoh_done: Handle,
}

struct V5Device {
    name: String,
    res: CudaAlloc,
    s_htod: Handle,
    s_comp: Handle,
    s_dtoh: Handle,
    f_stem: Handle,
    f_dw_ln: Handle,
    f_gemm_v5: Handle,
    f_head: Handle,
    dim: usize,
    ec: Ptr,
    er: Ptr,
    stem_w: Ptr,
    stem_b: Ptr,
    blocks: Vec<DV5Block>,
    head_w: Ptr,
    head_b: Ptr,
    buf_x: Ptr,
    buf_tmp: Ptr,
    buf_hid: Ptr,
    slots: [V5IoSlot; SLOTS],
    graph_cache: HashMap<(usize, usize), Handle>,
}

impl V5Device {
    fn new(m: &StudentV5, ordinal: i32) -> Result<V5Device, String> {
        if m.dim == 0 || m.dim % 64 != 0 || m.dim > 256 {
            return Err(format!("StudentV5 CUDA requires dim in {{64, 128, 192, 256}}, got {}", m.dim));
        }
        let cuda = open(&["libcuda.so.1", "libcuda.so"])?;
        let cu_init: unsafe extern "C" fn(u32) -> c_int = sym!(cuda, "cuInit");
        let cu_device_get: unsafe extern "C" fn(*mut c_int, c_int) -> c_int = sym!(cuda, "cuDeviceGet");
        let cu_primary_ctx_retain: unsafe extern "C" fn(*mut Handle, c_int) -> c_int = sym!(cuda, "cuDevicePrimaryCtxRetain");
        let cu_ctx_set_current: unsafe extern "C" fn(Handle) -> c_int = sym!(cuda, "cuCtxSetCurrent");
        let cu_module_load_data: unsafe extern "C" fn(*mut Handle, *const c_void) -> c_int = sym!(cuda, "cuModuleLoadData");
        let cu_module_get_function: unsafe extern "C" fn(*mut Handle, Handle, *const c_char) -> c_int = sym!(cuda, "cuModuleGetFunction");

        let graphs = (|| -> Result<GraphApi, String> {
            Ok(GraphApi {
                begin_capture: sym!(cuda, "cuStreamBeginCapture_v2"),
                end_capture: sym!(cuda, "cuStreamEndCapture"),
                instantiate: sym!(cuda, "cuGraphInstantiateWithFlags"),
                launch: sym!(cuda, "cuGraphLaunch"),
                destroy_exec: sym!(cuda, "cuGraphExecDestroy"),
                destroy_graph: sym!(cuda, "cuGraphDestroy"),
            })
        })()
        .ok();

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
            graphs,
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
        let f_stem = func(&res.api, c"v5_stem")?;
        let f_dw_ln = func(&res.api, c"v5_dw_ln")?;
        let f_gemm_v5 = func(&res.api, c"gemm_1x1_v5")?;
        let f_head = func(&res.api, c"v5_head_softmax")?;

        let s_htod = res.new_stream()?;
        let s_comp = res.new_stream()?;
        let s_dtoh = res.new_stream()?;

        let ec = res.to_device(&m.emb_core)?;
        let er = res.to_device(&m.emb_res)?;
        let stem_w = res.to_device(&m.stem_w)?;
        let stem_b = res.to_device(&m.stem_b)?;
        let mut blocks = Vec::with_capacity(m.blocks.len());
        for blk in &m.blocks {
            blocks.push(DV5Block {
                dw: res.to_device(&blk.dw)?,
                dw_b: res.to_device(&blk.dw_b)?,
                ln_w: res.to_device(&blk.ln_w)?,
                ln_b: res.to_device(&blk.ln_b)?,
                pw1_w: res.to_device(&blk.pw1_w)?,
                pw1_b: res.to_device(&blk.pw1_b)?,
                pw2_w: res.to_device(&blk.pw2_w)?,
                pw2_b: res.to_device(&blk.pw2_b)?,
                k: blk.k,
                dilation: blk.dilation,
            });
        }
        let head_w = res.to_device(&m.head_w)?;
        let head_b = res.to_device(&m.head_b)?;
        let d = m.dim;
        let buf_x = res.alloc_dev(ROWS * d * 4)?;
        let buf_tmp = res.alloc_dev(ROWS * d * 4)?;
        let buf_hid = res.alloc_dev(ROWS * d * 2 * 4)?;

        let mk_slot = |res: &mut CudaAlloc| -> Result<V5IoSlot, String> {
            Ok(V5IoSlot {
                h_stats: res.alloc_host(ROWS * V5_STATS * 4)? as *mut f32,
                h_core: res.alloc_host(ROWS * 4)? as *mut i32,
                h_res: res.alloc_host(ROWS * 4)? as *mut i32,
                h_valid: res.alloc_host(ROWS)? as *mut u8,
                h_out: res.alloc_host(ROWS * 3 * 4)? as *mut f32,
                d_stats: res.alloc_dev(ROWS * V5_STATS * 4)?,
                d_core: res.alloc_dev(ROWS * 4)?,
                d_res: res.alloc_dev(ROWS * 4)?,
                d_valid: res.alloc_dev(ROWS)?,
                d_out: res.alloc_dev(ROWS * 3 * 4)?,
                htod_done: res.new_event()?,
                comp_done: res.new_event()?,
                dtoh_done: res.new_event()?,
            })
        };
        let slots = [mk_slot(&mut res)?, mk_slot(&mut res)?, mk_slot(&mut res)?];
        Ok(V5Device {
            name,
            res,
            s_htod,
            s_comp,
            s_dtoh,
            f_stem,
            f_dw_ln,
            f_gemm_v5,
            f_head,
            dim: d,
            ec,
            er,
            stem_w,
            stem_b,
            blocks,
            head_w,
            head_b,
            buf_x,
            buf_tmp,
            buf_hid,
            slots,
            graph_cache: HashMap::new(),
        })
    }

    fn host_in_mut(&mut self, slot: usize) -> (&mut [f32], &mut [i32], &mut [i32], &mut [u8]) {
        let s = &self.slots[slot];
        unsafe {
            (
                std::slice::from_raw_parts_mut(s.h_stats, ROWS * V5_STATS),
                std::slice::from_raw_parts_mut(s.h_core, ROWS),
                std::slice::from_raw_parts_mut(s.h_res, ROWS),
                std::slice::from_raw_parts_mut(s.h_valid, ROWS),
            )
        }
    }

    fn enqueue_forward_kernels(&self, slot: usize, rows: usize) -> Res {
        let s = &self.slots[slot];
        let api = &self.res.api;
        let rows_i = rows as c_int;
        let d_i = self.dim as c_int;
        let d2_i = (self.dim * 2) as c_int;
        api.launch2(
            self.f_stem,
            (rows as u32, 1),
            self.dim as u32,
            self.s_comp,
            &mut args!(s.d_core, s.d_res, s.d_stats, s.d_valid, self.ec, self.er, self.stem_w, self.stem_b, self.buf_x, rows_i, d_i),
        )?;
        let zero_ptr: Ptr = 0;
        let act_silu: c_int = 2;
        let act_none: c_int = 0;
        let pw1_grid = (((self.dim * 2) / 64) as u32, rows.div_ceil(128) as u32);
        let pw2_grid = ((self.dim / 64) as u32, rows.div_ceil(128) as u32);
        for blk in &self.blocks {
            let k_i = blk.k as c_int;
            let dil_i = blk.dilation as c_int;
            api.launch2(
                self.f_dw_ln,
                (rows as u32, 1),
                self.dim as u32,
                self.s_comp,
                &mut args!(self.buf_x, blk.dw, blk.dw_b, blk.ln_w, blk.ln_b, s.d_valid, self.buf_tmp, rows_i, d_i, k_i, dil_i),
            )?;
            api.launch2(
                self.f_gemm_v5,
                pw1_grid,
                256,
                self.s_comp,
                &mut args!(self.buf_tmp, blk.pw1_w, self.buf_hid, blk.pw1_b, s.d_valid, zero_ptr, rows_i, d2_i, d_i, act_silu),
            )?;
            api.launch2(
                self.f_gemm_v5,
                pw2_grid,
                256,
                self.s_comp,
                &mut args!(self.buf_hid, blk.pw2_w, self.buf_x, blk.pw2_b, s.d_valid, self.buf_x, rows_i, d_i, d2_i, act_none),
            )?;
        }
        api.launch2(
            self.f_head,
            (rows.div_ceil(128) as u32, 1),
            128,
            self.s_comp,
            &mut args!(self.buf_x, self.head_w, self.head_b, s.d_out, rows_i, d_i),
        )
    }

    fn get_or_capture_graph(&mut self, slot: usize, brows: usize) -> Result<Option<Handle>, String> {
        if let Some(&ge) = self.graph_cache.get(&(slot, brows)) {
            return Ok(Some(ge));
        }
        let Some(g) = &self.res.api.graphs else { return Ok(None) };
        let (begin, end, inst, destroy_g) = (g.begin_capture, g.end_capture, g.instantiate, g.destroy_graph);
        self.res.api.check(unsafe { begin(self.s_comp, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) }, "cuStreamBeginCapture")?;
        let enq_res = self.enqueue_forward_kernels(slot, brows);
        let mut graph = std::ptr::null_mut();
        let end_rc = unsafe { end(self.s_comp, &mut graph) };
        enq_res?;
        self.res.api.check(end_rc, "cuStreamEndCapture")?;
        let mut exec = std::ptr::null_mut();
        let inst_rc = unsafe { inst(&mut exec, graph, 0) };
        unsafe {
            let _ = destroy_g(graph);
        }
        self.res.api.check(inst_rc, "cuGraphInstantiateWithFlags")?;
        self.res.graph_execs.push(exec);
        self.graph_cache.insert((slot, brows), exec);
        Ok(Some(exec))
    }

    fn submit_async(&mut self, slot: usize, rows: usize) -> Res {
        let brows = if self.res.api.graphs.is_some() { bucket_rows(rows) } else { rows };
        if brows > rows {
            unsafe {
                std::slice::from_raw_parts_mut(self.slots[slot].h_valid.add(rows), brows - rows).fill(0);
            }
        }
        let graph_exec = self.get_or_capture_graph(slot, brows)?;
        let s = &self.slots[slot];
        let api = &self.res.api;
        api.check(unsafe { (api.cu_memcpy_htod_async)(s.d_stats, s.h_stats as *const c_void, rows * V5_STATS * 4, self.s_htod) }, "cuMemcpyHtoDAsync(stats)")?;
        api.check(unsafe { (api.cu_memcpy_htod_async)(s.d_core, s.h_core as *const c_void, rows * 4, self.s_htod) }, "cuMemcpyHtoDAsync(core)")?;
        api.check(unsafe { (api.cu_memcpy_htod_async)(s.d_res, s.h_res as *const c_void, rows * 4, self.s_htod) }, "cuMemcpyHtoDAsync(res)")?;
        api.check(unsafe { (api.cu_memcpy_htod_async)(s.d_valid, s.h_valid as *const c_void, brows, self.s_htod) }, "cuMemcpyHtoDAsync(valid)")?;
        api.check(unsafe { (api.cu_event_record)(s.htod_done, self.s_htod) }, "cuEventRecord(htod)")?;

        api.check(unsafe { (api.cu_stream_wait_event)(self.s_comp, s.htod_done, 0) }, "cuStreamWaitEvent(htod)")?;
        if let Some(ge) = graph_exec {
            let launch = api.graphs.as_ref().unwrap().launch;
            api.check(unsafe { launch(ge, self.s_comp) }, "cuGraphLaunch")?;
        } else {
            self.enqueue_forward_kernels(slot, rows)?;
        }
        api.check(unsafe { (api.cu_event_record)(s.comp_done, self.s_comp) }, "cuEventRecord(comp)")?;

        api.check(unsafe { (api.cu_stream_wait_event)(self.s_dtoh, s.comp_done, 0) }, "cuStreamWaitEvent(comp)")?;
        api.check(unsafe { (api.cu_memcpy_dtoh_async)(s.h_out as *mut c_void, s.d_out, rows * 12, self.s_dtoh) }, "cuMemcpyDtoHAsync")?;
        api.check(unsafe { (api.cu_event_record)(s.dtoh_done, self.s_dtoh) }, "cuEventRecord(dtoh)")
    }

    fn finish_async(&self, slot: usize, rows: usize) -> Result<&[f32], String> {
        let s = &self.slots[slot];
        self.res.api.check(unsafe { (self.res.api.cu_event_synchronize)(s.dtoh_done) }, "cuEventSynchronize(dtoh)")?;
        Ok(unsafe { std::slice::from_raw_parts(s.h_out, rows * 3) })
    }
}

fn v5_tiles(n: usize) -> Vec<(usize, usize, usize, usize)> {
    if n <= TILE + 2 * V5_MARGIN {
        return vec![(0, n, 0, n)];
    }
    (0..n)
        .step_by(TILE)
        .map(|s| {
            let e = (s + TILE).min(n);
            (s.saturating_sub(V5_MARGIN), (e + V5_MARGIN).min(n), s, e)
        })
        .collect()
}

fn v5_job_rows(j: &Job) -> usize {
    j.tiles[j.next..].iter().map(|&(a, b, _, _)| (b - a) + V5_GAP).sum()
}

fn pack_v5_batch(
    ready: &mut VecDeque<u64>,
    jobs: &mut HashMap<u64, Job>,
    stats: &mut [f32],
    core: &mut [i32],
    res: &mut [i32],
    valid: &mut [u8],
) -> (usize, Vec<(u64, usize, usize)>) {
    let mut rows = V5_GAP;
    let mut placed = Vec::new();
    while let Some(&jid) = ready.front() {
        let job = jobs.get_mut(&jid).unwrap();
        let mut fit = true;
        while job.next < job.tiles.len() {
            let (a, b, _, _) = job.tiles[job.next];
            if rows + (b - a) + V5_GAP > ROWS {
                fit = false;
                break;
            }
            valid[rows - V5_GAP..rows].fill(0);
            let len = b - a;
            stats[rows * V5_STATS..(rows + len) * V5_STATS].copy_from_slice(&job.sig[a * V5_STATS..b * V5_STATS]);
            let core_i32: &[i32] = unsafe { std::slice::from_raw_parts(job.core[a..b].as_ptr() as *const i32, len) };
            let res_i32: &[i32] = unsafe { std::slice::from_raw_parts(job.res[a..b].as_ptr() as *const i32, len) };
            core[rows..rows + len].copy_from_slice(core_i32);
            res[rows..rows + len].copy_from_slice(res_i32);
            valid[rows..rows + len].fill(1);
            placed.push((jid, job.next, rows));
            rows += len + V5_GAP;
            job.next += 1;
        }
        if job.next >= job.tiles.len() {
            ready.pop_front();
        }
        if !fit {
            break;
        }
    }
    valid[rows - V5_GAP..rows].fill(0);
    (rows, placed)
}

fn serve_v5_cuda(mut dev: V5Device, q: Arc<SharedQueue>) {
    const MIN_OVERLAP_ROWS: usize = ROWS / 8;
    let mut jobs: HashMap<u64, Job> = HashMap::new();
    let mut ready: VecDeque<u64> = VecDeque::new();
    let mut pulled = Vec::new();
    let mut ready_rows = 0usize;
    let mut next_id = 0u64;
    let mut next_slot = 0usize;
    let mut inflight: VecDeque<InFlight> = VecDeque::with_capacity(SLOTS);

    loop {
        let want = (2 * ROWS).saturating_sub(ready_rows);
        pulled.clear();
        let closed = if want > 0 { q.try_pull_up_to(want, &mut pulled) } else { false };
        for j in pulled.drain(..) {
            let id = next_id;
            next_id += 1;
            ready_rows += v5_job_rows(&j);
            jobs.insert(id, j);
            ready.push_back(id);
        }

        if inflight.len() == SLOTS || ready.is_empty() || (!inflight.is_empty() && !closed && ready_rows < MIN_OVERLAP_ROWS) {
            if let Some(prev) = inflight.pop_front() {
                let out = dev.finish_async(prev.slot, prev.rows).unwrap_or_else(|e| crate::common::fail(format!("GPU error: {e}")));
                complete_batch(prev.placed, out, &mut jobs);
                continue;
            }
            if ready.is_empty() {
                match q.recv_one() {
                    Some(j) => {
                        let id = next_id;
                        next_id += 1;
                        ready_rows += v5_job_rows(&j);
                        jobs.insert(id, j);
                        ready.push_back(id);
                        continue;
                    }
                    None => return,
                }
            }
        }

        let slot = next_slot;
        next_slot = (next_slot + 1) % SLOTS;
        let (rows, placed) = {
            let (stats, core, res, valid) = dev.host_in_mut(slot);
            pack_v5_batch(&mut ready, &mut jobs, stats, core, res, valid)
        };
        ready_rows = ready_rows.saturating_sub(rows.saturating_sub(V5_GAP));
        if let Err(e) = dev.submit_async(slot, rows) {
            crate::common::fail(format!("GPU error: {e}"));
        }
        inflight.push_back(InFlight { slot, rows, placed });
    }
}

pub struct V5GpuPool {
    queue: Arc<SharedQueue>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl Drop for V5GpuPool {
    fn drop(&mut self) {
        self.queue.close();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

impl V5GpuPool {
    pub fn new(m: &StudentV5, ordinals: &[i32]) -> Result<V5GpuPool, String> {
        if ordinals.is_empty() {
            return Err("no GPU devices specified".into());
        }
        let queue = Arc::new(SharedQueue::new());
        let weights = Arc::new(m.clone());
        let mut threads = Vec::new();
        let mut last_err = String::new();
        let pending: Vec<_> = ordinals
            .iter()
            .map(|&ord| {
                let (ready_tx, ready_rx) = channel();
                let w = weights.clone();
                let q = queue.clone();
                let handle = std::thread::spawn(move || match V5Device::new(&w, ord) {
                    Ok(d) => {
                        eprintln!("Running the v5 student model on {} (CUDA).", d.name);
                        let _ = ready_tx.send(Ok(()));
                        serve_v5_cuda(d, q);
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                    }
                });
                (ord, handle, ready_rx)
            })
            .collect();
        for (ord, handle, rx) in pending {
            match rx.recv().map_err(|e| e.to_string()).and_then(|r| r) {
                Ok(()) => threads.push(handle),
                Err(e) => {
                    let _ = handle.join();
                    eprintln!("Warning: could not use GPU {ord} for v5 student ({e}).");
                    last_err = e;
                }
            }
        }
        if threads.is_empty() {
            return Err(if last_err.is_empty() { "no usable CUDA GPU found for v5 student".into() } else { last_err });
        }
        Ok(V5GpuPool { queue, threads })
    }

    pub fn submit_t(&self, core: Vec<u32>, res: Vec<u32>, stats: Vec<f32>) -> Receiver<Vec<f32>> {
        let n = core.len();
        assert_eq!(res.len(), n);
        assert_eq!(stats.len(), n * V5_STATS);
        let (tx, rx) = channel();
        if n == 0 {
            let _ = tx.send(Vec::new());
            return rx;
        }
        let job = Job { core, res, sig: stats, out: vec![0.0; n * 3], tiles: v5_tiles(n), next: 0, done: 0, tx };
        self.queue.push(job);
        rx
    }

    pub fn predict_t(&self, core: Vec<u32>, res: Vec<u32>, stats: Vec<f32>) -> Vec<f32> {
        self.submit_t(core, res, stats).recv().expect("V5 GPU thread stopped")
    }
}

const _: () = assert!(HID == 16 && RAWDEPTH == 20);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_cpu() {
        let dir = std::env::var("DNASCENT_MODEL").unwrap_or(concat!(env!("CARGO_MANIFEST_DIR"), "/../dnn_models/detect_model_BrdUEdU_DNAr10_4_1").into());
        if !std::path::Path::new(&dir).exists() {
            eprintln!("skipped: no model at {dir}");
            return;
        }
        let m = Model::load(&dir);
        let g = match GpuPool::new(&m, &[0]) {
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
                (
                    (0..n).map(|_| 1 + (rnd() % 1024) as u32).collect(),
                    (0..n).map(|_| 1 + (rnd() % 256) as u32).collect(),
                    (0..n * RAWDEPTH).map(|i| if i % RAWDEPTH < 14 { (rnd() % 2000) as f32 / 1000.0 - 1.0 } else { 0.0 }).collect(),
                )
            })
            .collect();
        let cpu: Vec<Vec<f32>> = reads.iter().map(|(c, r, s)| m.predict(c, r, s)).collect();
        let gpu: Vec<Vec<f32>> = std::thread::scope(|s| {
            let hs: Vec<_> = reads.iter().map(|(c, r, sg)| s.spawn(|| g.predict_owned(c.clone(), r.clone(), sg.clone()))).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (i, (a, b)) in cpu.iter().zip(&gpu).enumerate() {
            let max = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            eprintln!("n={} max abs diff GPU vs CPU {max:e}", reads[i].0.len());
            assert!(max < 1e-5, "read {i} n={} max diff {max}", reads[i].0.len());
        }
    }

    #[test]
    fn v5_gpu_matches_cpu() {
        let path = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../dnn_models/v5_student_BrdUEdU_DNAr10_4_1/model.safetensors"));
        if !path.exists() {
            eprintln!("skipped: no v5 model at {}", path.display());
            return;
        }
        let m = StudentV5::load(path);
        let g = match V5GpuPool::new(&m, &[0]) {
            Ok(g) => g,
            Err(e) => return eprintln!("skipped: {e}"),
        };
        let mut x: u64 = 12345;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let reads: Vec<(Vec<u32>, Vec<u32>, Vec<f32>)> = [1, 17, 500, 4096, 17000]
            .iter()
            .map(|&n| {
                (
                    (0..n).map(|_| 1 + (rnd() % 1024) as u32).collect(),
                    (0..n).map(|_| 1 + (rnd() % 256) as u32).collect(),
                    (0..n * V5_STATS).map(|_| (rnd() % 2000) as f32 / 1000.0 - 1.0).collect(),
                )
            })
            .collect();
        let cpu: Vec<Vec<f32>> = reads.iter().map(|(c, r, s)| m.predict_t(c, r, s)).collect();
        let gpu: Vec<Vec<f32>> = std::thread::scope(|s| {
            let hs: Vec<_> = reads.iter().map(|(c, r, st)| s.spawn(|| g.predict_t(c.clone(), r.clone(), st.clone()))).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (i, (a, b)) in cpu.iter().zip(&gpu).enumerate() {
            let max = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            eprintln!("v5 n={} max abs diff GPU vs CPU {max:e}", reads[i].0.len());
            assert!(max < 1e-5, "v5 read {i} n={} max diff {max}", reads[i].0.len());
        }
    }
}
