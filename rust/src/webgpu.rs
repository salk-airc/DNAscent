//! The detect CNN on non-NVIDIA GPUs through wgpu: Vulkan (AMD, Intel) or Metal (Apple). Same network, buffers and
//! batch layout as the CUDA device in gpu.rs; the kernels in src/kernels.wgsl port src/kernels.cu.

use crate::cnn::{Model, RAWDEPTH};
use crate::gpu::{Backend, Res, GAP, ROWS};
use std::collections::HashMap;

const WGSL: &str = include_str!("kernels.wgsl");
const KERNELS: [&str; 6] = ["gru_embed", "dwconv", "affine", "resadd", "dense_softmax", "sgemm"];
const GRU: usize = 0;
const DW: usize = 1;
const AFF: usize = 2;
const RESADD: usize = 3;
const DENSE: usize = 4;
const GEMM: usize = 5;
/// Parameter slots per batch; a forward pass uses about 300.
const SLOTS: usize = 1024;
/// Activation buffers: x, five [ROWS, 256] work buffers, out.
const X: usize = 0;
const OUT: usize = 6;

struct Conv {
    k: usize,
    cin: usize,
    cout: usize,
    w: u32,
    b: u32,
}
struct Sep {
    k: usize,
    cin: usize,
    cout: usize,
    dw: u32,
    pw: u32,
    b: u32,
}
struct Bn {
    sc: u32,
    of: u32,
}

struct Dispatch {
    kernel: usize,
    src: usize,
    dst: usize,
    groups: (u32, u32),
    p: [u32; 8],
}

pub struct Device {
    pub name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipes: Vec<wgpu::ComputePipeline>,
    layout: wgpu::BindGroupLayout,
    groups: HashMap<(usize, usize), wgpu::BindGroup>,
    params: wgpu::Buffer,
    slot: usize,
    weights: wgpu::Buffer,
    inp: wgpu::Buffer,
    acts: Vec<wgpu::Buffer>,
    staging: wgpu::Buffer,
    gru: u32,
    ec: u32,
    er: u32,
    conv1: (Conv, Bn),
    blocks: Vec<(Vec<(Sep, Bn)>, (Conv, Bn))>,
    conv2: (Conv, Bn),
    conv3: (Conv, Bn),
    conv4: Conv,
    ones: u32,
    zeros: u32,
    dense_w: u32,
    dense_b: u32,
    list: Vec<Dispatch>,
}

fn bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

/// Runs a future that wgpu completes on its own (native backends resolve adapter and device requests immediately).
fn block_on<F: std::future::Future>(f: F) -> F::Output {
    let mut f = std::pin::pin!(f);
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    loop {
        if let std::task::Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}

impl Device {
    /// The `ordinal`-th hardware adapter wgpu finds (software renderers excluded).
    pub fn new(m: &Model, ordinal: i32) -> Result<Device, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL, ..wgpu::InstanceDescriptor::new_without_display_handle() });
        let adapters: Vec<_> = block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN | wgpu::Backends::METAL))
            .into_iter()
            .filter(|a| a.get_info().device_type != wgpu::DeviceType::Cpu)
            .collect();
        let adapter = usize::try_from(ordinal).ok().and_then(|i| adapters.get(i)).ok_or_else(|| format!("no Vulkan or Metal GPU {ordinal} ({} found)", adapters.len()))?;
        let info = adapter.get_info();
        let name = format!("{} ({:?})", info.name, info.backend);
        let limits = adapter.limits();
        if (limits.max_storage_buffer_binding_size as usize) < ROWS * 256 * 4 || limits.max_compute_invocations_per_workgroup < 256 {
            return Err(format!("{name}: buffer or workgroup limits too small"));
        }
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor { required_limits: limits.clone(), ..Default::default() })).map_err(|e| format!("{name}: {e}"))?;
        // every index in the kernels stays inside its buffer (the CUDA kernels have no checks either); the bounds checks
        // wgpu adds by default cost several times the kernel time
        let module = unsafe {
            device.create_shader_module_trusted(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(WGSL.into()) }, wgpu::ShaderRuntimeChecks::unchecked())
        };
        let storage = |b: u32, ro: bool| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: ro }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(32) },
                    count: None,
                },
                storage(1, true),
                storage(2, true),
                storage(3, true),
                storage(4, false),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let pipes = KERNELS
            .iter()
            .map(|k| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(k),
                    layout: Some(&pl),
                    module: &module,
                    entry_point: Some(k),
                    // the kernels fill their workgroup arrays before reading them; wgpu's zero fill also crashes or hangs
                    // Mesa's Venus driver on Apple GPUs (Podman's libkrun VM)
                    compilation_options: wgpu::PipelineCompilationOptions { zero_initialize_workgroup_memory: false, ..Default::default() },
                    cache: None,
                })
            })
            .collect();

        // every weight tensor in one buffer, addressed by element offset
        let mut wv: Vec<f32> = Vec::new();
        let put = |wv: &mut Vec<f32>, v: &[f32]| -> u32 {
            let o = wv.len() as u32;
            wv.extend_from_slice(v);
            o
        };
        let conv = |wv: &mut Vec<f32>, c: &crate::cnn::Conv| Conv { k: c.k, cin: c.cin, cout: c.cout, w: put(wv, &c.w), b: put(wv, &c.b) };
        let bn = |wv: &mut Vec<f32>, b: &crate::cnn::Bn| Bn { sc: put(wv, &b.scale), of: put(wv, &b.offset) };
        let mut gru = Vec::with_capacity(2544);
        for v in [&m.gru1.w, &m.gru1.bi, &m.gru1.br, &m.gru1.u, &m.gru2.w, &m.gru2.bi, &m.gru2.br, &m.gru2.u] {
            gru.extend_from_slice(v);
        }
        assert_eq!(gru.len(), 2544);
        let gru = put(&mut wv, &gru);
        let ec = put(&mut wv, &m.emb_core);
        let er = put(&mut wv, &m.emb_res);
        let conv1 = (conv(&mut wv, &m.conv1.0), bn(&mut wv, &m.conv1.1));
        let conv2 = (conv(&mut wv, &m.conv2.0), bn(&mut wv, &m.conv2.1));
        let conv3 = (conv(&mut wv, &m.conv3.0), bn(&mut wv, &m.conv3.1));
        let conv4 = conv(&mut wv, &m.conv4);
        let mut blocks = Vec::new();
        for blk in &m.blocks {
            let mut seps = Vec::new();
            for (s, b) in &blk.seps {
                let sep = Sep { k: s.k, cin: s.cin, cout: s.cout, dw: put(&mut wv, &s.dw), pw: put(&mut wv, &s.pw), b: put(&mut wv, &s.b) };
                seps.push((sep, bn(&mut wv, b)));
            }
            blocks.push((seps, (conv(&mut wv, &blk.short.0), bn(&mut wv, &blk.short.1))));
        }
        let ones = put(&mut wv, &[1.0; 64]);
        let zeros = put(&mut wv, &[0.0; 64]);
        let dense_w = put(&mut wv, &m.dense_w);
        let dense_b = put(&mut wv, &m.dense_b);

        let buffer = |size: usize, usage: wgpu::BufferUsages| device.create_buffer(&wgpu::BufferDescriptor { label: None, size: size as u64, usage, mapped_at_creation: false });
        let st = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let weights = buffer(wv.len() * 4, st);
        queue.write_buffer(&weights, 0, bytes(&wv));
        let slot = (limits.min_uniform_buffer_offset_alignment as usize).max(32);
        let mut acts = vec![buffer(ROWS * 64 * 4, st)];
        acts.extend((0..5).map(|_| buffer(ROWS * 256 * 4, st)));
        acts.push(buffer(ROWS * 3 * 4, st | wgpu::BufferUsages::COPY_SRC));
        Ok(Device {
            name,
            params: buffer(SLOTS * slot, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST),
            slot,
            weights,
            inp: buffer(ROWS * (RAWDEPTH + 3) * 4, st),
            acts,
            staging: buffer(ROWS * 3 * 4, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
            device,
            queue,
            pipes,
            layout,
            groups: HashMap::new(),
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
            list: Vec::new(),
        })
    }

    /// A kernel over `n` items in 256-wide workgroups, as a 2D grid within the 65535-per-dimension limit.
    fn flat(&mut self, kernel: usize, src: usize, dst: usize, n: usize, p: [u32; 8]) {
        let g = n.div_ceil(256);
        let gx = g.min(65535);
        self.list.push(Dispatch { kernel, src, dst, groups: (gx as u32, g.div_ceil(gx) as u32), p });
    }

    /// Row-major y[GAP..rows-GAP] (+)= x[GAP+shift..] * w, x [rows, cin], w [cin, cout] at weight offset `w`.
    fn gemm(&mut self, x: usize, shift: isize, w: u32, y: usize, rows: usize, cin: usize, cout: usize, accumulate: bool) {
        let m = rows - 2 * GAP;
        let a = ((GAP as isize + shift) * cin as isize) as u32;
        let p = [a, w, (GAP * cout) as u32, m as u32, cout as u32, cin as u32, accumulate as u32, 0];
        self.list.push(Dispatch { kernel: GEMM, src: x, dst: y, groups: ((cout / 64) as u32, m.div_ceil(64) as u32), p });
    }

    fn conv(&mut self, c: (usize, usize, usize, u32), x: usize, y: usize, rows: usize) {
        let (k, cin, cout, w) = c;
        let pad = (k - 1) / 2;
        for j in 0..k {
            self.gemm(x, j as isize - pad as isize, w + (j * cin * cout) as u32, y, rows, cin, cout, j > 0);
        }
    }

    fn affine(&mut self, y: usize, b: u32, sc: u32, of: u32, rows: usize, c: usize, act: bool) {
        // src is unused; any buffer other than y
        let other = if y == OUT { X } else { OUT };
        self.flat(AFF, other, y, rows * c, [b, sc, of, rows as u32, c as u32, 0, act as u32, 0]);
    }

    /// Records the network over `rows` rows; result in acts[OUT] as [rows, 3]. Buffer roles follow gpu.rs forward.
    fn forward(&mut self, rows: usize) {
        let r = rows as u32;
        self.list.push(Dispatch { kernel: GRU, src: 1, dst: X, groups: (rows.div_ceil(128) as u32, 1), p: [0, self.gru, self.ec, r, 0, 0, 0, self.er] });
        let (mut y, mut a, mut b, t, s) = (1, 2, 3, 4, 5);
        let c1 = (self.conv1.0.k, self.conv1.0.cin, self.conv1.0.cout, self.conv1.0.w);
        let (b1, sc1, of1) = (self.conv1.0.b, self.conv1.1.sc, self.conv1.1.of);
        self.conv(c1, X, y, rows);
        self.affine(y, b1, sc1, of1, rows, 64, true);
        for bi in 0..self.blocks.len() {
            let mut cur = y;
            for i in 0..self.blocks[bi].0.len() {
                let (sp, bn) = &self.blocks[bi].0[i];
                let (k, cin, cout, dw, pw, bb, sc, of) = (sp.k, sp.cin, sp.cout, sp.dw, sp.pw, sp.b, bn.sc, bn.of);
                self.flat(DW, cur, t, rows * cin, [0, dw, 0, r, cin as u32, k as u32, 0, 0]);
                self.gemm(t, 0, pw, a, rows, cin, cout, false);
                self.affine(a, bb, sc, of, rows, cout, i < 5);
                cur = a;
                std::mem::swap(&mut a, &mut b);
            }
            let (short, sbn) = &self.blocks[bi].1;
            let (sh, sb, ssc, sof, sc_out) = ((short.k, short.cin, short.cout, short.w), short.b, sbn.sc, sbn.of, short.cout);
            self.conv(sh, y, s, rows);
            self.affine(s, sb, ssc, sof, rows, sc_out, false);
            self.flat(RESADD, s, cur, rows * sc_out, [0, 0, 0, r, sc_out as u32, 0, 0, 0]);
            if cur == b {
                b = y;
            } else {
                a = y;
            }
            y = cur;
        }
        let c2 = (self.conv2.0.k, self.conv2.0.cin, self.conv2.0.cout, self.conv2.0.w);
        let (b2, sc2, of2) = (self.conv2.0.b, self.conv2.1.sc, self.conv2.1.of);
        self.conv(c2, y, a, rows);
        self.affine(a, b2, sc2, of2, rows, 256, true);
        let c3 = (self.conv3.0.k, self.conv3.0.cin, self.conv3.0.cout, self.conv3.0.w);
        let (b3, sc3, of3) = (self.conv3.0.b, self.conv3.1.sc, self.conv3.1.of);
        self.conv(c3, a, b, rows);
        self.affine(b, b3, sc3, of3, rows, 128, true);
        let c4 = (self.conv4.k, self.conv4.cin, self.conv4.cout, self.conv4.w);
        let (b4, ones, zeros) = (self.conv4.b, self.ones, self.zeros);
        self.conv(c4, b, a, rows);
        self.affine(a, b4, ones, zeros, rows, 64, false);
        self.list.push(Dispatch { kernel: DENSE, src: a, dst: OUT, groups: (rows.div_ceil(128) as u32, 1), p: [0, self.dense_w, self.dense_b, r, 0, 0, 0, 0] });
    }

    fn group(&mut self, src: usize, dst: usize) {
        if self.groups.contains_key(&(src, dst)) {
            return;
        }
        let g = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.params, offset: 0, size: wgpu::BufferSize::new(32) }) },
                wgpu::BindGroupEntry { binding: 1, resource: self.weights.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.inp.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.acts[src].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.acts[dst].as_entire_binding() },
            ],
        });
        self.groups.insert((src, dst), g);
    }
}

impl Backend for Device {
    fn run(&mut self, rows: usize, sig: &[f32], core: &[i32], res: &[i32], valid: &[u8], out: &mut [f32]) -> Res {
        let valid: Vec<u32> = valid.iter().map(|&v| v as u32).collect();
        self.queue.write_buffer(&self.inp, 0, bytes(sig));
        self.queue.write_buffer(&self.inp, (ROWS * RAWDEPTH * 4) as u64, bytes(core));
        self.queue.write_buffer(&self.inp, (ROWS * (RAWDEPTH + 1) * 4) as u64, bytes(res));
        self.queue.write_buffer(&self.inp, (ROWS * (RAWDEPTH + 2) * 4) as u64, bytes(&valid));
        self.list.clear();
        self.forward(rows);
        let list = std::mem::take(&mut self.list);
        assert!(list.len() <= SLOTS);
        let mut params = vec![0u8; list.len() * self.slot];
        for (i, d) in list.iter().enumerate() {
            params[i * self.slot..i * self.slot + 32].copy_from_slice(bytes(&d.p));
            self.group(d.src, d.dst);
        }
        self.queue.write_buffer(&self.params, 0, &params);
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
            for (i, d) in list.iter().enumerate() {
                pass.set_pipeline(&self.pipes[d.kernel]);
                pass.set_bind_group(0, &self.groups[&(d.src, d.dst)], &[(i * self.slot) as u32]);
                pass.dispatch_workgroups(d.groups.0, d.groups.1, 1);
            }
        }
        let n = (rows * 12) as u64;
        enc.copy_buffer_to_buffer(&self.acts[OUT], 0, &self.staging, 0, n);
        self.queue.submit([enc.finish()]);
        self.list = list;
        let (tx, rx) = std::sync::mpsc::channel();
        self.staging.map_async(wgpu::MapMode::Read, 0..n, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| format!("{}: {e}", self.name))?;
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("{}: {e}", self.name))?;
        {
            let view = self.staging.get_mapped_range(0..n).map_err(|e| format!("{}: {e}", self.name))?;
            out.copy_from_slice(unsafe { std::slice::from_raw_parts(view.as_ptr() as *const f32, rows * 3) });
        }
        self.staging.unmap();
        Ok(())
    }
}
