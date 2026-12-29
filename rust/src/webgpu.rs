//! The detect CNN on non-NVIDIA GPUs through wgpu (Vulkan on AMD/Intel, Metal on Apple Silicon).
//! Uses folded-BN weights, cooperative gru_embed, shared-memory dwconv, and halo-reusing conv.

use crate::cnn::{Model, RAWDEPTH};
use crate::gpu::{Backend, Res, ROWS};
use std::collections::HashMap;

const WGSL: &str = include_str!("kernels.wgsl");
const _: () = assert!(ROWS == 65536);
const KERNELS: [&str; 4] = ["gru_embed", "dwconv", "dense_softmax", "conv"];
const GRU: usize = 0;
const DW: usize = 1;
const DENSE: usize = 2;
const CONV: usize = 3;
const SLOTS: usize = 256;
const X: usize = 0;
const OUT: usize = 5;

#[derive(Clone, Copy)]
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
    conv1: Conv,
    blocks: Vec<(Vec<Sep>, Conv)>,
    conv2: Conv,
    conv3: Conv,
    conv4: Conv,
    dense_w: u32,
    dense_b: u32,
    list: Vec<Dispatch>,
    valid_u32: Vec<u32>,
    params_buf: Vec<u8>,
}

fn bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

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
    pub fn new(m: &Model, ordinal: i32) -> Result<Device, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapters: Vec<_> = block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN | wgpu::Backends::METAL))
            .into_iter()
            .filter(|a| a.get_info().device_type != wgpu::DeviceType::Cpu)
            .collect();
        let adapter = usize::try_from(ordinal)
            .ok()
            .and_then(|i| adapters.get(i))
            .ok_or_else(|| format!("no Vulkan or Metal GPU {ordinal} ({} found)", adapters.len()))?;
        let info = adapter.get_info();
        let name = format!("{} ({:?})", info.name, info.backend);
        let limits = adapter.limits();
        if (limits.max_storage_buffer_binding_size as usize) < ROWS * 256 * 4 || limits.max_compute_invocations_per_workgroup < 256 {
            return Err(format!("{name}: buffer or workgroup limits too small"));
        }
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: limits.clone(),
            ..Default::default()
        }))
        .map_err(|e| format!("{name}: {e}"))?;
        let module = unsafe {
            device.create_shader_module_trusted(
                wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(WGSL.into()) },
                wgpu::ShaderRuntimeChecks::unchecked(),
            )
        };
        let storage = |b: u32, ro: bool| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: ro },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(32),
                    },
                    count: None,
                },
                storage(1, true),
                storage(2, true),
                storage(3, true),
                storage(4, false),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipes = KERNELS
            .iter()
            .map(|k| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(k),
                    layout: Some(&pl),
                    module: &module,
                    entry_point: Some(k),
                    compilation_options: wgpu::PipelineCompilationOptions { zero_initialize_workgroup_memory: false, ..Default::default() },
                    cache: None,
                })
            })
            .collect();

        let mut wv: Vec<f32> = Vec::new();
        let put = |wv: &mut Vec<f32>, v: &[f32]| -> u32 {
            let o = wv.len() as u32;
            wv.extend_from_slice(v);
            o
        };
        let conv = |wv: &mut Vec<f32>, c: &crate::cnn::Conv| Conv {
            k: c.k,
            cin: c.cin,
            cout: c.cout,
            w: put(wv, &c.w),
            b: put(wv, &c.b),
        };
        let mut gru = Vec::with_capacity(2544);
        for v in [&m.gru1.w, &m.gru1.bi, &m.gru1.br, &m.gru1.u, &m.gru2.w, &m.gru2.bi, &m.gru2.br, &m.gru2.u] {
            gru.extend_from_slice(v);
        }
        assert_eq!(gru.len(), 2544);
        let gru = put(&mut wv, &gru);
        let ec = put(&mut wv, &m.emb_core);
        let er = put(&mut wv, &m.emb_res);
        let conv1 = conv(&mut wv, &m.conv1);
        let conv2 = conv(&mut wv, &m.conv2);
        let conv3 = conv(&mut wv, &m.conv3);
        let conv4 = conv(&mut wv, &m.conv4);
        let mut blocks = Vec::new();
        for blk in &m.blocks {
            let mut seps = Vec::new();
            for s in &blk.seps {
                seps.push(Sep {
                    k: s.k,
                    cin: s.cin,
                    cout: s.cout,
                    dw: put(&mut wv, &s.dw),
                    pw: put(&mut wv, &s.pw),
                    b: put(&mut wv, &s.b),
                });
            }
            blocks.push((seps, conv(&mut wv, &blk.short)));
        }
        let dense_w = put(&mut wv, &m.dense_w);
        let dense_b = put(&mut wv, &m.dense_b);

        let buffer = |size: usize, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor { label: None, size: size as u64, usage, mapped_at_creation: false })
        };
        let st = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let weights = buffer(wv.len() * 4, st);
        queue.write_buffer(&weights, 0, bytes(&wv));
        let slot = (limits.min_uniform_buffer_offset_alignment as usize).max(32);
        let mut acts = vec![buffer(ROWS * 64 * 4, st)];
        acts.extend((0..4).map(|_| buffer(ROWS * 256 * 4, st)));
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
            dense_w,
            dense_b,
            list: Vec::new(),
            valid_u32: Vec::with_capacity(ROWS),
            params_buf: Vec::new(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(&mut self, x: usize, w: u32, k: usize, cin: usize, cout: usize, b: u32, act: bool, res: bool, y: usize, rows: usize) {
        let f = k as u32 | (act as u32) << 8 | (res as u32) << 9;
        let p = [b, w, 0, rows as u32, cout as u32, cin as u32, f, 0];
        self.list.push(Dispatch { kernel: CONV, src: x, dst: y, groups: ((cout / 64) as u32, rows.div_ceil(64) as u32), p });
    }

    fn full(&mut self, c: &Conv, act: bool, res: bool, x: usize, y: usize, rows: usize) {
        self.conv(x, c.w, c.k, c.cin, c.cout, c.b, act, res, y, rows);
    }

    fn forward(&mut self, rows: usize) {
        let r = rows as u32;
        self.list.push(Dispatch {
            kernel: GRU,
            src: 1,
            dst: X,
            groups: (rows.div_ceil(16) as u32, 1),
            p: [0, self.gru, self.ec, r, 0, 0, 0, self.er],
        });
        let (mut y, mut a, mut b, t) = (1, 2, 3, 4);
        let c1 = self.conv1;
        self.full(&c1, true, false, X, y, rows);
        for bi in 0..self.blocks.len() {
            let mut cur = y;
            for i in 0..self.blocks[bi].0.len() {
                let sp = &self.blocks[bi].0[i];
                let (k, cin, cout, dw, pw, bb) = (sp.k, sp.cin, sp.cout, sp.dw, sp.pw, sp.b);
                self.list.push(Dispatch {
                    kernel: DW,
                    src: cur,
                    dst: t,
                    groups: ((cin / 64) as u32, rows.div_ceil(64) as u32),
                    p: [0, dw, 0, r, cin as u32, k as u32, 0, 0],
                });
                self.conv(t, pw, 1, cin, cout, bb, i < 5, false, a, rows);
                cur = a;
                std::mem::swap(&mut a, &mut b);
            }
            let short = self.blocks[bi].1;
            self.full(&short, false, true, y, cur, rows);
            if cur == b {
                b = y;
            } else {
                a = y;
            }
            y = cur;
        }
        let c2 = self.conv2;
        self.full(&c2, true, false, y, a, rows);
        let c3 = self.conv3;
        self.full(&c3, true, false, a, b, rows);
        let c4 = self.conv4;
        self.full(&c4, false, false, b, a, rows);
        self.list.push(Dispatch {
            kernel: DENSE,
            src: a,
            dst: OUT,
            groups: (rows.div_ceil(128) as u32, 1),
            p: [0, self.dense_w, self.dense_b, r, 0, 0, 0, 0],
        });
    }

    fn group(&mut self, src: usize, dst: usize) {
        if self.groups.contains_key(&(src, dst)) {
            return;
        }
        let g = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.params,
                        offset: 0,
                        size: wgpu::BufferSize::new(32),
                    }),
                },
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
        self.valid_u32.clear();
        self.valid_u32.extend(valid.iter().map(|&v| v as u32));
        self.queue.write_buffer(&self.inp, 0, bytes(sig));
        self.queue.write_buffer(&self.inp, (ROWS * RAWDEPTH * 4) as u64, bytes(core));
        self.queue.write_buffer(&self.inp, (ROWS * (RAWDEPTH + 1) * 4) as u64, bytes(res));
        self.queue.write_buffer(&self.inp, (ROWS * (RAWDEPTH + 2) * 4) as u64, bytes(&self.valid_u32));
        self.list.clear();
        self.forward(rows);
        let list = std::mem::take(&mut self.list);
        assert!(list.len() <= SLOTS);
        self.params_buf.clear();
        self.params_buf.resize(list.len() * self.slot, 0u8);
        for (i, d) in list.iter().enumerate() {
            self.params_buf[i * self.slot..i * self.slot + 32].copy_from_slice(bytes(&d.p));
            self.group(d.src, d.dst);
        }
        self.queue.write_buffer(&self.params, 0, &self.params_buf);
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
            if (view.as_ptr() as usize) % std::mem::align_of::<f32>() == 0 {
                out.copy_from_slice(unsafe { std::slice::from_raw_parts(view.as_ptr() as *const f32, rows * 3) });
            } else {
                for (dst, chunk) in out.iter_mut().zip(view.chunks_exact(4)) {
                    *dst = f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }
            }
        }
        self.staging.unmap();
        Ok(())
    }
}
