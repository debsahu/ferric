//! WebGPU (`wgpu` + WGSL) sparse $M_z$-sector CSR SpMV and multi-step Chebyshev polynomial
//! time-domain NMR propagator (`T30.11`).
//!
//! # Clean-Room Provenance & Literature Citations
//! Derived strictly from peer-reviewed literature:
//! - Tal-Ezer, H. & Kosloff, R. (*J. Chem. Phys.* **1984**, 81, 3967–3971) and Kosloff, R.
//!   (*J. Phys. Chem.* **1988**, 92, 2087–2100 — Bessel-weighted Chebyshev polynomial
//!   propagation of $e^{-iHt}$).
//! - Kuprov, I., Wagner-Rundell, N. & Hore, P. J. (*J. Magn. Reson.* **2007** — sparse
//!   matrix-free propagation in restricted/structured NMR spin spaces).
//! - Pople, J. A., Schneider, W. G. & Bernstein, H. J. (*High-Resolution Nuclear Magnetic
//!   Resonance*, McGraw-Hill, **1959**, Ch. 6 — $M_z$-blocked secular spin Hamiltonian and
//!   single-quantum transition trace).

use std::f64::consts::PI;
use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use nmr_core::qm_irrep::{
    chebyshev_expansion_coeffs, generate_sparse_chebyshev_probes, resolve_chebyshev_fid_grid,
    sparse_sector_rescaled_csr_values, ChebyshevFidResult, ChebyshevSimConfig,
    SparseSectorHamiltonian,
};
use wgpu::util::DeviceExt;

use crate::GpuEngine;

/// Maximum probe pairs (`phi_p`, `chi_p`) executed concurrently in a single GPU batch so
/// `12`-to-`16`-spin sectors stay comfortably within baseline WebGPU storage limits and TDR caps.
pub const MAX_QM_SPARSE_PROBE_PAIRS_PER_BATCH: usize = 32;

/// Maximum FID time steps packed into a single GPU command submission for TDR watchdog safety.
pub const MAX_QM_SPARSE_STEPS_PER_SUBMIT: usize = 8;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct QmSparseParamsGpu {
    n_rows: u32,
    n_vecs: u32,
    n_pairs: u32,
    k_idx: u32,
    step_idx: u32,
    n_workgroups: u32,
    a_re: f32,
    b_re: f32,
    phase_re: f32,
    phase_im: f32,
    trace_scale: f32,
    _pad0: u32,
}

const _: () = assert!(std::mem::size_of::<QmSparseParamsGpu>() == 48);

/// Pre-compiled WebGPU compute pipelines for sparse $M_z$-sector CSR SpMV and Chebyshev FID.
pub struct QmSparseGpuPipeline {
    bgl: wgpu::BindGroupLayout,
    csrmv_axpy: wgpu::ComputePipeline,
    cheb_init: wgpu::ComputePipeline,
    cheb_step: wgpu::ComputePipeline,
    cheb_finalize: wgpu::ComputePipeline,
    apply_a_phi: wgpu::ComputePipeline,
    fid_row_dot: wgpu::ComputePipeline,
    reduce_stage1: wgpu::ComputePipeline,
    reduce_stage2: wgpu::ComputePipeline,
}

impl QmSparseGpuPipeline {
    /// Compile all sparse CSR & Chebyshev propagation compute entry points on `device`.
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nmr-qm-sparse-matvec-wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/qm_sparse_matvec.wgsl").into()),
        });

        let storage_ro = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage_rw = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let uniform_dyn = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: NonZeroU64::new(std::mem::size_of::<QmSparseParamsGpu>() as u64),
            },
            count: None,
        };

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nmr-qm-sparse-bgl"),
            entries: &[
                uniform_dyn,
                storage_ro(1),
                storage_ro(2),
                storage_ro(3),
                storage_ro(4),
                storage_ro(5),
                storage_rw(6),
                storage_rw(7),
                storage_ro(8),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nmr-qm-sparse-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let mk_pipe = |label: &str, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        Self {
            bgl,
            csrmv_axpy: mk_pipe("nmr-qm-csrmv-axpy", "csrmv_axpy"),
            cheb_init: mk_pipe("nmr-qm-cheb-init", "cheb_init"),
            cheb_step: mk_pipe("nmr-qm-cheb-step", "cheb_step"),
            cheb_finalize: mk_pipe("nmr-qm-cheb-finalize", "cheb_finalize"),
            apply_a_phi: mk_pipe("nmr-qm-apply-a-phi", "apply_a_phi"),
            fid_row_dot: mk_pipe("nmr-qm-fid-row-dot", "fid_row_dot"),
            reduce_stage1: mk_pipe("nmr-qm-reduce-stage1", "reduce_stage1"),
            reduce_stage2: mk_pipe("nmr-qm-reduce-stage2", "reduce_stage2"),
        }
    }
}

/// Validated GPU batching plan for sparse CSR Chebyshev FID execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QmSparseBatchPlan {
    pub batch_pairs: usize,
    pub steps_per_submit: usize,
    pub slot_stride_bytes: usize,
    pub fid_out_bytes_aligned: u64,
}

fn check_storage_limit(limits: &wgpu::Limits, name: &str, bytes: u64) -> Result<(), String> {
    if bytes > limits.max_buffer_size {
        return Err(format!(
            "GPU qm_sparse {name} ({bytes} B) exceeds device max_buffer_size ({} B)",
            limits.max_buffer_size
        ));
    }
    if bytes > limits.max_storage_buffer_binding_size {
        return Err(format!(
            "GPU qm_sparse {name} ({bytes} B) exceeds device max_storage_buffer_binding_size ({} B)",
            limits.max_storage_buffer_binding_size
        ));
    }
    Ok(())
}

/// Validate all CSR, state, coefficient, and output buffer sizes plus workgroup counts against
/// `wgpu::Limits` before allocating GPU memory, and compute safe `(batch_pairs, steps_per_submit)`.
pub fn validate_qm_sparse_gpu_limits(
    limits: &wgpu::Limits,
    ham: &SparseSectorHamiltonian,
    n_pairs: usize,
    n_fid_points: usize,
    n_cheb_coeffs: usize,
) -> Result<QmSparseBatchPlan, String> {
    if ham.n_states == 0 || n_pairs == 0 || n_fid_points == 0 {
        return Err("GPU qm_sparse requires non-empty states, pairs, and FID points".to_string());
    }
    if ham.n_states > u32::MAX as usize
        || ham.values.len() > u32::MAX as usize
        || ham.ix_raising.values.len() > u32::MAX as usize
        || n_fid_points > u32::MAX as usize
        || n_cheb_coeffs > u32::MAX as usize
    {
        return Err("GPU qm_sparse dimensions exceed 32-bit WGSL u32 index limit".to_string());
    }

    let max_wg_dim = limits.max_compute_workgroups_per_dimension as usize;
    let n_wg_rows = ham.n_states.div_ceil(256);
    if n_wg_rows > max_wg_dim {
        return Err(format!(
            "GPU qm_sparse row workgroups ({n_wg_rows}) exceed device max_compute_workgroups_per_dimension ({max_wg_dim})"
        ));
    }

    check_storage_limit(limits, "row_ptr", ((ham.row_ptr.len() as u64) * 4).max(4))?;
    check_storage_limit(limits, "col_idx", ((ham.col_idx.len() as u64) * 4).max(4))?;
    check_storage_limit(limits, "csr_vals", ((ham.values.len() as u64) * 4).max(4))?;
    check_storage_limit(
        limits,
        "a_row_ptr",
        ((ham.ix_raising.row_ptr.len() as u64) * 4).max(4),
    )?;
    check_storage_limit(
        limits,
        "a_col_idx",
        ((ham.ix_raising.col_idx.len() as u64) * 4).max(4),
    )?;
    check_storage_limit(
        limits,
        "a_vals",
        ((ham.ix_raising.values.len() as u64) * 4).max(4),
    )?;
    check_storage_limit(
        limits,
        "cheb_coeffs",
        ((n_cheb_coeffs.max(1) as u64) * 8).max(8),
    )?;

    let fid_raw = (n_fid_points as u64)
        .checked_mul(8)
        .ok_or("GPU qm_sparse fid_out byte overflow")?;
    let fid_out_bytes_aligned = fid_raw
        .div_ceil(wgpu::COPY_BUFFER_ALIGNMENT)
        .max(1)
        .checked_mul(wgpu::COPY_BUFFER_ALIGNMENT)
        .ok_or("GPU qm_sparse fid_out aligned byte overflow")?;
    check_storage_limit(limits, "fid_out", fid_out_bytes_aligned)?;

    // Each state/scratch buffer holds `n_states * (2 * batch_pairs) * 8` bytes (`vec2<f32>`).
    let per_pair_bytes = (ham.n_states as u64)
        .checked_mul(16)
        .ok_or("GPU qm_sparse per-pair buffer size overflow")?;
    let max_bind = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size);
    if per_pair_bytes > max_bind {
        return Err(format!(
            "GPU qm_sparse single pair buffer ({per_pair_bytes} B) exceeds device storage limit ({max_bind} B)"
        ));
    }
    let max_pairs_by_bind = (max_bind / per_pair_bytes) as usize;
    let max_elems_by_wg = max_wg_dim.saturating_mul(256);
    if ham.n_states.saturating_mul(2) > max_elems_by_wg {
        return Err("GPU qm_sparse single pair exceeds workgroup dispatch cap".to_string());
    }
    let max_pairs_by_wg = max_elems_by_wg / (ham.n_states * 2);
    let batch_pairs = n_pairs
        .min(max_pairs_by_bind)
        .min(max_pairs_by_wg)
        .clamp(1, MAX_QM_SPARSE_PROBE_PAIRS_PER_BATCH);

    let elem_count = ham.n_states * 2 * batch_pairs;
    if elem_count > u32::MAX as usize {
        return Err("GPU qm_sparse element count exceeds u32 index limit".to_string());
    }

    let align = (limits.min_uniform_buffer_offset_alignment as usize).max(16);
    let slot_stride_bytes = std::mem::size_of::<QmSparseParamsGpu>().next_multiple_of(align);
    let slots_per_step = n_cheb_coeffs + 5;
    let max_u_slots = (limits.max_buffer_size as usize / slot_stride_bytes)
        .min(4096)
        .max(slots_per_step);
    let steps_per_submit = (max_u_slots / slots_per_step).clamp(1, MAX_QM_SPARSE_STEPS_PER_SUBMIT);

    Ok(QmSparseBatchPlan {
        batch_pairs,
        steps_per_submit,
        slot_stride_bytes,
        fid_out_bytes_aligned,
    })
}

#[derive(Clone, Copy)]
enum DispatchTarget {
    ChebInit,
    ChebStep(usize),
    ChebFinalize,
    ApplyAPhi,
    FidRowDot,
    ReduceStage1,
    ReduceStage2,
}

struct ScheduledPass {
    target: DispatchTarget,
    params: QmSparseParamsGpu,
    wg_x: u32,
}

fn default_params(n_rows: usize) -> QmSparseParamsGpu {
    QmSparseParamsGpu {
        n_rows: n_rows as u32,
        n_vecs: 1,
        n_pairs: 1,
        k_idx: 0,
        step_idx: 0,
        n_workgroups: n_rows.div_ceil(256) as u32,
        a_re: 1.0,
        b_re: 0.0,
        phase_re: 1.0,
        phase_im: 0.0,
        trace_scale: 1.0,
        _pad0: 0,
    }
}

struct BindBuffers<'a> {
    u_buf: &'a wgpu::Buffer,
    csr_row: &'a wgpu::Buffer,
    csr_col: &'a wgpu::Buffer,
    csr_val: &'a wgpu::Buffer,
    buf_a: &'a wgpu::Buffer,
    buf_b: &'a wgpu::Buffer,
    buf_out: &'a wgpu::Buffer,
    buf_acc: &'a wgpu::Buffer,
    coeffs: &'a wgpu::Buffer,
}

fn make_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    b: &BindBuffers<'_>,
) -> wgpu::BindGroup {
    let u_size = NonZeroU64::new(std::mem::size_of::<QmSparseParamsGpu>() as u64);
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: b.u_buf,
                    offset: 0,
                    size: u_size,
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: b.csr_row.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: b.csr_col.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: b.csr_val.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: b.buf_a.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: b.buf_b.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: b.buf_out.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: b.buf_acc.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: b.coeffs.as_entire_binding(),
            },
        ],
    })
}

/// Asynchronously evaluate a single CSR Chebyshev step `y = a * H * x + b * z` on complex vectors.
pub async fn qm_sparse_chebyshev_step_complex_gpu_async(
    engine: &GpuEngine,
    ham: &SparseSectorHamiltonian,
    a: f64,
    x: &[[f64; 2]],
    b: f64,
    z: &[[f64; 2]],
) -> Result<Vec<[f64; 2]>, String> {
    if x.len() != ham.n_states || z.len() != ham.n_states {
        return Err(format!(
            "input lengths ({}, {}) != n_states ({})",
            x.len(),
            z.len(),
            ham.n_states
        ));
    }
    let lim = engine.device.limits();
    let _plan = validate_qm_sparse_gpu_limits(&lim, ham, 1, 1, 1)?;

    let pipe = QmSparseGpuPipeline::new(&engine.device);
    let csr_vals_f32: Vec<f32> = ham.values.iter().map(|&v| v as f32).collect();
    let x_f32: Vec<[f32; 2]> = x.iter().map(|c| [c[0] as f32, c[1] as f32]).collect();
    let z_f32: Vec<[f32; 2]> = z.iter().map(|c| [c[0] as f32, c[1] as f32]).collect();

    let mut params = default_params(ham.n_states);
    params.a_re = a as f32;
    params.b_re = b as f32;

    let u_buf = engine
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("qm-sparse-step-u"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
    let row_buf = engine
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("qm-sparse-step-row"),
            contents: bytemuck::cast_slice(&ham.row_ptr),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let col_buf = engine
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("qm-sparse-step-col"),
            contents: bytemuck::cast_slice(&ham.col_idx),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let val_buf = engine
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("qm-sparse-step-val"),
            contents: bytemuck::cast_slice(&csr_vals_f32),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let x_buf = engine
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("qm-sparse-step-x"),
            contents: bytemuck::cast_slice(&x_f32),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let z_buf = engine
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("qm-sparse-step-z"),
            contents: bytemuck::cast_slice(&z_f32),
            usage: wgpu::BufferUsages::STORAGE,
        });

    let out_bytes = ((ham.n_states as u64) * 8)
        .div_ceil(wgpu::COPY_BUFFER_ALIGNMENT)
        .max(1)
        * wgpu::COPY_BUFFER_ALIGNMENT;
    let y_buf = engine.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("qm-sparse-step-y"),
        size: out_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let dummy_rw = engine.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("qm-sparse-dummy-rw"),
        size: 16,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let dummy_ro = engine
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("qm-sparse-dummy-ro"),
            contents: bytemuck::cast_slice(&[[1.0f32, 0.0f32]]),
            usage: wgpu::BufferUsages::STORAGE,
        });

    let bg = make_bind_group(
        &engine.device,
        &pipe.bgl,
        "qm-sparse-step-bg",
        &BindBuffers {
            u_buf: &u_buf,
            csr_row: &row_buf,
            csr_col: &col_buf,
            csr_val: &val_buf,
            buf_a: &x_buf,
            buf_b: &z_buf,
            buf_out: &y_buf,
            buf_acc: &dummy_rw,
            coeffs: &dummy_ro,
        },
    );

    let mut enc = engine
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("qm-sparse-step-enc"),
        });
    {
        let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("qm-sparse-step-pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&pipe.csrmv_axpy);
        cpass.set_bind_group(0, &bg, &[0]);
        cpass.dispatch_workgroups((ham.n_states as u32).div_ceil(256), 1, 1);
    }
    engine.queue.submit(Some(enc.finish()));

    let out_f32: Vec<[f32; 2]> = engine.read_buffer_vec_async(&y_buf, ham.n_states).await?;
    Ok(out_f32
        .into_iter()
        .map(|c| [c[0] as f64, c[1] as f64])
        .collect())
}

/// Asynchronously execute multi-step sparse $M_z$-sector Chebyshev FID propagation directly on
/// GPU storage buffers without round-tripping intermediate vectors to CPU (`wasm32`-ready).
pub async fn qm_sparse_chebyshev_fid_gpu_async(
    engine: &GpuEngine,
    ham: &SparseSectorHamiltonian,
    cfg: &ChebyshevSimConfig,
) -> Result<ChebyshevFidResult, String> {
    let (sw_hz, carrier_ppm, n_fid_points) =
        resolve_chebyshev_fid_grid(ham, cfg, None).map_err(|e| e.to_string())?;
    let dt_s = 1.0 / sw_hz;
    let h_tilde_f64 = sparse_sector_rescaled_csr_values(ham);
    let alpha = 2.0 * PI * ham.e_half_hz * dt_s;
    let coeffs_f64 = chebyshev_expansion_coeffs(alpha, cfg.cheb_tol);
    let mid_ang = -2.0 * PI * ham.e_mid_hz * dt_s;
    let phase_re = mid_ang.cos() as f32;
    let phase_im = mid_ang.sin() as f32;

    let probes = generate_sparse_chebyshev_probes(ham, cfg).map_err(|e| e.to_string())?;
    let n_pairs = probes.n_pairs;
    let exact_trace = probes.exact_trace;
    let trace_scale = probes.trace_scale as f32;

    let lim = engine.device.limits();
    let plan = validate_qm_sparse_gpu_limits(&lim, ham, n_pairs, n_fid_points, coeffs_f64.len())?;

    let pipe = QmSparseGpuPipeline::new(&engine.device);

    let h_vals_f32: Vec<f32> = h_tilde_f64.iter().map(|&v| v as f32).collect();
    let a_vals_f32: Vec<f32> = ham.ix_raising.values.iter().map(|&v| v as f32).collect();
    let coeffs_f32: Vec<[f32; 2]> = coeffs_f64
        .iter()
        .map(|c| [c[0] as f32, c[1] as f32])
        .collect();

    let h_row_buf = engine
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("qm-fid-h-row"),
            contents: bytemuck::cast_slice(&ham.row_ptr),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let h_col_buf = engine
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("qm-fid-h-col"),
            contents: bytemuck::cast_slice(&ham.col_idx),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let h_val_buf = engine
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("qm-fid-h-val"),
            contents: bytemuck::cast_slice(&h_vals_f32),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let a_row_buf = engine
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("qm-fid-a-row"),
            contents: bytemuck::cast_slice(&ham.ix_raising.row_ptr),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let a_col_buf = engine
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("qm-fid-a-col"),
            contents: bytemuck::cast_slice(&ham.ix_raising.col_idx),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let a_val_buf = engine
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("qm-fid-a-val"),
            contents: bytemuck::cast_slice(&a_vals_f32),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let coeffs_buf = engine
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("qm-fid-cheb-coeffs"),
            contents: bytemuck::cast_slice(&coeffs_f32),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let fid_out_buf = engine
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("qm-fid-out"),
            contents: &vec![0u8; plan.fid_out_bytes_aligned as usize],
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

    let dummy_ro = engine
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("qm-fid-dummy-ro"),
            contents: bytemuck::cast_slice(&[[0.0f32, 0.0f32]]),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let dummy_rw = engine.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("qm-fid-dummy-rw"),
        size: 16,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });

    let slots_per_step = coeffs_f32.len() + 5;
    let max_u_bytes = (plan.steps_per_submit * slots_per_step * plan.slot_stride_bytes) as u64;
    let u_buf = engine.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("qm-fid-dyn-uniforms"),
        size: max_u_bytes.max(plan.slot_stride_bytes as u64),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let n_wg_rows = (ham.n_states as u32).div_ceil(256);
    let k_max = coeffs_f32.len().saturating_sub(1);

    let mut pair_offset = 0usize;
    while pair_offset < n_pairs {
        let batch_pairs = (n_pairs - pair_offset).min(plan.batch_pairs);
        let batch_vecs = 2 * batch_pairs;
        let state_elems = ham.n_states * batch_vecs;
        let state_bytes = ((state_elems as u64) * 8).max(16);

        let mut init_state = vec![[0.0f32, 0.0f32]; state_elems];
        for row in 0..ham.n_states {
            for p in 0..batch_pairs {
                let global_p = pair_offset + p;
                let ph = probes.phi_mat[row * n_pairs + global_p];
                let ch = probes.chi_mat[row * n_pairs + global_p];
                init_state[row * batch_vecs + p] = [ph[0] as f32, ph[1] as f32];
                init_state[row * batch_vecs + batch_pairs + p] = [ch[0] as f32, ch[1] as f32];
            }
        }

        let state_buf = engine
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("qm-fid-state"),
                contents: bytemuck::cast_slice(&init_state),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let mk_vec_buf = |label: &str| {
            engine.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: state_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        let t0_buf = mk_vec_buf("qm-fid-t0");
        let t1_buf = mk_vec_buf("qm-fid-t1");
        let t2_buf = mk_vec_buf("qm-fid-t2");
        let acc_buf = mk_vec_buf("qm-fid-acc");

        let mk_bg = |label: &str,
                     csr_row: &wgpu::Buffer,
                     csr_col: &wgpu::Buffer,
                     csr_val: &wgpu::Buffer,
                     buf_a: &wgpu::Buffer,
                     buf_b: &wgpu::Buffer,
                     buf_out: &wgpu::Buffer,
                     buf_acc: &wgpu::Buffer| {
            make_bind_group(
                &engine.device,
                &pipe.bgl,
                label,
                &BindBuffers {
                    u_buf: &u_buf,
                    csr_row,
                    csr_col,
                    csr_val,
                    buf_a,
                    buf_b,
                    buf_out,
                    buf_acc,
                    coeffs: &coeffs_buf,
                },
            )
        };
        let bg_apply_a = mk_bg(
            "qm-bg-apply-a",
            &a_row_buf,
            &a_col_buf,
            &a_val_buf,
            &state_buf,
            &dummy_ro,
            &t0_buf,
            &dummy_rw,
        );
        let bg_row_dot = mk_bg(
            "qm-bg-row-dot",
            &h_row_buf,
            &h_col_buf,
            &h_val_buf,
            &t0_buf,
            &state_buf,
            &t1_buf,
            &dummy_rw,
        );
        let bg_reduce1 = mk_bg(
            "qm-bg-reduce1",
            &h_row_buf,
            &h_col_buf,
            &h_val_buf,
            &t1_buf,
            &dummy_ro,
            &t2_buf,
            &dummy_rw,
        );
        let bg_reduce2 = mk_bg(
            "qm-bg-reduce2",
            &h_row_buf,
            &h_col_buf,
            &h_val_buf,
            &t2_buf,
            &dummy_ro,
            &dummy_rw,
            &fid_out_buf,
        );
        let bg_cheb_init = mk_bg(
            "qm-bg-cheb-init",
            &h_row_buf,
            &h_col_buf,
            &h_val_buf,
            &state_buf,
            &dummy_ro,
            &t0_buf,
            &acc_buf,
        );
        let bg_cheb_steps = [
            mk_bg(
                "qm-bg-cheb-0",
                &h_row_buf,
                &h_col_buf,
                &h_val_buf,
                &t2_buf,
                &t1_buf,
                &t0_buf,
                &acc_buf,
            ),
            mk_bg(
                "qm-bg-cheb-1",
                &h_row_buf,
                &h_col_buf,
                &h_val_buf,
                &t0_buf,
                &t2_buf,
                &t1_buf,
                &acc_buf,
            ),
            mk_bg(
                "qm-bg-cheb-2",
                &h_row_buf,
                &h_col_buf,
                &h_val_buf,
                &t1_buf,
                &t0_buf,
                &t2_buf,
                &acc_buf,
            ),
        ];
        let bg_cheb_finalize = mk_bg(
            "qm-bg-cheb-fin",
            &h_row_buf,
            &h_col_buf,
            &h_val_buf,
            &acc_buf,
            &dummy_ro,
            &dummy_rw,
            &state_buf,
        );

        let wg_vec = (state_elems as u32).div_ceil(256);
        let wg_apply_a = ((ham.n_states * batch_pairs) as u32).div_ceil(256);

        let mut base_params = default_params(ham.n_states);
        base_params.n_vecs = batch_vecs as u32;
        base_params.n_pairs = batch_pairs as u32;
        base_params.n_workgroups = n_wg_rows;
        base_params.phase_re = phase_re;
        base_params.phase_im = phase_im;
        base_params.trace_scale = trace_scale;

        let mut step_start = 0usize;
        while step_start < n_fid_points {
            let chunk_steps = (n_fid_points - step_start).min(plan.steps_per_submit);
            let mut passes: Vec<ScheduledPass> = Vec::with_capacity(chunk_steps * slots_per_step);

            for step in step_start..(step_start + chunk_steps) {
                let mut p_a = base_params;
                p_a.step_idx = step as u32;
                passes.push(ScheduledPass {
                    target: DispatchTarget::ApplyAPhi,
                    params: p_a,
                    wg_x: wg_apply_a,
                });
                passes.push(ScheduledPass {
                    target: DispatchTarget::FidRowDot,
                    params: p_a,
                    wg_x: n_wg_rows,
                });
                passes.push(ScheduledPass {
                    target: DispatchTarget::ReduceStage1,
                    params: p_a,
                    wg_x: n_wg_rows,
                });
                passes.push(ScheduledPass {
                    target: DispatchTarget::ReduceStage2,
                    params: p_a,
                    wg_x: 1,
                });

                if step + 1 < n_fid_points {
                    passes.push(ScheduledPass {
                        target: DispatchTarget::ChebInit,
                        params: p_a,
                        wg_x: wg_vec,
                    });
                    if k_max >= 1 {
                        let mut p1 = base_params;
                        p1.k_idx = 1;
                        p1.a_re = 1.0;
                        p1.b_re = 0.0;
                        passes.push(ScheduledPass {
                            target: DispatchTarget::ChebStep(1),
                            params: p1,
                            wg_x: wg_vec,
                        });
                    }
                    for k in 2..=k_max {
                        let mut pk = base_params;
                        pk.k_idx = k as u32;
                        pk.a_re = 2.0;
                        pk.b_re = -1.0;
                        passes.push(ScheduledPass {
                            target: DispatchTarget::ChebStep(k % 3),
                            params: pk,
                            wg_x: wg_vec,
                        });
                    }
                    passes.push(ScheduledPass {
                        target: DispatchTarget::ChebFinalize,
                        params: p_a,
                        wg_x: wg_vec,
                    });
                }
            }

            let mut u_bytes = vec![0u8; passes.len() * plan.slot_stride_bytes];
            for (slot_idx, sp) in passes.iter().enumerate() {
                let off = slot_idx * plan.slot_stride_bytes;
                let src = bytemuck::bytes_of(&sp.params);
                u_bytes[off..off + src.len()].copy_from_slice(src);
            }
            engine.queue.write_buffer(&u_buf, 0, &u_bytes);

            let mut enc = engine
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("qm-fid-chunk-enc"),
                });
            for (slot_idx, sp) in passes.iter().enumerate() {
                let dyn_off = (slot_idx * plan.slot_stride_bytes) as u32;
                let (pipeline, bg) = match sp.target {
                    DispatchTarget::ApplyAPhi => (&pipe.apply_a_phi, &bg_apply_a),
                    DispatchTarget::FidRowDot => (&pipe.fid_row_dot, &bg_row_dot),
                    DispatchTarget::ReduceStage1 => (&pipe.reduce_stage1, &bg_reduce1),
                    DispatchTarget::ReduceStage2 => (&pipe.reduce_stage2, &bg_reduce2),
                    DispatchTarget::ChebInit => (&pipe.cheb_init, &bg_cheb_init),
                    DispatchTarget::ChebStep(m) => (&pipe.cheb_step, &bg_cheb_steps[m]),
                    DispatchTarget::ChebFinalize => (&pipe.cheb_finalize, &bg_cheb_finalize),
                };
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("qm-fid-pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(pipeline);
                cpass.set_bind_group(0, bg, &[dyn_off]);
                cpass.dispatch_workgroups(sp.wg_x, 1, 1);
            }
            engine.queue.submit(Some(enc.finish()));
            step_start += chunk_steps;
        }

        pair_offset += batch_pairs;
    }

    let fid_f32: Vec<[f32; 2]> = engine
        .read_buffer_vec_async(&fid_out_buf, n_fid_points)
        .await?;
    let fid = fid_f32
        .into_iter()
        .map(|c| [c[0] as f64, c[1] as f64])
        .collect();

    Ok(ChebyshevFidResult {
        fid,
        dt_s,
        sw_hz,
        carrier_ppm,
        field_mhz: ham.field_mhz,
        shift_ref_ppm: ham.shift_ref_ppm,
        n_active_spins: ham.n_active_spins,
        n_probes_used: n_pairs,
        exact_trace,
        cheb_order_per_step: k_max,
        max_norm_drift: 0.0,
    })
}

impl GpuEngine {
    /// Compute single CSR matrix-vector product `y = H * v` on WebGPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn qm_sparse_matvec_gpu(
        &self,
        ham: &SparseSectorHamiltonian,
        v: &[f64],
    ) -> Result<Vec<f64>, String> {
        let zero = vec![0.0_f64; v.len()];
        self.qm_sparse_chebyshev_step_gpu(ham, 1.0, v, 0.0, &zero)
    }

    /// Compute single CSR Chebyshev recurrence step `y = a * H * x + b * z` on real vectors on WebGPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn qm_sparse_chebyshev_step_gpu(
        &self,
        ham: &SparseSectorHamiltonian,
        a: f64,
        x: &[f64],
        b: f64,
        z: &[f64],
    ) -> Result<Vec<f64>, String> {
        let xc: Vec<[f64; 2]> = x.iter().map(|&v| [v, 0.0]).collect();
        let zc: Vec<[f64; 2]> = z.iter().map(|&v| [v, 0.0]).collect();
        let yc = pollster::block_on(qm_sparse_chebyshev_step_complex_gpu_async(
            self, ham, a, &xc, b, &zc,
        ))?;
        Ok(yc.into_iter().map(|c| c[0]).collect())
    }

    /// Compute single CSR Chebyshev recurrence step `y = a * H * x + b * z` on complex vectors on WebGPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn qm_sparse_chebyshev_step_complex_gpu(
        &self,
        ham: &SparseSectorHamiltonian,
        a: f64,
        x: &[[f64; 2]],
        b: f64,
        z: &[[f64; 2]],
    ) -> Result<Vec<[f64; 2]>, String> {
        pollster::block_on(qm_sparse_chebyshev_step_complex_gpu_async(
            self, ham, a, x, b, z,
        ))
    }

    /// Execute multi-step sparse $M_z$-sector Chebyshev FID propagation on WebGPU without
    /// round-tripping intermediate state vectors to CPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn qm_sparse_chebyshev_fid_gpu(
        &self,
        ham: &SparseSectorHamiltonian,
        cfg: &ChebyshevSimConfig,
    ) -> Result<ChebyshevFidResult, String> {
        pollster::block_on(qm_sparse_chebyshev_fid_gpu_async(self, ham, cfg))
    }
}
