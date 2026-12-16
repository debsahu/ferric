// WebGPU (`wgpu` + WGSL) sparse Mz-sector CSR SpMV and Chebyshev polynomial time-domain
// propagator for large strongly coupled NMR spin systems (`T30.11`).
//
// Provenance: Clean-room WGSL compute implementation derived strictly from peer-reviewed literature:
// - Tal-Ezer, H. & Kosloff, R. (J. Chem. Phys. 1984, 81, 3967-3971) and Kosloff, R.
//   (J. Phys. Chem. 1988, 92, 2087-2100) (Chebyshev polynomial propagation of e^{-iHt}).
// - Kuprov, I., Wagner-Rundell, N. & Hore, P. J. (J. Magn. Reson. 2007) (sparse spin-space propagation).
// - Pople, J. A., Schneider, W. G. & Bernstein, H. J. (High-Resolution Nuclear Magnetic Resonance,
//   McGraw-Hill, 1959, Ch. 6) (Mz-blocked secular Hamiltonian and single-quantum raising trace).

struct QmSparseParams {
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

@group(0) @binding(0) var<uniform> params: QmSparseParams;
@group(0) @binding(1) var<storage, read> row_ptr: array<u32>;
@group(0) @binding(2) var<storage, read> col_idx: array<u32>;
@group(0) @binding(3) var<storage, read> csr_vals: array<f32>;
@group(0) @binding(4) var<storage, read> buf_a: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> buf_b: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> buf_out: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read_write> buf_acc: array<vec2<f32>>;
@group(0) @binding(8) var<storage, read> cheb_coeffs: array<vec2<f32>>;

var<workgroup> wg_sum: array<vec2<f32>, 256>;

fn cmul_f32(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// Single CSR matrix-vector step: buf_out = a_re * (H * buf_a) + b_re * buf_b.
@compute @workgroup_size(256)
fn csrmv_axpy(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.n_rows * params.n_vecs;
    if (idx >= total) {
        return;
    }
    let row = idx / params.n_vecs;
    let v_idx = idx - row * params.n_vecs;
    let start = row_ptr[row];
    let end = row_ptr[row + 1u];
    var sum = vec2<f32>(0.0, 0.0);
    for (var p: u32 = start; p < end; p = p + 1u) {
        let c = col_idx[p];
        let val = csr_vals[p];
        sum += val * buf_a[c * params.n_vecs + v_idx];
    }
    var out_val = params.a_re * sum;
    if (params.b_re != 0.0) {
        out_val += params.b_re * buf_b[idx];
    }
    buf_out[idx] = out_val;
}

// Initialize Chebyshev step: t0 (buf_out) = state (buf_a), acc (buf_acc) = c_0 * state.
@compute @workgroup_size(256)
fn cheb_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.n_rows * params.n_vecs;
    if (idx >= total) {
        return;
    }
    let s = buf_a[idx];
    let c0 = cheb_coeffs[0u];
    buf_out[idx] = s;
    buf_acc[idx] = cmul_f32(c0, s);
}

// Chebyshev recurrence + accumulation:
// t_next (buf_out) = a_re * (H_tilde * t_curr (buf_a)) + b_re * t_prev (buf_b);
// acc (buf_acc) += cheb_coeffs[k_idx] * t_next.
@compute @workgroup_size(256)
fn cheb_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.n_rows * params.n_vecs;
    if (idx >= total) {
        return;
    }
    let row = idx / params.n_vecs;
    let v_idx = idx - row * params.n_vecs;
    let start = row_ptr[row];
    let end = row_ptr[row + 1u];
    var sum = vec2<f32>(0.0, 0.0);
    for (var p: u32 = start; p < end; p = p + 1u) {
        let c = col_idx[p];
        let val = csr_vals[p];
        sum += val * buf_a[c * params.n_vecs + v_idx];
    }
    var t_next = params.a_re * sum;
    if (params.b_re != 0.0) {
        t_next += params.b_re * buf_b[idx];
    }
    buf_out[idx] = t_next;
    let ck = cheb_coeffs[params.k_idx];
    buf_acc[idx] += cmul_f32(ck, t_next);
}

// Apply e_mid scalar phase rotation: state (buf_acc) = phase * acc (buf_a).
@compute @workgroup_size(256)
fn cheb_finalize(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.n_rows * params.n_vecs;
    if (idx >= total) {
        return;
    }
    let a = buf_a[idx];
    let phase = vec2<f32>(params.phase_re, params.phase_im);
    buf_acc[idx] = cmul_f32(phase, a);
}

// Apply raising operator A = I_+^{act} to phi slice [0..n_pairs] of state (buf_a) into buf_out.
@compute @workgroup_size(256)
fn apply_a_phi(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.n_rows * params.n_pairs;
    if (idx >= total) {
        return;
    }
    let row = idx / params.n_pairs;
    let p_idx = idx - row * params.n_pairs;
    let start = row_ptr[row];
    let end = row_ptr[row + 1u];
    var sum = vec2<f32>(0.0, 0.0);
    for (var k: u32 = start; k < end; k = k + 1u) {
        let c = col_idx[k];
        let val = csr_vals[k];
        sum += val * buf_a[c * params.n_vecs + p_idx];
    }
    buf_out[idx] = sum;
}

// Accumulate per-row inner product: sum_{p=0..n_pairs-1} conj(eta[row, p]) * chi[row, p].
@compute @workgroup_size(256)
fn fid_row_dot(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= params.n_rows) {
        return;
    }
    let eta_base = row * params.n_pairs;
    let chi_base = row * params.n_vecs + params.n_pairs;
    var dot = vec2<f32>(0.0, 0.0);
    for (var p: u32 = 0u; p < params.n_pairs; p = p + 1u) {
        let e = buf_a[eta_base + p];
        let c = buf_b[chi_base + p];
        dot.x += e.x * c.x + e.y * c.y;
        dot.y += e.x * c.y - e.y * c.x;
    }
    buf_out[row] = dot;
}

// Workgroup tree reduction stage 1: reduces buf_a[0..n_rows] into buf_out[wid.x].
@compute @workgroup_size(256)
fn reduce_stage1(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let local_i = lid.x;
    var acc = vec2<f32>(0.0, 0.0);
    if (gid.x < params.n_rows) {
        acc = buf_a[gid.x];
    }
    wg_sum[local_i] = acc;
    workgroupBarrier();

    var stride: u32 = 128u;
    while (stride > 0u) {
        if (local_i < stride) {
            wg_sum[local_i] += wg_sum[local_i + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (local_i == 0u) {
        buf_out[wid.x] = wg_sum[0u];
    }
}

// Single-workgroup tree reduction stage 2: adds trace_scale * sum(buf_a[0..n_workgroups]) into buf_acc[step_idx].
@compute @workgroup_size(256)
fn reduce_stage2(@builtin(local_invocation_id) lid: vec3<u32>) {
    let local_i = lid.x;
    var acc = vec2<f32>(0.0, 0.0);
    var idx: u32 = local_i;
    while (idx < params.n_workgroups) {
        acc += buf_a[idx];
        idx += 256u;
    }
    wg_sum[local_i] = acc;
    workgroupBarrier();

    var stride: u32 = 128u;
    while (stride > 0u) {
        if (local_i < stride) {
            wg_sum[local_i] += wg_sum[local_i + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (local_i == 0u) {
        buf_acc[params.step_idx] += wg_sum[0u] * params.trace_scale;
    }
}
