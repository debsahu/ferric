//! WebGPU (`wgpu` + WGSL) parity and performance tests for `nmr_gpu::qm_sparse_gpu` (`T30.11`).
//!
//! Gracefully returns if no WebGPU adapter is available in headless CI environments.
//! Verifies:
//! - `qm_sparse_matvec_gpu` and Chebyshev `y = a*H*x + b*z` step parity (`< 1e-5`) vs CPU.
//! - Multi-step `qm_sparse_chebyshev_fid_gpu` FID & spectrum parity (`R² >= 0.9999`, rel err
//!   `< 1e-4`) vs CPU `simulate_sparse_chebyshev_fid` on strongly coupled 4-spin & 6-spin systems.
//! - 12-spin irreducible strongly coupled network GPU vs CPU parity + `--release` timing ms.
//! - Storage-limit & probe-batching guards (`validate_qm_sparse_gpu_limits`).

use std::time::Instant;

use nmr_core::qm_irrep::{
    build_sparse_sector_hamiltonian, evaluate_chebyshev_fid_spectrum,
    evaluate_exact_mz_block_spectrum, simulate_sparse_chebyshev_fid, sparse_sector_matvec,
    ChebyshevSimConfig, DEFAULT_STOCHASTIC_PROBES,
};
use nmr_core::qm_multiplet::{QmCoupling, QmLineshapeConfig, QmSpin, QmSpinSystem};
use nmr_gpu::qm_sparse_gpu::validate_qm_sparse_gpu_limits;
use nmr_gpu::GpuEngine;

fn compute_r2(y_true: &[f64], y_pred: &[f64]) -> f64 {
    assert_eq!(y_true.len(), y_pred.len());
    let mean = y_true.iter().sum::<f64>() / (y_true.len() as f64);
    let sst: f64 = y_true.iter().map(|&y| (y - mean) * (y - mean)).sum();
    let sse: f64 = y_true
        .iter()
        .zip(y_pred.iter())
        .map(|(&a, &b)| (a - b) * (a - b))
        .sum();
    if sst <= 1e-30 {
        1.0
    } else {
        1.0 - sse / sst
    }
}

fn spectral_rel_l2(y_true: &[f64], y_pred: &[f64]) -> f64 {
    assert_eq!(y_true.len(), y_pred.len());
    let num: f64 = y_true
        .iter()
        .zip(y_pred.iter())
        .map(|(&a, &b)| (a - b) * (a - b))
        .sum();
    let den: f64 = y_true.iter().map(|&a| a * a).sum();
    if den <= 1e-30 {
        0.0
    } else {
        (num / den).sqrt()
    }
}

fn find_prominent_peaks(grid: &[f64], spec: &[f64], min_rel_height: f64) -> Vec<(f64, f64)> {
    let max_val = spec.iter().copied().fold(0.0_f64, f64::max);
    let thresh = max_val * min_rel_height;
    let mut peaks = Vec::new();
    for i in 1..spec.len().saturating_sub(1) {
        let y0 = spec[i - 1];
        let y1 = spec[i];
        let y2 = spec[i + 1];
        if y1 >= y0 && y1 > y2 && y1 >= thresh {
            let denom = y0 - 2.0 * y1 + y2;
            let delta = if denom.abs() > 1e-18 {
                (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5)
            } else {
                0.0
            };
            let step = grid[i + 1] - grid[i];
            let ppm = grid[i] + delta * step;
            let height = y1 - 0.25 * (y0 - y2) * delta;
            peaks.push((ppm, height));
        }
    }
    peaks
}

fn compare_peak_positions_and_intensities(
    grid: &[f64],
    exact_spec: &[f64],
    test_spec: &[f64],
    field_mhz: f64,
    min_rel_height: f64,
    match_window_ppm: f64,
) -> (usize, f64, f64) {
    let exact_peaks = find_prominent_peaks(grid, exact_spec, min_rel_height);
    let test_peaks = find_prominent_peaks(grid, test_spec, min_rel_height * 0.5);
    assert!(
        !exact_peaks.is_empty(),
        "reference spectrum yielded 0 prominent peaks"
    );
    let max_exact_h = exact_peaks.iter().map(|p| p.1).fold(0.0_f64, f64::max);
    let mut max_pos_err_hz = 0.0_f64;
    let mut max_rel_int_err = 0.0_f64;

    for &(ep, eh) in &exact_peaks {
        let best = test_peaks
            .iter()
            .filter(|&&(tp, _)| (tp - ep).abs() <= match_window_ppm)
            .min_by(|a, b| (a.0 - ep).abs().total_cmp(&(b.0 - ep).abs()));
        let &(tp, th) = best
            .unwrap_or_else(|| panic!("missing matched peak near {ep:.4} ppm (height {eh:.4})"));
        max_pos_err_hz = max_pos_err_hz.max((tp - ep).abs() * field_mhz);
        max_rel_int_err = max_rel_int_err.max((th - eh).abs() / max_exact_h);
    }
    (exact_peaks.len(), max_pos_err_hz, max_rel_int_err)
}

fn build_6spin_system() -> QmSpinSystem {
    QmSpinSystem {
        spins: vec![
            QmSpin::new("H1", 3.92),
            QmSpin::new("H2", 3.87),
            QmSpin::new("H3", 3.81),
            QmSpin::new("H4", 3.74),
            QmSpin::new("H5", 3.68),
            QmSpin::new("H6", 3.60),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, -12.1),
            QmCoupling::new(0, 2, 6.8),
            QmCoupling::new(1, 2, 4.9),
            QmCoupling::new(2, 3, 8.7),
            QmCoupling::new(3, 4, -13.0),
            QmCoupling::new(3, 5, 6.4),
            QmCoupling::new(4, 5, 7.2),
        ],
        field_mhz: 400.0,
    }
}

fn build_12spin_irreducible_system() -> QmSpinSystem {
    let shifts = [
        1.42, 1.56, 1.71, 1.88, 2.04, 2.19, 2.37, 2.54, 2.72, 2.89, 3.08, 3.26,
    ];
    let spins: Vec<QmSpin> = shifts
        .iter()
        .enumerate()
        .map(|(i, &s)| QmSpin::new(format!("H{}", i + 1), s))
        .collect();
    let couplings = vec![
        QmCoupling::new(0, 1, -12.8),
        QmCoupling::new(0, 2, 6.9),
        QmCoupling::new(1, 2, 7.5),
        QmCoupling::new(1, 3, 3.4),
        QmCoupling::new(2, 4, 8.2),
        QmCoupling::new(3, 4, -13.1),
        QmCoupling::new(3, 5, 6.1),
        QmCoupling::new(4, 5, 7.8),
        QmCoupling::new(5, 6, 9.2),
        QmCoupling::new(5, 7, 2.7),
        QmCoupling::new(6, 7, -11.9),
        QmCoupling::new(6, 8, 6.4),
        QmCoupling::new(7, 8, 7.1),
        QmCoupling::new(8, 9, 8.4),
        QmCoupling::new(8, 10, 3.1),
        QmCoupling::new(9, 10, -12.5),
        QmCoupling::new(9, 11, 5.8),
        QmCoupling::new(10, 11, 7.3),
    ];
    QmSpinSystem {
        spins,
        couplings,
        field_mhz: 400.0,
    }
}

#[test]
fn test_qm_sparse_gpu_limit_and_batch_guards() {
    let sys12 = build_12spin_irreducible_system();
    let ham12 = build_sparse_sector_hamiltonian(&sys12).expect("12-spin sparse ham");

    // 1. Default baseline WebGPU limits cleanly plan batches without panic
    let baseline = wgpu::Limits::default();
    let plan = validate_qm_sparse_gpu_limits(&baseline, &ham12, 64, 256, 28)
        .expect("12-spin fits in baseline WebGPU limits");
    assert!(plan.batch_pairs >= 1 && plan.batch_pairs <= 32);
    assert!(plan.steps_per_submit >= 1);

    // 2. Artificially tight storage binding limit chunks batch_pairs down to 1 or fails closed
    let tight = wgpu::Limits {
        max_storage_buffer_binding_size: 1_000_000,
        ..wgpu::Limits::default()
    };
    let plan_tight = validate_qm_sparse_gpu_limits(&tight, &ham12, 16, 256, 28)
        .expect("12-spin chunks within 1 MB storage binding limit");
    assert!(plan_tight.batch_pairs <= 15);

    let too_small = wgpu::Limits {
        max_storage_buffer_binding_size: 32_768,
        ..wgpu::Limits::default()
    };
    let err = validate_qm_sparse_gpu_limits(&too_small, &ham12, 8, 256, 28)
        .expect_err("32 KiB limit must fail closed before buffer allocation");
    assert!(err.contains("exceeds device"));
}

#[test]
fn test_qm_sparse_matvec_and_chebyshev_step_gpu_parity() {
    let Ok(engine) = GpuEngine::new_headless() else {
        return;
    };
    let sys6 = build_6spin_system();
    let ham6 = build_sparse_sector_hamiltonian(&sys6).expect("6-spin ham");

    let x: Vec<f64> = (0..ham6.n_states)
        .map(|i| ((i as f64) * 0.41 + 0.1).sin())
        .collect();
    let z: Vec<f64> = (0..ham6.n_states)
        .map(|i| ((i as f64) * 0.87 - 0.3).cos())
        .collect();

    let hx_cpu = sparse_sector_matvec(&ham6, &x).expect("cpu matvec");
    let hx_gpu = engine.qm_sparse_matvec_gpu(&ham6, &x).expect("gpu matvec");
    assert_eq!(hx_cpu.len(), hx_gpu.len());

    let norm_cpu = hx_cpu.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);
    let max_rel_mv = hx_cpu
        .iter()
        .zip(hx_gpu.iter())
        .map(|(a, b)| (a - b).abs() / norm_cpu)
        .fold(0.0_f64, f64::max);
    assert!(
        max_rel_mv < 1e-5,
        "qm_sparse_matvec_gpu relative error {max_rel_mv} >= 1e-5"
    );

    // Test Chebyshev step y = 2.0 * H * x - 1.0 * z
    let step_gpu = engine
        .qm_sparse_chebyshev_step_gpu(&ham6, 2.0, &x, -1.0, &z)
        .expect("gpu chebyshev step");
    let max_rel_step = hx_cpu
        .iter()
        .zip(z.iter())
        .zip(step_gpu.iter())
        .map(|((&hx, &zi), &yg)| ((2.0 * hx - zi) - yg).abs() / norm_cpu)
        .fold(0.0_f64, f64::max);
    assert!(
        max_rel_step < 1e-5,
        "qm_sparse_chebyshev_step_gpu relative error {max_rel_step} >= 1e-5"
    );

    // Test complex Chebyshev step y = 2.0 * H * (x + i*z) - 1.0 * (z + i*x)
    let hz_cpu = sparse_sector_matvec(&ham6, &z).expect("cpu matvec z");
    let xc: Vec<[f64; 2]> = x.iter().zip(z.iter()).map(|(&r, &i)| [r, i]).collect();
    let zc: Vec<[f64; 2]> = z.iter().zip(x.iter()).map(|(&r, &i)| [r, i]).collect();
    let yc_gpu = engine
        .qm_sparse_chebyshev_step_complex_gpu(&ham6, 2.0, &xc, -1.0, &zc)
        .expect("gpu complex chebyshev step");
    let max_rel_cplx = hx_cpu
        .iter()
        .zip(hz_cpu.iter())
        .zip(xc.iter().zip(zc.iter()))
        .zip(yc_gpu.iter())
        .map(|(((&hxr, &hzr), (_, &zci)), &yg)| {
            let exp_re = 2.0 * hxr - zci[0];
            let exp_im = 2.0 * hzr - zci[1];
            (exp_re - yg[0]).hypot(exp_im - yg[1]) / norm_cpu
        })
        .fold(0.0_f64, f64::max);
    assert!(
        max_rel_cplx < 1e-5,
        "qm_sparse_chebyshev_step_complex_gpu relative error {max_rel_cplx} >= 1e-5"
    );
}

#[test]
fn test_qm_sparse_chebyshev_fid_and_spectrum_gpu_parity_4spin_and_6spin() {
    let Ok(engine) = GpuEngine::new_headless() else {
        return;
    };

    // 4-spin strongly coupled exact-trace parity
    let sys4 = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ha", 4.24),
            QmSpin::new("Hb", 4.18),
            QmSpin::new("Hc", 4.12),
            QmSpin::new("Hd", 4.05),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, -13.5),
            QmCoupling::new(0, 2, 7.6),
            QmCoupling::new(1, 2, 5.4),
            QmCoupling::new(2, 3, 8.2),
        ],
        field_mhz: 400.0,
    };
    let ham4 = build_sparse_sector_hamiltonian(&sys4).expect("4-spin ham");
    let cfg4 = ChebyshevSimConfig {
        sw_hz: Some(400.0),
        n_fid_points: Some(512),
        zero_fill_factor: 4,
        lineshape: QmLineshapeConfig {
            fwhm_hz: 2.5,
            gaussian_fraction: 0.2,
            scale: 1.4,
            baseline_offset: 0.02,
            baseline_slope: -0.01,
        },
        ..ChebyshevSimConfig::default()
    };
    let fid4_cpu = simulate_sparse_chebyshev_fid(&ham4, &cfg4).expect("cpu 4-spin fid");
    let fid4_gpu = engine
        .qm_sparse_chebyshev_fid_gpu(&ham4, &cfg4)
        .expect("gpu 4-spin fid");
    assert_eq!(fid4_cpu.fid.len(), fid4_gpu.fid.len());

    let fid4_norm = fid4_cpu
        .fid
        .iter()
        .map(|c| c[0] * c[0] + c[1] * c[1])
        .sum::<f64>()
        .sqrt()
        .max(1.0);
    let fid4_rel_err = fid4_cpu
        .fid
        .iter()
        .zip(fid4_gpu.fid.iter())
        .map(|(a, b)| {
            let d0 = a[0] - b[0];
            let d1 = a[1] - b[1];
            d0 * d0 + d1 * d1
        })
        .sum::<f64>()
        .sqrt()
        / fid4_norm;
    assert!(
        fid4_rel_err < 1e-4,
        "4-spin GPU FID relative L2 error {fid4_rel_err} >= 1e-4"
    );

    let grid4: Vec<f64> = (0..400).map(|i| 3.90 + 0.50 * (i as f64) / 399.0).collect();
    let spec4_cpu =
        evaluate_chebyshev_fid_spectrum(&fid4_cpu, &grid4, &cfg4.lineshape, cfg4.zero_fill_factor)
            .expect("spec4 cpu");
    let spec4_gpu =
        evaluate_chebyshev_fid_spectrum(&fid4_gpu, &grid4, &cfg4.lineshape, cfg4.zero_fill_factor)
            .expect("spec4 gpu");
    let r2_4 = compute_r2(&spec4_cpu, &spec4_gpu);
    assert!(r2_4 >= 0.9999, "4-spin GPU spectrum R^2 = {r2_4:.8}");

    // 6-spin strongly coupled exact-trace parity (exercises 2 GPU probe batches: 32 + 31 pairs)
    let sys6 = build_6spin_system();
    let ham6 = build_sparse_sector_hamiltonian(&sys6).expect("6-spin ham");
    let cfg6 = ChebyshevSimConfig {
        sw_hz: Some(500.0),
        n_fid_points: Some(512),
        zero_fill_factor: 4,
        lineshape: QmLineshapeConfig {
            fwhm_hz: 2.5,
            ..QmLineshapeConfig::default()
        },
        ..ChebyshevSimConfig::default()
    };
    let fid6_cpu = simulate_sparse_chebyshev_fid(&ham6, &cfg6).expect("cpu 6-spin fid");
    let fid6_gpu = engine
        .qm_sparse_chebyshev_fid_gpu(&ham6, &cfg6)
        .expect("gpu 6-spin fid");

    let fid6_norm = fid6_cpu
        .fid
        .iter()
        .map(|c| c[0] * c[0] + c[1] * c[1])
        .sum::<f64>()
        .sqrt()
        .max(1.0);
    let fid6_rel_err = fid6_cpu
        .fid
        .iter()
        .zip(fid6_gpu.fid.iter())
        .map(|(a, b)| {
            let d0 = a[0] - b[0];
            let d1 = a[1] - b[1];
            d0 * d0 + d1 * d1
        })
        .sum::<f64>()
        .sqrt()
        / fid6_norm;
    assert!(
        fid6_rel_err < 1e-4,
        "6-spin GPU FID relative L2 error {fid6_rel_err} >= 1e-4"
    );

    let grid6: Vec<f64> = (0..500).map(|i| 3.45 + 0.65 * (i as f64) / 499.0).collect();
    let spec6_cpu =
        evaluate_chebyshev_fid_spectrum(&fid6_cpu, &grid6, &cfg6.lineshape, cfg6.zero_fill_factor)
            .expect("spec6 cpu");
    let spec6_gpu =
        evaluate_chebyshev_fid_spectrum(&fid6_gpu, &grid6, &cfg6.lineshape, cfg6.zero_fill_factor)
            .expect("spec6 gpu");
    let r2_6 = compute_r2(&spec6_cpu, &spec6_gpu);
    assert!(r2_6 >= 0.9999, "6-spin GPU spectrum R^2 = {r2_6:.8}");
}

#[test]
fn test_qm_sparse_chebyshev_12spin_irreducible_gpu_vs_cpu_parity_and_timing() {
    let Ok(engine) = GpuEngine::new_headless() else {
        return;
    };
    let sys12 = build_12spin_irreducible_system();
    let ham12 = build_sparse_sector_hamiltonian(&sys12).expect("12-spin ham");
    let cfg12 = ChebyshevSimConfig {
        sw_hz: Some(1200.0),
        n_fid_points: Some(512),
        zero_fill_factor: 4,
        lineshape: QmLineshapeConfig {
            fwhm_hz: 4.5,
            gaussian_fraction: 0.0,
            scale: 1.0,
            baseline_offset: 0.0,
            baseline_slope: 0.0,
        },
        cheb_tol: 1e-12,
        n_probes: None, // auto -> DEFAULT_STOCHASTIC_PROBES (32)
        seed: 20261216,
        ..ChebyshevSimConfig::default()
    };

    let adapter_lc = engine.adapter_name.to_ascii_lowercase();
    let is_sw_cpu = adapter_lc.contains("llvmpipe")
        || adapter_lc.contains("lavapipe")
        || adapter_lc.contains("swiftshader")
        || adapter_lc.contains("software");

    let t_cpu0 = Instant::now();
    let fid12_cpu = simulate_sparse_chebyshev_fid(&ham12, &cfg12).expect("cpu 12-spin fid");
    let cpu_ms = t_cpu0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(fid12_cpu.n_probes_used, DEFAULT_STOCHASTIC_PROBES);

    let grid12: Vec<f64> = (0..1200)
        .map(|i| 1.15 + 2.40 * (i as f64) / 1199.0)
        .collect();
    let spec12_cpu = evaluate_chebyshev_fid_spectrum(
        &fid12_cpu,
        &grid12,
        &cfg12.lineshape,
        cfg12.zero_fill_factor,
    )
    .expect("spec12 cpu");

    // Independent exact Mz-block reference comparison (Householder+QL on all Mz blocks)
    let t_exact0 = Instant::now();
    let exact_spec12 = evaluate_exact_mz_block_spectrum(&sys12, &grid12, &cfg12.lineshape, 1e-9)
        .expect("exact 12-spin Mz");
    let exact_ms = t_exact0.elapsed().as_secs_f64() * 1000.0;

    let r2_cpu_exact = compute_r2(&exact_spec12, &spec12_cpu);
    let rel_l2_cpu_exact = spectral_rel_l2(&exact_spec12, &spec12_cpu);
    let (n_peaks, cpu_pos_hz, cpu_int_err) = compare_peak_positions_and_intensities(
        &grid12,
        &exact_spec12,
        &spec12_cpu,
        sys12.field_mhz,
        0.15,
        0.015,
    );

    assert!(
        r2_cpu_exact >= 0.999,
        "CPU vs exact R^2 = {r2_cpu_exact:.6}"
    );
    assert!(
        rel_l2_cpu_exact < 0.03,
        "CPU vs exact rel_L2 = {rel_l2_cpu_exact:.4}"
    );
    assert!(cpu_pos_hz < 0.5, "CPU peak pos err = {cpu_pos_hz:.4} Hz");
    assert!(cpu_int_err < 0.03, "CPU peak int err = {cpu_int_err:.4}");

    if is_sw_cpu {
        // Mesa Lavapipe/llvmpipe emulates WebGPU compute on CPU; verify 12-spin (4,096-state)
        // GPU CSR/Chebyshev FID parity with a reduced probe/step count to avoid CI timeouts.
        let cfg12_sw = ChebyshevSimConfig {
            n_fid_points: Some(16),
            n_probes: Some(2),
            ..cfg12.clone()
        };
        let fid12_cpu_sw =
            simulate_sparse_chebyshev_fid(&ham12, &cfg12_sw).expect("cpu 12-spin sw fid");
        let t_gpu0 = Instant::now();
        let fid12_gpu_sw = engine
            .qm_sparse_chebyshev_fid_gpu(&ham12, &cfg12_sw)
            .expect("gpu 12-spin sw fid");
        let gpu_ms = t_gpu0.elapsed().as_secs_f64() * 1000.0;
        let fid12_norm = fid12_cpu_sw
            .fid
            .iter()
            .map(|c| c[0] * c[0] + c[1] * c[1])
            .sum::<f64>()
            .sqrt()
            .max(1.0);
        let fid12_rel_err_sw = fid12_cpu_sw
            .fid
            .iter()
            .zip(fid12_gpu_sw.fid.iter())
            .map(|(a, b)| {
                let d0 = a[0] - b[0];
                let d1 = a[1] - b[1];
                d0 * d0 + d1 * d1
            })
            .sum::<f64>()
            .sqrt()
            / fid12_norm;
        assert!(
            fid12_rel_err_sw < 1e-4,
            "12-spin SW GPU FID relative L2 error {fid12_rel_err_sw} >= 1e-4"
        );
        eprintln!(
            "[qm_sparse_gpu_tests] 12-spin irreducible SW-CPU fast path ({}, {}, P=2, steps=16): cpu_full_ms={:.3}, gpu_sw_ms={:.3}, exact_mz_ms={:.3}, sw_fid_rel_err={:.3e}, cpu_exact_R2={:.6}, peaks={}",
            engine.adapter_name,
            engine.backend_name,
            cpu_ms,
            gpu_ms,
            exact_ms,
            fid12_rel_err_sw,
            r2_cpu_exact,
            n_peaks
        );
        return;
    }

    let t_gpu0 = Instant::now();
    let fid12_gpu = engine
        .qm_sparse_chebyshev_fid_gpu(&ham12, &cfg12)
        .expect("gpu 12-spin fid");
    let gpu_ms = t_gpu0.elapsed().as_secs_f64() * 1000.0;

    let fid12_norm = fid12_cpu
        .fid
        .iter()
        .map(|c| c[0] * c[0] + c[1] * c[1])
        .sum::<f64>()
        .sqrt()
        .max(1.0);
    let fid12_rel_err = fid12_cpu
        .fid
        .iter()
        .zip(fid12_gpu.fid.iter())
        .map(|(a, b)| {
            let d0 = a[0] - b[0];
            let d1 = a[1] - b[1];
            d0 * d0 + d1 * d1
        })
        .sum::<f64>()
        .sqrt()
        / fid12_norm;
    assert!(
        fid12_rel_err < 1e-4,
        "12-spin GPU FID relative L2 error {fid12_rel_err} >= 1e-4"
    );

    let spec12_gpu = evaluate_chebyshev_fid_spectrum(
        &fid12_gpu,
        &grid12,
        &cfg12.lineshape,
        cfg12.zero_fill_factor,
    )
    .expect("spec12 gpu");
    let r2_gpu_cpu = compute_r2(&spec12_cpu, &spec12_gpu);
    assert!(
        r2_gpu_cpu >= 0.9999,
        "12-spin GPU vs CPU spectrum R^2 = {r2_gpu_cpu:.8}"
    );

    let r2_gpu_exact = compute_r2(&exact_spec12, &spec12_gpu);
    let rel_l2_gpu_exact = spectral_rel_l2(&exact_spec12, &spec12_gpu);
    let (_, gpu_pos_hz, gpu_int_err) = compare_peak_positions_and_intensities(
        &grid12,
        &exact_spec12,
        &spec12_gpu,
        sys12.field_mhz,
        0.15,
        0.015,
    );

    assert!(
        r2_gpu_exact >= 0.999,
        "GPU vs exact R^2 = {r2_gpu_exact:.6}"
    );
    assert!(
        rel_l2_gpu_exact < 0.03,
        "GPU vs exact rel_L2 = {rel_l2_gpu_exact:.4}"
    );
    assert!(gpu_pos_hz < 0.5, "GPU peak pos err = {gpu_pos_hz:.4} Hz");
    assert!(gpu_int_err < 0.03, "GPU peak int err = {gpu_int_err:.4}");

    eprintln!(
        "[qm_sparse_gpu_tests] 12-spin irreducible ({}, {}, P={}, steps=512): cpu_ms={:.3}, gpu_ms={:.3}, exact_mz_ms={:.3}, gpu_cpu_fid_rel_err={:.3e}, gpu_cpu_R2={:.8}, gpu_exact_R2={:.6}, gpu_exact_rel_L2={:.5}, peaks={}, gpu_pos_err_hz={:.4}, gpu_rel_int_err={:.4}",
        engine.adapter_name,
        engine.backend_name,
        fid12_gpu.n_probes_used,
        cpu_ms,
        gpu_ms,
        exact_ms,
        fid12_rel_err,
        r2_gpu_cpu,
        r2_gpu_exact,
        rel_l2_gpu_exact,
        n_peaks,
        gpu_pos_hz,
        gpu_int_err
    );
}
