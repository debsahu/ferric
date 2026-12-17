//! Verification tests for `nmr_core::qm_irrep` (`T30.11`).
//!
//! Covers:
//! - Exact Clebsch-Gordan / Catalan irrep multiplicity sum rules for `n = 1..=10` and `CH2`/`CH3`/`tBu`.
//! - Machine-precision transition & lineshape parity vs full `2^N` `simulate_qm_transitions` on
//!   strongly coupled `A3B2` (5-spin), `A6X` (7-spin), and `A3B2X3` (8-spin) at `100 MHz`.
//! - 14-spin composite-irrep simulation (`tBu-CH2-CH3`) completing well under `20 ms` in `--release`.
//! - Bessel/Chebyshev polynomial accuracy, `sparse_sector_matvec` exactness, norm conservation
//!   (`< 1e-10` drift), and 4-spin / 6-spin strongly coupled Chebyshev parity (`R² >= 0.999`) vs
//!   `evaluate_qm_spectrum`.
//! - Irreducible 12-spin strongly coupled proton network simulation via sparse Chebyshev in
//!   `nmr-core` with `--release` timing telemetry.

use std::time::Instant;

use nmr_core::qm_irrep::{
    bessel_j_series, build_sparse_sector_hamiltonian, chebyshev_expansion_coeffs,
    chebyshev_propagate_state, coalesce_transitions, composite_irrep_components,
    evaluate_composite_irrep_spectrum, evaluate_exact_mz_block_spectrum, irrep_multiplicity,
    simulate_composite_irrep_transitions, simulate_exact_mz_block_transitions,
    simulate_sparse_chebyshev_fid_and_spectrum, sparse_sector_matvec, ChebyshevSimConfig,
    CompositeSpinSystem, EquivalentSpinGroup, InterGroupCoupling,
    DEFAULT_EXACT_TRACE_MAX_SECTOR_DIM, DEFAULT_STOCHASTIC_PROBES,
};
use nmr_core::qm_multiplet::{
    evaluate_qm_spectrum, simulate_qm_transitions, QmCoupling, QmLineshapeConfig, QmSpin,
    QmSpinSystem,
};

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

#[test]
fn test_irrep_multiplicity_catalan_sum_rule_and_canonical_groups() {
    // CH2 (n = 2): I=1 (1) (+) I=0 (1)
    assert_eq!(composite_irrep_components(2), vec![(2, 1), (0, 1)]);
    // CH3 (n = 3): I=3/2 (1) (+) I=1/2 (2)
    assert_eq!(composite_irrep_components(3), vec![(3, 1), (1, 2)]);
    // tBu (n = 9): I=9/2(1) (+) 7/2(8) (+) 5/2(27) (+) 3/2(48) (+) 1/2(42)
    assert_eq!(
        composite_irrep_components(9),
        vec![(9, 1), (7, 8), (5, 27), (3, 48), (1, 42)]
    );
    // Invalid parity returns 0
    assert_eq!(irrep_multiplicity(3, 2), 0);
    assert_eq!(irrep_multiplicity(4, 5), 0);

    // Exact sum rule: sum_I (2I + 1) * g(n, I) == 2^n for n = 1..=10
    for n in 1..=10 {
        let mut dim_sum = 0usize;
        for d in 0..=n {
            let g = irrep_multiplicity(n, d);
            dim_sum += (d + 1) * g;
        }
        assert_eq!(
            dim_sum,
            1usize << n,
            "irrep dimension sum rule failed for n={n}"
        );
    }
}

fn assert_composite_matches_full_2n(sys: &CompositeSpinSystem, name: &str) {
    let full = sys.to_full_qm_spin_system().expect("expand composite");
    let tr_full_raw = simulate_qm_transitions(&full, 1e-13).expect("full 2^N transitions");
    let tr_irrep = simulate_composite_irrep_transitions(sys, 1e-13).expect("irrep transitions");

    let tr_full = coalesce_transitions(&tr_full_raw, 1e-9);
    let total_expected = sys.total_spins() as f64;
    let sum_irrep: f64 = tr_irrep.iter().map(|t| t.intensity).sum();
    let sum_full: f64 = tr_full.iter().map(|t| t.intensity).sum();
    assert!(
        (sum_irrep - total_expected).abs() < 1e-10,
        "{name}: irrep total intensity {sum_irrep} != {total_expected}"
    );
    assert!(
        (sum_full - total_expected).abs() < 1e-10,
        "{name}: full total intensity {sum_full} != {total_expected}"
    );

    assert_eq!(
        tr_irrep.len(),
        tr_full.len(),
        "{name}: coalesced transition count mismatch ({} vs {})",
        tr_irrep.len(),
        tr_full.len()
    );
    for (idx, (a, b)) in tr_irrep.iter().zip(tr_full.iter()).enumerate() {
        assert!(
            (a.freq_hz - b.freq_hz).abs() < 1e-10,
            "{name} transition {idx} freq diff: {} vs {}",
            a.freq_hz,
            b.freq_hz
        );
        assert!(
            (a.intensity - b.intensity).abs() < 1e-10,
            "{name} transition {idx} intensity diff: {} vs {}",
            a.intensity,
            b.intensity
        );
    }

    let min_ppm = sys
        .groups
        .iter()
        .map(|g| g.shift_ppm)
        .fold(f64::INFINITY, f64::min)
        - 0.6;
    let max_ppm = sys
        .groups
        .iter()
        .map(|g| g.shift_ppm)
        .fold(f64::NEG_INFINITY, f64::max)
        + 0.6;
    let n_pts = 1000usize;
    let grid: Vec<f64> = (0..n_pts)
        .map(|i| min_ppm + (max_ppm - min_ppm) * (i as f64) / ((n_pts - 1) as f64))
        .collect();
    let ls = QmLineshapeConfig {
        fwhm_hz: 1.2,
        gaussian_fraction: 0.15,
        scale: 1.8,
        baseline_offset: 0.01,
        baseline_slope: -0.02,
    };
    let spec_full = evaluate_qm_spectrum(&grid, &tr_full_raw, sys.field_mhz, &ls);
    let spec_irrep =
        evaluate_composite_irrep_spectrum(sys, &grid, &ls, 1e-13).expect("irrep spectrum");
    let r2 = compute_r2(&spec_full, &spec_irrep);
    assert!(
        r2 > 0.99999999,
        "{name}: spectrum R^2 = {r2:.12} must exceed 0.99999999"
    );
    let max_diff = spec_full
        .iter()
        .zip(spec_irrep.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff < 1e-10,
        "{name}: spectrum max point diff {max_diff} >= 1e-10"
    );
}

#[test]
fn test_composite_irrep_exact_parity_a3b2_a6x_a3b2x3_at_100mhz() {
    // 1. Strongly coupled A3B2 (5 spins) at 100 MHz (ethyl-like with strong delta_nu / J ~ 2.1)
    let a3b2 = CompositeSpinSystem {
        groups: vec![
            EquivalentSpinGroup::new("A3", 3, 1.24, 12.0),
            EquivalentSpinGroup::new("B2", 2, 1.39, -11.5),
        ],
        couplings: vec![InterGroupCoupling::new(0, 1, 7.15)],
        field_mhz: 100.0,
    };
    assert_composite_matches_full_2n(&a3b2, "A3B2_100MHz");

    // 2. Strongly coupled A6X (7 spins, isopropyl-like at 100 MHz)
    let a6x = CompositeSpinSystem {
        groups: vec![
            EquivalentSpinGroup::new("A6", 6, 1.18, 0.0),
            EquivalentSpinGroup::new("X", 1, 1.34, 0.0),
        ],
        couplings: vec![InterGroupCoupling::new(0, 1, 6.85)],
        field_mhz: 100.0,
    };
    assert_composite_matches_full_2n(&a6x, "A6X_100MHz");

    // 3. Strongly coupled A3B2X3 (8 spins, propyl/mixed at 100 MHz with signed J)
    let a3b2x3 = CompositeSpinSystem {
        groups: vec![
            EquivalentSpinGroup::new("A3", 3, 0.96, 0.0),
            EquivalentSpinGroup::new("B2", 2, 1.15, -13.0),
            EquivalentSpinGroup::new("X3", 3, 1.32, 0.0),
        ],
        couplings: vec![
            InterGroupCoupling::new(0, 1, 7.4),
            InterGroupCoupling::new(1, 2, 6.7),
            InterGroupCoupling::new(0, 2, -0.8),
        ],
        field_mhz: 100.0,
    };
    assert_composite_matches_full_2n(&a3b2x3, "A3B2X3_100MHz");
}

#[test]
fn test_composite_irrep_14spin_tbu_ch2_ch3_fast_and_normalized() {
    let sys14 = CompositeSpinSystem {
        groups: vec![
            EquivalentSpinGroup::new("tBu", 9, 1.05, 0.0),
            EquivalentSpinGroup::new("CH2", 2, 1.48, -12.4),
            EquivalentSpinGroup::new("CH3", 3, 0.92, 0.0),
        ],
        couplings: vec![
            InterGroupCoupling::new(0, 1, 1.1),
            InterGroupCoupling::new(1, 2, 7.2),
            InterGroupCoupling::new(0, 2, -0.25),
        ],
        field_mhz: 400.0,
    };
    assert_eq!(sys14.total_spins(), 14);

    let t0 = Instant::now();
    let tr = simulate_composite_irrep_transitions(&sys14, 1e-13).expect("14-spin irrep");
    let grid: Vec<f64> = (0..1024).map(|i| 0.6 + 1.2 * (i as f64) / 1023.0).collect();
    let ls = QmLineshapeConfig::default();
    let spec = evaluate_qm_spectrum(&grid, &tr, sys14.field_mhz, &ls);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let total_int: f64 = tr.iter().map(|t| t.intensity).sum();
    assert!(
        (total_int - 14.0).abs() < 1e-10,
        "14-spin total intensity {total_int} != 14.0"
    );
    assert!(spec.iter().all(|v| v.is_finite()));
    eprintln!(
        "[qm_irrep_tests] 14-spin tBu-CH2-CH3 irrep transitions={} time_ms={:.3}",
        tr.len(),
        elapsed_ms
    );
    #[cfg(not(debug_assertions))]
    assert!(
        elapsed_ms < 20.0,
        "14-spin composite-irrep exceeded 20 ms release gate: {elapsed_ms:.3} ms"
    );
}

#[test]
fn test_bessel_chebyshev_and_sparse_matvec_exactness() {
    // 1. Verify Bessel Neumann sum rule and Jacobi-Anger expansion error < 1e-13
    for alpha in [0.0, 0.5, std::f64::consts::PI, 8.5, 20.0] {
        let j = bessel_j_series(64, alpha);
        let sum_sq = j[0] * j[0] + 2.0 * j[1..].iter().map(|v| v * v).sum::<f64>();
        assert!(
            (sum_sq - 1.0).abs() < 1e-13,
            "Bessel Parseval sum rule failed at alpha={alpha}: {sum_sq}"
        );

        let coeffs = chebyshev_expansion_coeffs(alpha, 1e-14);
        for x in [-0.98, -0.5, 0.0, 0.43, 0.99] {
            let mut t_prev = 1.0;
            let mut t_curr = x;
            let mut approx = [coeffs[0][0], coeffs[0][1]];
            if coeffs.len() > 1 {
                approx[0] += coeffs[1][0] * t_curr;
                approx[1] += coeffs[1][1] * t_curr;
            }
            for &ck in coeffs.iter().skip(2) {
                let t_next = 2.0 * x * t_curr - t_prev;
                approx[0] += ck[0] * t_next;
                approx[1] += ck[1] * t_next;
                t_prev = t_curr;
                t_curr = t_next;
            }
            let exact_re = (-alpha * x).cos();
            let exact_im = (-alpha * x).sin();
            let err = (approx[0] - exact_re).hypot(approx[1] - exact_im);
            assert!(
                err < 1e-12,
                "Chebyshev expansion error {err} at alpha={alpha}, x={x}"
            );
        }
    }

    // 2. Verify sparse_sector_matvec matches dense explicit matrix action
    let sys = QmSpinSystem {
        spins: vec![
            QmSpin::new("H1", 4.20),
            QmSpin::new("H2", 4.14),
            QmSpin::new("H3", 4.08),
            QmSpin::new("H4", 4.01),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, -12.4),
            QmCoupling::new(0, 2, 7.1),
            QmCoupling::new(1, 3, 6.2),
            QmCoupling::new(2, 3, -1.3),
        ],
        field_mhz: 400.0,
    };
    let ham = build_sparse_sector_hamiltonian(&sys).expect("build 4-spin sparse ham");
    let v: Vec<f64> = (0..ham.n_states)
        .map(|i| ((i as f64) * 0.73 + 0.2).sin())
        .collect();
    let y = sparse_sector_matvec(&ham, &v).expect("matvec");

    // Reconstruct dense row-by-row from definition in CSR ordering
    let shift_ref = sys.spins.iter().map(|s| s.shift_ppm).sum::<f64>() / 4.0;
    let nu: Vec<f64> = sys
        .spins
        .iter()
        .map(|s| (s.shift_ppm - shift_ref) * sys.field_mhz)
        .collect();
    for (r, (&yr, &sa_u32)) in y.iter().zip(ham.sector_states.iter()).enumerate() {
        let sa = sa_u32 as usize;
        let mut expected = 0.0_f64;
        for (&vc, &sb_u32) in v.iter().zip(ham.sector_states.iter()) {
            let sb = sb_u32 as usize;
            let mut h_rc = 0.0_f64;
            if sa == sb {
                for (i, &nui) in nu.iter().enumerate() {
                    h_rc += nui * if ((sa >> i) & 1) != 0 { 0.5 } else { -0.5 };
                }
                for cp in &sys.couplings {
                    let same = ((sa >> cp.spin_i) & 1) == ((sa >> cp.spin_j) & 1);
                    h_rc += if same { 0.25 } else { -0.25 } * cp.j_hz;
                }
            } else if sa.count_ones() == sb.count_ones() {
                let diff = sa ^ sb;
                if diff.count_ones() == 2 {
                    for cp in &sys.couplings {
                        if diff == ((1 << cp.spin_i) | (1 << cp.spin_j)) {
                            h_rc += 0.5 * cp.j_hz;
                        }
                    }
                }
            }
            expected += h_rc * vc;
        }
        assert!(
            (yr - expected).abs() < 1e-12,
            "sparse matvec mismatch at row {r}: {yr} vs {expected}"
        );
    }

    // 3. Verify norm conservation (< 1e-10 drift) over 500 propagation steps
    let psi0: Vec<[f64; 2]> = (0..ham.n_states)
        .map(|i| {
            let th = (i as f64) * 1.13;
            [th.cos(), th.sin()]
        })
        .collect();
    let (_, drift) =
        chebyshev_propagate_state(&ham, &psi0, 1.0 / 600.0, 500, 1e-12).expect("propagate");
    assert!(
        drift < 1e-10,
        "Chebyshev state propagation norm drift {drift} >= 1e-10"
    );
}

#[test]
fn test_sparse_chebyshev_4spin_and_6spin_parity_vs_exact_qm_spectrum() {
    // 4-spin strongly coupled network (Lorentzian + Gaussian mixed lineshape)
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
            QmCoupling::new(0, 3, -0.9),
        ],
        field_mhz: 400.0,
    };
    let ls4 = QmLineshapeConfig {
        fwhm_hz: 2.0,
        gaussian_fraction: 0.25,
        scale: 1.7,
        baseline_offset: 0.03,
        baseline_slope: -0.05,
    };
    let grid4: Vec<f64> = (0..500).map(|i| 3.85 + 0.60 * (i as f64) / 499.0).collect();
    let tr4 = simulate_qm_transitions(&sys4, 1e-12).expect("exact 4-spin");
    let exact4 = evaluate_qm_spectrum(&grid4, &tr4, sys4.field_mhz, &ls4);

    let cfg4 = ChebyshevSimConfig {
        lineshape: ls4,
        ..ChebyshevSimConfig::default()
    };
    let (cheb4, fid4) =
        simulate_sparse_chebyshev_fid_and_spectrum(&sys4, &grid4, &cfg4).expect("cheb 4-spin");
    assert!(fid4.exact_trace);
    assert!(
        fid4.max_norm_drift < 1e-10,
        "4-spin norm drift {} >= 1e-10",
        fid4.max_norm_drift
    );
    assert!(
        (fid4.fid[0][0] - 4.0).abs() < 1e-10 && fid4.fid[0][1].abs() < 1e-10,
        "4-spin FID(0) = {:?}, expected (4.0, 0.0)",
        fid4.fid[0]
    );
    let r2_4 = compute_r2(&exact4, &cheb4);
    assert!(r2_4 >= 0.9999, "4-spin Chebyshev R^2 = {r2_4:.6} < 0.9999");

    // 6-spin strongly coupled network (including heteronuclear passive spin test as well)
    let sys6 = QmSpinSystem {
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
    };
    let ls6 = QmLineshapeConfig {
        fwhm_hz: 2.2,
        gaussian_fraction: 0.0,
        scale: 1.0,
        baseline_offset: 0.0,
        baseline_slope: 0.0,
    };
    let grid6: Vec<f64> = (0..600).map(|i| 3.40 + 0.72 * (i as f64) / 599.0).collect();
    let tr6 = simulate_qm_transitions(&sys6, 1e-12).expect("exact 6-spin");
    let exact6 = evaluate_qm_spectrum(&grid6, &tr6, sys6.field_mhz, &ls6);

    let cfg6 = ChebyshevSimConfig {
        lineshape: ls6,
        ..ChebyshevSimConfig::default()
    };
    let (cheb6, fid6) =
        simulate_sparse_chebyshev_fid_and_spectrum(&sys6, &grid6, &cfg6).expect("cheb 6-spin");
    assert!(fid6.exact_trace);
    assert!(
        fid6.max_norm_drift < 1e-10,
        "6-spin norm drift {} >= 1e-10",
        fid6.max_norm_drift
    );
    assert!(
        (fid6.fid[0][0] - 6.0).abs() < 1e-10,
        "6-spin FID(0) = {:?}, expected 6.0",
        fid6.fid[0]
    );
    let r2_6 = compute_r2(&exact6, &cheb6);
    assert!(r2_6 >= 0.999, "6-spin Chebyshev R^2 = {r2_6:.6} < 0.999");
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
fn test_sparse_chebyshev_12spin_irreducible_network_and_timing() {
    // 12 completely distinct non-equivalent coupled protons (0 equivalent symmetries)
    let sys12 = build_12spin_irreducible_system();
    let ls12 = QmLineshapeConfig {
        fwhm_hz: 4.5,
        gaussian_fraction: 0.0,
        scale: 1.0,
        baseline_offset: 0.0,
        baseline_slope: 0.0,
    };
    let cfg12 = ChebyshevSimConfig {
        sw_hz: Some(1200.0),
        n_fid_points: Some(512),
        zero_fill_factor: 4,
        lineshape: ls12,
        cheb_tol: 1e-12,
        n_probes: None, // auto -> DEFAULT_STOCHASTIC_PROBES (32) since C(12,6)=924 > 256
        seed: 20261216,
        ..ChebyshevSimConfig::default()
    };

    let grid12: Vec<f64> = (0..1200)
        .map(|i| 1.15 + 2.40 * (i as f64) / 1199.0)
        .collect();

    let t0 = Instant::now();
    let (spec12, fid12) =
        simulate_sparse_chebyshev_fid_and_spectrum(&sys12, &grid12, &cfg12).expect("12-spin cheb");
    let cheb_ms = t0.elapsed().as_secs_f64() * 1000.0;

    assert!(!fid12.exact_trace);
    assert_eq!(fid12.n_probes_used, DEFAULT_STOCHASTIC_PROBES);
    assert_eq!(fid12.fid.len(), 512);
    assert!(
        fid12.max_norm_drift < 1e-10,
        "12-spin norm drift {} >= 1e-10",
        fid12.max_norm_drift
    );

    let t_exact0 = Instant::now();
    let exact_tr12 = simulate_exact_mz_block_transitions(&sys12, 1e-9).expect("exact 12-spin Mz");
    let exact_sum12: f64 = exact_tr12.iter().map(|t| t.intensity).sum();
    assert!(
        (exact_sum12 - 12.0).abs() < 1e-4,
        "12-spin exact Mz transition sum {exact_sum12} != 12.0"
    );
    let exact_spec12 = evaluate_qm_spectrum(&grid12, &exact_tr12, sys12.field_mhz, &ls12);
    let exact_ms = t_exact0.elapsed().as_secs_f64() * 1000.0;

    let r2 = compute_r2(&exact_spec12, &spec12);
    let rel_l2 = spectral_rel_l2(&exact_spec12, &spec12);
    let (n_peaks, max_pos_hz, max_int_err) = compare_peak_positions_and_intensities(
        &grid12,
        &exact_spec12,
        &spec12,
        sys12.field_mhz,
        0.15,
        0.015,
    );

    eprintln!(
        "[qm_irrep_tests] 12-spin exact Mz-block vs CPU sparse Chebyshev (probes={}, steps=512, cheb_K={}): cheb_ms={:.3}, exact_mz_ms={:.3}, R2={:.6}, rel_L2={:.4}, peaks={}, max_pos_err_hz={:.4}, max_rel_int_err={:.4}, norm_drift={:.3e}",
        fid12.n_probes_used,
        fid12.cheb_order_per_step,
        cheb_ms,
        exact_ms,
        r2,
        rel_l2,
        n_peaks,
        max_pos_hz,
        max_int_err,
        fid12.max_norm_drift
    );

    assert!(r2 >= 0.999, "12-spin Chebyshev R^2 = {r2:.6} < 0.999");
    assert!(
        rel_l2 < 0.03,
        "12-spin Chebyshev rel_L2 = {rel_l2:.4} >= 0.03"
    );
    assert!(
        max_pos_hz < 0.5,
        "12-spin Chebyshev max peak pos err = {max_pos_hz:.4} Hz >= 0.5 Hz"
    );
    assert!(
        max_int_err < 0.03,
        "12-spin Chebyshev max peak rel int err = {max_int_err:.4} >= 0.03"
    );
}

#[test]
fn test_sparse_chebyshev_probe_count_error_curve_vs_exact_mz_12spin() {
    let sys12 = build_12spin_irreducible_system();
    let ls12 = QmLineshapeConfig {
        fwhm_hz: 4.5,
        ..QmLineshapeConfig::default()
    };
    let grid12: Vec<f64> = (0..1200)
        .map(|i| 1.15 + 2.40 * (i as f64) / 1199.0)
        .collect();
    let exact_spec =
        evaluate_exact_mz_block_spectrum(&sys12, &grid12, &ls12, 1e-9).expect("exact 12-spin");

    let mut errors = Vec::new();
    for &p in &[4usize, 8, 16, 32] {
        let cfg = ChebyshevSimConfig {
            sw_hz: Some(1200.0),
            n_fid_points: Some(512),
            zero_fill_factor: 4,
            lineshape: ls12,
            cheb_tol: 1e-12,
            n_probes: Some(p),
            seed: 20261216,
            ..ChebyshevSimConfig::default()
        };
        let (spec, fid) =
            simulate_sparse_chebyshev_fid_and_spectrum(&sys12, &grid12, &cfg).expect("cheb curve");
        let r2 = compute_r2(&exact_spec, &spec);
        let rel_l2 = spectral_rel_l2(&exact_spec, &spec);
        let (n_peaks, max_pos_hz, max_int_err) = compare_peak_positions_and_intensities(
            &grid12,
            &exact_spec,
            &spec,
            sys12.field_mhz,
            0.15,
            0.015,
        );
        eprintln!(
            "[qm_irrep_tests] 12-spin probe curve P={p:2}: rel_L2={rel_l2:.5}, R2={r2:.6}, peaks={n_peaks}, max_pos_err_hz={max_pos_hz:.4}, max_rel_int_err={max_int_err:.4}, norm_drift={:.3e}",
            fid.max_norm_drift
        );
        errors.push((p, rel_l2, r2));
    }

    assert!(
        errors.last().unwrap().1 < errors.first().unwrap().1,
        "expected P=32 rel_L2 ({:.5}) < P=4 rel_L2 ({:.5})",
        errors.last().unwrap().1,
        errors.first().unwrap().1
    );
    assert!(errors.last().unwrap().2 >= 0.99);
}

#[test]
fn test_chebyshev_default_exact_trace_up_to_sector_limit() {
    assert_eq!(DEFAULT_EXACT_TRACE_MAX_SECTOR_DIM, 256);
    // 8-spin system: C(8,4) = 70 <= 256 -> default auto-selects exact basis trace
    let sys8 = QmSpinSystem {
        spins: (0..8)
            .map(|i| QmSpin::new(format!("H{i}"), 1.0 + 0.1 * (i as f64)))
            .collect(),
        couplings: vec![QmCoupling::new(0, 1, 7.0), QmCoupling::new(2, 3, 6.5)],
        field_mhz: 400.0,
    };
    let ham8 = build_sparse_sector_hamiltonian(&sys8).expect("8-spin ham");
    let cfg_def = ChebyshevSimConfig::default();
    let probes8 =
        nmr_core::qm_irrep::generate_sparse_chebyshev_probes(&ham8, &cfg_def).expect("probes8");
    assert!(probes8.exact_trace);

    // 11-spin system: C(11,5) = 462 > 256 -> default auto-selects stochastic probes
    let sys11 = QmSpinSystem {
        spins: (0..11)
            .map(|i| QmSpin::new(format!("H{i}"), 1.0 + 0.1 * (i as f64)))
            .collect(),
        couplings: vec![QmCoupling::new(0, 1, 7.0)],
        field_mhz: 400.0,
    };
    let ham11 = build_sparse_sector_hamiltonian(&sys11).expect("11-spin ham");
    let probes11 =
        nmr_core::qm_irrep::generate_sparse_chebyshev_probes(&ham11, &cfg_def).expect("probes11");
    assert!(!probes11.exact_trace);
    assert_eq!(probes11.n_pairs, DEFAULT_STOCHASTIC_PROBES);
}

#[test]
fn test_composite_irrep_14spin_independent_verification() {
    // 1. Exact decoupled 14-spin reference: tBu (9) + CH2-CH3 (5) solved independently via
    //    full 2^9 and 2^5 exact simulate_qm_transitions -> < 1e-10 line-by-line parity.
    let decoupled14 = CompositeSpinSystem {
        groups: vec![
            EquivalentSpinGroup::new("tBu", 9, 1.05, 0.0),
            EquivalentSpinGroup::new("CH2", 2, 1.48, -12.4),
            EquivalentSpinGroup::new("CH3", 3, 0.92, 0.0),
        ],
        couplings: vec![InterGroupCoupling::new(1, 2, 7.2)],
        field_mhz: 400.0,
    };
    let tr_irrep14 =
        simulate_composite_irrep_transitions(&decoupled14, 1e-12).expect("decoupled 14 irrep");

    let tbu_sys = CompositeSpinSystem {
        groups: vec![EquivalentSpinGroup::new("tBu", 9, 1.05, 0.0)],
        couplings: Vec::new(),
        field_mhz: 400.0,
    }
    .to_full_qm_spin_system()
    .expect("9-spin tBu");
    let et_sys = CompositeSpinSystem {
        groups: vec![
            EquivalentSpinGroup::new("CH2", 2, 1.48, -12.4),
            EquivalentSpinGroup::new("CH3", 3, 0.92, 0.0),
        ],
        couplings: vec![InterGroupCoupling::new(0, 1, 7.2)],
        field_mhz: 400.0,
    }
    .to_full_qm_spin_system()
    .expect("5-spin CH2-CH3");

    let mut tr_ref_union = simulate_qm_transitions(&tbu_sys, 1e-13).expect("exact 9-spin");
    tr_ref_union.extend(simulate_qm_transitions(&et_sys, 1e-13).expect("exact 5-spin"));
    let tr_ref_coal = coalesce_transitions(&tr_ref_union, 1e-9);
    assert_eq!(tr_irrep14.len(), tr_ref_coal.len());
    for (a, b) in tr_irrep14.iter().zip(tr_ref_coal.iter()) {
        assert!((a.freq_hz - b.freq_hz).abs() < 1e-10);
        assert!((a.intensity - b.intensity).abs() < 1e-10);
    }

    // 2. Coupled 10-spin tBu-H (all 5 irreps of n=9 coupled to H) vs exact 2^10 simulate_qm_transitions
    let tbu_h = CompositeSpinSystem {
        groups: vec![
            EquivalentSpinGroup::new("tBu", 9, 1.05, 0.0),
            EquivalentSpinGroup::new("H", 1, 1.28, 0.0),
        ],
        couplings: vec![InterGroupCoupling::new(0, 1, 1.8)],
        field_mhz: 100.0,
    };
    assert_composite_matches_full_2n(&tbu_h, "tBuH_10spin_100MHz");

    // 3. Coupled 14-spin tBu-CH2-CH3 vs symmetry-free 2^14 = 16,384 sparse Chebyshev spectrum
    let coupled14 = CompositeSpinSystem {
        groups: vec![
            EquivalentSpinGroup::new("tBu", 9, 1.05, 0.0),
            EquivalentSpinGroup::new("CH2", 2, 1.48, -12.4),
            EquivalentSpinGroup::new("CH3", 3, 0.92, 0.0),
        ],
        couplings: vec![
            InterGroupCoupling::new(0, 1, 1.1),
            InterGroupCoupling::new(1, 2, 7.2),
            InterGroupCoupling::new(0, 2, -0.25),
        ],
        field_mhz: 400.0,
    };
    let mut flat_spins = Vec::with_capacity(14);
    let mut offsets = Vec::new();
    for g in &coupled14.groups {
        offsets.push(flat_spins.len());
        for k in 0..g.n_spins {
            flat_spins.push(QmSpin::new(format!("{}_{}", g.label, k + 1), g.shift_ppm));
        }
    }
    let mut flat_couplings = Vec::new();
    for (gi, g) in coupled14.groups.iter().enumerate() {
        if g.j_intra_hz != 0.0 {
            for a in 0..g.n_spins {
                for b in (a + 1)..g.n_spins {
                    flat_couplings.push(QmCoupling::new(
                        offsets[gi] + a,
                        offsets[gi] + b,
                        g.j_intra_hz,
                    ));
                }
            }
        }
    }
    for c in &coupled14.couplings {
        for ia in 0..coupled14.groups[c.group_a].n_spins {
            for ib in 0..coupled14.groups[c.group_b].n_spins {
                flat_couplings.push(QmCoupling::new(
                    offsets[c.group_a] + ia,
                    offsets[c.group_b] + ib,
                    c.j_hz,
                ));
            }
        }
    }
    let sys14_flat = QmSpinSystem {
        spins: flat_spins,
        couplings: flat_couplings,
        field_mhz: coupled14.field_mhz,
    };
    let ls14 = QmLineshapeConfig {
        fwhm_hz: 3.5,
        ..QmLineshapeConfig::default()
    };
    let grid14: Vec<f64> = (0..1024).map(|i| 0.6 + 1.2 * (i as f64) / 1023.0).collect();
    let irrep_spec14 =
        evaluate_composite_irrep_spectrum(&coupled14, &grid14, &ls14, 1e-12).expect("irrep 14");

    let cfg14_sparse = ChebyshevSimConfig {
        sw_hz: Some(800.0),
        n_fid_points: Some(512),
        zero_fill_factor: 4,
        lineshape: ls14,
        cheb_tol: 1e-12,
        n_probes: Some(16),
        seed: 987654321,
        ..ChebyshevSimConfig::default()
    };
    let (sparse_spec14, _) =
        simulate_sparse_chebyshev_fid_and_spectrum(&sys14_flat, &grid14, &cfg14_sparse)
            .expect("symmetry-free 14-spin sparse cheb");
    let r2_14 = compute_r2(&irrep_spec14, &sparse_spec14);
    let (_, max_pos_hz, max_int_err) = compare_peak_positions_and_intensities(
        &grid14,
        &irrep_spec14,
        &sparse_spec14,
        400.0,
        0.10,
        0.015,
    );
    eprintln!(
        "[qm_irrep_tests] 14-spin coupled irrep vs 2^14 symmetry-free sparse: R2={r2_14:.6}, max_pos_err_hz={max_pos_hz:.4}, max_rel_int_err={max_int_err:.4}"
    );
    assert!(r2_14 >= 0.99, "14-spin parity R2={r2_14:.6} < 0.99");
    assert!(max_pos_hz < 1.5);
    assert!(max_int_err < 0.10);
}

#[test]
fn test_sparse_passive_heteronucleus_and_fail_closed_validation() {
    // 1. Strongly coupled ABX with passive heteronuclear X (e.g. 19F or 31P coupled to 2 protons)
    let abx = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ha", 5.10),
            QmSpin::new("Hb", 5.04),
            QmSpin::passive("X", 120.0),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, -11.5),
            QmCoupling::new(0, 2, 18.0),
            QmCoupling::new(1, 2, 4.2),
        ],
        field_mhz: 400.0,
    };
    let ls = QmLineshapeConfig {
        fwhm_hz: 1.8,
        ..QmLineshapeConfig::default()
    };
    let grid: Vec<f64> = (0..400).map(|i| 4.90 + 0.35 * (i as f64) / 399.0).collect();
    let tr = simulate_qm_transitions(&abx, 1e-12).expect("exact ABX");
    let exact = evaluate_qm_spectrum(&grid, &tr, abx.field_mhz, &ls);

    let cfg = ChebyshevSimConfig {
        lineshape: ls,
        ..ChebyshevSimConfig::default()
    };
    let (cheb, fid) =
        simulate_sparse_chebyshev_fid_and_spectrum(&abx, &grid, &cfg).expect("cheb ABX");
    assert!((fid.fid[0][0] - 2.0).abs() < 1e-10);
    let r2 = compute_r2(&exact, &cheb);
    assert!(r2 >= 0.9999, "ABX passive X Chebyshev R^2 = {r2:.6}");

    // 2. Fail-closed validation checks
    let bad_comp = CompositeSpinSystem {
        groups: vec![EquivalentSpinGroup::new("A", 0, 1.0, 0.0)],
        couplings: Vec::new(),
        field_mhz: 400.0,
    };
    assert!(bad_comp.validate().is_err());

    let bad_dup = CompositeSpinSystem {
        groups: vec![
            EquivalentSpinGroup::new("A", 2, 1.0, 0.0),
            EquivalentSpinGroup::new("B", 2, 2.0, 0.0),
        ],
        couplings: vec![
            InterGroupCoupling::new(0, 1, 7.0),
            InterGroupCoupling::new(1, 0, 7.0),
        ],
        field_mhz: 400.0,
    };
    assert!(bad_dup.validate().is_err());

    let too_many = QmSpinSystem {
        spins: (0..17).map(|i| QmSpin::new(format!("H{i}"), 1.0)).collect(),
        couplings: Vec::new(),
        field_mhz: 400.0,
    };
    assert!(build_sparse_sector_hamiltonian(&too_many).is_err());
}
