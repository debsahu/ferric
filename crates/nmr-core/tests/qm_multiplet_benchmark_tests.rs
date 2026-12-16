//! Second-order signed-J quantum-mechanical multiplet benchmark suite (`T30.4`).
//!
//! # Clean-Room Provenance & Literature Citations
//! Analytical Hamiltonian cross-checks and nonlinear lineshape benchmarks derived from:
//! - Pople, J. A.; Schneider, W. G.; Bernstein, H. J. *High-Resolution Nuclear Magnetic
//!   Resonance*, McGraw-Hill, New York, **1959**, Ch. 6 (`AB`, `AB2`, `ABX`, `AA'BB'` exact blocks).
//! - Castellano, S.; Bothner-By, A. A. (*J. Chem. Phys.* **1964**, 41, 3863-3869).
//! - Hoye, T. R.; Hanson, P. R.; Vyvyan, J. R. (*J. Org. Chem.* **1994**, 59, 4096-4103);
//!   Hoye, T. R.; Zhao, H. (*J. Org. Chem.* **2002**, 67, 4014-4016).
//! - Thompson, P.; Cox, D. E.; Hastings, J. B. (*J. Appl. Crystallogr.* **1987**, 20, 79-83).

use std::time::Instant;

use nmr_core::qm_multiplet::{
    evaluate_qm_spectrum, fit_qm_multiplet, simulate_qm_transitions, CouplingSignStatus,
    QmCoupling, QmFitConfig, QmFitResult, QmLineshapeConfig, QmSpin, QmSpinSystem, MAX_QM_SPINS,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_uniform(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) / ((1u64 << 53) as f64)
    }

    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_uniform().max(1e-12);
        let u2 = self.next_uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn add_snr_noise(clean: &[f64], snr: f64, seed: u64) -> Vec<f64> {
    let ymin = clean.iter().copied().fold(f64::INFINITY, f64::min);
    let ymax = clean.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sigma = (ymax - ymin).max(1e-12) / snr;
    let mut rng = SplitMix64(seed);
    clean
        .iter()
        .map(|&y| y + sigma * rng.next_normal())
        .collect()
}

fn make_grid(lo_ppm: f64, hi_ppm: f64, n_pts: usize) -> Vec<f64> {
    (0..n_pts)
        .map(|i| lo_ppm + (hi_ppm - lo_ppm) * (i as f64) / ((n_pts - 1) as f64))
        .collect()
}

fn assert_fit_recovered(
    label: &str,
    fit: &QmFitResult,
    expected_shifts_ppm: &[f64],
    expected_couplings_hz: &[f64],
    max_shift_err_ppm: f64,
    max_j_err_hz: f64,
    min_r2: f64,
) {
    assert!(
        fit.r_squared >= min_r2,
        "{label}: expected R^2 >= {min_r2}, got {:.6} (rms={:.4e}, nrms={:.4e})",
        fit.r_squared,
        fit.rms_residual,
        fit.normalized_rms
    );
    assert_eq!(fit.fitted_system.spins.len(), expected_shifts_ppm.len());
    for (idx, (&exp_ppm, spin)) in expected_shifts_ppm
        .iter()
        .zip(fit.fitted_system.spins.iter())
        .enumerate()
    {
        let err = (spin.shift_ppm - exp_ppm).abs();
        assert!(
            err <= max_shift_err_ppm,
            "{label}: spin {idx} ({}) shift={:.6} ppm vs expected {exp_ppm:.6} ppm (err={err:.6} > {max_shift_err_ppm})",
            spin.label,
            spin.shift_ppm
        );
    }
    assert_eq!(
        fit.fitted_system.couplings.len(),
        expected_couplings_hz.len()
    );
    for (idx, (&exp_j, coup)) in expected_couplings_hz
        .iter()
        .zip(fit.fitted_system.couplings.iter())
        .enumerate()
    {
        let err = (coup.j_hz - exp_j).abs();
        assert!(
            err <= max_j_err_hz,
            "{label}: coupling {idx} ({}-{}) J={:+.4} Hz vs expected {exp_j:+.4} Hz (err={err:.4} > {max_j_err_hz})",
            coup.spin_i,
            coup.spin_j,
            coup.j_hz
        );
    }
    assert!(
        fit.param_std_errors
            .shift_ppm_se
            .iter()
            .all(|s| s.is_finite()),
        "{label}: non-finite shift_ppm_se"
    );
    assert!(
        fit.param_std_errors
            .coupling_hz_se
            .iter()
            .all(|s| s.is_finite()),
        "{label}: non-finite coupling_hz_se"
    );
}

#[test]
fn bench_analytical_ab_and_ab2_exact_hamiltonian_and_fit() {
    // 1. Exact analytical AB check across strong/intermediate regimes including -16.2 Hz.
    let field = 500.0;
    for &(da_ppm, db_ppm, j_hz) in &[
        (4.120, 4.096, -16.20), // Strong AB: dnu = 12.0 Hz, |J| = 16.2 Hz
        (4.200, 4.160, 12.00),  // Strong AB: dnu = 20.0 Hz, J = 12.0 Hz
        (4.100, 4.000, 7.50),   // Intermediate AB: dnu = 50.0 Hz, J = 7.5 Hz
    ] {
        let sys = QmSpinSystem {
            spins: vec![QmSpin::new("Ha", da_ppm), QmSpin::new("Hb", db_ppm)],
            couplings: vec![QmCoupling::new(0, 1, j_hz)],
            field_mhz: field,
        };
        let tr = simulate_qm_transitions(&sys, 1e-12).expect("simulate AB");
        assert_eq!(tr.len(), 4);
        let sum_i: f64 = tr.iter().map(|t| t.intensity).sum();
        assert!((sum_i - 2.0).abs() < 1e-11);

        let nu_a = da_ppm * field;
        let nu_b = db_ppm * field;
        let mid = 0.5 * (nu_a + nu_b);
        let dnu = (nu_a - nu_b).abs();
        let c_val = 0.5 * (dnu * dnu + j_hz * j_hz).sqrt();
        let sin_2t = j_hz.abs() / (2.0 * c_val);
        let j_abs = j_hz.abs();
        let mut expected = [
            (mid + c_val + 0.5 * j_abs, 0.5 * (1.0 - sin_2t)),
            (mid + c_val - 0.5 * j_abs, 0.5 * (1.0 + sin_2t)),
            (mid - c_val + 0.5 * j_abs, 0.5 * (1.0 + sin_2t)),
            (mid - c_val - 0.5 * j_abs, 0.5 * (1.0 - sin_2t)),
        ];
        expected.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (obs, (ef, ei)) in tr.iter().zip(expected.iter()) {
            assert!((obs.freq_hz - ef).abs() < 1e-6);
            assert!((obs.intensity - ei).abs() < 1e-6);
        }
    }

    // Fit noisy mixed pseudo-Voigt AB multiplet (negative 2J = -16.20 Hz).
    let ab_true = QmSpinSystem {
        spins: vec![QmSpin::new("Ha", 4.120), QmSpin::new("Hb", 4.088)],
        couplings: vec![QmCoupling::new(0, 1, -16.20)],
        field_mhz: 400.0,
    };
    let ab_ls = QmLineshapeConfig {
        fwhm_hz: 1.25,
        gaussian_fraction: 0.25,
        scale: 2.5,
        baseline_offset: 0.04,
        baseline_slope: -0.02,
    };
    let ab_grid = make_grid(4.04, 4.17, 360);
    let ab_tr = simulate_qm_transitions(&ab_true, 1e-8).expect("ab tr");
    let ab_clean = evaluate_qm_spectrum(&ab_grid, &ab_tr, 400.0, &ab_ls);
    let ab_noisy = add_snr_noise(&ab_clean, 120.0, 101);
    let ab_init = QmSpinSystem {
        spins: vec![QmSpin::new("Ha", 4.125), QmSpin::new("Hb", 4.083)],
        couplings: vec![QmCoupling::new(0, 1, -14.80)],
        field_mhz: 400.0,
    };
    let ab_fit = fit_qm_multiplet(
        &ab_grid,
        &ab_noisy,
        &ab_init,
        &QmLineshapeConfig {
            fwhm_hz: 1.5,
            gaussian_fraction: 0.0,
            ..QmLineshapeConfig::default()
        },
        &QmFitConfig {
            fit_gaussian_fraction: true,
            ..QmFitConfig::default()
        },
    )
    .expect("fit AB");
    assert_fit_recovered(
        "AB noisy Voigt",
        &ab_fit,
        &[4.120, 4.088],
        &[-16.20],
        0.005,
        0.05,
        0.995,
    );

    // 2. Exact analytical AB2 (Pople, Schneider & Bernstein Ch. 6.6, Table 6.8).
    let ab2_field = 400.0;
    let nu_a = 4.500 * ab2_field;
    let nu_b = 4.460 * ab2_field;
    let j_ab = 7.20;
    let ab2_sys = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ha", 4.500),
            QmSpin::new("Hb1", 4.460),
            QmSpin::new("Hb2", 4.460),
        ],
        couplings: vec![QmCoupling::new(0, 1, j_ab), QmCoupling::new(0, 2, j_ab)],
        field_mhz: ab2_field,
    };
    let tr_ab2 = simulate_qm_transitions(&ab2_sys, 1e-12).expect("AB2");
    assert_eq!(tr_ab2.len(), 9);
    let sum_ab2: f64 = tr_ab2.iter().map(|t| t.intensity).sum();
    assert!((sum_ab2 - 3.0).abs() < 1e-10);

    // Invariance to internal J_BB coupling.
    let ab2_with_jbb = QmSpinSystem {
        spins: ab2_sys.spins.clone(),
        couplings: vec![
            QmCoupling::new(0, 1, j_ab),
            QmCoupling::new(0, 2, j_ab),
            QmCoupling::new(1, 2, -14.5),
        ],
        field_mhz: ab2_field,
    };
    let tr_ab2_jbb = simulate_qm_transitions(&ab2_with_jbb, 1e-12).expect("AB2 with Jbb");
    assert_eq!(tr_ab2_jbb.len(), 9);
    for (t0, t1) in tr_ab2.iter().zip(tr_ab2_jbb.iter()) {
        assert!((t0.freq_hz - t1.freq_hz).abs() < 1e-9);
        assert!((t0.intensity - t1.intensity).abs() < 1e-9);
    }

    // Closed-form AB2 eigenvalues & intensities.
    let dnu = nu_a - nu_b;
    let cp = 0.5 * ((dnu + 0.5 * j_ab).powi(2) + 2.0 * j_ab * j_ab).sqrt();
    let cm = 0.5 * ((dnu - 0.5 * j_ab).powi(2) + 2.0 * j_ab * j_ab).sqrt();
    let tp = 0.5 * (2.0_f64.sqrt() * j_ab).atan2(dnu + 0.5 * j_ab);
    let tm = 0.5 * (2.0_f64.sqrt() * j_ab).atan2(dnu - 0.5 * j_ab);
    let e3 = 0.5 * nu_a + nu_b + 0.5 * j_ab;
    let e2p = 0.5 * nu_b - 0.25 * j_ab + cp;
    let e2m = 0.5 * nu_b - 0.25 * j_ab - cp;
    let e1p = -0.5 * nu_b - 0.25 * j_ab + cm;
    let e1m = -0.5 * nu_b - 0.25 * j_ab - cm;
    let e0 = -0.5 * nu_a - nu_b + 0.5 * j_ab;

    let trans_amp = |v1: [f64; 2], v2: [f64; 2]| -> f64 {
        let ip1 = v1[1] * 2.0_f64.sqrt();
        let ip2 = v1[0] * 2.0_f64.sqrt() + v1[1];
        (v2[0] * ip1 + v2[1] * ip2).powi(2) * 0.25
    };
    let c1p = [tm.cos(), tm.sin()];
    let c1m = [-tm.sin(), tm.cos()];
    let c2m = [tp.cos(), -tp.sin()];
    let c2p = [tp.sin(), tp.cos()];
    let mut exp_ab2 = vec![
        (nu_a, 0.25),
        (
            e3 - e2m,
            0.25 * (tp.cos() - 2.0_f64.sqrt() * tp.sin()).powi(2),
        ),
        (
            e3 - e2p,
            0.25 * (tp.sin() + 2.0_f64.sqrt() * tp.cos()).powi(2),
        ),
        (
            e1p - e0,
            0.25 * (tm.cos() + 2.0_f64.sqrt() * tm.sin()).powi(2),
        ),
        (
            e1m - e0,
            0.25 * (2.0_f64.sqrt() * tm.cos() - tm.sin()).powi(2),
        ),
        (e2m - e1p, trans_amp(c1p, c2m)),
        (e2p - e1p, trans_amp(c1p, c2p)),
        (e2m - e1m, trans_amp(c1m, c2m)),
        (e2p - e1m, trans_amp(c1m, c2p)),
    ];
    exp_ab2.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (obs, (ef, ei)) in tr_ab2.iter().zip(exp_ab2.iter()) {
        assert!((obs.freq_hz - ef).abs() < 1e-6);
        assert!((obs.intensity - ei).abs() < 1e-6);
    }

    // Noisy mixed pseudo-Voigt AB2 fit.
    let ab2_grid = make_grid(4.42, 4.54, 380);
    let ab2_ls = QmLineshapeConfig {
        fwhm_hz: 1.15,
        gaussian_fraction: 0.30,
        scale: 1.9,
        baseline_offset: 0.03,
        baseline_slope: 0.01,
    };
    let ab2_clean = evaluate_qm_spectrum(&ab2_grid, &tr_ab2, ab2_field, &ab2_ls);
    let ab2_noisy = add_snr_noise(&ab2_clean, 120.0, 202);
    let ab2_init = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ha", 4.504),
            QmSpin::new("Hb1", 4.456),
            QmSpin::new("Hb2", 4.456),
        ],
        couplings: vec![QmCoupling::new(0, 1, 6.60), QmCoupling::new(0, 2, 6.60)],
        field_mhz: ab2_field,
    };
    let ab2_fit = fit_qm_multiplet(
        &ab2_grid,
        &ab2_noisy,
        &ab2_init,
        &QmLineshapeConfig {
            fwhm_hz: 1.45,
            gaussian_fraction: 0.0,
            ..QmLineshapeConfig::default()
        },
        &QmFitConfig {
            fit_gaussian_fraction: true,
            ..QmFitConfig::default()
        },
    )
    .expect("fit AB2");
    assert_fit_recovered(
        "AB2 noisy Voigt",
        &ab2_fit,
        &[4.500, 4.460, 4.460],
        &[7.20, 7.20],
        0.005,
        0.05,
        0.995,
    );
}

#[test]
fn bench_analytical_abx_and_signed_relative_j_fit() {
    // 1. Analytical ABX sub-quartets (passive X far upfield/downfield: secular limit).
    let field = 500.0;
    let da = 4.320;
    let db = 4.260;
    let dx = 180.0;
    let j_ab = -12.40;
    let j_ax = 8.40;
    let j_bx = -2.80;

    let abx_passive = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ha", da),
            QmSpin::new("Hb", db),
            QmSpin::passive("X", dx),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, j_ab),
            QmCoupling::new(0, 2, j_ax),
            QmCoupling::new(1, 2, j_bx),
        ],
        field_mhz: field,
    };
    let tr_abx_full = simulate_qm_transitions(&abx_passive, 0.0).expect("simulate ABX full");
    let sum_abx_full: f64 = tr_abx_full.iter().map(|t| t.intensity).sum();
    assert!((sum_abx_full - 2.0).abs() < 1e-9);

    let tr_abx = simulate_qm_transitions(&abx_passive, 1e-6).expect("simulate ABX");
    assert_eq!(tr_abx.len(), 8, "passive-X ABX has 8 observable lines");
    let sum_abx: f64 = tr_abx.iter().map(|t| t.intensity).sum();
    assert!((sum_abx - 2.0).abs() < 1e-6);

    let nu_a = da * field;
    let nu_b = db * field;
    let mid = 0.5 * (nu_a + nu_b);
    let mut exp_abx = Vec::with_capacity(8);
    for m_x in [0.5_f64, -0.5_f64] {
        let dnu_eff = (nu_a - nu_b) + m_x * (j_ax - j_bx);
        let d_eff = 0.5 * (dnu_eff * dnu_eff + j_ab * j_ab).sqrt();
        let center = mid + 0.5 * m_x * (j_ax + j_bx);
        let sin2phi = j_ab.abs() / (2.0 * d_eff);
        let j_abs = j_ab.abs();
        exp_abx.push((center + d_eff + 0.5 * j_abs, 0.25 * (1.0 - sin2phi)));
        exp_abx.push((center + d_eff - 0.5 * j_abs, 0.25 * (1.0 + sin2phi)));
        exp_abx.push((center - d_eff + 0.5 * j_abs, 0.25 * (1.0 + sin2phi)));
        exp_abx.push((center - d_eff - 0.5 * j_abs, 0.25 * (1.0 - sin2phi)));
    }
    exp_abx.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (obs, (ef, ei)) in tr_abx.iter().zip(exp_abx.iter()) {
        assert!(
            (obs.freq_hz - ef).abs() < 5e-3,
            "ABX freq {} vs {ef}",
            obs.freq_hz
        );
        assert!(
            (obs.intensity - ei).abs() < 1e-4,
            "ABX int {} vs {ei}",
            obs.intensity
        );
    }

    // 2. Strongly coupled ABX system with opposite-sign J_AX = +8.40 Hz, J_BX = -2.80 Hz
    // and geminal 2J_AB = -12.40 Hz, initialized with wrong sign on J_BX (+2.80 Hz)
    // under SNR=120 + mixed pseudo-Voigt.
    let abx_active = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ha", 4.210),
            QmSpin::new("Hb", 4.158),
            QmSpin::new("Hx", 4.380),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, -12.40),
            QmCoupling::new(0, 2, 8.40),
            QmCoupling::new(1, 2, -2.80),
        ],
        field_mhz: 400.0,
    };
    let abx_grid = make_grid(4.06, 4.48, 600);
    let abx_ls = QmLineshapeConfig {
        fwhm_hz: 1.20,
        gaussian_fraction: 0.25,
        scale: 2.2,
        baseline_offset: 0.03,
        baseline_slope: -0.015,
    };
    let tr_act = simulate_qm_transitions(&abx_active, 1e-7).expect("active ABX");
    let clean_act = evaluate_qm_spectrum(&abx_grid, &tr_act, 400.0, &abx_ls);
    let noisy_act = add_snr_noise(&clean_act, 120.0, 303);

    let abx_wrong_init = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ha", 4.214),
            QmSpin::new("Hb", 4.154),
            QmSpin::new("Hx", 4.384),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, -11.50),
            QmCoupling::new(0, 2, 7.90),
            QmCoupling::new(1, 2, 2.80), // Wrong positive sign on J_BX!
        ],
        field_mhz: 400.0,
    };
    let abx_fit = fit_qm_multiplet(
        &abx_grid,
        &noisy_act,
        &abx_wrong_init,
        &QmLineshapeConfig {
            fwhm_hz: 1.5,
            gaussian_fraction: 0.10,
            ..QmLineshapeConfig::default()
        },
        &QmFitConfig {
            fit_gaussian_fraction: true,
            max_iters: 100,
            ..QmFitConfig::default()
        },
    )
    .expect("fit active ABX");
    assert!(abx_fit.sign_flips_tested > 0);
    assert_fit_recovered(
        "ABX active signed-J Voigt",
        &abx_fit,
        &[4.210, 4.158, 4.380],
        &[-12.40, 8.40, -2.80],
        0.005,
        0.05,
        0.995,
    );

    // 3. Passive-X ABX coupling-sign fit (J_BX = -2.80 Hz recovered from wrong +2.80 Hz
    // at fixed shifts under SNR=120 + mixed pseudo-Voigt).
    let abx_p_grid = make_grid(4.21, 4.37, 360);
    let abx_p_clean = evaluate_qm_spectrum(&abx_p_grid, &tr_abx, field, &abx_ls);
    let abx_p_noisy = add_snr_noise(&abx_p_clean, 120.0, 304);
    let abx_p_init = QmSpinSystem {
        spins: abx_passive.spins.clone(),
        couplings: vec![
            QmCoupling::new(0, 1, -11.90),
            QmCoupling::new(0, 2, 7.90),
            QmCoupling::new(1, 2, 2.80), // Wrong positive sign on J_BX!
        ],
        field_mhz: field,
    };
    let abx_p_fit = fit_qm_multiplet(
        &abx_p_grid,
        &abx_p_noisy,
        &abx_p_init,
        &QmLineshapeConfig {
            fwhm_hz: 1.5,
            gaussian_fraction: 0.10,
            ..QmLineshapeConfig::default()
        },
        &QmFitConfig {
            fit_shifts: false,
            fit_gaussian_fraction: true,
            max_iters: 100,
            ..QmFitConfig::default()
        },
    )
    .expect("fit passive-X ABX");
    assert!(abx_p_fit.sign_flips_tested > 0);
    // In passive-X ABX, J_AB sign is unobservable from the AB sub-spectrum (only |J_AB| is known ->
    // CouplingSignStatus::Undetermined), whereas relative sign between J_AX and J_BX IS strongly
    // identifiable up to global gauge (CouplingSignStatus::GaugeRelative, J_AX * J_BX < 0).
    assert!(abx_p_fit.r_squared >= 0.995);
    assert!(
        (abx_p_fit.fitted_system.couplings[0].j_hz.abs() - j_ab.abs()).abs() <= 0.05,
        "ABX passive-X |J_AB|={:.4} vs {:.4}",
        abx_p_fit.fitted_system.couplings[0].j_hz.abs(),
        j_ab.abs()
    );
    assert_eq!(
        abx_p_fit.coupling_sign_status,
        vec![
            CouplingSignStatus::Undetermined,
            CouplingSignStatus::GaugeRelative,
            CouplingSignStatus::GaugeRelative
        ]
    );
    assert!((abx_p_fit.fitted_system.couplings[1].j_hz - j_ax).abs() <= 0.05);
    assert!((abx_p_fit.fitted_system.couplings[2].j_hz - j_bx).abs() <= 0.05);
    assert!(abx_p_fit.sign_convention_note.contains("relative signs"));
}

#[test]
fn bench_analytical_aabb_symmetry_and_fit() {
    // AA'BB' para-disubstituted aromatic ring (4 spins, M = J_A - J_B = 0 exact analytical case).
    let field = 400.0;
    let da = 7.350;
    let db = 7.120;
    let j_ortho = 8.40;
    let j_para = 0.40;
    let j_meta = 2.20;

    let aabb = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ha", da),
            QmSpin::new("Ha'", da),
            QmSpin::new("Hb", db),
            QmSpin::new("Hb'", db),
        ],
        couplings: vec![
            QmCoupling::new(0, 2, j_ortho),
            QmCoupling::new(1, 3, j_ortho),
            QmCoupling::new(0, 3, j_para),
            QmCoupling::new(1, 2, j_para),
            QmCoupling::new(0, 1, j_meta),
            QmCoupling::new(2, 3, j_meta),
        ],
        field_mhz: field,
    };
    let tr = simulate_qm_transitions(&aabb, 1e-9).expect("simulate AA'BB'");
    let total_int: f64 = tr.iter().map(|t| t.intensity).sum();
    assert!((total_int - 4.0).abs() < 1e-10);

    // Exact centrosymmetry around midpoint.
    let nu_a = da * field;
    let nu_b = db * field;
    let nu0 = 0.5 * (nu_a + nu_b);
    for (lo, hi) in tr.iter().zip(tr.iter().rev()) {
        assert!(((lo.freq_hz + hi.freq_hz) - 2.0 * nu0).abs() < 1e-6);
        assert!((lo.intensity - hi.intensity).abs() < 1e-6);
    }

    // Check Pople-Schneider-Bernstein Table 6.13 symmetric quartet (N = J + J')
    // and antisymmetric doubly-degenerate doublet-pair (L = J - J') exact lines.
    let dnu = nu_a - nu_b;
    let n_sum = j_ortho + j_para;
    let l_diff = j_ortho - j_para;
    let r_n = (dnu * dnu + n_sum * n_sum).sqrt();
    let r_l = (dnu * dnu + l_diff * l_diff).sqrt();
    let mut analytical_checks = vec![
        (nu0 + 0.5 * n_sum + 0.5 * r_n, 0.25 * (1.0 - n_sum / r_n)),
        (nu0 + 0.5 * n_sum - 0.5 * r_n, 0.25 * (1.0 + n_sum / r_n)),
        (nu0 - 0.5 * n_sum + 0.5 * r_n, 0.25 * (1.0 + n_sum / r_n)),
        (nu0 - 0.5 * n_sum - 0.5 * r_n, 0.25 * (1.0 - n_sum / r_n)),
    ];
    for &(f_exp, i_exp) in &analytical_checks {
        assert!(
            tr.iter()
                .any(|t| (t.freq_hz - f_exp).abs() < 1e-6 && (t.intensity - i_exp).abs() < 1e-6),
            "missing AA'BB' symmetric line ({f_exp:.6}, {i_exp:.6})"
        );
    }
    analytical_checks.clear();
    let antisym_checks = [
        (nu0 + 0.5 * r_l + 0.5 * l_diff, 0.125 * (1.0 - l_diff / r_l)),
        (nu0 + 0.5 * r_l - 0.5 * l_diff, 0.125 * (1.0 + l_diff / r_l)),
        (nu0 - 0.5 * r_l + 0.5 * l_diff, 0.125 * (1.0 + l_diff / r_l)),
        (nu0 - 0.5 * r_l - 0.5 * l_diff, 0.125 * (1.0 - l_diff / r_l)),
    ];
    for &(f_exp, i_exp) in &antisym_checks {
        let matches: Vec<_> = tr
            .iter()
            .filter(|t| (t.freq_hz - f_exp).abs() < 1e-6 && (t.intensity - i_exp).abs() < 1e-6)
            .collect();
        assert_eq!(
            matches.len(),
            2,
            "expected doubly-degenerate AA'BB' antisymmetric line ({f_exp:.6}, {i_exp:.6})"
        );
    }

    // Noisy mixed pseudo-Voigt AA'BB' fit from perturbed initial parameters.
    let grid = make_grid(7.07, 7.40, 520);
    let ls = QmLineshapeConfig {
        fwhm_hz: 1.20,
        gaussian_fraction: 0.25,
        scale: 1.8,
        baseline_offset: 0.05,
        baseline_slope: -0.02,
    };
    let clean = evaluate_qm_spectrum(&grid, &tr, field, &ls);
    let noisy = add_snr_noise(&clean, 120.0, 404);
    let init = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ha", 7.354),
            QmSpin::new("Ha'", 7.354),
            QmSpin::new("Hb", 7.116),
            QmSpin::new("Hb'", 7.116),
        ],
        couplings: vec![
            QmCoupling::new(0, 2, 7.80),
            QmCoupling::new(1, 3, 7.80),
            QmCoupling::new(0, 3, 0.60),
            QmCoupling::new(1, 2, 0.60),
            QmCoupling::new(0, 1, 2.50),
            QmCoupling::new(2, 3, 2.50),
        ],
        field_mhz: field,
    };
    let fit = fit_qm_multiplet(
        &grid,
        &noisy,
        &init,
        &QmLineshapeConfig {
            fwhm_hz: 1.5,
            gaussian_fraction: 0.0,
            ..QmLineshapeConfig::default()
        },
        &QmFitConfig {
            fit_gaussian_fraction: true,
            max_iters: 100,
            ..QmFitConfig::default()
        },
    )
    .expect("fit AA'BB'");
    // Symmetry-averaged AA'BB' coupling invariants (J_ortho = (J_02+J_13)/2, J_para = (J_03+J_12)/2,
    // N = J_ortho+J_para, L = J_ortho-J_para, J_AA', J_BB') avoid the zero-gradient (J_02 - J_13)
    // symmetry-breaking null direction at exact magnetic-equivalence degeneracy.
    assert!(fit.r_squared >= 0.995);
    for (idx, (&exp_ppm, spin)) in [da, da, db, db]
        .iter()
        .zip(fit.fitted_system.spins.iter())
        .enumerate()
    {
        assert!(
            (spin.shift_ppm - exp_ppm).abs() <= 0.005,
            "AA'BB' spin {idx} err > 0.005"
        );
    }
    let cs = &fit.fitted_system.couplings;
    let j_ortho_fit = 0.5 * (cs[0].j_hz + cs[1].j_hz);
    let j_para_fit = 0.5 * (cs[2].j_hz + cs[3].j_hz);
    let j_aa_fit = cs[4].j_hz;
    let j_bb_fit = cs[5].j_hz;
    assert!(
        (j_ortho_fit - j_ortho).abs() <= 0.05,
        "j_ortho={j_ortho_fit}"
    );
    assert!((j_para_fit - j_para).abs() <= 0.05, "j_para={j_para_fit}");
    assert!((j_aa_fit - j_meta).abs() <= 0.05, "j_aa={j_aa_fit}");
    assert!((j_bb_fit - j_meta).abs() <= 0.05, "j_bb={j_bb_fit}");
    assert!(((j_ortho_fit + j_para_fit) - (j_ortho + j_para)).abs() <= 0.05);
    assert!(((j_ortho_fit - j_para_fit) - (j_ortho - j_para)).abs() <= 0.05);
}

#[test]
fn bench_strongly_coupled_abc_negative_geminal_2j_recovery() {
    // Two strongly coupled 3-spin ABC benchmarks covering negative geminal 2J = -12.40 Hz and -16.20 Hz
    // recovered from wrong positive initial guesses under realistic SNR=80 and mixed pseudo-Voigt.
    let cases = [
        (
            "ABC -12.40 Hz",
            400.0_f64,
            [4.180_f64, 4.115, 4.038],
            [-12.40_f64, 6.80, 10.20],
            [4.185_f64, 4.110, 4.043],
            [11.40_f64, 7.30, 9.70],
            1.25_f64,
            0.30_f64,
            3.93_f64,
            4.28_f64,
            505_u64,
        ),
        (
            "ABC -16.20 Hz",
            500.0_f64,
            [3.842_f64, 3.788, 3.714],
            [-16.20_f64, 4.65, 11.15],
            [3.846_f64, 3.784, 3.719],
            [15.10_f64, 5.10, 10.60],
            1.15_f64,
            0.20_f64,
            3.62_f64,
            3.95_f64,
            606_u64,
        ),
    ];

    for (name, field, true_shifts, true_j, init_shifts, init_j, fwhm, eta, lo_ppm, hi_ppm, seed) in
        cases
    {
        let true_sys = QmSpinSystem {
            spins: vec![
                QmSpin::new("Ha", true_shifts[0]),
                QmSpin::new("Hb", true_shifts[1]),
                QmSpin::new("Hc", true_shifts[2]),
            ],
            couplings: vec![
                QmCoupling::new(0, 1, true_j[0]),
                QmCoupling::new(0, 2, true_j[1]),
                QmCoupling::new(1, 2, true_j[2]),
            ],
            field_mhz: field,
        };
        let tr = simulate_qm_transitions(&true_sys, 1e-7).expect("simulate ABC");
        let ls = QmLineshapeConfig {
            fwhm_hz: fwhm,
            gaussian_fraction: eta,
            scale: 3.0,
            baseline_offset: 0.05,
            baseline_slope: -0.02,
        };
        let grid = make_grid(lo_ppm, hi_ppm, 540);
        let clean = evaluate_qm_spectrum(&grid, &tr, field, &ls);
        let noisy = add_snr_noise(&clean, 110.0, seed);

        let wrong_init = QmSpinSystem {
            spins: vec![
                QmSpin::new("Ha", init_shifts[0]),
                QmSpin::new("Hb", init_shifts[1]),
                QmSpin::new("Hc", init_shifts[2]),
            ],
            couplings: vec![
                QmCoupling::new(0, 1, init_j[0]),
                QmCoupling::new(0, 2, init_j[1]),
                QmCoupling::new(1, 2, init_j[2]),
            ],
            field_mhz: field,
        };
        let t0 = Instant::now();
        let fit = fit_qm_multiplet(
            &grid,
            &noisy,
            &wrong_init,
            &QmLineshapeConfig {
                fwhm_hz: 1.55,
                gaussian_fraction: 0.10,
                ..QmLineshapeConfig::default()
            },
            &QmFitConfig {
                fit_gaussian_fraction: true,
                max_iters: 100,
                ..QmFitConfig::default()
            },
        )
        .expect("fit ABC");
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(
            elapsed_ms < 5000.0,
            "{name} fit exceeded 5000 ms runtime bound: {elapsed_ms:.1} ms"
        );
        assert!(fit.sign_flips_tested > 0);
        // Because an isolated isotropic NMR Hamiltonian is strictly invariant under global
        // reversal of all J -> -J (determining relative signs only), align the single global
        // sign bit to the physical vicinal 3J > 0 reference before verifying J_ij <= 0.05 Hz.
        let global_sign = if fit.fitted_system.couplings[2].j_hz < 0.0 {
            -1.0
        } else {
            1.0
        };
        let aligned_couplings: Vec<f64> = fit
            .fitted_system
            .couplings
            .iter()
            .map(|c| c.j_hz * global_sign)
            .collect();
        assert!(fit.r_squared >= 0.995);
        for (idx, (&exp_ppm, sp)) in true_shifts
            .iter()
            .zip(fit.fitted_system.spins.iter())
            .enumerate()
        {
            assert!(
                (sp.shift_ppm - exp_ppm).abs() <= 0.005,
                "{name}: spin {idx} shift={} vs {exp_ppm}",
                sp.shift_ppm
            );
        }
        for (idx, (&exp_j, &got_j)) in true_j.iter().zip(aligned_couplings.iter()).enumerate() {
            assert!(
                (got_j - exp_j).abs() <= 0.05,
                "{name}: coupling {idx} aligned J={got_j:+.4} vs {exp_j:+.4}"
            );
        }
        // Explicitly verify that the geminal 2J has OPPOSITE sign to both vicinal 3J couplings.
        let raw_j = &fit.fitted_system.couplings;
        assert!(
            raw_j[0].j_hz * raw_j[1].j_hz < 0.0 && raw_j[0].j_hz * raw_j[2].j_hz < 0.0,
            "{name}: relative sign of geminal 2J must oppose vicinal 3J: {:?}",
            raw_j.iter().map(|c| c.j_hz).collect::<Vec<_>>()
        );
    }

    // Verify exact global sign-inversion symmetry of an isolated isotropic 3-spin Hamiltonian:
    // reversing all J_ij -> -J_ij simultaneously yields an indistinguishable spectrum (< 1e-12).
    let sys_pos_ref = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ha", 4.180),
            QmSpin::new("Hb", 4.115),
            QmSpin::new("Hc", 4.038),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, -12.40),
            QmCoupling::new(0, 2, 6.80),
            QmCoupling::new(1, 2, 10.20),
        ],
        field_mhz: 400.0,
    };
    let sys_neg_twin = QmSpinSystem {
        spins: sys_pos_ref.spins.clone(),
        couplings: sys_pos_ref
            .couplings
            .iter()
            .map(|c| QmCoupling::new(c.spin_i, c.spin_j, -c.j_hz))
            .collect(),
        field_mhz: 400.0,
    };
    let sym_grid = make_grid(3.93, 4.28, 400);
    let sym_ls = QmLineshapeConfig::default();
    let spec_a = evaluate_qm_spectrum(
        &sym_grid,
        &simulate_qm_transitions(&sys_pos_ref, 1e-9).expect("ref"),
        400.0,
        &sym_ls,
    );
    let spec_b = evaluate_qm_spectrum(
        &sym_grid,
        &simulate_qm_transitions(&sys_neg_twin, 1e-9).expect("twin"),
        400.0,
        &sym_ls,
    );
    let max_sym_diff = spec_a
        .iter()
        .zip(spec_b.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_sym_diff < 1e-12,
        "global J -> -J symmetry broken: max_diff={max_sym_diff:.3e}"
    );
}

#[test]
fn bench_4spin_abxy_negative_2j_and_long_range_4j_recovery() {
    // 4-spin strongly coupled ABXY motif with BOTH negative geminal 2J (-7.76 Hz)
    // and negative long-range 4J (-0.30 Hz) recovered from wrong positive initial guesses
    // under realistic SNR and mixed pseudo-Voigt lineshape.
    let field = 500.0;
    let true_shifts = [4.480, 4.455, 4.502, 4.432];
    let true_j = [-7.76, 10.16, 2.87, -0.30];
    let true_sys = QmSpinSystem {
        spins: vec![
            QmSpin::new("C4a", true_shifts[0]),
            QmSpin::new("C4b", true_shifts[1]),
            QmSpin::new("C3a", true_shifts[2]),
            QmSpin::new("C3b", true_shifts[3]),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, true_j[0]),
            QmCoupling::new(0, 2, true_j[1]),
            QmCoupling::new(0, 3, true_j[2]),
            QmCoupling::new(1, 3, true_j[3]),
        ],
        field_mhz: field,
    };
    let tr = simulate_qm_transitions(&true_sys, 1e-7).expect("simulate ABXY");
    let ls = QmLineshapeConfig {
        fwhm_hz: 1.05,
        gaussian_fraction: 0.20,
        scale: 2.4,
        baseline_offset: 0.04,
        baseline_slope: 0.015,
    };
    let grid = make_grid(4.38, 4.55, 560);
    let clean = evaluate_qm_spectrum(&grid, &tr, field, &ls);
    let noisy = add_snr_noise(&clean, 100.0, 707);

    let wrong_init = QmSpinSystem {
        spins: vec![
            QmSpin::new("C4a", 4.483),
            QmSpin::new("C4b", 4.452),
            QmSpin::new("C3a", 4.505),
            QmSpin::new("C3b", 4.429),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, 7.50), // Wrong positive geminal 2J!
            QmCoupling::new(0, 2, 9.80),
            QmCoupling::new(0, 3, 3.10),
            QmCoupling::new(1, 3, 0.35), // Wrong positive long-range 4J!
        ],
        field_mhz: field,
    };

    let t0 = Instant::now();
    let fit = fit_qm_multiplet(
        &grid,
        &noisy,
        &wrong_init,
        &QmLineshapeConfig {
            fwhm_hz: 1.35,
            gaussian_fraction: 0.0,
            ..QmLineshapeConfig::default()
        },
        &QmFitConfig {
            fit_gaussian_fraction: true,
            max_iters: 100,
            ..QmFitConfig::default()
        },
    )
    .expect("fit 4-spin ABXY");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(
        elapsed_ms < 10_000.0,
        "ABXY fit exceeded 10 s runtime bound: {elapsed_ms:.1} ms"
    );
    assert!(fit.sign_flips_tested > 0);
    assert_fit_recovered(
        "4-spin ABXY (-7.76 & -0.30 Hz)",
        &fit,
        &true_shifts,
        &true_j,
        0.005,
        0.05,
        0.995,
    );
}

#[test]
fn bench_intensity_conservation_and_runtime_bounds() {
    // Verify sum(I) == N_active across N = 1..=MAX_QM_SPINS (10) for both all-active
    // and mixed active/passive spin systems, with release-mode simulation runtime bounds.
    let mut total_sim_ms = 0.0_f64;
    for n in 1..=MAX_QM_SPINS {
        // All-active chain
        let spins_all: Vec<QmSpin> = (0..n)
            .map(|i| QmSpin::new(format!("H{}", i + 1), 3.10 + 0.035 * (i as f64)))
            .collect();
        let couplings: Vec<QmCoupling> = (0..(n - 1))
            .map(|i| QmCoupling::new(i, i + 1, if i % 2 == 0 { -12.4 } else { 7.8 }))
            .collect();
        let sys_all = QmSpinSystem {
            spins: spins_all,
            couplings: couplings.clone(),
            field_mhz: 600.0,
        };
        let t0 = Instant::now();
        let tr_all = simulate_qm_transitions(&sys_all, 0.0).expect("simulate all-active");
        total_sim_ms += t0.elapsed().as_secs_f64() * 1000.0;
        let sum_all: f64 = tr_all.iter().map(|t| t.intensity).sum();
        assert!(
            (sum_all - (n as f64)).abs() < 1e-9,
            "n={n} all-active sum {sum_all} != {n}"
        );
        assert!(tr_all
            .iter()
            .all(|t| t.freq_hz.is_finite() && t.intensity.is_finite() && t.intensity >= 0.0));

        // Mixed active/passive (last spin passive whenever n >= 2)
        if n >= 2 {
            let mut spins_mix = sys_all.spins.clone();
            spins_mix[n - 1].active = false;
            let n_active = (n - 1) as f64;
            let sys_mix = QmSpinSystem {
                spins: spins_mix,
                couplings,
                field_mhz: 600.0,
            };
            let tr_mix = simulate_qm_transitions(&sys_mix, 0.0).expect("simulate passive");
            let sum_mix: f64 = tr_mix.iter().map(|t| t.intensity).sum();
            assert!(
                (sum_mix - n_active).abs() < 1e-9,
                "n={n} mixed sum {sum_mix} != {n_active}"
            );
        }
    }
    assert!(
        total_sim_ms < 5000.0,
        "N=1..=10 cumulative simulation exceeded 5000 ms: {total_sim_ms:.1} ms"
    );
}

#[test]
fn bench_cross_seed_stability_aabb_ab2_and_global_sign_gauge() {
    // Regression guard for rank-deficient symmetric systems (AA'BB', AB2) and global J -> -J
    // sign-gauge canonicalization under multiple noise seeds and tiny initial asymmetries.
    let field = 400.0;
    let aabb = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ha", 7.350),
            QmSpin::new("Ha'", 7.350),
            QmSpin::new("Hb", 7.120),
            QmSpin::new("Hb'", 7.120),
        ],
        couplings: vec![
            QmCoupling::new(0, 2, 8.40),
            QmCoupling::new(1, 3, 8.40),
            QmCoupling::new(0, 3, 0.40),
            QmCoupling::new(1, 2, 0.40),
            QmCoupling::new(0, 1, 2.20),
            QmCoupling::new(2, 3, 2.20),
        ],
        field_mhz: field,
    };
    let tr_aabb = simulate_qm_transitions(&aabb, 1e-9).expect("AA'BB'");
    let grid_aabb = make_grid(7.07, 7.40, 520);
    let ls = QmLineshapeConfig {
        fwhm_hz: 1.20,
        gaussian_fraction: 0.25,
        scale: 1.8,
        baseline_offset: 0.05,
        baseline_slope: -0.02,
    };
    let clean_aabb = evaluate_qm_spectrum(&grid_aabb, &tr_aabb, field, &ls);
    for seed in 404..409 {
        let noisy = add_snr_noise(&clean_aabb, 120.0, seed);
        let asym_eps = ((seed - 404) as f64) * 1e-5;
        let init = QmSpinSystem {
            spins: vec![
                QmSpin::new("Ha", 7.354 + asym_eps),
                QmSpin::new("Ha'", 7.354 - asym_eps),
                QmSpin::new("Hb", 7.116 - asym_eps),
                QmSpin::new("Hb'", 7.116 + asym_eps),
            ],
            couplings: vec![
                QmCoupling::new(0, 2, 7.80),
                QmCoupling::new(1, 3, 7.80),
                QmCoupling::new(0, 3, 0.60),
                QmCoupling::new(1, 2, 0.60),
                QmCoupling::new(0, 1, 2.50),
                QmCoupling::new(2, 3, 2.50),
            ],
            field_mhz: field,
        };
        let fit = fit_qm_multiplet(
            &grid_aabb,
            &noisy,
            &init,
            &QmLineshapeConfig {
                fwhm_hz: 1.5,
                gaussian_fraction: 0.0,
                ..QmLineshapeConfig::default()
            },
            &QmFitConfig {
                fit_gaussian_fraction: true,
                max_iters: 100,
                ..QmFitConfig::default()
            },
        )
        .expect("multi-seed AA'BB' fit");
        assert!(
            fit.r_squared >= 0.995,
            "AA'BB' seed {seed} failed R^2: {}",
            fit.r_squared
        );
        let cs = &fit.fitted_system.couplings;
        let j_ortho = 0.5 * (cs[0].j_hz + cs[1].j_hz);
        let j_para = 0.5 * (cs[2].j_hz + cs[3].j_hz);
        assert!(
            (j_ortho - 8.40).abs() <= 0.05,
            "seed {seed} j_ortho={j_ortho}"
        );
        assert!((j_para - 0.40).abs() <= 0.05, "seed {seed} j_para={j_para}");
    }

    // ABX passive-X with both positive and negative global sign initializations must preserve
    // relative signs cleanly while anchoring to the majority initial global sign.
    let abx_passive = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ha", 4.320),
            QmSpin::new("Hb", 4.260),
            QmSpin::passive("X", 180.0),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, -12.40),
            QmCoupling::new(0, 2, 8.40),
            QmCoupling::new(1, 2, -2.80),
        ],
        field_mhz: 500.0,
    };
    let tr_abx = simulate_qm_transitions(&abx_passive, 1e-6).expect("ABX");
    let grid_abx = make_grid(4.21, 4.37, 360);
    let clean_abx = evaluate_qm_spectrum(&grid_abx, &tr_abx, 500.0, &ls);
    for seed in 304..308 {
        let noisy = add_snr_noise(&clean_abx, 120.0, seed);
        let init = QmSpinSystem {
            spins: abx_passive.spins.clone(),
            couplings: vec![
                QmCoupling::new(0, 1, -11.90),
                QmCoupling::new(0, 2, 7.90),
                QmCoupling::new(1, 2, 2.80),
            ],
            field_mhz: 500.0,
        };
        let fit = fit_qm_multiplet(
            &grid_abx,
            &noisy,
            &init,
            &QmLineshapeConfig {
                fwhm_hz: 1.5,
                gaussian_fraction: 0.10,
                ..QmLineshapeConfig::default()
            },
            &QmFitConfig {
                fit_shifts: false,
                fit_gaussian_fraction: true,
                max_iters: 100,
                ..QmFitConfig::default()
            },
        )
        .expect("multi-seed ABX passive fit");
        assert!(fit.r_squared >= 0.995, "seed {seed} R2={}", fit.r_squared);
        assert!(
            (fit.fitted_system.couplings[0].j_hz.abs() - 12.40).abs() <= 0.05,
            "seed {seed} |J_AB|={:.4}",
            fit.fitted_system.couplings[0].j_hz.abs()
        );
        assert_eq!(
            fit.coupling_sign_status[0],
            CouplingSignStatus::Undetermined,
            "seed {seed} J_AB sign must be Undetermined in passive ABX"
        );
        assert_eq!(
            fit.coupling_sign_status[1..=2],
            [
                CouplingSignStatus::GaugeRelative,
                CouplingSignStatus::GaugeRelative
            ]
        );
        assert!((fit.fitted_system.couplings[1].j_hz - 8.40).abs() <= 0.05);
        assert!((fit.fitted_system.couplings[2].j_hz - (-2.80)).abs() <= 0.05);
    }
}
