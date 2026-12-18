//! Integration and verification tests for `nmr_core::qm_multiplet` (`T30.1`).
//!
//! Verifies analytical Pople-Schneider-Bernstein AB/AB2/AA'BB' eigenvalues and intensities,
//! Householder+QL eigenvector orthogonality, negative geminal ^2J sign recovery via
//! VarPro Levenberg-Marquardt in 3-spin ABC and 4-spin ABXY strongly coupled systems,
//! scaling to N = 10 spins, and fail-closed validation guards.

use nmr_core::qm_multiplet::{
    evaluate_qm_spectrum, fit_qm_multiplet, format_se_display_hz, format_se_display_ppm,
    format_se_sigfigs, simulate_qm_transitions, symmetric_eigen_householder_ql, CouplingSignStatus,
    QmCoupling, QmFitConfig, QmLineshapeConfig, QmSpin, QmSpinSystem, QmStopReason, MAX_QM_SPINS,
};

#[test]
fn test_householder_ql_orthogonality_and_residual() {
    // Test multiple dimensions including n=2 fast path and larger dense symmetric matrices.
    for n in [1usize, 2, 3, 6, 12] {
        let mut a = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in i..n {
                let v = if i == j {
                    ((i as f64) * 1.7 + 1.0).sin() * 20.0
                } else {
                    (((i * 7 + j * 13) as f64) * 0.9).cos() * 4.5
                };
                a[i * n + j] = v;
                a[j * n + i] = v;
            }
        }
        let (evals, evecs) = symmetric_eigen_householder_ql(&a, n).expect("eigen");
        assert_eq!(evals.len(), n);
        assert_eq!(evecs.len(), n * n);

        // Ascending eigenvalue order.
        for w in evals.windows(2) {
            assert!(w[0] <= w[1] + 1e-12);
        }

        // Check V^T * V == I_n.
        for c1 in 0..n {
            for c2 in 0..n {
                let dot: f64 = (0..n).map(|r| evecs[r * n + c1] * evecs[r * n + c2]).sum();
                let expected = if c1 == c2 { 1.0 } else { 0.0 };
                assert!(
                    (dot - expected).abs() < 1e-11,
                    "n={n} orthogonality error ({c1},{c2}): {dot} vs {expected}"
                );
            }
        }

        // Check ||A * v_c - lambda_c * v_c|| < 1e-10.
        for c in 0..n {
            for r in 0..n {
                let av: f64 = (0..n).map(|k| a[r * n + k] * evecs[k * n + c]).sum();
                let lv = evals[c] * evecs[r * n + c];
                assert!(
                    (av - lv).abs() < 1e-10,
                    "n={n} residual at ({r},{c}): {av} vs {lv}"
                );
            }
        }
    }
}

#[test]
fn test_ab_exact_analytical_frequencies_and_roofing_intensities() {
    let field = 500.0;
    for (da_ppm, db_ppm, j_hz) in [
        (4.20, 4.16, 12.0),   // Strong AB: dnu = 20 Hz, J = 12 Hz
        (4.10, 4.00, 7.5),    // Intermediate AB: dnu = 50 Hz, J = 7.5 Hz
        (7.20, 7.185, -14.0), // Strong AB with negative geminal J
    ] {
        let sys = QmSpinSystem {
            spins: vec![QmSpin::new("Ha", da_ppm), QmSpin::new("Hb", db_ppm)],
            couplings: vec![QmCoupling::new(0, 1, j_hz)],
            field_mhz: field,
        };
        let tr = simulate_qm_transitions(&sys, 1e-12).expect("simulate AB");
        assert_eq!(tr.len(), 4, "AB system must have exactly 4 transitions");

        let total_int: f64 = tr.iter().map(|t| t.intensity).sum();
        assert!(
            (total_int - 2.0).abs() < 1e-11,
            "AB total intensity must equal 2.0, got {total_int}"
        );

        let nu_a = da_ppm * field;
        let nu_b = db_ppm * field;
        let mid = 0.5 * (nu_a + nu_b);
        let dnu = (nu_a - nu_b).abs();
        let c_val = 0.5 * (dnu * dnu + j_hz * j_hz).sqrt();
        let sin_2t = j_hz.abs() / (2.0 * c_val);
        let j_abs = j_hz.abs();

        // Exact AB eigenvalues sorted descending by frequency (Pople, Schneider & Bernstein Ch. 6).
        let mut expected = [
            (mid + c_val + 0.5 * j_abs, 0.5 * (1.0 - sin_2t)),
            (mid + c_val - 0.5 * j_abs, 0.5 * (1.0 + sin_2t)),
            (mid - c_val + 0.5 * j_abs, 0.5 * (1.0 + sin_2t)),
            (mid - c_val - 0.5 * j_abs, 0.5 * (1.0 - sin_2t)),
        ];
        expected.sort_by(|a, b| b.0.total_cmp(&a.0));

        for (obs, (exp_f, exp_i)) in tr.iter().zip(expected.iter()) {
            assert!(
                (obs.freq_hz - exp_f).abs() < 1e-6,
                "AB frequency mismatch: {} vs {}",
                obs.freq_hz,
                exp_f
            );
            assert!(
                (obs.intensity - exp_i).abs() < 1e-6,
                "AB intensity mismatch: {} vs {}",
                obs.intensity,
                exp_i
            );
        }
    }
}

#[test]
fn test_ab2_and_aabb_symmetry_and_total_intensity() {
    // 1. Strongly coupled AB2 (spin 0 coupled to magnetically equivalent spins 1, 2)
    let ab2 = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ha", 4.50),
            QmSpin::new("Hb1", 4.46),
            QmSpin::new("Hb2", 4.46),
        ],
        couplings: vec![QmCoupling::new(0, 1, 7.2), QmCoupling::new(0, 2, 7.2)],
        field_mhz: 400.0,
    };
    let tr_ab2 = simulate_qm_transitions(&ab2, 1e-9).expect("simulate AB2");
    assert_eq!(
        tr_ab2.len(),
        9,
        "AB2 without J_bb symmetry has 9 visible allowed/combo lines (when combo > 1e-9)"
    );
    let sum_ab2: f64 = tr_ab2.iter().map(|t| t.intensity).sum();
    assert!((sum_ab2 - 3.0).abs() < 1e-10);

    // 2. AA'BB' para-disubstituted aromatic ring (4 spins)
    let aabb = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ha", 7.35),
            QmSpin::new("Ha'", 7.35),
            QmSpin::new("Hb", 7.12),
            QmSpin::new("Hb'", 7.12),
        ],
        couplings: vec![
            QmCoupling::new(0, 2, 8.4), // ortho
            QmCoupling::new(1, 3, 8.4), // ortho
            QmCoupling::new(0, 3, 0.4), // para
            QmCoupling::new(1, 2, 0.4), // para
            QmCoupling::new(0, 1, 2.2), // meta AA'
            QmCoupling::new(2, 3, 2.2), // meta BB'
        ],
        field_mhz: 400.0,
    };
    let tr_aabb = simulate_qm_transitions(&aabb, 1e-9).expect("simulate AA'BB'");
    let sum_aabb: f64 = tr_aabb.iter().map(|t| t.intensity).sum();
    assert!(
        (sum_aabb - 4.0).abs() < 1e-10,
        "AA'BB' total intensity must equal 4.0, got {sum_aabb}"
    );
    // Centrosymmetric AA'BB' transition pattern around midpoint
    let mid_ppm = 0.5 * (7.35 + 7.12);
    let first = tr_aabb.first().unwrap();
    let last = tr_aabb.last().unwrap();
    assert!(((first.shift_ppm + last.shift_ppm) - 2.0 * mid_ppm).abs() < 1e-6);
    assert!((first.intensity - last.intensity).abs() < 1e-6);
}

#[test]
fn test_negative_geminal_j2_sign_recovery_3spin_and_4spin_abxy() {
    // 1. Strongly coupled 3-spin ABC system with opposite geminal/vicinal signs:
    // J_01 = -13.2 Hz (geminal ^2J), J_02 = +6.4 Hz, J_12 = +10.8 Hz.
    let field = 400.0;
    let true_3 = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ha", 4.18),
            QmSpin::new("Hb", 4.11),
            QmSpin::new("Hc", 4.03),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, -13.2),
            QmCoupling::new(0, 2, 6.4),
            QmCoupling::new(1, 2, 10.8),
        ],
        field_mhz: field,
    };
    let true_tr3 = simulate_qm_transitions(&true_3, 1e-7).expect("true ABC");
    let true_ls3 = QmLineshapeConfig {
        fwhm_hz: 1.25,
        gaussian_fraction: 0.0,
        scale: 3.5,
        baseline_offset: 0.04,
        baseline_slope: 0.0,
    };
    let n_pts = 480usize;
    let ppm_grid3: Vec<f64> = (0..n_pts)
        .map(|i| 3.92 + (0.37 * (i as f64)) / ((n_pts - 1) as f64))
        .collect();
    let obs3 = evaluate_qm_spectrum(&ppm_grid3, &true_tr3, field, &true_ls3);

    // Start from perturbed shifts AND deliberately wrong POSITIVE geminal ^2J = +11.5 Hz!
    let wrong_init3 = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ha", 4.186),
            QmSpin::new("Hb", 4.104),
            QmSpin::new("Hc", 4.036),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, 11.5), // Wrong positive sign!
            QmCoupling::new(0, 2, 7.2),
            QmCoupling::new(1, 2, 10.0),
        ],
        field_mhz: field,
    };
    let init_ls3 = QmLineshapeConfig {
        fwhm_hz: 1.6,
        gaussian_fraction: 0.0,
        scale: 1.0,
        baseline_offset: 0.0,
        baseline_slope: 0.0,
    };
    let cfg = QmFitConfig::default();
    let fit3 = fit_qm_multiplet(&ppm_grid3, &obs3, &wrong_init3, &init_ls3, &cfg)
        .expect("fit 3-spin ABC signed J");

    assert!(fit3.sign_flips_tested > 0);
    assert!(
        fit3.r_squared > 0.9999,
        "expected near-exact R^2 on 3-spin ABC, got {}",
        fit3.r_squared
    );
    assert!(
        (fit3.fitted_system.couplings[0].j_hz - (-13.2)).abs() < 0.05,
        "expected negative J_01 ~ -13.2 Hz, got {}",
        fit3.fitted_system.couplings[0].j_hz
    );
    assert!((fit3.fitted_system.couplings[1].j_hz - 6.4).abs() < 0.05);
    assert!((fit3.fitted_system.couplings[2].j_hz - 10.8).abs() < 0.05);
    assert!((fit3.lineshape.fwhm_hz - 1.25).abs() < 0.03);
    assert!((fit3.lineshape.scale - 3.5).abs() < 0.05);

    // 2. Strongly coupled 4-spin ABXY motif inspired by bicyclic CH2-CH-CH system with
    // both negative geminal ^2J = -7.76 Hz and negative long-range ^4J = -0.30 Hz.
    let field4 = 500.0;
    let true_4 = QmSpinSystem {
        spins: vec![
            QmSpin::new("C4a", 4.480),
            QmSpin::new("C4b", 4.455),
            QmSpin::new("C3a", 4.502),
            QmSpin::new("C3b", 4.432),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, -7.76),
            QmCoupling::new(0, 2, 10.16),
            QmCoupling::new(0, 3, 2.87),
            QmCoupling::new(1, 3, -0.30),
        ],
        field_mhz: field4,
    };
    let tr4 = simulate_qm_transitions(&true_4, 1e-7).expect("simulate 4-spin ABXY");
    let ls4 = QmLineshapeConfig {
        fwhm_hz: 1.10,
        gaussian_fraction: 0.15,
        scale: 2.2,
        baseline_offset: 0.02,
        baseline_slope: 0.0,
    };
    let n4 = 520usize;
    let grid4: Vec<f64> = (0..n4)
        .map(|i| 4.38 + (0.17 * (i as f64)) / ((n4 - 1) as f64))
        .collect();
    let obs4 = evaluate_qm_spectrum(&grid4, &tr4, field4, &ls4);

    let wrong_init4 = QmSpinSystem {
        spins: vec![
            QmSpin::new("C4a", 4.483),
            QmSpin::new("C4b", 4.452),
            QmSpin::new("C3a", 4.505),
            QmSpin::new("C3b", 4.429),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, 7.50), // Wrong positive geminal sign!
            QmCoupling::new(0, 2, 9.80),
            QmCoupling::new(0, 3, 3.10),
            QmCoupling::new(1, 3, 0.35),
        ],
        field_mhz: field4,
    };
    let init_ls4 = QmLineshapeConfig {
        fwhm_hz: 1.35,
        gaussian_fraction: 0.15,
        scale: 1.0,
        baseline_offset: 0.0,
        baseline_slope: 0.0,
    };
    let fit4 = fit_qm_multiplet(&grid4, &obs4, &wrong_init4, &init_ls4, &cfg)
        .expect("fit 4-spin ABXY signed J");

    assert!(
        fit4.r_squared > 0.9998,
        "4-spin ABXY fit R^2={}, nrms={}",
        fit4.r_squared,
        fit4.normalized_rms
    );
    assert!(
        fit4.fitted_system.couplings[0].j_hz < -7.5
            && (fit4.fitted_system.couplings[0].j_hz - (-7.76)).abs() < 0.15,
        "failed to recover negative J_01=-7.76 Hz, got {}",
        fit4.fitted_system.couplings[0].j_hz
    );
    assert!(fit4
        .param_std_errors
        .shift_ppm_se
        .iter()
        .all(|s| s.is_finite()));
    assert!(fit4
        .param_std_errors
        .coupling_hz_se
        .iter()
        .all(|s| s.is_finite()));
}

#[test]
fn test_8spin_and_10spin_mz_block_scaling_and_intensity_conservation() {
    for n in [8usize, MAX_QM_SPINS] {
        let spins: Vec<QmSpin> = (0..n)
            .map(|i| QmSpin::new(format!("H{}", i + 1), 3.0 + 0.04 * (i as f64)))
            .collect();
        let couplings: Vec<QmCoupling> = (0..(n - 1))
            .map(|i| QmCoupling::new(i, i + 1, if i % 2 == 0 { -12.0 } else { 7.5 }))
            .collect();
        let sys = QmSpinSystem {
            spins,
            couplings,
            field_mhz: 600.0,
        };
        let tr = simulate_qm_transitions(&sys, 0.0).expect("simulate up to MAX_QM_SPINS");
        assert!(!tr.is_empty());
        assert!(tr
            .iter()
            .all(|t| t.freq_hz.is_finite() && t.intensity.is_finite() && t.intensity >= 0.0));
        let sum_int: f64 = tr.iter().map(|t| t.intensity).sum();
        assert!(
            (sum_int - (n as f64)).abs() < 1e-9,
            "n={n}: exact total intensity {sum_int} != {n}"
        );
        let tr_pruned = simulate_qm_transitions(&sys, 1e-6).expect("pruned N=10 transitions");
        let pruned_sum: f64 = tr_pruned.iter().map(|t| t.intensity).sum();
        assert!(pruned_sum > (n as f64) * 0.999);
    }
}

#[test]
fn test_qm_multiplet_fail_closed_validation() {
    // 0 spins rejected
    let s0 = QmSpinSystem {
        spins: vec![],
        couplings: vec![],
        field_mhz: 500.0,
    };
    assert!(simulate_qm_transitions(&s0, 1e-6).is_err());

    // > MAX_QM_SPINS (11) rejected
    let s11 = QmSpinSystem {
        spins: (0..(MAX_QM_SPINS + 1))
            .map(|i| QmSpin::new(format!("H{i}"), 1.0 + 0.1 * (i as f64)))
            .collect(),
        couplings: vec![],
        field_mhz: 500.0,
    };
    assert!(simulate_qm_transitions(&s11, 1e-6).is_err());

    // Duplicate coupling pair rejected
    let s_dup = QmSpinSystem {
        spins: vec![QmSpin::new("Ha", 4.0), QmSpin::new("Hb", 4.2)],
        couplings: vec![QmCoupling::new(0, 1, 7.0), QmCoupling::new(1, 0, 7.0)],
        field_mhz: 500.0,
    };
    assert!(s_dup.validate().is_err());

    // NaN shift & negative field rejected
    let s_nan = QmSpinSystem {
        spins: vec![QmSpin::new("Ha", f64::NAN)],
        couplings: vec![],
        field_mhz: 500.0,
    };
    assert!(s_nan.validate().is_err());
    let s_neg_f = QmSpinSystem {
        spins: vec![QmSpin::new("Ha", 2.0)],
        couplings: vec![],
        field_mhz: -400.0,
    };
    assert!(s_neg_f.validate().is_err());

    // Mismatched/too-short fit grid rejected
    let valid_sys = QmSpinSystem {
        spins: vec![QmSpin::new("Ha", 2.0)],
        couplings: vec![],
        field_mhz: 500.0,
    };
    assert!(fit_qm_multiplet(
        &[1.9, 2.0, 2.1],
        &[0.1, 1.0, 0.1],
        &valid_sys,
        &QmLineshapeConfig::default(),
        &QmFitConfig::default()
    )
    .is_err());
    assert!(fit_qm_multiplet(
        &[1.8, 1.9, 2.0, 2.1, 2.2],
        &[0.1, 0.2, f64::INFINITY, 0.2, 0.1],
        &valid_sys,
        &QmLineshapeConfig::default(),
        &QmFitConfig::default()
    )
    .is_err());
}

#[test]
fn test_passive_heteronucleus_secular_only_doublet_and_sign_identifiability_status() {
    // B2: Active 1H at 4.30 ppm coupled to passive heteronucleus X with J = 20.0 Hz @ 400 MHz
    // must produce an exact 1:1 doublet at 4.30 ppm +/- 10.0 Hz regardless of passive X ppm
    // (including inside the observe window: 4.30, 4.34, 4.40, 180.0, -50.0 ppm).
    let field = 400.0;
    let nu0 = 4.30 * field;
    for x_ppm in [4.30, 4.34, 4.40, 180.0, -50.0] {
        let sys = QmSpinSystem {
            spins: vec![QmSpin::new("Ha", 4.30), QmSpin::passive("X", x_ppm)],
            couplings: vec![QmCoupling::new(0, 1, 20.0)],
            field_mhz: field,
        };
        let tr = simulate_qm_transitions(&sys, 1e-9).expect("passive doublet transitions");
        assert_eq!(tr.len(), 2, "x_ppm={x_ppm}: expected clean 2-line doublet");
        assert!(
            (tr[0].freq_hz - (nu0 + 10.0)).abs() < 1e-6,
            "x_ppm={x_ppm}: high freq {} vs {}",
            tr[0].freq_hz,
            nu0 + 10.0
        );
        assert!(
            (tr[1].freq_hz - (nu0 - 10.0)).abs() < 1e-6,
            "x_ppm={x_ppm}: low freq {} vs {}",
            tr[1].freq_hz,
            nu0 - 10.0
        );
        assert!((tr[0].intensity - 0.5).abs() < 1e-6);
        assert!((tr[1].intensity - 0.5).abs() < 1e-6);
    }

    // Passive spin X at 180.0 ppm is excluded from shift optimization even when fit_shifts = true
    // and shift_bounds_ppm defaults to around the 1H window (no --fix-shifts workaround required).
    let sys_fit = QmSpinSystem {
        spins: vec![QmSpin::new("Ha", 4.30), QmSpin::passive("P31", 180.0)],
        couplings: vec![QmCoupling::new(0, 1, 20.0)],
        field_mhz: field,
    };
    let grid: Vec<f64> = (0..201).map(|i| 4.20 + (i as f64) * 0.001).collect();
    let tr_ref = simulate_qm_transitions(&sys_fit, 1e-9).unwrap();
    let obs = evaluate_qm_spectrum(&grid, &tr_ref, field, &QmLineshapeConfig::default());
    let init = QmSpinSystem {
        spins: vec![QmSpin::new("Ha", 4.305), QmSpin::passive("P31", 180.0)],
        couplings: vec![QmCoupling::new(0, 1, 18.0)],
        field_mhz: field,
    };
    let fit = fit_qm_multiplet(
        &grid,
        &obs,
        &init,
        &QmLineshapeConfig::default(),
        &QmFitConfig::default(),
    )
    .expect("passive doublet fit without overriding shift_bounds_ppm");
    assert!((fit.fitted_system.spins[0].shift_ppm - 4.30).abs() < 1e-3);
    assert!((fit.fitted_system.spins[1].shift_ppm - 180.0).abs() < 1e-12);
    assert!((fit.fitted_system.couplings[0].j_hz.abs() - 20.0).abs() < 0.05);
    assert_eq!(
        fit.coupling_sign_status,
        vec![CouplingSignStatus::Undetermined]
    );
    assert!(fit.sign_convention_note.contains("|J|"));

    // B3: Two-spin AB also has a single coupling -> sign Undetermined (`|J|` only).
    let ab = QmSpinSystem {
        spins: vec![QmSpin::new("Ha", 4.25), QmSpin::new("Hb", 4.20)],
        couplings: vec![QmCoupling::new(0, 1, 11.2)],
        field_mhz: 400.0,
    };
    let ab_grid: Vec<f64> = (0..220).map(|i| 4.14 + (i as f64) * 0.0008).collect();
    let ab_tr = simulate_qm_transitions(&ab, 1e-9).unwrap();
    let ab_obs = evaluate_qm_spectrum(&ab_grid, &ab_tr, 400.0, &QmLineshapeConfig::default());
    let ab_fit = fit_qm_multiplet(
        &ab_grid,
        &ab_obs,
        &ab,
        &QmLineshapeConfig::default(),
        &QmFitConfig::default(),
    )
    .expect("AB fit");
    assert_eq!(
        ab_fit.coupling_sign_status,
        vec![CouplingSignStatus::Undetermined]
    );
}

#[test]
fn test_f1_rank_deficient_coupling_reports_ni_while_identifiable_has_finite_se() {
    // F1 / S2: An active spin Ha at 4.30 ppm coupled to two passive spins P1, P2 (J_01=7.5 Hz, J_02=3.0 Hz)
    // plus an unobservable passive-passive coupling J(1, 2) = 5.0 Hz that cannot change the spectrum:
    // J(0, 1) and J(0, 2) must yield finite positive SEs on noisy data, while J(1, 2) MUST be marked
    // unidentifiable (`coupling_se(2) == None`, rendered as "n.i.") instead of masked by a ridge.
    let field = 400.0;
    let grid: Vec<f64> = (0..301).map(|i| 4.22 + (i as f64) * 0.0005).collect();
    let true_sys = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ha", 4.30),
            QmSpin::passive("P1", 1.50),
            QmSpin::passive("P2", 2.10),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, 7.5),
            QmCoupling::new(0, 2, 3.0),
            QmCoupling::new(1, 2, 5.0),
        ],
        field_mhz: field,
    };
    let tr = simulate_qm_transitions(&true_sys, 1e-9).unwrap();
    let mut obs = evaluate_qm_spectrum(&grid, &tr, field, &QmLineshapeConfig::default());
    for (idx, y) in obs.iter_mut().enumerate() {
        *y += (((idx * 73 + 17) % 100) as f64 - 50.0) * 1e-4;
    }

    let fit = fit_qm_multiplet(
        &grid,
        &obs,
        &true_sys,
        &QmLineshapeConfig::default(),
        &QmFitConfig {
            try_sign_flips: false,
            assess_sign_identifiability: false,
            ..QmFitConfig::default()
        },
    )
    .expect("fit with unidentifiable passive-passive coupling");

    assert!(
        fit.param_std_errors
            .shift_se(0)
            .is_some_and(|se| se.is_finite() && se > 0.0),
        "active Ha shift SE should be finite > 0, got {:?}",
        fit.param_std_errors
    );
    assert!(
        fit.param_std_errors
            .coupling_se(0)
            .is_some_and(|se| se.is_finite() && se > 0.0),
        "J(0,1) SE should be finite > 0, got {:?}",
        fit.param_std_errors
    );
    assert!(
        fit.param_std_errors
            .coupling_se(1)
            .is_some_and(|se| se.is_finite() && se > 0.0),
        "J(0,2) SE should be finite > 0, got {:?}",
        fit.param_std_errors
    );
    assert_eq!(
        fit.param_std_errors.coupling_se(2),
        None,
        "passive-passive coupling J(1,2) has zero sensitivity and MUST report None (n.i.), got {:?}",
        fit.param_std_errors
    );
    assert_eq!(fit.param_std_errors.shift_se(1), None);
    assert_eq!(fit.param_std_errors.shift_se(2), None);
}

#[test]
fn test_equivalence_grouped_td_and_first_order_fallback() {
    use nmr_core::qm_multiplet::{fit_first_order_multiplet, MultipletFitModel};

    // Synthesize an aromatic 600 MHz `td` (2 ortho J=7.7 Hz + 1 meta J=1.7 Hz) with active partners
    let field = 600.0;
    let grid: Vec<f64> = (0..401).map(|i| 7.45 + (i as f64) * 0.0005).collect();
    let true_sys = QmSpinSystem {
        spins: vec![
            QmSpin::new("H4", 7.55),
            QmSpin::fixed_active("H5", 7.10),
            QmSpin::fixed_active("H3", 6.94),
            QmSpin::fixed_active("H6", 7.98),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, 7.7).with_group(0),
            QmCoupling::new(0, 2, 7.7).with_group(0),
            QmCoupling::new(0, 3, 1.7).with_group(1),
        ],
        field_mhz: field,
    };
    let tr = simulate_qm_transitions(&true_sys, 1e-8).unwrap();
    let obs = evaluate_qm_spectrum(
        &grid,
        &tr,
        field,
        &QmLineshapeConfig {
            fwhm_hz: 1.15,
            ..QmLineshapeConfig::default()
        },
    );

    let init = QmSpinSystem {
        spins: vec![
            QmSpin::new("H4", 7.552),
            QmSpin::fixed_active("H5", 7.10),
            QmSpin::fixed_active("H3", 6.94),
            QmSpin::fixed_active("H6", 7.98),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, 7.4).with_group(0),
            QmCoupling::new(0, 2, 7.4).with_group(0),
            QmCoupling::new(0, 3, 1.5).with_group(1),
        ],
        field_mhz: field,
    };
    let qm_fit = fit_qm_multiplet(
        &grid,
        &obs,
        &init,
        &QmLineshapeConfig {
            fwhm_hz: 1.3,
            ..QmLineshapeConfig::default()
        },
        &QmFitConfig::default(),
    )
    .expect("equivalence-grouped td QM fit");
    assert_eq!(qm_fit.fit_model, MultipletFitModel::Qm);
    assert!(qm_fit.r_squared >= 0.999, "R2={}", qm_fit.r_squared);
    assert!((qm_fit.fitted_system.couplings[0].j_hz - 7.7).abs() < 0.05);
    assert!((qm_fit.fitted_system.couplings[1].j_hz - 7.7).abs() < 0.05);
    assert!((qm_fit.fitted_system.couplings[2].j_hz - 1.7).abs() < 0.05);

    // Explicit first-order fallback (zero structure)
    let fo_fit = fit_first_order_multiplet(
        &grid,
        &obs,
        field,
        "Sig-B",
        7.552,
        "td",
        &[7.4, 1.5],
        &QmLineshapeConfig {
            fwhm_hz: 1.3,
            ..QmLineshapeConfig::default()
        },
        &QmFitConfig::default(),
    )
    .expect("first-order td fallback fit");
    assert_eq!(fo_fit.fit_model, MultipletFitModel::FirstOrder);
    assert_eq!(fo_fit.fitted_system.spins.len(), 1);
    assert!(fo_fit.fitted_system.couplings.is_empty());
    assert_eq!(fo_fit.first_order_couplings.len(), 2);
    assert!(fo_fit.r_squared >= 0.999, "fo R2={}", fo_fit.r_squared);
    assert!((fo_fit.first_order_couplings[0].j_hz - 7.7).abs() < 0.05);
    assert!((fo_fit.first_order_couplings[1].j_hz - 1.7).abs() < 0.05);
}

#[test]
fn test_f9_format_se_sigfigs_and_f10_stop_reason() {
    assert_eq!(format_se_sigfigs(0.0), "n.i.");
    assert_eq!(format_se_sigfigs(-1e-3), "n.i.");
    assert_eq!(format_se_sigfigs(f64::NAN), "n.i.");
    assert_eq!(format_se_sigfigs(f64::INFINITY), "n.i.");
    assert_eq!(format_se_sigfigs(0.012), "0.012");
    assert_eq!(format_se_sigfigs(0.0031), "0.0031");
    assert_eq!(format_se_sigfigs(0.00996), "0.010");
    assert_eq!(format_se_sigfigs(0.00010), "0.00010");
    assert_eq!(format_se_sigfigs(0.000014), "1.4e-5");
    assert_eq!(format_se_sigfigs(1.9e-6), "1.9e-6");
    assert_eq!(format_se_sigfigs(4.3e-7), "4.3e-7");
    assert_eq!(format_se_sigfigs(1.24), "1.2");
    assert_eq!(format_se_sigfigs(12.4), "12");

    // Verify QmStopReason serialization and fit_qm_multiplet stop_reason reporting
    assert_eq!(
        serde_json::to_string(&QmStopReason::MaxIterations).unwrap(),
        "\"max_iterations\""
    );
    assert_eq!(
        serde_json::to_string(&QmStopReason::Stalled).unwrap(),
        "\"stalled\""
    );
    assert_eq!(
        serde_json::to_string(&QmStopReason::Converged).unwrap(),
        "\"converged\""
    );

    let field = 500.0;
    let grid: Vec<f64> = (0..201).map(|i| 4.20 + (i as f64) * 0.001).collect();
    let true_sys = QmSpinSystem {
        spins: vec![QmSpin::new("Ha", 4.30), QmSpin::passive("X", 110.0)],
        couplings: vec![QmCoupling::new(0, 1, 7.5)],
        field_mhz: field,
    };
    let tr = simulate_qm_transitions(&true_sys, 1e-8).unwrap();
    let obs = evaluate_qm_spectrum(&grid, &tr, field, &QmLineshapeConfig::default());
    let init_near = QmSpinSystem {
        spins: vec![QmSpin::new("Ha", 4.308), QmSpin::passive("X", 110.0)],
        couplings: vec![QmCoupling::new(0, 1, 11.0)],
        field_mhz: field,
    };
    let fit_max_iter = fit_qm_multiplet(
        &grid,
        &obs,
        &init_near,
        &QmLineshapeConfig::default(),
        &QmFitConfig {
            max_iters: 1,
            try_sign_flips: false,
            assess_sign_identifiability: false,
            ..QmFitConfig::default()
        },
    )
    .expect("1-iter run");
    assert!(
        !fit_max_iter.converged,
        "expected non-converged on max_iters=1: iters={}, converged={}, stop_reason={:?}, r2={}",
        fit_max_iter.iterations,
        fit_max_iter.converged,
        fit_max_iter.stop_reason,
        fit_max_iter.r_squared
    );
    assert_eq!(fit_max_iter.stop_reason, QmStopReason::MaxIterations);

    // Far initial guess where scale hits the zero floor stalls early before max_iters=80
    let init_far = QmSpinSystem {
        spins: vec![QmSpin::new("Ha", 4.34), QmSpin::passive("X", 110.0)],
        couplings: vec![QmCoupling::new(0, 1, 14.0)],
        field_mhz: field,
    };
    let fit_stalled = fit_qm_multiplet(
        &grid,
        &obs,
        &init_far,
        &QmLineshapeConfig::default(),
        &QmFitConfig {
            max_iters: 80,
            try_sign_flips: false,
            assess_sign_identifiability: false,
            ..QmFitConfig::default()
        },
    )
    .expect("stalled run");
    assert!(!fit_stalled.converged);
    assert_eq!(fit_stalled.stop_reason, QmStopReason::Stalled);
    assert!(fit_stalled.iterations < 80);

    let fit_conv = fit_qm_multiplet(
        &grid,
        &obs,
        &init_near,
        &QmLineshapeConfig::default(),
        &QmFitConfig {
            max_iters: 80,
            try_sign_flips: false,
            assess_sign_identifiability: false,
            ..QmFitConfig::default()
        },
    )
    .expect("converged run");
    assert!(fit_conv.converged);
    assert_eq!(fit_conv.stop_reason, QmStopReason::Converged);
}

#[test]
fn test_n1_display_se_floors_and_n2_max_iters_cap() {
    // N1: human-friendly UI/dossier floors hide unrealistically sub-0.01 Hz / sub-0.0005 ppm precision
    assert_eq!(format_se_display_hz(0.0), "n.i.");
    assert_eq!(format_se_display_hz(f64::NAN), "n.i.");
    assert_eq!(format_se_display_hz(0.0031), "< 0.01");
    assert_eq!(format_se_display_hz(0.0099), "< 0.01");
    assert_eq!(format_se_display_hz(0.010), "0.010");
    assert_eq!(format_se_display_hz(0.012), "0.012");

    assert_eq!(format_se_display_ppm(0.0), "n.i.");
    assert_eq!(format_se_display_ppm(1.9e-6), "< 0.0005");
    assert_eq!(format_se_display_ppm(0.00049), "< 0.0005");
    assert_eq!(format_se_display_ppm(0.0005), "0.00050");
    assert_eq!(format_se_display_ppm(0.0031), "0.0031");

    // N2: with try_sign_flips=true and max_iters=2, winning hypothesis iterations MUST never exceed max_iters=2
    let field = 500.0;
    let truth = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ha", 4.10),
            QmSpin::new("Hb", 4.30),
            QmSpin::new("Hc", 4.55),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, 7.2),
            QmCoupling::new(1, 2, -5.8),
            QmCoupling::new(0, 2, 1.4),
        ],
        field_mhz: field,
    };
    let grid: Vec<f64> = (0..600).map(|i| 3.90 + (i as f64) * 0.0014).collect();
    let ls = QmLineshapeConfig::default();
    let transitions = simulate_qm_transitions(&truth, 1e-6).expect("transitions");
    let obs = evaluate_qm_spectrum(&grid, &transitions, field, &ls);
    let init = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ha", 4.104),
            QmSpin::new("Hb", 4.304),
            QmSpin::new("Hc", 4.554),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, 7.6),
            QmCoupling::new(1, 2, 6.2),
            QmCoupling::new(0, 2, 1.9),
        ],
        field_mhz: field,
    };
    let res = fit_qm_multiplet(
        &grid,
        &obs,
        &init,
        &ls,
        &QmFitConfig {
            max_iters: 2,
            try_sign_flips: true,
            assess_sign_identifiability: false,
            ..QmFitConfig::default()
        },
    )
    .expect("2-iter capped fit");
    assert!(
        res.iterations <= 2,
        "winning hypothesis iterations ({}) exceeded max_iters budget (2)",
        res.iterations
    );
    assert!(
        res.total_iterations_all_hypotheses >= res.iterations,
        "total iterations ({}) should be >= winning iterations ({})",
        res.total_iterations_all_hypotheses,
        res.iterations
    );
}

#[test]
fn test_f15_a3b2_grouped_shift_and_partner_dedup_with_noise_level_rms() {
    let field = 600.13;
    let truth = QmSpinSystem {
        spins: vec![
            QmSpin::new("H-10a", 4.340),
            QmSpin::new("H-10b", 4.340),
            QmSpin::new("H-11a", 1.370),
            QmSpin::new("H-11b", 1.370),
            QmSpin::new("H-11c", 1.370),
        ],
        couplings: (0..2usize)
            .flat_map(|a| (2..5usize).map(move |b| QmCoupling::new(a, b, 7.10)))
            .collect(),
        field_mhz: field,
    };
    let tr = simulate_qm_transitions(&truth, 1e-6).expect("ethyl transitions");
    let grid: Vec<f64> = (0..420).map(|i| 1.31 + (i as f64) * 0.0003).collect();
    let ls_true = QmLineshapeConfig {
        fwhm_hz: 1.10,
        gaussian_fraction: 0.0,
        scale: 1.0,
        baseline_offset: 0.0,
        baseline_slope: 0.0,
    };
    let mut obs = evaluate_qm_spectrum(&grid, &tr, field, &ls_true);
    let sigma = 0.01299_f64;
    let mut s = 0x5EED_1D01_u64;
    for v in &mut obs {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *v += (((s >> 33) as f64 / (u32::MAX as f64)) - 0.5) * 0.045;
    }

    // F15: 3 equivalent target CH3 spins share shift_group=Some(0), coupled to 2 fixed H-10 partners
    let init = QmSpinSystem {
        spins: vec![
            QmSpin::new("H-11#1", 1.368).with_shift_group(0),
            QmSpin::new("H-11#2", 1.368).with_shift_group(0),
            QmSpin::new("H-11#3", 1.368).with_shift_group(0),
            QmSpin::fixed_active("H-10_1", 4.340),
            QmSpin::fixed_active("H-10_2", 4.340),
        ],
        couplings: (0..3usize)
            .flat_map(|t| (3..5usize).map(move |p| QmCoupling::new(t, p, 7.00).with_group(0)))
            .collect(),
        field_mhz: field,
    };
    let res = fit_qm_multiplet(
        &grid,
        &obs,
        &init,
        &ls_true,
        &QmFitConfig {
            shift_bounds_ppm: Some((1.31, 1.43)),
            ..QmFitConfig::default()
        },
    )
    .expect("A3B2 triplet fit");

    assert!(res.converged);
    assert!(
        res.rms_residual / sigma < 1.2,
        "A3B2 fit must reach noise floor, got RMS/sigma={:.2}",
        res.rms_residual / sigma
    );
    for i in 0..3 {
        assert!((res.fitted_system.spins[i].shift_ppm - 1.370).abs() < 5e-4);
        assert!(res.param_std_errors.shift_se(i).is_some());
    }
    assert!(res.param_std_errors.coupling_se(0).is_some());

    let grouped = res.grouped_couplings();
    assert_eq!(grouped.len(), 1);
    assert_eq!(
        grouped[0].n_equivalent, 2,
        "6 target-partner couplings must deduplicate to 2 equivalent partners (triplet)"
    );
    assert_eq!(grouped[0].label, "H-11-H-10_1/H-10_2 (x2)");
    assert!((grouped[0].j_hz.abs() - 7.10).abs() < 0.02);
}

#[test]
fn test_f15_fixed_partner_partner_coupling_in_hamiltonian_excluded_from_fit_and_groups() {
    let field = 600.13;
    // Simulate a 4-spin aromatic H-5 system where partner-partner J(H-4, H-3) = 8.20 Hz
    // and J(H-6, H-4) = 1.70 Hz perturb the antiparallel H-5 outer multiplet lines.
    let truth = QmSpinSystem {
        spins: vec![
            QmSpin::new("H-5", 7.100),
            QmSpin::fixed_active("H-6", 7.980),
            QmSpin::fixed_active("H-4", 7.540),
            QmSpin::fixed_active("H-3", 6.940),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, 7.90),
            QmCoupling::new(0, 2, 7.50),
            QmCoupling::new(0, 3, 1.10),
            QmCoupling::new(2, 3, 8.20).with_fixed(true),
            QmCoupling::new(1, 2, 1.70).with_fixed(true),
        ],
        field_mhz: field,
    };
    let grid: Vec<f64> = (0..410)
        .map(|i| 7.04 + (i as f64) * (0.12 / 409.0))
        .collect();
    let ls = QmLineshapeConfig {
        fwhm_hz: 1.15,
        gaussian_fraction: 0.0,
        scale: 1.0,
        baseline_offset: 0.0,
        baseline_slope: 0.0,
    };
    let tr = simulate_qm_transitions(&truth, 1e-6).expect("4-spin transitions");
    let obs = evaluate_qm_spectrum(&grid, &tr, field, &ls);

    let init = QmSpinSystem {
        spins: truth.spins.clone(),
        couplings: vec![
            QmCoupling::new(0, 1, 7.70),
            QmCoupling::new(0, 2, 7.70),
            QmCoupling::new(0, 3, 1.60),
            QmCoupling::new(2, 3, 8.20).with_fixed(true),
            QmCoupling::new(1, 2, 1.70).with_fixed(true),
        ],
        field_mhz: field,
    };
    let res = fit_qm_multiplet(
        &grid,
        &obs,
        &init,
        &ls,
        &QmFitConfig {
            shift_bounds_ppm: Some((7.04, 7.16)),
            ..QmFitConfig::default()
        },
    )
    .expect("fixed partner-partner fit");

    assert!(res.converged);
    assert!(
        res.rms_residual < 1e-3,
        "expected sub-1e-3 residual with fixed partner-partner couplings, got {}",
        res.rms_residual
    );
    assert!((res.fitted_system.couplings[3].j_hz - 8.20).abs() < 1e-12);
    assert!((res.fitted_system.couplings[4].j_hz - 1.70).abs() < 1e-12);
    assert!(!res.param_std_errors.coupling_hz_identifiable[3]);
    assert!(!res.param_std_errors.coupling_hz_identifiable[4]);
    let grouped = res.grouped_couplings();
    assert_eq!(
        grouped.len(),
        3,
        "fixed background couplings must not appear in grouped_couplings(): {:?}",
        grouped
    );
    if res
        .coupling_sign_status
        .iter()
        .take(3)
        .any(|s| *s == CouplingSignStatus::GaugeRelative)
    {
        assert_eq!(
            res.sign_convention_note,
            "signs relative to fixed background J (as listed)",
            "S1: fixed background coupling must disclose fixed-background sign convention rather than global gauge"
        );
    }
}

#[test]
fn test_r8_f17_negative_fixed_background_coupling_preserves_sign_and_note() {
    let grid: Vec<f64> = (0..320).map(|i| 7.02 + (i as f64) * 0.0005).collect();
    let field = 600.13;
    let truth = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ha", 7.100),
            QmSpin::fixed_active("Hb", 7.160),
            QmSpin::fixed_active("P", 7.950),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, 8.20),
            QmCoupling::new(0, 2, -2.40),
            QmCoupling::new(1, 2, -2.80).with_fixed(true),
        ],
        field_mhz: field,
    };
    let ls = QmLineshapeConfig {
        fwhm_hz: 1.10,
        gaussian_fraction: 0.0,
        scale: 1.0,
        baseline_offset: 0.0,
        baseline_slope: 0.0,
    };
    let tr = simulate_qm_transitions(&truth, 1e-6).expect("simulate neg fixed truth");
    let obs = evaluate_qm_spectrum(&grid, &tr, field, &ls);
    let res = fit_qm_multiplet(
        &grid,
        &obs,
        &QmSpinSystem {
            spins: truth.spins.clone(),
            couplings: vec![
                QmCoupling::new(0, 1, 8.00),
                QmCoupling::new(0, 2, 2.20),
                QmCoupling::new(1, 2, -2.80).with_fixed(true),
            ],
            field_mhz: field,
        },
        &ls,
        &QmFitConfig {
            shift_bounds_ppm: Some((7.04, 7.16)),
            try_sign_flips: true,
            ..QmFitConfig::default()
        },
    )
    .expect("fit with negative fixed coupling");

    assert!(res.converged);
    assert!((res.fitted_system.couplings[2].j_hz - (-2.80)).abs() < 1e-12);
    assert!(!res.sign_convention_note.contains("assumed > 0"));
    if res.coupling_sign_status[0] == CouplingSignStatus::GaugeRelative
        || res.coupling_sign_status[1] == CouplingSignStatus::GaugeRelative
    {
        assert_eq!(
            res.sign_convention_note,
            "signs relative to fixed background J (as listed)"
        );
    }
}
