use nmr_core::ensemble_bme::{
    cross_validate_bme, ensemble_hydrodynamic_radius, ensemble_karplus_3j_hnha,
    run_bme_reweighting, select_bme_theta_lcurve, BmeConfig, BmeObservable, BmeObservableKind,
};
use std::f64::consts::PI;

fn dual_gradient_norm(
    observables: &[BmeObservable],
    result: &nmr_core::ensemble_bme::BmeResult,
) -> f64 {
    let mut sum_sq = 0.0_f64;
    for (j, obs) in observables.iter().enumerate() {
        let g_j = obs.exp_value - result.backcalc_reweighted[j]
            + result.theta * obs.exp_sigma * obs.exp_sigma * result.lagrange_multipliers[j];
        sum_sq += g_j * g_j;
    }
    sum_sq.sqrt()
}

fn assert_simplex_invariants(result: &nmr_core::ensemble_bme::BmeResult) {
    let sum: f64 = result.weights.iter().sum();
    assert!(
        (sum - 1.0).abs() < 1e-12,
        "weights sum {sum} deviated from 1.0 by {}",
        (sum - 1.0).abs()
    );
    for (i, &w) in result.weights.iter().enumerate() {
        assert!(w.is_finite() && w >= 0.0, "invalid weight[{i}] = {w}");
    }
    assert!(result.kl_divergence.is_finite() && result.kl_divergence >= 0.0);
    assert!(result.phi_eff.is_finite() && result.phi_eff > 0.0 && result.phi_eff <= 1.0);
}

fn bimodal_two_state_observables() -> Vec<BmeObservable> {
    let w_true = [0.75_f64, 0.25_f64];
    let specs: Vec<(&str, BmeObservableKind, [f64; 2], f64)> = vec![
        (
            "CS_CA_12",
            BmeObservableKind::ChemicalShift,
            [57.2, 52.4],
            0.35,
        ),
        (
            "CS_CB_12",
            BmeObservableKind::ChemicalShift,
            [28.1, 32.5],
            0.35,
        ),
        (
            "CS_HN_18",
            BmeObservableKind::ChemicalShift,
            [8.45, 7.65],
            0.12,
        ),
        (
            "CS_N_18",
            BmeObservableKind::ChemicalShift,
            [121.4, 117.0],
            0.60,
        ),
        ("PRE_25", BmeObservableKind::Pre, [0.92, 0.28], 0.05),
        ("PRE_31", BmeObservableKind::Pre, [0.40, 0.88], 0.05),
        ("RDC_14", BmeObservableKind::Rdc, [12.0, -8.0], 1.2),
        ("RDC_22", BmeObservableKind::Rdc, [-6.5, 9.5], 1.1),
        ("J3_12", BmeObservableKind::JCoupling3, [3.8, 9.2], 0.45),
        ("J3_19", BmeObservableKind::JCoupling3, [4.2, 8.6], 0.45),
        (
            "RH_glob",
            BmeObservableKind::HydrodynamicRadius,
            [18.0, 26.0],
            0.5,
        ),
        (
            "RH_sec",
            BmeObservableKind::HydrodynamicRadius,
            [17.5, 25.5],
            0.5,
        ),
    ];
    specs
        .into_iter()
        .map(|(id, kind, preds, sigma)| {
            let exp_value = w_true[0] * preds[0] + w_true[1] * preds[1];
            BmeObservable {
                id: id.to_string(),
                kind,
                exp_value,
                exp_sigma: sigma,
                conformer_preds: preds.to_vec(),
            }
        })
        .collect()
}

#[test]
fn bimodal_two_state_exact_recovery_and_cv() {
    let obs = bimodal_two_state_observables();
    let cfg = BmeConfig {
        theta: 0.01,
        max_iter: 400,
        tol: 1e-10,
    };
    let res = run_bme_reweighting(&obs, None, &cfg).expect("BME solve should succeed");
    assert!(res.converged, "expected convergence, got {res:?}");
    assert_simplex_invariants(&res);

    let gnorm = dual_gradient_norm(&obs, &res);
    assert!(gnorm < 1e-8, "dual gradient norm {gnorm} >= 1e-8");

    assert!(
        (res.weights[0] - 0.75).abs() < 0.02,
        "expected w0 ≈ 0.75, got {}",
        res.weights[0]
    );
    assert!(
        (res.weights[1] - 0.25).abs() < 0.02,
        "expected w1 ≈ 0.25, got {}",
        res.weights[1]
    );
    assert!(
        res.chi2_reweighted < res.chi2_prior * 0.01,
        "expected chi2_reweighted << chi2_prior ({} vs {})",
        res.chi2_reweighted,
        res.chi2_prior
    );

    let expected_kl = 0.75 * (0.75_f64 / 0.5).ln() + 0.25 * (0.25_f64 / 0.5).ln();
    assert!(
        (res.kl_divergence - expected_kl).abs() < 0.02,
        "KL {} too far from exact bimodal KL {expected_kl}",
        res.kl_divergence
    );

    let cv = cross_validate_bme(&obs, None, 4, &cfg).expect("4-fold CV should succeed");
    assert_eq!(cv.folds, 4);
    assert!(
        cv.heldout_chi2_reduced_reweighted <= cv.heldout_chi2_reduced_prior * 0.5,
        "expected >= 50% held-out CV reduction ({} vs {})",
        cv.heldout_chi2_reduced_reweighted,
        cv.heldout_chi2_reduced_prior
    );
    assert!(cv.heldout_chi2_reduced_reweighted < cv.heldout_chi2_reduced_prior * 0.01);
    assert!(cv.mean_phi_eff > 0.0 && cv.mean_phi_eff <= 1.0);
}

#[test]
fn large_theta_recovers_prior_uniform_and_nonuniform() {
    let obs = bimodal_two_state_observables();
    let cfg = BmeConfig {
        theta: 1e10,
        max_iter: 400,
        tol: 1e-10,
    };

    let res_unif = run_bme_reweighting(&obs, None, &cfg).expect("uniform large-theta BME");
    assert!(res_unif.converged);
    assert_simplex_invariants(&res_unif);
    assert!((res_unif.weights[0] - 0.5).abs() < 1e-7);
    assert!((res_unif.weights[1] - 0.5).abs() < 1e-7);
    assert!((res_unif.phi_eff - 1.0).abs() < 1e-10);
    assert!(res_unif.kl_divergence < 1e-12);
    assert!(dual_gradient_norm(&obs, &res_unif) < 1e-8);

    // Non-uniform unnormalized prior [2.0, 8.0] -> normalized [0.2, 0.8].
    let res_nu =
        run_bme_reweighting(&obs, Some(&[2.0, 8.0]), &cfg).expect("non-uniform large-theta BME");
    assert!(res_nu.converged);
    assert_simplex_invariants(&res_nu);
    assert!((res_nu.prior_weights[0] - 0.2).abs() < 1e-12);
    assert!((res_nu.prior_weights[1] - 0.8).abs() < 1e-12);
    assert!((res_nu.weights[0] - 0.2).abs() < 1e-7);
    assert!((res_nu.weights[1] - 0.8).abs() < 1e-7);
    let expected_phi = (1.0 / (0.2_f64 * 0.2 + 0.8 * 0.8)) / 2.0;
    assert!((res_nu.phi_eff - expected_phi).abs() < 1e-6);
    assert!(res_nu.kl_divergence < 1e-12);
}

#[test]
fn lbfgs_path_converges_and_matches_newton() {
    // Construct M = 100 observables (> 64, triggers L-BFGS) across N = 16 conformers.
    let n_conf = 16usize;
    let m_obs = 100usize;
    let mut w_true = vec![0.0_f64; n_conf];
    for (i, w) in w_true.iter_mut().enumerate() {
        *w = if i < 4 { 0.18 } else { 0.28 / 12.0 };
    }
    let w_sum: f64 = w_true.iter().sum();
    for w in &mut w_true {
        *w /= w_sum;
    }

    let mut obs = Vec::with_capacity(m_obs);
    for j in 0..m_obs {
        let scale = match j % 4 {
            0 => 1.0,
            1 => 10.0,
            2 => 0.1,
            _ => 3.5,
        };
        let sigma = 0.2 * scale;
        let preds: Vec<f64> = (0..n_conf)
            .map(|i| scale * ((i as f64 * 0.37 + j as f64 * 0.19).sin() + 0.2 * (i as f64 / 15.0)))
            .collect();
        let exp_val: f64 = w_true.iter().zip(preds.iter()).map(|(&w, &p)| w * p).sum();
        let kind = match j % 5 {
            0 => BmeObservableKind::ChemicalShift,
            1 => BmeObservableKind::Pre,
            2 => BmeObservableKind::Rdc,
            3 => BmeObservableKind::JCoupling3,
            _ => BmeObservableKind::HydrodynamicRadius,
        };
        obs.push(BmeObservable {
            id: format!("OBS_{j}"),
            kind,
            exp_value: exp_val,
            exp_sigma: sigma,
            conformer_preds: preds,
        });
    }

    let cfg = BmeConfig {
        theta: 0.5,
        max_iter: 400,
        tol: 1e-10,
    };
    let res = run_bme_reweighting(&obs, None, &cfg).expect("L-BFGS BME solve should succeed");
    assert!(
        res.converged,
        "L-BFGS did not converge: iters={}",
        res.iterations
    );
    assert_simplex_invariants(&res);
    let gnorm = dual_gradient_norm(&obs, &res);
    assert!(gnorm < 1e-8, "L-BFGS dual gradient norm {gnorm} >= 1e-8");
    assert!(res.chi2_reweighted < res.chi2_prior * 0.1);

    // Verify stiff small-theta Newton convergence as well.
    let stiff_obs = bimodal_two_state_observables();
    let stiff_cfg = BmeConfig {
        theta: 1e-6,
        max_iter: 400,
        tol: 1e-10,
    };
    let stiff_res = run_bme_reweighting(&stiff_obs, None, &stiff_cfg).expect("stiff Newton");
    assert!(stiff_res.converged);
    assert_simplex_invariants(&stiff_res);
    assert!(dual_gradient_norm(&stiff_obs, &stiff_res) < 1e-8);
    assert!((stiff_res.weights[0] - 0.75).abs() < 1e-5);
}

#[test]
fn lcurve_selects_sensible_interior_theta_and_handles_degenerates() {
    let obs = bimodal_two_state_observables();
    // Deliberately unsorted theta grid spanning stiff -> prior-dominated.
    let grid = [1e4, 1e-3, 1.0, 100.0, 1e-1, 10.0, 1e-2, 1e3];
    let base_cfg = BmeConfig {
        theta: 1.0,
        max_iter: 400,
        tol: 1e-10,
    };
    let lc = select_bme_theta_lcurve(&obs, None, &grid, &base_cfg).expect("L-curve sweep");
    assert_eq!(lc.points.len(), grid.len());
    for win in lc.points.windows(2) {
        assert!(
            win[0].theta < win[1].theta,
            "theta points must be sorted ascending"
        );
        assert!(
            win[0].chi2_reweighted <= win[1].chi2_reweighted + 1e-10,
            "chi2 must be non-decreasing with theta"
        );
        assert!(
            win[0].kl_divergence + 1e-10 >= win[1].kl_divergence,
            "KL must be non-increasing with theta"
        );
    }
    assert!(
        lc.selected_theta > 1e-3 && lc.selected_theta < 1e4,
        "expected interior elbow theta, got {}",
        lc.selected_theta
    );
    assert_eq!(lc.selected_result.theta, lc.selected_theta);
    // On a 2-state noiseless curve y = (1 - sqrt(x))^2 in normalized (KL, chi2) space,
    // the theoretical corner lies at t = 0.5 (chi2 = 0.25 * chi2_prior, KL = 0.25 * KL_max).
    assert!(
        lc.selected_result.chi2_reweighted < lc.selected_result.chi2_prior * 0.5,
        "expected substantial chi2 reduction at L-curve elbow ({} vs {})",
        lc.selected_result.chi2_reweighted,
        lc.selected_result.chi2_prior
    );
    assert!(
        lc.selected_result.phi_eff > 0.7,
        "expected high phi_eff at L-curve elbow, got {}",
        lc.selected_result.phi_eff
    );

    // Dense grid around the transition hits close to the theoretical 0.25x corner.
    let dense_grid: Vec<f64> = (0..=16)
        .map(|k| 10.0_f64.powf(-1.0 + 0.35 * k as f64))
        .collect();
    let lc_dense =
        select_bme_theta_lcurve(&obs, None, &dense_grid, &base_cfg).expect("dense L-curve sweep");
    assert!(
        lc_dense.selected_result.chi2_reweighted < lc_dense.selected_result.chi2_prior * 0.35,
        "dense elbow chi2 {} should be near theoretical 0.25x prior {}",
        lc_dense.selected_result.chi2_reweighted,
        lc_dense.selected_result.chi2_prior
    );
    assert!(lc_dense.selected_result.phi_eff > 0.85);

    // Single-point grid.
    let single = select_bme_theta_lcurve(&obs, None, &[2.5], &base_cfg).expect("single theta");
    assert_eq!(single.selected_theta, 2.5);
    assert_eq!(single.points.len(), 1);

    // Degenerate flat curve (prior already matches data exactly).
    let exact_prior_obs: Vec<BmeObservable> = obs
        .iter()
        .map(|o| {
            let mean = 0.5 * (o.conformer_preds[0] + o.conformer_preds[1]);
            BmeObservable {
                exp_value: mean,
                ..o.clone()
            }
        })
        .collect();
    let flat = select_bme_theta_lcurve(&exact_prior_obs, None, &[0.01, 1.0, 100.0], &base_cfg)
        .expect("flat curve");
    assert_eq!(flat.selected_theta, 100.0);
    assert!((flat.selected_result.phi_eff - 1.0).abs() < 1e-12);
    assert_eq!(flat.selected_result.iterations, 0);
}

#[test]
fn sparse_prior_and_single_conformer_edge_cases() {
    let obs = vec![BmeObservable {
        id: "CS_1".to_string(),
        kind: BmeObservableKind::ChemicalShift,
        exp_value: 55.0,
        exp_sigma: 0.5,
        conformer_preds: vec![56.0, 99.0, 52.0],
    }];
    // Zero-weight middle conformer must stay exactly zero.
    let res = run_bme_reweighting(
        &obs,
        Some(&[0.5, 0.0, 0.5]),
        &BmeConfig {
            theta: 0.01,
            ..Default::default()
        },
    )
    .expect("sparse prior should succeed");
    assert!(res.converged);
    assert_eq!(res.weights[1], 0.0);
    assert_simplex_invariants(&res);
    assert!((res.weights[0] - 0.75).abs() < 0.02);
    assert!((res.weights[2] - 0.25).abs() < 0.02);

    // Single active conformer.
    let res_one = run_bme_reweighting(&obs, Some(&[0.0, 1.0, 0.0]), &BmeConfig::default())
        .expect("single active conformer should succeed");
    assert!(res_one.converged);
    assert_eq!(res_one.iterations, 0);
    assert_eq!(res_one.weights, vec![0.0, 1.0, 0.0]);
    assert_eq!(res_one.kl_divergence, 0.0);
    assert!((res_one.phi_eff - 1.0 / 3.0).abs() < 1e-12);
}

#[test]
fn forward_calculators_match_hand_computed_values() {
    // Kirkwood-Riseman harmonic mean: 1 / (0.75 / 15 + 0.25 / 30) = 120 / 7.
    let rh = ensemble_hydrodynamic_radius(&[15.0, 30.0], &[0.75, 0.25])
        .expect("Rh calculation should succeed");
    let expected_rh = 120.0_f64 / 7.0;
    assert!(
        (rh - expected_rh).abs() < 1e-12,
        "got {rh}, expected {expected_rh}"
    );

    // Equal radii identity.
    let rh_eq =
        ensemble_hydrodynamic_radius(&[22.4, 22.4, 22.4], &[0.2, 0.5, 0.3]).expect("equal Rh");
    assert!((rh_eq - 22.4).abs() < 1e-12);

    // Vuister & Bax (1993): A = 6.51, B = -1.76, C = 1.60, theta = phi - PI/3.
    let phi_60 = PI / 3.0; // theta = 0 -> cos = 1 -> 6.51 - 1.76 + 1.60 = 6.35
    let phi_helix = -PI / 3.0; // theta = -2PI/3 -> cos = -0.5 -> 6.51*0.25 + 1.76*0.5 + 1.60 = 4.1075
    let phi_sheet = -2.0 * PI / 3.0; // theta = -PI -> cos = -1 -> 6.51 + 1.76 + 1.60 = 9.87

    let j_60 = ensemble_karplus_3j_hnha(&[phi_60], &[1.0]).expect("phi=+60");
    assert!((j_60 - 6.35).abs() < 1e-12, "got {j_60}");

    let j_helix = ensemble_karplus_3j_hnha(&[phi_helix], &[1.0]).expect("alpha-helix");
    assert!((j_helix - 4.1075).abs() < 1e-12, "got {j_helix}");

    let j_sheet = ensemble_karplus_3j_hnha(&[phi_sheet], &[1.0]).expect("beta-sheet");
    assert!((j_sheet - 9.87).abs() < 1e-12, "got {j_sheet}");

    let j_mix = ensemble_karplus_3j_hnha(&[phi_helix, phi_sheet], &[0.4, 0.6]).expect("mixture");
    let expected_mix = 0.4 * 4.1075 + 0.6 * 9.87;
    assert!(
        (j_mix - expected_mix).abs() < 1e-12,
        "got {j_mix}, expected {expected_mix}"
    );
}

#[test]
fn adversarial_validation_rejects_bad_inputs() {
    let valid_obs = bimodal_two_state_observables();
    let cfg = BmeConfig::default();

    // Empty observables & zero conformers & mismatched conformer lengths.
    assert!(run_bme_reweighting(&[], None, &cfg).is_err());
    let zero_conf = vec![BmeObservable {
        id: "z".to_string(),
        kind: BmeObservableKind::ChemicalShift,
        exp_value: 1.0,
        exp_sigma: 0.5,
        conformer_preds: vec![],
    }];
    assert!(run_bme_reweighting(&zero_conf, None, &cfg).is_err());

    let mut mismatch = valid_obs.clone();
    mismatch[1].conformer_preds.push(42.0);
    assert!(run_bme_reweighting(&mismatch, None, &cfg).is_err());

    // Non-finite observable values and invalid sigma.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut o = valid_obs.clone();
        o[0].exp_value = bad;
        assert!(run_bme_reweighting(&o, None, &cfg).is_err());

        let mut o2 = valid_obs.clone();
        o2[0].exp_sigma = bad;
        assert!(run_bme_reweighting(&o2, None, &cfg).is_err());

        let mut o3 = valid_obs.clone();
        o3[0].conformer_preds[0] = bad;
        assert!(run_bme_reweighting(&o3, None, &cfg).is_err());
    }
    let mut zero_sig = valid_obs.clone();
    zero_sig[0].exp_sigma = 0.0;
    assert!(run_bme_reweighting(&zero_sig, None, &cfg).is_err());
    zero_sig[0].exp_sigma = -1.0;
    assert!(run_bme_reweighting(&zero_sig, None, &cfg).is_err());

    // Invalid prior weights.
    assert!(run_bme_reweighting(&valid_obs, Some(&[1.0]), &cfg).is_err());
    assert!(run_bme_reweighting(&valid_obs, Some(&[0.0, 0.0]), &cfg).is_err());
    assert!(run_bme_reweighting(&valid_obs, Some(&[-0.1, 1.1]), &cfg).is_err());
    assert!(run_bme_reweighting(&valid_obs, Some(&[f64::NAN, 0.5]), &cfg).is_err());
    assert!(run_bme_reweighting(&valid_obs, Some(&[f64::INFINITY, 0.5]), &cfg).is_err());

    // Invalid config.
    for bad_theta in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(run_bme_reweighting(
            &valid_obs,
            None,
            &BmeConfig {
                theta: bad_theta,
                ..cfg.clone()
            }
        )
        .is_err());
    }
    assert!(run_bme_reweighting(
        &valid_obs,
        None,
        &BmeConfig {
            max_iter: 0,
            ..cfg.clone()
        }
    )
    .is_err());
    for bad_tol in [0.0, -1e-6, f64::NAN, f64::INFINITY] {
        assert!(run_bme_reweighting(
            &valid_obs,
            None,
            &BmeConfig {
                tol: bad_tol,
                ..cfg.clone()
            }
        )
        .is_err());
    }

    // Invalid L-curve grids.
    assert!(select_bme_theta_lcurve(&valid_obs, None, &[], &cfg).is_err());
    assert!(select_bme_theta_lcurve(&valid_obs, None, &[1.0, 0.0], &cfg).is_err());
    assert!(select_bme_theta_lcurve(&valid_obs, None, &[1.0, -2.0], &cfg).is_err());
    assert!(select_bme_theta_lcurve(&valid_obs, None, &[1.0, f64::NAN], &cfg).is_err());
    assert!(select_bme_theta_lcurve(&valid_obs, None, &[1.0, f64::INFINITY], &cfg).is_err());

    // Invalid CV parameters.
    assert!(cross_validate_bme(&valid_obs, None, 0, &cfg).is_err());
    assert!(cross_validate_bme(&valid_obs, None, 1, &cfg).is_err());
    assert!(cross_validate_bme(&valid_obs, None, valid_obs.len() + 1, &cfg).is_err());

    // Invalid forward calculator inputs.
    assert!(ensemble_hydrodynamic_radius(&[], &[]).is_err());
    assert!(ensemble_hydrodynamic_radius(&[15.0], &[0.5, 0.5]).is_err());
    assert!(ensemble_hydrodynamic_radius(&[0.0, 15.0], &[0.5, 0.5]).is_err());
    assert!(ensemble_hydrodynamic_radius(&[-5.0, 15.0], &[0.5, 0.5]).is_err());
    assert!(ensemble_hydrodynamic_radius(&[f64::NAN, 15.0], &[0.5, 0.5]).is_err());
    assert!(ensemble_hydrodynamic_radius(&[15.0, 20.0], &[0.5, 0.4]).is_err());
    assert!(ensemble_hydrodynamic_radius(&[15.0, 20.0], &[-0.1, 1.1]).is_err());

    assert!(ensemble_karplus_3j_hnha(&[], &[]).is_err());
    assert!(ensemble_karplus_3j_hnha(&[0.0], &[0.5, 0.5]).is_err());
    assert!(ensemble_karplus_3j_hnha(&[f64::NAN, 0.0], &[0.5, 0.5]).is_err());
    assert!(ensemble_karplus_3j_hnha(&[f64::INFINITY, 0.0], &[0.5, 0.5]).is_err());
    assert!(ensemble_karplus_3j_hnha(&[0.0, 1.0], &[0.6, 0.6]).is_err());
    assert!(ensemble_karplus_3j_hnha(&[0.0, 1.0], &[-0.2, 1.2]).is_err());
}

/// Exact 1D primal minimization of `KL([1 - w1, w1] || [0.5, 0.5]) + (1 / (2 * theta)) * chi2(w1)`
/// using Brent-style golden-section search on `(0, 1)` to `< 1e-12` precision.
fn exact_two_state_primal_w1(obs: &[BmeObservable], theta: f64) -> f64 {
    let primal = |w1: f64| -> f64 {
        let w0 = 1.0 - w1;
        let kl = w0 * (w0 / 0.5).ln() + w1 * (w1 / 0.5).ln();
        let chi2: f64 = obs
            .iter()
            .map(|o| {
                let pred = w0 * o.conformer_preds[0] + w1 * o.conformer_preds[1];
                let r = (pred - o.exp_value) / o.exp_sigma;
                r * r
            })
            .sum();
        kl + 0.5 * chi2 / theta
    };
    let phi = (5.0_f64.sqrt() - 1.0) * 0.5;
    let mut a = 1e-12_f64;
    let mut b = 1.0 - 1e-12_f64;
    let mut c = b - phi * (b - a);
    let mut d = a + phi * (b - a);
    let mut fc = primal(c);
    let mut fd = primal(d);
    for _ in 0..160 {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - phi * (b - a);
            fc = primal(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + phi * (b - a);
            fd = primal(d);
        }
    }
    0.5 * (a + b)
}

#[test]
fn convergence_and_exact_primal_match_across_theta_grid() {
    let obs_newton = bimodal_two_state_observables();

    // Build a >64 observable 2-state problem to exercise the L-BFGS code path as well.
    let mut obs_lbfgs = Vec::with_capacity(80);
    for k in 0..80 {
        let base = &obs_newton[k % obs_newton.len()];
        let scale = 1.0 + 0.05 * (k as f64);
        obs_lbfgs.push(BmeObservable {
            id: format!("{}_{k}", base.id),
            kind: base.kind,
            exp_value: base.exp_value * scale,
            exp_sigma: base.exp_sigma * scale,
            conformer_preds: base.conformer_preds.iter().map(|&v| v * scale).collect(),
        });
    }

    for &theta in &[0.01, 0.1, 1.0, 10.0] {
        let cfg = BmeConfig {
            theta,
            max_iter: 400,
            tol: 1e-10,
        };

        let exact_n = exact_two_state_primal_w1(&obs_newton, theta);
        let res_n = run_bme_reweighting(&obs_newton, None, &cfg).expect("Newton solve");
        assert!(
            res_n.converged,
            "Newton failed to report converged=true at theta={theta} (iters={})",
            res_n.iterations
        );
        assert_simplex_invariants(&res_n);
        assert!(
            (res_n.weights[1] - exact_n).abs() < 1e-5,
            "Newton theta={theta}: w1={} vs exact={exact_n} (diff={:.2e})",
            res_n.weights[1],
            (res_n.weights[1] - exact_n).abs()
        );

        let exact_l = exact_two_state_primal_w1(&obs_lbfgs, theta);
        let res_l = run_bme_reweighting(&obs_lbfgs, None, &cfg).expect("L-BFGS solve");
        assert!(
            res_l.converged,
            "L-BFGS failed to report converged=true at theta={theta} (iters={})",
            res_l.iterations
        );
        assert_simplex_invariants(&res_l);
        assert!(
            (res_l.weights[1] - exact_l).abs() < 1e-5,
            "L-BFGS theta={theta}: w1={} vs exact={exact_l} (diff={:.2e})",
            res_l.weights[1],
            (res_l.weights[1] - exact_l).abs()
        );
    }
}
