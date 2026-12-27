//! Independent numerical Bloch–McConnell validation suite for `nmr_core::zz_exchange` (`Spec 32`).
//!
//! Uses a completely independent classical 4th-order Runge–Kutta (RK4) ODE integrator simulating
//! `INEPT`, `t1`, `T_mix`, back-transfer, and `t2` periods without reusing any closed-form
//! propagator or Padé routine from `nmr_core::zz_exchange`.

use nmr_core::rng::Rng;
use nmr_core::zz_exchange::{
    convert_bimolecular_kon, expm_two_state_2x2, fit_four_curve, fit_global_shared_rates,
    fit_miloushev_composite_ratio, fit_trosy_four_operator, fit_zz_temperature_series,
    miloushev_x_theory, EtaParameterization, PeakObservationStatus, RateIdentifiabilitySource,
    TempRateDatum, ZzFitConfig, ZzObservation, ZzPeakKind, ZzPulseSequence, ZzResidueDataset,
    ZzTransferTimings, BOLTZMANN_J_PER_K, GAS_CONST_J_PER_MOL_K, PLANCK_J_S,
};

/// Independent RK4 integrator for linear homogeneous ODE `dy/dt = A * y` over `[0, duration]`.
fn rk4_integrate<const N: usize>(mat: &[[f64; N]; N], y0: [f64; N], duration: f64) -> [f64; N] {
    if duration <= 0.0 {
        return y0;
    }
    let steps = ((duration / 2.0e-4).ceil() as usize).clamp(40, 20_000);
    let dt = duration / steps as f64;
    let mul = |v: &[f64; N]| -> [f64; N] {
        let mut out = [0.0; N];
        for i in 0..N {
            let mut s = 0.0;
            for j in 0..N {
                s += mat[i][j] * v[j];
            }
            out[i] = s;
        }
        out
    };
    let mut y = y0;
    for _ in 0..steps {
        let k1 = mul(&y);
        let mut y2 = [0.0; N];
        for i in 0..N {
            y2[i] = y[i] + 0.5 * dt * k1[i];
        }
        let k2 = mul(&y2);
        let mut y3 = [0.0; N];
        for i in 0..N {
            y3[i] = y[i] + 0.5 * dt * k2[i];
        }
        let k3 = mul(&y3);
        let mut y4 = [0.0; N];
        for i in 0..N {
            y4[i] = y[i] + dt * k3[i];
        }
        let k4 = mul(&y4);
        for i in 0..N {
            y[i] += (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
    }
    y
}

/// Independent 2-state Bloch–McConnell pulse-sequence simulator covering:
/// forward `INEPT` -> `t1` labeling -> longitudinal `T_mix` (RK4) -> back-transfer -> `t2` detection.
#[allow(clippy::too_many_arguments)]
fn sim_2state_sequence(
    k_ab: f64,
    k_ba: f64,
    r1_a: f64,
    r1_b: f64,
    r2_a: f64,
    r2_b: f64,
    m_a0: f64,
    m_b0: f64,
    t_mix: f64,
    tau_inept: f64,
    t1_avg: f64,
    tau_back: f64,
    t2_scale_a: f64,
    t2_scale_b: f64,
) -> [f64; 4] {
    // 1. Forward INEPT (transverse decay on origin state).
    let inept_a = (-r2_a * tau_inept).exp();
    let inept_b = (-r2_b * tau_inept).exp();
    // 2. Indirect t1 labeling (average transverse decay).
    let t1_a = (-r2_a * t1_avg).exp();
    let t1_b = (-r2_b * t1_avg).exp();
    // 3. Longitudinal mixing period T_mix via independent RK4.
    let l2 = [[-(r1_a + k_ab), k_ba], [k_ab, -(r1_b + k_ba)]];
    let after_a = rk4_integrate(&l2, [m_a0 * inept_a * t1_a, 0.0], t_mix);
    let after_b = rk4_integrate(&l2, [0.0, m_b0 * inept_b * t1_b], t_mix);
    // 4. Reverse INEPT / back-transfer + t2 detection scaling on destination state.
    let det_a = (-r2_a * tau_back).exp() * t2_scale_a;
    let det_b = (-r2_b * tau_back).exp() * t2_scale_b;

    [
        det_a * after_a[0], // AA
        det_b * after_b[1], // BB
        det_b * after_a[1], // AB
        det_a * after_b[0], // BA
    ]
}

/// Independent 4-operator TROSY longitudinal Bloch–McConnell simulator covering:
/// `INEPT` / `TROSY` prep -> `t1` -> RK4 on `[Nz^A, 2NzHz^A, Nz^B, 2NzHz^B]` -> back-transfer -> `t2`.
#[allow(clippy::too_many_arguments)]
fn sim_trosy_4op_sequence(
    k_ab: f64,
    k_ba: f64,
    r1_a: f64,
    r1_b: f64,
    eta_z_a: f64,
    eta_z_b: f64,
    rho_hh_a: f64,
    rho_hh_b: f64,
    r2_a: f64,
    r2_b: f64,
    m_a0: f64,
    m_b0: f64,
    t_mix: f64,
    tau_inept: f64,
    tau_trosy: f64,
    t1_max: f64,
) -> [f64; 4] {
    let t_prep = 0.5 * tau_inept + 0.5 * tau_trosy + 0.25 * t1_max;
    let t_det = 0.5 * tau_inept + 0.5 * tau_trosy + 0.25 * t1_max;
    let pa = (-r2_a * t_prep).exp();
    let pb = (-r2_b * t_prep).exp();
    let da = (-r2_a * t_det).exp();
    let db = (-r2_b * t_det).exp();

    let l4 = [
        [-(r1_a + k_ab), -eta_z_a, k_ba, 0.0],
        [-eta_z_a, -(r1_a + rho_hh_a + k_ab), 0.0, k_ba],
        [k_ab, 0.0, -(r1_b + k_ba), -eta_z_b],
        [0.0, k_ab, -eta_z_b, -(r1_b + rho_hh_b + k_ba)],
    ];

    // Prepare TROSY longitudinal spin state 0.5 * (Nz + 2NzHz).
    let after_a = rk4_integrate(&l4, [0.5 * m_a0 * pa, 0.5 * m_a0 * pa, 0.0, 0.0], t_mix);
    let after_b = rk4_integrate(&l4, [0.0, 0.0, 0.5 * m_b0 * pb, 0.5 * m_b0 * pb], t_mix);

    [
        da * (after_a[0] + after_a[1]), // AA
        db * (after_b[2] + after_b[3]), // BB
        db * (after_a[2] + after_a[3]), // AB
        da * (after_b[0] + after_b[1]), // BA
    ]
}

#[allow(clippy::too_many_arguments)]
fn build_dataset_from_2state_rk4(
    residue: &str,
    delays: &[f64],
    k_ab: f64,
    k_ba: f64,
    r1_a: f64,
    r1_b: f64,
    r2_a: f64,
    r2_b: f64,
    sigma: f64,
    rng: &mut Rng,
) -> ZzResidueDataset {
    let p_b = k_ab / (k_ab + k_ba);
    let p_a = 1.0 - p_b;
    let mut obs = Vec::with_capacity(delays.len() * 4);
    for &t in delays {
        let intens = sim_2state_sequence(
            k_ab, k_ba, r1_a, r1_b, r2_a, r2_b, p_a, p_b, t, 0.0054, 0.015, 0.0054, 1.0, 0.85,
        );
        for (i, kind) in ZzPeakKind::ALL.into_iter().enumerate() {
            obs.push(ZzObservation {
                kind,
                t_mix_s: t,
                intensity: intens[i] + rng.normal(0.0, sigma),
                sigma,
                status: PeakObservationStatus::Observed,
            });
        }
    }
    ZzResidueDataset {
        residue: residue.to_string(),
        pulse_sequence: ZzPulseSequence::Conventional15N,
        timings: ZzTransferTimings {
            tau_inept_s: 0.0108,
            tau_trosy_s: 0.0,
            t1_max_s: 0.030,
            r2_a_s_inv: Some(r2_a),
            r2_b_s_inv: Some(r2_b),
        },
        observations: obs,
    }
}

#[test]
fn test_miloushev_2008_identity_below_1e10() {
    let cases = [
        (0.2, 0.8, 1.1, 1.7, 10.0, 18.0),
        (1.0, 1.0, 1.3, 1.3, 12.0, 12.0),
        (2.5, 7.5, 0.9, 2.4, 8.0, 22.0),
        (0.05, 0.45, 1.5, 2.2, 14.0, 26.0),
    ];
    let delays = [0.005, 0.02, 0.05, 0.12, 0.25, 0.5, 0.8];
    let mut max_err = 0.0_f64;

    for (k_ab, k_ba, r1_a, r1_b, r2_a, r2_b) in cases {
        let p_b = k_ab / (k_ab + k_ba);
        let p_a = 1.0 - p_b;
        for &t in &delays {
            // Verify both against independent RK4 simulator AND closed-form 2x2 propagator.
            let i_rk4 = sim_2state_sequence(
                k_ab, k_ba, r1_a, r1_b, r2_a, r2_b, p_a, p_b, t, 0.0054, 0.020, 0.0062, 1.15, 0.68,
            );
            let x_rk4 = (i_rk4[2] * i_rk4[3]) / (i_rk4[0] * i_rk4[1] - i_rk4[2] * i_rk4[3]);
            let x_th = miloushev_x_theory(k_ab, k_ba, r1_a, r1_b, t);
            let err_rk4 = (x_rk4 - x_th).abs() / x_th.max(1.0);
            max_err = max_err.max(err_rk4);

            // Also verify closed-form expm matches RK4 directly.
            let e = expm_two_state_2x2(k_ab, k_ba, r1_a, r1_b, t);
            let x_expm = (e[1][0] * e[0][1]) / (e[0][0] * e[1][1] - e[1][0] * e[0][1]);
            let err_expm = (x_expm - x_th).abs() / x_th.max(1.0);
            max_err = max_err.max(err_expm);
        }
    }

    println!("Miloushev 2008 identity max relative error: {max_err:.3e}");
    assert!(
        max_err < 1.0e-10,
        "Miloushev identity max error {max_err:.3e} >= 1e-10"
    );

    // Verify Miloushev fitter reports product-only identifiability without populations,
    // and enforces denom > 3*sigma_denom cutoff.
    let mut rng = Rng::new(77);
    let mut ds = build_dataset_from_2state_rk4(
        "A12",
        &[0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.8],
        0.5,
        1.5,
        1.1,
        1.8,
        10.0,
        18.0,
        0.002,
        &mut rng,
    );
    // Inject a very late noisy delay that fails denom > 3*sigma_denom.
    for kind in ZzPeakKind::ALL {
        ds.observations.push(ZzObservation {
            kind,
            t_mix_s: 5.0,
            intensity: 0.002,
            sigma: 0.01,
            status: PeakObservationStatus::Observed,
        });
    }
    let m_fit = fit_miloushev_composite_ratio(&ds, None, 60).unwrap();
    assert_eq!(
        m_fit.identifiability,
        RateIdentifiabilitySource::CompositeRatioProductOnly
    );
    assert!(m_fit.k_ab_from_pop.is_none() && m_fit.k_ba_from_pop.is_none());
    assert!(m_fit.rejected_count >= 1);
    let true_prod = 0.5 * 1.5;
    assert!(
        ((m_fit.product_rate_s2.value - true_prod) / true_prod).abs() < 0.10,
        "product rate {} vs true {}",
        m_fit.product_rate_s2.value,
        true_prod
    );

    // With external populations supplied, separate k_AB and k_BA are resolved.
    let m_pop = fit_miloushev_composite_ratio(&ds, Some(0.5 / 1.5), 60).unwrap();
    assert_eq!(
        m_pop.identifiability,
        RateIdentifiabilitySource::CompositeRatioWithKnownPopulations
    );
    assert!((m_pop.k_ab_from_pop.unwrap() - 0.5).abs() < 0.08);
    assert!((m_pop.k_ba_from_pop.unwrap() - 1.5).abs() < 0.15);
}

#[test]
fn test_validation_grid_bias_and_ci_coverage() {
    let kex_vals = [0.5_f64, 2.0, 10.0];
    let pb_vals = [0.10_f64, 0.25, 0.50];
    let r1_a = 1.1_f64;
    let r1_b = 1.8_f64;
    let r2_a = 10.0_f64;
    let r2_b = 18.0_f64;
    let sigma = 0.002_f64;
    let n_trials = 24usize;

    let mut rng = Rng::new(2026_3201);
    println!();
    println!(
        "{:<6} {:<6} {:<8} {:<8} {:<11} {:<11} {:<10} {:<10}",
        "k_ex", "p_B", "k_AB", "k_BA", "bias_kAB%", "bias_kBA%", "cov95_kAB", "cov95_kBA"
    );

    for &k_ex in &kex_vals {
        let delays: Vec<f64> = match k_ex {
            x if x < 1.0 => vec![0.02, 0.10, 0.20, 0.40, 0.65, 0.95, 1.30, 1.75, 2.20],
            x if x < 5.0 => vec![0.015, 0.05, 0.10, 0.18, 0.30, 0.45, 0.65, 0.90, 1.25],
            _ => vec![0.01, 0.02, 0.035, 0.06, 0.09, 0.14, 0.22, 0.32, 0.50],
        };
        for &p_b in &pb_vals {
            let k_ab_true = k_ex * p_b;
            let k_ba_true = k_ex * (1.0 - p_b);
            let mut sum_rel_ab = 0.0;
            let mut sum_rel_ba = 0.0;
            let mut cov_ab = 0usize;
            let mut cov_ba = 0usize;

            for trial in 0..n_trials {
                let ds = build_dataset_from_2state_rk4(
                    "G42", &delays, k_ab_true, k_ba_true, r1_a, r1_b, r2_a, r2_b, sigma, &mut rng,
                );
                let eta_ratio_true = (-(r2_b - r2_a) * 0.0054).exp() * 0.85;
                let cfg = ZzFitConfig {
                    eta_mode: EtaParameterization::FixedRatio {
                        eta_ratio: eta_ratio_true,
                    },
                    mc_replicates: 150,
                    seed: 10_000 + trial as u64 + (k_ex * 100.0) as u64 * 17 + (p_b * 100.0) as u64,
                    ..Default::default()
                };
                let fit = fit_four_curve(&ds, &cfg).unwrap();
                assert_eq!(
                    fit.identifiability,
                    RateIdentifiabilitySource::FullFourCurveFit
                );
                sum_rel_ab += (fit.k_ab.value - k_ab_true) / k_ab_true;
                sum_rel_ba += (fit.k_ba.value - k_ba_true) / k_ba_true;
                if fit.k_ab.ci95_lo <= k_ab_true && k_ab_true <= fit.k_ab.ci95_hi {
                    cov_ab += 1;
                }
                if fit.k_ba.ci95_lo <= k_ba_true && k_ba_true <= fit.k_ba.ci95_hi {
                    cov_ba += 1;
                }
            }

            let bias_ab = 100.0 * sum_rel_ab / n_trials as f64;
            let bias_ba = 100.0 * sum_rel_ba / n_trials as f64;
            let c_ab = cov_ab as f64 / n_trials as f64;
            let c_ba = cov_ba as f64 / n_trials as f64;
            println!(
                "{k_ex:<6.1} {p_b:<6.2} {k_ab_true:<8.3} {k_ba_true:<8.3} {bias_ab:+10.2}% {bias_ba:+10.2}% {c_ab:<10.2} {c_ba:<10.2}"
            );

            // Strict bias and calibrated 95% CI coverage checks across all 9 cells.
            assert!(
                bias_ab.abs() < 6.0 && bias_ba.abs() < 6.0,
                "excessive bias at k_ex={k_ex}, p_B={p_b}: kAB={bias_ab:+.2}%, kBA={bias_ba:+.2}%"
            );
            assert!(
                c_ab >= 0.75 && c_ba >= 0.75,
                "under-coverage at k_ex={k_ex}, p_B={p_b}: kAB={c_ab:.2}, kBA={c_ba:.2}"
            );
        }
    }
}

#[test]
fn test_gauge_symmetry_warning_and_shared_r1_recovery() {
    let delays = [0.02, 0.06, 0.12, 0.22, 0.35, 0.55, 0.85, 1.25];
    let mut rng = Rng::new(7777);

    // 1. Unequal R1_A != R1_B AND free eta_ratio => emits explicit gauge collinearity warning,
    //    while still recovering exact invariant product k_AB * k_BA.
    let ds_neq = build_dataset_from_2state_rk4(
        "G42", &delays, 0.7, 1.8, 1.1, 1.9, 10.0, 18.0, 0.001, &mut rng,
    );
    let fit_ratio = fit_four_curve(
        &ds_neq,
        &ZzFitConfig {
            eta_mode: EtaParameterization::Ratio,
            mc_replicates: 0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        fit_ratio
            .warnings
            .iter()
            .any(|w| w.contains("Gauge collinearity")),
        "expected explicit gauge collinearity warning"
    );
    let prod_fit = fit_ratio.k_ab.value * fit_ratio.k_ba.value;
    let prod_true = 0.7 * 1.8;
    assert!(
        ((prod_fit - prod_true) / prod_true).abs() < 0.03,
        "product rate {prod_fit:.4} vs true {prod_true:.4}"
    );

    // 2. Shared R1_A == R1_B with unknown unequal linewidths (eta_ratio != 1) => FULL RANK!
    let ds_eq = build_dataset_from_2state_rk4(
        "G43", &delays, 0.7, 1.8, 1.3, 1.3, 10.0, 18.0, 0.001, &mut rng,
    );
    let fit_shared = fit_four_curve(
        &ds_eq,
        &ZzFitConfig {
            eta_mode: EtaParameterization::RatioSharedR1,
            mc_replicates: 0,
            ..Default::default()
        },
    )
    .unwrap();
    let eta_true = (-(18.0_f64 - 10.0) * 0.0054).exp() * 0.85;
    assert!((fit_shared.k_ab.value - 0.7).abs() < 0.04);
    assert!((fit_shared.k_ba.value - 1.8).abs() < 0.08);
    assert!((fit_shared.eta_ratio.value - eta_true).abs() < 0.04);
}

#[test]
fn test_missing_cross_peak_upper_bound_censoring() {
    let delays = [0.05, 0.15, 0.30, 0.60, 1.00];
    let sigma = 0.005;
    let mut obs = Vec::new();
    for &t in &delays {
        obs.push(ZzObservation {
            kind: ZzPeakKind::AA,
            t_mix_s: t,
            intensity: 0.80 * (-1.2_f64 * t).exp(),
            sigma,
            status: PeakObservationStatus::Observed,
        });
        obs.push(ZzObservation {
            kind: ZzPeakKind::BB,
            t_mix_s: t,
            intensity: 0.20 * (-1.6_f64 * t).exp(),
            sigma,
            status: PeakObservationStatus::Observed,
        });
        obs.push(ZzObservation {
            kind: ZzPeakKind::AB,
            t_mix_s: t,
            intensity: 0.001,
            sigma,
            status: PeakObservationStatus::MissingBelowNoise,
        });
        obs.push(ZzObservation {
            kind: ZzPeakKind::BA,
            t_mix_s: t,
            intensity: 0.001,
            sigma,
            status: PeakObservationStatus::MissingBelowNoise,
        });
    }
    let ds = ZzResidueDataset {
        residue: "R55".to_string(),
        pulse_sequence: ZzPulseSequence::Conventional15N,
        timings: ZzTransferTimings::default(),
        observations: obs,
    };
    let fit = fit_four_curve(&ds, &ZzFitConfig::default()).unwrap();
    assert_eq!(
        fit.identifiability,
        RateIdentifiabilitySource::UpperBoundCensoredOnly
    );
    assert!(
        fit.k_ab.value.is_nan(),
        "must never silently return k_AB = 0"
    );
    assert!(
        fit.k_ba.value.is_nan(),
        "must never silently return k_BA = 0"
    );
    let cens = fit.censoring.expect("censoring block must be populated");
    let ub_ab = cens.k_ab_upper_s_inv.unwrap();
    let ub_ba = cens.k_ba_upper_s_inv.unwrap();
    assert!(
        ub_ab > 0.0 && ub_ab < 0.2,
        "unexpected k_AB upper bound: {ub_ab}"
    );
    assert!(
        ub_ba > ub_ab && ub_ba < 0.8,
        "unexpected k_BA upper bound: {ub_ba}"
    );
}

#[test]
fn test_global_homogeneity_ftest_and_aicc_bic() {
    let delays = [0.02, 0.06, 0.12, 0.22, 0.35, 0.55, 0.85, 1.25];
    let mut rng = Rng::new(4242);

    // 1. Homogeneous dataset: 3 residues sharing (k_AB = 0.8, k_BA = 2.4) with distinct R1 values.
    let hom = vec![
        build_dataset_from_2state_rk4(
            "R1", &delays, 0.8, 2.4, 1.0, 1.6, 10.0, 15.0, 0.003, &mut rng,
        ),
        build_dataset_from_2state_rk4(
            "R2", &delays, 0.8, 2.4, 1.4, 2.1, 10.0, 15.0, 0.003, &mut rng,
        ),
        build_dataset_from_2state_rk4(
            "R3", &delays, 0.8, 2.4, 0.9, 1.9, 10.0, 15.0, 0.003, &mut rng,
        ),
    ];
    let eta_hom = (-(15.0_f64 - 10.0) * 0.0054).exp() * 0.85;
    let cfg = ZzFitConfig {
        eta_mode: EtaParameterization::FixedRatio { eta_ratio: eta_hom },
        ..Default::default()
    };
    let g_hom = fit_global_shared_rates(&hom, &cfg).unwrap();
    assert!(
        g_hom.homogeneity.f_test_accepts_global,
        "expected homogeneous F-test accept, got p={:.3e}",
        g_hom.homogeneity.f_p_value
    );
    assert!(g_hom.homogeneity.aicc_prefers_global);
    assert!(g_hom.homogeneity.bic_prefers_global);
    assert!(g_hom.homogeneity.delta_aicc < 0.0);
    assert!(g_hom.homogeneity.delta_bic < 0.0);
    println!(
        "global hom: k_AB={:.4} (se={:.4}), k_BA={:.4} (se={:.4}), chi2_g={:.2}, chi2_i={:.2}, p={:.3e}, dAICc={:+.2}, dBIC={:+.2}",
        g_hom.k_ab_global.value,
        g_hom.k_ab_global.std_err,
        g_hom.k_ba_global.value,
        g_hom.k_ba_global.std_err,
        g_hom.homogeneity.chi2_global,
        g_hom.homogeneity.chi2_indep,
        g_hom.homogeneity.f_p_value,
        g_hom.homogeneity.delta_aicc,
        g_hom.homogeneity.delta_bic
    );
    assert!((g_hom.k_ab_global.value - 0.8).abs() < 0.08);
    assert!((g_hom.k_ba_global.value - 2.4).abs() < 0.15);

    // 2. Heterogeneous two-process dataset: clearly distinct rates.
    let het = vec![
        build_dataset_from_2state_rk4(
            "R1", &delays, 0.6, 1.8, 1.0, 1.6, 10.0, 15.0, 0.003, &mut rng,
        ),
        build_dataset_from_2state_rk4(
            "R2", &delays, 0.6, 1.8, 1.3, 1.9, 10.0, 15.0, 0.003, &mut rng,
        ),
        build_dataset_from_2state_rk4(
            "R3", &delays, 2.5, 4.0, 1.1, 2.0, 10.0, 15.0, 0.003, &mut rng,
        ),
    ];
    let g_het = fit_global_shared_rates(&het, &cfg).unwrap();
    assert!(!g_het.homogeneity.f_test_accepts_global);
    assert!(!g_het.homogeneity.aicc_prefers_global);
    assert!(!g_het.homogeneity.bic_prefers_global);
    assert!(g_het.homogeneity.f_p_value < 1.0e-6);
    assert!(g_het.homogeneity.delta_aicc > 0.0);
    assert!(g_het.homogeneity.delta_bic > 0.0);
}

#[test]
fn test_eyring_arrhenius_covariance_and_bimolecular_kon() {
    // True Eyring parameters representative of slow protein-DNA translocation.
    let dh_true_kj = 68.5_f64;
    let ds_true_j = 18.0_f64;
    let temps = [283.15, 288.15, 293.15, 298.15, 303.15, 308.15];
    let mut rng = Rng::new(9090);
    let pts: Vec<TempRateDatum> = temps
        .iter()
        .map(|&t| {
            let k_true = (BOLTZMANN_J_PER_K * t / PLANCK_J_S)
                * (ds_true_j / GAS_CONST_J_PER_MOL_K
                    - (dh_true_kj * 1000.0) / (GAS_CONST_J_PER_MOL_K * t))
                    .exp();
            let err = 0.015 * k_true;
            TempRateDatum {
                temperature_k: t,
                rate_s_inv: k_true + rng.normal(0.0, err),
                rate_err_s_inv: Some(err),
            }
        })
        .collect();

    let (ey, ar) = fit_zz_temperature_series(&pts).unwrap();
    assert!(ey.weighted && ar.weighted);
    assert!((ey.dh_kj_per_mol - dh_true_kj).abs() < 3.0);
    assert!((ey.ds_j_per_mol_k - ds_true_j).abs() < 10.0);
    // Physiological temperature range produces strong positive enthalpy-entropy correlation.
    assert!(
        ey.corr_dh_ds > 0.99,
        "expected strong positive corr(dH‡, dS‡), got {}",
        ey.corr_dh_ds
    );
    // Covariance matrix consistency.
    assert!((ey.cov_2x2[0][1] - ey.cov_2x2[1][0]).abs() < 1e-12);
    assert!((ey.cov_2x2[0][0].sqrt() - ey.dh_se_kj_per_mol).abs() < 1e-12);
    assert!((ey.cov_2x2[1][1].sqrt() - ey.ds_se_j_per_mol_k).abs() < 1e-12);
    assert!(ar.r_squared > 0.995 && ey.r_squared > 0.995);

    // Bimolecular conversion: k_app = 12.0 +/- 0.6 s^-1, [L] = 1.5e-4 +/- 7.5e-6 M.
    let kon = convert_bimolecular_kon(12.0, 0.6, 1.5e-4, 7.5e-6).unwrap();
    assert!((kon.k_on_m_inv_s_inv - 8.0e4).abs() < 1e-6);
    // Relative errors are 5% and 5%, combined = 5% * sqrt(2).
    let expected_err = 8.0e4 * (0.05_f64.hypot(0.05));
    assert!((kon.k_on_err_m_inv_s_inv - expected_err).abs() < 1e-6);
}

#[test]
fn test_trosy_4op_artifact_and_imbalance_recovery() {
    let k_ab = 0.7_f64;
    let k_ba = 1.8_f64;
    let r1_a = 0.9_f64;
    let r1_b = 1.4_f64;
    let eta_z_a = -0.35_f64; // strong longitudinal DD/CSA cross-correlation
    let eta_z_b = -0.25_f64;
    let rho_hh_a = 1.6_f64; // significant amide spin-flip rate
    let rho_hh_b = 1.1_f64;
    let r2_a = 18.0_f64;
    let r2_b = 26.0_f64;
    let p_b = k_ab / (k_ab + k_ba);
    let p_a = 1.0 - p_b;
    let delays = [0.015, 0.04, 0.08, 0.14, 0.22, 0.35, 0.55, 0.85, 1.25];
    let sigma = 0.001_f64;

    let mut obs = Vec::new();
    for &t in &delays {
        let intens = sim_trosy_4op_sequence(
            k_ab, k_ba, r1_a, r1_b, eta_z_a, eta_z_b, rho_hh_a, rho_hh_b, r2_a, r2_b, p_a, p_b, t,
            0.0108, 0.0108, 0.030,
        );
        for (i, kind) in ZzPeakKind::ALL.into_iter().enumerate() {
            obs.push(ZzObservation {
                kind,
                t_mix_s: t,
                intensity: intens[i],
                sigma,
                status: PeakObservationStatus::Observed,
            });
        }
    }
    let ds = ZzResidueDataset {
        residue: "W108".to_string(),
        pulse_sequence: ZzPulseSequence::Trosy15N,
        timings: ZzTransferTimings {
            tau_inept_s: 0.0108,
            tau_trosy_s: 0.0108,
            t1_max_s: 0.030,
            r2_a_s_inv: Some(r2_a),
            r2_b_s_inv: Some(r2_b),
        },
        observations: obs,
    };

    let cfg = ZzFitConfig {
        // Transfer attenuation is already modeled explicitly from ds.timings.
        eta_mode: EtaParameterization::FixedRatio { eta_ratio: 1.0 },
        mc_replicates: 0,
        max_iters: 120,
        ..Default::default()
    };
    let fit_2s = fit_four_curve(&ds, &cfg).unwrap();
    let fit_4op = fit_trosy_four_operator(&ds, &cfg, false).unwrap();
    let fit_4op_free = fit_trosy_four_operator(&ds, &cfg, true).unwrap();
    println!(
        "trosy 2s:   k_AB={:.4}, k_BA={:.4}, chi2={:.3e}",
        fit_2s.k_ab.value, fit_2s.k_ba.value, fit_2s.chi2
    );
    println!(
        "trosy 4sh:  k_AB={:.4}, k_BA={:.4}, chi2={:.3e}, eta_z={:.4}, rho_hh={:.4}",
        fit_4op.k_ab.value,
        fit_4op.k_ba.value,
        fit_4op.chi2,
        fit_4op.params.eta_z_a,
        fit_4op.params.rho_hh_a
    );
    println!(
        "trosy 4fr:  k_AB={:.4}, k_BA={:.4}, chi2={:.3e}, eta_z=({:.4},{:.4}), rho_hh=({:.4},{:.4})",
        fit_4op_free.k_ab.value,
        fit_4op_free.k_ba.value,
        fit_4op_free.chi2,
        fit_4op_free.params.eta_z_a,
        fit_4op_free.params.eta_z_b,
        fit_4op_free.params.rho_hh_a,
        fit_4op_free.params.rho_hh_b
    );
    assert_eq!(fit_4op.pulse_sequence, ZzPulseSequence::Trosy15N);
    assert_eq!(
        fit_4op.identifiability,
        RateIdentifiabilitySource::TrosyFourOperatorFit
    );
    // 4-operator TROSY model should achieve dramatically better fit (lower chi2) than 2-state
    // when eta_z and rho_HH produce biexponential longitudinal evolution.
    assert!(
        fit_4op.chi2 < fit_2s.chi2,
        "expected 4-op chi2 ({:.3e}) < 2-state chi2 ({:.3e})",
        fit_4op.chi2,
        fit_2s.chi2
    );
    assert!(
        ((fit_4op.k_ab.value - k_ab) / k_ab).abs() < 0.05,
        "4-op k_AB {} vs true {k_ab}",
        fit_4op.k_ab.value
    );
    assert!(
        ((fit_4op.k_ba.value - k_ba) / k_ba).abs() < 0.05,
        "4-op k_BA {} vs true {k_ba}",
        fit_4op.k_ba.value
    );
}
