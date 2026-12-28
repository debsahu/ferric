//! Independent numerical Bloch–McConnell validation suite for `nmr_core::zz_exchange` (`Spec 32`).
//!
//! Uses a completely independent classical 4th-order Runge–Kutta (RK4) ODE integrator simulating
//! `INEPT`, `t1`, `T_mix`, back-transfer, and `t2` periods without reusing any closed-form
//! propagator or Padé routine from `nmr_core::zz_exchange`.

use nmr_core::rng::Rng;
use nmr_core::zz_exchange::{
    convert_bimolecular_kon, expm_two_state_2x2, fit_four_curve, fit_global_shared_rates,
    fit_miloushev_composite_ratio, fit_trosy_four_operator, fit_zz_temperature_series,
    miloushev_x_theory, predict_peak_intensity, EtaParameterization, GlobalZzFitResult,
    MiloushevFitResult, PeakObservationStatus, RateIdentifiabilitySource, TempRateDatum,
    TrosyFourOpFitResult, ZzFitConfig, ZzMeasurabilityWarning, ZzObservation, ZzPeakKind,
    ZzPulseSequence, ZzResidueDataset, ZzResidueFitResult, ZzTransferTimings, BOLTZMANN_J_PER_K,
    GAS_CONST_J_PER_MOL_K, PLANCK_J_S,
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
    let inept_a = (-r2_a * tau_inept).exp();
    let inept_b = (-r2_b * tau_inept).exp();
    let t1_a = (-r2_a * t1_avg).exp();
    let t1_b = (-r2_b * t1_avg).exp();
    let l2 = [[-(r1_a + k_ab), k_ba], [k_ab, -(r1_b + k_ba)]];
    let after_a = rk4_integrate(&l2, [m_a0 * inept_a * t1_a, 0.0], t_mix);
    let after_b = rk4_integrate(&l2, [0.0, m_b0 * inept_b * t1_b], t_mix);
    let det_a = (-r2_a * tau_back).exp() * t2_scale_a;
    let det_b = (-r2_b * tau_back).exp() * t2_scale_b;
    [
        det_a * after_a[0],
        det_b * after_b[1],
        det_b * after_a[1],
        det_a * after_b[0],
    ]
}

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
    let after_a = rk4_integrate(&l4, [0.5 * m_a0 * pa, 0.5 * m_a0 * pa, 0.0, 0.0], t_mix);
    let after_b = rk4_integrate(&l4, [0.0, 0.0, 0.5 * m_b0 * pb, 0.5 * m_b0 * pb], t_mix);
    [
        da * (after_a[0] + after_a[1]),
        db * (after_b[2] + after_b[3]),
        db * (after_a[2] + after_a[3]),
        da * (after_b[0] + after_b[1]),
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
        timings: ZzTransferTimings::default(),
        observations: obs,
    }
}

#[test]
fn test_z1_default_ratio_mode_reports_product_only_with_calibrated_coverage() {
    let regimes = [(0.8, 2.4), (3.0, 6.0), (0.3, 1.5), (1.0, 1.0)];
    let delays = [0.015, 0.04, 0.08, 0.14, 0.24, 0.38, 0.58, 0.85, 1.25];
    let mut rng = Rng::new(1111);
    let n_trials = 30usize;

    for &(k_ab, k_ba) in &regimes {
        let prod_true = k_ab * k_ba;
        let mut cov_prod = 0usize;
        let mut sum_rel = 0.0;
        for tr in 0..n_trials {
            let ds = build_dataset_from_2state_rk4(
                "G42", &delays, k_ab, k_ba, 1.1, 1.9, 10.0, 18.0, 0.002, &mut rng,
            );
            let cfg = ZzFitConfig {
                eta_mode: EtaParameterization::Ratio,
                mc_replicates: 120,
                seed: 500 + tr as u64 + (k_ab * 100.0) as u64 * 31,
                ..Default::default()
            };
            let fit = fit_four_curve(&ds, &cfg).unwrap();
            assert_eq!(
                fit.identifiability,
                RateIdentifiabilitySource::TwoStateProductOnly
            );
            // Separate rates MUST be None in numeric output (never bogus tight CIs).
            assert!(fit.k_ab.is_none() && fit.k_ba.is_none());
            assert!(fit.k_ex.is_none() && fit.p_b.is_none());
            assert!(fit.r1_a.is_none() && fit.r1_b.is_none() && fit.eta_ratio.is_none());
            let pe = fit.product_rate_s2.expect("product_rate_s2 must be Some");
            sum_rel += (pe.value - prod_true) / prod_true;
            if pe.ci95_lo <= prod_true && prod_true <= pe.ci95_hi {
                cov_prod += 1;
            }
            if tr == 0 {
                // JSON round-trip must succeed losslessly with None -> null -> None.
                let json = serde_json::to_string(&fit).unwrap();
                let back: nmr_core::zz_exchange::ZzResidueFitResult =
                    serde_json::from_str(&json).unwrap();
                assert!(back.k_ab.is_none() && back.product_rate_s2.is_some());
            }
        }
        let cov = cov_prod as f64 / n_trials as f64;
        let bias = 100.0 * sum_rel / n_trials as f64;
        println!("Z1 product-only ({k_ab:.1},{k_ba:.1}): bias={bias:+.2}%, cov95={cov:.2}");
        assert!(bias.abs() < 4.0, "product bias {bias:+.2}% too high");
        assert!(cov >= 0.80, "product coverage {cov:.2} too low");
    }
}

#[test]
fn test_z2_global_ratio_mode_tests_product_only_with_r_minus_1_df() {
    let delays = [0.02, 0.06, 0.12, 0.22, 0.35, 0.55, 0.85, 1.25];
    let mut rng = Rng::new(2222);
    let prod = 1.6_f64;

    // Three different processes sharing the SAME product k_AB * k_BA = 1.6:
    // k_AB = 0.7, 1.0, 1.6.
    let same_prod = vec![
        build_dataset_from_2state_rk4(
            "R1",
            &delays,
            0.7,
            prod / 0.7,
            1.0,
            1.6,
            10.0,
            15.0,
            0.002,
            &mut rng,
        ),
        build_dataset_from_2state_rk4(
            "R2",
            &delays,
            1.0,
            prod / 1.0,
            1.3,
            1.9,
            11.0,
            17.0,
            0.002,
            &mut rng,
        ),
        build_dataset_from_2state_rk4(
            "R3",
            &delays,
            1.6,
            prod / 1.6,
            0.9,
            2.1,
            12.0,
            19.0,
            0.002,
            &mut rng,
        ),
    ];
    let g_sp = fit_global_shared_rates(&same_prod, &ZzFitConfig::default()).unwrap();
    assert_eq!(
        g_sp.identifiability,
        RateIdentifiabilitySource::TwoStateProductOnly
    );
    assert_eq!(g_sp.homogeneity.df_diff, 2); // R - 1 = 3 - 1 = 2 (NOT 4!)
    assert!(!g_sp.homogeneity.distinguishes_same_product_rates);
    assert!(g_sp.k_ab_global.is_none() && g_sp.k_ba_global.is_none());
    let pg = g_sp
        .product_rate_global
        .expect("product_rate_global must be finite Some");
    assert!(pg.std_err.is_finite() && pg.std_err > 0.0);
    assert!(g_sp
        .warnings
        .iter()
        .any(|w| w.contains("CANNOT distinguish")));

    // True homogeneous single process in Ratio mode: finite product SE (no NaN!).
    let hom = vec![
        build_dataset_from_2state_rk4(
            "R1", &delays, 1.0, 1.0, 1.0, 1.6, 10.0, 15.0, 0.002, &mut rng,
        ),
        build_dataset_from_2state_rk4(
            "R2", &delays, 1.0, 1.0, 1.4, 2.0, 11.0, 16.0, 0.002, &mut rng,
        ),
        build_dataset_from_2state_rk4(
            "R3", &delays, 1.0, 1.0, 0.9, 1.8, 12.0, 17.0, 0.002, &mut rng,
        ),
    ];
    let g_hom = fit_global_shared_rates(&hom, &ZzFitConfig::default()).unwrap();
    let p_hom = g_hom.product_rate_global.unwrap();
    assert!((p_hom.value - 1.0).abs() < 0.08);
    assert!(p_hom.std_err.is_finite() && p_hom.std_err > 0.0);
    assert!(g_hom.homogeneity.f_test_accepts_global);

    // Distinct products (0.6*1.8=1.08 vs 2.5*4.0=10.0) are decisively rejected even in Ratio mode.
    let diff_prod = vec![
        build_dataset_from_2state_rk4(
            "R1", &delays, 0.6, 1.8, 1.0, 1.6, 10.0, 15.0, 0.002, &mut rng,
        ),
        build_dataset_from_2state_rk4(
            "R2", &delays, 0.6, 1.8, 1.3, 1.9, 10.0, 15.0, 0.002, &mut rng,
        ),
        build_dataset_from_2state_rk4(
            "R3", &delays, 2.5, 4.0, 1.1, 2.0, 10.0, 15.0, 0.002, &mut rng,
        ),
    ];
    let g_dp = fit_global_shared_rates(&diff_prod, &ZzFitConfig::default()).unwrap();
    assert!(!g_dp.homogeneity.f_test_accepts_global);
    assert!(g_dp.homogeneity.f_p_value < 1.0e-6);
}

#[test]
fn test_z3_fixed_ratio_uncertainty_propagation() {
    let delays = [0.02, 0.06, 0.12, 0.22, 0.35, 0.55, 0.85, 1.25];
    let mut rng = Rng::new(3333);
    let eta_true = (-(18.0_f64 - 10.0) * 0.0054).exp() * 0.85;
    let ds = build_dataset_from_2state_rk4(
        "V18", &delays, 0.8, 2.4, 1.1, 1.8, 10.0, 18.0, 0.002, &mut rng,
    );

    let fit_exact = fit_four_curve(
        &ds,
        &ZzFitConfig {
            eta_mode: EtaParameterization::FixedRatio {
                eta_ratio: eta_true,
                eta_ratio_sd: 0.0,
            },
            mc_replicates: 150,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(fit_exact.eta_assumption.contains("exact assumed"));
    assert!(fit_exact
        .warnings
        .iter()
        .any(|w| w.contains("conditional on an exact assumed")));

    // Supply ratio perturbed by 15% with matching 15% sd -> SE widens and CI still covers true k_AB=0.8.
    let eta_pert = eta_true * 1.15;
    let eta_sd = eta_true * 0.15;
    let fit_unc = fit_four_curve(
        &ds,
        &ZzFitConfig {
            eta_mode: EtaParameterization::FixedRatio {
                eta_ratio: eta_pert,
                eta_ratio_sd: eta_sd,
            },
            mc_replicates: 150,
            ..Default::default()
        },
    )
    .unwrap();
    let se_exact = fit_exact.k_ab.unwrap().std_err;
    let k_unc = fit_unc.k_ab.unwrap();
    assert!(fit_unc.eta_assumption.contains("+-"));
    assert!(
        k_unc.std_err > 2.0 * se_exact,
        "expected propagated SE ({:.4}) >> exact SE ({:.4})",
        k_unc.std_err,
        se_exact
    );
    assert!(
        k_unc.ci95_lo <= 0.8 && 0.8 <= k_unc.ci95_hi,
        "propagated 95% CI [{:.3}, {:.3}] should cover true 0.8",
        k_unc.ci95_lo,
        k_unc.ci95_hi
    );
}

#[test]
fn test_z5_partial_censoring_warns_and_avoids_full_fit_label() {
    let delays = [0.01, 0.025, 0.05, 0.10, 0.20, 0.35, 0.55, 0.85, 1.25];
    let mut rng = Rng::new(5555);
    let eta_true = (-(18.0_f64 - 10.0) * 0.0054).exp() * 0.85;
    let mut ds = build_dataset_from_2state_rk4(
        "L25", &delays, 0.25, 1.2, 1.1, 1.8, 10.0, 18.0, 0.005, &mut rng,
    );
    // Mark weak cross-peak observations (< 3 * sigma) as MissingBelowNoise.
    for o in &mut ds.observations {
        if matches!(o.kind, ZzPeakKind::AB | ZzPeakKind::BA) && o.intensity < 3.0 * o.sigma {
            o.status = PeakObservationStatus::MissingBelowNoise;
        }
    }
    let fit = fit_four_curve(
        &ds,
        &ZzFitConfig {
            eta_mode: EtaParameterization::FixedRatio {
                eta_ratio: eta_true,
                eta_ratio_sd: 0.0,
            },
            mc_replicates: 0,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        fit.identifiability,
        RateIdentifiabilitySource::PartiallyCensoredFourCurve
    );
    assert!(!fit.ci_reliable);
    assert!(fit
        .measurability_flags
        .contains(&ZzMeasurabilityWarning::PartialCensoringBiasRisk));
    assert!(fit.warnings.iter().any(|w| w.contains("left-censoring")));
    // Verify one-sided upper-limit residual keeps k_AB close to true 0.25 (not severely upward biased).
    let kab = fit.k_ab.unwrap().value;
    println!("Z5 partially censored k_AB={kab:.4} (true 0.25)");
    assert!(
        kab < 0.36,
        "expected upper-limit constraint to curb upward bias, got {kab}"
    );
}

#[test]
fn test_z6_trosy_4op_never_returns_zero_when_missing_and_handles_ratio_mode() {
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
        pulse_sequence: ZzPulseSequence::Trosy15N,
        timings: ZzTransferTimings::default(),
        observations: obs,
    };
    let fit = fit_trosy_four_operator(&ds, &ZzFitConfig::default(), false).unwrap();
    assert_eq!(
        fit.identifiability,
        RateIdentifiabilitySource::UpperBoundCensoredOnly
    );
    assert!(fit.k_ab.is_none() && fit.k_ba.is_none());
    let cens = fit.censoring.expect("censoring bounds must be present");
    assert!(cens.k_ab_upper_s_inv.unwrap() > 0.0);
    assert!(cens.k_ba_upper_s_inv.unwrap() > 0.0);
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
            let i_rk4 = sim_2state_sequence(
                k_ab, k_ba, r1_a, r1_b, r2_a, r2_b, p_a, p_b, t, 0.0054, 0.020, 0.0062, 1.15, 0.68,
            );
            let x_rk4 = (i_rk4[2] * i_rk4[3]) / (i_rk4[0] * i_rk4[1] - i_rk4[2] * i_rk4[3]);
            let x_th = miloushev_x_theory(k_ab, k_ba, r1_a, r1_b, t);
            max_err = max_err.max((x_rk4 - x_th).abs() / x_th.max(1.0));

            let e = expm_two_state_2x2(k_ab, k_ba, r1_a, r1_b, t);
            let x_expm = (e[1][0] * e[0][1]) / (e[0][0] * e[1][1] - e[1][0] * e[0][1]);
            max_err = max_err.max((x_expm - x_th).abs() / x_th.max(1.0));
        }
    }
    println!("Miloushev 2008 identity max relative error: {max_err:.3e}");
    assert!(max_err < 1.0e-10);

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
    assert!(((m_fit.product_rate_s2.value - 0.75) / 0.75).abs() < 0.10);
}

#[test]
fn test_validation_grid_bias_and_ci_coverage_conditional_on_exact_ratio() {
    let kex_vals = [0.5_f64, 2.0, 10.0];
    let pb_vals = [0.10_f64, 0.25, 0.50];
    let (r1_a, r1_b, r2_a, r2_b, sigma) = (1.1_f64, 1.8_f64, 10.0_f64, 18.0_f64, 0.002_f64);
    let eta_ratio_true = (-(r2_b - r2_a) * 0.0054).exp() * 0.85;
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
            let (mut sum_ab, mut sum_ba, mut cov_ab, mut cov_ba) = (0.0, 0.0, 0usize, 0usize);
            for trial in 0..n_trials {
                let ds = build_dataset_from_2state_rk4(
                    "G42", &delays, k_ab_true, k_ba_true, r1_a, r1_b, r2_a, r2_b, sigma, &mut rng,
                );
                let fit = fit_four_curve(
                    &ds,
                    &ZzFitConfig {
                        eta_mode: EtaParameterization::FixedRatio {
                            eta_ratio: eta_ratio_true,
                            eta_ratio_sd: 0.0,
                        },
                        mc_replicates: 150,
                        seed: 10_000
                            + trial as u64
                            + (k_ex * 100.0) as u64 * 17
                            + (p_b * 100.0) as u64,
                        ..Default::default()
                    },
                )
                .unwrap();
                let kab = fit.k_ab.unwrap();
                let kba = fit.k_ba.unwrap();
                sum_ab += (kab.value - k_ab_true) / k_ab_true;
                sum_ba += (kba.value - k_ba_true) / k_ba_true;
                if kab.ci95_lo <= k_ab_true && k_ab_true <= kab.ci95_hi {
                    cov_ab += 1;
                }
                if kba.ci95_lo <= k_ba_true && k_ba_true <= kba.ci95_hi {
                    cov_ba += 1;
                }
            }
            let (bab, bba) = (
                100.0 * sum_ab / n_trials as f64,
                100.0 * sum_ba / n_trials as f64,
            );
            let (cab, cba) = (
                cov_ab as f64 / n_trials as f64,
                cov_ba as f64 / n_trials as f64,
            );
            println!(
                "{k_ex:<6.1} {p_b:<6.2} {k_ab_true:<8.3} {k_ba_true:<8.3} {bab:+10.2}% {bba:+10.2}% {cab:<10.2} {cba:<10.2}"
            );
            assert!(bab.abs() < 6.0 && bba.abs() < 6.0);
            assert!(cab >= 0.75 && cba >= 0.75);
        }
    }
}

#[test]
fn test_global_homogeneity_fixed_ratio_and_shared_r1() {
    let delays = [0.02, 0.06, 0.12, 0.22, 0.35, 0.55, 0.85, 1.25];
    let mut rng = Rng::new(4242);
    let eta_hom = (-(15.0_f64 - 10.0) * 0.0054).exp() * 0.85;
    let cfg = ZzFitConfig {
        eta_mode: EtaParameterization::FixedRatio {
            eta_ratio: eta_hom,
            eta_ratio_sd: 0.0,
        },
        ..Default::default()
    };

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
    let g_hom = fit_global_shared_rates(&hom, &cfg).unwrap();
    assert!(g_hom.homogeneity.distinguishes_same_product_rates);
    assert_eq!(g_hom.homogeneity.df_diff, 4);
    assert!(g_hom.homogeneity.f_test_accepts_global);
    assert!(g_hom.homogeneity.aicc_prefers_global && g_hom.homogeneity.bic_prefers_global);
    assert!((g_hom.k_ab_global.unwrap().value - 0.8).abs() < 0.08);
    assert!((g_hom.k_ba_global.unwrap().value - 2.4).abs() < 0.15);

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
    assert!(!g_het.homogeneity.aicc_prefers_global && !g_het.homogeneity.bic_prefers_global);
    assert!(g_het.homogeneity.f_p_value < 1.0e-6);

    // Shared R1 mode recovers unknown unequal linewidths cleanly.
    let ds_eq = build_dataset_from_2state_rk4(
        "G43", &delays, 0.7, 1.8, 1.3, 1.3, 10.0, 18.0, 0.001, &mut rng,
    );
    let fit_eq = fit_four_curve(
        &ds_eq,
        &ZzFitConfig {
            eta_mode: EtaParameterization::RatioSharedR1,
            mc_replicates: 0,
            ..Default::default()
        },
    )
    .unwrap();
    let eta_eq_true = (-(18.0_f64 - 10.0) * 0.0054).exp() * 0.85;
    assert!((fit_eq.k_ab.unwrap().value - 0.7).abs() < 0.04);
    assert!((fit_eq.k_ba.unwrap().value - 1.8).abs() < 0.08);
    assert!((fit_eq.eta_ratio.unwrap().value - eta_eq_true).abs() < 0.04);
}

#[test]
fn test_eyring_arrhenius_covariance_and_bimolecular_kon() {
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
    assert!(ey.corr_dh_ds > 0.99);
    assert!(ar.r_squared > 0.995 && ey.r_squared > 0.995);

    let kon = convert_bimolecular_kon(12.0, 0.6, 1.5e-4, 7.5e-6).unwrap();
    assert!((kon.k_on_m_inv_s_inv - 8.0e4).abs() < 1e-6);
    assert!((kon.k_on_err_m_inv_s_inv - 8.0e4 * 0.05_f64.hypot(0.05)).abs() < 1e-6);
}

#[test]
fn test_z7_trosy_mismatch_warning_and_4op_recovery() {
    let (k_ab, k_ba, r1_a, r1_b) = (0.7_f64, 1.8_f64, 0.9_f64, 1.4_f64);
    let (eta_z_a, eta_z_b, rho_hh_a, rho_hh_b) = (-0.35_f64, -0.25_f64, 1.6_f64, 1.1_f64);
    let (r2_a, r2_b) = (18.0_f64, 26.0_f64);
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

    let cfg_fixed = ZzFitConfig {
        eta_mode: EtaParameterization::FixedRatio {
            eta_ratio: 1.0,
            eta_ratio_sd: 0.0,
        },
        mc_replicates: 0,
        max_iters: 120,
        ..Default::default()
    };

    // Z7: Running TROSY-tagged data through 2-state fit emits ModelMismatch, PoorGoodnessOfFit,
    // and ignored-timings warnings, and marks ci_reliable = false!
    let fit_2s = fit_four_curve(&ds, &cfg_fixed).unwrap();
    assert!(!fit_2s.ci_reliable);
    assert!(fit_2s
        .measurability_flags
        .contains(&ZzMeasurabilityWarning::ModelMismatch));
    assert!(fit_2s
        .measurability_flags
        .contains(&ZzMeasurabilityWarning::PoorGoodnessOfFit));
    assert!(fit_2s.warnings.iter().any(|w| w.contains("not propagated")));

    // 4-op TROSY with FixedRatio recovers exact rates.
    let fit_4op_sh = fit_trosy_four_operator(&ds, &cfg_fixed, false).unwrap();
    let fit_4op_fr = fit_trosy_four_operator(&ds, &cfg_fixed, true).unwrap();
    assert_eq!(
        fit_4op_fr.identifiability,
        RateIdentifiabilitySource::TrosyFourOperatorFit
    );
    assert!(fit_4op_sh.chi2 < fit_2s.chi2);
    assert!((fit_4op_sh.k_ab.unwrap().value - k_ab).abs() < 0.02);
    assert!((fit_4op_sh.k_ba.unwrap().value - k_ba).abs() < 0.04);
    assert!((fit_4op_fr.k_ab.unwrap().value - k_ab).abs() < 1.0e-4);
    assert!((fit_4op_fr.k_ba.unwrap().value - k_ba).abs() < 1.0e-4);

    // Z6: 4-op TROSY in free Ratio mode returns ProductOnly with k_ab/k_ba = None.
    let fit_4op_ratio = fit_trosy_four_operator(
        &ds,
        &ZzFitConfig {
            mc_replicates: 0,
            ..Default::default()
        },
        false,
    )
    .unwrap();
    assert_eq!(
        fit_4op_ratio.identifiability,
        RateIdentifiabilitySource::TrosyFourOperatorProductOnly
    );
    assert!(fit_4op_ratio.k_ab.is_none() && fit_4op_ratio.k_ba.is_none());
    assert!(fit_4op_ratio.product_rate_s2.is_some());
}

#[test]
fn test_y1_product_only_params_reproduce_exact_chi2_for_skewed_rates() {
    let delays = [0.015, 0.04, 0.08, 0.14, 0.24, 0.38, 0.58, 0.85, 1.25];
    let mut rng = Rng::new(7171);
    let cases = [(0.8, 2.4), (3.0, 6.0), (0.5, 6.0), (1.0, 10.0)];

    for (k_ab, k_ba) in cases {
        let ds = build_dataset_from_2state_rk4(
            "S1", &delays, k_ab, k_ba, 1.1, 1.9, 10.0, 18.0, 0.002, &mut rng,
        );
        let fit = fit_four_curve(
            &ds,
            &ZzFitConfig {
                eta_mode: EtaParameterization::Ratio,
                mc_replicates: 0,
                ..Default::default()
            },
        )
        .unwrap();
        let p = fit
            .params
            .expect("product-only fit has representative params");
        assert!(p.r1_a > 0.0 && p.r1_b > 0.0);
        let chi2_recomp: f64 = ds
            .observations
            .iter()
            .map(|o| {
                let r = (predict_peak_intensity(&p, o.kind, o.t_mix_s) - o.intensity) / o.sigma;
                r * r
            })
            .sum();
        assert!(
            (chi2_recomp - fit.chi2).abs() < 1.0e-6,
            "skewed ({k_ab},{k_ba}): recomputed chi2 {chi2_recomp:.6} != reported {:.6}",
            fit.chi2
        );
    }

    // Global product-only residue_params must also reproduce exact chi2_global.
    let g_ds = vec![
        build_dataset_from_2state_rk4(
            "R1", &delays, 0.5, 6.0, 1.0, 1.8, 10.0, 18.0, 0.002, &mut rng,
        ),
        build_dataset_from_2state_rk4(
            "R2", &delays, 1.0, 3.0, 1.2, 2.0, 10.0, 18.0, 0.002, &mut rng,
        ),
    ];
    let g_fit = fit_global_shared_rates(
        &g_ds,
        &ZzFitConfig {
            eta_mode: EtaParameterization::Ratio,
            mc_replicates: 0,
            ..Default::default()
        },
    )
    .unwrap();
    let chi2_g_recomp: f64 = g_ds
        .iter()
        .zip(&g_fit.residue_params)
        .flat_map(|(ds, p)| {
            ds.observations.iter().map(move |o| {
                let r = (predict_peak_intensity(p, o.kind, o.t_mix_s) - o.intensity) / o.sigma;
                r * r
            })
        })
        .sum();
    assert!(
        (chi2_g_recomp - g_fit.homogeneity.chi2_global).abs() < 1.0e-6,
        "global product-only recomputed chi2 {chi2_g_recomp:.6} != reported {:.6}",
        g_fit.homogeneity.chi2_global
    );
}

#[test]
fn test_y2_json_roundtrip_all_result_types_no_nan() {
    let delays = [0.02, 0.06, 0.12, 0.22, 0.35, 0.55, 0.85, 1.25];
    let mut rng = Rng::new(8282);
    let eta_true = (-(18.0_f64 - 10.0) * 0.0054).exp() * 0.85;
    let ds = build_dataset_from_2state_rk4(
        "J1", &delays, 0.8, 2.4, 1.1, 1.8, 10.0, 18.0, 0.002, &mut rng,
    );
    let ds2 = build_dataset_from_2state_rk4(
        "J2", &delays, 0.8, 2.4, 1.3, 2.0, 10.0, 18.0, 0.002, &mut rng,
    );
    let mut ds_cens = ds.clone();
    ds_cens.observations[2].status = PeakObservationStatus::MissingBelowNoise;
    let mut ds_missing = ds.clone();
    for o in &mut ds_missing.observations {
        if matches!(o.kind, ZzPeakKind::AB | ZzPeakKind::BA) {
            o.status = PeakObservationStatus::MissingBelowNoise;
        }
    }
    let mut ds_trosy = ds.clone();
    ds_trosy.pulse_sequence = ZzPulseSequence::Trosy15N;
    let mut ds_trosy_miss = ds_missing.clone();
    ds_trosy_miss.pulse_sequence = ZzPulseSequence::Trosy15N;

    let cfg_fixed = ZzFitConfig {
        eta_mode: EtaParameterization::FixedRatio {
            eta_ratio: eta_true,
            eta_ratio_sd: 0.05,
        },
        mc_replicates: 0,
        ..Default::default()
    };
    let cfg_ratio = ZzFitConfig {
        mc_replicates: 0,
        ..Default::default()
    };

    // 2-state full, product-only, partially censored, upper-bound.
    for fit in [
        fit_four_curve(&ds, &cfg_fixed).unwrap(),
        fit_four_curve(&ds, &cfg_ratio).unwrap(),
        fit_four_curve(&ds_cens, &cfg_fixed).unwrap(),
        fit_four_curve(&ds_missing, &cfg_ratio).unwrap(),
    ] {
        let s = serde_json::to_string(&fit).unwrap();
        assert!(!s.contains("NaN") && !s.contains("Infinity"));
        let back: ZzResidueFitResult = serde_json::from_str(&s).unwrap();
        assert_eq!(back.identifiability, fit.identifiability);
    }

    // TROSY 4-op full, product-only, upper-bound.
    for tfit in [
        fit_trosy_four_operator(&ds_trosy, &cfg_fixed, false).unwrap(),
        fit_trosy_four_operator(&ds_trosy, &cfg_ratio, false).unwrap(),
        fit_trosy_four_operator(&ds_trosy_miss, &cfg_ratio, false).unwrap(),
    ] {
        let s = serde_json::to_string(&tfit).unwrap();
        assert!(!s.contains("NaN") && !s.contains("Infinity"));
        let back: TrosyFourOpFitResult = serde_json::from_str(&s).unwrap();
        assert_eq!(back.identifiability, tfit.identifiability);
    }

    // Global FixedRatio & Ratio.
    for gfit in [
        fit_global_shared_rates(&[ds.clone(), ds2.clone()], &cfg_fixed).unwrap(),
        fit_global_shared_rates(&[ds.clone(), ds2], &cfg_ratio).unwrap(),
    ] {
        let s = serde_json::to_string(&gfit).unwrap();
        assert!(!s.contains("NaN") && !s.contains("Infinity"));
        let back: GlobalZzFitResult = serde_json::from_str(&s).unwrap();
        assert_eq!(back.identifiability, gfit.identifiability);
    }

    // Miloushev X(T) including rejected point.
    let mut ds_m = ds;
    for kind in ZzPeakKind::ALL {
        ds_m.observations.push(ZzObservation {
            kind,
            t_mix_s: 5.0,
            intensity: 0.002,
            sigma: 0.01,
            status: PeakObservationStatus::Observed,
        });
    }
    let mfit = fit_miloushev_composite_ratio(&ds_m, None, 60).unwrap();
    let sm = serde_json::to_string(&mfit).unwrap();
    assert!(!sm.contains("NaN") && !sm.contains("Infinity"));
    let mback: MiloushevFitResult = serde_json::from_str(&sm).unwrap();
    assert_eq!(mback.rejected_count, mfit.rejected_count);
}

#[test]
fn test_y3_shared_r1_and_unit_warn_everywhere_and_y6_guards() {
    let delays = [0.02, 0.06, 0.12, 0.22, 0.35, 0.55, 0.85, 1.25];
    let mut rng = Rng::new(9393);
    let ds1 = build_dataset_from_2state_rk4(
        "C1", &delays, 0.8, 2.4, 1.1, 1.6, 10.0, 16.0, 0.002, &mut rng,
    );
    let ds2 = build_dataset_from_2state_rk4(
        "C2", &delays, 0.8, 2.4, 1.2, 1.7, 10.0, 16.0, 0.002, &mut rng,
    );

    // Y3: Both RatioSharedR1 and Unit emit conditional-CI warnings in 2-state, TROSY, and global.
    for mode in [
        EtaParameterization::RatioSharedR1,
        EtaParameterization::Unit,
    ] {
        let cfg = ZzFitConfig {
            eta_mode: mode,
            mc_replicates: 0,
            ..Default::default()
        };
        let f2 = fit_four_curve(&ds1, &cfg).unwrap();
        assert!(f2.eta_assumption.contains("conditional"));
        assert!(f2.warnings.iter().any(|w| w.contains("conditional on")));
        let ft = fit_trosy_four_operator(&ds1, &cfg, false).unwrap();
        assert!(ft.warnings.iter().any(|w| w.contains("conditional on")));
        let fg = fit_global_shared_rates(&[ds1.clone(), ds2.clone()], &cfg).unwrap();
        assert!(fg.warnings.iter().any(|w| w.contains("conditional on")));
    }

    // Y6a: Product-only slow-limit warning via AM-GM (2*sqrt(prod)*T_max < 0.1).
    let ds_slow = build_dataset_from_2state_rk4(
        "SL1",
        &[0.01, 0.03, 0.06, 0.10, 0.15, 0.20],
        0.05,
        0.10,
        1.0,
        1.0,
        10.0,
        10.0,
        0.0005,
        &mut rng,
    );
    let f_slow = fit_four_curve(
        &ds_slow,
        &ZzFitConfig {
            eta_mode: EtaParameterization::Ratio,
            mc_replicates: 0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(f_slow
        .measurability_flags
        .contains(&ZzMeasurabilityWarning::SlowLimit));

    // Y6b: TROSY 4-op poor chi2/dof warning sets ci_reliable = false.
    let mut ds_bad = ds1;
    ds_bad.pulse_sequence = ZzPulseSequence::Trosy15N;
    for (i, o) in ds_bad.observations.iter_mut().enumerate() {
        o.intensity += if i % 2 == 0 { 0.02 } else { -0.02 };
    }
    let ft_bad = fit_trosy_four_operator(
        &ds_bad,
        &ZzFitConfig {
            eta_mode: EtaParameterization::FixedRatio {
                eta_ratio: 1.0,
                eta_ratio_sd: 0.0,
            },
            mc_replicates: 0,
            ..Default::default()
        },
        false,
    )
    .unwrap();
    assert!(ft_bad.chi2_red > 2.5);
    assert!(!ft_bad.ci_reliable);
    assert!(ft_bad
        .measurability_flags
        .contains(&ZzMeasurabilityWarning::PoorGoodnessOfFit));
}

#[test]
fn test_x1_trosy_product_only_ci_invariant_and_60_run_coverage() {
    let (k_ab, k_ba, r1_a, r1_b) = (0.7_f64, 1.8_f64, 0.9_f64, 1.4_f64);
    let prod_true = k_ab * k_ba;
    let (eta_z, rho_hh) = (-0.30_f64, 1.2_f64);
    let (r2_a, r2_b) = (18.0_f64, 26.0_f64);
    let p_b = k_ab / (k_ab + k_ba);
    let p_a = 1.0 - p_b;
    let delays = [0.015, 0.04, 0.08, 0.14, 0.22, 0.35, 0.55, 0.85, 1.25];
    let sigma = 0.002_f64;
    let n_runs = 60usize;
    let mut rng = Rng::new(2026_1101);

    let mut cov_ratio = 0usize;
    let mut miss_ratio = 0usize;
    let mut cov_fixed = 0usize;
    let mut miss_fixed = 0usize;
    let mut max_ci_width_diff = 0.0_f64;

    for run in 0..n_runs {
        let mut obs = Vec::with_capacity(delays.len() * 4);
        for &t in &delays {
            let intens = sim_trosy_4op_sequence(
                k_ab, k_ba, r1_a, r1_b, eta_z, eta_z, rho_hh, rho_hh, r2_a, r2_b, p_a, p_b, t,
                0.0108, 0.0108, 0.030,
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

        let f_ratio = fit_trosy_four_operator(
            &ds,
            &ZzFitConfig {
                eta_mode: EtaParameterization::Ratio,
                mc_replicates: 0,
                max_iters: 120,
                ..Default::default()
            },
            false,
        )
        .unwrap();
        let f_fixed = fit_trosy_four_operator(
            &ds,
            &ZzFitConfig {
                eta_mode: EtaParameterization::FixedRatio {
                    eta_ratio: 1.0,
                    eta_ratio_sd: 0.0,
                },
                mc_replicates: 0,
                max_iters: 120,
                ..Default::default()
            },
            false,
        )
        .unwrap();

        match f_ratio.product_rate_s2 {
            Some(pe) => {
                if pe.ci95_lo <= prod_true && prod_true <= pe.ci95_hi {
                    cov_ratio += 1;
                }
            }
            None => miss_ratio += 1,
        }
        match f_fixed.product_rate_s2 {
            Some(pe) => {
                if pe.ci95_lo <= prod_true && prod_true <= pe.ci95_hi {
                    cov_fixed += 1;
                }
            }
            None => miss_fixed += 1,
        }
        if let (Some(pr), Some(pf)) = (f_ratio.product_rate_s2, f_fixed.product_rate_s2) {
            max_ci_width_diff = max_ci_width_diff
                .max(((pr.ci95_hi - pr.ci95_lo) - (pf.ci95_hi - pf.ci95_lo)).abs());
        }
        if run < 2 {
            println!(
                "run {run}: ratio chi2={:.2} prod={:?} p={:?} | fixed chi2={:.2} prod={:?}",
                f_ratio.chi2,
                f_ratio
                    .product_rate_s2
                    .map(|e| (e.value, e.ci95_lo, e.ci95_hi)),
                f_ratio
                    .params
                    .map(|p| (p.k_ab, p.k_ba, p.r1_a, p.r1_b, p.eta_z_a, p.rho_hh_a)),
                f_fixed.chi2,
                f_fixed
                    .product_rate_s2
                    .map(|e| (e.value, e.ci95_lo, e.ci95_hi)),
            );
        }
    }

    println!(
        "X1 TROSY 60-run product coverage: Ratio={cov_ratio}/{n_runs} (missing={miss_ratio}), FixedRatio={cov_fixed}/{n_runs} (missing={miss_fixed}), max_ci_width_diff={max_ci_width_diff:.6}"
    );
    assert!(
        max_ci_width_diff < 1.0e-5,
        "expected Ratio and FixedRatio product CIs to agree to < 1e-5, got {max_ci_width_diff:.3e}"
    );
    assert!(
        miss_ratio <= miss_fixed,
        "expected full-rank Ratio missing ({miss_ratio}) <= FixedRatio missing ({miss_fixed})"
    );
    assert!(
        cov_ratio >= 50,
        "expected >= 50/60 coverage in Ratio mode, got {cov_ratio}/{n_runs}"
    );
}

#[test]
fn z2_temperature_chi2_red_and_implausible_kelvin_warning() {
    let temps_k = [283.15_f64, 293.15, 303.15, 313.15];
    let ea_true = 55_000.0_f64;
    let ln_a_true = 24.0_f64;
    let r = GAS_CONST_J_PER_MOL_K;
    let pts: Vec<TempRateDatum> = temps_k
        .iter()
        .map(|&tk| {
            let k = (ln_a_true - ea_true / (r * tk)).exp();
            TempRateDatum {
                temperature_k: tk,
                rate_s_inv: k,
                rate_err_s_inv: Some(k * 0.05),
            }
        })
        .collect();
    let (ey, arr) = fit_zz_temperature_series(&pts).expect("temp series fit");
    assert!(arr.chi2_red.is_finite() && arr.chi2_red < 1e-6);
    assert!(arr.warnings.is_empty());
    // Exact Arrhenius data differs slightly from Eyring by the ln(T) prefactor, so chi2_red > 0.
    assert!(ey.chi2_red.is_finite() && ey.chi2_red >= 0.0 && ey.chi2_red < 0.05);
    assert!(ey.warnings.is_empty());

    // Exact Eyring data gives chi2_red ~ 0 under Eyring.
    let dh = 55_000.0_f64;
    let ds = -20.0_f64;
    let ey_pts: Vec<TempRateDatum> = temps_k
        .iter()
        .map(|&tk| {
            let k = (BOLTZMANN_J_PER_K * tk / PLANCK_J_S) * ((ds / r) - (dh / (r * tk))).exp();
            TempRateDatum {
                temperature_k: tk,
                rate_s_inv: k,
                rate_err_s_inv: Some(k * 0.05),
            }
        })
        .collect();
    let (ey_exact, _) = fit_zz_temperature_series(&ey_pts).expect("exact eyring fit");
    assert!(ey_exact.chi2_red.is_finite() && ey_exact.chi2_red < 1e-6);

    // Celsius values mistakenly passed as Kelvin (< 200 K) trigger a warning.
    let bad_pts: Vec<TempRateDatum> = [10.0, 20.0, 30.0, 40.0]
        .iter()
        .zip(pts.iter())
        .map(|(&tc, p)| TempRateDatum {
            temperature_k: tc,
            rate_s_inv: p.rate_s_inv,
            rate_err_s_inv: p.rate_err_s_inv,
        })
        .collect();
    let (ey_bad, arr_bad) = fit_zz_temperature_series(&bad_pts).expect("runs with warning");
    assert!(arr_bad
        .warnings
        .iter()
        .any(|w| w.contains("outside typical protein NMR range")));
    assert!(ey_bad
        .warnings
        .iter()
        .any(|w| w.contains("outside typical protein NMR range")));
}

#[test]
fn z3_global_alpha_and_trosy_warning_and_miloushev_pop_validation() {
    use nmr_core::zz_exchange::{predict_four_curve, TwoStateZzParams};
    let p = TwoStateZzParams {
        k_ab: 0.8,
        k_ba: 2.0,
        r1_a: 1.2,
        r1_b: 1.8,
        m_a0: 0.72,
        m_b0: 0.28,
        eta_a: 1.0,
        eta_b: 0.9,
    };
    let delays = [0.02, 0.06, 0.12, 0.22, 0.35, 0.55, 0.85, 1.25];
    let make_ds = |name: &str, seq: ZzPulseSequence| -> ZzResidueDataset {
        let mut obs = Vec::new();
        for &t in &delays {
            let v = predict_four_curve(&p, t);
            for (ki, kind) in ZzPeakKind::ALL.into_iter().enumerate() {
                obs.push(ZzObservation {
                    t_mix_s: t,
                    kind,
                    intensity: v[ki],
                    sigma: 0.002,
                    status: PeakObservationStatus::Observed,
                });
            }
        }
        ZzResidueDataset {
            residue: name.to_string(),
            pulse_sequence: seq,
            timings: ZzTransferTimings::default(),
            observations: obs,
        }
    };
    let ds_pair = [
        make_ds("G1", ZzPulseSequence::Trosy15N),
        make_ds("G2", ZzPulseSequence::Trosy15N),
    ];
    let mut cfg = ZzFitConfig {
        homogeneity_alpha: 1.5,
        mc_replicates: 0,
        ..Default::default()
    };
    assert!(fit_global_shared_rates(&ds_pair, &cfg).is_err());
    cfg.homogeneity_alpha = f64::NAN;
    assert!(fit_global_shared_rates(&ds_pair, &cfg).is_err());
    cfg.homogeneity_alpha = 0.05;
    let g = fit_global_shared_rates(&ds_pair, &cfg).expect("global trosy warning");
    assert!(g
        .warnings
        .iter()
        .any(|w| w.to_ascii_lowercase().contains("trosy")));

    // Miloushev rejects non-positive known_pb_over_pa.
    assert!(fit_miloushev_composite_ratio(&ds_pair[0], Some(-0.5), 200).is_err());
    assert!(fit_miloushev_composite_ratio(&ds_pair[0], Some(0.0), 200).is_err());
}

#[test]
fn z7_miloushev_boundary_d_has_finite_se_and_warning() {
    use nmr_core::zz_exchange::{predict_four_curve, TwoStateZzParams};
    // Symmetric R1_A = R1_B, k_AB = k_BA => D = 2*sqrt(k_AB*k_BA) sits right on the lower bound.
    let p = TwoStateZzParams {
        k_ab: 1.0,
        k_ba: 1.0,
        r1_a: 1.4,
        r1_b: 1.4,
        m_a0: 0.5,
        m_b0: 0.5,
        eta_a: 1.0,
        eta_b: 1.0,
    };
    let delays = [0.04, 0.08, 0.14, 0.22, 0.34, 0.50, 0.72, 1.0];
    let mut obs = Vec::new();
    for &t in &delays {
        let v = predict_four_curve(&p, t);
        for (ki, kind) in ZzPeakKind::ALL.into_iter().enumerate() {
            obs.push(ZzObservation {
                t_mix_s: t,
                kind,
                intensity: v[ki],
                sigma: 0.002,
                status: PeakObservationStatus::Observed,
            });
        }
    }
    let ds = ZzResidueDataset {
        residue: "SYM1".to_string(),
        pulse_sequence: ZzPulseSequence::Conventional15N,
        timings: ZzTransferTimings::default(),
        observations: obs,
    };
    let m = fit_miloushev_composite_ratio(&ds, Some(1.0), 200).expect("miloushev boundary fit");
    assert!(
        m.product_rate_s2.std_err.is_finite() && m.product_rate_s2.std_err > 0.0,
        "1A/Z7: expected finite positive product SE on boundary, got {:?}",
        m.product_rate_s2
    );
    assert!(
        m.d_at_lower_bound,
        "1A: symmetric dataset should hit D lower bound"
    );
    assert!(
        m.d_upper_95_s_inv.is_none()
            && m.effective_d_s_inv.std_err.is_none()
            && m.effective_d_s_inv.ci95_hi.is_none(),
        "1A: must report D >= 2*sqrt(P) with no SE or upper limit, got d={:?} d_upper={:?}",
        m.effective_d_s_inv,
        m.d_upper_95_s_inv
    );
    assert!(m.warnings.iter().any(|w| w.contains("lower bound")));
    // Lossless JSON round-trip with zero NaN.
    let js = serde_json::to_string(&m).expect("serialize miloushev");
    assert!(!js.contains("NaN") && !js.contains("Infinity"), "got {js}");
    let back: MiloushevFitResult = serde_json::from_str(&js).expect("deserialize miloushev");
    assert_eq!(back.d_upper_95_s_inv, None);
    assert_eq!(back.effective_d_s_inv.std_err, None);
    assert_eq!(back.effective_d_s_inv.ci95_hi, None);
}

#[test]
fn z8_trosy_small_rho_hh_boundary_se_scaling_1e9_and_per_state_warning() {
    use nmr_core::zz_exchange::{predict_trosy_four_op, TrosyFourOpParams};
    let p_true = TrosyFourOpParams::trosy_defaults(
        0.9, 1.8, 1.2, 1.6, -0.25, -0.25, 0.0, 0.0, 0.67, 0.33, 0.9,
    );
    let timings = ZzTransferTimings::default();
    let delays = [0.02, 0.05, 0.10, 0.18, 0.30, 0.45, 0.70, 1.0];
    let make_ds = |scale: f64| -> ZzResidueDataset {
        let mut obs = Vec::new();
        for &t in &delays {
            let v = predict_trosy_four_op(&p_true, t, &timings).expect("predict");
            for (ki, kind) in ZzPeakKind::ALL.into_iter().enumerate() {
                obs.push(ZzObservation {
                    t_mix_s: t,
                    kind,
                    intensity: v[ki] * scale,
                    sigma: 0.002 * scale,
                    status: PeakObservationStatus::Observed,
                });
            }
        }
        ZzResidueDataset {
            residue: "TR1".to_string(),
            pulse_sequence: ZzPulseSequence::Trosy15N,
            timings,
            observations: obs,
        }
    };

    // Z8: rho_HH = 0.0 hits lower bound -> must still return finite product SE + boundary warning.
    let cfg_ratio = ZzFitConfig {
        eta_mode: EtaParameterization::Ratio,
        mc_replicates: 0,
        ..Default::default()
    };
    let ds1 = make_ds(1.0);
    let f_z8 = fit_trosy_four_operator(&ds1, &cfg_ratio, false).expect("trosy rho_hh=0 fit");
    let prod = f_z8
        .product_rate_s2
        .expect("Z8: product_rate_s2 should carry finite conditional SE at rho_HH=0");
    assert!(prod.std_err.is_finite() && prod.std_err > 0.0);
    assert!((prod.value - 0.9 * 1.8).abs() < 0.05, "got {prod:?}");

    // Smaller #4: 1e9-scaled FixedRatio recovers k_AB identically to 1.0-scaled.
    let cfg_fixed = ZzFitConfig {
        eta_mode: EtaParameterization::FixedRatio {
            eta_ratio: 0.9,
            eta_ratio_sd: 0.0,
        },
        mc_replicates: 0,
        ..Default::default()
    };
    let ds_1e9 = make_ds(1.0e9);
    let f1 = fit_trosy_four_operator(&ds1, &cfg_fixed, false).expect("trosy 1x");
    let f9 = fit_trosy_four_operator(&ds_1e9, &cfg_fixed, false).expect("trosy 1e9x");
    let kab1 = f1.k_ab.expect("k_ab 1x").value;
    let kab9 = f9.k_ab.expect("k_ab 1e9x").value;
    assert!(
        (kab1 - 0.9).abs() < 0.05 && (kab9 - kab1).abs() < 1.0e-3,
        "Smaller #4: expected 1e9-scaled k_AB ({kab9:.5}) == 1x ({kab1:.5}) ~ 0.9"
    );

    // Smaller #5: per_state_cross_relax = true emits underdetermination warning.
    let fps = fit_trosy_four_operator(&ds1, &cfg_fixed, true).expect("trosy per_state");
    assert!(
        fps.warnings.iter().any(|w| w.contains("underdetermined")),
        "Smaller #5: expected underdetermination warning, got {:?}",
        fps.warnings
    );
}

#[test]
fn y1_miloushev_profile_upper_limit_covers_true_d_above_bound() {
    use nmr_core::zz_exchange::{predict_four_curve, TwoStateZzParams};
    let cases = [
        (
            "skewed_0.8_2.4",
            0.8_f64,
            2.4_f64,
            1.1_f64,
            1.8_f64,
            0.75_f64,
            0.25_f64,
        ),
        (
            "skewed_0.3_1.5",
            0.3_f64,
            1.5_f64,
            1.0_f64,
            1.9_f64,
            0.83_f64,
            0.17_f64,
        ),
    ];
    let delays = [0.02, 0.05, 0.10, 0.18, 0.30, 0.45, 0.70, 1.0];
    let noise = 0.003_f64;

    for (label, k_ab, k_ba, r1_a, r1_b, m_a0, m_b0) in cases {
        let p = TwoStateZzParams {
            k_ab,
            k_ba,
            r1_a,
            r1_b,
            m_a0,
            m_b0,
            eta_a: 1.0,
            eta_b: 0.9,
        };
        let prod_true = k_ab * k_ba;
        let d_true = ((r1_a - r1_b + k_ab - k_ba).powi(2) + 4.0 * prod_true).sqrt();
        let n_runs = 40usize;
        let mut prod_cov = 0usize;
        let mut d_cov = 0usize;
        let mut bound_hits = 0usize;
        let mut rng = Rng::new(0x5931_2026_u64 ^ ((k_ab * 100.0) as u64));

        for _ in 0..n_runs {
            let mut obs = Vec::new();
            for &t in &delays {
                let v = predict_four_curve(&p, t);
                for (ki, kind) in ZzPeakKind::ALL.into_iter().enumerate() {
                    obs.push(ZzObservation {
                        t_mix_s: t,
                        kind,
                        intensity: v[ki] + rng.normal(0.0, noise),
                        sigma: noise,
                        status: PeakObservationStatus::Observed,
                    });
                }
            }
            let ds = ZzResidueDataset {
                residue: label.to_string(),
                pulse_sequence: ZzPulseSequence::Conventional15N,
                timings: ZzTransferTimings::default(),
                observations: obs,
            };
            let Ok(m) = fit_miloushev_composite_ratio(&ds, None, 250) else {
                continue;
            };
            if m.product_rate_s2.ci95_lo <= prod_true && prod_true <= m.product_rate_s2.ci95_hi {
                prod_cov += 1;
            }
            if m.d_at_lower_bound {
                bound_hits += 1;
                assert!(
                    m.d_upper_95_s_inv.is_none()
                        && m.effective_d_s_inv.std_err.is_none()
                        && m.effective_d_s_inv.ci95_hi.is_none(),
                    "1A: d_at_lower_bound must have None upper limit, None std_err, None ci95_hi"
                );
                // Identifiable lower bound 2*sqrt(P) holds for truth (modulo noise in P).
                if d_true >= m.effective_d_s_inv.ci95_lo - 0.5 {
                    d_cov += 1;
                }
                assert!(
                    m.warnings
                        .iter()
                        .any(|w| w.contains("does not constrain D from above")),
                    "1A: expected unconstrained-above warning, got {:?}",
                    m.warnings
                );
            } else if let Some(d_hi) = m.effective_d_s_inv.ci95_hi {
                if m.effective_d_s_inv.ci95_lo <= d_true && d_true <= d_hi {
                    d_cov += 1;
                }
            }
        }
        println!(
            "Y1 Miloushev {label}: prod_cov={prod_cov}/{n_runs}, d_cov={d_cov}/{n_runs}, bound_hits={bound_hits}/{n_runs} (D_true={d_true:.3}, 2sqrtP={:.3})",
            2.0 * prod_true.sqrt()
        );
        assert!(
            prod_cov >= 30,
            "Y1 {label}: expected product coverage >= 30/40, got {prod_cov}/{n_runs}"
        );
        assert!(
            d_cov >= 30,
            "Y1 {label}: expected D coverage (incl. one-sided upper limit) >= 30/40, got {d_cov}/{n_runs}"
        );
    }
}

#[test]
fn v1_v2_miloushev_d_ci_respects_physical_bound_and_degenerate_coverage() {
    use nmr_core::zz_exchange::{predict_four_curve, TwoStateZzParams};
    let cases = [
        (
            "0.8_2.4/1.1_1.8",
            0.8_f64,
            2.4_f64,
            1.1_f64,
            1.8_f64,
            0.75_f64,
            0.25_f64,
        ),
        (
            "0.3_1.5/1.0_1.9",
            0.3_f64,
            1.5_f64,
            1.0_f64,
            1.9_f64,
            0.83_f64,
            0.17_f64,
        ),
        (
            "degen_2.0_2.0/1.2_1.2",
            2.0_f64,
            2.0_f64,
            1.2_f64,
            1.2_f64,
            0.50_f64,
            0.50_f64,
        ),
    ];
    let delays = [0.02, 0.05, 0.10, 0.18, 0.30, 0.45, 0.70, 1.0];
    let noise = 0.003_f64;
    let n_runs = 60usize;

    for (label, k_ab, k_ba, r1_a, r1_b, m_a0, m_b0) in cases {
        let p = TwoStateZzParams {
            k_ab,
            k_ba,
            r1_a,
            r1_b,
            m_a0,
            m_b0,
            eta_a: 1.0,
            eta_b: 0.9,
        };
        let prod_true = k_ab * k_ba;
        let d_true = ((r1_a - r1_b + k_ab - k_ba).powi(2) + 4.0 * prod_true).sqrt();
        let mut rng = Rng::new(0x5631_5632_u64 ^ ((k_ab * 1000.0) as u64));
        let mut accepted = 0usize;
        let mut bound_hits = 0usize;
        let mut bound_covered = 0usize;
        let mut prod_covered = 0usize;
        let mut zero_lo_count = 0usize;
        let mut below_phys_count = 0usize;

        for _ in 0..n_runs {
            let mut obs = Vec::new();
            for &t in &delays {
                let v = predict_four_curve(&p, t);
                for (ki, kind) in ZzPeakKind::ALL.into_iter().enumerate() {
                    obs.push(ZzObservation {
                        t_mix_s: t,
                        kind,
                        intensity: v[ki] + rng.normal(0.0, noise),
                        sigma: noise,
                        status: PeakObservationStatus::Observed,
                    });
                }
            }
            let ds = ZzResidueDataset {
                residue: label.to_string(),
                pulse_sequence: ZzPulseSequence::Conventional15N,
                timings: ZzTransferTimings::default(),
                observations: obs,
            };
            let Ok(m) = fit_miloushev_composite_ratio(&ds, None, 250) else {
                continue;
            };
            accepted += 1;
            let phys_lo = 2.0 * m.product_rate_s2.ci95_lo.max(0.0).sqrt();
            if m.effective_d_s_inv.ci95_lo < phys_lo - 1.0e-12 {
                below_phys_count += 1;
            }
            if m.product_rate_s2.ci95_lo > 0.0 && m.effective_d_s_inv.ci95_lo <= 0.0 {
                zero_lo_count += 1;
            }
            assert!(
                m.effective_d_s_inv.ci95_lo <= m.effective_d_s_inv.value + 1.0e-12,
                "V1 {label}: ci95_lo ({}) > d_est ({})",
                m.effective_d_s_inv.ci95_lo,
                m.effective_d_s_inv.value
            );
            if let Some(d_hi) = m.effective_d_s_inv.ci95_hi {
                assert!(
                    d_hi >= m.effective_d_s_inv.value - 1.0e-12,
                    "V1 {label}: ci95_hi ({d_hi}) < d_est ({})",
                    m.effective_d_s_inv.value
                );
            }
            if m.product_rate_s2.ci95_lo <= prod_true && prod_true <= m.product_rate_s2.ci95_hi {
                prod_covered += 1;
            }
            if m.d_at_lower_bound {
                bound_hits += 1;
                if d_true >= m.effective_d_s_inv.ci95_lo - 1.0e-12 {
                    bound_covered += 1;
                }
            }
        }
        println!(
            "V1/V2 {label}: accepted={accepted}/{n_runs}, prod_cov={prod_covered}/{accepted}, bound_hits={bound_hits}/{accepted}, bound_cov={bound_covered}/{bound_hits}, below_phys={below_phys_count}, zero_lo={zero_lo_count}"
        );
        assert_eq!(
            below_phys_count, 0,
            "V1 {label}: ci95_lo below 2*sqrt(P_lo95)"
        );
        assert_eq!(zero_lo_count, 0, "V1 {label}: ci95_lo <= 0 for positive P");
        if label.starts_with("degen") && bound_hits > 0 {
            assert!(
                bound_covered * 10 >= bound_hits * 9,
                "V2 degenerate: expected >=90% coverage of D >= 2*sqrt(P_lo95), got {bound_covered}/{bound_hits}"
            );
        }
    }
}
