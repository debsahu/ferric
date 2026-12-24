use nmr_core::evidence_graph::{EvidenceGraph, ExperimentKind, SpectralAnchor};
use nmr_core::nmr1d::{Experiment1DKind, Spectrum1D};
use nmr_core::reaction_monitor::{
    benjamini_hochberg_fdr, detect_intermediate_turn, detect_reacting_mixture_drift,
    emit_drift_to_evidence_graph, mann_kendall_test, normalize_and_align_series,
    synthesize_stationary_control, theil_sen_slope, DriftDetectionConfig, IngestConfig,
    IngestNormalization, PeakTrendKind, ReactionSeries, SpeciesRole, SyntheticReactionConfig,
    TimeAxisSource, TimePointSpectrum,
};
use nmr_core::spectrum::AxisPpm;

/// Deterministic xorshift64 PRNG for reproducible tests without external crates.
struct Rng64(u64);

impl Rng64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_uniform(&mut self) -> f64 {
        // Strictly in (0, 1) to keep Box-Muller finite.
        let v = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        v.clamp(1e-12, 1.0 - 1e-12)
    }

    fn next_gaussian(&mut self, sigma: f64) -> f64 {
        let u1 = self.next_uniform();
        let u2 = self.next_uniform();
        sigma * (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn add_lorentzian(y: &mut [f64], axis: &AxisPpm, center_ppm: f64, area: f64, fwhm_ppm: f64) {
    let gamma = 0.5 * fwhm_ppm;
    for (i, val) in y.iter_mut().enumerate() {
        let ppm = axis.index_to_ppm(i as f64);
        let dx = ppm - center_ppm;
        *val += (area / std::f64::consts::PI) * (gamma / (dx * dx + gamma * gamma));
    }
}

fn make_spectrum(
    name: &str,
    axis: &AxisPpm,
    peaks: &[(f64, f64, f64)],
    noise_sigma: f64,
    rng: &mut Rng64,
) -> Spectrum1D {
    let mut real = vec![0.0_f64; axis.size];
    for &(ppm, area, fwhm_ppm) in peaks {
        add_lorentzian(&mut real, axis, ppm, area, fwhm_ppm);
    }
    if noise_sigma > 0.0 {
        for v in &mut real {
            *v += rng.next_gaussian(noise_sigma);
        }
    }
    Spectrum1D::new(name, Experiment1DKind::Proton1D, axis.clone(), real, None)
}

fn make_point(index: usize, time_s: f64, spectrum: Spectrum1D) -> TimePointSpectrum {
    TimePointSpectrum {
        index,
        time_s,
        time_source: TimeAxisSource::Explicit,
        temperature_k: Some(298.15),
        receiver_gain: Some(64.0),
        nc_proc: Some(0),
        applied_shift_ppm: 0.0,
        normalization_scale: 1.0,
        spectrum,
    }
}

#[test]
fn mann_kendall_matches_hand_computed_references_and_ties() {
    // Strictly increasing n = 8: S = 28, Var(S) = 8*7*21/18 = 196/3.
    let inc = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let r = mann_kendall_test(&inc).expect("valid increasing series");
    assert!((r.s_stat - 28.0).abs() < 1e-12);
    assert!((r.tau - 1.0).abs() < 1e-12);
    let expected_var = 196.0 / 3.0;
    assert!((r.variance - expected_var).abs() < 1e-12);
    let expected_z = 27.0 / expected_var.sqrt();
    assert!((r.z_score - expected_z).abs() < 1e-12);
    // Two-sided normal tail for Z = 3.3403837... is 8.366271311193e-4.
    assert!(
        (r.p_value - 8.366_271_311_193e-4).abs() < 1e-10,
        "p={}",
        r.p_value
    );

    // Strictly decreasing n = 6: S = -15, Var(S) = 6*5*17/18 = 85/3.
    let dec = [10.0, 8.0, 6.0, 4.0, 2.0, 0.0];
    let r_dec = mann_kendall_test(&dec).expect("valid decreasing series");
    assert!((r_dec.s_stat - (-15.0)).abs() < 1e-12);
    assert!((r_dec.tau - (-1.0)).abs() < 1e-12);
    let var6 = 85.0 / 3.0;
    assert!((r_dec.variance - var6).abs() < 1e-12);
    let z6 = -14.0 / var6.sqrt();
    assert!((r_dec.z_score - z6).abs() < 1e-12);
    // Two-sided normal tail for |Z| = 2.630142... is 8.534920414227e-3.
    assert!(
        (r_dec.p_value - 8.534_920_414_227e-3).abs() < 1e-10,
        "p={}",
        r_dec.p_value
    );

    // Ties: [1, 2, 2, 3, 4, 4, 4], n = 7.
    // Total pairs = 21. Tied pairs: (2,2)=1, (4,4)=3 -> S = 21 - 4 = 17.
    // Var(S) = [7*6*19 - 2*1*9 - 3*2*11] / 18 = [798 - 18 - 66] / 18 = 714 / 18 = 119/3.
    let tied = [1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 4.0];
    let r_tie = mann_kendall_test(&tied).expect("valid tied series");
    assert!((r_tie.s_stat - 17.0).abs() < 1e-12);
    assert!((r_tie.tau - (17.0 / 21.0)).abs() < 1e-12);
    let expected_tie_var = 714.0 / 18.0;
    assert!((r_tie.variance - expected_tie_var).abs() < 1e-12);
    let expected_tie_z = 16.0 / expected_tie_var.sqrt();
    assert!((r_tie.z_score - expected_tie_z).abs() < 1e-12);
    // Two-sided normal tail for Z = 2.5404294... is 1.107164455319e-2.
    assert!(
        (r_tie.p_value - 1.107_164_455_319e-2).abs() < 1e-10,
        "p={}",
        r_tie.p_value
    );

    // Deep tail check: n = 12 strictly increasing -> S = 66, Var = 12*11*29/18 = 638/3,
    // Z = 65 / sqrt(638/3) = 4.4572156..., p = 8.303107353565e-6.
    let inc12: Vec<f64> = (0..12).map(|i| i as f64).collect();
    let r12 = mann_kendall_test(&inc12).expect("valid 12-point series");
    assert!(
        (r12.p_value - 8.303_107_353_565e-6).abs() < 1e-12,
        "deep tail p={}",
        r12.p_value
    );

    // All tied -> variance == 0, tau == 0, z == 0, p == 1.0.
    let flat = [5.0; 6];
    let r_flat = mann_kendall_test(&flat).expect("valid flat series");
    assert_eq!(r_flat.variance, 0.0);
    assert_eq!(r_flat.tau, 0.0);
    assert_eq!(r_flat.z_score, 0.0);
    assert_eq!(r_flat.p_value, 1.0);

    // Adversarial inputs.
    assert!(mann_kendall_test(&[1.0, 2.0, 3.0]).is_err());
    assert!(mann_kendall_test(&[1.0, f64::NAN, 3.0, 4.0]).is_err());
    assert!(mann_kendall_test(&[1.0, f64::INFINITY, 3.0, 4.0]).is_err());
}

#[test]
fn benjamini_hochberg_fdr_matches_reference_and_clamps() {
    assert!(benjamini_hochberg_fdr(&[]).is_empty());

    let p = [0.01, 0.04, 0.03, 0.20];
    let q = benjamini_hochberg_fdr(&p);
    let expected = [0.04, 0.04 * 4.0 / 3.0, 0.04 * 4.0 / 3.0, 0.20];
    assert_eq!(q.len(), expected.len());
    for (qi, ei) in q.iter().zip(expected.iter()) {
        assert!((qi - ei).abs() < 1e-12, "got {qi}, expected {ei}");
    }

    // Non-finite and out-of-range inputs are safely clamped.
    let q_bad = benjamini_hochberg_fdr(&[-0.1, f64::NAN, 1.5, 0.02]);
    assert_eq!(q_bad.len(), 4);
    assert!((q_bad[0] - 0.0).abs() < 1e-12);
    assert!((q_bad[1] - 1.0).abs() < 1e-12);
    assert!((q_bad[2] - 1.0).abs() < 1e-12);
    assert!((q_bad[3] - 0.04).abs() < 1e-12);
}

#[test]
fn theil_sen_slope_handles_outliers_ties_and_errors() {
    let t = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let y = [1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 100.0]; // outlier at last point
    let slope = theil_sen_slope(&t, &y).expect("valid slope");
    assert!((slope - 2.0).abs() < 1e-12, "slope={slope}");

    // Unsorted timestamps with duplicate timestamp pair skipped.
    let t_uns = [2.0, 0.0, 0.0, 4.0];
    let y_uns = [5.0, 1.0, 1.0, 9.0];
    let s2 = theil_sen_slope(&t_uns, &y_uns).expect("valid unsorted slope");
    assert!((s2 - 2.0).abs() < 1e-12);

    // Errors.
    assert!(theil_sen_slope(&[0.0], &[1.0]).is_err());
    assert!(theil_sen_slope(&[0.0, 1.0], &[1.0]).is_err());
    assert!(theil_sen_slope(&[1.0, 1.0, 1.0], &[1.0, 2.0, 3.0]).is_err());
    assert!(theil_sen_slope(&[0.0, f64::NAN], &[1.0, 2.0]).is_err());
    assert!(theil_sen_slope(&[0.0, 1.0], &[1.0, f64::NEG_INFINITY]).is_err());
}

#[test]
fn detect_intermediate_turn_identifies_rise_decay_and_rejects_monotonic() {
    let times: Vec<f64> = (0..13).map(|i| i as f64 * 60.0).collect();

    // Clear rise-then-decay intermediate peaking at index 6.
    let rise_decay = [
        0.0, 1.2, 2.5, 4.0, 5.5, 6.8, 7.5, 6.4, 5.1, 3.9, 2.7, 1.5, 0.6,
    ];
    assert_eq!(
        detect_intermediate_turn(&times, &rise_decay, 0.2, 0.05),
        Some((6, true))
    );

    // Mirror decay-then-rise trough at index 6.
    let decay_rise: Vec<f64> = rise_decay.iter().map(|v| 10.0 - v).collect();
    assert_eq!(
        detect_intermediate_turn(&times, &decay_rise, 0.2, 0.05),
        Some((6, false))
    );

    // Pure monotonic -> None.
    let mono: Vec<f64> = (0..13).map(|i| i as f64).collect();
    assert_eq!(detect_intermediate_turn(&times, &mono, 0.1, 0.05), None);

    // Prominence below 4 * noise_sigma -> None.
    assert_eq!(
        detect_intermediate_turn(&times, &rise_decay, 2.5, 0.05),
        None
    );

    // Invalid / short inputs -> None.
    assert_eq!(
        detect_intermediate_turn(
            &[0.0, 1.0, 2.0, 3.0, 4.0],
            &[0.0, 2.0, 5.0, 2.0, 0.0],
            0.0,
            0.05
        ),
        None
    );
    assert_eq!(
        detect_intermediate_turn(&times[..12], &rise_decay, 0.1, 0.05),
        None
    );
    assert_eq!(
        detect_intermediate_turn(&times, &rise_decay, 0.1, 0.0),
        None
    );
}

#[test]
fn detects_all_components_in_five_component_reacting_mixture() {
    let axis = AxisPpm::from_bounds("1H", 4096, 8.0, 0.0, 500.0);
    let mut rng = Rng64(0xDEAD_BEEF_CAFE_2026);
    let noise_sigma = 0.02;

    // Reaction: A + B -> I -> P with internal standard IS (excluded).
    // Consecutive kinetics parameters chosen so I is strictly 0 at t=0, peaks around t=300 s,
    // and clearly decays by t=960 s.
    let k1 = 0.0045_f64;
    let k2 = 0.0022_f64;
    let a0 = 1.0_f64;
    let b0 = 0.8_f64;
    let fwhm = 0.012;
    let n_tp = 17usize;
    let dt_s = 60.0;

    let mut points = Vec::with_capacity(n_tp);
    let mut true_apex_idx = 0usize;
    let mut true_apex_val = -1.0_f64;
    for idx in 0..n_tp {
        let t = idx as f64 * dt_s;
        let a = a0 * (-k1 * t).exp();
        let b = b0 * (-k1 * t).exp();
        let i_conc = a0 * (k1 / (k1 - k2)) * ((-k2 * t).exp() - (-k1 * t).exp());
        let p = a0 - a - i_conc;
        if i_conc > true_apex_val {
            true_apex_val = i_conc;
            true_apex_idx = idx;
        }
        let spec = make_spectrum(
            &format!("t_{idx}"),
            &axis,
            &[
                (0.05, 1.0, fwhm),    // IS (will be excluded)
                (2.20, a, fwhm),      // A (decaying reactant)
                (3.40, b, fwhm),      // B (decaying reactant)
                (4.75, i_conc, fwhm), // I (absent at t=0, rise-then-decay intermediate)
                (6.15, p, fwhm),      // P (growing product)
            ],
            noise_sigma,
            &mut rng,
        );
        points.push(make_point(idx, t, spec));
    }

    let series = ReactionSeries {
        label: "FiveComp_ABIP".to_string(),
        points,
        ref_target_ppm: Some(0.05),
        warnings: Vec::new(),
    };
    let config = DriftDetectionConfig {
        excluded_windows_ppm: vec![(0.0, 0.12)],
        ..DriftDetectionConfig::default()
    };

    let report = detect_reacting_mixture_drift(&series, &config).expect("drift report");
    assert!(report.is_reacting);
    assert_eq!(report.total_peaks_tested, 4, "IS should be excluded");
    assert_eq!(report.decaying_count, 2, "A and B should be Decaying");
    assert_eq!(report.intermediate_count, 1, "I should be RiseThenDecay");
    assert_eq!(report.growing_count, 1, "P should be Growing");
    assert_eq!(report.shift_drift_count, 0);

    let find_near = |ppm: f64| {
        report
            .observations
            .iter()
            .find(|o| (o.center_ppm - ppm).abs() < 0.02)
            .unwrap_or_else(|| panic!("missing consensus peak near {ppm} ppm"))
    };

    let obs_a = find_near(2.20);
    assert_eq!(obs_a.trend, PeakTrendKind::Decaying);
    assert_eq!(obs_a.suggested_role, SpeciesRole::Reactant);
    assert!(obs_a.is_significant);
    assert!(obs_a.slope_per_min < 0.0);

    let obs_b = find_near(3.40);
    assert_eq!(obs_b.trend, PeakTrendKind::Decaying);
    assert_eq!(obs_b.suggested_role, SpeciesRole::Reactant);
    assert!(obs_b.is_significant);

    let obs_i = find_near(4.75);
    assert_eq!(obs_i.trend, PeakTrendKind::RiseThenDecay);
    assert_eq!(obs_i.suggested_role, SpeciesRole::Intermediate);
    assert!(obs_i.is_significant);
    let apex_idx = obs_i
        .apex_index
        .expect("intermediate must record apex_index");
    assert!(
        apex_idx.abs_diff(true_apex_idx) <= 1,
        "detected apex {apex_idx}, expected near {true_apex_idx}"
    );
    assert_eq!(obs_i.apex_time_s, Some(apex_idx as f64 * dt_s));
    let turn_q = obs_i
        .turn_q_value
        .expect("intermediate must record turn_q_value");
    assert!(turn_q.is_finite() && (0.0..=config.fdr_alpha).contains(&turn_q));
    for obs in &report.observations {
        let q = obs
            .turn_q_value
            .expect("every observation must populate turn_q_value");
        assert!(q.is_finite() && (0.0..=1.0).contains(&q));
    }

    let obs_p = find_near(6.15);
    assert_eq!(obs_p.trend, PeakTrendKind::Growing);
    assert_eq!(obs_p.suggested_role, SpeciesRole::Product);
    assert!(obs_p.is_significant);
    assert!(obs_p.slope_per_min > 0.0);

    // Emit into EvidenceGraph and verify integrity + idempotency.
    let mut graph = EvidenceGraph::new(Some("ABIP".to_string()), None);
    let emitted = emit_drift_to_evidence_graph(&report, &mut graph).expect("emit ok");
    assert_eq!(emitted, 4);
    assert_eq!(graph.observations.len(), 4);
    assert!(graph.validate().is_ok());

    for obs in &graph.observations {
        assert_eq!(obs.experiment, ExperimentKind::H1);
        assert!(obs.experiment_label.contains("reaction_drift:"));
        assert!(matches!(obs.anchor, SpectralAnchor::Point1D { .. }));
        assert!(obs.notes.contains("tau="));
        assert!(obs.notes.contains("q_value="));
        assert!(obs.notes.contains("slope_per_min="));
        assert!(obs.notes.contains("slope_to_noise="));
        assert!(obs.notes.contains("max_shift_drift_ppm="));
    }
    let inter_obs = graph
        .observations
        .iter()
        .find(|o| o.experiment_label.contains("rise_then_decay"))
        .expect("intermediate observation emitted");
    assert!(inter_obs.notes.contains("apex_time_s="));

    let emitted_again = emit_drift_to_evidence_graph(&report, &mut graph).expect("idempotent");
    assert_eq!(emitted_again, 0);
    assert_eq!(graph.observations.len(), 4);
}

#[test]
fn zero_false_positives_on_five_noisy_stationary_controls() {
    let axis = AxisPpm::from_bounds("1H", 4096, 8.0, 0.0, 500.0);
    let config = DriftDetectionConfig::default();

    for seed in 0..5u64 {
        let mut rng = Rng64(0x1234_5678_9ABC_0000 + seed * 997);
        let noise_sigma = 0.05;
        let n_tp = 15usize;
        let mut points = Vec::with_capacity(n_tp);
        for idx in 0..n_tp {
            // Minor 1% receiver-gain fluctuation across acquisitions.
            let gain_jitter = 1.0 + rng.next_gaussian(0.01);
            let spec = make_spectrum(
                &format!("ctrl_s{seed}_t{idx}"),
                &axis,
                &[
                    (1.50, 0.8 * gain_jitter, 0.012),
                    (3.10, 1.2 * gain_jitter, 0.012),
                    (5.20, 0.9 * gain_jitter, 0.012),
                    (7.05, 1.1 * gain_jitter, 0.012),
                ],
                noise_sigma,
                &mut rng,
            );
            points.push(make_point(idx, idx as f64 * 60.0, spec));
        }
        let series = ReactionSeries {
            label: format!("Stationary_seed_{seed}"),
            points,
            ref_target_ppm: None,
            warnings: Vec::new(),
        };
        let report = detect_reacting_mixture_drift(&series, &config).expect("control report");
        assert_eq!(report.total_peaks_tested, 4, "seed {seed}");
        assert!(
            !report.is_reacting,
            "false positive reaction on seed {seed}: {:?}",
            report.observations
        );
        assert_eq!(report.growing_count, 0, "seed {seed}");
        assert_eq!(report.decaying_count, 0, "seed {seed}");
        assert_eq!(report.intermediate_count, 0, "seed {seed}");
        assert_eq!(report.shift_drift_count, 0, "seed {seed}");
    }
}

#[test]
fn detects_pure_site_specific_chemical_shift_drift() {
    let axis = AxisPpm::from_bounds("1H", 8192, 8.0, 0.0, 500.0);
    let mut rng = Rng64(0x9E37_79B9_7F4A_7C15);
    let n_tp = 11usize;
    let dt_s = 60.0;
    let true_slope_ppm_per_min = 0.0025_f64; // +0.025 ppm over 10 min

    let mut points = Vec::with_capacity(n_tp);
    for idx in 0..n_tp {
        let t_min = idx as f64;
        let drifting_ppm = 4.200 + true_slope_ppm_per_min * t_min;
        let spec = make_spectrum(
            &format!("shift_{idx}"),
            &axis,
            &[
                (2.100, 1.0, 0.012),        // stationary control peak
                (drifting_ppm, 1.0, 0.012), // pure shift-drift peak (constant area)
            ],
            0.015,
            &mut rng,
        );
        points.push(make_point(idx, t_min * dt_s, spec));
    }

    let series = ReactionSeries {
        label: "ShiftDriftTest".to_string(),
        points,
        ref_target_ppm: None,
        warnings: Vec::new(),
    };
    let report =
        detect_reacting_mixture_drift(&series, &DriftDetectionConfig::default()).expect("ok");

    assert!(
        !report.is_reacting,
        "pure shift drift must not flag reacting"
    );
    assert_eq!(report.total_peaks_tested, 2);
    assert_eq!(report.shift_drift_count, 1);
    assert_eq!(report.shift_drift_summary.drifting_peak_count, 1);

    let stat = report
        .observations
        .iter()
        .find(|o| (o.center_ppm - 2.100).abs() < 0.02)
        .expect("stationary peak");
    assert_eq!(stat.trend, PeakTrendKind::Stationary);
    assert!(!stat.is_significant);

    let drift = report
        .observations
        .iter()
        .find(|o| (o.center_ppm - 4.2125).abs() < 0.04)
        .expect("drifting peak");
    assert_eq!(drift.trend, PeakTrendKind::ShiftDrift);
    assert!(drift.is_significant);
    assert!(
        (drift.shift_drift_ppm_per_min - true_slope_ppm_per_min).abs() < 0.0003,
        "got slope {} expected {}",
        drift.shift_drift_ppm_per_min,
        true_slope_ppm_per_min
    );
    assert!(drift.max_shift_drift_ppm >= 0.022);
}

#[test]
fn detects_large_continuous_shift_drift_without_splitting_cluster() {
    let axis = AxisPpm::from_bounds("1H", 8192, 8.0, 0.0, 500.0);
    let mut rng = Rng64(0xCAFE_BABE_1234_5678);
    let n_tp = 16usize;
    let true_slope_ppm_per_min = 0.003_f64; // +0.045 ppm over 15 min (> default tol 0.03)

    let mut points = Vec::with_capacity(n_tp);
    for idx in 0..n_tp {
        let t_min = idx as f64;
        let drifting_ppm = 5.000 + true_slope_ppm_per_min * t_min;
        let spec = make_spectrum(
            &format!("bigshift_{idx}"),
            &axis,
            &[(drifting_ppm, 1.0, 0.012)],
            0.01,
            &mut rng,
        );
        points.push(make_point(idx, t_min * 60.0, spec));
    }

    let series = ReactionSeries {
        label: "LargeShiftDrift".to_string(),
        points,
        ref_target_ppm: None,
        warnings: Vec::new(),
    };
    let report =
        detect_reacting_mixture_drift(&series, &DriftDetectionConfig::default()).expect("ok");

    assert_eq!(
        report.total_peaks_tested, 1,
        "smoothly drifting peak should remain one consensus cluster"
    );
    assert_eq!(report.shift_drift_count, 1);
    let drift = &report.observations[0];
    assert_eq!(drift.trend, PeakTrendKind::ShiftDrift);
    assert!(
        (drift.shift_drift_ppm_per_min - true_slope_ppm_per_min).abs() < 0.0003,
        "got {}",
        drift.shift_drift_ppm_per_min
    );
}

#[test]
fn handles_adversarial_and_edge_case_series_cleanly() {
    let axis = AxisPpm::from_bounds("1H", 256, 8.0, 0.0, 500.0);
    let cfg = DriftDetectionConfig::default();

    // Empty series.
    let empty = ReactionSeries {
        label: "empty".to_string(),
        points: Vec::new(),
        ref_target_ppm: None,
        warnings: Vec::new(),
    };
    assert!(detect_reacting_mixture_drift(&empty, &cfg).is_err());

    // < 3 points fails cleanly.
    let two_pts = ReactionSeries {
        label: "two".to_string(),
        points: vec![
            make_point(
                0,
                0.0,
                Spectrum1D::new(
                    "a",
                    Experiment1DKind::Proton1D,
                    axis.clone(),
                    vec![0.0; 256],
                    None,
                ),
            ),
            make_point(
                1,
                60.0,
                Spectrum1D::new(
                    "b",
                    Experiment1DKind::Proton1D,
                    axis.clone(),
                    vec![0.0; 256],
                    None,
                ),
            ),
        ],
        ref_target_ppm: None,
        warnings: Vec::new(),
    };
    assert!(detect_reacting_mixture_drift(&two_pts, &cfg).is_err());

    // Exactly 3 zero spectra succeeds with warning and is_reacting == false.
    let three_pts = ReactionSeries {
        label: "three".to_string(),
        points: (0..3)
            .map(|i| {
                make_point(
                    i,
                    i as f64 * 60.0,
                    Spectrum1D::new(
                        "z",
                        Experiment1DKind::Proton1D,
                        axis.clone(),
                        vec![0.0; 256],
                        None,
                    ),
                )
            })
            .collect(),
        ref_target_ppm: None,
        warnings: Vec::new(),
    };
    let r3 = detect_reacting_mixture_drift(&three_pts, &cfg).expect("3 zero spectra");
    assert!(!r3.is_reacting);
    assert_eq!(r3.total_peaks_tested, 0);
    assert!(!r3.warnings.is_empty());

    // NaN intensity rejected cleanly.
    let mut bad_data = vec![0.0; 256];
    bad_data[100] = f64::NAN;
    let nan_series = ReactionSeries {
        label: "nan".to_string(),
        points: vec![
            make_point(
                0,
                0.0,
                Spectrum1D::new(
                    "a",
                    Experiment1DKind::Proton1D,
                    axis.clone(),
                    bad_data,
                    None,
                ),
            ),
            make_point(
                1,
                60.0,
                Spectrum1D::new(
                    "b",
                    Experiment1DKind::Proton1D,
                    axis.clone(),
                    vec![0.0; 256],
                    None,
                ),
            ),
            make_point(
                2,
                120.0,
                Spectrum1D::new(
                    "c",
                    Experiment1DKind::Proton1D,
                    axis.clone(),
                    vec![0.0; 256],
                    None,
                ),
            ),
            make_point(
                3,
                180.0,
                Spectrum1D::new(
                    "d",
                    Experiment1DKind::Proton1D,
                    axis.clone(),
                    vec![0.0; 256],
                    None,
                ),
            ),
        ],
        ref_target_ppm: None,
        warnings: Vec::new(),
    };
    assert!(detect_reacting_mixture_drift(&nan_series, &cfg).is_err());

    // Invalid config rejected cleanly.
    let bad_cfg = DriftDetectionConfig {
        fdr_alpha: 0.0,
        ..DriftDetectionConfig::default()
    };
    assert!(detect_reacting_mixture_drift(&three_pts, &bad_cfg).is_err());
}

fn moving_average_in_place(y: &mut [f64], kernel: usize) {
    if kernel <= 1 || y.is_empty() {
        return;
    }
    let half = kernel / 2;
    let src = y.to_vec();
    let n = src.len();
    for (i, slot) in y.iter_mut().enumerate() {
        let lo = i.saturating_sub(half);
        let hi = (i + half + 1).min(n);
        let sum: f64 = src[lo..hi].iter().sum();
        *slot = sum / ((hi - lo) as f64);
    }
}

#[test]
fn b3_linewidth_broadening_ramp_zero_false_positives() {
    // Same 5 stationary peak positions/intensities as synthesize_stationary_control.
    let axis = AxisPpm::from_bounds("1H", 32_768, 10.0, 0.0, 400.0);
    let is_ppm = 0.50_f64;
    let peaks = [
        (7.20_f64, 1.0_f64),
        (5.80, 0.9),
        (4.60, 0.5),
        (2.90, 0.7),
        (is_ppm, 1.0),
    ];
    let n_tp = 20usize;
    let noise_sigma = 0.002_f64;
    let ingest_cfg = IngestConfig {
        ref_target_ppm: Some(is_ppm),
        ref_search_half_width_ppm: 0.15,
        max_ref_drift_ppm: 0.10,
        ref_integral_window_ppm: Some((is_ppm - 0.25, is_ppm + 0.25)),
        ref_target_area: 1.0,
        normalization: IngestNormalization::ReceiverGainAndRefArea,
        fallback_step_s: 60.0,
    };
    let drift_cfg = DriftDetectionConfig {
        excluded_windows_ppm: vec![(is_ppm - 0.25, is_ppm + 0.25)],
        ..DriftDetectionConfig::default()
    };

    let n_seeds = 20u64;
    let mut fp_count = 0usize;
    let mut max_rel_change = 0.0_f64;
    let mut max_tested = 0usize;

    for seed in 0..n_seeds {
        let mut rng = Rng64(0xB300_0000_0000_0001 + seed * 1009);
        let mut points = Vec::with_capacity(n_tp);
        for idx in 0..n_tp {
            let frac = (idx as f64) / ((n_tp - 1) as f64);
            let lw_hz = 1.0 + 2.0 * frac; // 1.0 -> 3.0 Hz broadening ramp
            let fwhm_ppm = lw_hz / 400.0;
            let spec_peaks: Vec<(f64, f64, f64)> = peaks
                .iter()
                .map(|&(ppm, area)| (ppm, area, fwhm_ppm))
                .collect();
            let spec = make_spectrum(
                &format!("b3_s{seed}_t{idx}"),
                &axis,
                &spec_peaks,
                noise_sigma,
                &mut rng,
            );
            points.push(make_point(idx, idx as f64 * 60.0, spec));
        }

        let mut series = ReactionSeries {
            label: format!("B3_lw_ramp_seed_{seed}"),
            points,
            ref_target_ppm: Some(is_ppm),
            warnings: Vec::new(),
        };
        normalize_and_align_series(&mut series, &ingest_cfg).expect("normalize b3");
        let report = detect_reacting_mixture_drift(&series, &drift_cfg).expect("drift b3");
        max_tested = max_tested.max(report.total_peaks_tested);
        for obs in &report.observations {
            max_rel_change = max_rel_change.max(obs.relative_change);
        }
        if report.is_reacting {
            fp_count += 1;
            eprintln!(
                "B3_FP seed={seed} tested={} growing={} decaying={} inter={} sigma={:.6}",
                report.total_peaks_tested,
                report.growing_count,
                report.decaying_count,
                report.intermediate_count,
                report.noise_sigma
            );
        }
    }

    eprintln!(
        "B3_SUMMARY: fp={fp_count}/{n_seeds} max_tested={max_tested} max_rel_change={:.4}",
        max_rel_change
    );
    assert_eq!(fp_count, 0, "B3 linewidth broadening false positives");
    assert_eq!(
        max_tested, 4,
        "B3 should detect only the 4 non-excluded stationary peaks, got {max_tested}"
    );
    assert!(
        max_rel_change < 0.08,
        "B3 max relative area change {max_rel_change:.4} exceeded 8%"
    );
}

#[test]
fn b4_smoothed_correlated_noise_zero_fp_and_accurate_sigma() {
    let base_sigma = 0.01_f64;
    let drift_cfg = DriftDetectionConfig {
        excluded_windows_ppm: vec![(0.25, 0.75)],
        ..DriftDetectionConfig::default()
    };
    let n_seeds = 50u64;

    for &kernel in &[3usize, 5, 9] {
        let expected_sigma = base_sigma / (kernel as f64).sqrt();
        let mut fp_count = 0usize;
        let mut sigma_sum = 0.0_f64;
        let mut sigma_min = f64::INFINITY;
        let mut sigma_max = 0.0_f64;

        for seed in 0..n_seeds {
            let cfg = SyntheticReactionConfig {
                n_timepoints: 20,
                duration_s: 1200.0,
                n_points_ppm: 2048,
                ppm_max: 10.0,
                ppm_min: 0.0,
                obs_mhz: 400.0,
                linewidth_hz: 1.5,
                noise_sigma: base_sigma,
                seed: 0xB400_0000 + (kernel as u64) * 10_000 + seed * 37,
                vary_receiver_gain: false,
                ref_jitter_ppm: 0.0,
            };
            let mut series = synthesize_stationary_control(&cfg);
            for pt in &mut series.points {
                moving_average_in_place(&mut pt.spectrum.real, kernel);
            }
            let report = detect_reacting_mixture_drift(&series, &drift_cfg).expect("drift b4");
            if report.is_reacting {
                fp_count += 1;
                eprintln!(
                    "B4_FP k={kernel} seed={seed} growing={} decaying={} inter={} sigma={:.6}",
                    report.growing_count,
                    report.decaying_count,
                    report.intermediate_count,
                    report.noise_sigma
                );
            }
            sigma_sum += report.noise_sigma;
            sigma_min = sigma_min.min(report.noise_sigma);
            sigma_max = sigma_max.max(report.noise_sigma);
        }

        let mean_sigma = sigma_sum / (n_seeds as f64);
        let ratio = mean_sigma / expected_sigma;
        eprintln!(
            "B4_SUMMARY k={kernel}: fp={fp_count}/{n_seeds} mean_sigma={mean_sigma:.6} expected={expected_sigma:.6} ratio={ratio:.4} range=[{sigma_min:.6}, {sigma_max:.6}]"
        );
        assert_eq!(fp_count, 0, "B4 k={kernel} false positives");
        assert!(
            (0.75..=1.25).contains(&ratio),
            "B4 k={kernel} noise_sigma mean {mean_sigma:.6} deviated >25% from expected {expected_sigma:.6} (ratio={ratio:.4})"
        );
    }
}

#[test]
fn dc_offset_and_linear_ramp_produce_zero_false_positives() {
    let base_sigma = 0.01_f64;
    let drift_cfg = DriftDetectionConfig {
        excluded_windows_ppm: vec![(0.25, 0.75)],
        ..DriftDetectionConfig::default()
    };

    for seed in 0..10u64 {
        let cfg = SyntheticReactionConfig {
            n_timepoints: 20,
            duration_s: 1200.0,
            n_points_ppm: 2048,
            ppm_max: 10.0,
            ppm_min: 0.0,
            obs_mhz: 400.0,
            linewidth_hz: 1.5,
            noise_sigma: base_sigma,
            seed: 0xDC00_0000 + seed * 53,
            vary_receiver_gain: false,
            ref_jitter_ppm: 0.0,
        };
        let mut series = synthesize_stationary_control(&cfg);
        let n_bins = series.points[0].spectrum.real.len();
        for pt in &mut series.points {
            let dc = 6.0 * base_sigma;
            for (i, v) in pt.spectrum.real.iter_mut().enumerate() {
                let ramp = base_sigma * (i as f64) / ((n_bins.saturating_sub(1)).max(1) as f64);
                *v += dc + ramp;
            }
        }
        let report = detect_reacting_mixture_drift(&series, &drift_cfg).expect("drift dc+ramp");
        assert!(
            !report.is_reacting,
            "DC+ramp false positive on seed {seed}: growing={} decaying={} inter={} tested={}",
            report.growing_count,
            report.decaying_count,
            report.intermediate_count,
            report.total_peaks_tested
        );
        assert_eq!(report.total_peaks_tested, 4, "seed {seed}");
        let ratio = report.noise_sigma / base_sigma;
        assert!(
            (0.85..=1.15).contains(&ratio),
            "DC+ramp seed {seed}: noise_sigma={:.6} expected={base_sigma:.6}",
            report.noise_sigma
        );
    }
}
