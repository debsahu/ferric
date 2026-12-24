//! End-to-end quantitative acceptance benchmarks for Phase 33 (`T33.6`,
//! `docs/specs/27-reaction-monitoring-and-kinetics.md` §4).
//!
//! # Clean-Room Provenance
//! Original acceptance test harness exercising `nmr_core::reaction_monitor`
//! (ingest/alignment, Mann–Kendall + BH-FDR + Theil–Sen drift detection,
//! `qNMR`-normalized ROI & shared-shape pseudo-Voigt trajectories, `MCR-ALS`,
//! kinetic model selection, Burés `VTNA`, and Eyring/Arrhenius thermodynamics).

use std::f64::consts::PI;

use nmr_core::evidence_graph::EvidenceGraph;
use nmr_core::nmr1d::{Experiment1DKind, Spectrum1D};
use nmr_core::reaction_monitor::{
    analyze_vtna, deconvolve_shared_voigt_series, detect_reacting_mixture_drift,
    emit_drift_to_evidence_graph, estimate_svd_rank, extract_roi_trajectories,
    fit_eyring_arrhenius, fit_kinetic_model, normalize_and_align_series, run_mcr_als,
    select_best_kinetic_model, synthesize_five_component_reaction, synthesize_stationary_control,
    synthesize_temperature_series, synthesize_vtna_pair, DeconvPeakSpec, DriftDetectionConfig,
    IngestConfig, IngestNormalization, KineticFitConfig, KineticFitResult, KineticModelKind,
    McrAlsConfig, PeakTrendKind, ReactionSeries, RoiSpec, SpeciesRole, SyntheticReactionConfig,
    TimeAxisSource, TimePointSpectrum,
};
use nmr_core::rng::Rng;
use nmr_core::spectrum::AxisPpm;

const R_GAS_J_PER_MOL_K: f64 = 8.314_462_618;

fn param_value(fit: &KineticFitResult, name: &str) -> f64 {
    fit.parameters
        .iter()
        .find(|p| p.name == name)
        .map(|p| p.value)
        .unwrap_or_else(|| panic!("missing fitted parameter '{name}'"))
}

fn rel_err_pct(actual: f64, expected: f64) -> f64 {
    100.0 * (actual - expected).abs() / expected.abs().max(1e-12)
}

fn pearson_corr(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let n = a.len() as f64;
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut da = 0.0;
    let mut db = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let dx = x - ma;
        let dy = y - mb;
        num += dx * dy;
        da += dx * dx;
        db += dy * dy;
    }
    let denom = (da * db).sqrt();
    if denom <= 0.0 {
        0.0
    } else {
        num / denom
    }
}

fn render_lorentzian(
    axis: &AxisPpm,
    peaks: &[(f64, f64)],
    linewidth_hz: f64,
    noise_sigma: f64,
    global_shift_ppm: f64,
    gain: f64,
    rng: &mut Rng,
) -> Vec<f64> {
    let dx = axis.step_ppm.abs();
    let natural_gamma = 0.5 * linewidth_hz.max(0.1) / axis.obs_mhz.max(1.0);
    let gamma = natural_gamma.max(2.5 * dx);
    let norm = gamma / PI;
    let gamma2 = gamma * gamma;

    let mut real = vec![0.0_f64; axis.size];
    for (i, slot) in real.iter_mut().enumerate() {
        let ppm = axis.index_to_ppm(i as f64);
        let mut y = 0.0_f64;
        for &(center, area) in peaks {
            let d = ppm - (center + global_shift_ppm);
            y += area * norm / (d * d + gamma2);
        }
        if noise_sigma > 0.0 {
            y += rng.normal(0.0, noise_sigma);
        }
        *slot = y * gain;
    }
    real
}

/// Build a 5-component synthetic consecutive reaction series:
/// `A -> I -> P` (first-order `k1`, `k2`) + spectator `S` + internal standard `IS`.
fn build_five_comp_consecutive_series(
    n_timepoints: usize,
    duration_s: f64,
    k1: f64,
    k2: f64,
    noise_sigma: f64,
    seed: u64,
) -> (ReactionSeries, Vec<f64>, [Vec<f64>; 3]) {
    let axis = AxisPpm::from_bounds("1H", 4096, 10.0, 0.0, 400.0);
    let dt = duration_s / (n_timepoints - 1) as f64;
    let mut rng = Rng::new(seed);
    let a0 = 1.0_f64;
    let times: Vec<f64> = (0..n_timepoints).map(|i| i as f64 * dt).collect();

    let mut ca_all = Vec::with_capacity(n_timepoints);
    let mut ci_all = Vec::with_capacity(n_timepoints);
    let mut cp_all = Vec::with_capacity(n_timepoints);
    let mut points = Vec::with_capacity(n_timepoints);

    let rg_palette = [32.0, 64.0, 128.0, 48.0];
    for (idx, &t) in times.iter().enumerate() {
        let ca = a0 * (-k1 * t).exp();
        let ci = a0 * (k1 / (k2 - k1)) * ((-k1 * t).exp() - (-k2 * t).exp());
        let cp = a0 - ca - ci;
        ca_all.push(ca);
        ci_all.push(ci);
        cp_all.push(cp);

        let gain = rg_palette[idx % rg_palette.len()];
        let jitter = rng.uniform(-0.025, 0.025);
        let peaks = [
            (7.40, ca),   // reactant A
            (4.80, ci),   // transient intermediate I
            (2.80, cp),   // product P
            (6.10, 0.60), // stationary spectator S
            (0.50, 1.00), // internal standard IS
        ];
        let real = render_lorentzian(&axis, &peaks, 1.5, noise_sigma, jitter, gain, &mut rng);
        let spec = Spectrum1D::new(
            format!("consec_t{idx:03}"),
            Experiment1DKind::Proton1D,
            axis.clone(),
            real,
            None,
        );
        points.push(TimePointSpectrum {
            index: idx,
            time_s: t,
            time_source: TimeAxisSource::Explicit,
            temperature_k: Some(298.15),
            receiver_gain: Some(gain),
            nc_proc: Some(0),
            applied_shift_ppm: 0.0,
            normalization_scale: 1.0,
            spectrum: spec,
        });
    }

    let series = ReactionSeries {
        label: "five_comp_consecutive_aip".to_string(),
        points,
        ref_target_ppm: Some(0.50),
        warnings: Vec::new(),
    };
    (series, times, [ca_all, ci_all, cp_all])
}

/// Gate 4.1a: End-to-end 5-component `A -> I -> P` (+ spectator + internal standard)
/// with varying receiver gain and referencing jitter:
/// - `< 1%` relative bias on `k1` and `k2`
/// - `100%` recall of transient intermediate (`RiseThenDecay`)
/// - `< 1%` mass-balance closure error
/// - valid `EvidenceGraph` emission
#[test]
fn gate1_five_comp_consecutive_kinetics_intermediate_and_mass_balance() {
    let k1 = 0.0040;
    let k2 = 0.0016;
    let (mut series, _times, _truth) =
        build_five_comp_consecutive_series(24, 1800.0, k1, k2, 0.0005, 7);

    let ingest_cfg = IngestConfig {
        ref_target_ppm: Some(0.50),
        ref_search_half_width_ppm: 0.15,
        max_ref_drift_ppm: 0.10,
        ref_integral_window_ppm: Some((0.25, 0.75)),
        ref_target_area: 1.0,
        normalization: IngestNormalization::ReceiverGainAndRefArea,
        fallback_step_s: 60.0,
    };
    normalize_and_align_series(&mut series, &ingest_cfg).expect("normalize & align");

    let drift_cfg = DriftDetectionConfig {
        excluded_windows_ppm: vec![(0.25, 0.75)],
        ..DriftDetectionConfig::default()
    };
    let report = detect_reacting_mixture_drift(&series, &drift_cfg).expect("drift report");
    assert!(report.is_reacting, "expected reacting mixture");

    let obs_i = report
        .observations
        .iter()
        .find(|o| (o.center_ppm - 4.80).abs() < 0.05)
        .expect("intermediate I peak at 4.80 ppm must be detected");
    assert_eq!(
        obs_i.trend,
        PeakTrendKind::RiseThenDecay,
        "intermediate I must be classified RiseThenDecay, got {:?} ({})",
        obs_i.trend,
        obs_i.rationale
    );
    let inter_count_ok = report.intermediate_count == 1;
    if !inter_count_ok {
        let inter: Vec<_> = report
            .observations
            .iter()
            .filter(|o| {
                matches!(
                    o.trend,
                    PeakTrendKind::RiseThenDecay | PeakTrendKind::DecayThenRise
                )
            })
            .map(|o| (o.center_ppm, o.trend, o.q_value, o.relative_change))
            .collect();
        eprintln!(
            "GATE1_INTERMEDIATES (count={}, noise_sigma={:.6}, total_tested={}): {:?}",
            report.intermediate_count, report.noise_sigma, report.total_peaks_tested, inter
        );
    }

    let obs_a = report
        .observations
        .iter()
        .find(|o| (o.center_ppm - 7.40).abs() < 0.05)
        .expect("reactant A peak");
    assert_eq!(obs_a.trend, PeakTrendKind::Decaying);

    let obs_p = report
        .observations
        .iter()
        .find(|o| (o.center_ppm - 2.80).abs() < 0.05)
        .expect("product P peak");
    assert_eq!(obs_p.trend, PeakTrendKind::Growing);

    let obs_s = report
        .observations
        .iter()
        .find(|o| (o.center_ppm - 6.10).abs() < 0.05)
        .expect("spectator S peak");
    assert_eq!(obs_s.trend, PeakTrendKind::Stationary);

    // Emit into EvidenceGraph and confirm referential integrity.
    let mut graph = EvidenceGraph::default();
    emit_drift_to_evidence_graph(&report, &mut graph).expect("emit drift evidence");
    assert!(graph.validate().is_ok());

    // Extract qNMR-normalized trajectories via shared-shape pseudo-Voigt deconvolution
    // (avoids finite Lorentzian wing truncation across wide ROIs).
    let axis = &series.points[0].spectrum.axis;
    let dx = axis.step_ppm.abs();
    let fwhm_ppm = (2.0 * (0.5 * 1.5_f64 / axis.obs_mhz).max(2.5 * dx)).max(1e-6);
    let specs = vec![
        DeconvPeakSpec {
            name: "A".to_string(),
            role: SpeciesRole::Reactant,
            center_ppm: 7.40,
            fwhm_ppm,
            eta: 1.0,
            proton_count: 1.0,
        },
        DeconvPeakSpec {
            name: "I".to_string(),
            role: SpeciesRole::Intermediate,
            center_ppm: 4.80,
            fwhm_ppm,
            eta: 1.0,
            proton_count: 1.0,
        },
        DeconvPeakSpec {
            name: "P".to_string(),
            role: SpeciesRole::Product,
            center_ppm: 2.80,
            fwhm_ppm,
            eta: 1.0,
            proton_count: 1.0,
        },
        DeconvPeakSpec {
            name: "IS".to_string(),
            role: SpeciesRole::InternalStandard,
            center_ppm: 0.50,
            fwhm_ppm,
            eta: 1.0,
            proton_count: 1.0,
        },
    ];
    let table = deconvolve_shared_voigt_series(&series, &specs, Some("IS"), Some(1.0), "mM")
        .expect("deconvolve shared Voigt");
    let max_mb_err = table
        .mass_balance_pct
        .iter()
        .map(|&v| (v - 100.0).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_mb_err < 1.0,
        "mass balance closure error too high: {max_mb_err:.4}% (limit < 1.0%)"
    );

    let fit_cfg = KineticFitConfig::default();
    let fit = fit_kinetic_model(&table, KineticModelKind::ConsecutiveFirstOrder, &fit_cfg)
        .expect("fit consecutive");
    assert!(fit.converged);
    let k1_hat = param_value(&fit, "k1");
    let k2_hat = param_value(&fit, "k2");
    let k1_err = rel_err_pct(k1_hat, k1);
    let k2_err = rel_err_pct(k2_hat, k2);
    assert!(
        k1_err < 1.0,
        "k1 relative bias too high: {k1_err:.4}% (hat={k1_hat:.6e}, true={k1:.6e})"
    );
    assert!(
        k2_err < 1.0,
        "k2 relative bias too high: {k2_err:.4}% (hat={k2_hat:.6e}, true={k2:.6e})"
    );
    assert!(
        fit.mass_balance_max_err_pct < 1.0,
        "fit mass balance err too high: {:.4}%",
        fit.mass_balance_max_err_pct
    );

    // Also verify AICc model selection picks ConsecutiveFirstOrder.
    let candidates = [
        KineticModelKind::ZeroOrder,
        KineticModelKind::FirstOrder,
        KineticModelKind::ReversibleFirstOrder,
        KineticModelKind::ConsecutiveFirstOrder,
    ];
    let (best, rows) = select_best_kinetic_model(&table, &candidates, &fit_cfg)
        .expect("select best kinetic model");
    assert_eq!(best.model, KineticModelKind::ConsecutiveFirstOrder);
    assert_eq!(rows[0].model, KineticModelKind::ConsecutiveFirstOrder);

    eprintln!(
        "GATE1_CONSEC: k1_err={k1_err:.4}% k2_err={k2_err:.4}% max_mb_err={max_mb_err:.4}% R2={:.6} intermediate_count={}",
        fit.r_squared, report.intermediate_count
    );
    assert_eq!(
        report.intermediate_count, 1,
        "expected exactly 1 intermediate observation (found {} across {} tested peaks; noise_sigma={:.6})",
        report.intermediate_count, report.total_peaks_tested, report.noise_sigma
    );
}

/// Gate 4.1b: Exercise the built-in `synthesize_five_component_reaction` (`A + B -> I -> P` + IS)
/// end-to-end for drift detection (100% intermediate recall) and ROI mass balance closure.
#[test]
fn gate1b_builtin_five_component_abip_drift_and_mass_balance() {
    let cfg = SyntheticReactionConfig {
        n_timepoints: 20,
        duration_s: 1500.0,
        n_points_ppm: 4096,
        ppm_max: 10.0,
        ppm_min: 0.0,
        obs_mhz: 400.0,
        linewidth_hz: 1.5,
        noise_sigma: 0.001,
        seed: 2026,
        vary_receiver_gain: true,
        ref_jitter_ppm: 0.02,
    };
    let (mut series, truth) = synthesize_five_component_reaction(&cfg, 0.0040, 0.0015);
    let is_ppm = truth.internal_std_ppm;
    normalize_and_align_series(
        &mut series,
        &IngestConfig {
            ref_target_ppm: Some(is_ppm),
            ref_search_half_width_ppm: 0.15,
            max_ref_drift_ppm: 0.10,
            ref_integral_window_ppm: Some((is_ppm - 0.25, is_ppm + 0.25)),
            ref_target_area: truth.internal_std_conc,
            normalization: IngestNormalization::ReceiverGainAndRefArea,
            fallback_step_s: 60.0,
        },
    )
    .expect("align builtin 5-comp");

    let report = detect_reacting_mixture_drift(
        &series,
        &DriftDetectionConfig {
            excluded_windows_ppm: vec![(is_ppm - 0.25, is_ppm + 0.25)],
            ..DriftDetectionConfig::default()
        },
    )
    .expect("drift builtin 5-comp");

    assert!(report.is_reacting);
    let obs_i = report
        .observations
        .iter()
        .find(|o| (o.center_ppm - truth.species_ppm[2]).abs() < 0.05)
        .expect("intermediate I detected");
    assert_eq!(
        obs_i.trend,
        PeakTrendKind::RiseThenDecay,
        "builtin 5-comp intermediate I misclassified as {:?}",
        obs_i.trend
    );

    // Check mass balance for A + I + P (stoichiometrically conserved in A + B -> I -> P)
    // and include B so SecondOrderConsecutiveAbip can recover k1, k2, A0, B0, I0, P0.
    let rois = vec![
        RoiSpec {
            name: "A".to_string(),
            role: SpeciesRole::Reactant,
            lo_ppm: truth.species_ppm[0] - 0.30,
            hi_ppm: truth.species_ppm[0] + 0.30,
            proton_count: 1.0,
        },
        RoiSpec {
            name: "B".to_string(),
            role: SpeciesRole::Reactant,
            lo_ppm: truth.species_ppm[1] - 0.30,
            hi_ppm: truth.species_ppm[1] + 0.30,
            proton_count: 1.0,
        },
        RoiSpec {
            name: "I".to_string(),
            role: SpeciesRole::Intermediate,
            lo_ppm: truth.species_ppm[2] - 0.30,
            hi_ppm: truth.species_ppm[2] + 0.30,
            proton_count: 1.0,
        },
        RoiSpec {
            name: "P".to_string(),
            role: SpeciesRole::Product,
            lo_ppm: truth.species_ppm[3] - 0.30,
            hi_ppm: truth.species_ppm[3] + 0.30,
            proton_count: 1.0,
        },
        RoiSpec {
            name: "IS".to_string(),
            role: SpeciesRole::InternalStandard,
            lo_ppm: is_ppm - 0.30,
            hi_ppm: is_ppm + 0.30,
            proton_count: 1.0,
        },
    ];
    let mb_rois = vec![
        rois[0].clone(),
        rois[2].clone(),
        rois[3].clone(),
        rois[4].clone(),
    ];
    let mb_table = extract_roi_trajectories(
        &series,
        &mb_rois,
        Some("IS"),
        Some(truth.internal_std_conc),
        "mM",
    )
    .expect("mass-balance roi trajectories");
    let max_mb_err = mb_table
        .mass_balance_pct
        .iter()
        .map(|&v| (v - 100.0).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_mb_err < 1.0,
        "builtin 5-comp ROI mass balance err too high: {max_mb_err:.4}%"
    );

    let table = extract_roi_trajectories(
        &series,
        &rois,
        Some("IS"),
        Some(truth.internal_std_conc),
        "mM",
    )
    .expect("full abip roi trajectories");
    assert_eq!(truth.model, KineticModelKind::SecondOrderConsecutiveAbip);
    let fit = fit_kinetic_model(
        &table,
        KineticModelKind::SecondOrderConsecutiveAbip,
        &KineticFitConfig::default(),
    )
    .expect("fit SecondOrderConsecutiveAbip on builtin 5-comp");
    let k1_err = rel_err_pct(param_value(&fit, "k1"), truth.k1);
    let k2_err = rel_err_pct(param_value(&fit, "k2"), truth.k2);
    assert!(
        k1_err < 1.0,
        "builtin 5-comp ABIP k1_err={k1_err:.4}% >= 1.0%"
    );
    assert!(
        k2_err < 1.0,
        "builtin 5-comp ABIP k2_err={k2_err:.4}% >= 1.0%"
    );
    assert!(
        fit.r_squared > 0.999,
        "ABIP R2={:.6} <= 0.999",
        fit.r_squared
    );
    eprintln!(
        "GATE1B_BUILTIN_ABIP: intermediate={:?} max_mb_err={max_mb_err:.4}% abip_k1_err={k1_err:.4}% abip_k2_err={k2_err:.4}% R2={:.6}",
        obs_i.trend, fit.r_squared
    );
}

/// Gate 4.2: Stationary-control specificity — 0 false-positive drift flags (`is_reacting == false`)
/// across 5 noisy stationary control seeds with minor receiver-gain and referencing perturbations.
#[test]
fn gate2_stationary_control_zero_false_positives_five_seeds() {
    let mut fp_seeds = 0usize;
    for seed in 0..5_u64 {
        let cfg = SyntheticReactionConfig {
            n_timepoints: 20,
            duration_s: 1200.0,
            n_points_ppm: 4096,
            ppm_max: 10.0,
            ppm_min: 0.0,
            obs_mhz: 400.0,
            linewidth_hz: 1.5,
            noise_sigma: 0.005,
            seed: 1000 + seed * 17,
            vary_receiver_gain: true,
            ref_jitter_ppm: 0.015,
        };
        let mut series = synthesize_stationary_control(&cfg);
        let is_ppm = series.ref_target_ppm.expect("internal std ppm");
        normalize_and_align_series(
            &mut series,
            &IngestConfig {
                ref_target_ppm: Some(is_ppm),
                ref_search_half_width_ppm: 0.15,
                max_ref_drift_ppm: 0.10,
                ref_integral_window_ppm: Some((is_ppm - 0.25, is_ppm + 0.25)),
                ref_target_area: 1.0,
                normalization: IngestNormalization::ReceiverGainAndRefArea,
                fallback_step_s: 60.0,
            },
        )
        .expect("normalize stationary control");

        let report = detect_reacting_mixture_drift(
            &series,
            &DriftDetectionConfig {
                excluded_windows_ppm: vec![(is_ppm - 0.25, is_ppm + 0.25)],
                ..DriftDetectionConfig::default()
            },
        )
        .expect("drift stationary control");

        if report.is_reacting {
            fp_seeds += 1;
            let flagged: Vec<_> = report
                .observations
                .iter()
                .filter(|o| o.is_significant)
                .map(|o| (o.center_ppm, o.trend, o.q_value, o.slope_to_noise))
                .collect();
            eprintln!(
                "GATE2_FP seed={seed} (noise_sigma={:.6}, total_tested={}): flagged={flagged:?}",
                report.noise_sigma, report.total_peaks_tested
            );
        }
        assert!(
            !report.is_reacting,
            "seed {seed}: false positive drift detected (grow={}, dec={}, int={}, shift={})",
            report.growing_count,
            report.decaying_count,
            report.intermediate_count,
            report.shift_drift_count
        );
    }
    eprintln!("GATE2_STATIONARY: fp_seeds={fp_seeds}/5");
}

/// Gate 4.3: Shift-drift isolation — pure global referencing offset produces 0 false shift-drift
/// flags after alignment; real site-specific shift drift is flagged with accurate `ppm/min` slope.
#[test]
fn gate3_shift_drift_isolation_global_vs_site_specific() {
    let axis = AxisPpm::from_bounds("1H", 4096, 10.0, 0.0, 500.0);
    let n_t = 16usize;
    let dt_s = 60.0_f64; // 1 minute spacing
    let ref_ppm = 0.50_f64;
    let static_ppm = 7.20_f64;
    let drift_base_ppm = 4.50_f64;
    let true_slope_ppm_per_min = 0.0020_f64; // +0.030 ppm over 15 min

    // Case A: Pure global referencing ramp (+0.003 ppm/min applied equally to ALL peaks).
    let mut rng_a = Rng::new(301);
    let mut global_pts = Vec::with_capacity(n_t);
    for i in 0..n_t {
        let t_min = i as f64;
        let global_offset = 0.003 * t_min;
        let peaks = [(ref_ppm, 1.0), (static_ppm, 1.0), (drift_base_ppm, 1.0)];
        let real = render_lorentzian(&axis, &peaks, 1.5, 0.001, global_offset, 1.0, &mut rng_a);
        global_pts.push(TimePointSpectrum {
            index: i,
            time_s: t_min * dt_s,
            time_source: TimeAxisSource::Explicit,
            temperature_k: Some(298.15),
            receiver_gain: Some(1.0),
            nc_proc: Some(0),
            applied_shift_ppm: 0.0,
            normalization_scale: 1.0,
            spectrum: Spectrum1D::new(
                format!("g{i:02}"),
                Experiment1DKind::Proton1D,
                axis.clone(),
                real,
                None,
            ),
        });
    }
    let mut aligned_global = ReactionSeries {
        label: "pure_global_offset".to_string(),
        points: global_pts,
        ref_target_ppm: Some(ref_ppm),
        warnings: Vec::new(),
    };
    normalize_and_align_series(
        &mut aligned_global,
        &IngestConfig {
            ref_target_ppm: Some(ref_ppm),
            ref_search_half_width_ppm: 0.15,
            max_ref_drift_ppm: 0.10,
            normalization: IngestNormalization::None,
            ..IngestConfig::default()
        },
    )
    .expect("align global offset");
    let report_global = detect_reacting_mixture_drift(
        &aligned_global,
        &DriftDetectionConfig {
            excluded_windows_ppm: vec![(ref_ppm - 0.15, ref_ppm + 0.15)],
            ..DriftDetectionConfig::default()
        },
    )
    .expect("drift global offset");
    assert_eq!(
        report_global.shift_drift_count, 0,
        "pure global offset produced {} false shift-drift flags",
        report_global.shift_drift_count
    );
    assert!(!report_global.is_reacting);

    // Case B: Site-specific drift on peak at 4.50 ppm (+0.002 ppm/min) superimposed on global offset.
    let mut rng_b = Rng::new(302);
    let mut site_pts = Vec::with_capacity(n_t);
    for i in 0..n_t {
        let t_min = i as f64;
        let global_offset = -0.0015 * t_min;
        let site_ppm = drift_base_ppm + true_slope_ppm_per_min * t_min;
        let peaks = [(ref_ppm, 1.0), (static_ppm, 1.0), (site_ppm, 1.0)];
        let real = render_lorentzian(&axis, &peaks, 1.5, 0.001, global_offset, 1.0, &mut rng_b);
        site_pts.push(TimePointSpectrum {
            index: i,
            time_s: t_min * dt_s,
            time_source: TimeAxisSource::Explicit,
            temperature_k: Some(298.15),
            receiver_gain: Some(1.0),
            nc_proc: Some(0),
            applied_shift_ppm: 0.0,
            normalization_scale: 1.0,
            spectrum: Spectrum1D::new(
                format!("s{i:02}"),
                Experiment1DKind::Proton1D,
                axis.clone(),
                real,
                None,
            ),
        });
    }
    let mut aligned_site = ReactionSeries {
        label: "site_specific_drift".to_string(),
        points: site_pts,
        ref_target_ppm: Some(ref_ppm),
        warnings: Vec::new(),
    };
    normalize_and_align_series(
        &mut aligned_site,
        &IngestConfig {
            ref_target_ppm: Some(ref_ppm),
            ref_search_half_width_ppm: 0.15,
            max_ref_drift_ppm: 0.10,
            normalization: IngestNormalization::None,
            ..IngestConfig::default()
        },
    )
    .expect("align site drift");
    let report_site = detect_reacting_mixture_drift(
        &aligned_site,
        &DriftDetectionConfig {
            excluded_windows_ppm: vec![(ref_ppm - 0.15, ref_ppm + 0.15)],
            peak_match_tol_ppm: 0.06,
            ..DriftDetectionConfig::default()
        },
    )
    .expect("drift site drift");

    let drifting = report_site
        .observations
        .iter()
        .find(|o| (o.center_ppm - drift_base_ppm).abs() < 0.08)
        .expect("drifting peak detected");
    assert_eq!(drifting.trend, PeakTrendKind::ShiftDrift);
    assert!(drifting.is_significant);
    let slope_err_pct = rel_err_pct(drifting.shift_drift_ppm_per_min, true_slope_ppm_per_min);
    assert!(
        slope_err_pct < 15.0,
        "shift drift slope error too high: {slope_err_pct:.2}% (got {:.6}, true {:.6})",
        drifting.shift_drift_ppm_per_min,
        true_slope_ppm_per_min
    );

    let static_obs = report_site
        .observations
        .iter()
        .find(|o| (o.center_ppm - static_ppm).abs() < 0.05)
        .expect("static peak detected");
    assert_eq!(static_obs.trend, PeakTrendKind::Stationary);

    eprintln!(
        "GATE3_SHIFT_DRIFT: global_fp={} site_slope={:.6} true={:.6} err={slope_err_pct:.2}%",
        report_global.shift_drift_count, drifting.shift_drift_ppm_per_min, true_slope_ppm_per_min
    );
}

/// Gate 4.4: `MCR-ALS` recovers rank 3 and species profiles with `R² >= 0.98` and `LOF <= 5%`
/// on synthetic 3-species reacting mixture (`A -> I -> P`).
#[test]
fn gate4_mcr_als_recovers_rank3_and_profiles() {
    let axis = AxisPpm::from_bounds("1H", 1024, 9.0, 1.0, 400.0);
    let mut rng = Rng::new(404);
    let n_t = 24usize;
    let k1 = 0.0045;
    let k2 = 0.0018;
    let a0 = 1.0;

    let mut matrix = Vec::with_capacity(n_t);
    let mut points = Vec::with_capacity(n_t);
    let mut true_profiles = [
        Vec::with_capacity(n_t),
        Vec::with_capacity(n_t),
        Vec::with_capacity(n_t),
    ];

    for i in 0..n_t {
        let t = i as f64 * 50.0;
        let ca = a0 * (-k1 * t).exp();
        let ci = a0 * (k1 / (k2 - k1)) * ((-k1 * t).exp() - (-k2 * t).exp());
        let cp = a0 - ca - ci;
        true_profiles[0].push(ca);
        true_profiles[1].push(ci);
        true_profiles[2].push(cp);

        let peaks = [(7.2, ca), (5.0, ci), (2.8, cp)];
        let real = render_lorentzian(&axis, &peaks, 1.8, 0.005, 0.0, 1.0, &mut rng);
        matrix.push(real.clone());
        points.push(TimePointSpectrum {
            index: i,
            time_s: t,
            time_source: TimeAxisSource::Explicit,
            temperature_k: Some(298.15),
            receiver_gain: Some(1.0),
            nc_proc: Some(0),
            applied_shift_ppm: 0.0,
            normalization_scale: 1.0,
            spectrum: Spectrum1D::new(
                format!("m{i:02}"),
                Experiment1DKind::Proton1D,
                axis.clone(),
                real,
                None,
            ),
        });
    }

    let svd = estimate_svd_rank(&matrix).expect("svd rank");
    assert_eq!(svd.suggested_rank, 3, "expected rank 3 from Malinowski IND");

    let series = ReactionSeries {
        label: "mcr_aip".to_string(),
        points,
        ref_target_ppm: None,
        warnings: Vec::new(),
    };
    let mcr = run_mcr_als(
        &series,
        Some((1.5, 8.5)),
        &McrAlsConfig {
            rank: 3,
            max_iter: 200,
            tol_lof_pct: 1e-4,
            non_negative_conc: true,
            non_negative_spec: true,
            unimodal_conc: true,
            closure_total: Some(1.0),
        },
    )
    .expect("run mcr-als");

    assert_eq!(mcr.rank, 3);
    assert!(mcr.converged);
    assert!(mcr.r_squared >= 0.98, "R2={:.5} < 0.98", mcr.r_squared);
    assert!(mcr.lof_pct <= 5.0, "LOF={:.3}% > 5.0%", mcr.lof_pct);

    // Verify each ground-truth species matches a distinct resolved column with r >= 0.99.
    let mut resolved_cols: Vec<Vec<f64>> = vec![vec![0.0; n_t]; 3];
    for (ti, row) in mcr.concentration_profiles.iter().enumerate() {
        for ci in 0..3 {
            resolved_cols[ci][ti] = row[ci];
        }
    }
    let mut used = [false; 3];
    let mut min_corr = 1.0_f64;
    for tp in &true_profiles {
        let mut best_j = 0usize;
        let mut best_r = -1.0_f64;
        for (j, rc) in resolved_cols.iter().enumerate() {
            if used[j] {
                continue;
            }
            let r = pearson_corr(tp, rc);
            if r > best_r {
                best_r = r;
                best_j = j;
            }
        }
        used[best_j] = true;
        min_corr = min_corr.min(best_r);
        assert!(best_r >= 0.99, "species correlation {best_r:.4} < 0.99");
    }

    eprintln!(
        "GATE4_MCR: rank={} R2={:.5} LOF={:.3}% min_profile_r={min_corr:.5}",
        svd.suggested_rank, mcr.r_squared, mcr.lof_pct
    );
}

/// Gate 4.5a: Burés `VTNA` recovers catalyst orders `0.5`, `1.0`, and `2.0`.
#[test]
fn gate5a_vtna_recovers_catalyst_orders() {
    let grid: Vec<f64> = (0..=20).map(|i| i as f64 * 0.125).collect();
    for (idx, &true_order) in [0.5_f64, 1.0, 2.0].iter().enumerate() {
        let runs = synthesize_vtna_pair(true_order, 0.05, 500 + idx as u64);
        let res = analyze_vtna(&runs, &grid).expect("vtna analysis");
        assert!(
            (res.best_order - true_order).abs() < 1e-9,
            "VTNA order mismatch: got {}, expected {true_order} (rmse={:.6e})",
            res.best_order,
            res.best_rmse
        );
        assert!(
            res.best_r2 > 0.999,
            "VTNA overlay R2 too low: {:.5}",
            res.best_r2
        );
        eprintln!(
            "GATE5A_VTNA: true={true_order:.2} best={:.2} rmse={:.3e} R2={:.5}",
            res.best_order, res.best_rmse, res.best_r2
        );
    }
}

/// Gate 4.5b: Eyring & Arrhenius recover `ΔH‡` and `Ea` within `< 2%` of synthetic ground truth.
#[test]
fn gate5b_eyring_arrhenius_within_two_percent() {
    let dh_true = 65.0_f64; // kJ/mol
    let ds_true = -42.0_f64; // J/(mol*K)
    let temps_k = [283.15, 288.15, 293.15, 298.15, 303.15, 308.15, 313.15];
    let t_mean = temps_k.iter().sum::<f64>() / temps_k.len() as f64;
    // Exact relation near mean T: Ea = ΔH‡ + R * T_mean.
    let ea_true = dh_true + (R_GAS_J_PER_MOL_K * t_mean) / 1000.0;

    // Noise-free reference check.
    let pts_clean = synthesize_temperature_series(dh_true, ds_true, &temps_k, 0.0, 601);
    let (eyring_c, arr_c) = fit_eyring_arrhenius(&pts_clean).expect("clean eyring/arrhenius");
    let dh_err_c = rel_err_pct(eyring_c.dh_kj_per_mol.value, dh_true);
    let ea_err_c = rel_err_pct(arr_c.ea_kj_per_mol.value, ea_true);
    assert!(dh_err_c < 0.01, "clean dH‡ err={dh_err_c:.5}%");
    assert!(ea_err_c < 0.5, "clean Ea err={ea_err_c:.5}%");

    // Noisy experimental series (1% relative rate-constant noise).
    let pts_noisy = synthesize_temperature_series(dh_true, ds_true, &temps_k, 0.01, 602);
    let (eyring_n, arr_n) = fit_eyring_arrhenius(&pts_noisy).expect("noisy eyring/arrhenius");
    let dh_err_n = rel_err_pct(eyring_n.dh_kj_per_mol.value, dh_true);
    let ea_err_n = rel_err_pct(arr_n.ea_kj_per_mol.value, ea_true);
    assert!(
        dh_err_n < 2.0,
        "noisy dH‡ err={dh_err_n:.3}% >= 2.0% (got {:.3}, true {dh_true:.3})",
        eyring_n.dh_kj_per_mol.value
    );
    assert!(
        ea_err_n < 2.0,
        "noisy Ea err={ea_err_n:.3}% >= 2.0% (got {:.3}, true {ea_true:.3})",
        arr_n.ea_kj_per_mol.value
    );
    assert!(eyring_n.r_squared > 0.999);
    assert!(arr_n.r_squared > 0.999);

    eprintln!(
        "GATE5B_THERMO: clean(dH_err={dh_err_c:.4}%, Ea_err={ea_err_c:.4}%) noisy(dH_err={dh_err_n:.3}%, Ea_err={ea_err_n:.3}%, R2={:.5})",
        eyring_n.r_squared
    );
}

/// Gate 4.1c (R1 B1): Dead-time offset recovery (`t_dead = 300 s`, 24 pts at 75 s spacing)
/// and explicit lack-of-fit warning when a misspecified model yields poor `R²` or residual structure.
#[test]
fn gate1c_dead_time_recovery_and_lack_of_fit_warning() {
    use nmr_core::reaction_monitor::{SpeciesTrajectory, TrajectoryTable};

    let k1 = 0.0040_f64;
    let k2 = 0.0016_f64;
    let t_dead = 300.0_f64;
    let n = 24usize;
    let dt = 75.0_f64;
    let a0 = 1.0_f64;
    let times_s: Vec<f64> = (0..n).map(|i| t_dead + i as f64 * dt).collect();
    let ca: Vec<f64> = times_s.iter().map(|&t| a0 * (-k1 * t).exp()).collect();
    let ci: Vec<f64> = times_s
        .iter()
        .map(|&t| a0 * (k1 / (k2 - k1)) * ((-k1 * t).exp() - (-k2 * t).exp()))
        .collect();
    let cp: Vec<f64> = (0..n).map(|i| a0 - ca[i] - ci[i]).collect();

    let table = TrajectoryTable {
        times_s,
        concentration_unit: "mM".to_string(),
        reference_name: None,
        reference_concentration: None,
        species: vec![
            SpeciesTrajectory {
                name: "A".to_string(),
                role: SpeciesRole::Reactant,
                proton_count: 1.0,
                raw_integrals: ca.clone(),
                concentrations: ca,
                std_errs: vec![0.0; n],
            },
            SpeciesTrajectory {
                name: "I".to_string(),
                role: SpeciesRole::Intermediate,
                proton_count: 1.0,
                raw_integrals: ci.clone(),
                concentrations: ci,
                std_errs: vec![0.0; n],
            },
            SpeciesTrajectory {
                name: "P".to_string(),
                role: SpeciesRole::Product,
                proton_count: 1.0,
                raw_integrals: cp.clone(),
                concentrations: cp,
                std_errs: vec![0.0; n],
            },
        ],
        mass_balance_pct: vec![100.0; n],
        warnings: Vec::new(),
    };

    let fit = fit_kinetic_model(
        &table,
        KineticModelKind::ConsecutiveFirstOrder,
        &KineticFitConfig::default(),
    )
    .expect("dead-time consecutive fit");
    let k1_err = rel_err_pct(param_value(&fit, "k1"), k1);
    let k2_err = rel_err_pct(param_value(&fit, "k2"), k2);
    assert!(k1_err < 0.1, "dead-time k1_err={k1_err:.4}%");
    assert!(k2_err < 0.1, "dead-time k2_err={k2_err:.4}%");
    assert!(fit.r_squared > 0.999999);

    let misspec = fit_kinetic_model(
        &table,
        KineticModelKind::ZeroOrder,
        &KineticFitConfig::default(),
    )
    .expect("misspecified zero-order fit");
    assert!(
        !misspec.warnings.is_empty(),
        "expected lack-of-fit warning for misspecified ZeroOrder on A->I->P"
    );
    eprintln!(
        "GATE1C_DEADTIME: k1_err={k1_err:.5}% k2_err={k2_err:.5}% misspec_warnings={}",
        misspec.warnings.len()
    );
}

/// Gate 4.2b (R1 B2 + N1/N4): Common observation-set `AICc` rejects phantom noisy intermediates,
/// and fast unidentifiable `k2 >> 1/dt` sets `unidentifiable = true` with a warning.
#[test]
fn gate2c_aicc_common_obs_and_identifiability() {
    use nmr_core::reaction_monitor::{SpeciesTrajectory, TrajectoryTable};

    let k = 0.002_f64;
    let n = 25usize;
    let dt = 60.0_f64;
    let mut rng = Rng::new(777);
    let times_s: Vec<f64> = (0..n).map(|i| i as f64 * dt).collect();
    let ca: Vec<f64> = times_s
        .iter()
        .map(|&t| ((-k * t).exp() + rng.normal(0.0, 0.005)).max(0.0))
        .collect();
    let cp: Vec<f64> = times_s
        .iter()
        .map(|&t| (1.0 - (-k * t).exp() + rng.normal(0.0, 0.005)).max(0.0))
        .collect();
    let ci_noise: Vec<f64> = (0..n).map(|_| rng.normal(0.0, 0.005)).collect();

    let phantom_table = TrajectoryTable {
        times_s: times_s.clone(),
        concentration_unit: "mM".to_string(),
        reference_name: None,
        reference_concentration: None,
        species: vec![
            SpeciesTrajectory {
                name: "A".to_string(),
                role: SpeciesRole::Reactant,
                proton_count: 1.0,
                raw_integrals: ca.clone(),
                concentrations: ca,
                std_errs: vec![0.005; n],
            },
            SpeciesTrajectory {
                name: "I_phantom".to_string(),
                role: SpeciesRole::Intermediate,
                proton_count: 1.0,
                raw_integrals: ci_noise.clone(),
                concentrations: ci_noise,
                std_errs: vec![0.005; n],
            },
            SpeciesTrajectory {
                name: "P".to_string(),
                role: SpeciesRole::Product,
                proton_count: 1.0,
                raw_integrals: cp.clone(),
                concentrations: cp,
                std_errs: vec![0.005; n],
            },
        ],
        mass_balance_pct: vec![100.0; n],
        warnings: Vec::new(),
    };

    let (best, rows) = select_best_kinetic_model(
        &phantom_table,
        &[
            KineticModelKind::ZeroOrder,
            KineticModelKind::FirstOrder,
            KineticModelKind::ReversibleFirstOrder,
            KineticModelKind::ConsecutiveFirstOrder,
        ],
        &KineticFitConfig::default(),
    )
    .expect("model selection with phantom intermediate");
    assert_eq!(best.model, KineticModelKind::FirstOrder);
    assert!((best.aicc - rows[0].aicc).abs() < 1e-12);

    // Fast unidentifiable k2 = 5.0 s^-1 with dt = 100 s.
    let k1_f = 0.004_f64;
    let k2_f = 5.0_f64;
    let t_fast: Vec<f64> = (0..20).map(|i| i as f64 * 100.0).collect();
    let ca_f: Vec<f64> = t_fast.iter().map(|&t| (-k1_f * t).exp()).collect();
    let ci_f: Vec<f64> = t_fast
        .iter()
        .map(|&t| (k1_f / (k2_f - k1_f)) * ((-k1_f * t).exp() - (-k2_f * t).exp()))
        .collect();
    let cp_f: Vec<f64> = (0..20).map(|i| 1.0 - ca_f[i] - ci_f[i]).collect();
    let fast_table = TrajectoryTable {
        times_s: t_fast,
        concentration_unit: "mM".to_string(),
        reference_name: None,
        reference_concentration: None,
        species: vec![
            SpeciesTrajectory {
                name: "A".to_string(),
                role: SpeciesRole::Reactant,
                proton_count: 1.0,
                raw_integrals: ca_f.clone(),
                concentrations: ca_f,
                std_errs: vec![0.0; 20],
            },
            SpeciesTrajectory {
                name: "I".to_string(),
                role: SpeciesRole::Intermediate,
                proton_count: 1.0,
                raw_integrals: ci_f.clone(),
                concentrations: ci_f,
                std_errs: vec![0.0; 20],
            },
            SpeciesTrajectory {
                name: "P".to_string(),
                role: SpeciesRole::Product,
                proton_count: 1.0,
                raw_integrals: cp_f.clone(),
                concentrations: cp_f,
                std_errs: vec![0.0; 20],
            },
        ],
        mass_balance_pct: vec![100.0; 20],
        warnings: Vec::new(),
    };
    let fast_fit = fit_kinetic_model(
        &fast_table,
        KineticModelKind::ConsecutiveFirstOrder,
        &KineticFitConfig::default(),
    )
    .expect("fast k2 fit");
    let k2_param = fast_fit
        .parameters
        .iter()
        .find(|p| p.name == "k2")
        .expect("k2 param");
    assert!(
        k2_param.unidentifiable,
        "expected k2 >> 1/dt to be flagged unidentifiable, got {k2_param:?}"
    );
    assert!(
        k2_param.std_err.is_finite()
            && k2_param.ci95_lo.is_finite()
            && k2_param.ci95_hi.is_finite()
    );
    eprintln!(
        "GATE2C_AICC_IDENT: winner={:?} w={:.4} fast_k2_unident={} bound_hit={}",
        best.model, rows[0].akaike_weight, k2_param.unidentifiable, k2_param.bound_hit
    );
}

/// Gate 4.5c (R1 N2): `VTNA` with strongly unequal catalyst loadings (`0.001` vs `0.1`).
#[test]
fn gate5c_vtna_unequal_loadings() {
    use nmr_core::reaction_monitor::VtnaRun;

    let loadings = [0.001_f64, 0.1_f64];
    let k_obs = 0.05_f64;
    let grid: Vec<f64> = (0..=40).map(|i| i as f64 * 0.125).collect();
    let runs: Vec<VtnaRun> = loadings
        .iter()
        .enumerate()
        .map(|(idx, &cat)| {
            let k_eff = k_obs * cat;
            let duration = 2.5 / k_eff;
            let times_s: Vec<f64> = (0..20).map(|i| i as f64 * duration / 19.0).collect();
            let prod: Vec<f64> = times_s.iter().map(|&t| 1.0 - (-k_eff * t).exp()).collect();
            VtnaRun {
                label: format!("cat_{idx}"),
                times_s,
                catalyst_conc: vec![cat; 20],
                product_or_substrate_conc: prod,
            }
        })
        .collect();
    let res = analyze_vtna(&runs, &grid).expect("vtna unequal loadings");
    assert!(
        (res.best_order - 1.0).abs() < 1e-9,
        "expected order 1.0, got {} (rmse={:.3e})",
        res.best_order,
        res.best_rmse
    );
    // Also verify noisy multi-loading VTNA produces a finite positive order uncertainty.
    let noisy_runs = synthesize_vtna_pair(1.0, 0.05, 515);
    let res_noisy = analyze_vtna(&noisy_runs, &grid).expect("vtna noisy order uncertainty");
    assert!((res_noisy.best_order - 1.0).abs() < 1e-9);
    assert!(
        res_noisy
            .order_uncertainty
            .is_some_and(|u| u.is_finite() && u > 0.0),
        "expected finite positive order_uncertainty on noisy VTNA, got {:?}",
        res_noisy.order_uncertainty
    );
    eprintln!(
        "GATE5C_VTNA_UNEQUAL: clean_best={:.3} clean_rmse={:.3e} noisy_best={:.3} noisy_unc={:?}",
        res.best_order, res.best_rmse, res_noisy.best_order, res_noisy.order_uncertainty
    );
}

/// Gate 4.2c (R2 I3 + N4): Stationary control selects `NoReaction` decisively over
/// `ConsecutiveFirstOrder` with zero bound-hit or unidentifiable parameters.
#[test]
fn gate2d_stationary_control_selects_no_reaction() {
    use nmr_core::reaction_monitor::{SpeciesTrajectory, TrajectoryTable};

    let n = 20usize;
    let dt = 60.0_f64;
    let mut rng = Rng::new(2026);
    let times_s: Vec<f64> = (0..n).map(|i| i as f64 * dt).collect();
    let const_species = |name: &str, role: SpeciesRole, mean: f64, rng: &mut Rng| {
        let vals: Vec<f64> = (0..n).map(|_| mean + rng.normal(0.0, 0.005)).collect();
        SpeciesTrajectory {
            name: name.to_string(),
            role,
            proton_count: 1.0,
            raw_integrals: vals.clone(),
            concentrations: vals,
            std_errs: vec![0.005; n],
        }
    };

    let table = TrajectoryTable {
        times_s,
        concentration_unit: "a.u.".to_string(),
        reference_name: None,
        reference_concentration: None,
        species: vec![
            const_species("A", SpeciesRole::Reactant, 1.0, &mut rng),
            const_species("B", SpeciesRole::Reactant, 0.9, &mut rng),
            const_species("I", SpeciesRole::Intermediate, 0.5, &mut rng),
            const_species("P", SpeciesRole::Product, 0.7, &mut rng),
        ],
        mass_balance_pct: vec![100.0; n],
        warnings: Vec::new(),
    };

    let (best, rows) = select_best_kinetic_model(
        &table,
        &[
            KineticModelKind::ZeroOrder,
            KineticModelKind::FirstOrder,
            KineticModelKind::ReversibleFirstOrder,
            KineticModelKind::ConsecutiveFirstOrder,
            KineticModelKind::SecondOrderHomodimer,
            KineticModelKind::SecondOrderHetero,
            KineticModelKind::SecondOrderConsecutiveAbip,
        ],
        &KineticFitConfig::default(),
    )
    .expect("stationary benchmark model selection");

    assert_eq!(best.model, KineticModelKind::NoReaction);
    assert_eq!(rows[0].model, KineticModelKind::NoReaction);
    let consec = rows
        .iter()
        .find(|r| r.model == KineticModelKind::ConsecutiveFirstOrder)
        .expect("consecutive row");
    let delta_aicc = consec.aicc - rows[0].aicc;
    let max_other_weight = rows
        .iter()
        .skip(1)
        .map(|r| r.akaike_weight)
        .fold(0.0_f64, f64::max);
    eprintln!(
        "GATE2D_NO_REACTION: winner={:?} w={:.4} max_other_w={:.4} delta_aicc_vs_consec={:.2}",
        best.model, rows[0].akaike_weight, max_other_weight, delta_aicc
    );
    assert!(
        rows[0].akaike_weight > 0.70,
        "expected dominant NoReaction weight, got rows: {:?}",
        rows
    );
    assert!(
        rows[0].akaike_weight > 5.0 * max_other_weight,
        "expected >5x evidence ratio over every alternative, got rows: {:?}",
        rows
    );
    assert!(best.parameters.iter().all(|p| !p.bound_hit
        && !p.unidentifiable
        && p.ci95_lo.is_finite()
        && p.ci95_hi.is_finite()));
    assert!(
        delta_aicc >= 4.0,
        "expected delta AICc >= 4.0, got {delta_aicc:.3}"
    );
}
