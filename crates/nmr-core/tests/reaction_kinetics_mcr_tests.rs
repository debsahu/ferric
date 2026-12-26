use std::f64::consts::{LN_2, PI};

use nmr_core::nmr1d::{Experiment1DKind, Spectrum1D};
use nmr_core::reaction_monitor::{
    analyze_vtna, deconvolve_shared_voigt_series, estimate_svd_rank, extract_roi_trajectories,
    fit_eyring_arrhenius, fit_kinetic_model, run_mcr_als, select_best_kinetic_model,
    DeconvPeakSpec, KineticFitConfig, KineticModelKind, McrAlsConfig, ReactionSeries, RoiSpec,
    SpeciesRole, SpeciesTrajectory, TempRatePoint, TimeAxisSource, TimePointSpectrum,
    TrajectoryTable, VtnaRun,
};
use nmr_core::spectrum::AxisPpm;

const R_GAS: f64 = 8.314_462_618;
const K_B: f64 = 1.380_649e-23;
const H_PLANCK: f64 = 6.626_070_15e-34;

/// Simple deterministic xorshift64 + Box-Muller Gaussian helper (no external deps).
struct DetRng(u64);

impl DetRng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_uniform01(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_uniform01().max(1e-12);
        let u2 = self.next_uniform01();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

fn pseudo_voigt(x: f64, x0: f64, fwhm: f64, eta: f64) -> f64 {
    let dx = x - x0;
    let gamma = 0.5 * fwhm;
    let lorentz = (gamma / PI) / (dx * dx + gamma * gamma);
    let sigma = fwhm / (2.0 * (2.0 * LN_2).sqrt());
    let gauss = (-0.5 * (dx / sigma) * (dx / sigma)).exp() / (sigma * (2.0 * PI).sqrt());
    eta * lorentz + (1.0 - eta) * gauss
}

fn make_spectrum(
    axis: &AxisPpm,
    peaks: &[(f64, f64, f64, f64)], // (center, fwhm, eta, area)
    noise_sigma: f64,
    rng: &mut DetRng,
    name: String,
) -> Spectrum1D {
    let mut y = vec![0.0; axis.size];
    for (i, slot) in y.iter_mut().enumerate() {
        let ppm = axis.index_to_ppm(i as f64);
        let mut val = 0.0;
        for &(c, fwhm, eta, area) in peaks {
            val += area * pseudo_voigt(ppm, c, fwhm, eta);
        }
        if noise_sigma > 0.0 {
            val += noise_sigma * rng.next_normal();
        }
        *slot = val;
    }
    Spectrum1D::new(name, Experiment1DKind::Proton1D, axis.clone(), y, None)
}

fn make_series(label: &str, times: &[f64], spectra: Vec<Spectrum1D>) -> ReactionSeries {
    let points = times
        .iter()
        .zip(spectra)
        .enumerate()
        .map(|(i, (&t, spec))| TimePointSpectrum {
            index: i,
            time_s: t,
            time_source: TimeAxisSource::Explicit,
            temperature_k: Some(298.15),
            receiver_gain: Some(1.0),
            nc_proc: Some(0),
            applied_shift_ppm: 0.0,
            normalization_scale: 1.0,
            spectrum: spec,
        })
        .collect();
    ReactionSeries {
        label: label.to_string(),
        points,
        ref_target_ppm: None,
        warnings: Vec::new(),
    }
}

fn make_table(times: &[f64], specs: Vec<(&str, SpeciesRole, Vec<f64>)>) -> TrajectoryTable {
    let species = specs
        .into_iter()
        .map(|(name, role, concs)| SpeciesTrajectory {
            name: name.to_string(),
            role,
            proton_count: 1.0,
            raw_integrals: concs.clone(),
            concentrations: concs,
            std_errs: vec![0.0; times.len()],
        })
        .collect();
    TrajectoryTable {
        times_s: times.to_vec(),
        concentration_unit: "mM".to_string(),
        reference_name: None,
        reference_concentration: None,
        species,
        mass_balance_pct: Vec::new(),
        warnings: Vec::new(),
    }
}

fn param_val(res: &nmr_core::reaction_monitor::KineticFitResult, name: &str) -> f64 {
    res.parameters
        .iter()
        .find(|p| p.name == name)
        .map(|p| p.value)
        .unwrap_or_else(|| panic!("missing parameter '{name}'"))
}

fn assert_rel_err(actual: f64, expected: f64, max_rel: f64, label: &str) {
    let rel = (actual - expected).abs() / expected.abs().max(1e-12);
    assert!(
        rel <= max_rel,
        "{label}: actual={actual:.6e}, expected={expected:.6e}, rel_err={:.4}% (limit {:.4}%)",
        rel * 100.0,
        max_rel * 100.0
    );
}

#[test]
fn kinetic_fit_recovers_all_six_models_accurately() {
    let cfg = KineticFitConfig::default();

    // 1. Zero-order: A -> P
    {
        let k = 0.012;
        let a0 = 10.0;
        let times: Vec<f64> = (0..25).map(|i| i as f64 * 25.0).collect();
        let a: Vec<f64> = times.iter().map(|&t| (a0 - k * t).max(0.0)).collect();
        let p: Vec<f64> = a.iter().map(|&av| a0 - av).collect();
        let table = make_table(
            &times,
            vec![
                ("A", SpeciesRole::Reactant, a),
                ("P", SpeciesRole::Product, p),
            ],
        );
        let fit = fit_kinetic_model(&table, KineticModelKind::ZeroOrder, &cfg).expect("zero-order");
        assert!(fit.converged);
        assert_rel_err(param_val(&fit, "k"), k, 0.005, "ZeroOrder k");
        assert_rel_err(param_val(&fit, "A0"), a0, 0.005, "ZeroOrder A0");
        assert!(fit.r_squared > 0.9999);
    }

    // 2. First-order: A -> P
    {
        let k = 0.0035;
        let a0 = 25.0;
        let times: Vec<f64> = (0..25).map(|i| i as f64 * 40.0).collect();
        let a: Vec<f64> = times.iter().map(|&t| a0 * (-k * t).exp()).collect();
        let p: Vec<f64> = a.iter().map(|&av| a0 - av).collect();
        let table = make_table(
            &times,
            vec![
                ("A", SpeciesRole::Reactant, a),
                ("P", SpeciesRole::Product, p),
            ],
        );
        let fit =
            fit_kinetic_model(&table, KineticModelKind::FirstOrder, &cfg).expect("first-order");
        assert!(fit.converged);
        assert_rel_err(param_val(&fit, "k"), k, 0.005, "FirstOrder k");
        assert_rel_err(param_val(&fit, "A0"), a0, 0.005, "FirstOrder A0");
    }

    // 3. Reversible first-order: A <=> P
    {
        let kf = 0.0042;
        let kr = 0.0018;
        let a0 = 15.0;
        let s = kf + kr;
        let times: Vec<f64> = (0..30).map(|i| i as f64 * 35.0).collect();
        let a: Vec<f64> = times
            .iter()
            .map(|&t| a0 * (kr + kf * (-s * t).exp()) / s)
            .collect();
        let p: Vec<f64> = a.iter().map(|&av| a0 - av).collect();
        let table = make_table(
            &times,
            vec![
                ("A", SpeciesRole::Reactant, a),
                ("P", SpeciesRole::Product, p),
            ],
        );
        let fit = fit_kinetic_model(&table, KineticModelKind::ReversibleFirstOrder, &cfg)
            .expect("reversible");
        assert!(fit.converged);
        assert_rel_err(param_val(&fit, "kf"), kf, 0.005, "Reversible kf");
        assert_rel_err(param_val(&fit, "kr"), kr, 0.005, "Reversible kr");
        assert_rel_err(param_val(&fit, "A0"), a0, 0.005, "Reversible A0");
    }

    // 4a. Consecutive first-order: A -> B -> C (k1 != k2)
    {
        let k1 = 0.0050;
        let k2 = 0.0018;
        let a0 = 20.0;
        let times: Vec<f64> = (0..30).map(|i| i as f64 * 60.0).collect();
        let a: Vec<f64> = times.iter().map(|&t| a0 * (-k1 * t).exp()).collect();
        let b: Vec<f64> = times
            .iter()
            .map(|&t| a0 * (k1 / (k2 - k1)) * ((-k1 * t).exp() - (-k2 * t).exp()))
            .collect();
        let c: Vec<f64> = times
            .iter()
            .enumerate()
            .map(|(i, _)| a0 - a[i] - b[i])
            .collect();
        let table = make_table(
            &times,
            vec![
                ("A", SpeciesRole::Reactant, a),
                ("B", SpeciesRole::Intermediate, b),
                ("C", SpeciesRole::Product, c),
            ],
        );
        let fit = fit_kinetic_model(&table, KineticModelKind::ConsecutiveFirstOrder, &cfg)
            .expect("consecutive");
        assert!(fit.converged);
        assert_rel_err(param_val(&fit, "k1"), k1, 0.005, "Consecutive k1");
        assert_rel_err(param_val(&fit, "k2"), k2, 0.005, "Consecutive k2");
        assert_rel_err(param_val(&fit, "A0"), a0, 0.005, "Consecutive A0");
        assert!(fit.mass_balance_max_err_pct < 1e-6);
    }

    // 4b. Consecutive first-order degenerate limit: k1 == k2
    {
        let k = 0.0030;
        let a0 = 12.0;
        let times: Vec<f64> = (0..30).map(|i| i as f64 * 50.0).collect();
        let a: Vec<f64> = times.iter().map(|&t| a0 * (-k * t).exp()).collect();
        let b: Vec<f64> = times.iter().map(|&t| a0 * k * t * (-k * t).exp()).collect();
        let c: Vec<f64> = times
            .iter()
            .enumerate()
            .map(|(i, _)| a0 - a[i] - b[i])
            .collect();
        let table = make_table(
            &times,
            vec![
                ("A", SpeciesRole::Reactant, a),
                ("B", SpeciesRole::Intermediate, b),
                ("C", SpeciesRole::Product, c),
            ],
        );
        let fit = fit_kinetic_model(&table, KineticModelKind::ConsecutiveFirstOrder, &cfg)
            .expect("consecutive k1==k2");
        assert!(fit.converged);
        assert_rel_err(param_val(&fit, "k1"), k, 0.005, "Consecutive k1==k2 (k1)");
        assert_rel_err(param_val(&fit, "k2"), k, 0.005, "Consecutive k1==k2 (k2)");
        assert_rel_err(param_val(&fit, "A0"), a0, 0.005, "Consecutive k1==k2 (A0)");
    }

    // 5. Second-order homodimer: 2A -> P, d[A]/dt = -2k[A]^2
    {
        let k = 0.00025;
        let a0 = 20.0;
        let times: Vec<f64> = (0..30).map(|i| i as f64 * 30.0).collect();
        let a: Vec<f64> = times
            .iter()
            .map(|&t| a0 / (1.0 + 2.0 * k * a0 * t))
            .collect();
        let p: Vec<f64> = a.iter().map(|&av| 0.5 * (a0 - av)).collect();
        let table = make_table(
            &times,
            vec![
                ("A", SpeciesRole::Reactant, a),
                ("P", SpeciesRole::Product, p),
            ],
        );
        let fit = fit_kinetic_model(&table, KineticModelKind::SecondOrderHomodimer, &cfg)
            .expect("homodimer");
        assert!(fit.converged);
        assert_rel_err(param_val(&fit, "k"), k, 0.005, "Homodimer k");
        assert_rel_err(param_val(&fit, "A0"), a0, 0.005, "Homodimer A0");
        assert!(fit.mass_balance_max_err_pct < 1e-6);
    }

    // 6a. Second-order hetero: A + B -> P (detected second reactant)
    {
        let k = 0.0003;
        let a0 = 10.0;
        let b0 = 16.0;
        let d = b0 - a0;
        let times: Vec<f64> = (0..30).map(|i| i as f64 * 25.0).collect();
        let a: Vec<f64> = times
            .iter()
            .map(|&t| {
                let e = (-d * k * t).exp();
                a0 * d * e / (b0 - a0 * e)
            })
            .collect();
        let b: Vec<f64> = a.iter().map(|&av| b0 - (a0 - av)).collect();
        let p: Vec<f64> = a.iter().map(|&av| a0 - av).collect();
        let table = make_table(
            &times,
            vec![
                ("A", SpeciesRole::Reactant, a.clone()),
                ("B", SpeciesRole::Reactant, b),
                ("P", SpeciesRole::Product, p.clone()),
            ],
        );
        let fit = fit_kinetic_model(&table, KineticModelKind::SecondOrderHetero, &cfg)
            .expect("hetero detected B");
        assert!(fit.converged);
        assert_rel_err(param_val(&fit, "k"), k, 0.005, "Hetero k");
        assert_rel_err(param_val(&fit, "A0"), a0, 0.005, "Hetero A0");
        assert_rel_err(param_val(&fit, "B0"), b0, 0.005, "Hetero B0");

        // 6b. Second-order hetero with fixed config.initial_b0
        let fixed_cfg = KineticFitConfig {
            initial_b0: Some(b0),
            ..Default::default()
        };
        let table_single = make_table(
            &times,
            vec![
                ("A", SpeciesRole::Reactant, a),
                ("P", SpeciesRole::Product, p),
            ],
        );
        let fit_fixed = fit_kinetic_model(
            &table_single,
            KineticModelKind::SecondOrderHetero,
            &fixed_cfg,
        )
        .expect("hetero fixed B0");
        assert!(fit_fixed.converged);
        assert_rel_err(param_val(&fit_fixed, "k"), k, 0.005, "Hetero fixed k");
        assert_rel_err(param_val(&fit_fixed, "A0"), a0, 0.005, "Hetero fixed A0");
        assert_eq!(fit_fixed.parameters.len(), 3); // k, A0, P0 (since P is observed)
    }
}

#[test]
fn select_best_model_picks_consecutive_with_high_akaike_weight() {
    let k1 = 0.0045;
    let k2 = 0.0016;
    let a0 = 10.0;
    let mut rng = DetRng(0xCAFE_BABE_1234);
    let times: Vec<f64> = (0..30).map(|i| i as f64 * 50.0).collect();
    let a: Vec<f64> = times
        .iter()
        .map(|&t| a0 * (-k1 * t).exp() + 0.02 * rng.next_normal())
        .collect();
    let b: Vec<f64> = times
        .iter()
        .map(|&t| {
            a0 * (k1 / (k2 - k1)) * ((-k1 * t).exp() - (-k2 * t).exp()) + 0.02 * rng.next_normal()
        })
        .collect();
    let c: Vec<f64> = times
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            let a_t = a0 * (-k1 * t).exp();
            let b_t = a0 * (k1 / (k2 - k1)) * ((-k1 * t).exp() - (-k2 * t).exp());
            let _ = i;
            a0 - a_t - b_t + 0.02 * rng.next_normal()
        })
        .collect();
    let table = make_table(
        &times,
        vec![
            ("A", SpeciesRole::Reactant, a),
            ("B", SpeciesRole::Intermediate, b),
            ("C", SpeciesRole::Product, c),
        ],
    );

    let candidates = [
        KineticModelKind::ZeroOrder,
        KineticModelKind::FirstOrder,
        KineticModelKind::ReversibleFirstOrder,
        KineticModelKind::ConsecutiveFirstOrder,
        KineticModelKind::SecondOrderHomodimer,
        KineticModelKind::SecondOrderHetero, // should be skipped cleanly (no 2nd reactant / B0)
    ];
    let (best, rows) = select_best_kinetic_model(&table, &candidates, &KineticFitConfig::default())
        .expect("model selection");
    assert_eq!(best.model, KineticModelKind::ConsecutiveFirstOrder);
    assert_eq!(rows[0].model, KineticModelKind::ConsecutiveFirstOrder);
    assert!(
        rows[0].akaike_weight > 0.99,
        "expected Akaike weight > 0.99, got {}",
        rows[0].akaike_weight
    );
    assert!(best
        .warnings
        .iter()
        .any(|w| w.contains("SecondOrderHetero")));
    let w_sum: f64 = rows.iter().map(|r| r.akaike_weight).sum();
    assert!((w_sum - 1.0).abs() < 1e-9);
}

#[test]
fn roi_trajectories_qnmr_normalization_and_mass_balance() {
    let axis = AxisPpm::from_bounds("1H", 2048, 10.0, 0.0, 400.0);
    let mut rng = DetRng(7);
    let times: Vec<f64> = (0..10).map(|i| i as f64 * 120.0).collect();
    let k = 0.002;
    let c0 = 10.0;
    let c_std = 5.0;
    let n_std = 9.0;
    let n_a = 2.0;
    let n_p = 3.0;

    let mut spectra = Vec::new();
    for (i, &t) in times.iter().enumerate() {
        let ca = c0 * (-k * t).exp();
        let cp = c0 - ca;
        // Scale raw intensity arbitrarily across acquisitions to verify qNMR internal-std division.
        let gain_drift = 1.0 + 0.15 * (i as f64 / 9.0);
        let peaks = [
            (7.5, 0.015, 0.8, gain_drift * ca * n_a),
            (3.2, 0.015, 0.8, gain_drift * cp * n_p),
            (0.8, 0.015, 0.8, gain_drift * c_std * n_std),
        ];
        spectra.push(make_spectrum(
            &axis,
            &peaks,
            0.05,
            &mut rng,
            format!("t{i}"),
        ));
    }
    let series = make_series("qnmr", &times, spectra);
    let rois = vec![
        RoiSpec {
            name: "A".to_string(),
            role: SpeciesRole::Reactant,
            lo_ppm: 7.2,
            hi_ppm: 7.8,
            proton_count: n_a,
        },
        RoiSpec {
            name: "P".to_string(),
            role: SpeciesRole::Product,
            lo_ppm: 2.9,
            hi_ppm: 3.5,
            proton_count: n_p,
        },
        RoiSpec {
            name: "STD".to_string(),
            role: SpeciesRole::InternalStandard,
            lo_ppm: 0.5,
            hi_ppm: 1.1,
            proton_count: n_std,
        },
    ];
    let table = extract_roi_trajectories(&series, &rois, Some("STD"), Some(c_std), "mM")
        .expect("roi extract");
    assert_eq!(table.reference_concentration, Some(c_std));
    for (t, &time) in times.iter().enumerate() {
        let expected_a = c0 * (-k * time).exp();
        let expected_p = c0 - expected_a;
        assert!(
            (table.species[0].concentrations[t] - expected_a).abs() < 0.05 * c0,
            "ROI A t={t}: actual={}, expected={expected_a}",
            table.species[0].concentrations[t]
        );
        assert!(
            (table.species[1].concentrations[t] - expected_p).abs() < 0.05 * c0,
            "ROI P t={t}: actual={}, expected={expected_p}",
            table.species[1].concentrations[t]
        );
        if expected_a > 1.0 {
            assert_rel_err(
                table.species[0].concentrations[t],
                expected_a,
                0.03,
                "ROI A",
            );
        }
        if expected_p > 1.0 {
            assert_rel_err(
                table.species[1].concentrations[t],
                expected_p,
                0.03,
                "ROI P",
            );
        }
        assert_rel_err(table.species[2].concentrations[t], c_std, 1e-9, "ROI STD");
        assert!((table.mass_balance_pct[t] - 100.0).abs() < 2.0);
    }
}

#[test]
fn shared_voigt_deconvolution_separates_strongly_overlapped_peaks() {
    let axis = AxisPpm::from_bounds("1H", 2048, 6.0, 2.0, 500.0);
    let mut rng = DetRng(99);
    let fwhm = 0.030;
    let eta = 0.65;
    // Strongly overlapped: Δppm == FWHM!
    let c_a = 4.000;
    let c_b = 4.030;
    let c_std = 2.500;
    let times: Vec<f64> = (0..12).map(|i| i as f64 * 100.0).collect();
    let k = 0.0018;
    let a0 = 8.0;
    let std_conc = 4.0;

    let mut spectra = Vec::new();
    for (i, &t) in times.iter().enumerate() {
        let ca = a0 * (-k * t).exp();
        let cb = a0 - ca;
        let peaks = [
            (c_a, fwhm, eta, ca),
            (c_b, fwhm, eta, cb),
            (c_std, fwhm, eta, std_conc),
        ];
        spectra.push(make_spectrum(
            &axis,
            &peaks,
            0.01,
            &mut rng,
            format!("d{i}"),
        ));
    }
    let series = make_series("overlap", &times, spectra);
    let specs = vec![
        DeconvPeakSpec {
            name: "A".to_string(),
            role: SpeciesRole::Reactant,
            center_ppm: c_a,
            fwhm_ppm: fwhm,
            eta,
            proton_count: 1.0,
        },
        DeconvPeakSpec {
            name: "P".to_string(),
            role: SpeciesRole::Product,
            center_ppm: c_b,
            fwhm_ppm: fwhm,
            eta,
            proton_count: 1.0,
        },
        DeconvPeakSpec {
            name: "STD".to_string(),
            role: SpeciesRole::InternalStandard,
            center_ppm: c_std,
            fwhm_ppm: fwhm,
            eta,
            proton_count: 1.0,
        },
    ];
    let table = deconvolve_shared_voigt_series(&series, &specs, Some("STD"), Some(std_conc), "mM")
        .expect("deconv");
    for (i, &t) in times.iter().enumerate() {
        let expected_a = a0 * (-k * t).exp();
        let expected_p = a0 - expected_a;
        assert!(
            (table.species[0].concentrations[i] - expected_a).abs() < 0.05,
            "t={t}: deconv A={} vs expected={expected_a}",
            table.species[0].concentrations[i]
        );
        assert!(
            (table.species[1].concentrations[i] - expected_p).abs() < 0.05,
            "t={t}: deconv P={} vs expected={expected_p}",
            table.species[1].concentrations[i]
        );
        assert!((table.mass_balance_pct[i] - 100.0).abs() < 1.0);
    }
}

#[test]
fn svd_rank_and_mcr_als_recover_three_species_profiles() {
    let axis = AxisPpm::from_bounds("1H", 1024, 9.0, 1.0, 400.0);
    let mut rng = DetRng(31415);
    let times: Vec<f64> = (0..24).map(|i| i as f64 * 50.0).collect();
    let k1 = 0.0045;
    let k2 = 0.0018;
    let a0 = 1.0;
    let mut matrix_clean = Vec::with_capacity(times.len());
    let mut matrix_noisy = Vec::with_capacity(times.len());
    let mut spectra = Vec::with_capacity(times.len());
    let mut true_c = vec![vec![0.0; 3]; times.len()];

    for (i, &t) in times.iter().enumerate() {
        let ca = a0 * (-k1 * t).exp();
        let ci = a0 * (k1 / (k2 - k1)) * ((-k1 * t).exp() - (-k2 * t).exp());
        let cp = a0 - ca - ci;
        true_c[i] = vec![ca, ci, cp];
        let peaks = [
            (7.2, 0.04, 0.7, ca),
            (5.1, 0.04, 0.7, ci),
            (2.8, 0.04, 0.7, cp),
        ];
        let clean = make_spectrum(&axis, &peaks, 0.0, &mut rng, format!("c{i}"));
        let noisy = make_spectrum(&axis, &peaks, 0.01, &mut rng, format!("n{i}"));
        matrix_clean.push(clean.real);
        matrix_noisy.push(noisy.real.clone());
        spectra.push(noisy);
    }

    let est_clean = estimate_svd_rank(&matrix_clean).expect("svd clean");
    assert_eq!(est_clean.suggested_rank, 3);
    assert!(est_clean.cumulative_variance_ratio[2] > 0.999999);

    let est_noisy = estimate_svd_rank(&matrix_noisy).expect("svd noisy");
    assert_eq!(est_noisy.suggested_rank, 3);

    let series = make_series("aip", &times, spectra);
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
    .expect("mcr-als");

    assert_eq!(mcr.rank, 3);
    assert!(mcr.converged);
    assert!(mcr.lof_pct <= 5.0, "LOF too high: {:.3}%", mcr.lof_pct);
    assert!(mcr.r_squared >= 0.98, "R2 too low: {:.5}", mcr.r_squared);

    // Verify closure sum and non-negativity.
    for row in &mcr.concentration_profiles {
        let sum: f64 = row.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(row.iter().all(|&v| v >= 0.0));
    }

    // Verify correlation between resolved profiles and true [A], [I], [P].
    for k in 0..3 {
        let pred: Vec<f64> = mcr.concentration_profiles.iter().map(|r| r[k]).collect();
        let truth: Vec<f64> = true_c.iter().map(|r| r[k]).collect();
        let corr = pearson_corr(&pred, &truth);
        assert!(corr > 0.99, "species {k} profile correlation = {corr:.4}");
    }

    // Also test OLS mode (non_negative = false, no closure) executes cleanly.
    let mcr_ols = run_mcr_als(
        &series,
        None,
        &McrAlsConfig {
            rank: 3,
            max_iter: 50,
            tol_lof_pct: 1e-4,
            non_negative_conc: false,
            non_negative_spec: false,
            unimodal_conc: false,
            closure_total: None,
        },
    )
    .expect("mcr ols");
    assert!(mcr_ols.r_squared >= 0.98);
}

fn pearson_corr(a: &[f64], b: &[f64]) -> f64 {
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
    num / (da * db).sqrt().max(1e-30)
}

#[test]
fn vtna_recovers_half_first_and_second_catalyst_orders() {
    let order_grid: Vec<f64> = (0..=12).map(|i| i as f64 * 0.25).collect();
    for &true_order in &[0.5_f64, 1.0, 2.0] {
        let k_obs = 0.025_f64;
        let s0 = 1.0_f64;
        let make_run = |label: &str, cat: f64| {
            let k_eff = k_obs * cat.powf(true_order);
            let t_end = 3.0 / k_eff;
            let times: Vec<f64> = (0..40).map(|i| t_end * (i as f64) / 39.0).collect();
            let prod: Vec<f64> = times
                .iter()
                .map(|&t| s0 * (1.0 - (-k_eff * t).exp()))
                .collect();
            VtnaRun {
                label: label.to_string(),
                times_s: times,
                catalyst_conc: vec![cat; 40],
                product_or_substrate_conc: prod,
            }
        };
        let runs = vec![make_run("low", 0.05), make_run("high", 0.15)];
        let res = analyze_vtna(&runs, &order_grid).expect("vtna");
        assert!(
            (res.best_order - true_order).abs() < 1e-9,
            "VTNA expected order {true_order}, got {}",
            res.best_order
        );
        assert!(res.best_r2 > 0.999);
    }
}

#[test]
fn eyring_arrhenius_recovery_clean_and_noisy() {
    let dh_true = 65.4; // kJ/mol
    let ds_true = -42.5; // J/(mol*K)
    let dg_298_true = dh_true - 298.15 * ds_true / 1000.0;
    let temps = [278.15, 288.15, 298.15, 308.15, 318.15, 328.15];

    // Noise-free (< 1% error, actually exact to machine precision)
    let pts_clean: Vec<TempRatePoint> = temps
        .iter()
        .map(|&t| {
            let ln_k =
                (K_B * t / H_PLANCK).ln() + ds_true / R_GAS - (dh_true * 1000.0) / (R_GAS * t);
            TempRatePoint {
                temperature_k: t,
                rate_constant: ln_k.exp(),
            }
        })
        .collect();
    let (ey, ar) = fit_eyring_arrhenius(&pts_clean).expect("eyring clean");
    assert_rel_err(ey.dh_kj_per_mol.value, dh_true, 1e-6, "dH clean");
    assert_rel_err(ey.ds_j_per_mol_k.value, ds_true, 1e-6, "dS clean");
    assert_rel_err(ey.dg_298_kj_per_mol, dg_298_true, 1e-6, "dG298 clean");
    assert!(ey.r_squared > 0.999999);
    assert!(ar.r_squared > 0.9999);

    // Arrhenius-generated check (exact Ea)
    let ea_true = 72.0; // kJ/mol
    let ln_a_true = 24.5;
    let pts_arrh: Vec<TempRatePoint> = temps
        .iter()
        .map(|&t| TempRatePoint {
            temperature_k: t,
            rate_constant: (ln_a_true - (ea_true * 1000.0) / (R_GAS * t)).exp(),
        })
        .collect();
    let (_ey2, ar2) = fit_eyring_arrhenius(&pts_arrh).expect("arrh clean");
    assert_rel_err(ar2.ea_kj_per_mol.value, ea_true, 1e-6, "Ea clean");
    assert_rel_err(ar2.ln_a.value, ln_a_true, 1e-6, "lnA clean");

    // Mildly noisy (0.5% relative jitter on ln(k) -> < 2% error on dH/Ea)
    let mut rng = DetRng(2026);
    let pts_noisy: Vec<TempRatePoint> = temps
        .iter()
        .map(|&t| {
            let ln_k = (K_B * t / H_PLANCK).ln() + ds_true / R_GAS
                - (dh_true * 1000.0) / (R_GAS * t)
                + 0.015 * rng.next_normal();
            TempRatePoint {
                temperature_k: t,
                rate_constant: ln_k.exp(),
            }
        })
        .collect();
    let (ey_n, ar_n) = fit_eyring_arrhenius(&pts_noisy).expect("eyring noisy");
    assert_rel_err(ey_n.dh_kj_per_mol.value, dh_true, 0.02, "dH noisy");
    assert_rel_err(ey_n.dg_298_kj_per_mol, dg_298_true, 0.02, "dG298 noisy");
    assert!(ey_n.dh_kj_per_mol.ci95_lo < ey_n.dh_kj_per_mol.ci95_hi);
    assert!(ar_n.ea_kj_per_mol.ci95_lo < ar_n.ea_kj_per_mol.ci95_hi);
}

#[test]
fn adversarial_inputs_return_explicit_errors() {
    // SVD rank errors
    assert!(estimate_svd_rank(&[]).is_err());
    assert!(estimate_svd_rank(&[vec![1.0, 2.0], vec![3.0]]).is_err());
    assert!(estimate_svd_rank(&[vec![f64::NAN, 1.0], vec![0.0, 1.0]]).is_err());

    // MCR-ALS errors: empty series, rank > dims
    let empty_series = make_series("empty", &[], vec![]);
    assert!(run_mcr_als(&empty_series, None, &McrAlsConfig::default()).is_err());
    let axis = AxisPpm::from_bounds("1H", 32, 10.0, 0.0, 400.0);
    let mut rng = DetRng(1);
    let s1 = make_spectrum(
        &axis,
        &[(5.0, 0.2, 0.5, 1.0)],
        0.0,
        &mut rng,
        "s0".to_string(),
    );
    let s2 = make_spectrum(
        &axis,
        &[(5.0, 0.2, 0.5, 0.5)],
        0.0,
        &mut rng,
        "s1".to_string(),
    );
    let short_series = make_series("short", &[0.0, 10.0], vec![s1, s2]);
    assert!(run_mcr_als(
        &short_series,
        None,
        &McrAlsConfig {
            rank: 3, // exceeds 2 timepoints
            ..Default::default()
        }
    )
    .is_err());
    assert!(run_mcr_als(
        &short_series,
        None,
        &McrAlsConfig {
            rank: 0,
            ..Default::default()
        }
    )
    .is_err());
    assert!(run_mcr_als(
        &short_series,
        Some((12.0, 15.0)),
        &McrAlsConfig {
            rank: 1,
            ..Default::default()
        }
    )
    .is_err());

    // ROI / deconvolution errors
    assert!(extract_roi_trajectories(&empty_series, &[], None, None, "mM").is_err());
    assert!(deconvolve_shared_voigt_series(&empty_series, &[], None, None, "mM").is_err());
    assert!(extract_roi_trajectories(
        &short_series,
        &[RoiSpec {
            name: "bad".to_string(),
            role: SpeciesRole::Reactant,
            lo_ppm: 5.0,
            hi_ppm: 5.0,
            proton_count: 1.0,
        }],
        None,
        None,
        "mM"
    )
    .is_err());

    // Kinetic fit errors: non-monotonic times, NaN, <3 pts, hetero missing B0
    let bad_table = make_table(
        &[0.0, 10.0, 5.0],
        vec![("A", SpeciesRole::Reactant, vec![1.0, 0.5, 0.2])],
    );
    assert!(fit_kinetic_model(
        &bad_table,
        KineticModelKind::FirstOrder,
        &KineticFitConfig::default()
    )
    .is_err());
    let nan_table = make_table(
        &[0.0, 10.0, 20.0],
        vec![("A", SpeciesRole::Reactant, vec![1.0, f64::NAN, 0.2])],
    );
    assert!(fit_kinetic_model(
        &nan_table,
        KineticModelKind::FirstOrder,
        &KineticFitConfig::default()
    )
    .is_err());
    let two_pt_table = make_table(
        &[0.0, 10.0],
        vec![("A", SpeciesRole::Reactant, vec![1.0, 0.5])],
    );
    assert!(fit_kinetic_model(
        &two_pt_table,
        KineticModelKind::FirstOrder,
        &KineticFitConfig::default()
    )
    .is_err());
    let ok_single = make_table(
        &[0.0, 10.0, 20.0],
        vec![("A", SpeciesRole::Reactant, vec![1.0, 0.5, 0.25])],
    );
    assert!(fit_kinetic_model(
        &ok_single,
        KineticModelKind::SecondOrderHetero,
        &KineticFitConfig::default()
    )
    .is_err());
    assert!(select_best_kinetic_model(&ok_single, &[], &KineticFitConfig::default()).is_err());

    // VTNA errors
    let bad_run = VtnaRun {
        label: "neg".to_string(),
        times_s: vec![0.0, 1.0],
        catalyst_conc: vec![-0.1, 0.1],
        product_or_substrate_conc: vec![0.0, 0.5],
    };
    assert!(analyze_vtna(&[bad_run.clone(), bad_run], &[1.0]).is_err());
    let ok_run = VtnaRun {
        label: "ok".to_string(),
        times_s: vec![0.0, 1.0],
        catalyst_conc: vec![0.1, 0.1],
        product_or_substrate_conc: vec![0.0, 0.5],
    };
    assert!(analyze_vtna(&[ok_run], &[1.0]).is_err());

    // Eyring / Arrhenius errors
    assert!(fit_eyring_arrhenius(&[
        TempRatePoint {
            temperature_k: 298.15,
            rate_constant: 1.0,
        },
        TempRatePoint {
            temperature_k: 308.15,
            rate_constant: 2.0,
        },
    ])
    .is_err());
    assert!(fit_eyring_arrhenius(&[
        TempRatePoint {
            temperature_k: 0.0,
            rate_constant: 1.0,
        },
        TempRatePoint {
            temperature_k: 298.15,
            rate_constant: 1.0,
        },
        TempRatePoint {
            temperature_k: 308.15,
            rate_constant: 2.0,
        },
    ])
    .is_err());
    assert!(fit_eyring_arrhenius(&[
        TempRatePoint {
            temperature_k: 288.15,
            rate_constant: -1.0,
        },
        TempRatePoint {
            temperature_k: 298.15,
            rate_constant: 1.0,
        },
        TempRatePoint {
            temperature_k: 308.15,
            rate_constant: 2.0,
        },
    ])
    .is_err());
    assert!(fit_eyring_arrhenius(&[
        TempRatePoint {
            temperature_k: 288.15,
            rate_constant: f64::INFINITY,
        },
        TempRatePoint {
            temperature_k: 298.15,
            rate_constant: 1.0,
        },
        TempRatePoint {
            temperature_k: 308.15,
            rate_constant: 2.0,
        },
    ])
    .is_err());
}

// ============================================================================
// Phase 33 R2 Regression Tests (B1, B2, B5, N1, N2, N4)
// ============================================================================

#[test]
fn b1_dead_time_offset_recovery_and_lack_of_fit_warning() {
    let cfg = KineticFitConfig::default();
    let dead_time = 300.0_f64;

    // 1. Consecutive A -> I -> P with 300 s dead time (24 pts, 75 s spacing).
    {
        let k1 = 0.004_f64;
        let k2 = 0.0016_f64;
        let a0_true = 1.0_f64;
        let times: Vec<f64> = (0..24).map(|i| dead_time + (i as f64) * 75.0).collect();
        let a: Vec<f64> = times.iter().map(|&t| a0_true * (-k1 * t).exp()).collect();
        let inter: Vec<f64> = times
            .iter()
            .map(|&t| a0_true * (k1 / (k2 - k1)) * ((-k1 * t).exp() - (-k2 * t).exp()))
            .collect();
        let p: Vec<f64> = times
            .iter()
            .enumerate()
            .map(|(i, _)| a0_true - a[i] - inter[i])
            .collect();
        let table = make_table(
            &times,
            vec![
                ("A", SpeciesRole::Reactant, a),
                ("I", SpeciesRole::Intermediate, inter),
                ("P", SpeciesRole::Product, p),
            ],
        );
        let fit = fit_kinetic_model(&table, KineticModelKind::ConsecutiveFirstOrder, &cfg)
            .expect("dead-time consecutive fit");
        assert!(fit.converged);
        assert_rel_err(param_val(&fit, "k1"), k1, 0.001, "B1 dead-time k1");
        assert_rel_err(param_val(&fit, "k2"), k2, 0.001, "B1 dead-time k2");
        assert!(
            fit.r_squared > 0.999999,
            "expected near-exact R², got {}",
            fit.r_squared
        );
    }

    // 2. FirstOrder A -> P with 300 s dead time recovers k within < 0.1%.
    {
        let k = 0.003_f64;
        let a0_true = 2.0_f64;
        let times: Vec<f64> = (0..24).map(|i| dead_time + (i as f64) * 75.0).collect();
        let a: Vec<f64> = times.iter().map(|&t| a0_true * (-k * t).exp()).collect();
        let p: Vec<f64> = a.iter().map(|&av| a0_true - av).collect();
        let table = make_table(
            &times,
            vec![
                ("A", SpeciesRole::Reactant, a),
                ("P", SpeciesRole::Product, p),
            ],
        );
        let fit = fit_kinetic_model(&table, KineticModelKind::FirstOrder, &cfg)
            .expect("dead-time first-order fit");
        assert!(fit.converged);
        assert_rel_err(param_val(&fit, "k"), k, 0.001, "B1 FirstOrder dead-time k");
        assert_rel_err(
            param_val(&fit, "P0"),
            a0_true * (1.0 - (-k * dead_time).exp()),
            0.001,
            "B1 FirstOrder dead-time P0",
        );
    }

    // 3. Deliberate mis-specified model emits lack-of-fit warning (R² < 0.95 or rho1 > 0.55).
    {
        let k = 0.004_f64;
        let a0 = 1.0_f64;
        let times: Vec<f64> = (0..25).map(|i| (i as f64) * 60.0).collect();
        let a: Vec<f64> = times.iter().map(|&t| a0 * (-k * t).exp()).collect();
        let p: Vec<f64> = a.iter().map(|&av| a0 - av).collect();
        let table = make_table(
            &times,
            vec![
                ("A", SpeciesRole::Reactant, a),
                ("P", SpeciesRole::Product, p),
            ],
        );
        let bad_fit =
            fit_kinetic_model(&table, KineticModelKind::ZeroOrder, &cfg).expect("misspecified");
        assert!(
            bad_fit
                .warnings
                .iter()
                .any(|w| w.to_ascii_lowercase().contains("lack of fit")),
            "expected lack-of-fit warning, got {:?}",
            bad_fit.warnings
        );
    }
}

#[test]
fn b2_common_observation_set_beats_phantom_intermediate_and_flags_bound_hit() {
    let k = 0.002_f64;
    let sigma = 0.005_f64;
    let a0 = 1.0_f64;
    let times: Vec<f64> = (0..25).map(|i| (i as f64) * 80.0).collect();
    let mut rng = DetRng(0xBEEF_2026_0001);

    let a: Vec<f64> = times
        .iter()
        .map(|&t| a0 * (-k * t).exp() + sigma * rng.next_normal())
        .collect();
    let p: Vec<f64> = times
        .iter()
        .map(|&t| a0 * (1.0 - (-k * t).exp()) + sigma * rng.next_normal())
        .collect();
    let phantom_i: Vec<f64> = (0..times.len())
        .map(|_| sigma * rng.next_normal())
        .collect();

    let table = make_table(
        &times,
        vec![
            ("A", SpeciesRole::Reactant, a),
            ("I_noise", SpeciesRole::Intermediate, phantom_i),
            ("P", SpeciesRole::Product, p),
        ],
    );
    let candidates = [
        KineticModelKind::ZeroOrder,
        KineticModelKind::FirstOrder,
        KineticModelKind::ReversibleFirstOrder,
        KineticModelKind::ConsecutiveFirstOrder,
        KineticModelKind::SecondOrderHomodimer,
    ];
    let (best, rows) = select_best_kinetic_model(&table, &candidates, &KineticFitConfig::default())
        .expect("select_best_kinetic_model with phantom I");

    assert_eq!(best.model, KineticModelKind::FirstOrder);
    assert_eq!(rows[0].model, KineticModelKind::FirstOrder);
    assert!((best.aicc - rows[0].aicc).abs() < 1e-12);
    assert_eq!(best.observed.len(), 3, "common set must include A, I, P");
    assert_eq!(best.observed[0].len() * 3, 75);

    // Every parameter CI must remain finite.
    for param in &best.parameters {
        assert!(param.value.is_finite());
        assert!(param.std_err.is_finite());
        assert!(param.ci95_lo.is_finite());
        assert!(param.ci95_hi.is_finite());
    }

    // Verify ConsecutiveFirstOrder on a phantom zero intermediate flags bound_hit/unidentifiable.
    let zero_i_table = make_table(
        &times,
        vec![
            (
                "A",
                SpeciesRole::Reactant,
                times.iter().map(|&t| a0 * (-k * t).exp()).collect(),
            ),
            ("I_zero", SpeciesRole::Intermediate, vec![0.0; times.len()]),
            (
                "P",
                SpeciesRole::Product,
                times.iter().map(|&t| a0 * (1.0 - (-k * t).exp())).collect(),
            ),
        ],
    );
    let consec = fit_kinetic_model(
        &zero_i_table,
        KineticModelKind::ConsecutiveFirstOrder,
        &KineticFitConfig::default(),
    )
    .expect("consec on zero I");
    let k2_param = consec
        .parameters
        .iter()
        .find(|p| p.name == "k2")
        .expect("k2 param");
    assert!(
        k2_param.unidentifiable,
        "expected k2 to be flagged unidentifiable on zero intermediate: {k2_param:?}"
    );
    if k2_param.value >= 34.5_f64.exp() {
        assert!(k2_param.bound_hit, "expected bound_hit=true at clamp");
    }
    assert!(
        consec
            .warnings
            .iter()
            .any(|w| w.contains("k2") && w.contains("unidentifiable")),
        "expected unidentifiable warning for k2, got {:?}",
        consec.warnings
    );
}

#[test]
fn n1_fast_unresolved_rate_flagged_unidentifiable() {
    let k1 = 0.002_f64;
    let k2 = 5.0_f64;
    let a0 = 1.0_f64;
    let times: Vec<f64> = (0..20).map(|i| (i as f64) * 100.0).collect(); // dt = 100 s -> k2*dt = 500 > 3.0
    let a: Vec<f64> = times.iter().map(|&t| a0 * (-k1 * t).exp()).collect();
    let inter: Vec<f64> = times
        .iter()
        .map(|&t| a0 * (k1 / (k2 - k1)) * ((-k1 * t).exp() - (-k2 * t).exp()))
        .collect();
    let p: Vec<f64> = times
        .iter()
        .enumerate()
        .map(|(i, _)| a0 - a[i] - inter[i])
        .collect();
    let table = make_table(
        &times,
        vec![
            ("A", SpeciesRole::Reactant, a),
            ("I", SpeciesRole::Intermediate, inter),
            ("P", SpeciesRole::Product, p),
        ],
    );
    let fit = fit_kinetic_model(
        &table,
        KineticModelKind::ConsecutiveFirstOrder,
        &KineticFitConfig::default(),
    )
    .expect("fast k2 fit");
    let k2_est = fit
        .parameters
        .iter()
        .find(|p| p.name == "k2")
        .expect("k2 estimate");
    assert!(
        k2_est.unidentifiable,
        "expected k2=5.0 at dt=100s to be unidentifiable: {k2_est:?}"
    );
    assert!(k2_est.std_err.is_finite());
    assert!(k2_est.ci95_lo.is_finite() && k2_est.ci95_hi.is_finite());
    assert!(
        fit.warnings.iter().any(|w| w.contains("k2")),
        "expected warning mentioning k2, got {:?}",
        fit.warnings
    );
}

#[test]
fn b5_second_order_consecutive_abip_recovers_synth_truth() {
    use nmr_core::reaction_monitor::{synthesize_five_component_reaction, SyntheticReactionConfig};

    let synth_cfg = SyntheticReactionConfig {
        n_timepoints: 24,
        duration_s: 1500.0,
        n_points_ppm: 256,
        ppm_max: 10.0,
        ppm_min: 0.0,
        obs_mhz: 400.0,
        linewidth_hz: 1.5,
        noise_sigma: 0.0,
        seed: 7,
        vary_receiver_gain: false,
        ref_jitter_ppm: 0.0,
    };
    let k1 = 0.005_f64;
    let k2 = 0.002_f64;
    let (_series, truth) = synthesize_five_component_reaction(&synth_cfg, k1, k2);
    assert_eq!(truth.model, KineticModelKind::SecondOrderConsecutiveAbip);

    let table = make_table(
        &truth.times_s,
        vec![
            ("A", SpeciesRole::Reactant, truth.concentrations[0].clone()),
            ("B", SpeciesRole::Reactant, truth.concentrations[1].clone()),
            (
                "I",
                SpeciesRole::Intermediate,
                truth.concentrations[2].clone(),
            ),
            ("P", SpeciesRole::Product, truth.concentrations[3].clone()),
        ],
    );
    let fit = fit_kinetic_model(
        &table,
        KineticModelKind::SecondOrderConsecutiveAbip,
        &KineticFitConfig::default(),
    )
    .expect("abip fit");
    assert!(fit.converged);
    assert_rel_err(param_val(&fit, "k1"), k1, 0.01, "B5 ABIP k1");
    assert_rel_err(param_val(&fit, "k2"), k2, 0.01, "B5 ABIP k2");
    assert!(fit.r_squared > 0.999999);
}

#[test]
fn n2_vtna_pchip_unequal_loadings_and_order_uncertainty() {
    let true_order = 1.0_f64;
    let k_obs = 0.05_f64;
    let s0 = 1.0_f64;
    let make_run = |label: &str, cat: f64, n_pts: usize, conv_tau: f64| {
        let k_eff = k_obs * cat.powf(true_order);
        let t_end = conv_tau / k_eff;
        let times: Vec<f64> = (0..n_pts)
            .map(|i| t_end * (i as f64) / ((n_pts - 1) as f64))
            .collect();
        let prod: Vec<f64> = times
            .iter()
            .map(|&t| s0 * (1.0 - (-k_eff * t).exp()))
            .collect();
        VtnaRun {
            label: label.to_string(),
            times_s: times,
            catalyst_conc: vec![cat; n_pts],
            product_or_substrate_conc: prod,
        }
    };
    let order_grid: Vec<f64> = (0..=20).map(|i| i as f64 * 0.1).collect();

    // 1. Unequal loadings (0.001 vs 0.1) on distinct sampling grids: PCHIP interpolation
    //    produces exact order 1.0 with finite positive order_uncertainty.
    let runs = vec![
        make_run("cat_0.001", 0.001, 30, 3.0),
        make_run("cat_0.1", 0.1, 23, 2.5),
    ];
    let res = analyze_vtna(&runs, &order_grid).expect("vtna unequal loadings");
    assert!(
        (res.best_order - true_order).abs() < 1e-9,
        "VTNA unequal loadings expected 1.0, got {}",
        res.best_order
    );
    assert!(res.best_r2 > 0.9999);
    assert!(
        res.order_uncertainty.is_some(),
        "expected Some(order_uncertainty) for unequal loadings VTNA (best_rmse={})",
        res.best_rmse
    );

    // 2. Identical normalized knot grid with zero noise: best_rmse == 0 -> order_uncertainty is None.
    let runs_exact = vec![
        make_run("cat_0.001_exact", 0.001, 30, 3.0),
        make_run("cat_0.1_exact", 0.1, 30, 3.0),
    ];
    let res_exact = analyze_vtna(&runs_exact, &order_grid).expect("vtna exact knots");
    assert!((res_exact.best_order - true_order).abs() < 1e-9);
    if res_exact.best_rmse == 0.0 {
        assert!(res_exact.order_uncertainty.is_none());
    }

    // 3. Noisy unequal loadings with realistic experimental scatter gives Some(order_uncertainty).
    let mut rng = DetRng(0x55AA_1234);
    let mut runs_noisy = vec![
        make_run("cat_0.001_n", 0.001, 25, 3.0),
        make_run("cat_0.1_n", 0.1, 25, 3.0),
    ];
    for r in &mut runs_noisy {
        for (i, y) in r.product_or_substrate_conc.iter_mut().enumerate() {
            if i > 0 {
                *y = (*y + 0.005 * rng.next_normal()).clamp(0.0, s0);
            }
        }
    }
    let res_noisy = analyze_vtna(&runs_noisy, &order_grid).expect("vtna noisy unequal loadings");
    assert!(
        (res_noisy.best_order - true_order).abs() <= 0.1 + 1e-9,
        "VTNA noisy unequal loadings expected ~1.0, got {}",
        res_noisy.best_order
    );
    assert!(res_noisy.order_uncertainty.is_some());
}

#[test]
fn i3_stationary_control_selects_no_reaction_over_consecutive() {
    let times: Vec<f64> = (0..20).map(|i| (i as f64) * 60.0).collect();
    let mut rng = DetRng(0xCAFE_1300_2026);
    let sigma = 0.005;
    let const_noisy = |mean: f64, rng: &mut DetRng| -> Vec<f64> {
        times
            .iter()
            .map(|_| mean + sigma * rng.next_normal())
            .collect()
    };
    let table = make_table(
        &times,
        vec![
            ("A", SpeciesRole::Reactant, const_noisy(1.0, &mut rng)),
            ("B", SpeciesRole::Reactant, const_noisy(0.9, &mut rng)),
            ("I", SpeciesRole::Intermediate, const_noisy(0.5, &mut rng)),
            ("P", SpeciesRole::Product, const_noisy(0.7, &mut rng)),
        ],
    );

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
    .expect("stationary model selection");

    assert_eq!(best.model, KineticModelKind::NoReaction);
    assert_eq!(rows[0].model, KineticModelKind::NoReaction);
    assert!(
        rows[0].akaike_weight > 0.70,
        "expected dominant NoReaction Akaike weight, got rows: {:?}",
        rows
    );
    assert_eq!(best.parameters.len(), 4);
    assert!(best.converged);
    assert!(best.r_squared > 0.99);
    for p in &best.parameters {
        assert!(!p.bound_hit, "unexpected bound_hit on {}", p.name);
        assert!(!p.unidentifiable, "unexpected unidentifiable on {}", p.name);
        assert!(p.value.is_finite());
        assert!(p.std_err.is_finite());
        assert!(p.ci95_lo.is_finite() && p.ci95_hi.is_finite());
    }
    let consec_row = rows
        .iter()
        .find(|r| r.model == KineticModelKind::ConsecutiveFirstOrder)
        .expect("consecutive row");
    assert!(
        consec_row.aicc - rows[0].aicc >= 4.0,
        "expected NoReaction to beat ConsecutiveFirstOrder decisively: {:?}",
        rows
    );
    let max_other_weight = rows
        .iter()
        .skip(1)
        .map(|r| r.akaike_weight)
        .fold(0.0_f64, f64::max);
    assert!(
        rows[0].akaike_weight > 5.0 * max_other_weight,
        "expected NoReaction evidence ratio > 5x over every alternative: {:?}",
        rows
    );
    assert!(
        !best
            .warnings
            .iter()
            .any(|w| w.contains("prefer a simpler model")),
        "clean NoReaction winner must not trigger N4 warning: {:?}",
        best.warnings
    );

    // Verify N4 warning fires when a reacting winner has an unidentifiable/bound-hit rate parameter.
    let k1 = 0.004_f64;
    let k2 = 5.0_f64;
    let t_fast: Vec<f64> = (0..20).map(|i| (i as f64) * 100.0).collect();
    let a: Vec<f64> = t_fast.iter().map(|&t| (-k1 * t).exp()).collect();
    let inter: Vec<f64> = t_fast
        .iter()
        .map(|&t| (k1 / (k2 - k1)) * ((-k1 * t).exp() - (-k2 * t).exp()))
        .collect();
    let p: Vec<f64> = (0..20).map(|i| 1.0 - a[i] - inter[i]).collect();
    let fast_table = make_table(
        &t_fast,
        vec![
            ("A", SpeciesRole::Reactant, a),
            ("I", SpeciesRole::Intermediate, inter),
            ("P", SpeciesRole::Product, p),
        ],
    );
    let (fast_best, _) = select_best_kinetic_model(
        &fast_table,
        &[KineticModelKind::ConsecutiveFirstOrder],
        &KineticFitConfig::default(),
    )
    .expect("fast k2 selection");
    assert_eq!(fast_best.model, KineticModelKind::ConsecutiveFirstOrder);
    assert!(
        fast_best.warnings.iter().any(|w| w.contains(
            "Top AICc model contains unidentifiable or bound-hit rate parameter(s); prefer a simpler model or NoReaction."
        )),
        "expected N4 warning, got {:?}",
        fast_best.warnings
    );

    // Verify single-species constant NoReaction yields finite CIs and R² == 0.0 when tss > 0.
    let single_table = make_table(
        &times,
        vec![("A", SpeciesRole::Reactant, const_noisy(1.0, &mut rng))],
    );
    let single_fit = fit_kinetic_model(
        &single_table,
        KineticModelKind::NoReaction,
        &KineticFitConfig::default(),
    )
    .expect("single-species NoReaction");
    assert_eq!(single_fit.parameters.len(), 1);
    assert!((single_fit.r_squared - 0.0).abs() < 1e-12);
    assert!(single_fit.parameters[0].std_err.is_finite());
    assert!(single_fit.parameters[0].ci95_lo.is_finite());
    assert!(single_fit.parameters[0].ci95_hi.is_finite());
}

#[test]
fn unassigned_role_omitted_species_emits_warning_and_lof_inflates_wald_cis() {
    let times: Vec<f64> = (0..20).map(|i| i as f64 * 50.0).collect();
    let a_vals: Vec<f64> = times.iter().map(|&t| (-0.002 * t).exp()).collect();
    let p_vals: Vec<f64> = a_vals.iter().map(|&a| 1.0 - a).collect();
    let s4_vals = vec![0.5; times.len()];
    let table = make_table(
        &times,
        vec![
            ("A", SpeciesRole::Reactant, a_vals),
            ("P", SpeciesRole::Product, p_vals),
            ("S4", SpeciesRole::Unknown, s4_vals),
        ],
    );

    let fit = fit_kinetic_model(
        &table,
        KineticModelKind::FirstOrder,
        &KineticFitConfig::default(),
    )
    .expect("fit with omitted unknown species");
    assert!(
        fit.warnings
            .iter()
            .any(|w| w.contains("S4") && w.contains("omitted")),
        "expected explicit omission warning for S4, got {:?}",
        fit.warnings
    );

    let null_fit = fit_kinetic_model(
        &table,
        KineticModelKind::NoReaction,
        &KineticFitConfig::default(),
    )
    .expect("null fit with omitted unknown species");
    assert!(
        null_fit
            .warnings
            .iter()
            .any(|w| w.contains("S4") && w.contains("omitted")),
        "expected explicit omission warning for S4 in NoReaction, got {:?}",
        null_fit.warnings
    );

    // Structured lack of fit (fitting ZeroOrder to strongly curved FirstOrder decay)
    // must trigger lag-1 autocorrelation SE/CI inflation warning.
    let lof_fit = fit_kinetic_model(
        &table,
        KineticModelKind::ZeroOrder,
        &KineticFitConfig::default(),
    )
    .expect("zero-order fit to exponential data");
    assert!(
        lof_fit
            .warnings
            .iter()
            .any(|w| w.contains("Bartlett lag-1 autocorrelation factor")),
        "expected Bartlett SE inflation warning on lack of fit, got {:?}",
        lof_fit.warnings
    );
}
