//! Deterministic synthetic reaction-monitoring generators for benchmarks & tests (`T33.1`, `T33.6`).
//!
//! # Clean-Room Provenance
//! Original synthetic forward simulator generating exact RK4 concentration trajectories
//! and Lorentzian 1D NMR spectra with deterministic Box-Muller PRNG noise (`crate::rng::Rng`).

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::nmr1d::{Experiment1DKind, Spectrum1D};
use crate::rng::Rng;
use crate::spectrum::AxisPpm;

use super::{
    KineticModelKind, ReactionSeries, SpeciesRole, TempRatePoint, TimeAxisSource,
    TimePointSpectrum, VtnaRun,
};

// Exact 2019 SI physical constants for transition-state Eyring equation.
const K_BOLTZMANN_J_PER_K: f64 = 1.380_649e-23;
const H_PLANCK_J_S: f64 = 6.626_070_15e-34;
const R_GAS_J_PER_MOL_K: f64 = 8.314_462_618;

/// Parameters controlling synthetic reaction series generation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SyntheticReactionConfig {
    pub n_timepoints: usize,
    pub duration_s: f64,
    pub n_points_ppm: usize,
    pub ppm_max: f64,
    pub ppm_min: f64,
    pub obs_mhz: f64,
    pub linewidth_hz: f64,
    pub noise_sigma: f64,
    pub seed: u64,
    /// Optional per-spectrum receiver-gain variation factor list.
    pub vary_receiver_gain: bool,
    /// Optional random referencing offset magnitude (ppm) to test alignment recovery.
    pub ref_jitter_ppm: f64,
}

impl Default for SyntheticReactionConfig {
    fn default() -> Self {
        Self {
            n_timepoints: 20,
            duration_s: 1200.0,
            n_points_ppm: 2048,
            ppm_max: 10.0,
            ppm_min: 0.0,
            obs_mhz: 400.0,
            linewidth_hz: 1.5,
            noise_sigma: 0.002,
            seed: 42,
            vary_receiver_gain: false,
            ref_jitter_ppm: 0.0,
        }
    }
}

/// Known ground truth for validating ingest, drift, deconvolution, `MCR-ALS`, and kinetics.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SyntheticReactionGroundTruth {
    pub model: KineticModelKind,
    pub k1: f64,
    pub k2: f64,
    pub times_s: Vec<f64>,
    pub species_names: Vec<String>,
    pub species_roles: Vec<SpeciesRole>,
    pub species_ppm: Vec<f64>,
    /// `n_species x n_timepoints` ground-truth concentrations.
    pub concentrations: Vec<Vec<f64>>,
    pub internal_std_ppm: f64,
    pub internal_std_conc: f64,
}

/// Determine internal standard shift inside `[ppm_min, ppm_max]` so its full Lorentzian
/// peak and integration window remain unclipped.
fn choose_internal_std_ppm(ppm_min: f64, ppm_max: f64) -> f64 {
    if ppm_min <= -0.5 && ppm_max >= 0.5 {
        0.0
    } else {
        (ppm_min + 0.5).clamp(ppm_min + 0.1, ppm_max - 0.1)
    }
}

/// Choose timepoints uniformly across `[0, duration_s]`.
fn build_time_grid(n_timepoints: usize, duration_s: f64) -> Vec<f64> {
    if n_timepoints == 0 {
        return Vec::new();
    }
    if n_timepoints == 1 {
        return vec![0.0];
    }
    let dur = duration_s.max(0.0);
    let step = dur / (n_timepoints - 1) as f64;
    (0..n_timepoints).map(|i| i as f64 * step).collect()
}

/// Render a sum of area-normalized Lorentzian peaks with optional Gaussian noise.
fn render_lorentzian_spectrum(
    axis: &AxisPpm,
    peaks: &[(f64, f64)],
    linewidth_hz: f64,
    noise_sigma: f64,
    jitter_ppm: f64,
    gain: f64,
    rng: &mut Rng,
) -> Vec<f64> {
    let n = axis.size;
    let dx = axis.step_ppm.abs();
    let obs_mhz = axis.obs_mhz.max(1.0);
    let natural_gamma = 0.5 * linewidth_hz.max(0.1) / obs_mhz;
    // Keep peaks well-sampled (>= 2.5 bins HWHM) so sub-bin shifts preserve integrated area.
    let gamma = natural_gamma.max(2.5 * dx);
    let norm = gamma / PI;
    let gamma2 = gamma * gamma;

    let mut real = vec![0.0_f64; n];
    for (i, slot) in real.iter_mut().enumerate() {
        let ppm = axis.index_to_ppm(i as f64);
        let mut y = 0.0_f64;
        for &(center_ppm, conc) in peaks {
            let d = ppm - (center_ppm + jitter_ppm);
            y += conc * norm / (d * d + gamma2);
        }
        if noise_sigma > 0.0 {
            y += rng.normal(0.0, noise_sigma);
        }
        *slot = y * gain;
    }
    real
}

/// Exact RK4 step for `A + B -> I -> P` with rate constants `k1`, `k2`.
fn rk4_step_abip(state: [f64; 4], dt: f64, k1: f64, k2: f64) -> [f64; 4] {
    let deriv = |y: [f64; 4]| -> [f64; 4] {
        let a = y[0].max(0.0);
        let b = y[1].max(0.0);
        let i = y[2].max(0.0);
        let r1 = k1 * a * b;
        let r2 = k2 * i;
        [-r1, -r1, r1 - r2, r2]
    };
    let add = |y: [f64; 4], d: [f64; 4], s: f64| -> [f64; 4] {
        [
            y[0] + s * d[0],
            y[1] + s * d[1],
            y[2] + s * d[2],
            y[3] + s * d[3],
        ]
    };

    let d1 = deriv(state);
    let d2 = deriv(add(state, d1, 0.5 * dt));
    let d3 = deriv(add(state, d2, 0.5 * dt));
    let d4 = deriv(add(state, d3, dt));

    [
        (state[0] + (dt / 6.0) * (d1[0] + 2.0 * d2[0] + 2.0 * d3[0] + d4[0])).max(0.0),
        (state[1] + (dt / 6.0) * (d1[1] + 2.0 * d2[1] + 2.0 * d3[1] + d4[1])).max(0.0),
        (state[2] + (dt / 6.0) * (d1[2] + 2.0 * d2[2] + 2.0 * d3[2] + d4[2])).max(0.0),
        (state[3] + (dt / 6.0) * (d1[3] + 2.0 * d2[3] + 2.0 * d3[3] + d4[3])).max(0.0),
    ]
}

fn integrate_abip_trajectory(times_s: &[f64], a0: f64, b0: f64, k1: f64, k2: f64) -> Vec<Vec<f64>> {
    let nt = times_s.len();
    let mut concs = (0..4).map(|_| Vec::with_capacity(nt)).collect::<Vec<_>>();
    if nt == 0 {
        return concs;
    }
    let mut state = [a0, b0, 0.0, 0.0];
    for (idx, &t) in times_s.iter().enumerate() {
        if idx > 0 {
            let dt = (t - times_s[idx - 1]).max(0.0);
            let max_rate = k1.abs() * a0.max(b0).max(1.0) + k2.abs() + 1e-12;
            let n_sub = ((dt * max_rate * 40.0).ceil() as usize).clamp(20, 4096);
            let h = dt / n_sub as f64;
            for _ in 0..n_sub {
                state = rk4_step_abip(state, h, k1.max(0.0), k2.max(0.0));
            }
        }
        for s in 0..4 {
            concs[s].push(state[s]);
        }
    }
    concs
}

/// Synthesize a 5-component reacting mixture (`A + B -> I -> P` + internal standard)
/// with exact RK4 ground truth.
pub fn synthesize_five_component_reaction(
    config: &SyntheticReactionConfig,
    k1: f64,
    k2: f64,
) -> (ReactionSeries, SyntheticReactionGroundTruth) {
    let mut rng = Rng::new(config.seed);
    let n_pts = config.n_points_ppm.max(16);
    let ppm_max = config.ppm_max.max(config.ppm_min + 0.1);
    let ppm_min = config.ppm_min.min(ppm_max - 0.1);
    let obs_mhz = config.obs_mhz.max(1.0);
    let axis = AxisPpm::from_bounds("1H", n_pts, ppm_max, ppm_min, obs_mhz);
    let times_s = build_time_grid(config.n_timepoints, config.duration_s);

    let ppm_a = 7.20;
    let ppm_b = 5.80;
    let ppm_i = 4.60;
    let ppm_p = 2.90;
    let is_ppm = choose_internal_std_ppm(ppm_min, ppm_max);
    let is_conc = 1.0_f64;

    let a0 = 1.0_f64;
    let b0 = 1.0_f64;
    let concentrations = integrate_abip_trajectory(&times_s, a0, b0, k1, k2);
    let rg_palette = [16.0_f64, 32.0, 64.0, 128.0, 24.0, 48.0, 96.0];

    let mut points = Vec::with_capacity(times_s.len());
    for (idx, &t) in times_s.iter().enumerate() {
        let gain = if config.vary_receiver_gain {
            rg_palette[rng.usize(rg_palette.len())]
        } else {
            1.0
        };
        let jitter = if config.ref_jitter_ppm > 0.0 {
            rng.uniform(-config.ref_jitter_ppm, config.ref_jitter_ppm)
        } else {
            0.0
        };
        let peaks = [
            (ppm_a, concentrations[0][idx]),
            (ppm_b, concentrations[1][idx]),
            (ppm_i, concentrations[2][idx]),
            (ppm_p, concentrations[3][idx]),
            (is_ppm, is_conc),
        ];
        let real = render_lorentzian_spectrum(
            &axis,
            &peaks,
            config.linewidth_hz,
            config.noise_sigma.max(0.0),
            jitter,
            gain,
            &mut rng,
        );
        let spec = Spectrum1D::new(
            format!("rxn_t{idx:03}"),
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
        label: "synthetic_5comp_abip".to_string(),
        points,
        ref_target_ppm: Some(is_ppm),
        warnings: Vec::new(),
    };
    let truth = SyntheticReactionGroundTruth {
        model: KineticModelKind::SecondOrderConsecutiveAbip,
        k1,
        k2,
        times_s,
        species_names: vec![
            "A".to_string(),
            "B".to_string(),
            "I".to_string(),
            "P".to_string(),
        ],
        species_roles: vec![
            SpeciesRole::Reactant,
            SpeciesRole::Reactant,
            SpeciesRole::Intermediate,
            SpeciesRole::Product,
        ],
        species_ppm: vec![ppm_a, ppm_b, ppm_i, ppm_p],
        concentrations,
        internal_std_ppm: is_ppm,
        internal_std_conc: is_conc,
    };
    (series, truth)
}

/// Synthesize a stationary (non-reacting) 5-component control series with noise and optional
/// gain/ref jitter.
pub fn synthesize_stationary_control(config: &SyntheticReactionConfig) -> ReactionSeries {
    let mut rng = Rng::new(config.seed);
    let n_pts = config.n_points_ppm.max(16);
    let ppm_max = config.ppm_max.max(config.ppm_min + 0.1);
    let ppm_min = config.ppm_min.min(ppm_max - 0.1);
    let obs_mhz = config.obs_mhz.max(1.0);
    let axis = AxisPpm::from_bounds("1H", n_pts, ppm_max, ppm_min, obs_mhz);
    let times_s = build_time_grid(config.n_timepoints, config.duration_s);

    let is_ppm = choose_internal_std_ppm(ppm_min, ppm_max);
    let peaks = [
        (7.20_f64, 1.0_f64),
        (5.80, 0.9),
        (4.60, 0.5),
        (2.90, 0.7),
        (is_ppm, 1.0),
    ];
    let rg_palette = [16.0_f64, 32.0, 64.0, 128.0, 24.0, 48.0, 96.0];

    let mut points = Vec::with_capacity(times_s.len());
    for (idx, &t) in times_s.iter().enumerate() {
        let gain = if config.vary_receiver_gain {
            rg_palette[rng.usize(rg_palette.len())]
        } else {
            1.0
        };
        let jitter = if config.ref_jitter_ppm > 0.0 {
            rng.uniform(-config.ref_jitter_ppm, config.ref_jitter_ppm)
        } else {
            0.0
        };
        let real = render_lorentzian_spectrum(
            &axis,
            &peaks,
            config.linewidth_hz,
            config.noise_sigma.max(0.0),
            jitter,
            gain,
            &mut rng,
        );
        let spec = Spectrum1D::new(
            format!("ctrl_t{idx:03}"),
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

    ReactionSeries {
        label: "synthetic_stationary_control".to_string(),
        points,
        ref_target_ppm: Some(is_ppm),
        warnings: Vec::new(),
    }
}

/// Exact RK4 step for `d[P]/dt = k_eff * (a0 - [P])`.
fn rk4_step_vtna(p: f64, dt: f64, a0: f64, k_eff: f64) -> f64 {
    let f = |val: f64| k_eff * (a0 - val).max(0.0);
    let d1 = f(p);
    let d2 = f(p + 0.5 * dt * d1);
    let d3 = f(p + 0.5 * dt * d2);
    let d4 = f(p + dt * d3);
    (p + (dt / 6.0) * (d1 + 2.0 * d2 + 2.0 * d3 + d4)).clamp(0.0, a0)
}

/// Synthesize a pair of catalytic reaction runs at two catalyst loadings (`0.05`, `0.10`)
/// obeying `d[P]/dt = k_obs * [cat]^true_order * [A]` for Burés `VTNA` validation.
pub fn synthesize_vtna_pair(true_order: f64, k_obs: f64, seed: u64) -> Vec<VtnaRun> {
    let mut rng = Rng::new(seed);
    let loadings = [0.05_f64, 0.10_f64];
    let a0 = 1.0_f64;
    let n_points = 25usize;
    let k_fast = k_obs.max(1e-12) * loadings[1].powf(true_order).max(1e-12);
    let duration_s = (3.0 / k_fast).clamp(30.0, 20_000.0);
    let times_s = build_time_grid(n_points, duration_s);

    let mut runs = Vec::with_capacity(2);
    for (r_idx, &cat) in loadings.iter().enumerate() {
        let k_eff = k_obs.max(0.0) * cat.powf(true_order);
        let mut p = 0.0_f64;
        let mut product_conc = Vec::with_capacity(n_points);
        for (i, &t) in times_s.iter().enumerate() {
            if i > 0 {
                let dt = (t - times_s[i - 1]).max(0.0);
                let n_sub = ((dt * k_eff * 40.0).ceil() as usize).clamp(20, 2048);
                let h = dt / n_sub as f64;
                for _ in 0..n_sub {
                    p = rk4_step_vtna(p, h, a0, k_eff);
                }
            }
            let noisy = if i == 0 {
                p
            } else {
                (p + rng.normal(0.0, 5e-4)).clamp(0.0, a0)
            };
            product_conc.push(noisy);
        }
        runs.push(VtnaRun {
            label: format!("cat_{:.2}_run_{}", cat, r_idx + 1),
            times_s: times_s.clone(),
            catalyst_conc: vec![cat; n_points],
            product_or_substrate_conc: product_conc,
        });
    }
    runs
}

/// Synthesize a multi-temperature `(T_K, k)` series obeying Eyring parameters
/// `(ΔH‡ kJ/mol, ΔS‡ J/mol·K)` with optional relative Gaussian noise.
pub fn synthesize_temperature_series(
    dh_kj_per_mol: f64,
    ds_j_per_mol_k: f64,
    temps_k: &[f64],
    rel_noise: f64,
    seed: u64,
) -> Vec<TempRatePoint> {
    let mut rng = Rng::new(seed);
    let dh_j = dh_kj_per_mol * 1000.0;
    let sigma = rel_noise.max(0.0);
    let mut out = Vec::with_capacity(temps_k.len());

    for &t_k in temps_k {
        if !t_k.is_finite() || t_k <= 0.0 {
            continue;
        }
        let pre = (K_BOLTZMANN_J_PER_K * t_k) / H_PLANCK_J_S;
        let exponent = -dh_j / (R_GAS_J_PER_MOL_K * t_k) + ds_j_per_mol_k / R_GAS_J_PER_MOL_K;
        let k_exact = pre * exponent.exp();
        if !k_exact.is_finite() || k_exact <= 0.0 {
            continue;
        }
        let factor = if sigma > 0.0 {
            (1.0 + rng.normal(0.0, sigma)).max(1e-6)
        } else {
            1.0
        };
        out.push(TempRatePoint {
            temperature_k: t_k,
            rate_constant: k_exact * factor,
        });
    }
    out
}
