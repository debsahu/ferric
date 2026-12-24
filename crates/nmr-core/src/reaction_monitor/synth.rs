//! Deterministic synthetic reaction-monitoring generators for benchmarks & tests (`T33.1`, `T33.6`).
//!
//! # Clean-Room Provenance
//! Original synthetic forward simulator generating exact RK4 concentration trajectories
//! and Lorentzian/pseudo-Voigt 1D NMR spectra with deterministic PRNG noise.

use serde::{Deserialize, Serialize};

use super::{KineticModelKind, ReactionSeries, SpeciesRole, TempRatePoint, VtnaRun};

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

/// Synthesize a 5-component reacting mixture (`A + B -> I -> P` + internal standard) with exact ground truth.
pub fn synthesize_five_component_reaction(
    _config: &SyntheticReactionConfig,
    _k1: f64,
    _k2: f64,
) -> (ReactionSeries, SyntheticReactionGroundTruth) {
    todo!("T33.1: implement synthesize_five_component_reaction")
}

/// Synthesize a stationary (non-reacting) 5-component control series with noise and optional gain/ref jitter.
pub fn synthesize_stationary_control(_config: &SyntheticReactionConfig) -> ReactionSeries {
    todo!("T33.1: implement synthesize_stationary_control")
}

/// Synthesize a pair of catalytic reaction runs at two catalyst loadings for Burés `VTNA` validation.
pub fn synthesize_vtna_pair(_true_order: f64, _k_obs: f64, _seed: u64) -> Vec<VtnaRun> {
    todo!("T33.1: implement synthesize_vtna_pair")
}

/// Synthesize a multi-temperature `(T_K, k)` series obeying Eyring parameters `(ΔH‡ kJ/mol, ΔS‡ J/mol·K)`.
pub fn synthesize_temperature_series(
    _dh_kj_per_mol: f64,
    _ds_j_per_mol_k: f64,
    _temps_k: &[f64],
    _rel_noise: f64,
    _seed: u64,
) -> Vec<TempRatePoint> {
    todo!("T33.1: implement synthesize_temperature_series")
}
