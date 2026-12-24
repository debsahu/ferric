//! Clean-room Bayesian / Maximum-Entropy (`BME`) multi-conformer IDP ensemble reweighting
//! and forward-observable calculator (`<CS>`, `<PRE>`, `<RDC>`, `<3J>`, `<Rh>`) (`T34.4`,
//! `docs/specs/28-protein-cs-ensemble-and-planner.md`).
//!
//! # Clean-Room Provenance
//! - Bottaro, S., Bengtsen, T. & Lindorff-Larsen, K. (*Methods Mol. Biol.* **2020**, 2112, 219–240).
//! - Hummer, G. & Köfinger, J. (*J. Chem. Phys.* **2015**, 143, 243150).
//! - Kish, L. (*Survey Sampling*, Wiley **1965**) — effective sample size `N_eff` / `phi_eff`.

use serde::{Deserialize, Serialize};

/// Supported experimental observable modalities for ensemble reweighting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BmeObservableKind {
    ChemicalShift,
    Pre,
    Rdc,
    JCoupling3,
    HydrodynamicRadius,
}

/// One experimental restraint with predicted values across all `N` ensemble conformers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BmeObservable {
    pub id: String,
    pub kind: BmeObservableKind,
    pub exp_value: f64,
    pub exp_sigma: f64,
    /// Per-conformer back-calculated values (`len == n_conformers`).
    pub conformer_preds: Vec<f64>,
}

/// Hyperparameters for `BME` / MaxEnt optimization.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BmeConfig {
    /// Prior regularization scale `theta > 0` (`KL(w || w0) + (1 / (2 * theta)) * chi2`).
    pub theta: f64,
    pub max_iter: usize,
    pub tol: f64,
}

impl Default for BmeConfig {
    fn default() -> Self {
        Self {
            theta: 1.0,
            max_iter: 400,
            tol: 1e-10,
        }
    }
}

/// Result of one `BME` ensemble reweighting solve at a single `theta`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BmeResult {
    pub theta: f64,
    pub weights: Vec<f64>,
    pub prior_weights: Vec<f64>,
    pub chi2_prior: f64,
    pub chi2_reweighted: f64,
    pub reduced_chi2_prior: f64,
    pub reduced_chi2_reweighted: f64,
    pub kl_divergence: f64,
    /// Kish effective fraction `phi_eff = (1 / sum(w_i^2)) / N` (`(0, 1]`).
    pub phi_eff: f64,
    pub lagrange_multipliers: Vec<f64>,
    pub converged: bool,
    pub iterations: usize,
    pub backcalc_prior: Vec<f64>,
    pub backcalc_reweighted: Vec<f64>,
}

/// One point on an automated `theta` L-curve sweep.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BmeLCurvePoint {
    pub theta: f64,
    pub chi2_reweighted: f64,
    pub kl_divergence: f64,
    pub phi_eff: f64,
}

/// Result of an automated `theta` L-curve scan.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BmeLCurveResult {
    pub points: Vec<BmeLCurvePoint>,
    pub selected_theta: f64,
    pub selected_result: BmeResult,
}

/// Result of K-fold held-out restraint cross-validation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BmeCvResult {
    pub folds: usize,
    pub theta: f64,
    pub train_chi2_reduced: f64,
    pub heldout_chi2_reduced_prior: f64,
    pub heldout_chi2_reduced_reweighted: f64,
    pub mean_phi_eff: f64,
}

/// Compute `BME` / MaxEnt optimal conformer weights minimizing `KL(w || w0) + (1 / (2*theta)) chi2`.
#[allow(unused_variables)]
pub fn run_bme_reweighting(
    observables: &[BmeObservable],
    prior_weights: Option<&[f64]>,
    config: &BmeConfig,
) -> Result<BmeResult, String> {
    todo!("T34.4: implement BME/MaxEnt dual L-BFGS / Newton optimizer")
}

/// Sweep `theta_grid` and pick the L-curve elbow balancing `phi_eff` and `chi2`.
#[allow(unused_variables)]
pub fn select_bme_theta_lcurve(
    observables: &[BmeObservable],
    prior_weights: Option<&[f64]>,
    theta_grid: &[f64],
    base_config: &BmeConfig,
) -> Result<BmeLCurveResult, String> {
    todo!("T34.4: implement automated theta L-curve sweep")
}

/// Evaluate held-out restraint cross-validation across `k_folds`.
#[allow(unused_variables)]
pub fn cross_validate_bme(
    observables: &[BmeObservable],
    prior_weights: Option<&[f64]>,
    k_folds: usize,
    config: &BmeConfig,
) -> Result<BmeCvResult, String> {
    todo!("T34.4: implement K-fold held-out restraint CV")
}

/// Compute ensemble hydrodynamic radius `<Rh>` (Å) from conformer radii via harmonic averaging.
#[allow(unused_variables)]
pub fn ensemble_hydrodynamic_radius(
    conformer_rh_ang: &[f64],
    weights: &[f64],
) -> Result<f64, String> {
    todo!("T34.4: harmonic average hydrodynamic radius")
}

/// Compute ensemble Karplus `3J(H^N, H^A)` from per-conformer backbone `phi` angles (radians).
#[allow(unused_variables)]
pub fn ensemble_karplus_3j_hnha(conformer_phi_rad: &[f64], weights: &[f64]) -> Result<f64, String> {
    todo!("T34.4: ensemble-averaged Karplus 3J(HN, HA)")
}
