//! Quantitative concentration trajectories, shared-shape pseudo-Voigt deconvolution,
//! analytical & RK4 ODE kinetic model fitting, `VTNA`, and Eyring/Arrhenius thermodynamics (`T33.3`).
//!
//! # Clean-Room Provenance
//! - Burnham, K. P. & Anderson, D. R. *Model Selection and Multimodel Inference* **2002** (`AICc`/`BIC`).
//! - Burés, J. *Angew. Chem. Int. Ed.* **2016**, 55, 2028–2031 & 16084–16087 (`VTNA`).
//! - Eyring, H. *J. Chem. Phys.* **1935**, 3, 107–115; Arrhenius, S. *Z. Phys. Chem.* **1889**, 4, 226–248.

use super::{
    ArrheniusResult, DeconvPeakSpec, EyringResult, KineticFitConfig, KineticFitResult,
    KineticModelKind, ModelComparisonRow, ReactionSeries, RoiSpec, TempRatePoint, TrajectoryTable,
    VtnaResult, VtnaRun,
};

/// Compute `qNMR`-normalized ROI concentration trajectories and optional mass-balance closure.
pub fn extract_roi_trajectories(
    _series: &ReactionSeries,
    _rois: &[RoiSpec],
    _ref_roi_name: Option<&str>,
    _ref_concentration: Option<f64>,
    _concentration_unit: &str,
) -> Result<TrajectoryTable, String> {
    todo!("T33.3: implement extract_roi_trajectories")
}

/// Deconvolve overlapped peaks across all timepoints using shared-shape pseudo-Voigt profiles.
pub fn deconvolve_shared_voigt_series(
    _series: &ReactionSeries,
    _peaks: &[DeconvPeakSpec],
    _ref_peak_name: Option<&str>,
    _ref_concentration: Option<f64>,
    _concentration_unit: &str,
) -> Result<TrajectoryTable, String> {
    todo!("T33.3: implement deconvolve_shared_voigt_series")
}

/// Fit a single analytical or RK4 ODE kinetic model to a [`TrajectoryTable`].
pub fn fit_kinetic_model(
    _table: &TrajectoryTable,
    _model: KineticModelKind,
    _config: &KineticFitConfig,
) -> Result<KineticFitResult, String> {
    todo!("T33.3: implement fit_kinetic_model")
}

/// Fit all candidate kinetic models and rank them by `AICc` (returning the best fit and Akaike weights).
pub fn select_best_kinetic_model(
    _table: &TrajectoryTable,
    _candidates: &[KineticModelKind],
    _config: &KineticFitConfig,
) -> Result<(KineticFitResult, Vec<ModelComparisonRow>), String> {
    todo!("T33.3: implement select_best_kinetic_model")
}

/// Perform Burés (2016) catalytic Variable Time Normalization Analysis (`VTNA`) over candidate orders.
pub fn analyze_vtna(_runs: &[VtnaRun], _order_grid: &[f64]) -> Result<VtnaResult, String> {
    todo!("T33.3: implement analyze_vtna")
}

/// Fit Eyring transition-state (`ΔH‡`, `ΔS‡`) and Arrhenius (`Ea`, `ln A`) parameters from rate vs temperature data.
pub fn fit_eyring_arrhenius(
    _points: &[TempRatePoint],
) -> Result<(EyringResult, ArrheniusResult), String> {
    todo!("T33.3: implement fit_eyring_arrhenius")
}
