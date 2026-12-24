//! Pure-Rust SVD rank estimation and clean-room `MCR-ALS` curve resolution (`T33.3`).
//!
//! # Clean-Room Provenance
//! - Malinowski, E. R. *Anal. Chem.* **1977**, 49, 606–612 (Factor Indicator Function `IND`).
//! - Tauler, R. *Chemom. Intell. Lab. Syst.* **1995**, 30, 133–146 (`MCR-ALS`).
//! - Lawson, C. L. & Hanson, R. J. *Solving Least Squares Problems* **1974** (via `dosy::solve_nnls_lawson_hanson`).

use super::{McrAlsConfig, McrAlsResult, ReactionSeries, SvdRankEstimate};

/// Estimate the chemical rank of a reaction spectral matrix (`n_timepoints x n_ppm`) via SVD & Malinowski `IND`.
pub fn estimate_svd_rank(_matrix: &[Vec<f64>]) -> Result<SvdRankEstimate, String> {
    todo!("T33.3: implement estimate_svd_rank")
}

/// Run clean-room `MCR-ALS` on a [`ReactionSeries`] (with optional `(lo_ppm, hi_ppm)` sub-window).
pub fn run_mcr_als(
    _series: &ReactionSeries,
    _window_ppm: Option<(f64, f64)>,
    _config: &McrAlsConfig,
) -> Result<McrAlsResult, String> {
    todo!("T33.3: implement run_mcr_als")
}
