//! Automatic cross-acquisition reacting-mixture drift detector (`T33.2`).
//!
//! # Clean-Room Provenance
//! - Mann, H. B. *Econometrica* **1945**, 13, 245–259 (Mann–Kendall trend test).
//! - Kendall, M. G. *Biometrika* **1938**, 30, 81–93.
//! - Sen, P. K. *J. Am. Stat. Assoc.* **1968**, 63, 1379–1389 (Theil–Sen slope estimator).
//! - Benjamini, Y. & Hochberg, Y. *J. R. Stat. Soc. B* **1995**, 57, 289–300 (BH FDR control).

use crate::evidence_graph::EvidenceGraph;

use super::{DriftDetectionConfig, DriftReport, MannKendallResult, ReactionSeries};

/// Compute the tie-corrected Mann–Kendall nonparametric monotonic trend test.
pub fn mann_kendall_test(_values: &[f64]) -> Result<MannKendallResult, String> {
    todo!("T33.2: implement mann_kendall_test")
}

/// Compute Benjamini–Hochberg FDR-adjusted q-values for a slice of two-sided p-values.
pub fn benjamini_hochberg_fdr(_p_values: &[f64]) -> Vec<f64> {
    todo!("T33.2: implement benjamini_hochberg_fdr")
}

/// Compute the robust Theil–Sen median pairwise slope `Δy / Δt`.
pub fn theil_sen_slope(_times: &[f64], _values: &[f64]) -> Result<f64, String> {
    todo!("T33.2: implement theil_sen_slope")
}

/// Detect unimodal `RiseThenDecay` or `DecayThenRise` intermediate turning points across a time series.
///
/// Returns `Some((apex_index, is_rise_then_decay))` when both halves exhibit significant opposite trends.
pub fn detect_intermediate_turn(
    _times: &[f64],
    _values: &[f64],
    _noise_sigma: f64,
    _alpha: f64,
) -> Option<(usize, bool)> {
    todo!("T33.2: implement detect_intermediate_turn")
}

/// Scan a [`ReactionSeries`] to flag growing, decaying, intermediate, and shift-drifting peaks.
pub fn detect_reacting_mixture_drift(
    _series: &ReactionSeries,
    _config: &DriftDetectionConfig,
) -> Result<DriftReport, String> {
    todo!("T33.2: implement detect_reacting_mixture_drift")
}

/// Emit significant drift and kinetic-trend observations from a [`DriftReport`] into an [`EvidenceGraph`].
pub fn emit_drift_to_evidence_graph(
    _report: &DriftReport,
    _graph: &mut EvidenceGraph,
) -> Result<usize, String> {
    todo!("T33.2: implement emit_drift_to_evidence_graph")
}
