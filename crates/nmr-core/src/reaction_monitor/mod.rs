//! Clean-room reaction monitoring, cross-acquisition drift detection, quantitative
//! concentration trajectories, `MCR-ALS` curve resolution, and kinetic rate modeling
//! (`docs/specs/27-reaction-monitoring-and-kinetics.md`, Phase 33 / `v0.20.4`).
//!
//! # Clean-Room Provenance
//! Grounded strictly in peer-reviewed literature and open vendor/interchange specs:
//! - Mann (1945), Kendall (1938), Sen (1968), Benjamini & Hochberg (1995) — FDR-controlled
//!   nonparametric trend and robust slope testing.
//! - Malinowski (1977), Tauler (1995), Lawson & Hanson (1974) — SVD rank estimation & `MCR-ALS`.
//! - Burés (2016) — Variable Time Normalization Analysis (`VTNA`).
//! - Eyring (1935), Arrhenius (1889), Burnham & Anderson (2002) — activation thermodynamics & `AICc`/`BIC`.

pub mod drift;
pub mod ingest;
pub mod kinetics;
pub mod mcr;
pub mod synth;

use serde::{Deserialize, Serialize};

use crate::nmr1d::Spectrum1D;

pub use drift::{
    benjamini_hochberg_fdr, detect_intermediate_turn, detect_reacting_mixture_drift,
    emit_drift_to_evidence_graph, mann_kendall_test, theil_sen_slope,
};
#[cfg(not(target_arch = "wasm32"))]
pub use ingest::{
    ingest_bruker_pseudo2d_dir, ingest_directory_series, ingest_directory_series_bounded,
    DirectoryIngestError, DirectoryIngestErrorKind, DirectoryIngestLimits,
};
pub use ingest::{
    ingest_spectra_series, ingest_stacked_csv_str, ingest_stacked_jcamp_str,
    normalize_and_align_series, parse_bruker_acqus_time_and_gain, parse_bruker_vdlist_str,
    parse_varian_procpar_pad,
};
pub use kinetics::{
    analyze_vtna, deconvolve_shared_voigt_series, extract_roi_trajectories, fit_eyring_arrhenius,
    fit_kinetic_model, select_best_kinetic_model,
};
pub use mcr::{estimate_svd_rank, run_mcr_als};
pub use synth::{
    synthesize_five_component_reaction, synthesize_stationary_control,
    synthesize_temperature_series, synthesize_vtna_pair, SyntheticReactionConfig,
    SyntheticReactionGroundTruth,
};

// ============================================================================
// T33.1 — Time-Resolved Series & Ingest Types
// ============================================================================

/// Provenance of the acquisition timestamp assigned to a spectrum.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TimeAxisSource {
    /// Explicit caller-supplied timestamp vector.
    Explicit,
    /// Bruker `vdlist` variable-delay table.
    BrukerVdlist,
    /// Bruker `acqus` `DATE` / `DATE_START` UNIX epoch timestamp.
    BrukerAcqusDate,
    /// Varian/Agilent `procpar` `pad` pre-acquisition delay array.
    VarianProcparPad,
    /// Parsed from stacked `.csv` / `.tsv` or `.jdx` header metadata.
    StackedFileHeader,
    /// Fallback uniform acquisition index (`0, 1, 2, ...`).
    IndexFallback,
}

/// Strategy for cross-acquisition intensity normalization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum IngestNormalization {
    /// Keep intensities unscaled.
    None,
    /// Scale by `1 / (RG * 2^NC_proc)` using acquisition metadata.
    #[default]
    ReceiverGain,
    /// Normalize each spectrum so the internal reference ROI integrates to `ref_target_area`.
    InternalRefArea,
    /// Apply receiver-gain scaling first, then internal-reference area normalization.
    ReceiverGainAndRefArea,
}

/// Configuration for ingesting, aligning, and normalizing a sequential 1D / pseudo-2D series.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IngestConfig {
    /// Optional internal-reference chemical shift (ppm) for sub-bin peak alignment.
    pub ref_target_ppm: Option<f64>,
    /// Half-width search window (ppm) around `ref_target_ppm` for alignment tracking.
    pub ref_search_half_width_ppm: f64,
    /// Maximum allowed per-spectrum alignment shift (ppm) before flagging a warning.
    pub max_ref_drift_ppm: f64,
    /// Optional reference integration bounds `(lo_ppm, hi_ppm)` (used by `InternalRefArea`).
    pub ref_integral_window_ppm: Option<(f64, f64)>,
    /// Target normalized area for the internal reference integral.
    pub ref_target_area: f64,
    /// Cross-acquisition intensity normalization mode.
    pub normalization: IngestNormalization,
    /// Optional fallback step interval (seconds) when no timestamps exist.
    pub fallback_step_s: f64,
}

impl Default for IngestConfig {
    fn default() -> Self {
        Self {
            ref_target_ppm: None,
            ref_search_half_width_ppm: 0.15,
            max_ref_drift_ppm: 0.10,
            ref_integral_window_ppm: None,
            ref_target_area: 1.0,
            normalization: IngestNormalization::ReceiverGain,
            fallback_step_s: 60.0,
        }
    }
}

/// Metadata extracted from a Bruker `acqus` parameter file for reaction monitoring.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BrukerAcqusMeta {
    /// UNIX epoch timestamp from `DATE_START` or `DATE` (seconds).
    pub epoch_s: Option<f64>,
    /// Receiver gain `RG`.
    pub receiver_gain: Option<f64>,
    /// Scaling exponent `NC_proc` (from `procs`, when available).
    pub nc_proc: Option<i32>,
    /// Sample temperature `TE` (K).
    pub temperature_k: Option<f64>,
    /// Number of scans `NS`.
    pub num_scans: Option<u32>,
    /// Whether `epoch_s` came from `DATE_START` (`Some(true)`) or `DATE` (`Some(false)`).
    #[serde(default)]
    pub used_date_start: Option<bool>,
    /// Estimated total acquisition duration `NS * (AQ + D1)` (seconds), when available.
    #[serde(default)]
    pub acquisition_duration_s: Option<f64>,
}

/// One time-resolved 1D NMR acquisition within a [`ReactionSeries`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TimePointSpectrum {
    /// Zero-based acquisition index in original order.
    pub index: usize,
    /// Relative elapsed time from the start of the series (seconds, `>= 0`).
    pub time_s: f64,
    /// Source of `time_s`.
    pub time_source: TimeAxisSource,
    /// Optional sample temperature (K).
    pub temperature_k: Option<f64>,
    /// Optional receiver gain (`RG`).
    pub receiver_gain: Option<f64>,
    /// Optional Bruker `NC_proc` scaling exponent.
    pub nc_proc: Option<i32>,
    /// Chemical-shift correction applied during alignment (ppm).
    pub applied_shift_ppm: f64,
    /// Multiplicative intensity factor applied during normalization.
    pub normalization_scale: f64,
    /// Aligned and normalized frequency-domain 1D spectrum.
    pub spectrum: Spectrum1D,
}

/// Ordered collection of aligned, normalized time-resolved 1D spectra.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReactionSeries {
    /// Human-readable label for the dataset / experiment series.
    pub label: String,
    /// Time-ordered acquisitions (sorted ascending by `time_s`).
    pub points: Vec<TimePointSpectrum>,
    /// Optional nominal internal-reference shift (ppm).
    pub ref_target_ppm: Option<f64>,
    /// Non-fatal ingest, alignment, or scaling diagnostics.
    pub warnings: Vec<String>,
}

// ============================================================================
// T33.2 — Cross-Acquisition Drift & Reacting-Mixture Detection Types
// ============================================================================

/// Classification of a peak's kinetic/drift behavior across acquisitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PeakTrendKind {
    Stationary,
    Growing,
    Decaying,
    RiseThenDecay,
    DecayThenRise,
    ShiftDrift,
}

/// Role assigned to a spectral region or resolved species.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SpeciesRole {
    Reactant,
    Intermediate,
    Product,
    InternalStandard,
    Solvent,
    Unknown,
}

/// Result of a Mann–Kendall nonparametric monotonic trend test.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MannKendallResult {
    /// Kendall's tau rank correlation (`[-1, 1]`).
    pub tau: f64,
    /// Raw Mann–Kendall `S` statistic.
    pub s_stat: f64,
    /// Tie-corrected variance `Var(S)`.
    pub variance: f64,
    /// Continuity-corrected normal `Z` score.
    pub z_score: f64,
    /// Two-sided asymptotic p-value (`[0, 1]`).
    pub p_value: f64,
}

/// Configuration for automatic reacting-mixture drift detection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DriftDetectionConfig {
    /// Benjamini–Hochberg FDR threshold (default `0.05`).
    pub fdr_alpha: f64,
    /// Minimum peak height as a multiple of baseline noise sigma.
    pub min_snr: f64,
    /// Minimum absolute Theil–Sen slope relative to propagated intensity noise.
    pub min_slope_to_noise: f64,
    /// Minimum fractional intensity change `(max - min) / max(max, eps)` to flag kinetic change.
    pub min_rel_change: f64,
    /// Half-width (ppm) used to merge and integrate consensus peaks across timepoints.
    pub peak_match_tol_ppm: f64,
    /// Minimum absolute chemical-shift excursion (ppm) to flag site-specific shift drift.
    pub min_shift_drift_ppm: f64,
    /// Optional exclusion windows `(lo_ppm, hi_ppm)` (e.g., internal standard / solvent).
    pub excluded_windows_ppm: Vec<(f64, f64)>,
}

impl Default for DriftDetectionConfig {
    fn default() -> Self {
        Self {
            fdr_alpha: 0.05,
            min_snr: 6.0,
            min_slope_to_noise: 3.0,
            min_rel_change: 0.08,
            peak_match_tol_ppm: 0.03,
            min_shift_drift_ppm: 0.008,
            excluded_windows_ppm: Vec::new(),
        }
    }
}

/// Per-peak cross-acquisition trend and chemical-shift drift record.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PeakDriftObservation {
    pub id: String,
    pub center_ppm: f64,
    pub lo_ppm: f64,
    pub hi_ppm: f64,
    pub trend: PeakTrendKind,
    pub suggested_role: SpeciesRole,
    pub integrals: Vec<f64>,
    pub peak_positions_ppm: Vec<f64>,
    pub mann_kendall: MannKendallResult,
    pub q_value: f64,
    /// Benjamini–Hochberg FDR-adjusted q-value for the disjoint-half intermediate turn test.
    #[serde(default)]
    pub turn_q_value: Option<f64>,
    /// Robust Theil–Sen intensity slope (units per minute).
    pub slope_per_min: f64,
    /// Dimensionless slope-to-noise ratio across the series duration.
    pub slope_to_noise: f64,
    /// Fractional change `(max - min) / max(max, 1e-12)`.
    pub relative_change: f64,
    /// Optional split-point apex index for `RiseThenDecay` / `DecayThenRise` intermediates.
    pub apex_index: Option<usize>,
    /// Optional split-point apex time (seconds).
    pub apex_time_s: Option<f64>,
    /// Maximum absolute chemical-shift excursion (ppm) after alignment.
    pub max_shift_drift_ppm: f64,
    /// Robust chemical-shift drift slope (ppm per minute).
    pub shift_drift_ppm_per_min: f64,
    pub is_significant: bool,
    pub rationale: String,
}

/// Aggregate reference-corrected chemical-shift drift summary across a series.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ShiftDriftSummary {
    pub median_abs_shift_ppm: f64,
    pub max_abs_shift_ppm: f64,
    pub drifting_peak_count: usize,
}

/// Complete output of [`detect_reacting_mixture_drift`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DriftReport {
    pub series_label: String,
    pub n_timepoints: usize,
    pub duration_s: f64,
    pub is_reacting: bool,
    pub fdr_alpha: f64,
    pub noise_sigma: f64,
    pub total_peaks_tested: usize,
    pub growing_count: usize,
    pub decaying_count: usize,
    pub intermediate_count: usize,
    pub shift_drift_count: usize,
    pub observations: Vec<PeakDriftObservation>,
    pub shift_drift_summary: ShiftDriftSummary,
    pub warnings: Vec<String>,
}

// ============================================================================
// T33.3 — Trajectories, Deconvolution, MCR-ALS & Kinetics Types
// ============================================================================

/// Integration window defining one species/resonance ROI.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoiSpec {
    pub name: String,
    pub role: SpeciesRole,
    pub lo_ppm: f64,
    pub hi_ppm: f64,
    /// Equivalent proton count represented by this ROI (default `1.0`).
    pub proton_count: f64,
}

/// Shared-shape pseudo-Voigt component specification for time-series deconvolution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeconvPeakSpec {
    pub name: String,
    pub role: SpeciesRole,
    pub center_ppm: f64,
    pub fwhm_ppm: f64,
    /// Lorentzian fraction in `[0, 1]`.
    pub eta: f64,
    pub proton_count: f64,
}

/// Extracted concentration / integral trajectory for a single species.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpeciesTrajectory {
    pub name: String,
    pub role: SpeciesRole,
    pub proton_count: f64,
    pub raw_integrals: Vec<f64>,
    pub concentrations: Vec<f64>,
    pub std_errs: Vec<f64>,
}

/// Table of synchronized species concentration trajectories and mass balance.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrajectoryTable {
    pub times_s: Vec<f64>,
    pub concentration_unit: String,
    pub reference_name: Option<String>,
    pub reference_concentration: Option<f64>,
    pub species: Vec<SpeciesTrajectory>,
    /// Optional total reacting mass-balance sum at each timepoint (as % of `t=0`).
    pub mass_balance_pct: Vec<f64>,
    pub warnings: Vec<String>,
}

/// Configuration for clean-room `MCR-ALS` (Tauler 1995).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct McrAlsConfig {
    /// Chemical rank (number of pure components `>= 1`).
    pub rank: usize,
    pub max_iter: usize,
    /// Convergence tolerance on relative change in LOF%.
    pub tol_lof_pct: f64,
    pub non_negative_conc: bool,
    pub non_negative_spec: bool,
    /// Enforce unimodal concentration profiles (appropriate for reacting mixtures).
    pub unimodal_conc: bool,
    /// Optional closure target sum for concentrations at each timepoint.
    pub closure_total: Option<f64>,
}

impl Default for McrAlsConfig {
    fn default() -> Self {
        Self {
            rank: 3,
            max_iter: 200,
            tol_lof_pct: 1e-4,
            non_negative_conc: true,
            non_negative_spec: true,
            unimodal_conc: true,
            closure_total: None,
        }
    }
}

/// SVD rank estimation summary using Malinowski `IND` and singular-value ratio.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SvdRankEstimate {
    pub singular_values: Vec<f64>,
    pub cumulative_variance_ratio: Vec<f64>,
    pub malinowski_ind: Vec<f64>,
    pub suggested_rank: usize,
}

/// Output of clean-room `MCR-ALS` multivariate curve resolution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct McrAlsResult {
    pub rank: usize,
    pub singular_values: Vec<f64>,
    pub ind_values: Vec<f64>,
    /// Row-major `n_timepoints x rank` resolved concentration profiles.
    pub concentration_profiles: Vec<Vec<f64>>,
    /// Row-major `rank x n_ppm` resolved pure-component spectra.
    pub spectral_profiles: Vec<Vec<f64>>,
    /// Lack-of-fit percentage (`100 * ||D - CS||_F / ||D||_F`).
    pub lof_pct: f64,
    /// Explained variance `R^2`.
    pub r_squared: f64,
    pub iterations: usize,
    pub converged: bool,
    pub warnings: Vec<String>,
}

/// Supported analytical and ODE kinetic reaction models.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum KineticModelKind {
    /// `A -> P` with `d[A]/dt = -k`.
    ZeroOrder,
    /// `A -> P` with `d[A]/dt = -k [A]`.
    FirstOrder,
    /// `A <=> P` with forward `k_f` and reverse `k_r`.
    ReversibleFirstOrder,
    /// `A -> B -> C` consecutive first-order reactions with `k1`, `k2`.
    ConsecutiveFirstOrder,
    /// `2A -> P` second-order homodimerization with `d[A]/dt = -2 k [A]^2`.
    SecondOrderHomodimer,
    /// `A + B -> P` second-order bimolecular reaction with `k`.
    SecondOrderHetero,
    /// `A + B -> I -> P` second-order initiation followed by first-order intermediate decay (`k1`, `k2`).
    SecondOrderConsecutiveAbip,
    /// Null/constant model `[X](t) = X0` per tracked reacting species (0 rate constants).
    NoReaction,
}

/// Configuration for kinetic model fitting.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KineticFitConfig {
    pub max_iter: usize,
    pub tol: f64,
    /// Optional fixed initial concentration override for secondary reactant `B` in `SecondOrderHetero`.
    pub initial_b0: Option<f64>,
    /// Optional species names `(A, B/I, C/P)` mapped from `TrajectoryTable`.
    pub fit_all_available_species: bool,
}

impl Default for KineticFitConfig {
    fn default() -> Self {
        Self {
            max_iter: 200,
            tol: 1e-10,
            initial_b0: None,
            fit_all_available_species: true,
        }
    }
}

/// Fitted kinetic or thermodynamic parameter with asymptotic standard error and 95% CI.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KineticParameterEstimate {
    pub name: String,
    pub value: f64,
    pub std_err: f64,
    pub ci95_lo: f64,
    pub ci95_hi: f64,
    pub unit: String,
    /// True if the parameter hit its optimization clamp bound.
    #[serde(default)]
    pub bound_hit: bool,
    /// True if the parameter is statistically or resolution-unidentifiable from the data.
    #[serde(default)]
    pub unidentifiable: bool,
}

/// Compact summary row for `AICc` / `BIC` kinetic model selection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelComparisonRow {
    pub model: KineticModelKind,
    pub num_params: usize,
    pub rss: f64,
    pub rmse: f64,
    pub r_squared: f64,
    pub aicc: f64,
    pub bic: f64,
    pub akaike_weight: f64,
}

/// Detailed fit result for one [`KineticModelKind`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KineticFitResult {
    pub model: KineticModelKind,
    pub parameters: Vec<KineticParameterEstimate>,
    pub times_s: Vec<f64>,
    pub species_names: Vec<String>,
    /// `n_species x n_timepoints` observed concentrations.
    pub observed: Vec<Vec<f64>>,
    /// `n_species x n_timepoints` fitted concentrations.
    pub fitted: Vec<Vec<f64>>,
    /// `n_species x n_timepoints` residuals (`observed - fitted`).
    pub residuals: Vec<Vec<f64>>,
    pub rss: f64,
    pub rmse: f64,
    pub r_squared: f64,
    pub aicc: f64,
    pub bic: f64,
    pub mass_balance_max_err_pct: f64,
    pub converged: bool,
    pub iterations: usize,
    pub warnings: Vec<String>,
}

/// One experimental run supplied to Burés (2016) catalytic `VTNA`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VtnaRun {
    pub label: String,
    pub times_s: Vec<f64>,
    pub catalyst_conc: Vec<f64>,
    pub product_or_substrate_conc: Vec<f64>,
}

/// Overlay discrepancy score for one candidate catalyst order in `VTNA`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VtnaOrderCandidate {
    pub order: f64,
    pub overlay_rmse: f64,
    pub overlay_r2: f64,
}

/// Output of Burés (2016) Variable Time Normalization Analysis (`VTNA`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VtnaResult {
    pub candidates: Vec<VtnaOrderCandidate>,
    pub best_order: f64,
    pub best_rmse: f64,
    pub best_r2: f64,
    /// Normalized time axes `sum [cat]^best_order dt` for each input run.
    pub normalized_times: Vec<Vec<f64>>,
    /// Half-width of the `sqrt(2.0) * best_rmse` uncertainty band around `best_order`, if well-defined.
    #[serde(default)]
    pub order_uncertainty: Option<f64>,
}

/// One `(T_K, k_s_inv)` measurement for Eyring / Arrhenius analysis.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TempRatePoint {
    pub temperature_k: f64,
    pub rate_constant: f64,
}

/// Eyring transition-state activation parameters (`ln(k/T)` vs `1/T`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EyringResult {
    /// Enthalpy of activation `ΔH‡` (kJ/mol).
    pub dh_kj_per_mol: KineticParameterEstimate,
    /// Entropy of activation `ΔS‡` (J/(mol·K)).
    pub ds_j_per_mol_k: KineticParameterEstimate,
    /// Gibbs free energy of activation at `298.15 K` (kJ/mol).
    pub dg_298_kj_per_mol: f64,
    pub r_squared: f64,
    pub residuals: Vec<f64>,
}

/// Arrhenius activation parameters (`ln k` vs `1/T`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArrheniusResult {
    /// Activation energy `Ea` (kJ/mol).
    pub ea_kj_per_mol: KineticParameterEstimate,
    /// Natural log pre-exponential factor `ln A`.
    pub ln_a: KineticParameterEstimate,
    pub r_squared: f64,
    pub residuals: Vec<f64>,
}

// ============================================================================
// T33.5 — Optional Multi-Modality Evidence Slots & Top-Level Summary
// ============================================================================

/// Optional orthogonal analytical evidence categories linked to reaction species hypotheses.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MultiModalityKind {
    MsHrms {
        mz: f64,
        adduct: String,
        mass_error_ppm: Option<f64>,
        isotope_pattern_score: Option<f64>,
    },
    IrBand {
        wavenumber_cm1: f64,
        assignment: String,
        relative_intensity: Option<f64>,
    },
    LcUvPeak {
        retention_time_min: f64,
        wavelength_nm: Option<f64>,
        area_pct: Option<f64>,
    },
}

/// Clean-room multi-modality evidence record attachable to a reaction species or observation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MultiModalitySlot {
    pub id: String,
    pub species_label: String,
    pub evidence: MultiModalityKind,
    pub source_note: String,
}

/// High-level summary combining drift detection, trajectories, `MCR-ALS`, and kinetic fit.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReactionAnalysisSummary {
    pub series_label: String,
    pub drift: DriftReport,
    pub trajectories: Option<TrajectoryTable>,
    pub best_kinetic_fit: Option<KineticFitResult>,
    pub model_comparison: Vec<ModelComparisonRow>,
    pub mcr_als: Option<McrAlsResult>,
    pub multi_modality: Vec<MultiModalitySlot>,
}
