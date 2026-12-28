//! $^{15}\text{N}$ ZZ-exchange / $z$-exchange / EXSY spectroscopy core engine (`Spec 32`).
//!
//! Pure `f64` Rust (`wasm32-unknown-unknown` clean) providing:
//! - Two-state 4-curve longitudinal exchange propagator and joint fitter (`Conventional15N`),
//! - Opt-in 4-operator TROSY longitudinal propagator and fitter (`Trosy15N`:
//!   `Nz^A, 2NzHz^A, Nz^B, 2NzHz^B` with `eta_z` and `rho_HH`) via scaling-and-squaring Padé `[6/6]`,
//! - Strict identifiability enforcement for the exact 1D `(k_AB/k_BA, R1_A-R1_B, eta_ratio)` gauge
//!   symmetry (`TwoStateProductOnly` / `TrosyFourOperatorProductOnly` report only `k_AB * k_BA`
//!   with separate rates set to `None`),
//! - Miloushev (2008) composite ratio `X(T)` with `denom > 3 * sigma_denom` stability cutoff,
//! - Multi-residue global shared-rate / shared-product fitting with side-by-side extra-sum-of-squares
//!   `F`-test (`R - 1` df for product-only, `2(R - 1)` df for full identifiable modes) and
//!   `Delta AICc` / `Delta BIC` homogeneity diagnostics,
//! - Weighted Arrhenius (`Ea`, `ln A`) and Eyring (`dH‡`, `dS‡`, `dG‡`) regressions with full
//!   `2x2` covariance matrices and `corr(dH‡, dS‡)`,
//! - Bimolecular `k_on = k_app / [L]` conversion with uncertainty propagation,
//! - Deterministic seeded parametric Monte Carlo confidence intervals with `eta_ratio_sd`
//!   propagation, measurability warnings (`k_ex * T_max < 0.1` or `k_ex * T_min > 3.0`),
//!   one-sided upper-limit residuals for partially censored weak cross-peaks, and full
//!   upper-bound rate censoring when a cross-peak is completely missing (never `k = 0`),
//! - Header-mapped TSV/CSV intensity table parsing (`t_mix_ms` conversion, numeric residue sort)
//!   and bounds-checked 2D plane series extraction (`Spectrum2D`).
//!
//! Provenance: Clean-room original implementation strictly from peer-reviewed literature:
//! - Farrow, N. A., Zhang, O., Forman-Kay, J. D. & Kay, L. E. (1994). "A heteronuclear correlation
//!   experiment for simultaneous determination of 15N longitudinal decay and chemical exchange rates
//!   of systems in slow equilibrium." *J. Biomol. NMR* 4(5), 727–734. `doi:10.1007/BF00404280`.
//! - Sahu, D., Clore, G. M. & Iwahara, J. (2007). "TROSY-based z-exchange spectroscopy: Application
//!   to the determination of the activation energy for intermolecular protein translocation between
//!   specific sites on different DNA molecules." *J. Am. Chem. Soc.* 129(43), 13232–13237.
//!   `doi:10.1021/ja074604f`.
//! - Miloushev, V. Z., Bahna, F., Ciatto, C., Ahlsen, G., Honig, B., Shapiro, L. & Palmer, A. G. III
//!   (2008). "Dynamic properties of a type II cadherin adhesive domain: implications for the
//!   mechanism of strand-swapping of classical cadherins." *Structure* 16(8), 1195–1205.
//! - Li, Y. & Palmer, A. G. III (2009). "TROSY-selected ZZ-exchange experiment for characterizing
//!   slow chemical exchange in large proteins." *J. Biomol. NMR* 45, 357–360.
//!   `doi:10.1007/s10858-009-9385-0`.
//! - Kloiber, K., Spitzer, R., Grutsch, S., Kreutz, C. & Tollinger, M. (2011). "Longitudinal
//!   exchange: an alternative strategy towards quantification of dynamics parameters in ZZ exchange
//!   spectroscopy." *J. Biomol. NMR* 51, 123–129. `PMC3180593`.

#![allow(clippy::needless_range_loop)]

use std::cmp::Ordering;
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::cest::expm_pade66;
use crate::metabolomics::regularized_incomplete_beta;
use crate::rng::Rng;
use crate::spectrum::Spectrum2D;

/// Ideal gas constant $R$ ($\text{J mol}^{-1}\text{ K}^{-1}$, CODATA 2018 exact).
pub const GAS_CONST_J_PER_MOL_K: f64 = 8.314_462_618;
/// Boltzmann constant $k_B$ ($\text{J K}^{-1}$, CODATA 2018 exact).
pub const BOLTZMANN_J_PER_K: f64 = 1.380_649e-23;
/// Planck constant $h$ ($\text{J s}$, CODATA 2018 exact).
pub const PLANCK_J_S: f64 = 6.626_070_15e-34;
/// Standard reference temperature ($298.15\text{ K}$).
pub const REF_TEMP_K: f64 = 298.15;

const CHI2_RED_WARN_THRESHOLD: f64 = 2.5;
const Z95: f64 = 1.959_963_984_540_054;

// ============================================================================
// Core Data Model
// ============================================================================

/// Pulse-sequence provenance recorded on every ZZ-exchange dataset and fit result.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ZzPulseSequence {
    /// Conventional HSQC-based 15N ZZ-exchange (Farrow et al., 1994).
    #[default]
    Conventional15N,
    /// TROSY-based 15N z-exchange (Sahu et al., 2007; Li & Palmer, 2009).
    Trosy15N,
}

impl ZzPulseSequence {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Conventional15N => "conventional_15n",
            Self::Trosy15N => "trosy_15n",
        }
    }

    pub fn parse_label(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "conventional" | "conventional_15n" | "hsqc" | "zz" | "farrow" => {
                Ok(Self::Conventional15N)
            }
            "trosy" | "trosy_15n" | "z-exchange" | "z_exchange" | "sahu" | "li_palmer" => {
                Ok(Self::Trosy15N)
            }
            other => Err(format!("unknown ZZ-exchange pulse sequence '{other}'")),
        }
    }
}

/// Peak assignment type in a two-site ZZ-exchange experiment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum ZzPeakKind {
    /// Auto-peak (diagonal) of state A: labeled A in `t1`, detected A in `t2`.
    AA,
    /// Auto-peak (diagonal) of state B: labeled B in `t1`, detected B in `t2`.
    BB,
    /// Exchange cross-peak A -> B: labeled A in `t1`, detected B in `t2`.
    AB,
    /// Exchange cross-peak B -> A: labeled B in `t1`, detected A in `t2`.
    BA,
}

impl ZzPeakKind {
    pub const ALL: [ZzPeakKind; 4] = [Self::AA, Self::BB, Self::AB, Self::BA];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AA => "AA",
            Self::BB => "BB",
            Self::AB => "AB",
            Self::BA => "BA",
        }
    }

    pub fn parse_label(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_uppercase().as_str() {
            "AA" | "A" | "A->A" | "A_A" => Ok(Self::AA),
            "BB" | "B" | "B->B" | "B_B" => Ok(Self::BB),
            "AB" | "A->B" | "A_B" => Ok(Self::AB),
            "BA" | "B->A" | "B_A" => Ok(Self::BA),
            other => Err(format!("unknown ZZ-exchange peak kind '{other}'")),
        }
    }
}

/// Observation status for an individual peak measurement at a mixing delay.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PeakObservationStatus {
    /// Valid resolved intensity measurement.
    #[default]
    Observed,
    /// Excluded from fitting due to spectral overlap.
    Overlapped,
    /// Peak is below the noise floor (enters as upper-limit constraint or censoring).
    MissingBelowNoise,
}

impl PeakObservationStatus {
    pub fn parse_label(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "obs" | "observed" | "ok" | "valid" => Ok(Self::Observed),
            "overlap" | "overlapped" | "excluded" => Ok(Self::Overlapped),
            "missing" | "below_noise" | "missing_below_noise" | "censored" | "nd" | "bl" => {
                Ok(Self::MissingBelowNoise)
            }
            other => Err(format!("unknown peak observation status '{other}'")),
        }
    }
}

/// Provenance tracking which exchange parameters are actually identifiable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RateIdentifiabilitySource {
    /// Full-rank 4-curve two-state fit with explicit identifiable `eta` assumption.
    FullFourCurveFit,
    /// Free `eta_ratio` with `R1_A != R1_B`: only `k_AB * k_BA` is identifiable (`k_ab`/`k_ba` are `None`).
    TwoStateProductOnly,
    /// Partially censored 4-curve fit: some cross-peak delays are `MissingBelowNoise` (bias warning).
    PartiallyCensoredFourCurve,
    /// Miloushev (2008) composite ratio `X(T)` alone: only `k_AB * k_BA` and `D` are identified.
    CompositeRatioProductOnly,
    /// Miloushev (2008) composite ratio `X(T)` combined with externally supplied equilibrium populations.
    CompositeRatioWithKnownPopulations,
    /// Full-rank 4-operator TROSY longitudinal model fit (Li & Palmer, 2009).
    TrosyFourOperatorFit,
    /// 4-operator TROSY fit with free `eta_ratio` and `R1_A != R1_B`: only `k_AB * k_BA` is identifiable.
    TrosyFourOperatorProductOnly,
    /// One or both cross-peaks completely missing/below noise: only upper-bound rate limits are reported.
    UpperBoundCensoredOnly,
}

/// Chemical-shift linkage between `AA`, `BB`, `AB`, and `BA` peaks with optional user overrides.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZzPeakLink {
    pub residue: String,
    pub aa_ppm: (f64, f64),
    pub bb_ppm: (f64, f64),
    pub override_ab_ppm: Option<(f64, f64)>,
    pub override_ba_ppm: Option<(f64, f64)>,
}

impl ZzPeakLink {
    pub fn new(residue: impl Into<String>, aa_ppm: (f64, f64), bb_ppm: (f64, f64)) -> Self {
        Self {
            residue: residue.into(),
            aa_ppm,
            bb_ppm,
            override_ab_ppm: None,
            override_ba_ppm: None,
        }
    }

    #[inline]
    pub fn suggested_ab_ppm(&self) -> (f64, f64) {
        (self.bb_ppm.0, self.aa_ppm.1)
    }

    #[inline]
    pub fn suggested_ba_ppm(&self) -> (f64, f64) {
        (self.aa_ppm.0, self.bb_ppm.1)
    }

    #[inline]
    pub fn effective_ab_ppm(&self) -> (f64, f64) {
        self.override_ab_ppm
            .unwrap_or_else(|| self.suggested_ab_ppm())
    }

    #[inline]
    pub fn effective_ba_ppm(&self) -> (f64, f64) {
        self.override_ba_ppm
            .unwrap_or_else(|| self.suggested_ba_ppm())
    }

    #[inline]
    pub fn coord_for(&self, kind: ZzPeakKind) -> (f64, f64) {
        match kind {
            ZzPeakKind::AA => self.aa_ppm,
            ZzPeakKind::BB => self.bb_ppm,
            ZzPeakKind::AB => self.effective_ab_ppm(),
            ZzPeakKind::BA => self.effective_ba_ppm(),
        }
    }

    pub fn with_overrides(mut self, ab: Option<(f64, f64)>, ba: Option<(f64, f64)>) -> Self {
        self.override_ab_ppm = ab;
        self.override_ba_ppm = ba;
        self
    }
}

/// Optional pulse-sequence coherence-transfer and evolution timing constants.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ZzTransferTimings {
    pub tau_inept_s: f64,
    pub tau_trosy_s: f64,
    pub t1_max_s: f64,
    pub r2_a_s_inv: Option<f64>,
    pub r2_b_s_inv: Option<f64>,
}

impl ZzTransferTimings {
    /// Whether non-zero timing and transverse-rate data are supplied.
    pub fn has_active_attenuation(&self) -> bool {
        let t_eff =
            self.tau_inept_s.max(0.0) + self.tau_trosy_s.max(0.0) + 0.5 * self.t1_max_s.max(0.0);
        t_eff > 0.0 && (self.r2_a_s_inv.is_some() || self.r2_b_s_inv.is_some())
    }

    /// Compute state-specific total transfer attenuation `(att_a, att_b)`.
    pub fn transfer_attenuation(&self) -> (f64, f64) {
        let t_eff =
            self.tau_inept_s.max(0.0) + self.tau_trosy_s.max(0.0) + 0.5 * self.t1_max_s.max(0.0);
        let ea = self
            .r2_a_s_inv
            .map(|r2| (-r2.max(0.0) * t_eff).exp())
            .unwrap_or(1.0);
        let eb = self
            .r2_b_s_inv
            .map(|r2| (-r2.max(0.0) * t_eff).exp())
            .unwrap_or(1.0);
        (ea, eb)
    }
}

/// Single peak intensity observation at a longitudinal mixing time `t_mix_s`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZzObservation {
    pub kind: ZzPeakKind,
    pub t_mix_s: f64,
    pub intensity: f64,
    pub sigma: f64,
    pub status: PeakObservationStatus,
}

/// Complete ZZ-exchange dataset for a single residue / spin system.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZzResidueDataset {
    pub residue: String,
    pub pulse_sequence: ZzPulseSequence,
    #[serde(default)]
    pub timings: ZzTransferTimings,
    pub observations: Vec<ZzObservation>,
}

impl ZzResidueDataset {
    pub fn t_range(&self) -> Option<(f64, f64)> {
        let mut t_min = f64::INFINITY;
        let mut t_max = f64::NEG_INFINITY;
        for obs in &self.observations {
            if obs.status != PeakObservationStatus::Overlapped && obs.t_mix_s.is_finite() {
                t_min = t_min.min(obs.t_mix_s);
                t_max = t_max.max(obs.t_mix_s);
            }
        }
        (t_min.is_finite() && t_max.is_finite()).then_some((t_min, t_max))
    }

    pub fn observed_counts(&self) -> [usize; 4] {
        let mut counts = [0usize; 4];
        for obs in &self.observations {
            if obs.status == PeakObservationStatus::Observed {
                counts[obs.kind as usize] += 1;
            }
        }
        counts
    }

    pub fn missing_counts(&self) -> [usize; 4] {
        let mut counts = [0usize; 4];
        for obs in &self.observations {
            if obs.status == PeakObservationStatus::MissingBelowNoise {
                counts[obs.kind as usize] += 1;
            }
        }
        counts
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.observations.is_empty() {
            return Err(format!("residue '{}' has no observations", self.residue));
        }
        for (i, obs) in self.observations.iter().enumerate() {
            if !obs.t_mix_s.is_finite() || obs.t_mix_s < 0.0 {
                return Err(format!(
                    "residue '{}' row {i}: mixing time must be finite and >= 0",
                    self.residue
                ));
            }
            if !obs.intensity.is_finite() {
                return Err(format!(
                    "residue '{}' row {i}: intensity must be finite",
                    self.residue
                ));
            }
            if obs.status != PeakObservationStatus::Overlapped
                && (!obs.sigma.is_finite() || obs.sigma <= 0.0)
            {
                return Err(format!(
                    "residue '{}' row {i}: sigma must be finite and > 0",
                    self.residue
                ));
            }
        }
        Ok(())
    }
}

/// Measurability-window and quality warning flags.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ZzMeasurabilityWarning {
    SlowLimit,
    FastLimit,
    CensoredCrossPeak,
    PartialCensoringBiasRisk,
    ModelMismatch,
    PoorGoodnessOfFit,
    MiloushevDenominatorCutoff,
}

// ============================================================================
// Parameterization & Configuration
// ============================================================================

/// Parameterization for state-specific transfer/linewidth efficiency factors `(eta_A, eta_B)`.
///
/// When both `R1_A != R1_B` and `eta_ratio = eta_B / eta_A` are free (`Ratio` or `Free` without
/// `m0_ref`), the 4-curve model has an exact 1D continuous gauge symmetry leaving only
/// `k_AB * k_BA`, `R1_A + k_AB`, and `R1_B + k_BA` invariant. In those modes, separate rates are
/// strictly returned as `None` (never bogus tight CIs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum EtaParameterization {
    /// Default (identifiable product-only): free `eta_ratio` and free `R1_A, R1_B`.
    /// Reports ONLY `product_rate_s2 = k_AB * k_BA`; separate `k_ab`, `k_ba`, `k_ex`, `p_b`,
    /// `r1_a`, `r1_b`, and `eta_ratio` are returned as `None`.
    #[default]
    Ratio,
    /// Fix `eta_A = 1.0`, `eta_B = eta_ratio` with optional `1-sigma` uncertainty `eta_ratio_sd`
    /// (`>= 0.0`) propagated into all fitted rate errors and Monte Carlo CIs.
    FixedRatio {
        eta_ratio: f64,
        #[serde(default)]
        eta_ratio_sd: f64,
    },
    /// Fit `eta_ratio` freely under the explicit constraint `R1_A == R1_B == R1`.
    RatioSharedR1,
    /// Farrow (1994) unit-efficiency model (`eta_A = eta_B = 1.0`, e.g., integrated volumes).
    Unit,
    /// Free `(eta_A, eta_B)` fit. When `m0_ref` is `Some((M_A0, M_B0))`, all parameters are
    /// identifiable; when `None`, falls back to product-only reporting.
    Free {
        eta_a_init: f64,
        eta_b_init: f64,
        m0_ref: Option<(f64, f64)>,
    },
}

impl EtaParameterization {
    /// Human-readable description of the exact assumption recorded on every result.
    pub fn assumption_label(self) -> String {
        match self {
            Self::Ratio => "free_ratio(unconstrained; product k_AB*k_BA only)".to_string(),
            Self::FixedRatio {
                eta_ratio,
                eta_ratio_sd,
            } => {
                if eta_ratio_sd > 0.0 {
                    format!("fixed_ratio(eta={eta_ratio:.4}+-{eta_ratio_sd:.4})")
                } else {
                    format!("fixed_ratio(eta={eta_ratio:.4}, sd=0 [exact assumed])")
                }
            }
            Self::RatioSharedR1 => {
                "shared_r1(R1_A=R1_B, free eta_ratio; CIs conditional on R1_A=R1_B)".to_string()
            }
            Self::Unit => {
                "unit_volumes(eta_A=eta_B=1.0; CIs conditional on equal efficiency)".to_string()
            }
            Self::Free {
                eta_a_init,
                eta_b_init,
                m0_ref: Some((ma, mb)),
            } => format!("free_eta_with_m0_ref(M0=({ma:.4},{mb:.4}), init=({eta_a_init:.3},{eta_b_init:.3}))"),
            Self::Free { m0_ref: None, .. } => {
                "free_eta_no_m0_ref(unconstrained; product k_AB*k_BA only)".to_string()
            }
        }
    }

    #[inline]
    pub fn is_product_only(self) -> bool {
        matches!(self, Self::Ratio | Self::Free { m0_ref: None, .. })
    }
}

/// Configuration for two-state 4-curve, TROSY 4-op, and global ZZ-exchange fitting.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZzFitConfig {
    pub eta_mode: EtaParameterization,
    pub mc_replicates: usize,
    pub seed: u64,
    pub max_iters: usize,
    pub censoring_sigma_threshold: f64,
    pub homogeneity_alpha: f64,
    pub known_population_ratio_pb_over_pa: Option<f64>,
}

impl Default for ZzFitConfig {
    fn default() -> Self {
        Self {
            eta_mode: EtaParameterization::Ratio,
            mc_replicates: 400,
            seed: 2026_0032,
            max_iters: 80,
            censoring_sigma_threshold: 3.0,
            homogeneity_alpha: 0.05,
            known_population_ratio_pb_over_pa: None,
        }
    }
}

/// Parameter estimate with finite standard error and 95% confidence interval.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZzParamEstimate {
    pub value: f64,
    pub std_err: f64,
    pub ci95_lo: f64,
    pub ci95_hi: f64,
}

impl ZzParamEstimate {
    fn from_val_se_opt(value: f64, std_err: f64) -> Option<Self> {
        if !value.is_finite() || !std_err.is_finite() || std_err < 0.0 {
            return None;
        }
        Some(Self {
            value,
            std_err,
            ci95_lo: (value - Z95 * std_err).max(0.0),
            ci95_hi: value + Z95 * std_err,
        })
    }

    fn inflate_by(&mut self, scale: f64) {
        if scale > 1.0 && scale.is_finite() {
            let new_se = self.std_err * scale;
            self.std_err = new_se;
            self.ci95_lo = (self.value - Z95 * new_se).max(0.0);
            self.ci95_hi = self.value + Z95 * new_se;
        }
    }
}

// ============================================================================
// Strict Header-Mapped Intensity Table Parser (TSV/CSV) & 2D Plane Extractor
// ============================================================================

#[derive(Clone, Copy, Debug)]
enum WideCol {
    Residue,
    TMixSec,
    TMixMs,
    Iaa,
    Ibb,
    Iab,
    Iba,
    SigAA,
    SigBB,
    SigAB,
    SigBA,
    SigShared,
    StatusAA,
    StatusBB,
    StatusAB,
    StatusBA,
    StatusShared,
}

#[derive(Clone, Copy, Debug)]
enum LongCol {
    Residue,
    Kind,
    TMixSec,
    TMixMs,
    Intensity,
    Sigma,
    Status,
}

fn parse_wide_header_col(h: &str) -> Result<WideCol, String> {
    match h.trim().to_ascii_lowercase().as_str() {
        "residue" | "res" | "seq_id" | "residue_id" | "assignment" => Ok(WideCol::Residue),
        "t_mix_s" | "t_mix" | "tmix_s" | "tmix" | "delay_s" | "delay" => Ok(WideCol::TMixSec),
        "t_mix_ms" | "tmix_ms" | "delay_ms" => Ok(WideCol::TMixMs),
        "i_aa" | "aa_intensity" | "aa" => Ok(WideCol::Iaa),
        "i_bb" | "bb_intensity" | "bb" => Ok(WideCol::Ibb),
        "i_ab" | "ab_intensity" | "ab" => Ok(WideCol::Iab),
        "i_ba" | "ba_intensity" | "ba" => Ok(WideCol::Iba),
        "sigma_aa" | "err_aa" | "s_aa" => Ok(WideCol::SigAA),
        "sigma_bb" | "err_bb" | "s_bb" => Ok(WideCol::SigBB),
        "sigma_ab" | "err_ab" | "s_ab" => Ok(WideCol::SigAB),
        "sigma_ba" | "err_ba" | "s_ba" => Ok(WideCol::SigBA),
        "sigma" | "err" | "error" | "noise" => Ok(WideCol::SigShared),
        "status_aa" | "flag_aa" => Ok(WideCol::StatusAA),
        "status_bb" | "flag_bb" => Ok(WideCol::StatusBB),
        "status_ab" | "flag_ab" => Ok(WideCol::StatusAB),
        "status_ba" | "flag_ba" => Ok(WideCol::StatusBA),
        "status" | "flag" => Ok(WideCol::StatusShared),
        other => Err(format!("unrecognized wide-format column header '{other}'")),
    }
}

fn parse_long_header_col(h: &str) -> Result<LongCol, String> {
    match h.trim().to_ascii_lowercase().as_str() {
        "residue" | "res" | "seq_id" | "residue_id" | "assignment" => Ok(LongCol::Residue),
        "kind" | "peak" | "peak_kind" | "type" => Ok(LongCol::Kind),
        "t_mix_s" | "t_mix" | "tmix_s" | "tmix" | "delay_s" | "delay" => Ok(LongCol::TMixSec),
        "t_mix_ms" | "tmix_ms" | "delay_ms" => Ok(LongCol::TMixMs),
        "intensity" | "height" | "volume" | "i" => Ok(LongCol::Intensity),
        "sigma" | "err" | "error" | "std_err" | "noise" => Ok(LongCol::Sigma),
        "status" | "flag" => Ok(LongCol::Status),
        other => Err(format!("unrecognized long-format column header '{other}'")),
    }
}

/// Extract leading/first integer sequence number for natural residue ordering (`"G9"` < `"G10"`).
fn extract_residue_num(label: &str) -> Option<i64> {
    let bytes = label.as_bytes();
    let start = bytes.iter().position(|b| b.is_ascii_digit())?;
    let neg = start > 0 && bytes[start - 1] == b'-';
    let end = bytes[start..]
        .iter()
        .position(|b| !b.is_ascii_digit())
        .map(|off| start + off)
        .unwrap_or(bytes.len());
    let val = label[start..end].parse::<i64>().ok()?;
    Some(if neg { -val } else { val })
}

fn cmp_residue_natural(a: &str, b: &str) -> Ordering {
    match (extract_residue_num(a), extract_residue_num(b)) {
        (Some(na), Some(nb)) => na.cmp(&nb).then_with(|| a.cmp(b)),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => a.cmp(b),
    }
}

fn parse_f64_col(s: &str, line: usize, name: &str) -> Result<f64, String> {
    s.parse::<f64>()
        .map_err(|_| format!("line {line}: invalid float '{s}' for column '{name}'"))
}

/// Emit an explicit warning whenever fitted rate CIs depend on an untestable efficiency or `R1`
/// equality assumption (Y3).
fn conditional_assumption_warning(eta_mode: EtaParameterization) -> Option<String> {
    match eta_mode {
        EtaParameterization::FixedRatio {
            eta_ratio_sd: 0.0, ..
        } => Some(
            "Reported CIs are conditional on an exact assumed eta_ratio (eta_ratio_sd = 0); chi2 cannot detect ratio error"
                .to_string(),
        ),
        EtaParameterization::RatioSharedR1 => Some(
            "Reported CIs are conditional on the assumed constraint R1_A = R1_B; chi2 cannot detect R1_A != R1_B (an R1 difference shifts k_AB - k_BA by the same amount)"
                .to_string(),
        ),
        EtaParameterization::Unit => Some(
            "Reported CIs are conditional on assumed unit efficiency ratio eta_A = eta_B = 1.0; chi2 cannot detect differential transfer/linewidth efficiency"
                .to_string(),
        ),
        _ => None,
    }
}

/// Parse ZZ-exchange intensity table rows from TSV or CSV text, returning both parsed datasets
/// and any parser warnings (e.g., implausibly large unitless `t_mix` or shared+per-peak status).
///
/// Columns are mapped **strictly by header name** (case-insensitive) when a header is present:
/// - Strips a leading UTF-8 BOM (`\u{feff}`).
/// - Rejects unknown headers, duplicate columns of the same role, and conflicting mixing-time
///   unit columns (`t_mix_s` + `t_mix_ms`).
/// - Wide format: when both `status` and per-peak `status_XX` are present, non-empty per-peak
///   `status_XX` strictly wins (with a warning).
/// - Accepts empty intensity cells (`""`) when the row/peak status is `MissingBelowNoise`.
/// - Converts `t_mix_ms` / `delay_ms` / `tmix_ms` to seconds (`* 1e-3`).
/// - Returned residues are sorted numerically (`"9"` / `"G9"` before `"10"` / `"G10"`).
pub fn parse_zz_intensity_table_with_warnings(
    text: &str,
    default_residue: &str,
    pulse_sequence: ZzPulseSequence,
) -> Result<(Vec<ZzResidueDataset>, Vec<String>), String> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut grouped: BTreeMap<String, Vec<ZzObservation>> = BTreeMap::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut warned_large_t = false;
    let mut delim: Option<char> = None;
    let mut wide_schema: Option<Vec<WideCol>> = None;
    let mut long_schema: Option<Vec<LongCol>> = None;
    let mut unitless_t = false;
    let mut header_checked = false;

    for (line_idx, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let d = *delim.get_or_insert_with(|| if line.contains('\t') { '\t' } else { ',' });
        let cols: Vec<&str> = line.split(d).map(str::trim).collect();

        if !header_checked {
            header_checked = true;
            let first_is_data_num = cols[0].parse::<f64>().is_ok();
            let first_is_kind = ZzPeakKind::parse_label(cols[0]).is_ok()
                && cols.get(1).is_some_and(|s| s.parse::<f64>().is_ok());
            let second_is_kind = cols
                .get(1)
                .is_some_and(|s| ZzPeakKind::parse_label(s).is_ok())
                && cols.get(2).is_some_and(|s| s.parse::<f64>().is_ok());
            let looks_header = !first_is_data_num && !first_is_kind && !second_is_kind;

            if looks_header {
                let low_all: Vec<String> = cols.iter().map(|c| c.to_ascii_lowercase()).collect();
                let is_wide = low_all.iter().any(|c| {
                    matches!(c.as_str(), "i_aa" | "aa_intensity" | "aa" | "i_bb" | "i_ab")
                });
                if is_wide {
                    let mut schema = Vec::with_capacity(cols.len());
                    let mut seen = [false; 17];
                    let mut has_t_s = false;
                    let mut has_t_ms = false;
                    let mut has_shared_status = false;
                    let mut has_peak_status = false;
                    for h in &cols {
                        let wc = parse_wide_header_col(h)?;
                        let disc = wc as usize;
                        if seen[disc] {
                            return Err(format!("duplicate wide-format column header '{h}'"));
                        }
                        seen[disc] = true;
                        match wc {
                            WideCol::TMixSec => {
                                has_t_s = true;
                                let hl = h.trim().to_ascii_lowercase();
                                if matches!(hl.as_str(), "t_mix" | "tmix" | "delay") {
                                    unitless_t = true;
                                }
                            }
                            WideCol::TMixMs => has_t_ms = true,
                            WideCol::StatusShared => has_shared_status = true,
                            WideCol::StatusAA
                            | WideCol::StatusBB
                            | WideCol::StatusAB
                            | WideCol::StatusBA => has_peak_status = true,
                            _ => {}
                        }
                        schema.push(wc);
                    }
                    if has_t_s && has_t_ms {
                        return Err(
                            "conflicting mixing-time columns: header contains both seconds and milliseconds columns"
                                .to_string(),
                        );
                    }
                    if !(has_t_s || has_t_ms) {
                        return Err(
                            "wide header must include a mixing-time column (t_mix_s or t_mix_ms)"
                                .to_string(),
                        );
                    }
                    if !(seen[WideCol::Iaa as usize]
                        && seen[WideCol::Ibb as usize]
                        && seen[WideCol::Iab as usize]
                        && seen[WideCol::Iba as usize])
                    {
                        return Err(
                            "wide header must include all four intensity columns (I_AA, I_BB, I_AB, I_BA)"
                                .to_string(),
                        );
                    }
                    if has_shared_status && has_peak_status {
                        warnings.push(
                            "wide header contains both shared 'status' and per-peak 'status_XX' columns; non-empty per-peak status takes precedence"
                                .to_string(),
                        );
                    }
                    wide_schema = Some(schema);
                } else {
                    let mut schema = Vec::with_capacity(cols.len());
                    let mut seen = [false; 7];
                    let mut has_t_s = false;
                    let mut has_t_ms = false;
                    for h in &cols {
                        let lc = parse_long_header_col(h)?;
                        let disc = lc as usize;
                        if seen[disc] {
                            return Err(format!("duplicate long-format column header '{h}'"));
                        }
                        seen[disc] = true;
                        match lc {
                            LongCol::TMixSec => {
                                has_t_s = true;
                                let hl = h.trim().to_ascii_lowercase();
                                if matches!(hl.as_str(), "t_mix" | "tmix" | "delay") {
                                    unitless_t = true;
                                }
                            }
                            LongCol::TMixMs => has_t_ms = true,
                            _ => {}
                        }
                        schema.push(lc);
                    }
                    if has_t_s && has_t_ms {
                        return Err(
                            "conflicting mixing-time columns: header contains both seconds and milliseconds columns"
                                .to_string(),
                        );
                    }
                    if !((has_t_s || has_t_ms)
                        && seen[LongCol::Kind as usize]
                        && seen[LongCol::Intensity as usize]
                        && seen[LongCol::Sigma as usize])
                    {
                        return Err(
                            "long header must include kind, t_mix_s|t_mix_ms, intensity, and sigma"
                                .to_string(),
                        );
                    }
                    long_schema = Some(schema);
                }
                continue;
            }
        }

        if let Some(schema) = &wide_schema {
            if cols.len() != schema.len() {
                return Err(format!(
                    "line {}: expected {} columns matching header, found {}",
                    line_idx + 1,
                    schema.len(),
                    cols.len()
                ));
            }
            let mut residue = default_residue.to_string();
            let mut t_mix_s: Option<f64> = None;
            let mut raw_intens = [""; 4];
            let mut sigmas = [f64::NAN; 4];
            let mut sig_shared: Option<f64> = None;
            let mut peak_statuses: [Option<PeakObservationStatus>; 4] = [None; 4];
            let mut st_shared: Option<PeakObservationStatus> = None;
            for (ci, col_kind) in schema.iter().enumerate() {
                match col_kind {
                    WideCol::Residue => residue = cols[ci].to_string(),
                    WideCol::TMixSec => {
                        t_mix_s = Some(parse_f64_col(cols[ci], line_idx + 1, "t_mix_s")?);
                    }
                    WideCol::TMixMs => {
                        t_mix_s = Some(parse_f64_col(cols[ci], line_idx + 1, "t_mix_ms")? * 1.0e-3);
                    }
                    WideCol::Iaa => raw_intens[0] = cols[ci],
                    WideCol::Ibb => raw_intens[1] = cols[ci],
                    WideCol::Iab => raw_intens[2] = cols[ci],
                    WideCol::Iba => raw_intens[3] = cols[ci],
                    WideCol::SigAA => {
                        sigmas[0] = parse_f64_col(cols[ci], line_idx + 1, "sigma_AA")?
                    }
                    WideCol::SigBB => {
                        sigmas[1] = parse_f64_col(cols[ci], line_idx + 1, "sigma_BB")?
                    }
                    WideCol::SigAB => {
                        sigmas[2] = parse_f64_col(cols[ci], line_idx + 1, "sigma_AB")?
                    }
                    WideCol::SigBA => {
                        sigmas[3] = parse_f64_col(cols[ci], line_idx + 1, "sigma_BA")?
                    }
                    WideCol::SigShared => {
                        sig_shared = Some(parse_f64_col(cols[ci], line_idx + 1, "sigma")?);
                    }
                    WideCol::StatusAA => {
                        if !cols[ci].is_empty() {
                            peak_statuses[0] = Some(PeakObservationStatus::parse_label(cols[ci])?);
                        }
                    }
                    WideCol::StatusBB => {
                        if !cols[ci].is_empty() {
                            peak_statuses[1] = Some(PeakObservationStatus::parse_label(cols[ci])?);
                        }
                    }
                    WideCol::StatusAB => {
                        if !cols[ci].is_empty() {
                            peak_statuses[2] = Some(PeakObservationStatus::parse_label(cols[ci])?);
                        }
                    }
                    WideCol::StatusBA => {
                        if !cols[ci].is_empty() {
                            peak_statuses[3] = Some(PeakObservationStatus::parse_label(cols[ci])?);
                        }
                    }
                    WideCol::StatusShared => {
                        if !cols[ci].is_empty() {
                            st_shared = Some(PeakObservationStatus::parse_label(cols[ci])?);
                        }
                    }
                }
            }
            let t = t_mix_s.ok_or_else(|| format!("line {}: missing mixing time", line_idx + 1))?;
            if unitless_t && t > 10.0 && !warned_large_t {
                warned_large_t = true;
                warnings.push(format!(
                    "unitless mixing-time value {t} (> 10.0) interpreted as seconds; use 't_mix_ms' if values are milliseconds"
                ));
            }
            let entry = grouped.entry(residue).or_default();
            for (k_i, kind) in ZzPeakKind::ALL.into_iter().enumerate() {
                let st = peak_statuses[k_i]
                    .or(st_shared)
                    .unwrap_or(PeakObservationStatus::Observed);
                let intensity = if raw_intens[k_i].is_empty()
                    && st == PeakObservationStatus::MissingBelowNoise
                {
                    0.0
                } else {
                    parse_f64_col(raw_intens[k_i], line_idx + 1, kind.as_str())?
                };
                let s = if sigmas[k_i].is_finite() {
                    sigmas[k_i]
                } else {
                    sig_shared.ok_or_else(|| {
                        format!("line {}: missing sigma for {}", line_idx + 1, kind.as_str())
                    })?
                };
                entry.push(ZzObservation {
                    kind,
                    t_mix_s: t,
                    intensity,
                    sigma: s,
                    status: st,
                });
            }
        } else if let Some(schema) = &long_schema {
            if cols.len() != schema.len() {
                return Err(format!(
                    "line {}: expected {} columns matching header, found {}",
                    line_idx + 1,
                    schema.len(),
                    cols.len()
                ));
            }
            let mut residue = default_residue.to_string();
            let mut kind = None;
            let mut t_mix_s = None;
            let mut raw_intensity: Option<&str> = None;
            let mut sigma = None;
            let mut status = PeakObservationStatus::Observed;
            for (ci, col_kind) in schema.iter().enumerate() {
                match col_kind {
                    LongCol::Residue => residue = cols[ci].to_string(),
                    LongCol::Kind => {
                        kind = Some(
                            ZzPeakKind::parse_label(cols[ci])
                                .map_err(|e| format!("line {}: {e}", line_idx + 1))?,
                        );
                    }
                    LongCol::TMixSec => {
                        t_mix_s = Some(parse_f64_col(cols[ci], line_idx + 1, "t_mix_s")?);
                    }
                    LongCol::TMixMs => {
                        t_mix_s = Some(parse_f64_col(cols[ci], line_idx + 1, "t_mix_ms")? * 1.0e-3);
                    }
                    LongCol::Intensity => raw_intensity = Some(cols[ci]),
                    LongCol::Sigma => {
                        sigma = Some(parse_f64_col(cols[ci], line_idx + 1, "sigma")?);
                    }
                    LongCol::Status => {
                        status = PeakObservationStatus::parse_label(cols[ci])
                            .map_err(|e| format!("line {}: {e}", line_idx + 1))?;
                    }
                }
            }
            let t = t_mix_s.ok_or_else(|| format!("line {}: missing mixing time", line_idx + 1))?;
            if unitless_t && t > 10.0 && !warned_large_t {
                warned_large_t = true;
                warnings.push(format!(
                    "unitless mixing-time value {t} (> 10.0) interpreted as seconds; use 't_mix_ms' if values are milliseconds"
                ));
            }
            let raw_i =
                raw_intensity.ok_or_else(|| format!("line {}: missing intensity", line_idx + 1))?;
            let intensity =
                if raw_i.is_empty() && status == PeakObservationStatus::MissingBelowNoise {
                    0.0
                } else {
                    parse_f64_col(raw_i, line_idx + 1, "intensity")?
                };
            grouped.entry(residue).or_default().push(ZzObservation {
                kind: kind.ok_or_else(|| format!("line {}: missing kind", line_idx + 1))?,
                t_mix_s: t,
                intensity,
                sigma: sigma.ok_or_else(|| format!("line {}: missing sigma", line_idx + 1))?,
                status,
            });
        } else {
            let has_res = ZzPeakKind::parse_label(cols[0]).is_err();
            let offset = usize::from(has_res);
            if cols.len() < offset + 4 {
                return Err(format!(
                    "line {}: headerless long format requires >= {} columns, found {}",
                    line_idx + 1,
                    offset + 4,
                    cols.len()
                ));
            }
            let residue = if has_res {
                cols[0].to_string()
            } else {
                default_residue.to_string()
            };
            let kind = ZzPeakKind::parse_label(cols[offset])
                .map_err(|e| format!("line {}: {e}", line_idx + 1))?;
            let t_mix_s = parse_f64_col(cols[offset + 1], line_idx + 1, "t_mix_s")?;
            let status = if cols.len() > offset + 4 {
                PeakObservationStatus::parse_label(cols[offset + 4])
                    .map_err(|e| format!("line {}: {e}", line_idx + 1))?
            } else {
                PeakObservationStatus::Observed
            };
            let intensity = if cols[offset + 2].is_empty()
                && status == PeakObservationStatus::MissingBelowNoise
            {
                0.0
            } else {
                parse_f64_col(cols[offset + 2], line_idx + 1, "intensity")?
            };
            let sigma = parse_f64_col(cols[offset + 3], line_idx + 1, "sigma")?;
            grouped.entry(residue).or_default().push(ZzObservation {
                kind,
                t_mix_s,
                intensity,
                sigma,
                status,
            });
        }
    }

    if grouped.is_empty() {
        return Err("ZZ-exchange intensity table contains no data rows".to_string());
    }
    let mut out = Vec::with_capacity(grouped.len());
    for (residue, observations) in grouped {
        let ds = ZzResidueDataset {
            residue,
            pulse_sequence,
            timings: ZzTransferTimings::default(),
            observations,
        };
        ds.validate()?;
        out.push(ds);
    }
    out.sort_by(|a, b| cmp_residue_natural(&a.residue, &b.residue));
    Ok((out, warnings))
}

/// Parse ZZ-exchange intensity table rows from TSV or CSV text (convenience wrapper).
pub fn parse_zz_intensity_table(
    text: &str,
    default_residue: &str,
    pulse_sequence: ZzPulseSequence,
) -> Result<Vec<ZzResidueDataset>, String> {
    parse_zz_intensity_table_with_warnings(text, default_residue, pulse_sequence).map(|(ds, _)| ds)
}

/// Bilinearly sample a 2D spectrum at `(h_ppm, n_ppm)`.
///
/// Returns `Err(...)` whenever the requested coordinate lies outside the spectrum axis bounds
/// (never clamps silently to the spectrum edge).
pub fn sample_spectrum_2d_bilinear(
    spec: &Spectrum2D,
    h_ppm: f64,
    n_ppm: f64,
) -> Result<f64, String> {
    let nx = spec.nx();
    let ny = spec.ny();
    if nx == 0 || ny == 0 {
        return Err("empty 2D spectrum".to_string());
    }
    let fx = spec.axis_x.ppm_to_index(h_ppm);
    let fy = spec.axis_y.ppm_to_index(n_ppm);
    if !fx.is_finite() || !fy.is_finite() {
        return Err("non-finite coordinate in spectrum sampling".to_string());
    }
    if fx < 0.0 || fx > (nx - 1) as f64 || fy < 0.0 || fy > (ny - 1) as f64 {
        return Err(format!(
            "peak coordinate ({h_ppm:.4}, {n_ppm:.4}) ppm is outside spectrum bounds (1H: [{:.4}, {:.4}], 15N: [{:.4}, {:.4}])",
            spec.axis_x.min_ppm(),
            spec.axis_x.max_ppm(),
            spec.axis_y.min_ppm(),
            spec.axis_y.max_ppm(),
        ));
    }
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let tx = fx - x0 as f64;
    let ty = fy - y0 as f64;

    let v00 = spec.get(x0, y0) as f64;
    let v10 = spec.get(x1, y0) as f64;
    let v01 = spec.get(x0, y1) as f64;
    let v11 = spec.get(x1, y1) as f64;
    Ok((1.0 - tx) * (1.0 - ty) * v00
        + tx * (1.0 - ty) * v10
        + (1.0 - tx) * ty * v01
        + tx * ty * v11)
}

/// Extract a [`ZzResidueDataset`] from a stack of 2D planes and matching mixing times.
pub fn extract_zz_dataset_from_planes(
    planes: &[Spectrum2D],
    mixing_times_s: &[f64],
    plane_noise: &[f64],
    link: &ZzPeakLink,
    pulse_sequence: ZzPulseSequence,
    timings: ZzTransferTimings,
    below_noise_sigma_mult: Option<f64>,
) -> Result<ZzResidueDataset, String> {
    if planes.is_empty() {
        return Err("plane series is empty".to_string());
    }
    if planes.len() != mixing_times_s.len() || planes.len() != plane_noise.len() {
        return Err(format!(
            "mismatched lengths: {} planes, {} delays, {} noise values",
            planes.len(),
            mixing_times_s.len(),
            plane_noise.len()
        ));
    }
    let mut observations = Vec::with_capacity(planes.len() * 4);
    for (pi, spec) in planes.iter().enumerate() {
        let t_mix_s = mixing_times_s[pi];
        let sigma = plane_noise[pi];
        for kind in ZzPeakKind::ALL {
            let (h_ppm, n_ppm) = link.coord_for(kind);
            let intensity = sample_spectrum_2d_bilinear(spec, h_ppm, n_ppm)?;
            let status = match below_noise_sigma_mult {
                Some(mult)
                    if matches!(kind, ZzPeakKind::AB | ZzPeakKind::BA)
                        && intensity.abs() < mult * sigma =>
                {
                    PeakObservationStatus::MissingBelowNoise
                }
                _ => PeakObservationStatus::Observed,
            };
            observations.push(ZzObservation {
                kind,
                t_mix_s,
                intensity,
                sigma,
                status,
            });
        }
    }
    let ds = ZzResidueDataset {
        residue: link.residue.clone(),
        pulse_sequence,
        timings,
        observations,
    };
    ds.validate()?;
    Ok(ds)
}

// ============================================================================
// Two-State 4-Curve Forward Model (Farrow 1994)
// ============================================================================

/// Parameters for the standard two-state 4-curve longitudinal exchange model.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TwoStateZzParams {
    pub k_ab: f64,
    pub k_ba: f64,
    pub r1_a: f64,
    pub r1_b: f64,
    pub m_a0: f64,
    pub m_b0: f64,
    pub eta_a: f64,
    pub eta_b: f64,
}

impl TwoStateZzParams {
    #[inline]
    pub fn k_ex(&self) -> f64 {
        self.k_ab + self.k_ba
    }
    #[inline]
    pub fn p_b(&self) -> f64 {
        let kex = self.k_ex();
        if kex > 0.0 {
            self.k_ab / kex
        } else {
            0.0
        }
    }
    #[inline]
    pub fn eta_ratio(&self) -> f64 {
        if self.eta_a > 0.0 {
            self.eta_b / self.eta_a
        } else {
            f64::NAN
        }
    }
}

/// Numerically stable closed-form `exp(L_2 * T)` for the two-state longitudinal matrix
/// `L_2 = [[-(R1_A + k_AB), k_BA], [k_AB, -(R1_B + k_BA)]]`.
#[inline]
pub fn expm_two_state_2x2(k_ab: f64, k_ba: f64, r1_a: f64, r1_b: f64, t: f64) -> [[f64; 2]; 2] {
    let a = r1_a + k_ab;
    let b = r1_b + k_ba;
    let sigma = 0.5 * (a + b);
    let delta = a - b;
    let d = (delta * delta + 4.0 * k_ab * k_ba).sqrt();
    let half_d = 0.5 * d;
    let dt = d * t;
    let denom = sigma + half_d;
    let lambda_plus = if denom > 0.0 {
        -(r1_a * r1_b + r1_a * k_ba + r1_b * k_ab) / denom
    } else {
        0.0
    };
    let e_plus = (lambda_plus * t).exp();
    let cosh_s = 0.5 * (1.0 + (-dt).exp());
    let s_t = if dt > 1.0e-6 {
        -(-dt).exp_m1() / d
    } else {
        t * (1.0 - dt * (0.5 - dt * (1.0 / 6.0 - dt * (1.0 / 24.0 - dt / 120.0))))
    };
    let e_aa = e_plus * (cosh_s - 0.5 * delta * s_t);
    let e_bb = e_plus * (cosh_s + 0.5 * delta * s_t);
    let e_ba = e_plus * k_ab * s_t;
    let e_ab = e_plus * k_ba * s_t;
    [[e_aa, e_ab], [e_ba, e_bb]]
}

/// Evaluate `[I_AA, I_BB, I_AB, I_BA]` in the exact full-rank 6-parameter gauge-invariant family
/// `(a, b, prod, alpha, c_aa, c_bb)` where `a = R1_A + k_AB`, `b = R1_B + k_BA`,
/// `prod = k_AB * k_BA`, `alpha = eta_ratio * k_AB`, `c_aa = M_A0`, `c_bb = M_B0 * eta_ratio`.
#[inline]
fn predict_invariant_4curve(
    a: f64,
    b: f64,
    prod: f64,
    alpha: f64,
    c_aa: f64,
    c_bb: f64,
    t: f64,
) -> [f64; 4] {
    let sigma = 0.5 * (a + b);
    let delta = a - b;
    let d = (delta * delta + 4.0 * prod).sqrt();
    let half_d = 0.5 * d;
    let dt = d * t;
    let e_plus = ((-sigma + half_d) * t).exp();
    let cosh_s = 0.5 * (1.0 + (-dt).exp());
    let s_t = if dt > 1.0e-6 {
        -(-dt).exp_m1() / d
    } else {
        t * (1.0 - dt * (0.5 - dt * (1.0 / 6.0 - dt * (1.0 / 24.0 - dt / 120.0))))
    };
    let i_aa = c_aa * e_plus * (cosh_s - 0.5 * delta * s_t);
    let i_bb = c_bb * e_plus * (cosh_s + 0.5 * delta * s_t);
    let i_ab = c_aa * alpha * e_plus * s_t;
    let i_ba = c_bb * (prod / alpha) * e_plus * s_t;
    [i_aa, i_bb, i_ab, i_ba]
}

#[inline]
pub fn predict_four_curve(p: &TwoStateZzParams, t: f64) -> [f64; 4] {
    let e = expm_two_state_2x2(p.k_ab, p.k_ba, p.r1_a, p.r1_b, t);
    [
        p.eta_a * p.m_a0 * e[0][0],
        p.eta_b * p.m_b0 * e[1][1],
        p.eta_b * p.m_a0 * e[1][0],
        p.eta_a * p.m_b0 * e[0][1],
    ]
}

#[inline]
pub fn predict_peak_intensity(p: &TwoStateZzParams, kind: ZzPeakKind, t: f64) -> f64 {
    predict_four_curve(p, t)[kind as usize]
}

// ============================================================================
// Four-Operator TROSY Longitudinal Model (Li & Palmer 2009; Sahu et al. 2007)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrosyFourOpParams {
    pub k_ab: f64,
    pub k_ba: f64,
    pub r1_a: f64,
    pub r1_b: f64,
    pub eta_z_a: f64,
    pub eta_z_b: f64,
    pub rho_hh_a: f64,
    pub rho_hh_b: f64,
    pub m_a0: f64,
    pub m_b0: f64,
    pub eta_a: f64,
    pub eta_b: f64,
    pub prep_weights_a: [f64; 2],
    pub prep_weights_b: [f64; 2],
    pub detect_weights_a: [f64; 2],
    pub detect_weights_b: [f64; 2],
}

impl TrosyFourOpParams {
    #[allow(clippy::too_many_arguments)]
    pub fn trosy_defaults(
        k_ab: f64,
        k_ba: f64,
        r1_a: f64,
        r1_b: f64,
        eta_z_a: f64,
        eta_z_b: f64,
        rho_hh_a: f64,
        rho_hh_b: f64,
        m_a0: f64,
        m_b0: f64,
        eta_ratio: f64,
    ) -> Self {
        Self {
            k_ab,
            k_ba,
            r1_a,
            r1_b,
            eta_z_a,
            eta_z_b,
            rho_hh_a,
            rho_hh_b,
            m_a0,
            m_b0,
            eta_a: 1.0,
            eta_b: eta_ratio,
            prep_weights_a: [0.5, 0.5],
            prep_weights_b: [0.5, 0.5],
            detect_weights_a: [1.0, 1.0],
            detect_weights_b: [1.0, 1.0],
        }
    }

    pub fn rate_matrix(&self) -> [[f64; 4]; 4] {
        [
            [-(self.r1_a + self.k_ab), -self.eta_z_a, self.k_ba, 0.0],
            [
                -self.eta_z_a,
                -(self.r1_a + self.rho_hh_a + self.k_ab),
                0.0,
                self.k_ba,
            ],
            [self.k_ab, 0.0, -(self.r1_b + self.k_ba), -self.eta_z_b],
            [
                0.0,
                self.k_ab,
                -self.eta_z_b,
                -(self.r1_b + self.rho_hh_b + self.k_ba),
            ],
        ]
    }
}

pub fn expm_trosy_4x4(p: &TrosyFourOpParams, t: f64) -> Result<[[f64; 4]; 4], String> {
    let l4 = p.rate_matrix();
    let mut scaled = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            scaled[i][j] = l4[i][j] * t;
        }
    }
    expm_pade66(&scaled)
}

pub fn predict_trosy_four_op(
    p: &TrosyFourOpParams,
    t: f64,
    timings: &ZzTransferTimings,
) -> Result<[f64; 4], String> {
    let e = expm_trosy_4x4(p, t)?;
    let (att_a, att_b) = timings.transfer_attenuation();
    let pa = att_a.sqrt();
    let pb = att_b.sqrt();
    let proj = |row0: usize, col0: usize, w_out: [f64; 2], w_in: [f64; 2]| -> f64 {
        w_out[0] * (e[row0][col0] * w_in[0] + e[row0][col0 + 1] * w_in[1])
            + w_out[1] * (e[row0 + 1][col0] * w_in[0] + e[row0 + 1][col0 + 1] * w_in[1])
    };
    let i_aa = p.eta_a * (pa * pa) * p.m_a0 * proj(0, 0, p.detect_weights_a, p.prep_weights_a);
    let i_ab = p.eta_b * (pa * pb) * p.m_a0 * proj(2, 0, p.detect_weights_b, p.prep_weights_a);
    let i_bb = p.eta_b * (pb * pb) * p.m_b0 * proj(2, 2, p.detect_weights_b, p.prep_weights_b);
    let i_ba = p.eta_a * (pb * pa) * p.m_b0 * proj(0, 2, p.detect_weights_a, p.prep_weights_b);
    Ok([i_aa, i_bb, i_ab, i_ba])
}

/// Result of fitting the opt-in 4-operator TROSY longitudinal model.
///
/// **Identifiability note (`per_state_cross_relax = true`):** Independent per-state
/// `(eta_z, rho_HH)` parameters are frequently underdetermined on standard delay grids (in
/// simulation, ~22–24/60 runs lack finite error bars and 6–12/60 fail to converge). The shared
/// relaxation form (`per_state_cross_relax = false`) is recommended as default.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrosyFourOpFitResult {
    pub residue: String,
    pub pulse_sequence: ZzPulseSequence,
    pub identifiability: RateIdentifiabilitySource,
    pub eta_assumption: String,
    /// Internal gauge-fixed parameters for curve evaluation; `None` for upper-bound censored
    /// results so JSON serialization never emits `NaN`/`Inf`.
    pub params: Option<TrosyFourOpParams>,
    /// `None` when unidentifiable (`UpperBoundCensoredOnly` or `TrosyFourOperatorProductOnly`).
    pub k_ab: Option<ZzParamEstimate>,
    /// `None` when unidentifiable (`UpperBoundCensoredOnly` or `TrosyFourOperatorProductOnly`).
    pub k_ba: Option<ZzParamEstimate>,
    /// `None` when unidentifiable.
    pub k_ex: Option<ZzParamEstimate>,
    /// `None` when unidentifiable.
    pub p_b: Option<ZzParamEstimate>,
    /// Identifiable product `k_AB * k_BA` (`s^-2`).
    pub product_rate_s2: Option<ZzParamEstimate>,
    pub censoring: Option<ZzUpperBoundResult>,
    pub chi2: f64,
    pub chi2_red: f64,
    pub dof: usize,
    pub aicc: f64,
    pub bic: f64,
    pub ci_reliable: bool,
    pub converged: bool,
    pub measurability_flags: Vec<ZzMeasurabilityWarning>,
    pub warnings: Vec<String>,
}

/// Fit the 4-operator TROSY longitudinal model (`Nz^A, 2NzHz^A, Nz^B, 2NzHz^B`).
///
/// Note: `per_state_cross_relax = true` fits separate `(eta_z, rho_HH)` per state, which is
/// frequently underdetermined (~22–24/60 runs lack error bars and 6–12/60 fail to converge in
/// simulation); `per_state_cross_relax = false` (shared cross-relaxation) is recommended.
pub fn fit_trosy_four_operator(
    dataset: &ZzResidueDataset,
    cfg: &ZzFitConfig,
    per_state_cross_relax: bool,
) -> Result<TrosyFourOpFitResult, String> {
    dataset.validate()?;
    let counts = dataset.observed_counts();
    let miss = dataset.missing_counts();
    let ab_all_missing = counts[ZzPeakKind::AB as usize] == 0 && miss[ZzPeakKind::AB as usize] > 0;
    let ba_all_missing = counts[ZzPeakKind::BA as usize] == 0 && miss[ZzPeakKind::BA as usize] > 0;
    // Z6 + Y2: Upper-bound censoring path with params = None (never k = 0, never NaN in JSON).
    if ab_all_missing || ba_all_missing {
        let cens = estimate_missing_cross_peak_upper_bound(dataset, cfg.censoring_sigma_threshold)?;
        let mut flags = vec![ZzMeasurabilityWarning::CensoredCrossPeak];
        let mut warnings = cens.warnings.clone();
        if let (Some(ua), Some(ub)) = (cens.k_ab_upper_s_inv, cens.k_ba_upper_s_inv) {
            check_measurability(ua + ub, dataset.t_range(), &mut flags, &mut warnings);
        }
        return Ok(TrosyFourOpFitResult {
            residue: dataset.residue.clone(),
            pulse_sequence: dataset.pulse_sequence,
            identifiability: RateIdentifiabilitySource::UpperBoundCensoredOnly,
            eta_assumption: cfg.eta_mode.assumption_label(),
            params: None,
            k_ab: None,
            k_ba: None,
            k_ex: None,
            p_b: None,
            product_rate_s2: None,
            warnings,
            censoring: Some(cens),
            chi2: 0.0,
            chi2_red: 0.0,
            dof: 0,
            aicc: 0.0,
            bic: 0.0,
            ci_reliable: false,
            converged: false,
            measurability_flags: flags,
        });
    }

    // Smaller #4: Normalize intensities & sigmas by max(|intensity|) before fitting so 1e9-scaled
    // data converges identically to 1.0-scaled data.
    let i_scale = dataset
        .observations
        .iter()
        .filter(|o| o.status != PeakObservationStatus::Overlapped)
        .map(|o| o.intensity.abs())
        .fold(0.0_f64, f64::max);
    let i_scale = if i_scale.is_finite() && i_scale > 0.0 {
        i_scale
    } else {
        1.0
    };
    let scaled_obs: Vec<ZzObservation> = dataset
        .observations
        .iter()
        .copied()
        .map(|mut o| {
            o.intensity /= i_scale;
            o.sigma /= i_scale;
            o
        })
        .collect();
    let scaled_ds = ZzResidueDataset {
        residue: dataset.residue.clone(),
        pulse_sequence: dataset.pulse_sequence,
        timings: dataset.timings,
        observations: scaled_obs,
    };

    let init = fit_four_curve(&scaled_ds, cfg)?;
    let init_params = init
        .params
        .ok_or_else(|| "two-state initializer produced no parameters".to_string())?;
    let obs: Vec<ZzObservation> = scaled_ds
        .observations
        .iter()
        .copied()
        .filter(|o| o.status != PeakObservationStatus::Overlapped)
        .collect();
    let has_partial_censor = obs
        .iter()
        .any(|o| o.status == PeakObservationStatus::MissingBelowNoise);

    let product_only = cfg.eta_mode.is_product_only();
    let timings = dataset.timings;
    let thresh = cfg.censoring_sigma_threshold;

    let per_state_warning = if per_state_cross_relax {
        Some(
            "per_state_cross_relax=true fits separate (eta_z, rho_HH) per state; often underdetermined (10-22/60 runs may lack error bars or fail to converge); shared relaxation is recommended"
                .to_string(),
        )
    } else {
        None
    };

    // X1: In product-only mode, fit in the exact full-rank gauge-invariant 4-operator basis
    // `[ln_a, ln_b, ln_prod, ln_alpha, c_aa, c_bb, eta_z_a, rho_hh_a, (eta_z_b, rho_hh_b)]`
    // via similarity transform `T = diag(1, 1, eta_ratio, eta_ratio)`. Zero singularity!
    if product_only {
        let n_params = if per_state_cross_relax { 10 } else { 8 };
        if obs.len() <= n_params {
            return Err(format!(
                "TROSY 4-operator fit needs > {n_params} observations, found {}",
                obs.len()
            ));
        }
        let a0 = (init_params.r1_a + init_params.k_ab).max(1.0e-3);
        let b0 = (init_params.r1_b + init_params.k_ba).max(1.0e-3);
        let prod0 = (init_params.k_ab * init_params.k_ba).max(1.0e-8);
        let alpha0 = (init_params.eta_ratio() * init_params.k_ab).max(1.0e-6);
        let c_aa0 = (init_params.eta_a * init_params.m_a0).max(1.0e-12);
        let c_bb0 = (init_params.eta_b * init_params.m_b0).max(1.0e-12);
        let mut x = vec![
            a0.ln(),
            b0.ln(),
            prod0.ln(),
            alpha0.ln(),
            c_aa0,
            c_bb0,
            -0.1,
            0.5,
        ];
        if per_state_cross_relax {
            x.push(-0.1);
            x.push(0.5);
        }
        let (att_a, att_b) = timings.transfer_attenuation();
        let pa = att_a.sqrt();
        let pb = att_b.sqrt();

        let (x_opt, chi2, jtj, converged) = run_lm(&x, obs.len(), cfg.max_iters, |v, out| {
            let a = v[0].clamp(-8.0, 5.0).exp();
            let b = v[1].clamp(-8.0, 5.0).exp();
            let prod = v[2].clamp(-16.0, 10.0).exp();
            let alpha = v[3].clamp(-12.0, 8.0).exp();
            let beta = prod / alpha;
            let c_aa = v[4].max(1.0e-12);
            let c_bb = v[5].max(1.0e-12);
            let eta_z_a = v[6].clamp(-10.0, 10.0);
            let rho_hh_a = v[7].clamp(0.0, 30.0);
            let (eta_z_b, rho_hh_b) = if per_state_cross_relax {
                (v[8].clamp(-10.0, 10.0), v[9].clamp(0.0, 30.0))
            } else {
                (eta_z_a, rho_hh_a)
            };
            let l4 = [
                [-a, -eta_z_a, beta, 0.0],
                [-eta_z_a, -(a + rho_hh_a), 0.0, beta],
                [alpha, 0.0, -b, -eta_z_b],
                [0.0, alpha, -eta_z_b, -(b + rho_hh_b)],
            ];
            let mut c2 = 0.0;
            for (i, o) in obs.iter().enumerate() {
                let mut scaled = [[0.0; 4]; 4];
                for r_i in 0..4 {
                    for c_j in 0..4 {
                        scaled[r_i][c_j] = l4[r_i][c_j] * o.t_mix_s;
                    }
                }
                let e = expm_pade66(&scaled)?;
                let proj = |r0: usize, c0: usize| -> f64 {
                    0.5 * (e[r0][c0] + e[r0][c0 + 1] + e[r0 + 1][c0] + e[r0 + 1][c0 + 1])
                };
                let pred = match o.kind {
                    ZzPeakKind::AA => (pa * pa) * c_aa * proj(0, 0),
                    ZzPeakKind::BB => (pb * pb) * c_bb * proj(2, 2),
                    ZzPeakKind::AB => (pa * pb) * c_aa * proj(2, 0),
                    ZzPeakKind::BA => (pb * pa) * c_bb * proj(0, 2),
                };
                let r = obs_residual(o, pred, thresh);
                out[i] = r;
                c2 += r * r;
            }
            Ok(c2)
        })?;

        let a = x_opt[0].clamp(-8.0, 5.0).exp();
        let b = x_opt[1].clamp(-8.0, 5.0).exp();
        let prod = x_opt[2].clamp(-16.0, 10.0).exp();
        let alpha = x_opt[3].clamp(-12.0, 8.0).exp();
        let c_aa = x_opt[4].max(1.0e-12);
        let c_bb = x_opt[5].max(1.0e-12);
        let eta_z_a = x_opt[6].clamp(-10.0, 10.0);
        let rho_hh_a = x_opt[7].clamp(0.0, 30.0);
        let (eta_z_b, rho_hh_b) = if per_state_cross_relax {
            (x_opt[8].clamp(-10.0, 10.0), x_opt[9].clamp(0.0, 30.0))
        } else {
            (eta_z_a, rho_hh_a)
        };
        let rep = representative_from_invariants(a, b, prod, alpha, c_aa, c_bb);
        let p_opt = TrosyFourOpParams::trosy_defaults(
            rep.k_ab,
            rep.k_ba,
            rep.r1_a,
            rep.r1_b,
            eta_z_a,
            eta_z_b,
            rho_hh_a,
            rho_hh_b,
            rep.m_a0 * i_scale,
            rep.m_b0 * i_scale,
            rep.eta_ratio(),
        );
        let dof = obs.len().saturating_sub(n_params);
        let chi2_red = if dof > 0 { chi2 / dof as f64 } else { 0.0 };
        let poor_gof = dof > 0 && chi2_red > CHI2_RED_WARN_THRESHOLD;
        let ci_inflate = if poor_gof { chi2_red.sqrt() } else { 1.0 };
        let mut warnings = Vec::new();
        let mut flags = Vec::new();
        if let Some(ref pw) = per_state_warning {
            warnings.push(pw.clone());
        }
        let cov = invert_sym_mat(&jtj);
        let mut prod_est = cov.as_ref().and_then(|c| {
            let v = c[2][2];
            (v.is_finite() && v > 0.0)
                .then(|| ZzParamEstimate::from_val_se_opt(prod, prod * v.sqrt()))
                .flatten()
        });
        // Z8: When rho_HH hits its lower bound 0.0 and covariance collapses, fix rho_HH = 0
        // and compute a valid finite SE for the remaining parameters (including product_rate_s2).
        if prod_est.is_none()
            && (rho_hh_a <= 1.0e-3 || (per_state_cross_relax && rho_hh_b <= 1.0e-3))
        {
            let keep_idx: Vec<usize> = (0..x_opt.len())
                .filter(|&k| {
                    !(k == 7 && rho_hh_a <= 1.0e-3)
                        && !(per_state_cross_relax && k == 9 && rho_hh_b <= 1.0e-3)
                })
                .collect();
            let sub_n = keep_idx.len();
            let mut sub_jtj = vec![vec![0.0; sub_n]; sub_n];
            for (si, &ri) in keep_idx.iter().enumerate() {
                for (sj, &rj) in keep_idx.iter().enumerate() {
                    sub_jtj[si][sj] = jtj[ri][rj];
                }
            }
            if let Some(scov) = invert_sym_mat(&sub_jtj) {
                if let Some(prod_pos) = keep_idx.iter().position(|&k| k == 2) {
                    let v = scov[prod_pos][prod_pos];
                    if v.is_finite() && v > 0.0 {
                        prod_est = ZzParamEstimate::from_val_se_opt(prod, prod * v.sqrt());
                        warnings.push(
                            "Boundary constraint: rho_HH reached 0.0 s^-1 and was fixed at the bound to compute conditional error bars"
                                .to_string(),
                        );
                    }
                }
            }
        }
        if poor_gof {
            if let Some(ref mut pe) = prod_est {
                pe.inflate_by(ci_inflate);
            }
        }
        if dataset.pulse_sequence != ZzPulseSequence::Trosy15N {
            flags.push(ZzMeasurabilityWarning::ModelMismatch);
            warnings.push(
                "4-operator TROSY model applied to dataset not tagged as trosy_15n".to_string(),
            );
        }
        if has_partial_censor {
            flags.push(ZzMeasurabilityWarning::PartialCensoringBiasRisk);
            warnings.push(
                "Partial missing_below_noise cross-peak delays included as one-sided upper limits; verify potential censoring bias"
                    .to_string(),
            );
        }
        if !converged {
            warnings.push("TROSY 4-operator optimizer did not converge cleanly".to_string());
        }
        if poor_gof {
            flags.push(ZzMeasurabilityWarning::PoorGoodnessOfFit);
            warnings.push(format!(
                "Poor goodness-of-fit warning: chi2/dof = {chi2_red:.2} > {CHI2_RED_WARN_THRESHOLD:.1}; CIs marked unreliable and inflated by sqrt(chi2/dof)"
            ));
        }
        check_measurability_product(prod, dataset.t_range(), &mut flags, &mut warnings);
        warnings.push(
            "Free eta_ratio with R1_A != R1_B: fitted in full-rank invariant basis; only product k_AB * k_BA is identifiable and separate k_AB/k_BA are returned as None"
                .to_string(),
        );
        let (aicc, bic) = info_criteria(chi2, n_params, obs.len());
        return Ok(TrosyFourOpFitResult {
            residue: dataset.residue.clone(),
            pulse_sequence: dataset.pulse_sequence,
            identifiability: RateIdentifiabilitySource::TrosyFourOperatorProductOnly,
            eta_assumption: cfg.eta_mode.assumption_label(),
            params: Some(p_opt),
            k_ab: None,
            k_ba: None,
            k_ex: None,
            p_b: None,
            product_rate_s2: prod_est,
            censoring: None,
            chi2,
            chi2_red,
            dof,
            aicc,
            bic,
            ci_reliable: converged && !has_partial_censor && !poor_gof && prod_est.is_some(),
            converged,
            measurability_flags: flags,
            warnings,
        });
    }

    let (fixed_eta_ratio, fixed_eta_sd): (Option<f64>, f64) = match cfg.eta_mode {
        EtaParameterization::Unit => (Some(1.0), 0.0),
        EtaParameterization::FixedRatio {
            eta_ratio,
            eta_ratio_sd,
        } => (Some(eta_ratio.max(1.0e-6)), eta_ratio_sd.max(0.0)),
        _ => (None, 0.0),
    };
    let shared_r1 = matches!(cfg.eta_mode, EtaParameterization::RatioSharedR1);

    let base_p = if per_state_cross_relax { 10 } else { 8 };
    let n_params = base_p + usize::from(fixed_eta_ratio.is_none()) - usize::from(shared_r1);
    if obs.len() <= n_params {
        return Err(format!(
            "TROSY 4-operator fit needs > {n_params} observations, found {}",
            obs.len()
        ));
    }

    let (att_a, att_b) = dataset.timings.transfer_attenuation();
    let ratio_init = fixed_eta_ratio
        .unwrap_or_else(|| (init_params.eta_ratio() * att_a / att_b.max(1e-12)).clamp(0.05, 20.0));

    let mut x = vec![
        init_params.k_ab.max(1e-4).ln(),
        init_params.k_ba.max(1e-4).ln(),
        init_params.r1_a.max(1e-3).ln(),
    ];
    if !shared_r1 {
        x.push(init_params.r1_b.max(1e-3).ln());
    }
    x.push(init_params.m_a0.max(1e-6));
    x.push(init_params.m_b0.max(1e-6));
    x.push(-0.1);
    x.push(0.5);
    if per_state_cross_relax {
        x.push(-0.1);
        x.push(0.5);
    }
    if fixed_eta_ratio.is_none() {
        x.push(ratio_init.ln());
    }

    let unpack_with_eta = |v: &[f64], eta_override: Option<f64>| -> TrosyFourOpParams {
        let mut idx = 2;
        let r1_a = v[idx].clamp(-6.0, 4.0).exp();
        idx += 1;
        let r1_b = if shared_r1 {
            r1_a
        } else {
            let r = v[idx].clamp(-6.0, 4.0).exp();
            idx += 1;
            r
        };
        let m_a0 = v[idx].max(1e-12);
        idx += 1;
        let m_b0 = v[idx].max(1e-12);
        idx += 1;
        let eta_z_a = v[idx].clamp(-10.0, 10.0);
        idx += 1;
        let rho_hh_a = v[idx].clamp(0.0, 30.0);
        idx += 1;
        let (eta_z_b, rho_hh_b) = if per_state_cross_relax {
            let ez = v[idx].clamp(-10.0, 10.0);
            let rh = v[idx + 1].clamp(0.0, 30.0);
            idx += 2;
            (ez, rh)
        } else {
            (eta_z_a, rho_hh_a)
        };
        let eta_r = eta_override
            .or(fixed_eta_ratio)
            .unwrap_or_else(|| v[idx].clamp(-4.0, 4.0).exp());
        TrosyFourOpParams::trosy_defaults(
            v[0].clamp(-10.0, 6.0).exp(),
            v[1].clamp(-10.0, 6.0).exp(),
            r1_a,
            r1_b,
            eta_z_a,
            eta_z_b,
            rho_hh_a,
            rho_hh_b,
            m_a0,
            m_b0,
            eta_r,
        )
    };

    let eval_with_eta =
        |v: &[f64], out: &mut [f64], eta_override: Option<f64>| -> Result<f64, String> {
            let p = unpack_with_eta(v, eta_override);
            let mut chi2 = 0.0;
            for (i, o) in obs.iter().enumerate() {
                let pred = predict_trosy_four_op(&p, o.t_mix_s, &timings)?[o.kind as usize];
                let r = obs_residual(o, pred, thresh);
                out[i] = r;
                chi2 += r * r;
            }
            Ok(chi2)
        };

    let (x_opt, chi2, jtj, converged) = run_lm(&x, obs.len(), cfg.max_iters, |v, out| {
        eval_with_eta(v, out, None)
    })?;
    let mut p_opt = unpack_with_eta(&x_opt, None);
    let dof = obs.len().saturating_sub(n_params);
    let chi2_red = if dof > 0 { chi2 / dof as f64 } else { 0.0 };
    let poor_gof = dof > 0 && chi2_red > CHI2_RED_WARN_THRESHOLD;
    let ci_inflate = if poor_gof { chi2_red.sqrt() } else { 1.0 };
    let mut cov = invert_sym_mat(&jtj);
    let prod = p_opt.k_ab * p_opt.k_ba;

    let mut warnings = Vec::new();
    let mut flags = Vec::new();
    if let Some(ref pw) = per_state_warning {
        warnings.push(pw.clone());
    }
    // Z8: If rho_HH hit 0.0 and covariance collapsed, fix rho_HH = 0 and solve reduced sub-matrix.
    let mut rho_fixed_map: Option<(Vec<usize>, Vec<Vec<f64>>)> = None;
    let rho_idx_a = if shared_r1 { 6 } else { 7 };
    let rho_idx_b = if per_state_cross_relax {
        Some(rho_idx_a + 2)
    } else {
        None
    };
    if cov.is_none()
        && (p_opt.rho_hh_a <= 1.0e-3 || (per_state_cross_relax && p_opt.rho_hh_b <= 1.0e-3))
    {
        let keep_idx: Vec<usize> = (0..x_opt.len())
            .filter(|&k| {
                !(k == rho_idx_a && p_opt.rho_hh_a <= 1.0e-3)
                    && !rho_idx_b.is_some_and(|rb| k == rb && p_opt.rho_hh_b <= 1.0e-3)
            })
            .collect();
        let sub_n = keep_idx.len();
        let mut sub_jtj = vec![vec![0.0; sub_n]; sub_n];
        for (si, &ri) in keep_idx.iter().enumerate() {
            for (sj, &rj) in keep_idx.iter().enumerate() {
                sub_jtj[si][sj] = jtj[ri][rj];
            }
        }
        if let Some(scov) = invert_sym_mat(&sub_jtj) {
            rho_fixed_map = Some((keep_idx, scov));
            warnings.push(
                "Boundary constraint: rho_HH reached 0.0 s^-1 and was fixed at the bound to compute conditional error bars"
                    .to_string(),
            );
        }
    }
    // Restore original intensity scale on exported params.
    p_opt.m_a0 *= i_scale;
    p_opt.m_b0 *= i_scale;
    if let Some((ref keep_idx, ref scov)) = rho_fixed_map {
        let mut expanded = vec![vec![f64::NAN; x_opt.len()]; x_opt.len()];
        for (si, &ri) in keep_idx.iter().enumerate() {
            for (sj, &rj) in keep_idx.iter().enumerate() {
                expanded[ri][rj] = scov[si][sj];
            }
        }
        cov = Some(expanded);
    }
    if dataset.pulse_sequence != ZzPulseSequence::Trosy15N {
        flags.push(ZzMeasurabilityWarning::ModelMismatch);
        warnings
            .push("4-operator TROSY model applied to dataset not tagged as trosy_15n".to_string());
    }
    if let Some(w) = conditional_assumption_warning(cfg.eta_mode) {
        warnings.push(w);
    }
    if has_partial_censor {
        flags.push(ZzMeasurabilityWarning::PartialCensoringBiasRisk);
        warnings.push(
            "Partial missing_below_noise cross-peak delays included as one-sided upper limits; verify potential censoring bias"
                .to_string(),
        );
    }
    if !converged {
        warnings.push("TROSY 4-operator optimizer did not converge cleanly".to_string());
    }
    if poor_gof {
        flags.push(ZzMeasurabilityWarning::PoorGoodnessOfFit);
        warnings.push(format!(
            "Poor goodness-of-fit warning: chi2/dof = {chi2_red:.2} > {CHI2_RED_WARN_THRESHOLD:.1}; CIs marked unreliable and inflated by sqrt(chi2/dof)"
        ));
    }

    let mut ci_reliable = converged && !has_partial_censor && !poor_gof;
    let mut prod_est = cov.as_ref().and_then(|c| {
        let var_lnp = c[0][0] + 2.0 * c[0][1] + c[1][1];
        if var_lnp.is_finite() && var_lnp > 0.0 {
            ZzParamEstimate::from_val_se_opt(prod, prod * var_lnp.sqrt())
        } else {
            None
        }
    });
    if poor_gof {
        if let Some(ref mut pe) = prod_est {
            pe.inflate_by(ci_inflate);
        }
    }

    // Optional finite-difference propagation of fixed_eta_sd.
    let (mut var_kab_extra, mut var_kba_extra) = (0.0, 0.0);
    if let (Some(er), true) = (fixed_eta_ratio, fixed_eta_sd > 0.0) {
        let h = (0.02 * er).max(1.0e-4).min(fixed_eta_sd * 0.5);
        if let (Ok((xp, _, _, _)), Ok((xm, _, _, _))) = (
            run_lm(&x_opt, obs.len(), 30, |v, out| {
                eval_with_eta(v, out, Some((er + h).max(1e-6)))
            }),
            run_lm(&x_opt, obs.len(), 30, |v, out| {
                eval_with_eta(v, out, Some((er - h).max(1e-6)))
            }),
        ) {
            let dkab_de = ((xp[0].exp() - xm[0].exp()) / (2.0 * h)) * fixed_eta_sd;
            let dkba_de = ((xp[1].exp() - xm[1].exp()) / (2.0 * h)) * fixed_eta_sd;
            var_kab_extra = dkab_de * dkab_de;
            var_kba_extra = dkba_de * dkba_de;
        }
    }

    let mut k_ab_est = cov.as_ref().and_then(|c| {
        if c[0][0].is_finite() && c[0][0] > 0.0 {
            let se = (p_opt.k_ab * p_opt.k_ab * c[0][0] + var_kab_extra).sqrt();
            ZzParamEstimate::from_val_se_opt(p_opt.k_ab, se)
        } else {
            None
        }
    });
    let mut k_ba_est = cov.as_ref().and_then(|c| {
        if c[1][1].is_finite() && c[1][1] > 0.0 {
            let se = (p_opt.k_ba * p_opt.k_ba * c[1][1] + var_kba_extra).sqrt();
            ZzParamEstimate::from_val_se_opt(p_opt.k_ba, se)
        } else {
            None
        }
    });
    let k_ex = p_opt.k_ab + p_opt.k_ba;
    let p_b = if k_ex > 0.0 { p_opt.k_ab / k_ex } else { 0.0 };
    let mut k_ex_est = cov.as_ref().and_then(|c| {
        let v = p_opt.k_ab * p_opt.k_ab * c[0][0]
            + 2.0 * p_opt.k_ab * p_opt.k_ba * c[0][1]
            + p_opt.k_ba * p_opt.k_ba * c[1][1];
        if v.is_finite() && v > 0.0 {
            ZzParamEstimate::from_val_se_opt(k_ex, v.sqrt())
        } else {
            None
        }
    });
    let mut p_b_est = cov.as_ref().and_then(|c| {
        let fac = p_b * (1.0 - p_b);
        let v = fac * fac * (c[0][0] - 2.0 * c[0][1] + c[1][1]);
        if v.is_finite() && v > 0.0 {
            ZzParamEstimate::from_val_se_opt(p_b, v.sqrt())
        } else {
            None
        }
    });
    if poor_gof {
        for est in [&mut k_ab_est, &mut k_ba_est, &mut k_ex_est, &mut p_b_est]
            .into_iter()
            .flatten()
        {
            est.inflate_by(ci_inflate);
        }
    }
    if k_ab_est.is_none() || k_ba_est.is_none() {
        ci_reliable = false;
        warnings.push(
            "TROSY 4-operator covariance matrix is ill-conditioned; parameter error bars are undetermined (None)"
                .to_string(),
        );
    }
    check_measurability(k_ex, dataset.t_range(), &mut flags, &mut warnings);
    let (aicc, bic) = info_criteria(chi2, n_params, obs.len());

    Ok(TrosyFourOpFitResult {
        residue: dataset.residue.clone(),
        pulse_sequence: dataset.pulse_sequence,
        identifiability: RateIdentifiabilitySource::TrosyFourOperatorFit,
        eta_assumption: cfg.eta_mode.assumption_label(),
        params: Some(p_opt),
        k_ab: k_ab_est,
        k_ba: k_ba_est,
        k_ex: k_ex_est,
        p_b: p_b_est,
        product_rate_s2: prod_est,
        censoring: None,
        chi2,
        chi2_red,
        dof,
        aicc,
        bic,
        ci_reliable,
        converged,
        measurability_flags: flags,
        warnings,
    })
}

// ============================================================================
// Miloushev (2008) Composite Ratio X(T)
// ============================================================================

#[inline]
pub fn miloushev_x_theory(k_ab: f64, k_ba: f64, r1_a: f64, r1_b: f64, t: f64) -> f64 {
    let prod = k_ab * k_ba;
    let delta = (r1_a - r1_b) + (k_ab - k_ba);
    let d = (delta * delta + 4.0 * prod).sqrt();
    miloushev_x_from_product_and_d(prod, d, t)
}

#[inline]
pub fn miloushev_x_from_product_and_d(product_rate_s2: f64, d_s_inv: f64, t: f64) -> f64 {
    let half_dt = 0.5 * d_s_inv * t;
    let ratio = if half_dt > 1.0e-6 {
        half_dt.sinh() / d_s_inv
    } else {
        let h2 = half_dt * half_dt;
        0.5 * t * (1.0 + h2 / 6.0 + h2 * h2 / 120.0)
    };
    4.0 * product_rate_s2 * ratio * ratio
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MiloushevPoint {
    pub t_mix_s: f64,
    pub x_obs: Option<f64>,
    pub x_err: Option<f64>,
    pub denom: f64,
    pub denom_err: f64,
    pub accepted: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MiloushevFitResult {
    pub residue: String,
    pub pulse_sequence: ZzPulseSequence,
    pub identifiability: RateIdentifiabilitySource,
    pub points: Vec<MiloushevPoint>,
    pub accepted_count: usize,
    pub rejected_count: usize,
    pub product_rate_s2: ZzParamEstimate,
    pub effective_d_s_inv: ZzParamEstimate,
    /// `true` when `D` sits on its physical lower bound `2*sqrt(k_AB*k_BA)` and must be
    /// interpreted as a one-sided 95% upper limit (`d_upper_95_s_inv`) rather than `D ± SE`.
    #[serde(default)]
    pub d_at_lower_bound: bool,
    /// One-sided 95% profile-likelihood upper limit on `D` (`s^-1`, `Δchi2 = 2.7055`, i.e., 95%
    /// one-sided) when `d_at_lower_bound` is `true` (or `None` when interior Gaussian SE is valid).
    #[serde(default)]
    pub d_upper_95_s_inv: Option<f64>,
    pub k_ab_from_pop: Option<f64>,
    pub k_ba_from_pop: Option<f64>,
    pub chi2: f64,
    pub dof: usize,
    pub converged: bool,
    pub warnings: Vec<String>,
}

/// 1D golden-section minimization of `f(x)` on `[lo, hi]`.
fn golden_min_1d(mut lo: f64, mut hi: f64, iters: usize, f: impl Fn(f64) -> f64) -> (f64, f64) {
    let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut c = hi - phi * (hi - lo);
    let mut d = lo + phi * (hi - lo);
    let mut fc = f(c);
    let mut fd = f(d);
    for _ in 0..iters {
        if fc < fd {
            hi = d;
            d = c;
            fd = fc;
            c = hi - phi * (hi - lo);
            fc = f(c);
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + phi * (hi - lo);
            fd = f(d);
        }
    }
    if fc <= fd {
        (c, fc)
    } else {
        (d, fd)
    }
}

/// Compute exact profile-likelihood 95% interval for `product_rate_s2` (`Δchi2 = 3.8415`,
/// two-sided 95%) and one-sided 95% upper limit for `D` (`Δchi2 = 2.7055`, one-sided 95%)
/// over the physical region `D >= 2 * sqrt(P)` (`Y1`).
fn miloushev_profile_bounds(
    accepted_pts: &[(f64, f64, f64)],
    prod_opt: f64,
    chi2_min: f64,
) -> (f64, f64, f64) {
    let chi2_pd = |prod: f64, d: f64| -> f64 {
        let mut s = 0.0;
        for &(t, x_obs, x_err) in accepted_pts {
            let r = (miloushev_x_from_product_and_d(prod, d, t) - x_obs) / x_err;
            s += r * r;
        }
        s
    };

    // Profile chi2(P) = min_{extra >= 0} chi2(P, sqrt(4P + extra^2)).
    let prof_p = |lnp: f64| -> f64 {
        let p = lnp.clamp(-18.0, 12.0).exp();
        let d_min = 2.0 * p.sqrt();
        let c0 = chi2_pd(p, d_min);
        // Coarse scan over extra in [0, max(12, 6*d_min)] to avoid local traps, then refine.
        let e_max = (6.0 * d_min).max(12.0);
        let mut best_e = 0.0;
        let mut best_c = c0;
        for k in 1..=24 {
            let frac = k as f64 / 24.0;
            let e = e_max * frac * frac;
            let c = chi2_pd(p, (4.0 * p + e * e).sqrt());
            if c < best_c {
                best_c = c;
                best_e = e;
            }
        }
        let step = (e_max * 0.15).max(0.25);
        let lo = (best_e - step).max(0.0);
        let hi = best_e + step;
        let (_, cref) = golden_min_1d(lo, hi, 24, |e| chi2_pd(p, (4.0 * p + e * e).sqrt()));
        best_c.min(cref).min(c0)
    };

    let lnp0 = prod_opt.max(1e-8).ln();
    let target_p = chi2_min + 3.841_458_8;
    let find_p_root = |dir: f64| -> f64 {
        let mut lo = lnp0;
        let mut hi = lnp0;
        let mut step = 0.1;
        for _ in 0..24 {
            let cand = (hi + dir * step).clamp(-18.0, 12.0);
            if prof_p(cand) >= target_p || (cand - hi).abs() < 1e-12 {
                hi = cand;
                break;
            }
            lo = cand;
            hi = cand;
            step *= 1.5;
        }
        let (mut a, mut b) = if dir > 0.0 { (lo, hi) } else { (hi, lo) };
        for _ in 0..28 {
            let mid = 0.5 * (a + b);
            let over = prof_p(mid) >= target_p;
            if (dir > 0.0 && over) || (dir < 0.0 && !over) {
                b = mid;
            } else {
                a = mid;
            }
        }
        (0.5 * (a + b)).exp()
    };
    let p_lo = find_p_root(-1.0);
    let p_hi = find_p_root(1.0);

    // Profile chi2(D) = min_{0 < P <= D^2 / 4} chi2(P, D).
    let prof_d = |d: f64| -> f64 {
        let lnp_max = (0.25 * d * d).max(1e-12).ln().min(12.0);
        let lnp_min = (lnp0 - 6.0).max(-18.0).min(lnp_max - 1e-6);
        let mut best_lnp = lnp_max;
        let mut best_c = chi2_pd(lnp_max.exp(), d);
        for k in 0..=24 {
            let lnp = lnp_min + (lnp_max - lnp_min) * (k as f64 / 24.0);
            let c = chi2_pd(lnp.exp(), d);
            if c < best_c {
                best_c = c;
                best_lnp = lnp;
            }
        }
        let half = ((lnp_max - lnp_min) / 12.0).max(0.1);
        let (_, cref) = golden_min_1d(
            (best_lnp - half).max(lnp_min),
            (best_lnp + half).min(lnp_max),
            24,
            |lnp| chi2_pd(lnp.exp(), d),
        );
        best_c.min(cref)
    };

    let d0 = 2.0 * prod_opt.max(1e-8).sqrt();
    let target_d = chi2_min + 2.705_543_5; // 95% one-sided (qchisq(0.90, df=1))
    let mut lo = d0;
    let mut hi = d0;
    let mut step = (0.25 * d0).max(0.25);
    let d_cap = (25.0 * d0).max(50.0);
    for _ in 0..24 {
        let cand = (hi + step).min(d_cap);
        if prof_d(cand) >= target_d || (cand - hi).abs() < 1e-12 {
            hi = cand;
            break;
        }
        lo = cand;
        hi = cand;
        step *= 1.5;
    }
    let d_upper = if prof_d(hi) < target_d {
        d_cap
    } else {
        for _ in 0..28 {
            let mid = 0.5 * (lo + hi);
            if prof_d(mid) >= target_d {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        0.5 * (lo + hi)
    };
    (p_lo, p_hi, d_upper)
}

pub fn fit_miloushev_composite_ratio(
    dataset: &ZzResidueDataset,
    known_pb_over_pa: Option<f64>,
    max_iters: usize,
) -> Result<MiloushevFitResult, String> {
    dataset.validate()?;
    let mut by_t: BTreeMap<i64, [Vec<(f64, f64)>; 4]> = BTreeMap::new();
    for obs in &dataset.observations {
        if obs.status != PeakObservationStatus::Observed {
            continue;
        }
        let key = (obs.t_mix_s * 1.0e9).round() as i64;
        by_t.entry(key).or_default()[obs.kind as usize].push((obs.intensity, obs.sigma));
    }

    let mut points = Vec::new();
    let mut accepted_pts = Vec::new();
    let mut rejected_count = 0usize;

    for (t_ns, slots) in by_t {
        if slots.iter().any(Vec::is_empty) {
            continue;
        }
        let t_mix_s = t_ns as f64 * 1.0e-9;
        let iv_mean = |v: &[(f64, f64)]| -> (f64, f64) {
            let mut wsum = 0.0;
            let mut wy = 0.0;
            for &(y, s) in v {
                let w = 1.0 / (s * s);
                wsum += w;
                wy += w * y;
            }
            (wy / wsum, (1.0 / wsum).sqrt())
        };
        let (iaa, saa) = iv_mean(&slots[0]);
        let (ibb, sbb) = iv_mean(&slots[1]);
        let (iab, sab) = iv_mean(&slots[2]);
        let (iba, sba) = iv_mean(&slots[3]);

        let num = iab * iba;
        let denom = iaa * ibb - iab * iba;
        let denom_err =
            ((ibb * saa).powi(2) + (iaa * sbb).powi(2) + (iba * sab).powi(2) + (iab * sba).powi(2))
                .sqrt();
        let accepted = denom.is_finite() && denom_err > 0.0 && denom > 3.0 * denom_err;
        if accepted {
            let inv_d2 = 1.0 / (denom * denom);
            let p_prod = iaa * ibb;
            let x_err = ((-num * ibb * inv_d2 * saa).powi(2)
                + (-num * iaa * inv_d2 * sbb).powi(2)
                + (iba * p_prod * inv_d2 * sab).powi(2)
                + (iab * p_prod * inv_d2 * sba).powi(2))
            .sqrt()
            .max(1.0e-12);
            let pt = MiloushevPoint {
                t_mix_s,
                x_obs: Some(num / denom),
                x_err: Some(x_err),
                denom,
                denom_err,
                accepted: true,
            };
            accepted_pts.push((t_mix_s, num / denom, x_err));
            points.push(pt);
        } else {
            rejected_count += 1;
            points.push(MiloushevPoint {
                t_mix_s,
                x_obs: (denom.abs() > 1e-30 && (num / denom).is_finite()).then_some(num / denom),
                x_err: None,
                denom,
                denom_err,
                accepted: false,
            });
        }
    }

    if accepted_pts.len() < 2 {
        return Err(format!(
            "Miloushev X(T) requires >= 2 delays passing denom > 3*sigma_denom, found {}",
            accepted_pts.len()
        ));
    }

    let mut best_prod = 1.0_f64;
    let mut best_extra = 0.5_f64;
    let mut best_chi2 = f64::INFINITY;
    for ip in -6..=10 {
        let prod = 10.0_f64.powf(ip as f64 * 0.4);
        for ie in 0..=10 {
            let extra = if ie == 0 {
                0.0
            } else {
                0.1 * 10.0_f64.powf((ie - 1) as f64 * 0.3)
            };
            let d = (4.0 * prod + extra * extra).sqrt();
            let mut chi2 = 0.0;
            for &(t_mix_s, x_obs, x_err) in &accepted_pts {
                let r = (miloushev_x_from_product_and_d(prod, d, t_mix_s) - x_obs) / x_err;
                chi2 += r * r;
            }
            if chi2 < best_chi2 {
                best_chi2 = chi2;
                best_prod = prod;
                best_extra = extra;
            }
        }
    }

    let x0 = [best_prod.max(1e-8).ln(), best_extra.max(1e-4).ln()];
    let (x_opt, chi2, jtj, converged) = run_lm(&x0, accepted_pts.len(), max_iters, |v, out| {
        let prod = v[0].clamp(-18.0, 12.0).exp();
        let extra = v[1].clamp(-12.0, 6.0).exp();
        let d = (4.0 * prod + extra * extra).sqrt();
        let mut c2 = 0.0;
        for (i, &(t_mix_s, x_obs, x_err)) in accepted_pts.iter().enumerate() {
            let r = (miloushev_x_from_product_and_d(prod, d, t_mix_s) - x_obs) / x_err;
            out[i] = r;
            c2 += r * r;
        }
        Ok(c2)
    })?;
    let prod = x_opt[0].clamp(-18.0, 12.0).exp();
    let extra = x_opt[1].clamp(-12.0, 6.0).exp();
    let d = (4.0 * prod + extra * extra).sqrt();
    let mut warnings = Vec::new();
    let cov = invert_sym_mat(&jtj);
    let mut se_prod = cov
        .as_ref()
        .and_then(|c| (c[0][0].is_finite() && c[0][0] > 0.0).then(|| prod * c[0][0].sqrt()))
        .unwrap_or(f64::NAN);
    let mut se_d = cov
        .as_ref()
        .and_then(|c| {
            let g0 = 2.0 * prod / d;
            let g1 = extra * extra / d;
            let v = g0 * g0 * c[0][0] + 2.0 * g0 * g1 * c[0][1] + g1 * g1 * c[1][1];
            (v.is_finite() && v > 0.0).then(|| v.sqrt())
        })
        .unwrap_or(f64::NAN);
    let mut prod_ci_lo = (prod - Z95 * se_prod).max(0.0);
    let mut prod_ci_hi = prod + Z95 * se_prod;
    let mut d_ci_lo = (d - Z95 * se_d).max(0.0);
    let mut d_ci_hi = d + Z95 * se_d;
    let mut d_at_lower_bound = false;
    let mut d_upper_95_s_inv = None;

    // Y1: When D sits on its physical lower bound 2*sqrt(prod) or 2x2 covariance fails,
    // profile chi2 over (P, D) instead of pretending D is fixed at the bound!
    if !se_prod.is_finite() || !se_d.is_finite() || extra <= 1.0e-2 {
        d_at_lower_bound = true;
        let (p_lo, p_hi, d_up) = miloushev_profile_bounds(&accepted_pts, prod, chi2);
        prod_ci_lo = p_lo;
        prod_ci_hi = p_hi;
        se_prod = ((p_hi - p_lo) / (2.0 * Z95)).max(1.0e-12);
        d_ci_lo = 2.0 * prod.sqrt();
        d_ci_hi = d_up;
        se_d = 0.0;
        d_upper_95_s_inv = Some(d_up);
        warnings.push(format!(
            "Boundary constraint: D reached lower bound 2*sqrt(k_AB*k_BA) = {:.4} s^-1; reported as one-sided 95% profile upper limit D <= {:.4} s^-1 (Δchi2 = 2.706) and product CI from (P, D) profile (Δchi2 = 3.841)",
            d_ci_lo, d_up
        ));
    }

    // Y1: Warn when X(T) points have large relative error (> 15% median).
    let mut rel_errs: Vec<f64> = accepted_pts
        .iter()
        .map(|&(_, x_obs, x_err)| x_err / x_obs.abs().max(1.0e-12))
        .collect();
    rel_errs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med_rel_err = rel_errs[rel_errs.len() / 2];
    if med_rel_err > 0.15 {
        warnings.push(format!(
            "Noisy X(T) points (median relative error = {:.0}% > 15%); composite ratio amplifies noise — prefer the 2-state product fit",
            med_rel_err * 100.0
        ));
    }

    let (identifiability, k_ab_from_pop, k_ba_from_pop) = match known_pb_over_pa {
        Some(ratio) if ratio.is_finite() && ratio > 0.0 => (
            RateIdentifiabilitySource::CompositeRatioWithKnownPopulations,
            Some((prod * ratio).sqrt()),
            Some((prod / ratio).sqrt()),
        ),
        Some(_) => {
            return Err("known_pb_over_pa must be finite and > 0".to_string());
        }
        None => (
            RateIdentifiabilitySource::CompositeRatioProductOnly,
            None,
            None,
        ),
    };

    if rejected_count > 0 {
        warnings.push(format!(
            "{rejected_count} mixing-time point(s) excluded by Miloushev denom > 3*sigma_denom cutoff"
        ));
    }
    if identifiability == RateIdentifiabilitySource::CompositeRatioProductOnly {
        warnings.push(
            "X(T) alone identifies only k_AB*k_BA and D; separate k_AB and k_BA are not reported without populations"
                .to_string(),
        );
    }

    Ok(MiloushevFitResult {
        residue: dataset.residue.clone(),
        pulse_sequence: dataset.pulse_sequence,
        identifiability,
        accepted_count: accepted_pts.len(),
        rejected_count,
        points,
        product_rate_s2: ZzParamEstimate {
            value: prod,
            std_err: se_prod,
            ci95_lo: prod_ci_lo,
            ci95_hi: prod_ci_hi,
        },
        effective_d_s_inv: ZzParamEstimate {
            value: d,
            std_err: se_d,
            ci95_lo: d_ci_lo,
            ci95_hi: d_ci_hi,
        },
        d_at_lower_bound,
        d_upper_95_s_inv,
        k_ab_from_pop,
        k_ba_from_pop,
        chi2,
        dof: accepted_pts.len().saturating_sub(2),
        converged,
        warnings,
    })
}

// ============================================================================
// Missing / Below-Noise Cross-Peak Upper-Bound Censoring
// ============================================================================

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZzUpperBoundResult {
    pub residue: String,
    pub pulse_sequence: ZzPulseSequence,
    pub identifiability: RateIdentifiabilitySource,
    pub r1_a_s_inv: f64,
    pub r1_b_s_inv: f64,
    pub m_a0: f64,
    pub m_b0: f64,
    pub k_ab_upper_s_inv: Option<f64>,
    pub k_ba_upper_s_inv: Option<f64>,
    pub sigma_threshold: f64,
    pub warnings: Vec<String>,
}

fn fit_monoexp(obs: &[ZzObservation]) -> (f64, f64) {
    if obs.is_empty() {
        return (1.0, 1.0);
    }
    let mut best_r = 1.0;
    let mut best_m0 = obs[0].intensity.max(1e-6);
    let mut best_chi2 = f64::INFINITY;
    for ir in -40..=80 {
        let r = 10.0_f64.powf(ir as f64 * 0.05).clamp(0.05, 50.0);
        let mut num = 0.0;
        let mut den = 0.0;
        for o in obs {
            let w = 1.0 / (o.sigma * o.sigma);
            let e = (-r * o.t_mix_s).exp();
            num += w * e * o.intensity;
            den += w * e * e;
        }
        let m0 = if den > 0.0 {
            (num / den).max(1e-12)
        } else {
            1.0
        };
        let mut chi2 = 0.0;
        for o in obs {
            let res = (m0 * (-r * o.t_mix_s).exp() - o.intensity) / o.sigma;
            chi2 += res * res;
        }
        if chi2 < best_chi2 {
            best_chi2 = chi2;
            best_r = r;
            best_m0 = m0;
        }
    }
    (best_m0, best_r)
}

pub fn estimate_missing_cross_peak_upper_bound(
    dataset: &ZzResidueDataset,
    sigma_threshold: f64,
) -> Result<ZzUpperBoundResult, String> {
    dataset.validate()?;
    let thresh = sigma_threshold.max(1.0);
    let obs_aa: Vec<ZzObservation> = dataset
        .observations
        .iter()
        .copied()
        .filter(|o| o.kind == ZzPeakKind::AA && o.status == PeakObservationStatus::Observed)
        .collect();
    let obs_bb: Vec<ZzObservation> = dataset
        .observations
        .iter()
        .copied()
        .filter(|o| o.kind == ZzPeakKind::BB && o.status == PeakObservationStatus::Observed)
        .collect();
    let cens_ab: Vec<ZzObservation> = dataset
        .observations
        .iter()
        .copied()
        .filter(|o| {
            o.kind == ZzPeakKind::AB && o.status == PeakObservationStatus::MissingBelowNoise
        })
        .collect();
    let cens_ba: Vec<ZzObservation> = dataset
        .observations
        .iter()
        .copied()
        .filter(|o| {
            o.kind == ZzPeakKind::BA && o.status == PeakObservationStatus::MissingBelowNoise
        })
        .collect();

    let (m_a0, r1_a_obs) = fit_monoexp(&obs_aa);
    let (m_b0, r1_b_obs) = fit_monoexp(&obs_bb);
    let (att_a, att_b) = dataset.timings.transfer_attenuation();
    let eta_ratio_est = (att_b / att_a.max(1e-12)).clamp(0.1, 10.0);

    let solve_bound = |cens: &[ZzObservation], r1_orig: f64, r1_dest: f64, m0: f64, eta: f64| {
        if cens.is_empty() {
            return None;
        }
        let snr_for_k = |k: f64| -> f64 {
            let r1_eff = (r1_orig - k).max(0.05);
            let mut sum_sq = 0.0;
            for o in cens {
                let e = expm_two_state_2x2(k, 0.0, r1_eff, r1_dest, o.t_mix_s);
                let z = (eta * m0 * e[1][0]) / o.sigma;
                sum_sq += z * z;
            }
            sum_sq.sqrt()
        };
        let mut lo = 1.0e-6_f64;
        let mut hi = 5.0e1_f64;
        if snr_for_k(hi) < thresh {
            return Some(hi);
        }
        for _ in 0..80 {
            let mid = (lo * hi).sqrt();
            if snr_for_k(mid) < thresh {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Some(hi.max(1.0e-6))
    };

    let k_ab_upper = solve_bound(&cens_ab, r1_a_obs, r1_b_obs, m_a0, eta_ratio_est);
    let k_ba_upper = solve_bound(&cens_ba, r1_b_obs, r1_a_obs, m_b0, 1.0 / eta_ratio_est);

    let mut warnings = vec![
        "Cross-peak(s) below noise floor: reporting upper-bound rate limit(s), not k = 0"
            .to_string(),
    ];
    if let Some(u) = k_ab_upper {
        warnings.push(format!(
            "k_AB <= {u:.4} s^-1 ({thresh:.1}sigma upper bound)"
        ));
    }
    if let Some(u) = k_ba_upper {
        warnings.push(format!(
            "k_BA <= {u:.4} s^-1 ({thresh:.1}sigma upper bound)"
        ));
    }

    Ok(ZzUpperBoundResult {
        residue: dataset.residue.clone(),
        pulse_sequence: dataset.pulse_sequence,
        identifiability: RateIdentifiabilitySource::UpperBoundCensoredOnly,
        r1_a_s_inv: r1_a_obs,
        r1_b_s_inv: r1_b_obs,
        m_a0,
        m_b0,
        k_ab_upper_s_inv: k_ab_upper,
        k_ba_upper_s_inv: k_ba_upper,
        sigma_threshold: thresh,
        warnings,
    })
}

// ============================================================================
// Full 4-Curve Two-State Fitter (Farrow 1994)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZzResidueFitResult {
    pub residue: String,
    pub pulse_sequence: ZzPulseSequence,
    pub identifiability: RateIdentifiabilitySource,
    /// Exact efficiency assumption used in the fit.
    pub eta_assumption: String,
    /// Internal gauge-fixed parameters for curve evaluation/plotting; `None` for upper-bound
    /// censored results so JSON serialization never emits `NaN`/`Inf`.
    pub params: Option<TwoStateZzParams>,
    /// `None` in product-only (`Ratio` / `Free { m0_ref: None }`) and `UpperBoundCensoredOnly` modes.
    pub k_ab: Option<ZzParamEstimate>,
    pub k_ba: Option<ZzParamEstimate>,
    pub k_ex: Option<ZzParamEstimate>,
    pub p_b: Option<ZzParamEstimate>,
    /// Identifiable product `k_AB * k_BA` (`s^-2`).
    pub product_rate_s2: Option<ZzParamEstimate>,
    pub r1_a: Option<ZzParamEstimate>,
    pub r1_b: Option<ZzParamEstimate>,
    pub m_a0: Option<ZzParamEstimate>,
    pub m_b0: Option<ZzParamEstimate>,
    pub eta_ratio: Option<ZzParamEstimate>,
    pub censoring: Option<ZzUpperBoundResult>,
    pub chi2: f64,
    pub chi2_red: f64,
    pub n_obs: usize,
    pub n_params: usize,
    pub dof: usize,
    pub aicc: f64,
    pub bic: f64,
    pub ci_reliable: bool,
    pub converged: bool,
    pub measurability_flags: Vec<ZzMeasurabilityWarning>,
    pub warnings: Vec<String>,
}

fn check_measurability(
    k_ex: f64,
    t_range: Option<(f64, f64)>,
    flags: &mut Vec<ZzMeasurabilityWarning>,
    warnings: &mut Vec<String>,
) {
    if let Some((t_min, t_max)) = t_range {
        if k_ex * t_max < 0.1 {
            flags.push(ZzMeasurabilityWarning::SlowLimit);
            warnings.push(format!(
                "slow-limit measurability warning: k_ex * T_max = {:.3} < 0.1",
                k_ex * t_max
            ));
        }
        if k_ex * t_min > 3.0 {
            flags.push(ZzMeasurabilityWarning::FastLimit);
            warnings.push(format!(
                "fast-limit measurability warning: k_ex * T_min = {:.3} > 3.0",
                k_ex * t_min
            ));
        }
    }
}

/// AM-GM measurability check for product-only fits where `k_ex = k_AB + k_BA >= 2 * sqrt(prod)`.
fn check_measurability_product(
    prod: f64,
    t_range: Option<(f64, f64)>,
    flags: &mut Vec<ZzMeasurabilityWarning>,
    warnings: &mut Vec<String>,
) {
    if let Some((t_min, t_max)) = t_range {
        let k_ex_lb = 2.0 * prod.max(0.0).sqrt();
        if k_ex_lb * t_max < 0.1 {
            flags.push(ZzMeasurabilityWarning::SlowLimit);
            warnings.push(format!(
                "slow-limit measurability warning (product-only): 2*sqrt(k_AB*k_BA) * T_max = {:.3} < 0.1",
                k_ex_lb * t_max
            ));
        }
        if k_ex_lb * t_min > 3.0 {
            flags.push(ZzMeasurabilityWarning::FastLimit);
            warnings.push(format!(
                "fast-limit measurability warning (product-only): 2*sqrt(k_AB*k_BA) * T_min = {:.3} > 3.0 (k_ex * T_min is strictly larger)",
                k_ex_lb * t_min
            ));
        }
    }
}

/// Construct a valid positive-rate representative `TwoStateZzParams` strictly inside the open
/// interval `prod / b < k_ab < a` so that all six exact invariants `(a, b, prod, alpha, c_aa, c_bb)`
/// and therefore every predicted curve and `chi2` match identically (Y1).
fn representative_from_invariants(
    a: f64,
    b: f64,
    prod: f64,
    alpha: f64,
    c_aa: f64,
    c_bb: f64,
) -> TwoStateZzParams {
    let k_lo = prod / b.max(1.0e-12);
    let k_hi = a.max(1.0e-12);
    let (k_ab, k_ba, r1_a, r1_b) = if k_lo < k_hi {
        let kab = (k_lo * k_hi).sqrt();
        let kba = prod / kab;
        (kab, kba, a - kab, b - kba)
    } else {
        // Boundary edge case (numerical prod >= a*b): preserve exact a, b, prod without negative R1.
        let kab = a;
        let kba = prod / a.max(1.0e-12);
        (kab, kba, 0.0, (b - kba).max(0.0))
    };
    let eta_b = (alpha / k_ab.max(1.0e-12)).max(1.0e-12);
    TwoStateZzParams {
        k_ab,
        k_ba,
        r1_a,
        r1_b,
        eta_a: 1.0,
        eta_b,
        m_a0: c_aa,
        m_b0: c_bb / eta_b,
    }
}

#[allow(clippy::too_many_arguments)]
fn varpro_m0(
    obs: &[ZzObservation],
    k_ab: f64,
    k_ba: f64,
    r1_a: f64,
    r1_b: f64,
    eta_a: f64,
    eta_b: f64,
    cens_thresh: f64,
) -> (f64, f64, f64) {
    let mut num_a = 0.0;
    let mut den_a = 0.0;
    let mut num_b = 0.0;
    let mut den_b = 0.0;
    for o in obs {
        if o.status != PeakObservationStatus::Observed {
            continue;
        }
        let w = 1.0 / (o.sigma * o.sigma);
        let e = expm_two_state_2x2(k_ab, k_ba, r1_a, r1_b, o.t_mix_s);
        match o.kind {
            ZzPeakKind::AA => {
                let b = eta_a * e[0][0];
                num_a += w * b * o.intensity;
                den_a += w * b * b;
            }
            ZzPeakKind::AB => {
                let b = eta_b * e[1][0];
                num_a += w * b * o.intensity;
                den_a += w * b * b;
            }
            ZzPeakKind::BB => {
                let b = eta_b * e[1][1];
                num_b += w * b * o.intensity;
                den_b += w * b * b;
            }
            ZzPeakKind::BA => {
                let b = eta_a * e[0][1];
                num_b += w * b * o.intensity;
                den_b += w * b * b;
            }
        }
    }
    let m_a0 = if den_a > 0.0 {
        (num_a / den_a).max(1e-12)
    } else {
        1.0
    };
    let m_b0 = if den_b > 0.0 {
        (num_b / den_b).max(1e-12)
    } else {
        1.0
    };
    let p = TwoStateZzParams {
        k_ab,
        k_ba,
        r1_a,
        r1_b,
        m_a0,
        m_b0,
        eta_a,
        eta_b,
    };
    let mut chi2 = 0.0;
    for o in obs {
        let pred = predict_peak_intensity(&p, o.kind, o.t_mix_s);
        let r = obs_residual(o, pred, cens_thresh);
        chi2 += r * r;
    }
    (m_a0, m_b0, chi2)
}

#[inline]
fn obs_residual(o: &ZzObservation, pred: f64, cens_thresh: f64) -> f64 {
    match o.status {
        PeakObservationStatus::Observed => (pred - o.intensity) / o.sigma,
        // One-sided upper-limit residual for left-censored below-noise observations (Z5).
        PeakObservationStatus::MissingBelowNoise => {
            let limit = (cens_thresh * o.sigma).max(o.intensity);
            (pred - limit).max(0.0) / o.sigma
        }
        PeakObservationStatus::Overlapped => 0.0,
    }
}

fn init_four_curve_params(obs: &[ZzObservation], cens_thresh: f64) -> [f64; 7] {
    let obs_aa: Vec<ZzObservation> = obs
        .iter()
        .copied()
        .filter(|o| o.kind == ZzPeakKind::AA && o.status == PeakObservationStatus::Observed)
        .collect();
    let obs_bb: Vec<ZzObservation> = obs
        .iter()
        .copied()
        .filter(|o| o.kind == ZzPeakKind::BB && o.status == PeakObservationStatus::Observed)
        .collect();
    let (_, r1_a_guess) = fit_monoexp(&obs_aa);
    let (_, r1_b_guess) = fit_monoexp(&obs_bb);

    let kex_grid = [0.15, 0.4, 0.8, 1.5, 3.0, 6.0, 12.0, 25.0];
    let pb_grid = [0.08, 0.18, 0.30, 0.45, 0.60, 0.78];
    let eta_grid = [0.5, 0.8, 1.0, 1.3, 1.8];
    let r_scale_grid = [0.6, 1.0, 1.4];

    let mut best_chi2 = f64::INFINITY;
    let mut best = [0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0];
    for &k_ex in &kex_grid {
        for &p_b in &pb_grid {
            let k_ab = k_ex * p_b;
            let k_ba = k_ex * (1.0 - p_b);
            for &eta_r in &eta_grid {
                for &rs in &r_scale_grid {
                    let r1_a = (r1_a_guess * rs - k_ab * 0.3).clamp(0.1, 25.0);
                    let r1_b = (r1_b_guess * rs - k_ba * 0.3).clamp(0.1, 25.0);
                    let (m_a0, m_b0, chi2) =
                        varpro_m0(obs, k_ab, k_ba, r1_a, r1_b, 1.0, eta_r, cens_thresh);
                    if chi2 < best_chi2 {
                        best_chi2 = chi2;
                        best = [k_ab, k_ba, r1_a, r1_b, eta_r, m_a0, m_b0];
                    }
                }
            }
        }
    }
    best
}

type FourCurveSolveOutput = (TwoStateZzParams, f64, Option<Vec<Vec<f64>>>, bool, usize);
type InvariantSolveOutput = ([f64; 6], f64, Option<Vec<Vec<f64>>>, bool);

/// Fit the exact full-rank 6-parameter invariant family `[a, b, ln_prod, ln_alpha, c_aa, c_bb]`.
fn solve_invariant_4curve(
    obs: &[ZzObservation],
    init: TwoStateZzParams,
    cens_thresh: f64,
    max_iters: usize,
) -> Result<InvariantSolveOutput, String> {
    let a0 = (init.r1_a + init.k_ab).max(1e-3);
    let b0 = (init.r1_b + init.k_ba).max(1e-3);
    let p0 = (init.k_ab * init.k_ba).max(1e-8);
    let al0 = (init.eta_ratio() * init.k_ab).max(1e-6);
    let c_aa0 = (init.eta_a * init.m_a0).max(1e-12);
    let c_bb0 = (init.eta_b * init.m_b0).max(1e-12);
    let x0 = [a0.ln(), b0.ln(), p0.ln(), al0.ln(), c_aa0, c_bb0];

    let (x_opt, chi2, jtj, conv) = run_lm(&x0, obs.len(), max_iters, |v, out| {
        let a = v[0].clamp(-8.0, 5.0).exp();
        let b = v[1].clamp(-8.0, 5.0).exp();
        let prod = v[2].clamp(-16.0, 10.0).exp();
        let alpha = v[3].clamp(-12.0, 8.0).exp();
        let c_aa = v[4].max(1e-12);
        let c_bb = v[5].max(1e-12);
        let mut c2 = 0.0;
        for (i, o) in obs.iter().enumerate() {
            let pred =
                predict_invariant_4curve(a, b, prod, alpha, c_aa, c_bb, o.t_mix_s)[o.kind as usize];
            let r = obs_residual(o, pred, cens_thresh);
            out[i] = r;
            c2 += r * r;
        }
        Ok(c2)
    })?;
    let cov = invert_sym_mat(&jtj);
    let vals = [
        x_opt[0].clamp(-8.0, 5.0).exp(),
        x_opt[1].clamp(-8.0, 5.0).exp(),
        x_opt[2].clamp(-16.0, 10.0).exp(),
        x_opt[3].clamp(-12.0, 8.0).exp(),
        x_opt[4].max(1e-12),
        x_opt[5].max(1e-12),
    ];
    Ok((vals, chi2, cov, conv))
}

fn solve_four_curve_from_init(
    obs: &[ZzObservation],
    init: TwoStateZzParams,
    eta_mode: EtaParameterization,
    cens_thresh: f64,
    max_iters: usize,
) -> Result<FourCurveSolveOutput, String> {
    match eta_mode {
        EtaParameterization::Unit | EtaParameterization::FixedRatio { .. } => {
            let eta_b_fixed = match eta_mode {
                EtaParameterization::FixedRatio { eta_ratio, .. } => eta_ratio.max(1.0e-6),
                _ => 1.0,
            };
            let x0 = [
                init.k_ab.max(1e-5).ln(),
                init.k_ba.max(1e-5).ln(),
                init.r1_a.max(1e-4).ln(),
                init.r1_b.max(1e-4).ln(),
                init.m_a0.max(1e-12),
                (init.m_b0 * init.eta_ratio() / eta_b_fixed).max(1e-12),
            ];
            let unpack = |v: &[f64]| TwoStateZzParams {
                k_ab: v[0].clamp(-12.0, 6.0).exp(),
                k_ba: v[1].clamp(-12.0, 6.0).exp(),
                r1_a: v[2].clamp(-8.0, 4.5).exp(),
                r1_b: v[3].clamp(-8.0, 4.5).exp(),
                eta_a: 1.0,
                eta_b: eta_b_fixed,
                m_a0: v[4].max(1e-12),
                m_b0: v[5].max(1e-12),
            };
            let (x_opt, chi2, jtj, conv) = run_lm(&x0, obs.len(), max_iters, |v, out| {
                let p = unpack(v);
                let mut c2 = 0.0;
                for (i, o) in obs.iter().enumerate() {
                    let r = obs_residual(
                        o,
                        predict_peak_intensity(&p, o.kind, o.t_mix_s),
                        cens_thresh,
                    );
                    out[i] = r;
                    c2 += r * r;
                }
                Ok(c2)
            })?;
            Ok((unpack(&x_opt), chi2, invert_sym_mat(&jtj), conv, 6))
        }
        EtaParameterization::RatioSharedR1 => {
            let r1_init = (0.5 * (init.r1_a + init.r1_b)).max(1e-4);
            let x0 = [
                init.k_ab.max(1e-5).ln(),
                init.k_ba.max(1e-5).ln(),
                r1_init.ln(),
                init.eta_ratio().max(1e-3).ln(),
                init.m_a0.max(1e-12),
                init.m_b0.max(1e-12),
            ];
            let unpack = |v: &[f64]| {
                let r1 = v[2].clamp(-8.0, 4.5).exp();
                TwoStateZzParams {
                    k_ab: v[0].clamp(-12.0, 6.0).exp(),
                    k_ba: v[1].clamp(-12.0, 6.0).exp(),
                    r1_a: r1,
                    r1_b: r1,
                    eta_a: 1.0,
                    eta_b: v[3].clamp(-5.0, 5.0).exp(),
                    m_a0: v[4].max(1e-12),
                    m_b0: v[5].max(1e-12),
                }
            };
            let (x_opt, chi2, jtj, conv) = run_lm(&x0, obs.len(), max_iters, |v, out| {
                let p = unpack(v);
                let mut c2 = 0.0;
                for (i, o) in obs.iter().enumerate() {
                    let r = obs_residual(
                        o,
                        predict_peak_intensity(&p, o.kind, o.t_mix_s),
                        cens_thresh,
                    );
                    out[i] = r;
                    c2 += r * r;
                }
                Ok(c2)
            })?;
            Ok((unpack(&x_opt), chi2, invert_sym_mat(&jtj), conv, 6))
        }
        EtaParameterization::Free {
            eta_a_init,
            eta_b_init,
            m0_ref: Some((ma_ref, mb_ref)),
        } => {
            let x0 = [
                init.k_ab.max(1e-5).ln(),
                init.k_ba.max(1e-5).ln(),
                init.r1_a.max(1e-4).ln(),
                init.r1_b.max(1e-4).ln(),
                eta_a_init.max(1e-4).ln(),
                eta_b_init.max(1e-4).ln(),
            ];
            let unpack = |v: &[f64]| TwoStateZzParams {
                k_ab: v[0].clamp(-12.0, 6.0).exp(),
                k_ba: v[1].clamp(-12.0, 6.0).exp(),
                r1_a: v[2].clamp(-8.0, 4.5).exp(),
                r1_b: v[3].clamp(-8.0, 4.5).exp(),
                eta_a: v[4].clamp(-6.0, 6.0).exp(),
                eta_b: v[5].clamp(-6.0, 6.0).exp(),
                m_a0: ma_ref,
                m_b0: mb_ref,
            };
            let (x_opt, chi2, jtj, conv) = run_lm(&x0, obs.len(), max_iters, |v, out| {
                let p = unpack(v);
                let mut c2 = 0.0;
                for (i, o) in obs.iter().enumerate() {
                    let r = obs_residual(
                        o,
                        predict_peak_intensity(&p, o.kind, o.t_mix_s),
                        cens_thresh,
                    );
                    out[i] = r;
                    c2 += r * r;
                }
                Ok(c2)
            })?;
            Ok((unpack(&x_opt), chi2, invert_sym_mat(&jtj), conv, 6))
        }
        // Product-only modes fit in the exact full-rank 6-parameter invariant basis.
        EtaParameterization::Ratio | EtaParameterization::Free { m0_ref: None, .. } => {
            let (inv, chi2, cov, conv) = solve_invariant_4curve(obs, init, cens_thresh, max_iters)?;
            let [a, b, prod, alpha, c_aa, c_bb] = inv;
            let p_rep = representative_from_invariants(a, b, prod, alpha, c_aa, c_bb);
            Ok((p_rep, chi2, cov, conv, 6))
        }
    }
}

/// Fit the full 4-curve two-state longitudinal exchange model (Farrow et al., 1994).
pub fn fit_four_curve(
    dataset: &ZzResidueDataset,
    cfg: &ZzFitConfig,
) -> Result<ZzResidueFitResult, String> {
    dataset.validate()?;
    let counts = dataset.observed_counts();
    let miss = dataset.missing_counts();
    let t_range = dataset.t_range();
    let assumption = cfg.eta_mode.assumption_label();

    let ab_missing = counts[ZzPeakKind::AB as usize] == 0 && miss[ZzPeakKind::AB as usize] > 0;
    let ba_missing = counts[ZzPeakKind::BA as usize] == 0 && miss[ZzPeakKind::BA as usize] > 0;
    if ab_missing || ba_missing {
        let cens = estimate_missing_cross_peak_upper_bound(dataset, cfg.censoring_sigma_threshold)?;
        let mut flags = vec![ZzMeasurabilityWarning::CensoredCrossPeak];
        let mut warnings = cens.warnings.clone();
        if let (Some(ua), Some(ub)) = (cens.k_ab_upper_s_inv, cens.k_ba_upper_s_inv) {
            check_measurability(ua + ub, t_range, &mut flags, &mut warnings);
        }
        return Ok(ZzResidueFitResult {
            residue: dataset.residue.clone(),
            pulse_sequence: dataset.pulse_sequence,
            identifiability: RateIdentifiabilitySource::UpperBoundCensoredOnly,
            eta_assumption: assumption,
            params: None,
            k_ab: None,
            k_ba: None,
            k_ex: None,
            p_b: None,
            product_rate_s2: None,
            r1_a: ZzParamEstimate::from_val_se_opt(cens.r1_a_s_inv, 0.0),
            r1_b: ZzParamEstimate::from_val_se_opt(cens.r1_b_s_inv, 0.0),
            m_a0: ZzParamEstimate::from_val_se_opt(cens.m_a0, 0.0),
            m_b0: ZzParamEstimate::from_val_se_opt(cens.m_b0, 0.0),
            eta_ratio: None,
            censoring: Some(cens),
            chi2: 0.0,
            chi2_red: 0.0,
            n_obs: dataset
                .observations
                .iter()
                .filter(|o| o.status == PeakObservationStatus::Observed)
                .count(),
            n_params: 0,
            dof: 0,
            aicc: 0.0,
            bic: 0.0,
            ci_reliable: false,
            converged: false,
            measurability_flags: flags,
            warnings,
        });
    }

    let obs: Vec<ZzObservation> = dataset
        .observations
        .iter()
        .copied()
        .filter(|o| o.status != PeakObservationStatus::Overlapped)
        .collect();
    if obs.len() <= 6 {
        return Err(format!(
            "residue '{}': full 4-curve fit requires > 6 observations, found {}",
            dataset.residue,
            obs.len()
        ));
    }

    let has_partial_censor = obs
        .iter()
        .any(|o| o.status == PeakObservationStatus::MissingBelowNoise);
    let product_only = cfg.eta_mode.is_product_only();

    let g = init_four_curve_params(&obs, cfg.censoring_sigma_threshold);
    let init_p = TwoStateZzParams {
        k_ab: g[0],
        k_ba: g[1],
        r1_a: g[2],
        r1_b: g[3],
        eta_a: 1.0,
        eta_b: g[4],
        m_a0: g[5],
        m_b0: g[6],
    };

    let mut warnings = Vec::new();
    let mut flags = Vec::new();

    // Z7: Warn on TROSY-tagged data through 2-state model and on ignored timings.
    let mut model_mismatch = false;
    if dataset.pulse_sequence == ZzPulseSequence::Trosy15N {
        model_mismatch = true;
        flags.push(ZzMeasurabilityWarning::ModelMismatch);
        warnings.push(
            "Model mismatch warning: trosy_15n dataset fit with 2-state model omitting eta_z and rho_HH; consider fit_trosy_four_operator"
                .to_string(),
        );
    }
    if dataset.timings.has_active_attenuation() {
        warnings.push(
            "Transfer timing constants in dataset.timings are not propagated by the 2-state fit; supply FixedRatio or use fit_trosy_four_operator"
                .to_string(),
        );
    }
    if let Some(w) = conditional_assumption_warning(cfg.eta_mode) {
        warnings.push(w);
    }
    if has_partial_censor {
        flags.push(ZzMeasurabilityWarning::PartialCensoringBiasRisk);
        warnings.push(
            "Informative left-censoring warning: weak cross-peak delays marked missing_below_noise entered as one-sided upper limits; upward rate bias and under-coverage remain possible"
                .to_string(),
        );
    }

    let (params, chi2, cov, converged, n_params) = solve_four_curve_from_init(
        &obs,
        init_p,
        cfg.eta_mode,
        cfg.censoring_sigma_threshold,
        cfg.max_iters,
    )?;
    let dof = obs.len().saturating_sub(n_params);
    let chi2_red = if dof > 0 { chi2 / dof as f64 } else { 0.0 };
    let poor_gof = dof > 0 && chi2_red > CHI2_RED_WARN_THRESHOLD;
    if poor_gof {
        flags.push(ZzMeasurabilityWarning::PoorGoodnessOfFit);
        warnings.push(format!(
            "Poor goodness-of-fit warning: chi2/dof = {chi2_red:.2} > {CHI2_RED_WARN_THRESHOLD:.1}; CIs marked unreliable and inflated by sqrt(chi2/dof)"
        ));
    }
    let ci_inflate = if poor_gof { chi2_red.sqrt() } else { 1.0 };
    let mut ci_reliable = converged && !poor_gof && !has_partial_censor && !model_mismatch;

    let (aicc, bic) = info_criteria(chi2, n_params, obs.len());

    // Z1: Product-only reporting for unconstrained free Ratio / Free{m0_ref: None}.
    if product_only {
        warnings.push(
            "Gauge symmetry: with free eta_ratio and R1_A != R1_B, only k_AB * k_BA is identifiable; separate k_AB, k_BA, k_ex, p_B, R1_A, R1_B, and eta_ratio are returned as None"
                .to_string(),
        );
        let prod = params.k_ab * params.k_ba;
        // In invariant parameterization [ln_a, ln_b, ln_prod, ln_alpha, c_aa, c_bb], index 2 is ln_prod!
        let mut prod_est = cov.as_ref().and_then(|c| {
            let v = c[2][2];
            if v.is_finite() && v > 0.0 {
                ZzParamEstimate::from_val_se_opt(prod, prod * v.sqrt())
            } else {
                None
            }
        });
        if cfg.mc_replicates > 0 {
            let mut rng = Rng::new(cfg.seed);
            let mut s_prod = Vec::with_capacity(cfg.mc_replicates);
            let pred: Vec<f64> = obs
                .iter()
                .map(|o| predict_peak_intensity(&params, o.kind, o.t_mix_s))
                .collect();
            let mut synth = obs.clone();
            for _ in 0..cfg.mc_replicates {
                for (i, o) in synth.iter_mut().enumerate() {
                    if o.status == PeakObservationStatus::Observed {
                        o.intensity = pred[i] + rng.normal(0.0, o.sigma);
                    }
                }
                if let Ok((inv, _, _, _)) =
                    solve_invariant_4curve(&synth, params, cfg.censoring_sigma_threshold, 30)
                {
                    if inv[2].is_finite() && inv[2] > 0.0 {
                        s_prod.push(inv[2]);
                    }
                }
            }
            if let Some(ref mut pe) = prod_est {
                apply_mc_ci(pe, &mut s_prod);
            }
        }
        if let Some(ref mut pe) = prod_est {
            pe.inflate_by(ci_inflate);
        }
        if prod_est.is_none() {
            ci_reliable = false;
        }
        check_measurability_product(prod, t_range, &mut flags, &mut warnings);
        return Ok(ZzResidueFitResult {
            residue: dataset.residue.clone(),
            pulse_sequence: dataset.pulse_sequence,
            identifiability: if has_partial_censor {
                RateIdentifiabilitySource::PartiallyCensoredFourCurve
            } else {
                RateIdentifiabilitySource::TwoStateProductOnly
            },
            eta_assumption: assumption,
            params: Some(params),
            k_ab: None,
            k_ba: None,
            k_ex: None,
            p_b: None,
            product_rate_s2: prod_est,
            r1_a: None,
            r1_b: None,
            m_a0: None,
            m_b0: None,
            eta_ratio: None,
            censoring: None,
            chi2,
            chi2_red,
            n_obs: obs.len(),
            n_params,
            dof,
            aicc,
            bic,
            ci_reliable,
            converged,
            measurability_flags: flags,
            warnings,
        });
    }

    // Identifiable modes: compute analytical Fisher SEs + optional eta_ratio_sd propagation + MC.
    let se_from_cov = |idx: usize, val: f64, is_log: bool| -> f64 {
        cov.as_ref()
            .and_then(|c| c.get(idx).and_then(|r| r.get(idx)).copied())
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|v| if is_log { val * v.sqrt() } else { v.sqrt() })
            .unwrap_or(f64::NAN)
    };
    let mut k_ab_est =
        ZzParamEstimate::from_val_se_opt(params.k_ab, se_from_cov(0, params.k_ab, true));
    let mut k_ba_est =
        ZzParamEstimate::from_val_se_opt(params.k_ba, se_from_cov(1, params.k_ba, true));
    let mut r1_a_est =
        ZzParamEstimate::from_val_se_opt(params.r1_a, se_from_cov(2, params.r1_a, true));
    let mut r1_b_est = match cfg.eta_mode {
        EtaParameterization::RatioSharedR1 => {
            ZzParamEstimate::from_val_se_opt(params.r1_b, se_from_cov(2, params.r1_b, true))
        }
        _ => ZzParamEstimate::from_val_se_opt(params.r1_b, se_from_cov(3, params.r1_b, true)),
    };
    let mut eta_r_est = match cfg.eta_mode {
        EtaParameterization::RatioSharedR1 => ZzParamEstimate::from_val_se_opt(
            params.eta_ratio(),
            se_from_cov(3, params.eta_ratio(), true),
        ),
        EtaParameterization::Unit => ZzParamEstimate::from_val_se_opt(1.0, 0.0),
        EtaParameterization::FixedRatio {
            eta_ratio,
            eta_ratio_sd,
        } => ZzParamEstimate::from_val_se_opt(eta_ratio, eta_ratio_sd.max(0.0)),
        EtaParameterization::Free {
            m0_ref: Some(_), ..
        } => cov.as_ref().and_then(|c| {
            let v = c[4][4] + c[5][5] - 2.0 * c[4][5];
            (v.is_finite() && v > 0.0)
                .then(|| {
                    ZzParamEstimate::from_val_se_opt(
                        params.eta_ratio(),
                        params.eta_ratio() * v.sqrt(),
                    )
                })
                .flatten()
        }),
        _ => None,
    };
    let (mut m_a0_est, mut m_b0_est) = match cfg.eta_mode {
        EtaParameterization::Free {
            m0_ref: Some(_), ..
        } => (
            ZzParamEstimate::from_val_se_opt(params.m_a0, 0.0),
            ZzParamEstimate::from_val_se_opt(params.m_b0, 0.0),
        ),
        _ => (
            ZzParamEstimate::from_val_se_opt(params.m_a0, se_from_cov(4, params.m_a0, false)),
            ZzParamEstimate::from_val_se_opt(params.m_b0, se_from_cov(5, params.m_b0, false)),
        ),
    };
    let k_ex = params.k_ex();
    let p_b = params.p_b();
    let prod = params.k_ab * params.k_ba;
    let mut k_ex_est = cov.as_ref().and_then(|c| {
        let v = params.k_ab * params.k_ab * c[0][0]
            + 2.0 * params.k_ab * params.k_ba * c[0][1]
            + params.k_ba * params.k_ba * c[1][1];
        (v.is_finite() && v > 0.0)
            .then(|| ZzParamEstimate::from_val_se_opt(k_ex, v.sqrt()))
            .flatten()
    });
    let mut p_b_est = cov.as_ref().and_then(|c| {
        let fac = p_b * (1.0 - p_b);
        let v = fac * fac * (c[0][0] - 2.0 * c[0][1] + c[1][1]);
        (v.is_finite() && v > 0.0)
            .then(|| ZzParamEstimate::from_val_se_opt(p_b, v.sqrt()))
            .flatten()
    });
    let mut prod_est = cov.as_ref().and_then(|c| {
        let v = c[0][0] + 2.0 * c[0][1] + c[1][1];
        (v.is_finite() && v > 0.0)
            .then(|| ZzParamEstimate::from_val_se_opt(prod, prod * v.sqrt()))
            .flatten()
    });

    // Z3: Analytical quadrature propagation of eta_ratio_sd when MC is disabled.
    if let (
        EtaParameterization::FixedRatio {
            eta_ratio,
            eta_ratio_sd,
        },
        0,
    ) = (cfg.eta_mode, cfg.mc_replicates)
    {
        if eta_ratio_sd > 0.0 {
            let h = (0.02 * eta_ratio).max(1.0e-4).min(0.5 * eta_ratio_sd);
            let m_plus = EtaParameterization::FixedRatio {
                eta_ratio: (eta_ratio + h).max(1e-6),
                eta_ratio_sd: 0.0,
            };
            let m_minus = EtaParameterization::FixedRatio {
                eta_ratio: (eta_ratio - h).max(1e-6),
                eta_ratio_sd: 0.0,
            };
            if let (Ok((pp, _, _, _, _)), Ok((pm, _, _, _, _))) = (
                solve_four_curve_from_init(&obs, params, m_plus, cfg.censoring_sigma_threshold, 30),
                solve_four_curve_from_init(
                    &obs,
                    params,
                    m_minus,
                    cfg.censoring_sigma_threshold,
                    30,
                ),
            ) {
                let add_sd = |est: &mut Option<ZzParamEstimate>, vp: f64, vm: f64| {
                    if let Some(ref mut e) = est {
                        let d_sd = ((vp - vm) / (2.0 * h)) * eta_ratio_sd;
                        let se = e.std_err.hypot(d_sd);
                        e.std_err = se;
                        e.ci95_lo = (e.value - Z95 * se).max(0.0);
                        e.ci95_hi = e.value + Z95 * se;
                    }
                };
                add_sd(&mut k_ab_est, pp.k_ab, pm.k_ab);
                add_sd(&mut k_ba_est, pp.k_ba, pm.k_ba);
                add_sd(&mut k_ex_est, pp.k_ex(), pm.k_ex());
                add_sd(&mut p_b_est, pp.p_b(), pm.p_b());
                add_sd(&mut r1_a_est, pp.r1_a, pm.r1_a);
                add_sd(&mut r1_b_est, pp.r1_b, pm.r1_b);
            }
        }
    }

    // Deterministic parametric Monte Carlo (propagating eta_ratio_sd if FixedRatio).
    if cfg.mc_replicates > 0 {
        let mut rng = Rng::new(cfg.seed);
        let mut s_kab = Vec::with_capacity(cfg.mc_replicates);
        let mut s_kba = Vec::with_capacity(cfg.mc_replicates);
        let mut s_kex = Vec::with_capacity(cfg.mc_replicates);
        let mut s_pb = Vec::with_capacity(cfg.mc_replicates);
        let mut s_prod = Vec::with_capacity(cfg.mc_replicates);
        let mut s_r1a = Vec::with_capacity(cfg.mc_replicates);
        let mut s_r1b = Vec::with_capacity(cfg.mc_replicates);
        let mut s_ma0 = Vec::with_capacity(cfg.mc_replicates);
        let mut s_mb0 = Vec::with_capacity(cfg.mc_replicates);
        let mut s_etar = Vec::with_capacity(cfg.mc_replicates);

        let pred: Vec<f64> = obs
            .iter()
            .map(|o| predict_peak_intensity(&params, o.kind, o.t_mix_s))
            .collect();
        let mut synth = obs.clone();
        for _ in 0..cfg.mc_replicates {
            for (i, o) in synth.iter_mut().enumerate() {
                if o.status == PeakObservationStatus::Observed {
                    o.intensity = pred[i] + rng.normal(0.0, o.sigma);
                }
            }
            let rep_eta_mode = match cfg.eta_mode {
                EtaParameterization::FixedRatio {
                    eta_ratio,
                    eta_ratio_sd,
                } if eta_ratio_sd > 0.0 => EtaParameterization::FixedRatio {
                    eta_ratio: (eta_ratio + rng.normal(0.0, eta_ratio_sd)).max(1.0e-4),
                    eta_ratio_sd: 0.0,
                },
                other => other,
            };
            if let Ok((pm, _, _, _, _)) = solve_four_curve_from_init(
                &synth,
                params,
                rep_eta_mode,
                cfg.censoring_sigma_threshold,
                30,
            ) {
                if pm.k_ab.is_finite() && pm.k_ba.is_finite() {
                    s_kab.push(pm.k_ab);
                    s_kba.push(pm.k_ba);
                    s_kex.push(pm.k_ex());
                    s_pb.push(pm.p_b());
                    s_prod.push(pm.k_ab * pm.k_ba);
                    s_r1a.push(pm.r1_a);
                    s_r1b.push(pm.r1_b);
                    s_ma0.push(pm.m_a0);
                    s_mb0.push(pm.m_b0);
                    s_etar.push(pm.eta_ratio());
                }
            }
        }
        apply_mc_ci_opt(&mut k_ab_est, &mut s_kab);
        apply_mc_ci_opt(&mut k_ba_est, &mut s_kba);
        apply_mc_ci_opt(&mut k_ex_est, &mut s_kex);
        apply_mc_ci_opt(&mut p_b_est, &mut s_pb);
        apply_mc_ci_opt(&mut prod_est, &mut s_prod);
        apply_mc_ci_opt(&mut r1_a_est, &mut s_r1a);
        apply_mc_ci_opt(&mut r1_b_est, &mut s_r1b);
        apply_mc_ci_opt(&mut m_a0_est, &mut s_ma0);
        apply_mc_ci_opt(&mut m_b0_est, &mut s_mb0);
        apply_mc_ci_opt(&mut eta_r_est, &mut s_etar);
    }

    if poor_gof {
        for est in [
            &mut k_ab_est,
            &mut k_ba_est,
            &mut k_ex_est,
            &mut p_b_est,
            &mut prod_est,
            &mut r1_a_est,
            &mut r1_b_est,
        ]
        .into_iter()
        .flatten()
        {
            est.inflate_by(ci_inflate);
        }
    }

    check_measurability(k_ex, t_range, &mut flags, &mut warnings);

    Ok(ZzResidueFitResult {
        residue: dataset.residue.clone(),
        pulse_sequence: dataset.pulse_sequence,
        identifiability: if has_partial_censor {
            RateIdentifiabilitySource::PartiallyCensoredFourCurve
        } else {
            RateIdentifiabilitySource::FullFourCurveFit
        },
        eta_assumption: assumption,
        params: Some(params),
        k_ab: k_ab_est,
        k_ba: k_ba_est,
        k_ex: k_ex_est,
        p_b: p_b_est,
        product_rate_s2: prod_est,
        r1_a: r1_a_est,
        r1_b: r1_b_est,
        m_a0: m_a0_est,
        m_b0: m_b0_est,
        eta_ratio: eta_r_est,
        censoring: None,
        chi2,
        chi2_red,
        n_obs: obs.len(),
        n_params,
        dof,
        aicc,
        bic,
        ci_reliable,
        converged,
        measurability_flags: flags,
        warnings,
    })
}

fn apply_mc_ci(est: &mut ZzParamEstimate, samples: &mut [f64]) {
    if samples.len() < 10 {
        return;
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let n = samples.len();
    let mean = samples.iter().sum::<f64>() / n as f64;
    let var = samples.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
    let lo_idx = ((0.025 * (n - 1) as f64).round() as usize).min(n - 1);
    let hi_idx = ((0.975 * (n - 1) as f64).round() as usize).min(n - 1);
    est.std_err = var.sqrt();
    est.ci95_lo = samples[lo_idx];
    est.ci95_hi = samples[hi_idx];
}

fn apply_mc_ci_opt(est: &mut Option<ZzParamEstimate>, samples: &mut [f64]) {
    if let Some(ref mut e) = est {
        apply_mc_ci(e, samples);
    }
}

// ============================================================================
// Global Multi-Residue Fit & Homogeneity Test (F-test + ΔAICc / ΔBIC)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlobalHomogeneityTest {
    pub chi2_global: f64,
    pub chi2_indep: f64,
    pub p_global: usize,
    pub p_indep: usize,
    pub n_obs_total: usize,
    pub df_diff: usize,
    pub df_indep: usize,
    pub f_stat: f64,
    pub f_p_value: f64,
    pub alpha: f64,
    pub aicc_global: f64,
    pub aicc_indep: f64,
    pub delta_aicc: f64,
    pub bic_global: f64,
    pub bic_indep: f64,
    pub delta_bic: f64,
    pub f_test_accepts_global: bool,
    pub aicc_prefers_global: bool,
    pub bic_prefers_global: bool,
    /// `true` when testing full `(k_AB, k_BA)` (`df_diff = 2(R-1)`); `false` when testing only the
    /// product `k_AB * k_BA` (`df_diff = R-1`), which cannot distinguish different rates sharing the same product.
    pub distinguishes_same_product_rates: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlobalZzFitResult {
    pub pulse_sequence: ZzPulseSequence,
    pub identifiability: RateIdentifiabilitySource,
    pub eta_assumption: String,
    /// `None` in product-only (`Ratio` / `Free { m0_ref: None }`) mode.
    pub k_ab_global: Option<ZzParamEstimate>,
    /// `None` in product-only mode.
    pub k_ba_global: Option<ZzParamEstimate>,
    /// `None` in product-only mode.
    pub k_ex_global: Option<ZzParamEstimate>,
    /// `None` in product-only mode.
    pub p_b_global: Option<ZzParamEstimate>,
    /// Always `Some(...)` with finite SE when converged.
    pub product_rate_global: Option<ZzParamEstimate>,
    pub residue_params: Vec<TwoStateZzParams>,
    pub residue_names: Vec<String>,
    pub independent_fits: Vec<ZzResidueFitResult>,
    pub homogeneity: GlobalHomogeneityTest,
    pub converged: bool,
    pub warnings: Vec<String>,
}

/// Globally fit shared `(k_AB, k_BA)` (in full-rank modes) OR shared product `k_AB * k_BA` ONLY
/// (`df_diff = R - 1`, in free-`Ratio` mode) across `datasets` (`len >= 2`), reporting BOTH the
/// extra-sum-of-squares `F`-test and `Delta AICc` / `Delta BIC` side-by-side.
pub fn fit_global_shared_rates(
    datasets: &[ZzResidueDataset],
    cfg: &ZzFitConfig,
) -> Result<GlobalZzFitResult, String> {
    if !cfg.homogeneity_alpha.is_finite()
        || cfg.homogeneity_alpha <= 0.0
        || cfg.homogeneity_alpha >= 1.0
    {
        return Err(format!(
            "homogeneity_alpha must be finite and in (0, 1), got {}",
            cfg.homogeneity_alpha
        ));
    }
    if datasets.len() < 2 {
        return Err("global shared-rate fit requires at least 2 residues".to_string());
    }
    let has_trosy_seq = datasets
        .iter()
        .any(|d| d.pulse_sequence == ZzPulseSequence::Trosy15N);
    let mut indep_cfg = cfg.clone();
    indep_cfg.mc_replicates = 0;

    let mut independent_fits = Vec::with_capacity(datasets.len());
    let mut obs_per_res: Vec<Vec<ZzObservation>> = Vec::with_capacity(datasets.len());
    for ds in datasets {
        let fit = fit_four_curve(ds, &indep_cfg)?;
        if fit.identifiability == RateIdentifiabilitySource::UpperBoundCensoredOnly {
            return Err(format!(
                "residue '{}' is upper-bound censored and cannot join global fit",
                ds.residue
            ));
        }
        independent_fits.push(fit);
        obs_per_res.push(
            ds.observations
                .iter()
                .copied()
                .filter(|o| o.status != PeakObservationStatus::Overlapped)
                .collect(),
        );
    }

    let r_count = datasets.len();
    let n_obs_total: usize = obs_per_res.iter().map(Vec::len).sum();
    let cens_thresh = cfg.censoring_sigma_threshold;

    // Z2: In free-Ratio mode, test shared product k_AB * k_BA ONLY with exact df_diff = R - 1.
    if cfg.eta_mode.is_product_only() {
        let p_indep = 6 * r_count;
        let p_global = 1 + 5 * r_count;
        let ln_prod_mean = independent_fits
            .iter()
            .map(|f| {
                let p = f.params.as_ref().expect("non-censored fit has params");
                (p.k_ab * p.k_ba).max(1e-8).ln()
            })
            .sum::<f64>()
            / r_count as f64;

        let mut x0 = Vec::with_capacity(p_global);
        x0.push(ln_prod_mean);
        for fit in &independent_fits {
            let p = fit.params.as_ref().expect("non-censored fit has params");
            x0.push((p.r1_a + p.k_ab).max(1e-3).ln());
            x0.push((p.r1_b + p.k_ba).max(1e-3).ln());
            x0.push((p.eta_ratio() * p.k_ab).max(1e-6).ln());
            x0.push((p.eta_a * p.m_a0).max(1e-12));
            x0.push((p.eta_b * p.m_b0).max(1e-12));
        }

        let (x_opt, chi2_global, jtj, converged) =
            run_lm(&x0, n_obs_total, cfg.max_iters, |v, out| {
                let prod = v[0].clamp(-16.0, 10.0).exp();
                let mut c2 = 0.0;
                let mut cursor = 0;
                for (ri, obs) in obs_per_res.iter().enumerate() {
                    let base = 1 + 5 * ri;
                    let a = v[base].clamp(-8.0, 5.0).exp();
                    let b = v[base + 1].clamp(-8.0, 5.0).exp();
                    let alpha = v[base + 2].clamp(-12.0, 8.0).exp();
                    let c_aa = v[base + 3].max(1e-12);
                    let c_bb = v[base + 4].max(1e-12);
                    for o in obs {
                        let pred =
                            predict_invariant_4curve(a, b, prod, alpha, c_aa, c_bb, o.t_mix_s)
                                [o.kind as usize];
                        let r = obs_residual(o, pred, cens_thresh);
                        out[cursor] = r;
                        c2 += r * r;
                        cursor += 1;
                    }
                }
                Ok(c2)
            })?;

        let prod_g = x_opt[0].clamp(-16.0, 10.0).exp();
        let mut residue_params = Vec::with_capacity(r_count);
        let mut residue_names = Vec::with_capacity(r_count);
        for ri in 0..r_count {
            let base = 1 + 5 * ri;
            let a = x_opt[base].clamp(-8.0, 5.0).exp();
            let b = x_opt[base + 1].clamp(-8.0, 5.0).exp();
            let alpha = x_opt[base + 2].clamp(-12.0, 8.0).exp();
            let c_aa = x_opt[base + 3].max(1e-12);
            let c_bb = x_opt[base + 4].max(1e-12);
            let gp = representative_from_invariants(a, b, prod_g, alpha, c_aa, c_bb);
            if let Ok((inv_ref, c2_ref, _, _)) =
                solve_invariant_4curve(&obs_per_res[ri], gp, cens_thresh, 40)
            {
                if c2_ref < independent_fits[ri].chi2 {
                    independent_fits[ri].chi2 = c2_ref;
                    independent_fits[ri].params = Some(representative_from_invariants(
                        inv_ref[0], inv_ref[1], inv_ref[2], inv_ref[3], inv_ref[4], inv_ref[5],
                    ));
                }
            }
            residue_params.push(gp);
            residue_names.push(datasets[ri].residue.clone());
        }

        let chi2_indep: f64 = independent_fits.iter().map(|f| f.chi2).sum();
        let df_diff = p_indep - p_global; // = R - 1 exactly!
        let df_indep = n_obs_total.saturating_sub(p_indep);
        let f_stat = if df_diff > 0 && df_indep > 0 && chi2_indep > 0.0 {
            (((chi2_global - chi2_indep).max(0.0)) / df_diff as f64)
                / (chi2_indep / df_indep as f64)
        } else {
            0.0
        };
        let f_p_value = if df_diff > 0 && df_indep > 0 && f_stat > 0.0 {
            let d1 = df_diff as f64;
            let d2 = df_indep as f64;
            regularized_incomplete_beta(d2 / (d2 + d1 * f_stat), 0.5 * d2, 0.5 * d1)
        } else {
            1.0
        };
        let (aicc_global, bic_global) = info_criteria(chi2_global, p_global, n_obs_total);
        let (aicc_indep, bic_indep) = info_criteria(chi2_indep, p_indep, n_obs_total);
        let delta_aicc = aicc_global - aicc_indep;
        let delta_bic = bic_global - bic_indep;

        let cov = invert_sym_mat(&jtj);
        let prod_est = cov.as_ref().and_then(|c| {
            let v = c[0][0];
            (v.is_finite() && v > 0.0)
                .then(|| ZzParamEstimate::from_val_se_opt(prod_g, prod_g * v.sqrt()))
                .flatten()
        });

        let mut warnings = vec![
            "Product-only global homogeneity test (df = R - 1): tests whether k_AB * k_BA is shared across residues and CANNOT distinguish distinct (k_AB, k_BA) pairs sharing the same product"
                .to_string(),
        ];
        if has_trosy_seq {
            warnings.push(
                "Model mismatch warning: trosy_15n dataset(s) fit with 2-state global model omitting eta_z and rho_HH"
                    .to_string(),
            );
        }
        if f_p_value < cfg.homogeneity_alpha {
            warnings.push(format!(
                "Shared product k_AB * k_BA rejected by F-test (F={f_stat:.2}, p={f_p_value:.3e} < alpha={:.3})",
                cfg.homogeneity_alpha
            ));
        }

        return Ok(GlobalZzFitResult {
            pulse_sequence: datasets[0].pulse_sequence,
            identifiability: RateIdentifiabilitySource::TwoStateProductOnly,
            eta_assumption: cfg.eta_mode.assumption_label(),
            k_ab_global: None,
            k_ba_global: None,
            k_ex_global: None,
            p_b_global: None,
            product_rate_global: prod_est,
            residue_params,
            residue_names,
            independent_fits,
            homogeneity: GlobalHomogeneityTest {
                chi2_global,
                chi2_indep,
                p_global,
                p_indep,
                n_obs_total,
                df_diff,
                df_indep,
                f_stat,
                f_p_value,
                alpha: cfg.homogeneity_alpha,
                aicc_global,
                aicc_indep,
                delta_aicc,
                bic_global,
                bic_indep,
                delta_bic,
                f_test_accepts_global: f_p_value >= cfg.homogeneity_alpha,
                aicc_prefers_global: delta_aicc < 0.0,
                bic_prefers_global: delta_bic < 0.0,
                distinguishes_same_product_rates: false,
            },
            converged,
            warnings,
        });
    }

    // Identifiable global shared (k_AB, k_BA) fit with df_diff = 2 * (R - 1).
    let (fixed_eta_opt, fixed_eta_sd, shared_r1): (Option<f64>, f64, bool) = match cfg.eta_mode {
        EtaParameterization::Unit => (Some(1.0), 0.0, false),
        EtaParameterization::FixedRatio {
            eta_ratio,
            eta_ratio_sd,
        } => (Some(eta_ratio.max(1.0e-6)), eta_ratio_sd.max(0.0), false),
        EtaParameterization::RatioSharedR1 => (None, 0.0, true),
        _ => (None, 0.0, false),
    };
    let per_res_params = 4usize;
    let p_global = 2 + per_res_params * r_count;
    let p_indep = (2 + per_res_params) * r_count;

    let ln_kab_mean = independent_fits
        .iter()
        .map(|f| f.params.as_ref().unwrap().k_ab.max(1e-4).ln())
        .sum::<f64>()
        / r_count as f64;
    let ln_kba_mean = independent_fits
        .iter()
        .map(|f| f.params.as_ref().unwrap().k_ba.max(1e-4).ln())
        .sum::<f64>()
        / r_count as f64;

    let mut x0 = Vec::with_capacity(p_global);
    x0.push(ln_kab_mean);
    x0.push(ln_kba_mean);
    for fit in &independent_fits {
        let fp = fit.params.as_ref().unwrap();
        if shared_r1 {
            x0.push((0.5 * (fp.r1_a + fp.r1_b)).max(1e-4).ln());
            x0.push(fp.eta_ratio().max(1e-3).ln());
        } else {
            x0.push(fp.r1_a.max(1e-4).ln());
            x0.push(fp.r1_b.max(1e-4).ln());
        }
        x0.push(fp.m_a0.max(1e-12));
        x0.push(fp.m_b0.max(1e-12));
    }

    let unpack_res =
        |v: &[f64], ri: usize, k_ab: f64, k_ba: f64, eta_ovr: Option<f64>| -> TwoStateZzParams {
            let base = 2 + per_res_params * ri;
            if shared_r1 {
                let r1 = v[base].clamp(-8.0, 4.5).exp();
                TwoStateZzParams {
                    k_ab,
                    k_ba,
                    r1_a: r1,
                    r1_b: r1,
                    eta_a: 1.0,
                    eta_b: v[base + 1].clamp(-5.0, 5.0).exp(),
                    m_a0: v[base + 2].max(1e-12),
                    m_b0: v[base + 3].max(1e-12),
                }
            } else {
                TwoStateZzParams {
                    k_ab,
                    k_ba,
                    r1_a: v[base].clamp(-8.0, 4.5).exp(),
                    r1_b: v[base + 1].clamp(-8.0, 4.5).exp(),
                    eta_a: 1.0,
                    eta_b: eta_ovr.or(fixed_eta_opt).unwrap_or(1.0),
                    m_a0: v[base + 2].max(1e-12),
                    m_b0: v[base + 3].max(1e-12),
                }
            }
        };

    let (x_opt, chi2_global, jtj, converged) =
        run_lm(&x0, n_obs_total, cfg.max_iters, |v, out| {
            let k_ab = v[0].clamp(-12.0, 6.0).exp();
            let k_ba = v[1].clamp(-12.0, 6.0).exp();
            let mut c2 = 0.0;
            let mut cursor = 0;
            for (ri, obs) in obs_per_res.iter().enumerate() {
                let p = unpack_res(v, ri, k_ab, k_ba, None);
                for o in obs {
                    let r = obs_residual(
                        o,
                        predict_peak_intensity(&p, o.kind, o.t_mix_s),
                        cens_thresh,
                    );
                    out[cursor] = r;
                    c2 += r * r;
                    cursor += 1;
                }
            }
            Ok(c2)
        })?;
    let k_ab_g = x_opt[0].clamp(-12.0, 6.0).exp();
    let k_ba_g = x_opt[1].clamp(-12.0, 6.0).exp();
    let k_ex_g = k_ab_g + k_ba_g;
    let p_b_g = k_ab_g / k_ex_g;
    let prod_g = k_ab_g * k_ba_g;

    let mut residue_params = Vec::with_capacity(r_count);
    let mut residue_names = Vec::with_capacity(r_count);
    for ri in 0..r_count {
        let gp = unpack_res(&x_opt, ri, k_ab_g, k_ba_g, None);
        if let Ok((p_ref, chi2_ref, _, _, _)) =
            solve_four_curve_from_init(&obs_per_res[ri], gp, cfg.eta_mode, cens_thresh, 40)
        {
            if chi2_ref < independent_fits[ri].chi2 {
                independent_fits[ri].params = Some(p_ref);
                independent_fits[ri].chi2 = chi2_ref;
            }
        }
        residue_params.push(gp);
        residue_names.push(datasets[ri].residue.clone());
    }

    let chi2_indep: f64 = independent_fits.iter().map(|f| f.chi2).sum();
    let df_diff = p_indep - p_global;
    let df_indep = n_obs_total.saturating_sub(p_indep);
    let f_stat = if df_diff > 0 && df_indep > 0 && chi2_indep > 0.0 {
        (((chi2_global - chi2_indep).max(0.0)) / df_diff as f64) / (chi2_indep / df_indep as f64)
    } else {
        0.0
    };
    let f_p_value = if df_diff > 0 && df_indep > 0 && f_stat > 0.0 {
        let d1 = df_diff as f64;
        let d2 = df_indep as f64;
        regularized_incomplete_beta(d2 / (d2 + d1 * f_stat), 0.5 * d2, 0.5 * d1)
    } else {
        1.0
    };
    let (aicc_global, bic_global) = info_criteria(chi2_global, p_global, n_obs_total);
    let (aicc_indep, bic_indep) = info_criteria(chi2_indep, p_indep, n_obs_total);
    let delta_aicc = aicc_global - aicc_indep;
    let delta_bic = bic_global - bic_indep;

    // Optional propagation of fixed_eta_sd into global k_AB, k_BA errors.
    let (mut vk_ab_ext, mut vk_ba_ext) = (0.0, 0.0);
    if let (Some(er), true) = (fixed_eta_opt, fixed_eta_sd > 0.0) {
        let h = (0.02 * er).max(1.0e-4).min(0.5 * fixed_eta_sd);
        let run_eta = |e_val: f64| {
            run_lm(&x_opt, n_obs_total, 25, |v, out| {
                let k_ab = v[0].clamp(-12.0, 6.0).exp();
                let k_ba = v[1].clamp(-12.0, 6.0).exp();
                let mut c2 = 0.0;
                let mut cursor = 0;
                for (ri, obs) in obs_per_res.iter().enumerate() {
                    let p = unpack_res(v, ri, k_ab, k_ba, Some(e_val));
                    for o in obs {
                        let r = obs_residual(
                            o,
                            predict_peak_intensity(&p, o.kind, o.t_mix_s),
                            cens_thresh,
                        );
                        out[cursor] = r;
                        c2 += r * r;
                        cursor += 1;
                    }
                }
                Ok(c2)
            })
        };
        if let (Ok((xp, _, _, _)), Ok((xm, _, _, _))) =
            (run_eta((er + h).max(1e-6)), run_eta((er - h).max(1e-6)))
        {
            let da = ((xp[0].exp() - xm[0].exp()) / (2.0 * h)) * fixed_eta_sd;
            let db = ((xp[1].exp() - xm[1].exp()) / (2.0 * h)) * fixed_eta_sd;
            vk_ab_ext = da * da;
            vk_ba_ext = db * db;
        }
    }

    let cov = invert_sym_mat(&jtj);
    let k_ab_est = cov.as_ref().and_then(|c| {
        (c[0][0].is_finite() && c[0][0] > 0.0)
            .then(|| {
                ZzParamEstimate::from_val_se_opt(
                    k_ab_g,
                    (k_ab_g * k_ab_g * c[0][0] + vk_ab_ext).sqrt(),
                )
            })
            .flatten()
    });
    let k_ba_est = cov.as_ref().and_then(|c| {
        (c[1][1].is_finite() && c[1][1] > 0.0)
            .then(|| {
                ZzParamEstimate::from_val_se_opt(
                    k_ba_g,
                    (k_ba_g * k_ba_g * c[1][1] + vk_ba_ext).sqrt(),
                )
            })
            .flatten()
    });
    let k_ex_est = cov.as_ref().and_then(|c| {
        let v =
            k_ab_g * k_ab_g * c[0][0] + 2.0 * k_ab_g * k_ba_g * c[0][1] + k_ba_g * k_ba_g * c[1][1];
        (v.is_finite() && v > 0.0)
            .then(|| ZzParamEstimate::from_val_se_opt(k_ex_g, v.sqrt()))
            .flatten()
    });
    let p_b_est = cov.as_ref().and_then(|c| {
        let fac = p_b_g * (1.0 - p_b_g);
        let v = fac * fac * (c[0][0] - 2.0 * c[0][1] + c[1][1]);
        (v.is_finite() && v > 0.0)
            .then(|| ZzParamEstimate::from_val_se_opt(p_b_g, v.sqrt()))
            .flatten()
    });
    let prod_est = cov.as_ref().and_then(|c| {
        let v = c[0][0] + 2.0 * c[0][1] + c[1][1];
        (v.is_finite() && v > 0.0)
            .then(|| ZzParamEstimate::from_val_se_opt(prod_g, prod_g * v.sqrt()))
            .flatten()
    });

    let mut warnings = Vec::new();
    if has_trosy_seq {
        warnings.push(
            "Model mismatch warning: trosy_15n dataset(s) fit with 2-state global model omitting eta_z and rho_HH"
                .to_string(),
        );
    }
    if let Some(w) = conditional_assumption_warning(cfg.eta_mode) {
        warnings.push(w);
    }
    if f_p_value < cfg.homogeneity_alpha {
        warnings.push(format!(
            "Global homogeneity rejected by F-test (F={f_stat:.2}, p={f_p_value:.3e} < alpha={:.3})",
            cfg.homogeneity_alpha
        ));
    }
    if delta_aicc >= 0.0 {
        warnings.push(format!(
            "Independent rates preferred by AICc (delta_AICc={delta_aicc:+.2})"
        ));
    }
    if delta_bic >= 0.0 {
        warnings.push(format!(
            "Independent rates preferred by BIC (delta_BIC={delta_bic:+.2})"
        ));
    }

    Ok(GlobalZzFitResult {
        pulse_sequence: datasets[0].pulse_sequence,
        identifiability: RateIdentifiabilitySource::FullFourCurveFit,
        eta_assumption: cfg.eta_mode.assumption_label(),
        k_ab_global: k_ab_est,
        k_ba_global: k_ba_est,
        k_ex_global: k_ex_est,
        p_b_global: p_b_est,
        product_rate_global: prod_est,
        residue_params,
        residue_names,
        independent_fits,
        homogeneity: GlobalHomogeneityTest {
            chi2_global,
            chi2_indep,
            p_global,
            p_indep,
            n_obs_total,
            df_diff,
            df_indep,
            f_stat,
            f_p_value,
            alpha: cfg.homogeneity_alpha,
            aicc_global,
            aicc_indep,
            delta_aicc,
            bic_global,
            bic_indep,
            delta_bic,
            f_test_accepts_global: f_p_value >= cfg.homogeneity_alpha,
            aicc_prefers_global: delta_aicc < 0.0,
            bic_prefers_global: delta_bic < 0.0,
            distinguishes_same_product_rates: true,
        },
        converged,
        warnings,
    })
}

// ============================================================================
// Temperature Series: Arrhenius & Eyring Fits with Full 2x2 Covariance
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TempRateDatum {
    pub temperature_k: f64,
    pub rate_s_inv: f64,
    pub rate_err_s_inv: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZzArrheniusResult {
    pub ea_kj_per_mol: f64,
    pub ea_se_kj_per_mol: f64,
    pub ln_a: f64,
    pub ln_a_se: f64,
    pub cov_2x2: [[f64; 2]; 2],
    pub corr_ea_lna: f64,
    pub chi2: f64,
    #[serde(default)]
    pub chi2_red: f64,
    pub r_squared: f64,
    pub dof: usize,
    pub weighted: bool,
    #[serde(default)]
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZzEyringResult {
    pub dh_kj_per_mol: f64,
    pub dh_se_kj_per_mol: f64,
    pub ds_j_per_mol_k: f64,
    pub ds_se_j_per_mol_k: f64,
    pub dg_298_kj_per_mol: f64,
    pub cov_2x2: [[f64; 2]; 2],
    pub corr_dh_ds: f64,
    pub chi2: f64,
    #[serde(default)]
    pub chi2_red: f64,
    pub r_squared: f64,
    pub dof: usize,
    pub weighted: bool,
    #[serde(default)]
    pub warnings: Vec<String>,
}

struct LineReg {
    intercept: f64,
    slope: f64,
    cov_ab: [[f64; 2]; 2],
    chi2: f64,
    r_squared: f64,
}

fn weighted_line_fit(x: &[f64], y: &[f64], sigma_y: Option<&[f64]>) -> Result<LineReg, String> {
    let n = x.len();
    if n < 3 {
        return Err("temperature regression requires at least 3 (T, k) points".to_string());
    }
    let weights: Vec<f64> = match sigma_y {
        Some(sig) => sig.iter().map(|s| 1.0 / (s * s)).collect(),
        None => vec![1.0; n],
    };
    let (mut s, mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..n {
        let w = weights[i];
        s += w;
        sx += w * x[i];
        sy += w * y[i];
        sxx += w * x[i] * x[i];
        sxy += w * x[i] * y[i];
    }
    let det = s * sxx - sx * sx;
    if det.abs() <= 1.0e-30 {
        return Err("degenerate temperature points (identical 1/T values)".to_string());
    }
    let slope = (s * sxy - sx * sy) / det;
    let intercept = (sxx * sy - sx * sxy) / det;
    let y_mean = sy / s;
    let (mut chi2, mut sst) = (0.0, 0.0);
    for i in 0..n {
        let r = y[i] - (intercept + slope * x[i]);
        chi2 += weights[i] * r * r;
        let d = y[i] - y_mean;
        sst += weights[i] * d * d;
    }
    let r_squared = if sst > 0.0 {
        (1.0 - chi2 / sst).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let scale = if sigma_y.is_some() {
        1.0
    } else {
        chi2 / (n - 2) as f64
    };
    Ok(LineReg {
        intercept,
        slope,
        cov_ab: [
            [scale * sxx / det, -scale * sx / det],
            [-scale * sx / det, scale * s / det],
        ],
        chi2,
        r_squared,
    })
}

pub fn fit_zz_temperature_series(
    points: &[TempRateDatum],
) -> Result<(ZzEyringResult, ZzArrheniusResult), String> {
    if points.len() < 3 {
        return Err("temperature series fit requires at least 3 (T, k) points".to_string());
    }
    let mut inv_t = Vec::with_capacity(points.len());
    let mut y_arr = Vec::with_capacity(points.len());
    let mut y_eyr = Vec::with_capacity(points.len());
    let mut all_have_err = true;
    let mut sig_ln = Vec::with_capacity(points.len());

    let mut warnings = Vec::new();
    for (i, pt) in points.iter().enumerate() {
        if !pt.temperature_k.is_finite() || pt.temperature_k <= 0.0 {
            return Err(format!("point {i}: temperature_k must be finite and > 0"));
        }
        if !(200.0..=400.0).contains(&pt.temperature_k) {
            warnings.push(format!(
                "point {i}: temperature {:.2} K is outside typical protein NMR range [200, 400] K — verify units (Celsius vs Kelvin)",
                pt.temperature_k
            ));
        }
        if !pt.rate_s_inv.is_finite() || pt.rate_s_inv <= 0.0 {
            return Err(format!("point {i}: rate_s_inv must be finite and > 0"));
        }
        inv_t.push(1.0 / pt.temperature_k);
        y_arr.push(pt.rate_s_inv.ln());
        y_eyr.push((pt.rate_s_inv / pt.temperature_k).ln());
        match pt.rate_err_s_inv {
            Some(err) if err.is_finite() && err > 0.0 => sig_ln.push(err / pt.rate_s_inv),
            _ => all_have_err = false,
        }
    }

    let sig_opt = all_have_err.then_some(sig_ln.as_slice());
    let reg_ey = weighted_line_fit(&inv_t, &y_eyr, sig_opt)?;
    let reg_ar = weighted_line_fit(&inv_t, &y_arr, sig_opt)?;
    let dof = points.len() - 2;
    let ey_chi2_red = if dof > 0 {
        reg_ey.chi2 / dof as f64
    } else {
        0.0
    };
    let ar_chi2_red = if dof > 0 {
        reg_ar.chi2 / dof as f64
    } else {
        0.0
    };

    let r_kj = GAS_CONST_J_PER_MOL_K / 1000.0;
    let r_j = GAS_CONST_J_PER_MOL_K;
    let ln_kb_h = (BOLTZMANN_J_PER_K / PLANCK_J_S).ln();

    let dh_kj = -r_kj * reg_ey.slope;
    let ds_j = r_j * (reg_ey.intercept - ln_kb_h);
    let cov_dh_dh = r_kj * r_kj * reg_ey.cov_ab[1][1];
    let cov_ds_ds = r_j * r_j * reg_ey.cov_ab[0][0];
    let cov_dh_ds = -r_kj * r_j * reg_ey.cov_ab[0][1];
    let se_dh = cov_dh_dh.max(0.0).sqrt();
    let se_ds = cov_ds_ds.max(0.0).sqrt();

    let eyring = ZzEyringResult {
        dh_kj_per_mol: dh_kj,
        dh_se_kj_per_mol: se_dh,
        ds_j_per_mol_k: ds_j,
        ds_se_j_per_mol_k: se_ds,
        dg_298_kj_per_mol: dh_kj - REF_TEMP_K * ds_j / 1000.0,
        cov_2x2: [[cov_dh_dh, cov_dh_ds], [cov_dh_ds, cov_ds_ds]],
        corr_dh_ds: if se_dh > 0.0 && se_ds > 0.0 {
            (cov_dh_ds / (se_dh * se_ds)).clamp(-1.0, 1.0)
        } else {
            0.0
        },
        chi2: reg_ey.chi2,
        chi2_red: ey_chi2_red,
        r_squared: reg_ey.r_squared,
        dof,
        weighted: all_have_err,
        warnings: warnings.clone(),
    };

    let ea_kj = -r_kj * reg_ar.slope;
    let cov_ea_ea = r_kj * r_kj * reg_ar.cov_ab[1][1];
    let cov_lna_lna = reg_ar.cov_ab[0][0];
    let cov_ea_lna = -r_kj * reg_ar.cov_ab[0][1];
    let se_ea = cov_ea_ea.max(0.0).sqrt();
    let se_lna = cov_lna_lna.max(0.0).sqrt();

    let arrhenius = ZzArrheniusResult {
        ea_kj_per_mol: ea_kj,
        ea_se_kj_per_mol: se_ea,
        ln_a: reg_ar.intercept,
        ln_a_se: se_lna,
        cov_2x2: [[cov_ea_ea, cov_ea_lna], [cov_ea_lna, cov_lna_lna]],
        corr_ea_lna: if se_ea > 0.0 && se_lna > 0.0 {
            (cov_ea_lna / (se_ea * se_lna)).clamp(-1.0, 1.0)
        } else {
            0.0
        },
        chi2: reg_ar.chi2,
        chi2_red: ar_chi2_red,
        r_squared: reg_ar.r_squared,
        dof,
        weighted: all_have_err,
        warnings,
    };
    Ok((eyring, arrhenius))
}

// ============================================================================
// Bimolecular Rate Conversion
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BimolecularRateEstimate {
    pub k_app_s_inv: f64,
    pub k_app_err_s_inv: f64,
    pub ligand_conc_m: f64,
    pub ligand_conc_err_m: f64,
    pub k_on_m_inv_s_inv: f64,
    pub k_on_err_m_inv_s_inv: f64,
}

pub fn convert_bimolecular_kon(
    k_app_s_inv: f64,
    k_app_err_s_inv: f64,
    ligand_conc_m: f64,
    ligand_conc_err_m: f64,
) -> Result<BimolecularRateEstimate, String> {
    if !k_app_s_inv.is_finite() || k_app_s_inv <= 0.0 {
        return Err("k_app_s_inv must be finite and > 0".to_string());
    }
    if !k_app_err_s_inv.is_finite() || k_app_err_s_inv < 0.0 {
        return Err("k_app_err_s_inv must be finite and >= 0".to_string());
    }
    if !ligand_conc_m.is_finite() || ligand_conc_m <= 0.0 {
        return Err("ligand_conc_m must be finite and > 0".to_string());
    }
    if !ligand_conc_err_m.is_finite() || ligand_conc_err_m < 0.0 {
        return Err("ligand_conc_err_m must be finite and >= 0".to_string());
    }
    let k_on = k_app_s_inv / ligand_conc_m;
    let rel_err = (k_app_err_s_inv / k_app_s_inv).hypot(ligand_conc_err_m / ligand_conc_m);
    Ok(BimolecularRateEstimate {
        k_app_s_inv,
        k_app_err_s_inv,
        ligand_conc_m,
        ligand_conc_err_m,
        k_on_m_inv_s_inv: k_on,
        k_on_err_m_inv_s_inv: k_on * rel_err,
    })
}

// ============================================================================
// Pure-Rust Linear Algebra & Levenberg–Marquardt Helper
// ============================================================================

fn info_criteria(chi2: f64, k: usize, n: usize) -> (f64, f64) {
    let kf = k as f64;
    let nf = n.max(1) as f64;
    let aic = chi2 + 2.0 * kf;
    let aicc = if n > k + 1 {
        aic + (2.0 * kf * (kf + 1.0)) / (n - k - 1) as f64
    } else {
        f64::INFINITY
    };
    let bic = chi2 + kf * nf.ln();
    (aicc, bic)
}

type LmOutput = (Vec<f64>, f64, Vec<Vec<f64>>, bool);

fn run_lm<F>(x0: &[f64], n_res: usize, max_iters: usize, eval_res: F) -> Result<LmOutput, String>
where
    F: Fn(&[f64], &mut [f64]) -> Result<f64, String>,
{
    let p = x0.len();
    let mut x = x0.to_vec();
    let mut r = vec![0.0; n_res];
    let mut r_plus = vec![0.0; n_res];
    let mut r_minus = vec![0.0; n_res];
    let mut r_try = vec![0.0; n_res];
    let mut jac = vec![0.0; p * n_res];
    let mut jtj = vec![vec![0.0; p]; p];
    let mut jtr = vec![0.0; p];
    let mut a = vec![vec![0.0; p]; p];
    let mut x_try = vec![0.0; p];

    let mut chi2 = eval_res(&x, &mut r)?;
    let mut lambda = 1.0e-3_f64;
    let mut converged = false;

    for _ in 0..max_iters {
        for j in 0..p {
            let h = 1.0e-5 * x[j].abs().max(1.0);
            let orig = x[j];
            x[j] = orig + h;
            let _ = eval_res(&x, &mut r_plus)?;
            x[j] = orig - h;
            let _ = eval_res(&x, &mut r_minus)?;
            x[j] = orig;
            let inv_2h = 0.5 / h;
            let col = &mut jac[j * n_res..(j + 1) * n_res];
            for i in 0..n_res {
                col[i] = (r_plus[i] - r_minus[i]) * inv_2h;
            }
        }
        for j in 0..p {
            let cj = &jac[j * n_res..(j + 1) * n_res];
            jtr[j] = -cj.iter().zip(&r).map(|(a, b)| a * b).sum::<f64>();
            for k in j..p {
                let ck = &jac[k * n_res..(k + 1) * n_res];
                let sum: f64 = cj.iter().zip(ck).map(|(a, b)| a * b).sum();
                jtj[j][k] = sum;
                jtj[k][j] = sum;
            }
        }
        let mut accepted = false;
        for _ in 0..14 {
            for j in 0..p {
                a[j].copy_from_slice(&jtj[j]);
                a[j][j] += lambda * jtj[j][j].max(1.0e-6);
            }
            if let Some(step) = solve_linear_system(&a, &jtr) {
                let max_step = step.iter().fold(0.0_f64, |m, &s| m.max(s.abs()));
                if !max_step.is_finite() {
                    lambda *= 10.0;
                    continue;
                }
                for j in 0..p {
                    x_try[j] = x[j] + step[j];
                }
                if let Ok(chi2_try) = eval_res(&x_try, &mut r_try) {
                    if chi2_try.is_finite() && chi2_try < chi2 {
                        let rel_imp = (chi2 - chi2_try) / chi2.max(1.0e-12);
                        x.copy_from_slice(&x_try);
                        r.copy_from_slice(&r_try);
                        chi2 = chi2_try;
                        lambda = (lambda * 0.3).max(1.0e-10);
                        accepted = true;
                        if rel_imp < 1.0e-10 && max_step < 1.0e-6 {
                            converged = true;
                        }
                        break;
                    }
                }
            }
            lambda = (lambda * 5.0).min(1.0e12);
        }
        if converged || (!accepted && lambda >= 1.0e11) {
            if !accepted && chi2.is_finite() {
                converged = true;
            }
            break;
        }
    }

    for j in 0..p {
        let h = 1.0e-5 * x[j].abs().max(1.0);
        let orig = x[j];
        x[j] = orig + h;
        let _ = eval_res(&x, &mut r_plus)?;
        x[j] = orig - h;
        let _ = eval_res(&x, &mut r_minus)?;
        x[j] = orig;
        let inv_2h = 0.5 / h;
        let col = &mut jac[j * n_res..(j + 1) * n_res];
        for i in 0..n_res {
            col[i] = (r_plus[i] - r_minus[i]) * inv_2h;
        }
    }
    for j in 0..p {
        let cj = &jac[j * n_res..(j + 1) * n_res];
        for k in j..p {
            let ck = &jac[k * n_res..(k + 1) * n_res];
            let sum: f64 = cj.iter().zip(ck).map(|(a, b)| a * b).sum();
            jtj[j][k] = sum;
            jtj[k][j] = sum;
        }
    }
    Ok((x, chi2, jtj, converged))
}

fn solve_linear_system(mat: &[Vec<f64>], rhs: &[f64]) -> Option<Vec<f64>> {
    let n = rhs.len();
    let mut a = mat.to_vec();
    let mut b = rhs.to_vec();
    for i in 0..n {
        let mut piv = i;
        let mut max_abs = a[i][i].abs();
        for r in (i + 1)..n {
            let v = a[r][i].abs();
            if v > max_abs {
                max_abs = v;
                piv = r;
            }
        }
        if max_abs < 1.0e-18 || !max_abs.is_finite() {
            return None;
        }
        if piv != i {
            a.swap(i, piv);
            b.swap(i, piv);
        }
        let diag = a[i][i];
        for r in (i + 1)..n {
            let f = a[r][i] / diag;
            a[r][i] = 0.0;
            for c in (i + 1)..n {
                a[r][c] -= f * a[i][c];
            }
            b[r] -= f * b[i];
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for c in (i + 1)..n {
            sum -= a[i][c] * x[c];
        }
        let v = sum / a[i][i];
        if !v.is_finite() {
            return None;
        }
        x[i] = v;
    }
    Some(x)
}

fn invert_sym_mat(mat: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = mat.len();
    let mut inv = vec![vec![0.0; n]; n];
    let mut e = vec![0.0; n];
    for j in 0..n {
        e.fill(0.0);
        e[j] = 1.0;
        let col = solve_linear_system(mat, &e)?;
        for i in 0..n {
            inv[i][j] = col[i];
        }
    }
    Some(inv)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spectrum::AxisPpm;

    #[test]
    fn expm_2x2_handles_zero_d_and_large_dt() {
        let e = expm_two_state_2x2(0.0, 0.0, 1.5, 1.5, 0.4);
        let expected = (-1.5_f64 * 0.4).exp();
        assert!((e[0][0] - expected).abs() < 1e-14);
        assert!((e[1][1] - expected).abs() < 1e-14);
        assert!(e[0][1].abs() < 1e-15 && e[1][0].abs() < 1e-15);

        let e_big = expm_two_state_2x2(20.0, 30.0, 1.2, 2.0, 5.0);
        for row in e_big {
            for v in row {
                assert!(v.is_finite() && (0.0..=1.0).contains(&v));
            }
        }
    }

    #[test]
    fn peak_link_suggestions_and_overrides() {
        let link = ZzPeakLink::new("G42", (8.20, 110.5), (8.95, 114.2));
        assert_eq!(link.suggested_ab_ppm(), (8.95, 110.5));
        assert_eq!(link.suggested_ba_ppm(), (8.20, 114.2));
        let ov = link.with_overrides(Some((8.98, 110.45)), None);
        assert_eq!(ov.coord_for(ZzPeakKind::AB), (8.98, 110.45));
        assert_eq!(ov.coord_for(ZzPeakKind::BA), (8.20, 114.2));
    }

    #[test]
    fn z4_parser_maps_headers_converts_ms_rejects_unknown_and_sorts_numerically() {
        // Wide format with permuted I_AA,I_AB,I_BA,I_BB and t_mix_ms.
        let csv_swapped = "\
residue,t_mix_ms,I_AA,I_AB,I_BA,I_BB,sigma_AA,sigma_AB,sigma_BA,sigma_BB
10,100,10.0,2.0,3.0,5.0,0.1,0.1,0.1,0.1
9,50,11.0,1.0,4.0,6.0,0.1,0.1,0.1,0.1
";
        let ds =
            parse_zz_intensity_table(csv_swapped, "X", ZzPulseSequence::Conventional15N).unwrap();
        assert_eq!(ds.len(), 2);
        // Numeric sort: 9 before 10!
        assert_eq!(ds[0].residue, "9");
        assert_eq!(ds[1].residue, "10");
        // t_mix_ms = 50 -> 0.05 s
        assert!((ds[0].observations[0].t_mix_s - 0.05).abs() < 1e-12);
        // Order inside row is canonical [AA, BB, AB, BA] with values from mapped header names!
        assert!((ds[1].observations[0].intensity - 10.0).abs() < 1e-12); // AA
        assert!((ds[1].observations[1].intensity - 5.0).abs() < 1e-12); // BB (NOT 2.0!)
        assert!((ds[1].observations[2].intensity - 2.0).abs() < 1e-12); // AB
        assert!((ds[1].observations[3].intensity - 3.0).abs() < 1e-12); // BA

        // Unknown header rejected explicitly.
        let bad_hdr =
            "residue,bogus_col,t_mix_s,I_AA,I_BB,I_AB,I_BA,sigma\n1,2,0.1,1,1,0.1,0.1,0.01\n";
        assert!(parse_zz_intensity_table(bad_hdr, "X", ZzPulseSequence::Conventional15N).is_err());
    }

    #[test]
    fn z8_bilinear_sampling_rejects_out_of_bounds() {
        let ax_h = AxisPpm::from_bounds("1H", 11, 9.0, 8.0, 600.0);
        let ax_n = AxisPpm::from_bounds("15N", 11, 120.0, 110.0, 60.8);
        let mut data = vec![0.0_f32; 11 * 11];
        data[0] = 5.0; // edge corner (9.0, 120.0)
        let plane = Spectrum2D {
            name: "p0".to_string(),
            axis_x: ax_h,
            axis_y: ax_n,
            data,
        };
        // Inside bounds works:
        assert!((sample_spectrum_2d_bilinear(&plane, 9.0, 120.0).unwrap() - 5.0).abs() < 1e-6);
        // Outside bounds returns Err (never Ok(5.0)!):
        assert!(sample_spectrum_2d_bilinear(&plane, 9.5, 120.0).is_err());
        assert!(sample_spectrum_2d_bilinear(&plane, 8.5, 121.0).is_err());
    }

    #[test]
    fn measurability_warnings_fire_for_slow_and_fast_limits() {
        let mut flags = Vec::new();
        let mut warns = Vec::new();
        check_measurability(0.05, Some((0.02, 1.0)), &mut flags, &mut warns);
        assert_eq!(flags, vec![ZzMeasurabilityWarning::SlowLimit]);
        flags.clear();
        warns.clear();
        check_measurability(20.0, Some((0.20, 1.0)), &mut flags, &mut warns);
        assert_eq!(flags, vec![ZzMeasurabilityWarning::FastLimit]);
    }

    #[test]
    fn y4_parser_conflicts_bom_empty_missing_and_large_unitless_t() {
        // 1. Conflicting t_mix_s and t_mix_ms -> Err.
        let both_t =
            "residue,t_mix_s,t_mix_ms,I_AA,I_BB,I_AB,I_BA,sigma\n1,0.1,250,1,1,0.1,0.1,0.01\n";
        assert!(parse_zz_intensity_table(both_t, "X", ZzPulseSequence::Conventional15N).is_err());

        // 2. Duplicate intensity column -> Err.
        let dup_i = "residue,t_mix_s,I_AA,I_AA,I_BB,I_AB,I_BA,sigma\n1,0.1,1,2,1,0.1,0.1,0.01\n";
        assert!(parse_zz_intensity_table(dup_i, "X", ZzPulseSequence::Conventional15N).is_err());

        // 3. Shared status + per-peak status_AB: per-peak strictly wins + emits warning.
        let mixed_st = "residue,t_mix_s,I_AA,I_BB,I_AB,I_BA,sigma,status,status_AB\n1,0.1,1.0,0.5,,0.1,0.01,observed,missing_below_noise\n";
        let (ds_st, w_st) =
            parse_zz_intensity_table_with_warnings(mixed_st, "X", ZzPulseSequence::Conventional15N)
                .unwrap();
        assert_eq!(
            ds_st[0].observations[0].status,
            PeakObservationStatus::Observed
        );
        assert_eq!(
            ds_st[0].observations[2].status,
            PeakObservationStatus::MissingBelowNoise
        );
        assert_eq!(ds_st[0].observations[2].intensity, 0.0);
        assert!(w_st.iter().any(|w| w.contains("per-peak status")));

        // 4. UTF-8 BOM stripped cleanly + unitless t_mix > 10 warns.
        let bom_csv =
            "\u{feff}residue,t_mix,I_AA,I_BB,I_AB,I_BA,sigma\nG5,100,1.0,0.5,0.1,0.1,0.01\n";
        let (ds_bom, w_bom) =
            parse_zz_intensity_table_with_warnings(bom_csv, "X", ZzPulseSequence::Conventional15N)
                .unwrap();
        assert_eq!(ds_bom[0].residue, "G5");
        assert!(w_bom.iter().any(|w| w.contains("unitless mixing-time")));
    }
}
