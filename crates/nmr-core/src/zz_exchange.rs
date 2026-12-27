//! $^{15}\text{N}$ ZZ-exchange / $z$-exchange / EXSY spectroscopy core engine (`Spec 32`).
//!
//! Pure `f64` Rust (`wasm32-unknown-unknown` clean) providing:
//! - Two-state 4-curve longitudinal exchange propagator and joint fitter (`Conventional15N`),
//! - Opt-in 4-operator TROSY longitudinal propagator and fitter (`Trosy15N`:
//!   `Nz^A, 2NzHz^A, Nz^B, 2NzHz^B` with `eta_z` and `rho_HH`) via scaling-and-squaring Padé `[6/6]`,
//! - Miloushev (2008) composite ratio `X(T)` with `denom > 3 * sigma_denom` stability cutoff and
//!   explicit identifiability provenance (`RateIdentifiabilitySource`),
//! - Multi-residue global shared-rate fitting with side-by-side extra-sum-of-squares `F`-test and
//!   `Delta AICc` / `Delta BIC` homogeneity diagnostics,
//! - Weighted Arrhenius (`Ea`, `ln A`) and Eyring (`dH‡`, `dS‡`, `dG‡`) regressions with full
//!   `2x2` covariance matrices and `corr(dH‡, dS‡)`,
//! - Bimolecular `k_on = k_app / [L]` conversion with uncertainty propagation,
//! - Deterministic seeded parametric Monte Carlo confidence intervals, measurability-window
//!   warnings (`k_ex * T_max < 0.1` or `k_ex * T_min > 3.0`), and missing/below-noise cross-peak
//!   upper-bound rate censoring (never silently returning `k = 0`),
//! - TSV/CSV intensity table parsing and 2D plane series extraction (`Spectrum2D`).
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
    /// Peak is below the noise floor (triggers upper-bound rate censoring when a cross-peak is missing).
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

/// Provenance tracking how separate exchange rates are identified.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RateIdentifiabilitySource {
    /// Full 4-curve two-state longitudinal exchange fit (Farrow et al., 1994).
    FullFourCurveFit,
    /// Miloushev (2008) composite ratio `X(T)` alone: only `k_AB * k_BA` and `D` are identified.
    CompositeRatioProductOnly,
    /// Miloushev (2008) composite ratio `X(T)` combined with externally supplied equilibrium populations.
    CompositeRatioWithKnownPopulations,
    /// 4-operator TROSY longitudinal model fit (Li & Palmer, 2009).
    TrosyFourOperatorFit,
    /// One or both cross-peaks missing/below noise: only upper-bound rate limits are reported.
    UpperBoundCensoredOnly,
}

/// Chemical-shift linkage between `AA`, `BB`, `AB`, and `BA` peaks with optional user overrides.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZzPeakLink {
    pub residue: String,
    /// Auto-peak A coordinates `(delta_h_ppm, delta_n_ppm)`.
    pub aa_ppm: (f64, f64),
    /// Auto-peak B coordinates `(delta_h_ppm, delta_n_ppm)`.
    pub bb_ppm: (f64, f64),
    /// Explicit user override for cross-peak `AB` `(delta_h_ppm, delta_n_ppm)`.
    pub override_ab_ppm: Option<(f64, f64)>,
    /// Explicit user override for cross-peak `BA` `(delta_h_ppm, delta_n_ppm)`.
    pub override_ba_ppm: Option<(f64, f64)>,
}

impl ZzPeakLink {
    /// Construct a new link using auto-suggested cross-peak positions.
    pub fn new(residue: impl Into<String>, aa_ppm: (f64, f64), bb_ppm: (f64, f64)) -> Self {
        Self {
            residue: residue.into(),
            aa_ppm,
            bb_ppm,
            override_ab_ppm: None,
            override_ba_ppm: None,
        }
    }

    /// Auto-suggested cross-peak `AB` position: labeled at A (`delta_n_A`), detected at B (`delta_h_B`).
    #[inline]
    pub fn suggested_ab_ppm(&self) -> (f64, f64) {
        (self.bb_ppm.0, self.aa_ppm.1)
    }

    /// Auto-suggested cross-peak `BA` position: labeled at B (`delta_n_B`), detected at A (`delta_h_A`).
    #[inline]
    pub fn suggested_ba_ppm(&self) -> (f64, f64) {
        (self.aa_ppm.0, self.bb_ppm.1)
    }

    /// Effective `AB` coordinate (user override if provided, otherwise auto-suggested).
    #[inline]
    pub fn effective_ab_ppm(&self) -> (f64, f64) {
        self.override_ab_ppm
            .unwrap_or_else(|| self.suggested_ab_ppm())
    }

    /// Effective `BA` coordinate (user override if provided, otherwise auto-suggested).
    #[inline]
    pub fn effective_ba_ppm(&self) -> (f64, f64) {
        self.override_ba_ppm
            .unwrap_or_else(|| self.suggested_ba_ppm())
    }

    /// Effective `(delta_h_ppm, delta_n_ppm)` for any [`ZzPeakKind`].
    #[inline]
    pub fn coord_for(&self, kind: ZzPeakKind) -> (f64, f64) {
        match kind {
            ZzPeakKind::AA => self.aa_ppm,
            ZzPeakKind::BB => self.bb_ppm,
            ZzPeakKind::AB => self.effective_ab_ppm(),
            ZzPeakKind::BA => self.effective_ba_ppm(),
        }
    }

    /// Apply explicit user override for cross-peak `AB` and/or `BA`.
    pub fn with_overrides(mut self, ab: Option<(f64, f64)>, ba: Option<(f64, f64)>) -> Self {
        self.override_ab_ppm = ab;
        self.override_ba_ppm = ba;
        self
    }
}

/// Optional pulse-sequence coherence-transfer and evolution timing constants.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ZzTransferTimings {
    /// Total forward + reverse INEPT period `tau_inept` (`s`).
    pub tau_inept_s: f64,
    /// TROSY / ST2-PT selection transfer period `tau_trosy` (`s`).
    pub tau_trosy_s: f64,
    /// Maximum indirect (`15N`) evolution time `t1_max` (`s`).
    pub t1_max_s: f64,
    /// Optional state-A transverse relaxation rate during transfer/evolution (`s^-1`).
    pub r2_a_s_inv: Option<f64>,
    /// Optional state-B transverse relaxation rate during transfer/evolution (`s^-1`).
    pub r2_b_s_inv: Option<f64>,
}

impl ZzTransferTimings {
    /// Compute state-specific transfer attenuation factors `(eta_t_a, eta_t_b)` from optional
    /// transverse rates `R2_A, R2_B`. Returns `(1.0, 1.0)` when transverse rates are absent.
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
    /// Mixing time `T` (`s`), may be `>= 0` (non-zero `T_min` supported).
    pub t_mix_s: f64,
    /// Measured peak height or integrated volume.
    pub intensity: f64,
    /// `1-sigma` measurement uncertainty (or noise floor when `MissingBelowNoise`).
    pub sigma: f64,
    /// Observation status (`Observed`, `Overlapped`, `MissingBelowNoise`).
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
    /// Minimum and maximum mixing times among observed or censored rows.
    pub fn t_range(&self) -> Option<(f64, f64)> {
        let mut t_min = f64::INFINITY;
        let mut t_max = f64::NEG_INFINITY;
        for obs in &self.observations {
            if obs.status != PeakObservationStatus::Overlapped && obs.t_mix_s.is_finite() {
                t_min = t_min.min(obs.t_mix_s);
                t_max = t_max.max(obs.t_mix_s);
            }
        }
        if t_min.is_finite() && t_max.is_finite() {
            Some((t_min, t_max))
        } else {
            None
        }
    }

    /// Count valid `Observed` measurements per [`ZzPeakKind`].
    pub fn observed_counts(&self) -> [usize; 4] {
        let mut counts = [0usize; 4];
        for obs in &self.observations {
            if obs.status == PeakObservationStatus::Observed {
                counts[obs.kind as usize] += 1;
            }
        }
        counts
    }

    /// Count `MissingBelowNoise` measurements per [`ZzPeakKind`].
    pub fn missing_counts(&self) -> [usize; 4] {
        let mut counts = [0usize; 4];
        for obs in &self.observations {
            if obs.status == PeakObservationStatus::MissingBelowNoise {
                counts[obs.kind as usize] += 1;
            }
        }
        counts
    }

    /// Validate all measurements for finiteness, non-negative mixing times, and positive sigmas.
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

/// Measurability-window warning flags emitted when `k_ex` falls outside the sampled delay window.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ZzMeasurabilityWarning {
    /// `k_ex * T_max < 0.1`: exchange is too slow relative to the longest mixing time.
    SlowLimit,
    /// `k_ex * T_min > 3.0`: exchange is largely equilibrated before the earliest mixing time.
    FastLimit,
    /// Missing or below-noise cross-peaks prevent point estimation of one or both rates.
    CensoredCrossPeak,
    /// Denominator `I_AA * I_BB - I_AB * I_BA` dropped below `3 * sigma_denom` at some delays.
    MiloushevDenominatorCutoff,
}

// ============================================================================
// Parameterization & Configuration
// ============================================================================

/// Parameterization for state-specific transfer/linewidth efficiency factors `(eta_A, eta_B)`.
///
/// **Identifiability note (algebraic gauge symmetry):** When both `R1_A != R1_B` and
/// `eta_ratio = eta_B / eta_A` are completely unconstrained, the 4-curve longitudinal exchange
/// equations possess an exact 1D continuous gauge symmetry:
/// `(k_AB, k_BA, R1_A, R1_B, M_B0, eta_ratio) -> (c*k_AB, k_BA/c, R1_A+(1-c)*k_AB, R1_B+(1-1/c)*k_BA, c*M_B0, eta_ratio/c)`
/// leaving `k_AB * k_BA`, `R1_A + k_AB`, and `R1_B + k_BA` identically invariant.
/// Full-rank recovery of separate `(k_AB, k_BA)` is achieved via [`Self::Unit`],
/// [`Self::FixedRatio`], [`Self::RatioSharedR1`], or [`Self::Free`] with `m0_ref`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum EtaParameterization {
    /// Default: fix `eta_A = 1.0` and fit the relative ratio `eta_ratio = eta_B / eta_A > 0`
    /// freely alongside `(k_AB, k_BA, R1_A, R1_B, M_A0, M_B0)`. Emits an explicit collinearity
    /// warning when the Jacobian is rank-deficient along the gauge direction.
    #[default]
    Ratio,
    /// Fix `eta_A = 1.0` and `eta_B = eta_ratio` (e.g., from measured linewidth ratio or
    /// [`ZzTransferTimings::transfer_attenuation`]), yielding a full-rank 6-parameter fit even
    /// with unequal `R1_A != R1_B`.
    FixedRatio { eta_ratio: f64 },
    /// Fit `eta_ratio = eta_B / eta_A` freely under `R1_A == R1_B == R1`, yielding a full-rank
    /// 6-parameter fit even with unknown unequal linewidths `eta_A != eta_B`.
    RatioSharedR1,
    /// Standard Farrow (1994) unit-efficiency mode (`eta_A = eta_B = 1.0`, e.g., integrated peak
    /// volumes), yielding a full-rank 6-parameter fit with `R1_A != R1_B`.
    Unit,
    /// Optional free `eta_A` and `eta_B` fit. When `m0_ref` is provided (`(M_A0, M_B0)`), both
    /// `eta_A` and `eta_B` are independently identifiable; otherwise `eta_A` is anchored at
    /// `eta_a_init` to remove the exact overall scale degeneracy and a warning is emitted.
    Free {
        eta_a_init: f64,
        eta_b_init: f64,
        m0_ref: Option<(f64, f64)>,
    },
}

/// Configuration for two-state 4-curve and global ZZ-exchange fitting.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZzFitConfig {
    pub eta_mode: EtaParameterization,
    /// Number of deterministic parametric Monte Carlo replicates for 95% CIs (`0` disables MC).
    pub mc_replicates: usize,
    /// Deterministic PRNG seed for parametric Monte Carlo.
    pub seed: u64,
    /// Maximum Levenberg–Marquardt iterations.
    pub max_iters: usize,
    /// Sigma threshold for missing/below-noise cross-peak upper-bound rate censoring (default `3.0`).
    pub censoring_sigma_threshold: f64,
    /// Significance level `alpha` for global homogeneity `F`-test (default `0.05`).
    pub homogeneity_alpha: f64,
    /// Optional known ratio `k_AB / k_BA` for resolving separate rates from Miloushev `X(T)`.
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

/// Parameter estimate with standard error and optional Monte Carlo 95% confidence interval.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZzParamEstimate {
    pub value: f64,
    pub std_err: f64,
    pub ci95_lo: f64,
    pub ci95_hi: f64,
}

impl ZzParamEstimate {
    fn from_val_se(value: f64, std_err: f64) -> Self {
        let se = if std_err.is_finite() {
            std_err.max(0.0)
        } else {
            f64::NAN
        };
        let z95 = 1.959_963_984_540_054;
        Self {
            value,
            std_err: se,
            ci95_lo: if se.is_finite() {
                (value - z95 * se).max(0.0)
            } else {
                f64::NAN
            },
            ci95_hi: if se.is_finite() {
                value + z95 * se
            } else {
                f64::NAN
            },
        }
    }
}

// ============================================================================
// Intensity Table Parser (TSV/CSV) & 2D Plane Series Extractor
// ============================================================================

/// Parse ZZ-exchange intensity table rows from TSV or CSV text.
///
/// Expected columns (header optional, case-insensitive, tab or comma delimited):
/// - `residue,kind,t_mix_s,intensity,sigma[,status]` (6 columns), OR
/// - `kind,t_mix_s,intensity,sigma[,status]` (5 columns, assigned to `default_residue`), OR
/// - `residue,t_mix_s,I_AA,I_BB,I_AB,I_BA,sigma_AA,sigma_BB,sigma_AB,sigma_BA` (wide format).
///
/// Duplicate mixing times and non-zero `T_min` are preserved verbatim.
pub fn parse_zz_intensity_table(
    text: &str,
    default_residue: &str,
    pulse_sequence: ZzPulseSequence,
) -> Result<Vec<ZzResidueDataset>, String> {
    let mut grouped: BTreeMap<String, Vec<ZzObservation>> = BTreeMap::new();
    let mut delim: Option<char> = None;
    let mut wide_mode = false;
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
            let low = cols[0].to_ascii_lowercase();
            let looks_header = low == "residue"
                || low == "res"
                || low == "seq_id"
                || low == "kind"
                || low == "peak"
                || low == "peak_kind"
                || low == "t_mix"
                || low == "t_mix_s";
            if looks_header {
                let joined = cols.join(",").to_ascii_lowercase();
                wide_mode = joined.contains("i_aa") || joined.contains("aa_intensity");
                continue;
            }
            if cols.len() >= 10 {
                wide_mode = true;
            }
        }

        if wide_mode {
            if cols.len() < 10 {
                return Err(format!(
                    "line {}: wide format requires at least 10 columns, found {}",
                    line_idx + 1,
                    cols.len()
                ));
            }
            let residue = cols[0].to_string();
            let t_mix_s = parse_f64_col(cols[1], line_idx + 1, "t_mix_s")?;
            let kinds = ZzPeakKind::ALL;
            let entry = grouped.entry(residue).or_default();
            for (k_i, kind) in kinds.iter().enumerate() {
                let intensity = parse_f64_col(cols[2 + k_i], line_idx + 1, kind.as_str())?;
                let sigma = parse_f64_col(cols[6 + k_i], line_idx + 1, "sigma")?;
                let status = if cols.len() >= 14 {
                    PeakObservationStatus::parse_label(cols[10 + k_i])?
                } else {
                    PeakObservationStatus::Observed
                };
                entry.push(ZzObservation {
                    kind: *kind,
                    t_mix_s,
                    intensity,
                    sigma,
                    status,
                });
            }
        } else {
            // Long format: either (residue, kind, t_mix_s, intensity, sigma, [status])
            // or (kind, t_mix_s, intensity, sigma, [status]).
            let has_res = ZzPeakKind::parse_label(cols[0]).is_err();
            let offset = usize::from(has_res);
            if cols.len() < offset + 4 {
                return Err(format!(
                    "line {}: long format requires at least {} columns, found {}",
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
            let intensity = parse_f64_col(cols[offset + 2], line_idx + 1, "intensity")?;
            let sigma = parse_f64_col(cols[offset + 3], line_idx + 1, "sigma")?;
            let status = if cols.len() > offset + 4 {
                PeakObservationStatus::parse_label(cols[offset + 4])
                    .map_err(|e| format!("line {}: {e}", line_idx + 1))?
            } else {
                PeakObservationStatus::Observed
            };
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
    Ok(out)
}

fn parse_f64_col(s: &str, line: usize, name: &str) -> Result<f64, String> {
    s.parse::<f64>()
        .map_err(|_| format!("line {line}: invalid float '{s}' for column '{name}'"))
}

/// Bilinearly sample a 2D spectrum at `(h_ppm, n_ppm)`.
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
    let fx_c = fx.clamp(0.0, (nx - 1) as f64);
    let fy_c = fy.clamp(0.0, (ny - 1) as f64);
    let x0 = fx_c.floor() as usize;
    let y0 = fy_c.floor() as usize;
    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let tx = fx_c - x0 as f64;
    let ty = fy_c - y0 as f64;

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
///
/// Uses [`ZzPeakLink::coord_for`] (respecting explicit user overrides for `AB`/`BA`), bilinearly
/// samples each plane, and flags intensities below `below_noise_sigma_mult * plane_noise` as
/// [`PeakObservationStatus::MissingBelowNoise`] when `below_noise_sigma_mult` is `Some`.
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
    /// Forward exchange rate `A -> B` (`s^-1`).
    pub k_ab: f64,
    /// Reverse exchange rate `B -> A` (`s^-1`).
    pub k_ba: f64,
    /// State-A longitudinal relaxation rate `R1_A` (`s^-1`).
    pub r1_a: f64,
    /// State-B longitudinal relaxation rate `R1_B` (`s^-1`).
    pub r1_b: f64,
    /// Initial state-A longitudinal magnetization `M_A0`.
    pub m_a0: f64,
    /// Initial state-B longitudinal magnetization `M_B0`.
    pub m_b0: f64,
    /// State-A detection/transfer efficiency `eta_A` (`1.0` in `Ratio` mode).
    pub eta_a: f64,
    /// State-B detection/transfer efficiency `eta_B` (`eta_ratio` in `Ratio` mode).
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
///
/// Handles both the degenerate limit `D -> 0` (via Taylor expansion) and large `D * T`
/// (factoring `exp(lambda_+ * T) <= 1` so exponentials never overflow).
#[inline]
pub fn expm_two_state_2x2(k_ab: f64, k_ba: f64, r1_a: f64, r1_b: f64, t: f64) -> [[f64; 2]; 2] {
    let a = r1_a + k_ab;
    let b = r1_b + k_ba;
    let sigma = 0.5 * (a + b);
    let delta = a - b;
    let d = (delta * delta + 4.0 * k_ab * k_ba).sqrt();
    let half_d = 0.5 * d;
    let dt = d * t;

    // Exact cancellation-free formula for lambda_+ = -sigma + d/2 <= 0.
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
        // (1 - exp(-d*t)) / d = t * sum_{n>=0} (-dt)^n / (n+1)!
        t * (1.0 - dt * (0.5 - dt * (1.0 / 6.0 - dt * (1.0 / 24.0 - dt / 120.0))))
    };

    let e_aa = e_plus * (cosh_s - 0.5 * delta * s_t);
    let e_bb = e_plus * (cosh_s + 0.5 * delta * s_t);
    let e_ba = e_plus * k_ab * s_t; // flux A -> B
    let e_ab = e_plus * k_ba * s_t; // flux B -> A

    [[e_aa, e_ab], [e_ba, e_bb]]
}

/// Evaluate predicted `[I_AA, I_BB, I_AB, I_BA]` intensities at mixing time `t`.
#[inline]
pub fn predict_four_curve(p: &TwoStateZzParams, t: f64) -> [f64; 4] {
    let e = expm_two_state_2x2(p.k_ab, p.k_ba, p.r1_a, p.r1_b, t);
    let i_aa = p.eta_a * p.m_a0 * e[0][0];
    let i_bb = p.eta_b * p.m_b0 * e[1][1];
    let i_ab = p.eta_b * p.m_a0 * e[1][0];
    let i_ba = p.eta_a * p.m_b0 * e[0][1];
    [i_aa, i_bb, i_ab, i_ba]
}

/// Evaluate a single [`ZzPeakKind`] intensity at mixing time `t`.
#[inline]
pub fn predict_peak_intensity(p: &TwoStateZzParams, kind: ZzPeakKind, t: f64) -> f64 {
    predict_four_curve(p, t)[kind as usize]
}

// ============================================================================
// Four-Operator TROSY Longitudinal Model (Li & Palmer 2009; Sahu et al. 2007)
// ============================================================================

/// Parameters for the 4-operator TROSY longitudinal model
/// `(Nz^A, 2NzHz^A, Nz^B, 2NzHz^B)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrosyFourOpParams {
    pub k_ab: f64,
    pub k_ba: f64,
    pub r1_a: f64,
    pub r1_b: f64,
    /// Longitudinal DD/CSA cross-correlated relaxation rate `eta_z` in state A (`s^-1`).
    pub eta_z_a: f64,
    /// Longitudinal DD/CSA cross-correlated relaxation rate `eta_z` in state B (`s^-1`).
    pub eta_z_b: f64,
    /// Amide proton spin-flip rate `rho_HH` in state A (`s^-1`).
    pub rho_hh_a: f64,
    /// Amide proton spin-flip rate `rho_HH` in state B (`s^-1`).
    pub rho_hh_b: f64,
    pub m_a0: f64,
    pub m_b0: f64,
    pub eta_a: f64,
    pub eta_b: f64,
    /// Preparation weights `(w_Nz, w_2NzHz)` for state A (default `[0.5, 0.5]` = `Nz^alpha`).
    pub prep_weights_a: [f64; 2],
    /// Preparation weights `(w_Nz, w_2NzHz)` for state B (default `[0.5, 0.5]` = `Nz^alpha`).
    pub prep_weights_b: [f64; 2],
    /// Detection weights `(w_Nz, w_2NzHz)` for state A (default `[1.0, 1.0]`).
    pub detect_weights_a: [f64; 2],
    /// Detection weights `(w_Nz, w_2NzHz)` for state B (default `[1.0, 1.0]`).
    pub detect_weights_b: [f64; 2],
}

impl TrosyFourOpParams {
    /// Construct standard TROSY-selected initial/detection weights (`0.5 (Nz + 2NzHz)`).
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

    /// Build the `4x4` longitudinal relaxation/exchange matrix `L_4` in basis
    /// `[Nz^A, 2NzHz^A, Nz^B, 2NzHz^B]`.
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

/// Compute `exp(L_4 * t)` using Higham scaling-and-squaring `[6/6]` Padé (`nmr_core::cest::expm_pade66`).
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

/// Predict `[I_AA, I_BB, I_AB, I_BA]` under the 4-operator TROSY longitudinal model with optional
/// transfer-period attenuation from `timings`.
pub fn predict_trosy_four_op(
    p: &TrosyFourOpParams,
    t: f64,
    timings: &ZzTransferTimings,
) -> Result<[f64; 4], String> {
    let e = expm_trosy_4x4(p, t)?;
    let (att_a, att_b) = timings.transfer_attenuation();
    // Origin state undergoes half the total transfer/evolution attenuation and destination state
    // undergoes the other half (forward INEPT/t1 on origin, reverse INEPT/TROSY on destination).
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
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrosyFourOpFitResult {
    pub residue: String,
    pub pulse_sequence: ZzPulseSequence,
    pub identifiability: RateIdentifiabilitySource,
    pub params: TrosyFourOpParams,
    pub k_ab: ZzParamEstimate,
    pub k_ba: ZzParamEstimate,
    pub k_ex: f64,
    pub p_b: f64,
    pub chi2: f64,
    pub dof: usize,
    pub aicc: f64,
    pub bic: f64,
    pub converged: bool,
    pub warnings: Vec<String>,
}

/// Fit the 4-operator TROSY longitudinal model (`Nz^A, 2NzHz^A, Nz^B, 2NzHz^B`).
///
/// Uses a two-stage strategy: first initializes `(k_AB, k_BA, R1_A, R1_B, M_A0, M_B0, eta_ratio)`
/// from the 2-state 4-curve fit, then jointly refines with shared `(eta_z, rho_HH)` (or per-state
/// when `per_state_cross_relax` is true and enough observations exist).
pub fn fit_trosy_four_operator(
    dataset: &ZzResidueDataset,
    cfg: &ZzFitConfig,
    per_state_cross_relax: bool,
) -> Result<TrosyFourOpFitResult, String> {
    dataset.validate()?;
    let init = fit_four_curve(dataset, cfg)?;
    let obs: Vec<ZzObservation> = dataset
        .observations
        .iter()
        .copied()
        .filter(|o| o.status == PeakObservationStatus::Observed)
        .collect();

    let n_params = if per_state_cross_relax { 11 } else { 9 };
    if obs.len() <= n_params {
        return Err(format!(
            "TROSY 4-operator fit needs > {n_params} observed points, found {}",
            obs.len()
        ));
    }

    let fixed_eta_ratio: Option<f64> = match cfg.eta_mode {
        EtaParameterization::Unit => Some(1.0),
        EtaParameterization::FixedRatio { eta_ratio } => Some(eta_ratio.max(1.0e-6)),
        _ => None,
    };

    let (att_a, att_b) = dataset.timings.transfer_attenuation();
    let ratio_init = fixed_eta_ratio
        .unwrap_or_else(|| (init.params.eta_ratio() * att_a / att_b.max(1e-12)).clamp(0.05, 20.0));

    let n_params =
        if per_state_cross_relax { 11 } else { 9 } - usize::from(fixed_eta_ratio.is_some());
    if obs.len() <= n_params {
        return Err(format!(
            "TROSY 4-operator fit needs > {n_params} observed points, found {}",
            obs.len()
        ));
    }

    // Parameter vector:
    // [ln k_ab, ln k_ba, ln r1_a, ln r1_b, M_a0, M_b0, eta_z_a, rho_hh_a, (eta_z_b, rho_hh_b), (ln eta_ratio)]
    let mut x = vec![
        init.params.k_ab.max(1e-4).ln(),
        init.params.k_ba.max(1e-4).ln(),
        init.params.r1_a.max(1e-3).ln(),
        init.params.r1_b.max(1e-3).ln(),
        init.params.m_a0.max(1e-6),
        init.params.m_b0.max(1e-6),
        -0.1, // eta_z_a
        0.5,  // rho_hh_a
    ];
    if per_state_cross_relax {
        x.push(-0.1);
        x.push(0.5);
    }
    if fixed_eta_ratio.is_none() {
        x.push(ratio_init.ln());
    }

    let unpack = |v: &[f64]| -> TrosyFourOpParams {
        let eta_z_a = v[6].clamp(-10.0, 10.0);
        let rho_hh_a = v[7].clamp(0.0, 30.0);
        let (eta_z_b, rho_hh_b, next_idx) = if per_state_cross_relax {
            (v[8].clamp(-10.0, 10.0), v[9].clamp(0.0, 30.0), 10)
        } else {
            (eta_z_a, rho_hh_a, 8)
        };
        let eta_r = fixed_eta_ratio.unwrap_or_else(|| v[next_idx].clamp(-4.0, 4.0).exp());
        TrosyFourOpParams::trosy_defaults(
            v[0].clamp(-10.0, 6.0).exp(),
            v[1].clamp(-10.0, 6.0).exp(),
            v[2].clamp(-6.0, 4.0).exp(),
            v[3].clamp(-6.0, 4.0).exp(),
            eta_z_a,
            eta_z_b,
            rho_hh_a,
            rho_hh_b,
            v[4].max(1e-12),
            v[5].max(1e-12),
            eta_r,
        )
    };

    let timings = dataset.timings;
    let eval_res = |v: &[f64], out: &mut [f64]| -> Result<f64, String> {
        let p = unpack(v);
        let mut chi2 = 0.0;
        for (i, o) in obs.iter().enumerate() {
            let pred = predict_trosy_four_op(&p, o.t_mix_s, &timings)?[o.kind as usize];
            let r = (pred - o.intensity) / o.sigma;
            out[i] = r;
            chi2 += r * r;
        }
        Ok(chi2)
    };

    let (x_opt, chi2, jtj, converged) = run_lm(&x, obs.len(), cfg.max_iters, eval_res)?;
    let p_opt = unpack(&x_opt);
    let dof = obs.len().saturating_sub(n_params);
    let cov = invert_sym_mat(&jtj);
    let se_lnk_ab = cov
        .as_ref()
        .and_then(|c| (c[0][0].is_finite() && c[0][0] > 0.0).then(|| c[0][0].sqrt()))
        .unwrap_or(f64::NAN);
    let se_lnk_ba = cov
        .as_ref()
        .and_then(|c| (c[1][1].is_finite() && c[1][1] > 0.0).then(|| c[1][1].sqrt()))
        .unwrap_or(f64::NAN);
    let k_ab_est = ZzParamEstimate::from_val_se(p_opt.k_ab, p_opt.k_ab * se_lnk_ab);
    let k_ba_est = ZzParamEstimate::from_val_se(p_opt.k_ba, p_opt.k_ba * se_lnk_ba);
    let (aicc, bic) = info_criteria(chi2, n_params, obs.len());

    let mut warnings = init.warnings;
    if dataset.pulse_sequence != ZzPulseSequence::Trosy15N {
        warnings
            .push("4-operator TROSY model applied to dataset not tagged as trosy_15n".to_string());
    }

    Ok(TrosyFourOpFitResult {
        residue: dataset.residue.clone(),
        pulse_sequence: dataset.pulse_sequence,
        identifiability: RateIdentifiabilitySource::TrosyFourOperatorFit,
        params: p_opt,
        k_ab: k_ab_est,
        k_ba: k_ba_est,
        k_ex: p_opt.k_ab + p_opt.k_ba,
        p_b: if p_opt.k_ab + p_opt.k_ba > 0.0 {
            p_opt.k_ab / (p_opt.k_ab + p_opt.k_ba)
        } else {
            0.0
        },
        chi2,
        dof,
        aicc,
        bic,
        converged,
        warnings,
    })
}

// ============================================================================
// Miloushev (2008) Composite Ratio X(T)
// ============================================================================

/// Theoretical Miloushev (2008) composite ratio:
/// `X(T) = (4 * k_AB * k_BA / D^2) * sinh^2(D * T / 2)`,
/// where `D^2 = (R1_A - R1_B + k_AB - k_BA)^2 + 4 * k_AB * k_BA`.
#[inline]
pub fn miloushev_x_theory(k_ab: f64, k_ba: f64, r1_a: f64, r1_b: f64, t: f64) -> f64 {
    let prod = k_ab * k_ba;
    let delta = (r1_a - r1_b) + (k_ab - k_ba);
    let d_sq = delta * delta + 4.0 * prod;
    let d = d_sq.sqrt();
    let half_dt = 0.5 * d * t;
    let ratio = if half_dt > 1.0e-6 {
        half_dt.sinh() / d
    } else {
        // 0.5 * t * (1 + half_dt^2 / 6 + half_dt^4 / 120)
        let h2 = half_dt * half_dt;
        0.5 * t * (1.0 + h2 / 6.0 + h2 * h2 / 120.0)
    };
    4.0 * prod * ratio * ratio
}

/// Evaluate `X(T)` from the product rate `prod = k_AB * k_BA` and effective separation `d = D`.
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

/// Single Miloushev (2008) composite ratio point at a mixing time `t_mix_s`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MiloushevPoint {
    pub t_mix_s: f64,
    pub x_obs: f64,
    pub x_err: f64,
    pub denom: f64,
    pub denom_err: f64,
    pub accepted: bool,
}

/// Result of the Miloushev (2008) composite ratio analysis.
///
/// Note on identifiability: `X(T)` alone identifies strictly `product_rate_s2 = k_AB * k_BA`
/// and `effective_d_s_inv = D`. Separate `k_ab_from_pop` / `k_ba_from_pop` are populated
/// **only** when `known_population_ratio_pb_over_pa` is supplied externally.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MiloushevFitResult {
    pub residue: String,
    pub pulse_sequence: ZzPulseSequence,
    pub identifiability: RateIdentifiabilitySource,
    pub points: Vec<MiloushevPoint>,
    pub accepted_count: usize,
    pub rejected_count: usize,
    /// Composite product rate `k_AB * k_BA` (`s^-2`).
    pub product_rate_s2: ZzParamEstimate,
    /// Effective separation `D = sqrt((R1_A - R1_B + k_AB - k_BA)^2 + 4 k_AB k_BA)` (`s^-1`).
    pub effective_d_s_inv: ZzParamEstimate,
    /// Only populated when external population ratio `p_B / p_A` is supplied.
    pub k_ab_from_pop: Option<f64>,
    /// Only populated when external population ratio `p_B / p_A` is supplied.
    pub k_ba_from_pop: Option<f64>,
    pub chi2: f64,
    pub dof: usize,
    pub converged: bool,
    pub warnings: Vec<String>,
}

/// Fit the Miloushev (2008) composite ratio `X(T)` with the `denom > 3 * sigma_denom` cutoff.
pub fn fit_miloushev_composite_ratio(
    dataset: &ZzResidueDataset,
    known_pb_over_pa: Option<f64>,
    max_iters: usize,
) -> Result<MiloushevFitResult, String> {
    dataset.validate()?;

    // Group observed rows by mixing time (averaging duplicates with inverse-variance weights).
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
        if slots.iter().any(|v| v.is_empty()) {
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
        let denom_var =
            (ibb * saa).powi(2) + (iaa * sbb).powi(2) + (iba * sab).powi(2) + (iab * sba).powi(2);
        let denom_err = denom_var.sqrt();

        // Mandatory Miloushev 2008 stability cutoff: denom > 3 * sigma_denom.
        let accepted = denom.is_finite() && denom_err > 0.0 && denom > 3.0 * denom_err;
        if accepted {
            let inv_d2 = 1.0 / (denom * denom);
            let p_prod = iaa * ibb;
            let dx_daa = -num * ibb * inv_d2;
            let dx_dbb = -num * iaa * inv_d2;
            let dx_dab = iba * p_prod * inv_d2;
            let dx_dba = iab * p_prod * inv_d2;
            let x_var = (dx_daa * saa).powi(2)
                + (dx_dbb * sbb).powi(2)
                + (dx_dab * sab).powi(2)
                + (dx_dba * sba).powi(2);
            let pt = MiloushevPoint {
                t_mix_s,
                x_obs: num / denom,
                x_err: x_var.sqrt().max(1.0e-12),
                denom,
                denom_err,
                accepted: true,
            };
            accepted_pts.push(pt);
            points.push(pt);
        } else {
            rejected_count += 1;
            points.push(MiloushevPoint {
                t_mix_s,
                x_obs: if denom.abs() > 1e-30 {
                    num / denom
                } else {
                    f64::NAN
                },
                x_err: f64::NAN,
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

    // Coarse 2D grid over (ln_prod, ln_d) subject to D^2 >= 4 * prod.
    // Parameterize cleanly via (prod, extra_d >= 0) where D = sqrt(4*prod + extra_d^2).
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
            for pt in &accepted_pts {
                let pred = miloushev_x_from_product_and_d(prod, d, pt.t_mix_s);
                let r = (pred - pt.x_obs) / pt.x_err;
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
    let eval_res = |v: &[f64], out: &mut [f64]| -> Result<f64, String> {
        let prod = v[0].clamp(-18.0, 12.0).exp();
        let extra = v[1].clamp(-12.0, 6.0).exp();
        let d = (4.0 * prod + extra * extra).sqrt();
        let mut chi2 = 0.0;
        for (i, pt) in accepted_pts.iter().enumerate() {
            let pred = miloushev_x_from_product_and_d(prod, d, pt.t_mix_s);
            let r = (pred - pt.x_obs) / pt.x_err;
            out[i] = r;
            chi2 += r * r;
        }
        Ok(chi2)
    };
    let (x_opt, chi2, jtj, converged) = run_lm(&x0, accepted_pts.len(), max_iters, eval_res)?;
    let prod = x_opt[0].clamp(-18.0, 12.0).exp();
    let extra = x_opt[1].clamp(-12.0, 6.0).exp();
    let d = (4.0 * prod + extra * extra).sqrt();
    let cov = invert_sym_mat(&jtj);
    let se_prod = cov
        .as_ref()
        .map(|c| prod * c[0][0].max(0.0).sqrt())
        .unwrap_or(f64::NAN);
    // dD/d(ln_prod) = 2*prod/D, dD/d(ln_extra) = extra^2/D
    let se_d = cov
        .as_ref()
        .map(|c| {
            let g0 = 2.0 * prod / d;
            let g1 = extra * extra / d;
            let var = g0 * g0 * c[0][0] + 2.0 * g0 * g1 * c[0][1] + g1 * g1 * c[1][1];
            var.max(0.0).sqrt()
        })
        .unwrap_or(f64::NAN);

    let (identifiability, k_ab_from_pop, k_ba_from_pop) = match known_pb_over_pa {
        Some(ratio) if ratio.is_finite() && ratio > 0.0 => {
            // k_AB / k_BA = p_B / p_A = ratio, and k_AB * k_BA = prod
            let k_ab = (prod * ratio).sqrt();
            let k_ba = (prod / ratio).sqrt();
            (
                RateIdentifiabilitySource::CompositeRatioWithKnownPopulations,
                Some(k_ab),
                Some(k_ba),
            )
        }
        _ => (
            RateIdentifiabilitySource::CompositeRatioProductOnly,
            None,
            None,
        ),
    };

    let mut warnings = Vec::new();
    if rejected_count > 0 {
        warnings.push(format!(
            "{rejected_count} mixing-time point(s) excluded by Miloushev denom > 3*sigma_denom cutoff"
        ));
    }
    if identifiability == RateIdentifiabilitySource::CompositeRatioProductOnly {
        warnings.push(
            "X(T) alone identifies only k_AB*k_BA and D; separate k_AB and k_BA are not reported without populations or a 4-curve fit"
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
        product_rate_s2: ZzParamEstimate::from_val_se(prod, se_prod),
        effective_d_s_inv: ZzParamEstimate::from_val_se(d, se_d),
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

/// Upper-bound rate limits when one or both exchange cross-peaks are missing/below noise.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZzUpperBoundResult {
    pub residue: String,
    pub pulse_sequence: ZzPulseSequence,
    pub identifiability: RateIdentifiabilitySource,
    pub r1_a_s_inv: f64,
    pub r1_b_s_inv: f64,
    pub m_a0: f64,
    pub m_b0: f64,
    /// Upper-bound limit on `k_AB` (`s^-1`) if `AB` is missing/below noise.
    pub k_ab_upper_s_inv: Option<f64>,
    /// Upper-bound limit on `k_BA` (`s^-1`) if `BA` is missing/below noise.
    pub k_ba_upper_s_inv: Option<f64>,
    pub sigma_threshold: f64,
    pub warnings: Vec<String>,
}

/// Fit simple single-exponential `I(t) = M0 * exp(-R1 * t)` on diagonal peak observations.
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

/// Compute upper-bound rate limits for missing/below-noise cross-peaks using the matched-filter
/// detection threshold `sqrt(sum_i (I_cross(T_i; k) / sigma_i)^2) = sigma_threshold`.
///
/// Guarantees a strictly positive finite upper bound (never silently returning `k = 0`).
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
        // Under slow exchange, apparent diagonal decay approximates R1_orig + k.
        // Invert matched-filter SNR = thresh for k >= 1e-6 s^-1.
        let snr_for_k = |k: f64| -> f64 {
            let r1_a_eff = (r1_orig - k).max(0.05);
            let mut sum_sq = 0.0;
            for o in cens {
                let e = expm_two_state_2x2(k, 0.0, r1_a_eff, r1_dest, o.t_mix_s);
                let pred = eta * m0 * e[1][0];
                let z = pred / o.sigma;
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

/// Result of fitting the two-state 4-curve longitudinal exchange model to one residue.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZzResidueFitResult {
    pub residue: String,
    pub pulse_sequence: ZzPulseSequence,
    pub identifiability: RateIdentifiabilitySource,
    pub params: TwoStateZzParams,
    pub k_ab: ZzParamEstimate,
    pub k_ba: ZzParamEstimate,
    pub k_ex: ZzParamEstimate,
    pub p_b: ZzParamEstimate,
    pub r1_a: ZzParamEstimate,
    pub r1_b: ZzParamEstimate,
    pub m_a0: ZzParamEstimate,
    pub m_b0: ZzParamEstimate,
    pub eta_ratio: ZzParamEstimate,
    /// Present when one or both cross-peaks are completely censored below noise.
    pub censoring: Option<ZzUpperBoundResult>,
    pub chi2: f64,
    pub n_obs: usize,
    pub n_params: usize,
    pub dof: usize,
    pub aicc: f64,
    pub bic: f64,
    pub converged: bool,
    pub measurability_flags: Vec<ZzMeasurabilityWarning>,
    pub warnings: Vec<String>,
}

/// Evaluate measurability window warnings for `k_ex` given `[T_min, T_max]`.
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

/// Variable-projection optimal `(M_A0, M_B0)` given `(k_ab, k_ba, r1_a, r1_b, eta_a, eta_b)`.
fn varpro_m0(
    obs: &[ZzObservation],
    k_ab: f64,
    k_ba: f64,
    r1_a: f64,
    r1_b: f64,
    eta_a: f64,
    eta_b: f64,
) -> (f64, f64, f64) {
    let mut num_a = 0.0;
    let mut den_a = 0.0;
    let mut num_b = 0.0;
    let mut den_b = 0.0;
    for o in obs {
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
        let r = (predict_peak_intensity(&p, o.kind, o.t_mix_s) - o.intensity) / o.sigma;
        chi2 += r * r;
    }
    (m_a0, m_b0, chi2)
}

/// Fast coarse variable-projection initialization for `(k_ab, k_ba, r1_a, r1_b, eta_ratio, m_a0, m_b0)`.
fn init_four_curve_params(obs: &[ZzObservation]) -> [f64; 7] {
    let obs_aa: Vec<ZzObservation> = obs
        .iter()
        .copied()
        .filter(|o| o.kind == ZzPeakKind::AA)
        .collect();
    let obs_bb: Vec<ZzObservation> = obs
        .iter()
        .copied()
        .filter(|o| o.kind == ZzPeakKind::BB)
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
                    let (m_a0, m_b0, chi2) = varpro_m0(obs, k_ab, k_ba, r1_a, r1_b, 1.0, eta_r);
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

/// Core 4-curve LM solver returning `(params, chi2, cov_log_space, converged, n_params)`.
fn solve_four_curve_from_init(
    obs: &[ZzObservation],
    init: TwoStateZzParams,
    eta_mode: EtaParameterization,
    max_iters: usize,
) -> Result<FourCurveSolveOutput, String> {
    match eta_mode {
        EtaParameterization::Ratio => {
            let x0 = [
                init.k_ab.max(1e-5).ln(),
                init.k_ba.max(1e-5).ln(),
                init.r1_a.max(1e-4).ln(),
                init.r1_b.max(1e-4).ln(),
                init.eta_ratio().max(1e-3).ln(),
                init.m_a0.max(1e-12),
                init.m_b0.max(1e-12),
            ];
            let unpack = |v: &[f64]| TwoStateZzParams {
                k_ab: v[0].clamp(-12.0, 6.0).exp(),
                k_ba: v[1].clamp(-12.0, 6.0).exp(),
                r1_a: v[2].clamp(-8.0, 4.5).exp(),
                r1_b: v[3].clamp(-8.0, 4.5).exp(),
                eta_a: 1.0,
                eta_b: v[4].clamp(-5.0, 5.0).exp(),
                m_a0: v[5].max(1e-12),
                m_b0: v[6].max(1e-12),
            };
            let eval = |v: &[f64], out: &mut [f64]| -> Result<f64, String> {
                let p = unpack(v);
                let mut chi2 = 0.0;
                for (i, o) in obs.iter().enumerate() {
                    let r = (predict_peak_intensity(&p, o.kind, o.t_mix_s) - o.intensity) / o.sigma;
                    out[i] = r;
                    chi2 += r * r;
                }
                Ok(chi2)
            };
            let (x_opt, chi2, jtj, conv) = run_lm(&x0, obs.len(), max_iters, eval)?;
            let cov = invert_sym_mat(&jtj);
            Ok((unpack(&x_opt), chi2, cov, conv, 7))
        }
        EtaParameterization::Unit | EtaParameterization::FixedRatio { .. } => {
            let eta_b_fixed = match eta_mode {
                EtaParameterization::FixedRatio { eta_ratio } => eta_ratio.max(1.0e-6),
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
            let eval = |v: &[f64], out: &mut [f64]| -> Result<f64, String> {
                let p = unpack(v);
                let mut chi2 = 0.0;
                for (i, o) in obs.iter().enumerate() {
                    let r = (predict_peak_intensity(&p, o.kind, o.t_mix_s) - o.intensity) / o.sigma;
                    out[i] = r;
                    chi2 += r * r;
                }
                Ok(chi2)
            };
            let (x_opt, chi2, jtj, conv) = run_lm(&x0, obs.len(), max_iters, eval)?;
            let cov = invert_sym_mat(&jtj);
            Ok((unpack(&x_opt), chi2, cov, conv, 6))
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
            let eval = |v: &[f64], out: &mut [f64]| -> Result<f64, String> {
                let p = unpack(v);
                let mut chi2 = 0.0;
                for (i, o) in obs.iter().enumerate() {
                    let r = (predict_peak_intensity(&p, o.kind, o.t_mix_s) - o.intensity) / o.sigma;
                    out[i] = r;
                    chi2 += r * r;
                }
                Ok(chi2)
            };
            let (x_opt, chi2, jtj, conv) = run_lm(&x0, obs.len(), max_iters, eval)?;
            let cov = invert_sym_mat(&jtj);
            Ok((unpack(&x_opt), chi2, cov, conv, 6))
        }
        EtaParameterization::Free {
            eta_a_init,
            eta_b_init,
            m0_ref,
        } => {
            if let Some((ma_ref, mb_ref)) = m0_ref {
                // Reference amplitudes supplied: fit (k_ab, k_ba, r1_a, r1_b, eta_a, eta_b) directly.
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
                let eval = |v: &[f64], out: &mut [f64]| -> Result<f64, String> {
                    let p = unpack(v);
                    let mut chi2 = 0.0;
                    for (i, o) in obs.iter().enumerate() {
                        let r =
                            (predict_peak_intensity(&p, o.kind, o.t_mix_s) - o.intensity) / o.sigma;
                        out[i] = r;
                        chi2 += r * r;
                    }
                    Ok(chi2)
                };
                let (x_opt, chi2, jtj, conv) = run_lm(&x0, obs.len(), max_iters, eval)?;
                let cov = invert_sym_mat(&jtj);
                Ok((unpack(&x_opt), chi2, cov, conv, 6))
            } else {
                // No external M0 gauge: anchor eta_a = eta_a_init and fit eta_b freely.
                let ea = eta_a_init.max(1e-6);
                let x0 = [
                    init.k_ab.max(1e-5).ln(),
                    init.k_ba.max(1e-5).ln(),
                    init.r1_a.max(1e-4).ln(),
                    init.r1_b.max(1e-4).ln(),
                    eta_b_init.max(1e-4).ln(),
                    (init.m_a0 / ea).max(1e-12),
                    (init.m_b0 / ea).max(1e-12),
                ];
                let unpack = |v: &[f64]| TwoStateZzParams {
                    k_ab: v[0].clamp(-12.0, 6.0).exp(),
                    k_ba: v[1].clamp(-12.0, 6.0).exp(),
                    r1_a: v[2].clamp(-8.0, 4.5).exp(),
                    r1_b: v[3].clamp(-8.0, 4.5).exp(),
                    eta_a: ea,
                    eta_b: v[4].clamp(-6.0, 6.0).exp(),
                    m_a0: v[5].max(1e-12),
                    m_b0: v[6].max(1e-12),
                };
                let eval = |v: &[f64], out: &mut [f64]| -> Result<f64, String> {
                    let p = unpack(v);
                    let mut chi2 = 0.0;
                    for (i, o) in obs.iter().enumerate() {
                        let r =
                            (predict_peak_intensity(&p, o.kind, o.t_mix_s) - o.intensity) / o.sigma;
                        out[i] = r;
                        chi2 += r * r;
                    }
                    Ok(chi2)
                };
                let (x_opt, chi2, jtj, conv) = run_lm(&x0, obs.len(), max_iters, eval)?;
                let cov = invert_sym_mat(&jtj);
                Ok((unpack(&x_opt), chi2, cov, conv, 7))
            }
        }
    }
}

/// Fit the full 4-curve two-state longitudinal exchange model (Farrow et al., 1994).
///
/// If either cross-peak (`AB` or `BA`) has zero `Observed` rows and at least one
/// `MissingBelowNoise` row, returns an upper-bound censored result
/// (`RateIdentifiabilitySource::UpperBoundCensoredOnly`) instead of silently returning `k = 0`.
pub fn fit_four_curve(
    dataset: &ZzResidueDataset,
    cfg: &ZzFitConfig,
) -> Result<ZzResidueFitResult, String> {
    dataset.validate()?;
    let counts = dataset.observed_counts();
    let miss = dataset.missing_counts();
    let t_range = dataset.t_range();

    let ab_missing = counts[ZzPeakKind::AB as usize] == 0 && miss[ZzPeakKind::AB as usize] > 0;
    let ba_missing = counts[ZzPeakKind::BA as usize] == 0 && miss[ZzPeakKind::BA as usize] > 0;
    if ab_missing || ba_missing {
        let cens = estimate_missing_cross_peak_upper_bound(dataset, cfg.censoring_sigma_threshold)?;
        let k_ab_hi = cens.k_ab_upper_s_inv.unwrap_or(f64::NAN);
        let k_ba_hi = cens.k_ba_upper_s_inv.unwrap_or(f64::NAN);
        let nan_est = ZzParamEstimate {
            value: f64::NAN,
            std_err: f64::NAN,
            ci95_lo: f64::NAN,
            ci95_hi: f64::NAN,
        };
        let mut flags = vec![ZzMeasurabilityWarning::CensoredCrossPeak];
        let mut warnings = cens.warnings.clone();
        if k_ab_hi.is_finite() && k_ba_hi.is_finite() {
            check_measurability(k_ab_hi + k_ba_hi, t_range, &mut flags, &mut warnings);
        }
        return Ok(ZzResidueFitResult {
            residue: dataset.residue.clone(),
            pulse_sequence: dataset.pulse_sequence,
            identifiability: RateIdentifiabilitySource::UpperBoundCensoredOnly,
            params: TwoStateZzParams {
                k_ab: f64::NAN,
                k_ba: f64::NAN,
                r1_a: cens.r1_a_s_inv,
                r1_b: cens.r1_b_s_inv,
                m_a0: cens.m_a0,
                m_b0: cens.m_b0,
                eta_a: 1.0,
                eta_b: 1.0,
            },
            k_ab: ZzParamEstimate {
                value: f64::NAN,
                std_err: f64::NAN,
                ci95_lo: 0.0,
                ci95_hi: k_ab_hi,
            },
            k_ba: ZzParamEstimate {
                value: f64::NAN,
                std_err: f64::NAN,
                ci95_lo: 0.0,
                ci95_hi: k_ba_hi,
            },
            k_ex: nan_est,
            p_b: nan_est,
            r1_a: ZzParamEstimate::from_val_se(cens.r1_a_s_inv, f64::NAN),
            r1_b: ZzParamEstimate::from_val_se(cens.r1_b_s_inv, f64::NAN),
            m_a0: ZzParamEstimate::from_val_se(cens.m_a0, f64::NAN),
            m_b0: ZzParamEstimate::from_val_se(cens.m_b0, f64::NAN),
            eta_ratio: nan_est,
            censoring: Some(cens),
            chi2: f64::NAN,
            n_obs: dataset
                .observations
                .iter()
                .filter(|o| o.status == PeakObservationStatus::Observed)
                .count(),
            n_params: 0,
            dof: 0,
            aicc: f64::NAN,
            bic: f64::NAN,
            converged: false,
            measurability_flags: flags,
            warnings,
        });
    }

    let obs: Vec<ZzObservation> = dataset
        .observations
        .iter()
        .copied()
        .filter(|o| o.status == PeakObservationStatus::Observed)
        .collect();
    if obs.len() <= 7 {
        return Err(format!(
            "residue '{}': full 4-curve fit requires > 7 observed points, found {}",
            dataset.residue,
            obs.len()
        ));
    }

    let g = init_four_curve_params(&obs);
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

    let (params, chi2, cov, converged, n_params) =
        solve_four_curve_from_init(&obs, init_p, cfg.eta_mode, cfg.max_iters)?;

    let mut warnings = Vec::new();
    let collinear_gauge = matches!(
        cfg.eta_mode,
        EtaParameterization::Ratio | EtaParameterization::Free { m0_ref: None, .. }
    );
    if collinear_gauge {
        warnings.push(
            "Gauge collinearity warning: with both R1_A != R1_B and eta_ratio free, only k_AB * k_BA, R1_A + k_AB, and R1_B + k_BA are uniquely identified; use FixedRatio, Unit, or RatioSharedR1 for unique separate rates"
                .to_string(),
        );
    }
    if miss[ZzPeakKind::AB as usize] > 0 || miss[ZzPeakKind::BA as usize] > 0 {
        warnings.push(
            "Some cross-peak observations were marked missing_below_noise and excluded from the point fit"
                .to_string(),
        );
    }

    // Analytical Fisher standard errors in log space -> linear space via delta method.
    let se_from_cov = |idx: usize, val: f64, is_log: bool| -> f64 {
        cov.as_ref()
            .and_then(|c| c.get(idx).and_then(|r| r.get(idx)).copied())
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|v| if is_log { val * v.sqrt() } else { v.sqrt() })
            .unwrap_or(f64::NAN)
    };

    let se_kab = se_from_cov(0, params.k_ab, true);
    let se_kba = se_from_cov(1, params.k_ba, true);
    let se_r1a = se_from_cov(2, params.r1_a, true);
    let se_r1b = match cfg.eta_mode {
        EtaParameterization::RatioSharedR1 => se_from_cov(2, params.r1_b, true),
        _ => se_from_cov(3, params.r1_b, true),
    };
    let se_eta_r = match cfg.eta_mode {
        EtaParameterization::Ratio => se_from_cov(4, params.eta_ratio(), true),
        EtaParameterization::RatioSharedR1 => se_from_cov(3, params.eta_ratio(), true),
        EtaParameterization::Unit | EtaParameterization::FixedRatio { .. } => 0.0,
        EtaParameterization::Free {
            m0_ref: Some(_), ..
        } => cov
            .as_ref()
            .map(|c| {
                let var = c[4][4] + c[5][5] - 2.0 * c[4][5];
                if var.is_finite() && var > 0.0 {
                    params.eta_ratio() * var.sqrt()
                } else {
                    f64::NAN
                }
            })
            .unwrap_or(f64::NAN),
        EtaParameterization::Free { m0_ref: None, .. } => se_from_cov(4, params.eta_ratio(), true),
    };
    let (se_ma0, se_mb0) = match cfg.eta_mode {
        EtaParameterization::Free {
            m0_ref: Some(_), ..
        } => (0.0, 0.0),
        EtaParameterization::Unit
        | EtaParameterization::FixedRatio { .. }
        | EtaParameterization::RatioSharedR1 => (
            se_from_cov(4, params.m_a0, false),
            se_from_cov(5, params.m_b0, false),
        ),
        _ => (
            se_from_cov(5, params.m_a0, false),
            se_from_cov(6, params.m_b0, false),
        ),
    };

    let k_ex = params.k_ex();
    let p_b = params.p_b();
    let (se_kex, se_pb) = cov
        .as_ref()
        .map(|c| {
            let v00 = c[0][0];
            let v11 = c[1][1];
            let v01 = c[0][1];
            let var_kex = (params.k_ab * params.k_ab) * v00
                + 2.0 * params.k_ab * params.k_ba * v01
                + (params.k_ba * params.k_ba) * v11;
            let fac = p_b * (1.0 - p_b);
            let var_pb = fac * fac * (v00 - 2.0 * v01 + v11);
            let se_k = if var_kex.is_finite() && var_kex > 0.0 {
                var_kex.sqrt()
            } else {
                f64::NAN
            };
            let se_p = if var_pb.is_finite() && var_pb > 0.0 {
                var_pb.sqrt()
            } else {
                f64::NAN
            };
            (se_k, se_p)
        })
        .unwrap_or((f64::NAN, f64::NAN));

    let mut k_ab_est = ZzParamEstimate::from_val_se(params.k_ab, se_kab);
    let mut k_ba_est = ZzParamEstimate::from_val_se(params.k_ba, se_kba);
    let mut k_ex_est = ZzParamEstimate::from_val_se(k_ex, se_kex);
    let mut p_b_est = ZzParamEstimate::from_val_se(p_b, se_pb);
    let mut r1_a_est = ZzParamEstimate::from_val_se(params.r1_a, se_r1a);
    let mut r1_b_est = ZzParamEstimate::from_val_se(params.r1_b, se_r1b);
    let mut m_a0_est = ZzParamEstimate::from_val_se(params.m_a0, se_ma0);
    let mut m_b0_est = ZzParamEstimate::from_val_se(params.m_b0, se_mb0);
    let mut eta_r_est = ZzParamEstimate::from_val_se(params.eta_ratio(), se_eta_r);

    // Deterministic seeded parametric Monte Carlo CIs warm-started from MLE.
    if cfg.mc_replicates > 0 {
        let mut rng = Rng::new(cfg.seed);
        let mut s_kab = Vec::with_capacity(cfg.mc_replicates);
        let mut s_kba = Vec::with_capacity(cfg.mc_replicates);
        let mut s_kex = Vec::with_capacity(cfg.mc_replicates);
        let mut s_pb = Vec::with_capacity(cfg.mc_replicates);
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
                o.intensity = pred[i] + rng.normal(0.0, o.sigma);
            }
            if let Ok((pm, _, _, _, _)) =
                solve_four_curve_from_init(&synth, params, cfg.eta_mode, 30)
            {
                if pm.k_ab.is_finite() && pm.k_ba.is_finite() {
                    s_kab.push(pm.k_ab);
                    s_kba.push(pm.k_ba);
                    s_kex.push(pm.k_ex());
                    s_pb.push(pm.p_b());
                    s_r1a.push(pm.r1_a);
                    s_r1b.push(pm.r1_b);
                    s_ma0.push(pm.m_a0);
                    s_mb0.push(pm.m_b0);
                    s_etar.push(pm.eta_ratio());
                }
            }
        }
        apply_mc_ci(&mut k_ab_est, &mut s_kab);
        apply_mc_ci(&mut k_ba_est, &mut s_kba);
        apply_mc_ci(&mut k_ex_est, &mut s_kex);
        apply_mc_ci(&mut p_b_est, &mut s_pb);
        apply_mc_ci(&mut r1_a_est, &mut s_r1a);
        apply_mc_ci(&mut r1_b_est, &mut s_r1b);
        apply_mc_ci(&mut m_a0_est, &mut s_ma0);
        apply_mc_ci(&mut m_b0_est, &mut s_mb0);
        apply_mc_ci(&mut eta_r_est, &mut s_etar);
    }

    let mut measurability_flags = Vec::new();
    check_measurability(k_ex, t_range, &mut measurability_flags, &mut warnings);

    let dof = obs.len().saturating_sub(n_params);
    let (aicc, bic) = info_criteria(chi2, n_params, obs.len());

    Ok(ZzResidueFitResult {
        residue: dataset.residue.clone(),
        pulse_sequence: dataset.pulse_sequence,
        identifiability: RateIdentifiabilitySource::FullFourCurveFit,
        params,
        k_ab: k_ab_est,
        k_ba: k_ba_est,
        k_ex: k_ex_est,
        p_b: p_b_est,
        r1_a: r1_a_est,
        r1_b: r1_b_est,
        m_a0: m_a0_est,
        m_b0: m_b0_est,
        eta_ratio: eta_r_est,
        censoring: None,
        chi2,
        n_obs: obs.len(),
        n_params,
        dof,
        aicc,
        bic,
        converged,
        measurability_flags,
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

// ============================================================================
// Global Multi-Residue Fit & Homogeneity Test (F-test + ΔAICc / ΔBIC)
// ============================================================================

/// Side-by-side statistical homogeneity test comparing global shared `(k_AB, k_BA)` against
/// independent per-residue fits.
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
    /// `AICc(global) - AICc(indep)` (negative favors global shared rates).
    pub delta_aicc: f64,
    pub bic_global: f64,
    pub bic_indep: f64,
    /// `BIC(global) - BIC(indep)` (negative favors global shared rates).
    pub delta_bic: f64,
    /// `true` if the `F`-test does NOT reject shared global rates (`f_p_value >= alpha`).
    pub f_test_accepts_global: bool,
    /// `true` if `AICc` favors the global shared-rate model (`delta_aicc < 0`).
    pub aicc_prefers_global: bool,
    /// `true` if `BIC` favors the global shared-rate model (`delta_bic < 0`).
    pub bic_prefers_global: bool,
}

/// Global multi-residue fit result with shared `(k_AB, k_BA)` and per-residue nuisance parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlobalZzFitResult {
    pub pulse_sequence: ZzPulseSequence,
    pub k_ab_global: ZzParamEstimate,
    pub k_ba_global: ZzParamEstimate,
    pub k_ex_global: ZzParamEstimate,
    pub p_b_global: ZzParamEstimate,
    pub residue_params: Vec<TwoStateZzParams>,
    pub residue_names: Vec<String>,
    pub independent_fits: Vec<ZzResidueFitResult>,
    pub homogeneity: GlobalHomogeneityTest,
    pub converged: bool,
    pub warnings: Vec<String>,
}

/// Globally fit shared `(k_AB, k_BA)` across `datasets` (`len >= 2`) and report BOTH the
/// extra-sum-of-squares `F`-test and `Delta AICc` / `Delta BIC` side-by-side.
pub fn fit_global_shared_rates(
    datasets: &[ZzResidueDataset],
    cfg: &ZzFitConfig,
) -> Result<GlobalZzFitResult, String> {
    if datasets.len() < 2 {
        return Err("global shared-rate fit requires at least 2 residues".to_string());
    }
    let mut indep_cfg = cfg.clone();
    indep_cfg.mc_replicates = 0;

    let mut independent_fits = Vec::with_capacity(datasets.len());
    let mut obs_per_res: Vec<Vec<ZzObservation>> = Vec::with_capacity(datasets.len());
    for ds in datasets {
        let fit = fit_four_curve(ds, &indep_cfg)?;
        if fit.identifiability != RateIdentifiabilitySource::FullFourCurveFit {
            return Err(format!(
                "residue '{}' lacks full 4-curve identifiability for global fit",
                ds.residue
            ));
        }
        independent_fits.push(fit);
        obs_per_res.push(
            ds.observations
                .iter()
                .copied()
                .filter(|o| o.status == PeakObservationStatus::Observed)
                .collect(),
        );
    }

    let r_count = datasets.len();
    // Initial shared (k_AB, k_BA) = geometric mean across independent fits.
    let ln_kab_mean = independent_fits
        .iter()
        .map(|f| f.params.k_ab.max(1e-4).ln())
        .sum::<f64>()
        / r_count as f64;
    let ln_kba_mean = independent_fits
        .iter()
        .map(|f| f.params.k_ba.max(1e-4).ln())
        .sum::<f64>()
        / r_count as f64;

    let (fixed_eta_opt, per_res_params): (Option<f64>, usize) = match cfg.eta_mode {
        EtaParameterization::Unit => (Some(1.0), 4),
        EtaParameterization::FixedRatio { eta_ratio } => (Some(eta_ratio.max(1.0e-6)), 4),
        EtaParameterization::RatioSharedR1 => (None, 4),
        _ => (None, 5),
    };
    let shared_r1 = matches!(cfg.eta_mode, EtaParameterization::RatioSharedR1);
    let p_global = 2 + per_res_params * r_count;
    let p_indep = (2 + per_res_params) * r_count;

    let mut x0 = Vec::with_capacity(p_global);
    x0.push(ln_kab_mean);
    x0.push(ln_kba_mean);
    for fit in &independent_fits {
        if shared_r1 {
            x0.push((0.5 * (fit.params.r1_a + fit.params.r1_b)).max(1e-4).ln());
            x0.push(fit.params.eta_ratio().max(1e-3).ln());
            x0.push(fit.params.m_a0.max(1e-12));
            x0.push(fit.params.m_b0.max(1e-12));
        } else {
            x0.push(fit.params.r1_a.max(1e-4).ln());
            x0.push(fit.params.r1_b.max(1e-4).ln());
            if fixed_eta_opt.is_none() {
                x0.push(fit.params.eta_ratio().max(1e-3).ln());
            }
            x0.push(fit.params.m_a0.max(1e-12));
            x0.push(fit.params.m_b0.max(1e-12));
        }
    }

    let unpack_res = |v: &[f64], ri: usize, k_ab: f64, k_ba: f64| -> TwoStateZzParams {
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
        } else if let Some(eta_f) = fixed_eta_opt {
            TwoStateZzParams {
                k_ab,
                k_ba,
                r1_a: v[base].clamp(-8.0, 4.5).exp(),
                r1_b: v[base + 1].clamp(-8.0, 4.5).exp(),
                eta_a: 1.0,
                eta_b: eta_f,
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
                eta_b: v[base + 2].clamp(-5.0, 5.0).exp(),
                m_a0: v[base + 3].max(1e-12),
                m_b0: v[base + 4].max(1e-12),
            }
        }
    };

    let n_obs_total: usize = obs_per_res.iter().map(Vec::len).sum();
    let eval_global = |v: &[f64], out: &mut [f64]| -> Result<f64, String> {
        let k_ab = v[0].clamp(-12.0, 6.0).exp();
        let k_ba = v[1].clamp(-12.0, 6.0).exp();
        let mut chi2 = 0.0;
        let mut cursor = 0;
        for (ri, obs) in obs_per_res.iter().enumerate() {
            let p = unpack_res(v, ri, k_ab, k_ba);
            for o in obs {
                let r = (predict_peak_intensity(&p, o.kind, o.t_mix_s) - o.intensity) / o.sigma;
                out[cursor] = r;
                chi2 += r * r;
                cursor += 1;
            }
        }
        Ok(chi2)
    };

    let (x_opt, chi2_global, jtj, converged) =
        run_lm(&x0, n_obs_total, cfg.max_iters, eval_global)?;
    let k_ab_g = x_opt[0].clamp(-12.0, 6.0).exp();
    let k_ba_g = x_opt[1].clamp(-12.0, 6.0).exp();
    let k_ex_g = k_ab_g + k_ba_g;
    let p_b_g = k_ab_g / k_ex_g;

    let mut residue_params = Vec::with_capacity(r_count);
    let mut residue_names = Vec::with_capacity(r_count);
    for ri in 0..r_count {
        let gp = unpack_res(&x_opt, ri, k_ab_g, k_ba_g);
        // Guard against suboptimal independent local minimum so chi2_indep <= chi2_global.
        if let Ok((p_ref, chi2_ref, _, _, _)) =
            solve_four_curve_from_init(&obs_per_res[ri], gp, cfg.eta_mode, 40)
        {
            if chi2_ref < independent_fits[ri].chi2 {
                independent_fits[ri].params = p_ref;
                independent_fits[ri].chi2 = chi2_ref;
                let (aicc, bic) = info_criteria(
                    chi2_ref,
                    independent_fits[ri].n_params,
                    independent_fits[ri].n_obs,
                );
                independent_fits[ri].aicc = aicc;
                independent_fits[ri].bic = bic;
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

    let cov = invert_sym_mat(&jtj);
    let (se_kab, se_kba, se_kex, se_pb) = cov
        .as_ref()
        .map(|c| {
            let v00 = c[0][0];
            let v11 = c[1][1];
            let v01 = c[0][1];
            let skab = if v00.is_finite() && v00 > 0.0 {
                k_ab_g * v00.sqrt()
            } else {
                f64::NAN
            };
            let skba = if v11.is_finite() && v11 > 0.0 {
                k_ba_g * v11.sqrt()
            } else {
                f64::NAN
            };
            let vkex =
                (k_ab_g * k_ab_g) * v00 + 2.0 * k_ab_g * k_ba_g * v01 + (k_ba_g * k_ba_g) * v11;
            let fac = p_b_g * (1.0 - p_b_g);
            let vpb = fac * fac * (v00 - 2.0 * v01 + v11);
            let skex = if vkex.is_finite() && vkex > 0.0 {
                vkex.sqrt()
            } else {
                f64::NAN
            };
            let spb = if vpb.is_finite() && vpb > 0.0 {
                vpb.sqrt()
            } else {
                f64::NAN
            };
            (skab, skba, skex, spb)
        })
        .unwrap_or((f64::NAN, f64::NAN, f64::NAN, f64::NAN));

    let homogeneity = GlobalHomogeneityTest {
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
    };

    let mut warnings = Vec::new();
    if !homogeneity.f_test_accepts_global {
        warnings.push(format!(
            "Global homogeneity rejected by F-test (F={f_stat:.2}, p={f_p_value:.3e} < alpha={:.3})",
            cfg.homogeneity_alpha
        ));
    }
    if !homogeneity.aicc_prefers_global {
        warnings.push(format!(
            "Independent rates preferred by AICc (delta_AICc={delta_aicc:+.2})"
        ));
    }
    if !homogeneity.bic_prefers_global {
        warnings.push(format!(
            "Independent rates preferred by BIC (delta_BIC={delta_bic:+.2})"
        ));
    }

    Ok(GlobalZzFitResult {
        pulse_sequence: datasets[0].pulse_sequence,
        k_ab_global: ZzParamEstimate::from_val_se(k_ab_g, se_kab),
        k_ba_global: ZzParamEstimate::from_val_se(k_ba_g, se_kba),
        k_ex_global: ZzParamEstimate::from_val_se(k_ex_g, se_kex),
        p_b_global: ZzParamEstimate::from_val_se(p_b_g, se_pb),
        residue_params,
        residue_names,
        independent_fits,
        homogeneity,
        converged,
        warnings,
    })
}

// ============================================================================
// Temperature Series: Arrhenius & Eyring Fits with Full 2x2 Covariance
// ============================================================================

/// Single temperature-dependent exchange rate observation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TempRateDatum {
    /// Absolute sample temperature `T` (`K`).
    pub temperature_k: f64,
    /// Exchange rate constant `k` (`s^-1`).
    pub rate_s_inv: f64,
    /// Optional `1-sigma` standard error on `k` (`s^-1`) for inverse-variance weighting.
    pub rate_err_s_inv: Option<f64>,
}

/// Weighted Arrhenius fit result (`ln k = ln A - Ea / (R T)`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZzArrheniusResult {
    /// Activation energy `Ea` (`kJ/mol`).
    pub ea_kj_per_mol: f64,
    pub ea_se_kj_per_mol: f64,
    /// Natural log of pre-exponential factor `ln A` (`ln(s^-1)`).
    pub ln_a: f64,
    pub ln_a_se: f64,
    /// Full `2x2` covariance matrix ordered `[(Ea [kJ/mol]), (ln A)]`.
    pub cov_2x2: [[f64; 2]; 2],
    pub corr_ea_lna: f64,
    pub chi2: f64,
    pub r_squared: f64,
    pub dof: usize,
    pub weighted: bool,
}

/// Weighted Eyring transition-state fit result
/// (`ln(k / T) = ln(k_B / h) + dS‡ / R - dH‡ / (R T)`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZzEyringResult {
    /// Activation enthalpy `dH‡` (`kJ/mol`).
    pub dh_kj_per_mol: f64,
    pub dh_se_kj_per_mol: f64,
    /// Activation entropy `dS‡` (`J/(mol*K)`).
    pub ds_j_per_mol_k: f64,
    pub ds_se_j_per_mol_k: f64,
    /// Gibbs free energy of activation at `298.15 K` (`kJ/mol`).
    pub dg_298_kj_per_mol: f64,
    /// Full `2x2` covariance matrix ordered `[(dH‡ [kJ/mol]), (dS‡ [J/(mol*K)])]`.
    pub cov_2x2: [[f64; 2]; 2],
    /// Parameter correlation `corr(dH‡, dS‡)`.
    pub corr_dh_ds: f64,
    pub chi2: f64,
    pub r_squared: f64,
    pub dof: usize,
    pub weighted: bool,
}

struct LineReg {
    intercept: f64,
    slope: f64,
    cov_ab: [[f64; 2]; 2], // [[var(a), cov(a,b)], [cov(a,b), var(b)]]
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
    let mut s = 0.0;
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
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
    let mut chi2 = 0.0;
    let mut sst = 0.0;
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
    // When explicit sigma_y is given, use exact weighted inverse-Fisher covariance (scale=1);
    // otherwise scale by unbiased residual variance s^2 = chi2 / (n - 2).
    let scale = if sigma_y.is_some() {
        1.0
    } else {
        chi2 / (n - 2) as f64
    };
    let cov_aa = scale * sxx / det;
    let cov_bb = scale * s / det;
    let cov_ab = -scale * sx / det;
    Ok(LineReg {
        intercept,
        slope,
        cov_ab: [[cov_aa, cov_ab], [cov_ab, cov_bb]],
        chi2,
        r_squared,
    })
}

/// Fit weighted Arrhenius and Eyring transition-state models with full `2x2` covariance matrices
/// and `corr(dH‡, dS‡)`.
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

    for (i, pt) in points.iter().enumerate() {
        if !pt.temperature_k.is_finite() || pt.temperature_k <= 0.0 {
            return Err(format!("point {i}: temperature_k must be finite and > 0"));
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

    let r_kj = GAS_CONST_J_PER_MOL_K / 1000.0;
    let r_j = GAS_CONST_J_PER_MOL_K;
    let ln_kb_h = (BOLTZMANN_J_PER_K / PLANCK_J_S).ln();

    // Eyring: dH‡ = -R_kJ * slope, dS‡ = R_J * (intercept - ln(kB/h))
    let dh_kj = -r_kj * reg_ey.slope;
    let ds_j = r_j * (reg_ey.intercept - ln_kb_h);
    let dg_298 = dh_kj - REF_TEMP_K * ds_j / 1000.0;
    let cov_dh_dh = r_kj * r_kj * reg_ey.cov_ab[1][1];
    let cov_ds_ds = r_j * r_j * reg_ey.cov_ab[0][0];
    let cov_dh_ds = -r_kj * r_j * reg_ey.cov_ab[0][1];
    let se_dh = cov_dh_dh.max(0.0).sqrt();
    let se_ds = cov_ds_ds.max(0.0).sqrt();
    let corr_dh_ds = if se_dh > 0.0 && se_ds > 0.0 {
        (cov_dh_ds / (se_dh * se_ds)).clamp(-1.0, 1.0)
    } else {
        f64::NAN
    };

    let eyring = ZzEyringResult {
        dh_kj_per_mol: dh_kj,
        dh_se_kj_per_mol: se_dh,
        ds_j_per_mol_k: ds_j,
        ds_se_j_per_mol_k: se_ds,
        dg_298_kj_per_mol: dg_298,
        cov_2x2: [[cov_dh_dh, cov_dh_ds], [cov_dh_ds, cov_ds_ds]],
        corr_dh_ds,
        chi2: reg_ey.chi2,
        r_squared: reg_ey.r_squared,
        dof: points.len() - 2,
        weighted: all_have_err,
    };

    // Arrhenius: Ea = -R_kJ * slope, ln_A = intercept
    let ea_kj = -r_kj * reg_ar.slope;
    let ln_a = reg_ar.intercept;
    let cov_ea_ea = r_kj * r_kj * reg_ar.cov_ab[1][1];
    let cov_lna_lna = reg_ar.cov_ab[0][0];
    let cov_ea_lna = -r_kj * reg_ar.cov_ab[0][1];
    let se_ea = cov_ea_ea.max(0.0).sqrt();
    let se_lna = cov_lna_lna.max(0.0).sqrt();
    let corr_ea_lna = if se_ea > 0.0 && se_lna > 0.0 {
        (cov_ea_lna / (se_ea * se_lna)).clamp(-1.0, 1.0)
    } else {
        f64::NAN
    };

    let arrhenius = ZzArrheniusResult {
        ea_kj_per_mol: ea_kj,
        ea_se_kj_per_mol: se_ea,
        ln_a,
        ln_a_se: se_lna,
        cov_2x2: [[cov_ea_ea, cov_ea_lna], [cov_ea_lna, cov_lna_lna]],
        corr_ea_lna,
        chi2: reg_ar.chi2,
        r_squared: reg_ar.r_squared,
        dof: points.len() - 2,
        weighted: all_have_err,
    };

    Ok((eyring, arrhenius))
}

// ============================================================================
// Bimolecular Rate Conversion
// ============================================================================

/// Second-order bimolecular rate estimate `k_on = k_app / [L]` with propagated error.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BimolecularRateEstimate {
    pub k_app_s_inv: f64,
    pub k_app_err_s_inv: f64,
    pub ligand_conc_m: f64,
    pub ligand_conc_err_m: f64,
    /// Bimolecular association rate constant `k_on` (`M^-1 s^-1`).
    pub k_on_m_inv_s_inv: f64,
    /// Propagated `1-sigma` uncertainty on `k_on` (`M^-1 s^-1`).
    pub k_on_err_m_inv_s_inv: f64,
}

/// Convert apparent pseudo-first-order rate `k_app` to `k_on = k_app / [L]` with error propagation.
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

/// Damped Levenberg–Marquardt nonlinear least squares using central-difference Jacobians.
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
        // Central-difference Jacobian.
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
            let mut g = 0.0;
            for i in 0..n_res {
                g += cj[i] * r[i];
            }
            jtr[j] = -g;
            for k in j..p {
                let ck = &jac[k * n_res..(k + 1) * n_res];
                let mut sum = 0.0;
                for i in 0..n_res {
                    sum += cj[i] * ck[i];
                }
                jtj[j][k] = sum;
                jtj[k][j] = sum;
            }
        }

        let mut accepted = false;
        for _ in 0..14 {
            for j in 0..p {
                for k in 0..p {
                    a[j][k] = jtj[j][k];
                }
                let diag = jtj[j][j].max(1.0e-6);
                a[j][j] += lambda * diag;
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

    // Recompute final J^T J at the converged point for accurate covariance.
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
            let mut sum = 0.0;
            for i in 0..n_res {
                sum += cj[i] * ck[i];
            }
            jtj[j][k] = sum;
            jtj[k][j] = sum;
        }
    }

    Ok((x, chi2, jtj, converged))
}

/// Gaussian elimination with partial pivoting for small dense systems.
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
        // Degenerate case: k_AB = k_BA = 0, R1_A = R1_B = 1.5 => D = 0 exactly.
        let e = expm_two_state_2x2(0.0, 0.0, 1.5, 1.5, 0.4);
        let expected = (-1.5_f64 * 0.4).exp();
        assert!((e[0][0] - expected).abs() < 1e-14);
        assert!((e[1][1] - expected).abs() < 1e-14);
        assert!(e[0][1].abs() < 1e-15 && e[1][0].abs() < 1e-15);

        // Large D * T (would overflow naive sinh/cosh).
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
        assert_eq!(link.coord_for(ZzPeakKind::AB), (8.95, 110.5));

        let ov = link.with_overrides(Some((8.98, 110.45)), None);
        assert_eq!(ov.coord_for(ZzPeakKind::AB), (8.98, 110.45));
        assert_eq!(ov.coord_for(ZzPeakKind::BA), (8.20, 114.2));
    }

    #[test]
    fn parse_tsv_csv_duplicates_nonzero_tmin_and_status() {
        let tsv = "\
# Synthetic ZZ-exchange table with duplicate delay and non-zero T_min
residue\tkind\tt_mix_s\tintensity\tsigma\tstatus
L15\tAA\t0.05\t0.90\t0.01\tobserved
L15\tAA\t0.05\t0.89\t0.01\tobserved
L15\tBB\t0.05\t0.30\t0.01\tobserved
L15\tAB\t0.05\t0.002\t0.01\tmissing_below_noise
L15\tBA\t0.05\t0.001\t0.01\toverlapped
";
        let ds = parse_zz_intensity_table(tsv, "X1", ZzPulseSequence::Trosy15N).unwrap();
        assert_eq!(ds.len(), 1);
        assert_eq!(ds[0].pulse_sequence, ZzPulseSequence::Trosy15N);
        assert_eq!(ds[0].observations.len(), 5);
        assert_eq!(ds[0].t_range(), Some((0.05, 0.05)));
        assert_eq!(ds[0].observed_counts(), [2, 1, 0, 0]);
        assert_eq!(ds[0].missing_counts(), [0, 0, 1, 0]);

        let csv_wide = "\
residue,t_mix_s,I_AA,I_BB,I_AB,I_BA,sigma_AA,sigma_BB,sigma_AB,sigma_BA
V20,0.10,0.80,0.40,0.08,0.07,0.01,0.01,0.01,0.01
";
        let ds_w =
            parse_zz_intensity_table(csv_wide, "X1", ZzPulseSequence::Conventional15N).unwrap();
        assert_eq!(ds_w.len(), 1);
        assert_eq!(ds_w[0].observations.len(), 4);
    }

    #[test]
    fn extract_from_2d_planes_uses_bilinear_and_overrides() {
        let ax_h = AxisPpm::from_bounds("1H", 11, 9.0, 8.0, 600.0);
        let ax_n = AxisPpm::from_bounds("15N", 11, 120.0, 110.0, 60.8);
        let mut data = vec![0.0_f32; 11 * 11];
        // Put distinct markers at AA=(8.2, 112), BB=(8.8, 118), AB=(8.8, 112), BA=(8.2, 118).
        let set_peak = |d: &mut [f32], h: f64, n: f64, val: f32| {
            let ix = ax_h.ppm_to_index(h).round() as usize;
            let iy = ax_n.ppm_to_index(n).round() as usize;
            d[iy * 11 + ix] = val;
        };
        set_peak(&mut data, 8.2, 112.0, 10.0);
        set_peak(&mut data, 8.8, 118.0, 4.0);
        set_peak(&mut data, 8.8, 112.0, 1.5);
        set_peak(&mut data, 8.2, 118.0, 0.05);

        let plane = Spectrum2D {
            name: "p0".to_string(),
            axis_x: ax_h,
            axis_y: ax_n,
            data,
        };
        let link = ZzPeakLink::new("K9", (8.2, 112.0), (8.8, 118.0));
        let ds = extract_zz_dataset_from_planes(
            &[plane],
            &[0.10],
            &[0.05],
            &link,
            ZzPulseSequence::Conventional15N,
            ZzTransferTimings::default(),
            Some(3.0),
        )
        .unwrap();
        assert!((ds.observations[0].intensity - 10.0).abs() < 1e-5);
        assert!((ds.observations[1].intensity - 4.0).abs() < 1e-5);
        assert!((ds.observations[2].intensity - 1.5).abs() < 1e-5);
        assert_eq!(
            ds.observations[3].status,
            PeakObservationStatus::MissingBelowNoise
        );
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
}
