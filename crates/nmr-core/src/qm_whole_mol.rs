//! Whole-Molecule 1D Quantum-Mechanical NMR Fitting (`T30.9` / `T30.10`).
//!
//! Combines:
//! - **T30.9a Nuisance-Singlet Masking & Overlapping Solvent Modeling**: automated detection of
//!   common deuterated residual solvents (`CDCl3` 7.26, `TMS` 0.00, `H2O` 1.56 / 4.79, `DMSO` 2.50,
//!   `CH2Cl2` 5.30, `MeOD` 3.31, `Acetone` 2.05) and optional sharp unmodeled impurity singlets
//!   (`mask_unmodeled_singlets: false` by default). Distant solvent singlets are zero-weighted,
//!   whereas known solvent lines overlapping active analyte multiplets are modeled jointly as
//!   non-negative Lorentzian nuisance basis terms so overlapping analyte lines keep their data.
//! - **T30.9b Broadened-to-Sharp Continuation + Symmetry-Tied Optimization**: homotopy
//!   continuation schedule (`[15.0, 5.0, 1.5]` -> `0.0` Hz native FWHM) applying matched
//!   broadening (`convolve_spectrum_with_fwhm`) to both target and simulated spectra while tying
//!   equivalent shift and coupling parameters via [`crate::octet_mol::SymmetryConstraintMap`],
//!   automatically decoupling diastereotopic geminal `CH2` protons.
//! - **T30.10 Weak-Coupling Whole-Molecule Partitioning & Fitting**: decomposition of 15–30+
//!   proton spin networks into strongly coupled clusters (`|Δν_ij / J_ij| <= threshold`, capped at
//!   [`MAX_QM_SPINS`] = 10) linked by secular `J I_z S_z` sub-spectra, optimized via alternating
//!   Gauss-Seidel sweeps with continuation, symmetry tying, and nuisance handling.
//!   **Valid weak-coupling cutoff regime** (Pople–Schneider–Bernstein secular expansion):
//!   for a split coupling with ratio $r = |\Delta\nu / J|$, neglected second-order mixing induces
//!   line-position error $\delta\nu_{\max} \approx \frac{|J|}{2r}$ and relative roofing intensity
//!   error $\delta I_{\text{rel}} \approx \frac{1}{\sqrt{1 + r^2}}$.
//!   - $r < 12$: strong AB roofing ($\ge 9\%$ intensity distortion, $\approx 46\%$ at $r=3$);
//!     spin pairs must stay inside the same exact QM cluster unless `max_cluster_spins = 10` forces
//!     fallback weak-link cuts.
//!   - $r \in [15, 25]$: transitional regime ($\delta\nu_{\max} \approx 0.167 \to 0.100$ Hz,
//!     $\delta I_{\text{rel}} \approx 7.1\% \to 4.2\%$, $R^2 \approx 0.958 \to 0.985$ at $J=10$ Hz).
//!   - $r \ge 30$ (default `strong_coupling_threshold = 30.0`): line-position error
//!     $\delta\nu_{\max} \le 0.0833$ Hz ($< 0.10$ Hz $J$ precision target), intensity error
//!     $\le 3.45\%$, spectral $R^2 \ge 0.989$. Every fit report surfaces exact cut-edge bounds via
//!     [`PartitionErrorBound`].
//!
//! # Clean-Room Provenance & Literature Citations
//! Original pure-Rust implementation derived strictly from peer-reviewed literature:
//! - Pople, J. A.; Schneider, W. G.; Bernstein, H. J. *High-Resolution Nuclear Magnetic
//!   Resonance*, McGraw-Hill, New York, **1959**, Ch. 6 (secular spin Hamiltonian & weak-coupling
//!   $J / \Delta\nu$ first-order secular factorization).
//! - Castellano, S.; Bothner-By, A. A. "Analysis of NMR Spectra by Least Squares",
//!   *J. Chem. Phys.* **1964**, 41 (12), 3863–3869.
//! - Kuprov, I.; Wagner-Rundell, N.; Hore, P. J. "Polynomially scaling spin dynamics simulation
//!   algorithm based on adaptive state-space restriction", *J. Magn. Reson.* **2007**, 189 (2),
//!   241–250 (cluster decomposition of weakly coupled spin graphs).
//! - Allgower, E. L.; Georg, K. *Introduction to Numerical Continuation Methods*, SIAM, **2003**
//!   (homotopy / broadened-to-sharp continuation for escaping flat baseline local minima).
//! - Fulmer, G. R. et al. "NMR Chemical Shifts of Trace Impurities: Common Laboratory Solvents,
//!   Organics, and Gases in Deuterated Solvents Relevant to the Organometallic Chemist",
//!   *Organometallics* **2010**, 29 (9), 2176–2179.
//! - Levenberg, K. (*Q. Appl. Math.* **1944**, 2, 164–168); Marquardt, D. W. (*SIAM J. Appl.
//!   Math.* **1963**, 11, 431–441); Golub, G. H.; Pereyra, V. (*SIAM J. Numer. Anal.* **1973**,
//!   10, 413–432) (variable-projection damped nonlinear least squares).

use std::collections::BTreeMap;
use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::multiplet::MultipletError;
use crate::octet_mol::SymmetryConstraintMap;
use crate::qm_multiplet::{
    evaluate_qm_spectrum, simulate_qm_transitions, CouplingSignStatus, MultipletFitModel,
    QmCoupling, QmFitConfig, QmFitResult, QmLineshapeConfig, QmParamStdErrors, QmSpinSystem,
    QmStopReason, QmTransition, MAX_QM_SPINS,
};

// ============================================================================
// Validation & Shared Small Linear Algebra Helpers
// ============================================================================

fn validate_spectrum_grid(
    ppm_grid: &[f64],
    observed: &[f64],
    field_mhz: f64,
) -> Result<(f64, f64, bool), MultipletError> {
    if !field_mhz.is_finite() || field_mhz <= 0.0 {
        return Err(MultipletError::InvalidParameter(format!(
            "field_mhz must be finite and > 0, got {field_mhz}"
        )));
    }
    if ppm_grid.len() != observed.len() || ppm_grid.len() < 5 {
        return Err(MultipletError::EmptyOrInvalidSpectrum(format!(
            "ppm_grid ({}) and observed ({}) must have identical length >= 5",
            ppm_grid.len(),
            observed.len()
        )));
    }
    if ppm_grid.iter().any(|x| !x.is_finite()) || observed.iter().any(|y| !y.is_finite()) {
        return Err(MultipletError::EmptyOrInvalidSpectrum(
            "ppm_grid and observed must contain only finite values".to_string(),
        ));
    }
    let ppm_min = ppm_grid.iter().copied().fold(f64::INFINITY, f64::min);
    let ppm_max = ppm_grid.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if (ppm_max - ppm_min) <= 1e-12 {
        return Err(MultipletError::EmptyOrInvalidSpectrum(
            "ppm_grid must span a non-zero width".to_string(),
        ));
    }
    let ascending = ppm_grid.windows(2).all(|w| w[1] > w[0]);
    let descending = ppm_grid.windows(2).all(|w| w[1] < w[0]);
    if !ascending && !descending {
        return Err(MultipletError::EmptyOrInvalidSpectrum(
            "ppm_grid must be strictly monotonic".to_string(),
        ));
    }
    Ok((ppm_min, ppm_max, ascending))
}

/// Validate a whole-molecule `QmSpinSystem` without imposing the `MAX_QM_SPINS` single-block cap.
fn validate_whole_mol_system(system: &QmSpinSystem) -> Result<(), MultipletError> {
    let n = system.spins.len();
    if n == 0 {
        return Err(MultipletError::InvalidParameter(
            "whole-molecule spin system must contain at least 1 spin".to_string(),
        ));
    }
    if !system.field_mhz.is_finite() || system.field_mhz <= 0.0 {
        return Err(MultipletError::InvalidParameter(format!(
            "field_mhz must be finite and > 0, got {}",
            system.field_mhz
        )));
    }
    if !system.spins.iter().any(|s| s.active) {
        return Err(MultipletError::InvalidParameter(
            "at least one spin must have active=true".to_string(),
        ));
    }
    for (idx, sp) in system.spins.iter().enumerate() {
        if !sp.shift_ppm.is_finite() {
            return Err(MultipletError::InvalidParameter(format!(
                "spin {idx} ({}) has non-finite shift_ppm={}",
                sp.label, sp.shift_ppm
            )));
        }
    }
    let mut seen: BTreeMap<(usize, usize), ()> = BTreeMap::new();
    for c in &system.couplings {
        if c.spin_i >= n || c.spin_j >= n || c.spin_i >= c.spin_j {
            return Err(MultipletError::InvalidParameter(format!(
                "coupling pair ({}, {}) invalid for {n} spins (expected spin_i < spin_j < {n})",
                c.spin_i, c.spin_j
            )));
        }
        if !c.j_hz.is_finite() {
            return Err(MultipletError::InvalidParameter(format!(
                "coupling ({}, {}) has non-finite j_hz={}",
                c.spin_i, c.spin_j, c.j_hz
            )));
        }
        if seen.insert((c.spin_i, c.spin_j), ()).is_some() {
            return Err(MultipletError::InvalidParameter(format!(
                "duplicate coupling pair ({}, {})",
                c.spin_i, c.spin_j
            )));
        }
    }
    Ok(())
}

fn solve_linear_system(a_in: &[f64], b_in: &[f64], dim: usize) -> Option<Vec<f64>> {
    if dim == 0 || a_in.len() != dim * dim || b_in.len() != dim {
        return None;
    }
    let mut aug = vec![0.0_f64; dim * (dim + 1)];
    for r in 0..dim {
        for c in 0..dim {
            aug[r * (dim + 1) + c] = a_in[r * dim + c];
        }
        aug[r * (dim + 1) + dim] = b_in[r];
    }

    for col in 0..dim {
        let mut piv_row = col;
        let mut piv_val = aug[col * (dim + 1) + col].abs();
        for r in (col + 1)..dim {
            let v = aug[r * (dim + 1) + col].abs();
            if v > piv_val {
                piv_val = v;
                piv_row = r;
            }
        }
        if !piv_val.is_finite() || piv_val <= 1e-18 {
            return None;
        }
        if piv_row != col {
            for k in col..=dim {
                let i1 = col * (dim + 1) + k;
                let i2 = piv_row * (dim + 1) + k;
                aug.swap(i1, i2);
            }
        }
        let inv_piv = 1.0 / aug[col * (dim + 1) + col];
        for r in (col + 1)..dim {
            let factor = aug[r * (dim + 1) + col] * inv_piv;
            if factor == 0.0 {
                continue;
            }
            aug[r * (dim + 1) + col] = 0.0;
            for k in (col + 1)..=dim {
                aug[r * (dim + 1) + k] -= factor * aug[col * (dim + 1) + k];
            }
        }
    }

    let mut x = vec![0.0_f64; dim];
    for r in (0..dim).rev() {
        let mut rhs = aug[r * (dim + 1) + dim];
        for c in (r + 1)..dim {
            rhs -= aug[r * (dim + 1) + c] * x[c];
        }
        let diag = aug[r * (dim + 1) + r];
        if !diag.is_finite() || diag.abs() <= 1e-18 {
            return None;
        }
        x[r] = rhs / diag;
    }
    Some(x)
}

fn evaluate_unit_basis_on_grid(
    ppm_grid: &[f64],
    transitions: &[QmTransition],
    field_mhz: f64,
    fwhm_hz: f64,
    gaussian_fraction: f64,
) -> Vec<f64> {
    evaluate_unit_basis_on_grid_mode(
        ppm_grid,
        transitions,
        field_mhz,
        fwhm_hz,
        gaussian_fraction,
        false,
    )
}

fn evaluate_unit_basis_on_grid_mode(
    ppm_grid: &[f64],
    transitions: &[QmTransition],
    field_mhz: f64,
    fwhm_hz: f64,
    gaussian_fraction: f64,
    area_normalize: bool,
) -> Vec<f64> {
    let f_safe = fwhm_hz.max(1e-6);
    let gamma = (0.5 * f_safe).max(1e-6);
    let inv_gamma_sq = 1.0 / (gamma * gamma);
    let gauss_k = 4.0 * std::f64::consts::LN_2 / (f_safe * f_safe);
    let eta = gaussian_fraction.clamp(0.0, 1.0);
    let w_lor = 1.0 - eta;
    let lor_norm = if area_normalize {
        1.0 / (PI * gamma)
    } else {
        1.0
    };
    let gau_norm = if area_normalize {
        (4.0 * std::f64::consts::LN_2 / PI).sqrt() / f_safe
    } else {
        1.0
    };

    let mut out = vec![0.0_f64; ppm_grid.len()];
    for (dst, &ppm) in out.iter_mut().zip(ppm_grid.iter()) {
        let mut acc = 0.0_f64;
        for tr in transitions {
            let df_hz = (ppm - tr.shift_ppm) * field_mhz;
            let df2 = df_hz * df_hz;
            let lor = if w_lor > 0.0 {
                w_lor * lor_norm / (1.0 + df2 * inv_gamma_sq)
            } else {
                0.0
            };
            let gau = if eta > 0.0 {
                eta * gau_norm * (-gauss_k * df2).exp()
            } else {
                0.0
            };
            acc += tr.intensity * (lor + gau);
        }
        *dst = acc;
    }
    out
}

fn evaluate_unit_basis_subset_mode(
    ppm_grid: &[f64],
    indices: &[usize],
    transitions: &[QmTransition],
    field_mhz: f64,
    fwhm_hz: f64,
    gaussian_fraction: f64,
    area_normalize: bool,
) -> Vec<f64> {
    let f_safe = fwhm_hz.max(1e-6);
    let gamma = (0.5 * f_safe).max(1e-6);
    let inv_gamma_sq = 1.0 / (gamma * gamma);
    let gauss_k = 4.0 * std::f64::consts::LN_2 / (f_safe * f_safe);
    let eta = gaussian_fraction.clamp(0.0, 1.0);
    let w_lor = 1.0 - eta;
    let lor_norm = if area_normalize {
        1.0 / (PI * gamma)
    } else {
        1.0
    };
    let gau_norm = if area_normalize {
        (4.0 * std::f64::consts::LN_2 / PI).sqrt() / f_safe
    } else {
        1.0
    };

    let mut out = vec![0.0_f64; indices.len()];
    for (dst, &idx) in out.iter_mut().zip(indices.iter()) {
        let ppm = ppm_grid[idx];
        let mut acc = 0.0_f64;
        for tr in transitions {
            let df_hz = (ppm - tr.shift_ppm) * field_mhz;
            let df2 = df_hz * df_hz;
            let lor = if w_lor > 0.0 {
                w_lor * lor_norm / (1.0 + df2 * inv_gamma_sq)
            } else {
                0.0
            };
            let gau = if eta > 0.0 {
                eta * gau_norm * (-gauss_k * df2).exp()
            } else {
                0.0
            };
            acc += tr.intensity * (lor + gau);
        }
        *dst = acc;
    }
    out
}

fn evaluate_unit_basis_subset(
    ppm_grid: &[f64],
    indices: &[usize],
    transitions: &[QmTransition],
    field_mhz: f64,
    fwhm_hz: f64,
    gaussian_fraction: f64,
) -> Vec<f64> {
    evaluate_unit_basis_subset_mode(
        ppm_grid,
        indices,
        transitions,
        field_mhz,
        fwhm_hz,
        gaussian_fraction,
        false,
    )
}

fn coalesce_transitions(mut transitions: Vec<QmTransition>, field_mhz: f64) -> Vec<QmTransition> {
    if transitions.len() <= 1 {
        return transitions;
    }
    transitions.sort_by(|a, b| b.freq_hz.total_cmp(&a.freq_hz));
    let mut out: Vec<QmTransition> = Vec::with_capacity(transitions.len());
    for tr in transitions {
        if let Some(prev) = out.last_mut() {
            if (prev.freq_hz - tr.freq_hz).abs() <= 1e-4 {
                let tot = prev.intensity + tr.intensity;
                if tot > 0.0 {
                    prev.freq_hz =
                        (prev.freq_hz * prev.intensity + tr.freq_hz * tr.intensity) / tot;
                    prev.shift_ppm = prev.freq_hz / field_mhz;
                }
                prev.intensity = tot;
                continue;
            }
        }
        out.push(tr);
    }
    out.sort_by(|a, b| {
        b.shift_ppm
            .total_cmp(&a.shift_ppm)
            .then_with(|| b.intensity.total_cmp(&a.intensity))
    });
    out
}

fn compute_masked_r_squared(observed: &[f64], predicted: &[f64], weights: &[f64]) -> (f64, f64) {
    let mut w_sum = 0.0_f64;
    let mut wy_sum = 0.0_f64;
    for ((&y, &w), _) in observed.iter().zip(weights.iter()).zip(predicted.iter()) {
        if w > 0.0 {
            w_sum += w;
            wy_sum += w * y;
        }
    }
    if w_sum <= 1e-18 {
        return (1.0, 0.0);
    }
    let y_mean = wy_sum / w_sum;
    let mut sst = 0.0_f64;
    let mut sse = 0.0_f64;
    for ((&y, &p), &w) in observed.iter().zip(predicted.iter()).zip(weights.iter()) {
        if w > 0.0 {
            let dy = y - y_mean;
            let dr = p - y;
            sst += w * dy * dy;
            sse += w * dr * dr;
        }
    }
    let rms = (sse / w_sum).sqrt();
    let r2 = if sst > 1e-18 {
        (1.0 - sse / sst).clamp(-1.0, 1.0)
    } else {
        1.0
    };
    (r2, rms)
}

// ============================================================================
// T30.9a: Nuisance-Singlet Masking
// ============================================================================

/// Canonical residual solvent, moisture, and TMS reference singlet shifts (ppm, Fulmer et al. 2010).
pub fn known_solvent_singlet_shifts() -> &'static [(&'static str, f64)] {
    &[
        ("TMS", 0.00),
        ("H2O (CDCl3)", 1.56),
        ("Acetone-d6", 2.05),
        ("DMSO-d6", 2.50),
        ("MeOD", 3.31),
        ("H2O (D2O)", 4.79),
        ("CH2Cl2", 5.30),
        ("CDCl3", 7.26),
    ]
}

fn solvent_specific_extras(solvent: &str) -> &'static [(&'static str, f64)] {
    let up = solvent.trim().to_ascii_uppercase();
    if up.contains("DMSO") {
        &[("DMSO-d6", 2.50), ("H2O (DMSO)", 3.33), ("TMS", 0.00)]
    } else if up.contains("MEOD") || up.contains("CD3OD") || up.contains("METHANOL") {
        &[("MeOD", 3.31), ("H2O (MeOD)", 4.87), ("TMS", 0.00)]
    } else if up.contains("ACETONE") {
        &[("Acetone-d6", 2.05), ("H2O (Acetone)", 2.84), ("TMS", 0.00)]
    } else if up.contains("CDCL3") || up.contains("CHLOROFORM") {
        &[("CDCl3", 7.26), ("H2O (CDCl3)", 1.56), ("TMS", 0.00)]
    } else if up.contains("D2O") || up.contains("H2O") {
        &[("H2O (D2O)", 4.79), ("DSS/TMS", 0.00)]
    } else if up.contains("CD2CL2") || up.contains("CH2CL2") {
        &[
            ("CH2Cl2", 5.30),
            ("CD2Cl2", 5.32),
            ("H2O (CD2Cl2)", 1.52),
            ("TMS", 0.00),
        ]
    } else if up.contains("C6D6") || up.contains("BENZENE") {
        &[("C6D6", 7.16), ("H2O (C6D6)", 0.40), ("TMS", 0.00)]
    } else if up.contains("CD3CN") || up.contains("MECN") {
        &[("CD3CN", 1.94), ("H2O (CD3CN)", 2.13), ("TMS", 0.00)]
    } else {
        &[]
    }
}

/// Configuration for automated detection and masking of residual solvent, moisture, reference,
/// and sharp unmodeled isolated impurity singlets (`T30.9a`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NuisanceMaskConfig {
    /// Chemical-shift matching tolerance for known solvent/reference singlets (ppm).
    pub known_shift_tol_ppm: f64,
    /// Minimum distance from any modeled active spin center below which a known solvent peak
    /// is left unmasked unless `solvent` explicitly identifies it (ppm).
    pub known_solvent_active_tol_ppm: f64,
    /// Exclusion radius around active spin shifts inside which peaks are treated as modeled
    /// target resonances rather than unmodeled impurity singlets (ppm).
    pub active_spin_exclusion_ppm: f64,
    /// Minimum peak prominence over robust noise sigma required to mask a nuisance singlet.
    pub min_snr: f64,
    /// Minimum peak prominence relative to global spectral dynamic range (`y_max - y_min`).
    pub min_rel_height: f64,
    /// Maximum FWHM (Hz) for an unmodeled isolated peak to qualify as a sharp singlet.
    pub max_singlet_fwhm_hz: f64,
    /// Maximum FWHM (Hz) allowed for moisture (`H2O`/`HDO`) singlets.
    pub max_h2o_fwhm_hz: f64,
    /// Half-width of masked nuisance window in units of estimated FWHM.
    pub mask_fwhm_multiplier: f64,
    /// Minimum half-width of each masked nuisance window (ppm).
    pub min_half_width_ppm: f64,
    /// Maximum half-width of each masked nuisance window (ppm).
    pub max_half_width_ppm: f64,
    /// Optional explicit solvent tag (e.g. `"CDCl3"`, `"DMSO-d6"`, `"MeOD"`).
    pub solvent: Option<String>,
    /// Enable masking of known solvent/reference/moisture singlets.
    pub mask_known_solvents: bool,
    /// Enable masking of sharp unmodeled isolated singlets outside active spin windows (default `false`).
    pub mask_unmodeled_singlets: bool,
    /// Fit known solvent lines near/overlapping active analyte spins jointly as non-negative
    /// Lorentzian nuisance terms rather than zero-weighting spectral points (default `true`).
    #[serde(default = "default_true_flag")]
    pub fit_overlapping_known_solvents: bool,
}

fn default_true_flag() -> bool {
    true
}

impl Default for NuisanceMaskConfig {
    fn default() -> Self {
        Self {
            known_shift_tol_ppm: 0.035,
            known_solvent_active_tol_ppm: 0.012,
            active_spin_exclusion_ppm: 0.042,
            min_snr: 6.0,
            min_rel_height: 0.012,
            max_singlet_fwhm_hz: 12.0,
            max_h2o_fwhm_hz: 45.0,
            mask_fwhm_multiplier: 10.0,
            min_half_width_ppm: 0.025,
            max_half_width_ppm: 0.140,
            solvent: None,
            mask_known_solvents: true,
            mask_unmodeled_singlets: false,
            fit_overlapping_known_solvents: true,
        }
    }
}

/// How an identified nuisance singlet window was handled during fitting (`T30.9a` / `W6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum NuisanceHandlingMode {
    /// Spectral bins inside `[min_ppm, max_ppm]` were zero-weighted (`weights[i] = 0.0`).
    #[default]
    ZeroWeightMask,
    /// Known solvent peak overlapping active analyte resonances was fitted jointly as a
    /// non-negative nuisance Lorentzian term so all analyte bins retained full weight (`1.0`).
    FittedLorentzian,
}

/// Detected nuisance-singlet exclusion interval or jointly fitted solvent nuisance term.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NuisanceMaskWindow {
    pub center_ppm: f64,
    pub min_ppm: f64,
    pub max_ppm: f64,
    pub label: String,
    pub is_known_solvent: bool,
    pub peak_amplitude: f64,
    pub estimated_fwhm_hz: f64,
    #[serde(default)]
    pub handling: NuisanceHandlingMode,
}

/// Output of [`detect_nuisance_singlet_masks`], providing per-bin weights (`0.0` masked, `1.0` active)
/// and metadata for each masked nuisance singlet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NuisanceMaskResult {
    /// Point-weight mask aligned with `ppm_grid` (`0.0` inside nuisance windows, `1.0` elsewhere).
    pub weights: Vec<f64>,
    /// Detected nuisance singlet intervals.
    pub windows: Vec<NuisanceMaskWindow>,
    /// Robustly estimated noise standard deviation (MAD of second differences).
    pub noise_sigma: f64,
    /// Estimated baseline intensity level.
    pub baseline_estimate: f64,
}

impl NuisanceMaskResult {
    /// Number of unmasked (`weight > 0.0`) bins.
    pub fn active_bin_count(&self) -> usize {
        self.weights.iter().filter(|&&w| w > 0.0).count()
    }

    /// Number of masked (`weight == 0.0`) bins.
    pub fn masked_bin_count(&self) -> usize {
        self.weights.iter().filter(|&&w| w <= 0.0).count()
    }

    /// Fraction of bins masked out (`0.0..=1.0`).
    pub fn masked_fraction(&self) -> f64 {
        if self.weights.is_empty() {
            0.0
        } else {
            (self.masked_bin_count() as f64) / (self.weights.len() as f64)
        }
    }
}

fn estimate_second_diff_noise_sigma(y_sorted: &[f64]) -> f64 {
    if y_sorted.len() < 5 {
        return 0.0;
    }
    let mut d2: Vec<f64> = y_sorted
        .windows(3)
        .map(|w| (w[2] - 2.0 * w[1] + w[0]).abs())
        .collect();
    d2.sort_by(|a, b| a.total_cmp(b));
    let med = d2[d2.len() / 2];
    // For i.i.d. N(0, sigma^2), Var(y_{i+1} - 2 y_i + y_{i-1}) = 6 sigma^2.
    // Median(|N(0, 1)|) = 0.67448975.
    med / (6.0_f64.sqrt() * 0.674_489_75)
}

#[derive(Clone, Debug)]
struct LocalPeakCandidate {
    sorted_idx: usize,
    ppm: f64,
    prominence: f64,
    fwhm_hz: f64,
}

/// Detect known solvent/reference/moisture singlets (`CDCl3` 7.26, `TMS` 0.00, `H2O` 1.56 / 4.79,
/// `DMSO` 2.50, `CH2Cl2` 5.30, `MeOD` 3.31, `Acetone` 2.05) and sharp unmodeled isolated singlets
/// outside active spin windows, returning a `0.0`/`1.0` point-weight mask aligned with `ppm_grid`.
pub fn detect_nuisance_singlet_masks(
    ppm_grid: &[f64],
    observed: &[f64],
    active_spin_shifts_ppm: &[f64],
    field_mhz: f64,
    config: &NuisanceMaskConfig,
) -> Result<NuisanceMaskResult, MultipletError> {
    let (_ppm_min, _ppm_max, ascending) = validate_spectrum_grid(ppm_grid, observed, field_mhz)?;
    let m = ppm_grid.len();

    let order: Vec<usize> = if ascending {
        (0..m).collect()
    } else {
        (0..m).rev().collect()
    };
    let x_s: Vec<f64> = order.iter().map(|&i| ppm_grid[i]).collect();
    let y_s: Vec<f64> = order.iter().map(|&i| observed[i]).collect();

    let mut y_vals = y_s.clone();
    y_vals.sort_by(|a, b| a.total_cmp(b));
    let baseline_estimate = y_vals[m / 5];
    let y_min = y_vals[0];
    let y_max = y_vals[m - 1];
    let y_range = (y_max - y_min).max(1e-12);
    let noise_sigma = estimate_second_diff_noise_sigma(&y_s).max(1e-9 * y_range);
    let min_prom = (config.min_snr * noise_sigma).max(config.min_rel_height * y_range);

    let wing_ppm = 0.06_f64.max(12.0 / field_mhz);
    let mut peaks: Vec<LocalPeakCandidate> = Vec::new();
    for i in 1..(m - 1) {
        let yi = y_s[i];
        if yi < y_s[i - 1] || yi <= y_s[i + 1] {
            continue;
        }
        let xi = x_s[i];
        let mut left_min = yi;
        let mut j = i;
        while j > 0 && (xi - x_s[j - 1]) <= wing_ppm {
            j -= 1;
            left_min = left_min.min(y_s[j]);
        }
        let mut right_min = yi;
        let mut k = i;
        while k + 1 < m && (x_s[k + 1] - xi) <= wing_ppm {
            k += 1;
            right_min = right_min.min(y_s[k]);
        }
        let saddle_base = left_min.max(right_min);
        let prominence = yi - saddle_base;
        if prominence < min_prom {
            continue;
        }
        let local_base = 0.5 * (left_min + right_min);
        let half_level = local_base + 0.5 * (yi - local_base);

        // Sub-grid left half-height crossing.
        let mut left_ppm = xi;
        let mut found_left = false;
        for p in (0..i).rev() {
            if (xi - x_s[p]) > wing_ppm * 2.0 {
                break;
            }
            if y_s[p] <= half_level {
                let dy = (y_s[p + 1] - y_s[p]).max(1e-18);
                let frac = ((half_level - y_s[p]) / dy).clamp(0.0, 1.0);
                left_ppm = x_s[p] + frac * (x_s[p + 1] - x_s[p]);
                found_left = true;
                break;
            }
            if y_s[p] > yi {
                break;
            }
        }
        // Sub-grid right half-height crossing.
        let mut right_ppm = xi;
        let mut found_right = false;
        for p in (i + 1)..m {
            if (x_s[p] - xi) > wing_ppm * 2.0 {
                break;
            }
            if y_s[p] <= half_level {
                let dy = (y_s[p - 1] - y_s[p]).max(1e-18);
                let frac = ((half_level - y_s[p]) / dy).clamp(0.0, 1.0);
                right_ppm = x_s[p] - frac * (x_s[p] - x_s[p - 1]);
                found_right = true;
                break;
            }
            if y_s[p] > yi {
                break;
            }
        }
        let fwhm_ppm = match (found_left, found_right) {
            (true, true) => (right_ppm - left_ppm).max(1e-6),
            (true, false) => 2.0 * (xi - left_ppm).max(1e-6),
            (false, true) => 2.0 * (right_ppm - xi).max(1e-6),
            (false, false) => wing_ppm,
        };
        peaks.push(LocalPeakCandidate {
            sorted_idx: i,
            ppm: xi,
            prominence,
            fwhm_hz: fwhm_ppm * field_mhz,
        });
    }

    // Build solvent table: when caller explicitly specifies a recognized solvent, use ONLY its
    // canonical solvent/H2O/TMS shifts; otherwise search the global 8-solvent table.
    let mut known_refs: Vec<(&'static str, f64)> = Vec::new();
    if let Some(solv) = config.solvent.as_deref() {
        let extras = solvent_specific_extras(solv);
        if !extras.is_empty() {
            known_refs.extend_from_slice(extras);
        } else {
            known_refs.extend_from_slice(known_solvent_singlet_shifts());
        }
    } else {
        known_refs.extend_from_slice(known_solvent_singlet_shifts());
    }

    let min_dist_to_active = |ppm: f64| -> f64 {
        active_spin_shifts_ppm
            .iter()
            .filter(|x| x.is_finite())
            .map(|&s| (ppm - s).abs())
            .fold(f64::INFINITY, f64::min)
    };

    let split_check_ppm = (24.0 / field_mhz).max(0.045);
    let mut windows: Vec<NuisanceMaskWindow> = Vec::new();

    for pk in &peaks {
        let dist_active = min_dist_to_active(pk.ppm);
        let fwhm_ppm = (pk.fwhm_hz / field_mhz).max(1e-5);

        // Ignore tiny noise shoulders sitting immediately next to a >5x taller peak within 0.04 ppm.
        let is_minor_shoulder = peaks.iter().any(|other| {
            other.sorted_idx != pk.sorted_idx
                && (other.ppm - pk.ppm).abs() <= config.known_shift_tol_ppm.max(0.03)
                && other.prominence >= 5.0 * pk.prominence
        });
        if is_minor_shoulder {
            continue;
        }

        // 1. Check known solvent/reference/moisture singlets.
        let mut matched_known: Option<(&str, bool)> = None;
        if config.mask_known_solvents {
            let mut best_match: Option<(&str, f64)> = None;
            for &(lbl, ref_ppm) in &known_refs {
                let d = (pk.ppm - ref_ppm).abs();
                if d <= config.known_shift_tol_ppm && best_match.is_none_or(|(_, bd)| d < bd) {
                    best_match = Some((lbl, d));
                }
            }
            if let Some((lbl, _)) = best_match {
                let is_h2o = lbl.contains("H2O") || lbl.contains("D2O");
                let max_w = if is_h2o {
                    config.max_h2o_fwhm_hz
                } else {
                    config.max_singlet_fwhm_hz.max(20.0)
                };
                let allow_zero_weight = if config.fit_overlapping_known_solvents {
                    dist_active > config.active_spin_exclusion_ppm
                } else {
                    dist_active > config.known_solvent_active_tol_ppm
                };
                if pk.fwhm_hz <= max_w && allow_zero_weight {
                    // Reject multiplet peaks (companion lines 4..24 Hz away of >=35% height) so
                    // real solute multiplets near e.g. 2.50 ppm are never misclassified as DMSO.
                    let multiplet_split = peaks.iter().any(|other| {
                        let df_hz = (other.ppm - pk.ppm).abs() * field_mhz;
                        other.sorted_idx != pk.sorted_idx
                            && (4.0..=24.0).contains(&df_hz)
                            && other.prominence >= 0.35 * pk.prominence
                    });
                    if !multiplet_split {
                        matched_known = Some((lbl, is_h2o));
                    }
                }
            }
        }

        let (is_known, label) = if let Some((lbl, _is_h2o)) = matched_known {
            (true, lbl.to_string())
        } else if config.mask_unmodeled_singlets {
            if dist_active <= config.active_spin_exclusion_ppm
                || pk.fwhm_hz > config.max_singlet_fwhm_hz
            {
                continue;
            }
            // Verify isolated singlet: no other peak OUTSIDE active spin regions sits within split_check_ppm.
            let has_unmodeled_partner = peaks.iter().any(|other| {
                other.sorted_idx != pk.sorted_idx
                    && (other.ppm - pk.ppm).abs() <= split_check_ppm
                    && other.prominence >= 0.20 * pk.prominence
                    && min_dist_to_active(other.ppm) > config.active_spin_exclusion_ppm
            });
            // Also check no ultra-close doublet split within 3.5 * fwhm_ppm.
            let has_close_split = peaks.iter().any(|other| {
                other.sorted_idx != pk.sorted_idx
                    && (other.ppm - pk.ppm).abs() <= (3.5 * fwhm_ppm).max(0.008)
                    && other.prominence >= 0.30 * pk.prominence
            });
            if has_unmodeled_partner || has_close_split {
                continue;
            }
            (false, format!("Impurity@{:.3}", pk.ppm))
        } else {
            continue;
        };

        let mut hw = (config.mask_fwhm_multiplier * fwhm_ppm)
            .clamp(config.min_half_width_ppm, config.max_half_width_ppm);
        // Scale up window slightly for very tall solvent spikes (e.g. CDCl3) whose Lorentzian tails
        // otherwise leak past 10 * FWHM into baseline bins.
        if is_known && pk.prominence > 1.5 && !label.contains("H2O") {
            hw = hw.max((14.0 * fwhm_ppm).min(0.055));
        }
        // Prevent an unmodeled mask edge from intruding into an adjacent active spin center.
        if !is_known && dist_active.is_finite() {
            let safe_margin =
                (dist_active - 0.015).max(config.min_half_width_ppm.min(dist_active * 0.5));
            hw = hw.min(safe_margin);
        } else if is_known && dist_active.is_finite() && dist_active > 0.02 {
            hw = hw.min((dist_active - 0.012).max(0.010));
        }

        windows.push(NuisanceMaskWindow {
            center_ppm: pk.ppm,
            min_ppm: pk.ppm - hw,
            max_ppm: pk.ppm + hw,
            label,
            is_known_solvent: is_known,
            peak_amplitude: pk.prominence,
            estimated_fwhm_hz: pk.fwhm_hz,
            handling: NuisanceHandlingMode::ZeroWeightMask,
        });
    }

    windows.sort_by(|a, b| a.center_ppm.total_cmp(&b.center_ppm));

    let mut weights = vec![1.0_f64; m];
    for (i, &ppm) in ppm_grid.iter().enumerate() {
        if windows.iter().any(|w| ppm >= w.min_ppm && ppm <= w.max_ppm) {
            weights[i] = 0.0;
        }
    }

    Ok(NuisanceMaskResult {
        weights,
        windows,
        noise_sigma,
        baseline_estimate,
    })
}

/// Linearly interpolate across masked nuisance bins (`weights[i] == 0.0`) so large solvent spikes
/// do not bleed into neighboring multiplet wings during broadened continuation convolution.
fn interpolate_masked_bins(ppm_grid: &[f64], spectrum: &[f64], weights: &[f64]) -> Vec<f64> {
    let m = spectrum.len();
    if m == 0 || weights.len() != m {
        return spectrum.to_vec();
    }
    let ascending = m < 2 || ppm_grid[1] > ppm_grid[0];
    let order: Vec<usize> = if ascending {
        (0..m).collect()
    } else {
        (0..m).rev().collect()
    };
    let mut out = spectrum.to_vec();
    let mut pos = 0usize;
    while pos < m {
        let idx = order[pos];
        if weights[idx] > 0.0 {
            pos += 1;
            continue;
        }
        let start = pos;
        while pos < m && weights[order[pos]] <= 0.0 {
            pos += 1;
        }
        let end = pos; // first unmasked after gap, or m
        let left_val = if start > 0 {
            Some((ppm_grid[order[start - 1]], spectrum[order[start - 1]]))
        } else {
            None
        };
        let right_val = if end < m {
            Some((ppm_grid[order[end]], spectrum[order[end]]))
        } else {
            None
        };
        for &g_idx in &order[start..end] {
            let x = ppm_grid[g_idx];
            out[g_idx] = match (left_val, right_val) {
                (Some((xl, yl)), Some((xr, yr))) => {
                    let span = xr - xl;
                    if span.abs() > 1e-12 {
                        yl + (yr - yl) * ((x - xl) / span)
                    } else {
                        0.5 * (yl + yr)
                    }
                }
                (Some((_, yl)), None) => yl,
                (None, Some((_, yr))) => yr,
                (None, None) => spectrum[g_idx],
            };
        }
    }
    out
}

// ============================================================================
// T30.9b: Matched Broadening Convolution & Continuation Schedule
// ============================================================================

/// Pure-Rust in-place radix-2 Cooley-Tukey FFT (`len` must be a power of two).
fn fft_radix2(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    debug_assert_eq!(n, im.len());
    debug_assert!(n.is_power_of_two());
    if n <= 1 {
        return;
    }

    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = sign * 2.0 * PI / (len as f64);
        let (w_sin, w_cos) = angle.sin_cos();
        for start in (0..n).step_by(len) {
            let mut wr = 1.0_f64;
            let mut wi = 0.0_f64;
            for k in 0..half {
                let i1 = start + k;
                let i2 = i1 + half;
                let tr = wr * re[i2] - wi * im[i2];
                let ti = wr * im[i2] + wi * re[i2];
                re[i2] = re[i1] - tr;
                im[i2] = im[i1] - ti;
                re[i1] += tr;
                im[i1] += ti;
                let next_wr = wr * w_cos - wi * w_sin;
                wi = wr * w_sin + wi * w_cos;
                wr = next_wr;
            }
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f64);
        for v in re.iter_mut() {
            *v *= inv_n;
        }
        for v in im.iter_mut() {
            *v *= inv_n;
        }
    }
}

/// Bin-integrated normalized pseudo-Voigt kernel weight over `[lo_hz, hi_hz]` (`lo_hz < hi_hz`).
#[inline]
fn integrated_pseudo_voigt_bin(
    lo_hz: f64,
    hi_hz: f64,
    fwhm_hz: f64,
    gaussian_fraction: f64,
) -> f64 {
    let gamma = (0.5 * fwhm_hz).max(1e-6);
    let eta = gaussian_fraction.clamp(0.0, 1.0);
    let lor = ((hi_hz / gamma).atan() - (lo_hz / gamma).atan()) / PI;
    if eta <= 0.0 {
        return lor.max(0.0);
    }
    // 3-point Simpson quadrature for Gaussian PDF over the bin.
    let sigma = fwhm_hz / (2.0 * (2.0_f64 * std::f64::consts::LN_2).sqrt()).max(1e-9);
    let norm = 1.0 / (sigma * (2.0 * PI).sqrt());
    let g = |x: f64| -> f64 {
        let z = x / sigma;
        norm * (-0.5 * z * z).exp()
    };
    let mid = 0.5 * (lo_hz + hi_hz);
    let gau = ((hi_hz - lo_hz) / 6.0) * (g(lo_hz) + 4.0 * g(mid) + g(hi_hz));
    ((1.0 - eta) * lor + eta * gau).max(0.0)
}

/// Convolve a 1D NMR spectrum with a normalized pseudo-Voigt broadening kernel of width
/// `extra_fwhm_hz` (`gaussian_fraction = 0.0` for Lorentzian, `1.0` for Gaussian).
///
/// Subtracts the linear endpoint ramp prior to padded FFT convolution (or quadrature for
/// non-uniform grids) and restores it afterward so constant and sloped baselines incur zero
/// boundary roll-off.
pub fn convolve_spectrum_with_fwhm(
    ppm_grid: &[f64],
    spectrum: &[f64],
    field_mhz: f64,
    extra_fwhm_hz: f64,
    gaussian_fraction: f64,
) -> Result<Vec<f64>, MultipletError> {
    let (_pmin, _pmax, ascending) = validate_spectrum_grid(ppm_grid, spectrum, field_mhz)?;
    if !extra_fwhm_hz.is_finite() || extra_fwhm_hz < 0.0 {
        return Err(MultipletError::InvalidParameter(format!(
            "extra_fwhm_hz must be finite and >= 0, got {extra_fwhm_hz}"
        )));
    }
    if !gaussian_fraction.is_finite() || !(0.0..=1.0).contains(&gaussian_fraction) {
        return Err(MultipletError::InvalidParameter(format!(
            "gaussian_fraction must lie in [0, 1], got {gaussian_fraction}"
        )));
    }
    if extra_fwhm_hz <= 1e-9 {
        return Ok(spectrum.to_vec());
    }

    let m = ppm_grid.len();
    let order: Vec<usize> = if ascending {
        (0..m).collect()
    } else {
        (0..m).rev().collect()
    };
    let x_s: Vec<f64> = order.iter().map(|&i| ppm_grid[i]).collect();
    let y_s: Vec<f64> = order.iter().map(|&i| spectrum[i]).collect();

    // Linear endpoint baseline preservation.
    let n_edge = 3usize.min(m / 4).max(1);
    let xl = x_s[..n_edge].iter().sum::<f64>() / (n_edge as f64);
    let yl = y_s[..n_edge].iter().sum::<f64>() / (n_edge as f64);
    let xr = x_s[(m - n_edge)..].iter().sum::<f64>() / (n_edge as f64);
    let yr = y_s[(m - n_edge)..].iter().sum::<f64>() / (n_edge as f64);
    let slope = if (xr - xl).abs() > 1e-12 {
        (yr - yl) / (xr - xl)
    } else {
        0.0
    };
    let baseline = |x: f64| -> f64 { yl + slope * (x - xl) };
    let y_detrended: Vec<f64> = x_s
        .iter()
        .zip(y_s.iter())
        .map(|(&x, &y)| y - baseline(x))
        .collect();

    // Check uniformity of grid spacing.
    let mut min_dx = f64::INFINITY;
    let mut max_dx = 0.0_f64;
    for w in x_s.windows(2) {
        let d = w[1] - w[0];
        min_dx = min_dx.min(d);
        max_dx = max_dx.max(d);
    }
    let is_uniform = min_dx > 0.0 && (max_dx / min_dx) <= 1.005;

    let conv_s = if is_uniform {
        let dx_ppm = (x_s[m - 1] - x_s[0]) / ((m - 1) as f64);
        let dx_hz = dx_ppm * field_mhz;
        let pad_pts = ((25.0 * extra_fwhm_hz / dx_hz).ceil() as usize).clamp(64, 4096);
        let n_fft = (m + 2 * pad_pts).next_power_of_two();

        let mut sig_re = vec![0.0_f64; n_fft];
        let mut sig_im = vec![0.0_f64; n_fft];
        sig_re[..m].copy_from_slice(&y_detrended);

        let mut ker_re = vec![0.0_f64; n_fft];
        let mut ker_im = vec![0.0_f64; n_fft];
        let mut k_sum = 0.0_f64;
        for (k, slot) in ker_re.iter_mut().enumerate() {
            let d = if k <= n_fft / 2 {
                k as isize
            } else {
                (k as isize) - (n_fft as isize)
            };
            let center_hz = (d as f64) * dx_hz;
            let val = integrated_pseudo_voigt_bin(
                center_hz - 0.5 * dx_hz,
                center_hz + 0.5 * dx_hz,
                extra_fwhm_hz,
                gaussian_fraction,
            );
            *slot = val;
            k_sum += val;
        }
        if k_sum > 1e-18 {
            let inv = 1.0 / k_sum;
            for v in &mut ker_re {
                *v *= inv;
            }
        } else {
            ker_re[0] = 1.0;
        }

        fft_radix2(&mut sig_re, &mut sig_im, false);
        fft_radix2(&mut ker_re, &mut ker_im, false);
        for k in 0..n_fft {
            let ar = sig_re[k];
            let ai = sig_im[k];
            let br = ker_re[k];
            let bi = ker_im[k];
            sig_re[k] = ar * br - ai * bi;
            sig_im[k] = ar * bi + ai * br;
        }
        fft_radix2(&mut sig_re, &mut sig_im, true);
        sig_re[..m]
            .iter()
            .zip(x_s.iter())
            .map(|(&c, &x)| c + baseline(x))
            .collect::<Vec<f64>>()
    } else {
        // Non-uniform fallback using exact bin quadrature.
        let mut edges_hz = Vec::with_capacity(m + 1);
        edges_hz.push((x_s[0] - 0.5 * (x_s[1] - x_s[0])) * field_mhz);
        for k in 0..(m - 1) {
            edges_hz.push(0.5 * (x_s[k] + x_s[k + 1]) * field_mhz);
        }
        edges_hz.push((x_s[m - 1] + 0.5 * (x_s[m - 1] - x_s[m - 2])) * field_mhz);

        let mut out_s = Vec::with_capacity(m);
        for i in 0..m {
            let xi_hz = x_s[i] * field_mhz;
            let mut acc = 0.0_f64;
            let mut w_sum = 0.0_f64;
            for j in 0..m {
                let w = integrated_pseudo_voigt_bin(
                    edges_hz[j] - xi_hz,
                    edges_hz[j + 1] - xi_hz,
                    extra_fwhm_hz,
                    gaussian_fraction,
                );
                acc += w * y_detrended[j];
                w_sum += w;
            }
            let v = if w_sum > 1e-18 {
                acc / w_sum
            } else {
                y_detrended[i]
            };
            out_s.push(v + baseline(x_s[i]));
        }
        out_s
    };

    let mut out = vec![0.0_f64; m];
    for (pos, &orig_idx) in order.iter().enumerate() {
        out[orig_idx] = conv_s[pos];
    }
    Ok(out)
}

/// Broadened-to-sharp homotopy continuation schedule (`T30.9b`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContinuationSchedule {
    /// Extra broadening FWHM stages in Hz (`[15.0, 5.0, 1.5, 0.0]` default).
    pub extra_fwhm_stages_hz: Vec<f64>,
    /// Gaussian mixing fraction of the continuation broadening kernel (`0.0` = pure Lorentzian
    /// with algebraic $1/\Delta\nu^2$ long-range tails).
    pub kernel_gaussian_fraction: f64,
    /// Maximum Gauss-Newton / LM iterations per continuation stage.
    pub max_iters_per_stage: usize,
}

impl Default for ContinuationSchedule {
    fn default() -> Self {
        Self {
            extra_fwhm_stages_hz: vec![15.0, 5.0, 1.5, 0.0],
            kernel_gaussian_fraction: 0.0,
            max_iters_per_stage: 45,
        }
    }
}

impl ContinuationSchedule {
    /// Normalized stages guaranteed to end at `0.0` Hz native linewidth.
    pub fn normalized_stages(&self) -> Vec<f64> {
        let mut stages: Vec<f64> = self
            .extra_fwhm_stages_hz
            .iter()
            .copied()
            .filter(|v| v.is_finite() && *v >= 0.0)
            .collect();
        if stages.last().copied().unwrap_or(1.0) > 1e-9 {
            stages.push(0.0);
        }
        stages
    }
}

// ============================================================================
// Symmetry Parameter Tying & Shared Masked VarPro Gauss-Newton / LM Engine
// ============================================================================

#[derive(Debug, Clone)]
struct SymmetryParamOrbits {
    /// Groups of global spin indices tied to one chemical-shift scalar.
    shift_orbits: Vec<Vec<usize>>,
    /// Groups of global coupling indices tied to one `j_hz` scalar.
    coupling_orbits: Vec<Vec<usize>>,
}

fn build_symmetry_param_orbits(
    system: &QmSpinSystem,
    symmetry: Option<&SymmetryConstraintMap>,
    spin_to_mol_atom: Option<&[usize]>,
) -> Result<SymmetryParamOrbits, MultipletError> {
    if let (Some(sym), Some(s2a)) = (symmetry, spin_to_mol_atom) {
        if s2a.len() != system.spins.len() {
            return Err(MultipletError::InvalidParameter(format!(
                "spin_to_mol_atom length ({}) != spins length ({})",
                s2a.len(),
                system.spins.len()
            )));
        }
        for (si, &a) in s2a.iter().enumerate() {
            if a >= sym.num_mol_atoms {
                return Err(MultipletError::InvalidParameter(format!(
                    "spin_to_mol_atom[{si}] = {a} >= symmetry.num_mol_atoms ({})",
                    sym.num_mol_atoms
                )));
            }
        }
    }

    // Track intra-atom spin slot indices for atoms carrying diastereotopic / non-equivalent
    // geminal protons (`!sym.has_equivalent_geminal_protons(a)`), so `H_a` and `H_b` on the
    // same `CH2` NEVER get tied into one shift orbit or shared coupling orbit.
    let mut geminal_slot = vec![0usize; system.spins.len()];
    if let (Some(sym), Some(s2a)) = (symmetry, spin_to_mol_atom) {
        let mut per_atom_counts: BTreeMap<usize, usize> = BTreeMap::new();
        for (i, &a) in s2a.iter().enumerate() {
            if !sym.has_equivalent_geminal_protons(a) {
                let slot = per_atom_counts.entry(a).or_insert(0);
                geminal_slot[i] = *slot;
                *slot += 1;
            }
        }
    }

    // 1. Chemical-shift orbits across active non-fixed spins.
    let mut shift_groups: BTreeMap<(u8, usize), Vec<usize>> = BTreeMap::new();
    for (i, sp) in system.spins.iter().enumerate() {
        if !sp.active || sp.fixed_shift {
            continue;
        }
        let key = if let (Some(sym), Some(s2a)) = (symmetry, spin_to_mol_atom) {
            let a = s2a[i];
            if !sym.has_equivalent_geminal_protons(a) {
                (1, i)
            } else if let Some(oid) = sym.shift_group_for_atom(a) {
                (0, oid)
            } else {
                (1, i)
            }
        } else {
            (1, i)
        };
        shift_groups.entry(key).or_default().push(i);
    }
    let shift_orbits: Vec<Vec<usize>> = shift_groups.into_values().collect();

    // 2. Coupling orbits across system couplings (honoring explicit QmCoupling::coupling_group first).
    type EndpointSymKey = (u8, usize, usize);
    type CouplingOrbitKey = (u8, usize, EndpointSymKey, EndpointSymKey);
    let mut coupling_groups: BTreeMap<CouplingOrbitKey, Vec<usize>> = BTreeMap::new();
    let endpoint_tag =
        |sym: &SymmetryConstraintMap, spin: usize, atom: usize| -> (u8, usize, usize) {
            let orb = sym.shift_group_for_atom(atom).unwrap_or(atom);
            if sym.has_equivalent_geminal_protons(atom) {
                (0, orb, 0)
            } else if sym.shift_peers_for_atom(atom).len() <= 1 {
                (1, orb, geminal_slot[spin])
            } else {
                (2, spin, spin)
            }
        };
    for (k, c) in system.couplings.iter().enumerate() {
        let key = if let Some(gid) = c.coupling_group {
            (0, gid, (0, 0, 0), (0, 0, 0))
        } else if let (Some(sym), Some(s2a)) = (symmetry, spin_to_mol_atom) {
            let a = s2a[c.spin_i];
            let b = s2a[c.spin_j];
            if a == b {
                if sym.has_equivalent_geminal_protons(a) {
                    let g = sym.shift_group_for_atom(a).unwrap_or(a);
                    (2, g, (0, 0, 0), (0, 0, 0))
                } else {
                    (3, k, (0, 0, 0), (0, 0, 0))
                }
            } else if let Some(pid) = sym.coupling_group_for_pair(a, b) {
                let ta = endpoint_tag(sym, c.spin_i, a);
                let tb = endpoint_tag(sym, c.spin_j, b);
                let (t_lo, t_hi) = if ta <= tb { (ta, tb) } else { (tb, ta) };
                (1, pid, t_lo, t_hi)
            } else {
                (3, k, (0, 0, 0), (0, 0, 0))
            }
        } else {
            (3, k, (0, 0, 0), (0, 0, 0))
        };
        coupling_groups.entry(key).or_default().push(k);
    }
    let coupling_orbits: Vec<Vec<usize>> = coupling_groups.into_values().collect();

    Ok(SymmetryParamOrbits {
        shift_orbits,
        coupling_orbits,
    })
}

fn synchronize_system_to_orbits(system: &mut QmSpinSystem, orbits: &SymmetryParamOrbits) {
    for orb in &orbits.shift_orbits {
        if orb.len() <= 1 {
            continue;
        }
        let avg = orb.iter().map(|&i| system.spins[i].shift_ppm).sum::<f64>() / (orb.len() as f64);
        for &i in orb {
            system.spins[i].shift_ppm = avg;
        }
    }
    for orb in &orbits.coupling_orbits {
        if orb.len() <= 1 {
            continue;
        }
        let avg = orb.iter().map(|&k| system.couplings[k].j_hz).sum::<f64>() / (orb.len() as f64);
        for &k in orb {
            system.couplings[k].j_hz = avg;
        }
    }
}

#[derive(Clone, Copy)]
enum TiedParam {
    ShiftOrbit(usize),
    CouplingOrbit(usize),
    Fwhm,
    GaussianFraction,
    SolvShift(usize),
    SolvFwhm(usize),
}

#[derive(Clone, Debug)]
struct OverlappingSolventTerm {
    label: String,
    ref_ppm: f64,
    center_ppm: f64,
    fwhm_hz: f64,
    max_fwhm_hz: f64,
}

fn evaluate_solvent_bases(
    ppm_grid: &[f64],
    terms: &[OverlappingSolventTerm],
    field_mhz: f64,
    extra_fwhm_hz: f64,
    kernel_gaussian_fraction: f64,
) -> Vec<Vec<f64>> {
    terms
        .iter()
        .map(|t| {
            let eff_fwhm = t.fwhm_hz + extra_fwhm_hz;
            let eff_gauss = if extra_fwhm_hz <= 1e-9 {
                0.0
            } else {
                let w_nat = t.fwhm_hz / eff_fwhm.max(1e-9);
                ((1.0 - w_nat) * kernel_gaussian_fraction).clamp(0.0, 1.0)
            };
            let tr = [QmTransition {
                freq_hz: t.center_ppm * field_mhz,
                shift_ppm: t.center_ppm,
                intensity: 1.0,
                lower_block: 0,
                upper_block: 1,
            }];
            evaluate_unit_basis_on_grid(ppm_grid, &tr, field_mhz, eff_fwhm, eff_gauss)
        })
        .collect()
}

fn collect_overlapping_solvent_terms(
    ppm_grid: &[f64],
    observed: &[f64],
    system: &QmSpinSystem,
    nuisance_mask: &NuisanceMaskResult,
    config: &NuisanceMaskConfig,
    init_fwhm_hz: f64,
) -> Vec<OverlappingSolventTerm> {
    if !config.mask_known_solvents || !config.fit_overlapping_known_solvents {
        return Vec::new();
    }
    let m = ppm_grid.len();
    if m < 5 {
        return Vec::new();
    }
    let ppm_min = ppm_grid.iter().copied().fold(f64::INFINITY, f64::min);
    let ppm_max = ppm_grid.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    let mut known_refs: Vec<(&'static str, f64)> = Vec::new();
    if let Some(solv) = config.solvent.as_deref() {
        let extras = solvent_specific_extras(solv);
        if !extras.is_empty() {
            known_refs.extend_from_slice(extras);
        } else {
            known_refs.extend_from_slice(known_solvent_singlet_shifts());
        }
    } else {
        known_refs.extend_from_slice(known_solvent_singlet_shifts());
    }

    let n_active_spins = system.spins.iter().filter(|s| s.active).count();
    let mut j_sums = vec![0.0_f64; system.spins.len()];
    for c in &system.couplings {
        j_sums[c.spin_i] += c.j_hz.abs();
        j_sums[c.spin_j] += c.j_hz.abs();
    }

    let y_range = {
        let ymin = observed.iter().copied().fold(f64::INFINITY, f64::min);
        let ymax = observed.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (ymax - ymin).max(1e-12)
    };
    let noise_floor = nuisance_mask.noise_sigma.max(1e-9 * y_range);

    let mut out = Vec::new();
    for (lbl, ref_ppm) in known_refs {
        if ref_ppm < ppm_min - 0.01 || ref_ppm > ppm_max + 0.01 {
            continue;
        }
        // Skip solvents already cleanly handled by a ZeroWeightMask window.
        let already_masked = nuisance_mask.windows.iter().any(|w| {
            (ref_ppm >= w.min_ppm && ref_ppm <= w.max_ppm)
                || (w.center_ppm - ref_ppm).abs() <= config.known_shift_tol_ppm
        });
        if already_masked {
            continue;
        }

        let overlaps_active = system.spins.iter().enumerate().any(|(si, sp)| {
            if !sp.active {
                return false;
            }
            let j_half_ppm = 0.5 * j_sums[si] / system.field_mhz;
            let radius = (j_half_ppm + 0.035).max(config.active_spin_exclusion_ppm + 0.015);
            (ref_ppm - sp.shift_ppm).abs() <= radius
        });
        if !overlaps_active {
            continue;
        }

        // Scan observed spectrum around `ref_ppm` for local peak center/prominence.
        let search_tol = config.known_shift_tol_ppm.clamp(0.012, 0.025);
        let mut best_idx = None;
        let mut best_y = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        for (i, (&ppm, &y)) in ppm_grid.iter().zip(observed.iter()).enumerate() {
            if (ppm - ref_ppm).abs() <= search_tol {
                min_y = min_y.min(y);
                if y > best_y {
                    best_y = y;
                    best_idx = Some(i);
                }
            }
        }
        let local_prom = if best_y.is_finite() && min_y.is_finite() {
            best_y - min_y
        } else {
            0.0
        };
        if config.solvent.is_none() && (n_active_spins < 2 || local_prom < 3.0 * noise_floor) {
            continue;
        }
        let center_ppm = best_idx
            .map(|idx| ppm_grid[idx].clamp(ref_ppm - 0.015, ref_ppm + 0.015))
            .unwrap_or(ref_ppm);
        let is_h2o = lbl.contains("H2O") || lbl.contains("D2O");
        let max_fwhm_hz = if is_h2o {
            config.max_h2o_fwhm_hz
        } else {
            config.max_singlet_fwhm_hz.max(12.0)
        };
        out.push(OverlappingSolventTerm {
            label: lbl.to_string(),
            ref_ppm,
            center_ppm,
            fwhm_hz: init_fwhm_hz.clamp(0.4, 2.5),
            max_fwhm_hz,
        });
        if out.len() >= 6 {
            break;
        }
    }
    out.sort_by(|a, b| a.ref_ppm.total_cmp(&b.ref_ppm));
    out
}

fn build_applied_masks_summary(
    nuisance_mask: &NuisanceMaskResult,
    solv_terms: &[OverlappingSolventTerm],
    solv_amps: &[f64],
    field_mhz: f64,
    y_range: f64,
) -> Vec<NuisanceMaskWindow> {
    let mut applied = nuisance_mask.windows.clone();
    let amp_thresh = (1e-6 * y_range).max(1e-9);
    for (t, &amp) in solv_terms.iter().zip(solv_amps.iter()) {
        if amp > amp_thresh {
            let hw = ((2.5 * t.fwhm_hz) / field_mhz).max(0.005);
            applied.push(NuisanceMaskWindow {
                center_ppm: t.center_ppm,
                min_ppm: t.center_ppm - hw,
                max_ppm: t.center_ppm + hw,
                label: t.label.clone(),
                is_known_solvent: true,
                peak_amplitude: amp,
                estimated_fwhm_hz: t.fwhm_hz,
                handling: NuisanceHandlingMode::FittedLorentzian,
            });
        }
    }
    applied.sort_by(|a, b| a.center_ppm.total_cmp(&b.center_ppm));
    applied
}

#[derive(Clone)]
struct VarProOutsideStats {
    dim: usize,
    ata: Vec<f64>,
    aty: Vec<f64>,
    yy: f64,
}

impl VarProOutsideStats {
    fn zero(solv_count: usize) -> Self {
        let dim = 3 + solv_count;
        Self {
            dim,
            ata: vec![0.0; dim * dim],
            aty: vec![0.0; dim],
            yy: 0.0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn from_outside_bins(
        ppm_grid: &[f64],
        target: &[f64],
        weights: &[f64],
        b_other: &[f64],
        solv_cols: &[Vec<f64>],
        active_mask: &[bool],
        ppm_mid: f64,
        inv_span: f64,
    ) -> Self {
        let k_solv = solv_cols.len();
        let dim = 3 + k_solv;
        let mut ata = vec![0.0_f64; dim * dim];
        let mut aty = vec![0.0_f64; dim];
        let mut yy = 0.0_f64;
        let mut cols = vec![0.0_f64; dim];
        for i in 0..ppm_grid.len() {
            if active_mask[i] {
                continue;
            }
            let w = weights[i];
            if w <= 0.0 {
                continue;
            }
            cols[0] = b_other[i];
            cols[1] = 1.0_f64;
            cols[2] = (ppm_grid[i] - ppm_mid) * inv_span;
            for (ks, sc) in solv_cols.iter().enumerate() {
                cols[3 + ks] = sc[i];
            }
            let y = target[i];
            yy += w * y * y;
            for r in 0..dim {
                aty[r] += w * cols[r] * y;
                for c in 0..dim {
                    ata[r * dim + c] += w * cols[r] * cols[c];
                }
            }
        }
        Self { dim, ata, aty, yy }
    }
}

struct VarProProjection {
    scale: f64,
    offset: f64,
    slope: f64,
    solv_amps: Vec<f64>,
    res_w: Vec<f64>,
    cost: f64,
}

#[allow(clippy::too_many_arguments)]
fn project_weighted_varpro_active(
    ppm_grid: &[f64],
    target: &[f64],
    weights: &[f64],
    active_indices: &[usize],
    basis_active: &[f64],
    b_other_active: &[f64],
    solv_cols: &[Vec<f64>],
    outside: &VarProOutsideStats,
    fit_baseline: bool,
    ppm_mid: f64,
    half_span: f64,
    scale_floor: f64,
) -> VarProProjection {
    let inv_span = if half_span > 1e-12 {
        1.0 / half_span
    } else {
        1.0
    };
    let s_floor = scale_floor.max(1e-9);
    let k_solv = solv_cols.len();

    // Fast allocation-free 3x3 path when no overlapping solvent columns are present.
    if k_solv == 0 {
        if !fit_baseline {
            let mut bb = outside.ata[0];
            let mut by = outside.aty[0];
            let mut yy = outside.yy;
            for (pos, &idx) in active_indices.iter().enumerate() {
                let w = weights[idx];
                if w <= 0.0 {
                    continue;
                }
                let b = basis_active[pos] + b_other_active[pos];
                let y = target[idx];
                bb += w * b * b;
                by += w * b * y;
                yy += w * y * y;
            }
            let scale = if bb > 1e-18 {
                (by / bb).max(s_floor)
            } else {
                s_floor.max(1.0)
            };
            let mut res_w = Vec::with_capacity(active_indices.len());
            for (pos, &idx) in active_indices.iter().enumerate() {
                let sw = weights[idx].max(0.0).sqrt();
                let p = scale * (basis_active[pos] + b_other_active[pos]);
                res_w.push(sw * (p - target[idx]));
            }
            let sse_total = (scale * scale * bb - 2.0 * scale * by + yy).max(0.0);
            return VarProProjection {
                scale,
                offset: 0.0,
                slope: 0.0,
                solv_amps: Vec::new(),
                res_w,
                cost: 0.5 * sse_total,
            };
        }

        let mut ata = [
            outside.ata[0],
            outside.ata[1],
            outside.ata[2],
            outside.ata[3],
            outside.ata[4],
            outside.ata[5],
            outside.ata[6],
            outside.ata[7],
            outside.ata[8],
        ];
        let mut aty = [outside.aty[0], outside.aty[1], outside.aty[2]];
        let mut yy = outside.yy;
        for (pos, &idx) in active_indices.iter().enumerate() {
            let w = weights[idx];
            if w <= 0.0 {
                continue;
            }
            let x0 = basis_active[pos] + b_other_active[pos];
            let x1 = 1.0_f64;
            let x2 = (ppm_grid[idx] - ppm_mid) * inv_span;
            let y = target[idx];
            let cols = [x0, x1, x2];
            yy += w * y * y;
            for r in 0..3 {
                aty[r] += w * cols[r] * y;
                for c in 0..3 {
                    ata[r * 3 + c] += w * cols[r] * cols[c];
                }
            }
        }
        ata[0] += 1e-12;
        ata[4] += 1e-12;
        ata[8] += 1e-12;

        let coeffs = solve_linear_system(&ata, &aty, 3).unwrap_or_else(|| vec![1.0, 0.0, 0.0]);
        let mut scale = coeffs[0];
        let mut offset = coeffs[1];
        let mut slope_norm = coeffs[2];

        if scale < s_floor {
            scale = s_floor;
            let b2 = [ata[4], ata[5], ata[7], ata[8]];
            let y2 = [aty[1] - scale * ata[1], aty[2] - scale * ata[2]];
            if let Some(c2) = solve_linear_system(&b2, &y2, 2) {
                offset = c2[0];
                slope_norm = c2[1];
            }
        }

        let slope = slope_norm * inv_span;
        let cvec = [scale, offset, slope_norm];
        let mut sse_total = yy;
        for r in 0..3 {
            sse_total -= 2.0 * cvec[r] * aty[r];
            for c in 0..3 {
                sse_total += cvec[r] * cvec[c] * ata[r * 3 + c];
            }
        }
        sse_total = sse_total.max(0.0);

        let mut res_w = Vec::with_capacity(active_indices.len());
        for (pos, &idx) in active_indices.iter().enumerate() {
            let sw = weights[idx].max(0.0).sqrt();
            let b = basis_active[pos] + b_other_active[pos];
            let p = scale * b + offset + slope * (ppm_grid[idx] - ppm_mid);
            res_w.push(sw * (p - target[idx]));
        }
        return VarProProjection {
            scale,
            offset,
            slope,
            solv_amps: Vec::new(),
            res_w,
            cost: 0.5 * sse_total,
        };
    }

    // General `(3 + k_solv)` VarPro path with active-set non-negativity (`solv_amp_k >= 0`).
    let dim = 3 + k_solv;
    debug_assert_eq!(outside.dim, dim);
    let mut ata = outside.ata.clone();
    let mut aty = outside.aty.clone();
    let mut yy = outside.yy;
    let mut cols = vec![0.0_f64; dim];
    for (pos, &idx) in active_indices.iter().enumerate() {
        let w = weights[idx];
        if w <= 0.0 {
            continue;
        }
        cols[0] = basis_active[pos] + b_other_active[pos];
        cols[1] = 1.0_f64;
        cols[2] = (ppm_grid[idx] - ppm_mid) * inv_span;
        for (ks, sc) in solv_cols.iter().enumerate() {
            cols[3 + ks] = sc[idx];
        }
        let y = target[idx];
        yy += w * y * y;
        for r in 0..dim {
            aty[r] += w * cols[r] * y;
            for c in 0..dim {
                ata[r * dim + c] += w * cols[r] * cols[c];
            }
        }
    }
    for d in 0..dim {
        ata[d * dim + d] += 1e-12;
    }

    let mut scale_fixed = false;
    let mut solv_active = vec![true; k_solv];
    let mut cvec = vec![0.0_f64; dim];

    for _ in 0..(k_solv + 3) {
        let mut active_cols = Vec::with_capacity(dim);
        if !scale_fixed {
            active_cols.push(0usize);
        }
        if fit_baseline {
            active_cols.push(1usize);
            active_cols.push(2usize);
        }
        for (ks, &act) in solv_active.iter().enumerate() {
            if act {
                active_cols.push(3 + ks);
            }
        }

        cvec.fill(0.0);
        if scale_fixed {
            cvec[0] = s_floor;
        }
        let ad = active_cols.len();
        if ad > 0 {
            let mut sub_a = vec![0.0_f64; ad * ad];
            let mut sub_b = vec![0.0_f64; ad];
            for (ir, &r) in active_cols.iter().enumerate() {
                let rhs = if scale_fixed {
                    aty[r] - s_floor * ata[r * dim]
                } else {
                    aty[r]
                };
                sub_b[ir] = rhs;
                for (ic, &c) in active_cols.iter().enumerate() {
                    sub_a[ir * ad + ic] = ata[r * dim + c];
                }
            }
            if let Some(sol) = solve_linear_system(&sub_a, &sub_b, ad) {
                for (&orig, &val) in active_cols.iter().zip(sol.iter()) {
                    cvec[orig] = val;
                }
            } else if !scale_fixed {
                cvec[0] = s_floor;
            }
        }

        if !scale_fixed && cvec[0] < s_floor {
            scale_fixed = true;
            continue;
        }
        let mut worst_neg: Option<(usize, f64)> = None;
        for (ks, &act) in solv_active.iter().enumerate() {
            if act && cvec[3 + ks] < 0.0 {
                let val = cvec[3 + ks];
                if worst_neg.is_none_or(|(_, bv)| val < bv) {
                    worst_neg = Some((ks, val));
                }
            }
        }
        if let Some((ks, _)) = worst_neg {
            solv_active[ks] = false;
            continue;
        }
        break;
    }

    let scale = cvec[0];
    let offset = if fit_baseline { cvec[1] } else { 0.0 };
    let slope_norm = if fit_baseline { cvec[2] } else { 0.0 };
    let slope = slope_norm * inv_span;
    let solv_amps: Vec<f64> = (0..k_solv).map(|ks| cvec[3 + ks].max(0.0)).collect();

    let mut sse_total = yy;
    for r in 0..dim {
        sse_total -= 2.0 * cvec[r] * aty[r];
        for c in 0..dim {
            sse_total += cvec[r] * cvec[c] * ata[r * dim + c];
        }
    }
    sse_total = sse_total.max(0.0);

    let mut res_w = Vec::with_capacity(active_indices.len());
    for (pos, &idx) in active_indices.iter().enumerate() {
        let sw = weights[idx].max(0.0).sqrt();
        let b = basis_active[pos] + b_other_active[pos];
        let mut p = scale * b + offset + slope * (ppm_grid[idx] - ppm_mid);
        for (ks, sc) in solv_cols.iter().enumerate() {
            p += solv_amps[ks] * sc[idx];
        }
        res_w.push(sw * (p - target[idx]));
    }
    VarProProjection {
        scale,
        offset,
        slope,
        solv_amps,
        res_w,
        cost: 0.5 * sse_total,
    }
}

#[derive(Clone)]
struct TiedEvalCandidate {
    system: QmSpinSystem,
    native_fwhm_hz: f64,
    gaussian_fraction: f64,
    scale: f64,
    baseline_offset: f64,
    baseline_slope: f64,
    solv_terms: Vec<OverlappingSolventTerm>,
    solv_amps: Vec<f64>,
    transitions: Vec<QmTransition>,
    res_active_w: Vec<f64>,
    cost: f64,
}

trait TransitionProvider {
    fn simulate(
        &self,
        system: &QmSpinSystem,
        min_rel_intensity: f64,
    ) -> Result<Vec<QmTransition>, MultipletError>;
}

struct DirectClusterProvider;

impl TransitionProvider for DirectClusterProvider {
    fn simulate(
        &self,
        system: &QmSpinSystem,
        min_rel_intensity: f64,
    ) -> Result<Vec<QmTransition>, MultipletError> {
        simulate_qm_transitions(system, min_rel_intensity)
    }
}

struct PartitionedClusterProvider<'a> {
    partition: &'a SpinNetworkPartition,
    cluster_id: usize,
    part_config: &'a WholeMolPartitionConfig,
}

impl<'a> TransitionProvider for PartitionedClusterProvider<'a> {
    fn simulate(
        &self,
        system: &QmSpinSystem,
        min_rel_intensity: f64,
    ) -> Result<Vec<QmTransition>, MultipletError> {
        simulate_cluster_transitions_with_system(
            system,
            self.partition,
            self.cluster_id,
            self.part_config,
            min_rel_intensity,
        )
    }
}

struct TiedLmCtx<'a, P: TransitionProvider> {
    ppm_grid: &'a [f64],
    target: &'a [f64],
    weights: &'a [f64],
    active_indices: &'a [usize],
    b_other_active: &'a [f64],
    outside: &'a VarProOutsideStats,
    solv_cols_cached: &'a [Vec<f64>],
    shift_orbits: &'a [Vec<usize>],
    coupling_orbits: &'a [Vec<usize>],
    params: &'a [TiedParam],
    shift_bounds: &'a [(f64, f64)],
    j_bound: f64,
    fit_baseline: bool,
    ppm_mid: f64,
    half_span: f64,
    extra_fwhm_hz: f64,
    kernel_gaussian_fraction: f64,
    scale_floor: f64,
    area_normalize: bool,
    provider: &'a P,
}

type NormalEquations = (Vec<f64>, Vec<f64>, Vec<f64>);

impl<'a, P: TransitionProvider> TiedLmCtx<'a, P> {
    fn effective_lineshape(&self, native_fwhm: f64, native_gauss: f64) -> (f64, f64) {
        if self.extra_fwhm_hz <= 1e-9 {
            (native_fwhm, native_gauss)
        } else {
            let eff_fwhm = native_fwhm + self.extra_fwhm_hz;
            let w_nat = native_fwhm / eff_fwhm.max(1e-9);
            let eff_gauss = (w_nat * native_gauss + (1.0 - w_nat) * self.kernel_gaussian_fraction)
                .clamp(0.0, 1.0);
            (eff_fwhm, eff_gauss)
        }
    }

    fn extract_theta(
        &self,
        sys: &QmSpinSystem,
        fwhm: f64,
        gauss: f64,
        solv_terms: &[OverlappingSolventTerm],
    ) -> Vec<f64> {
        self.params
            .iter()
            .map(|p| match *p {
                TiedParam::ShiftOrbit(o) => sys.spins[self.shift_orbits[o][0]].shift_ppm,
                TiedParam::CouplingOrbit(o) => sys.couplings[self.coupling_orbits[o][0]].j_hz,
                TiedParam::Fwhm => fwhm,
                TiedParam::GaussianFraction => gauss,
                TiedParam::SolvShift(k) => solv_terms[k].center_ppm,
                TiedParam::SolvFwhm(k) => solv_terms[k].fwhm_hz,
            })
            .collect()
    }

    fn apply_theta(
        &self,
        sys: &mut QmSpinSystem,
        fwhm: &mut f64,
        gauss: &mut f64,
        solv_terms: &mut [OverlappingSolventTerm],
        theta: &[f64],
    ) -> bool {
        let mut solv_changed = false;
        for (p, &val) in self.params.iter().zip(theta.iter()) {
            match *p {
                TiedParam::ShiftOrbit(o) => {
                    let (lo, hi) = self.shift_bounds[o];
                    let v = val.clamp(lo, hi);
                    for &si in &self.shift_orbits[o] {
                        sys.spins[si].shift_ppm = v;
                    }
                }
                TiedParam::CouplingOrbit(o) => {
                    let v = val.clamp(-self.j_bound, self.j_bound);
                    for &ki in &self.coupling_orbits[o] {
                        sys.couplings[ki].j_hz = v;
                    }
                }
                TiedParam::Fwhm => {
                    *fwhm = val.clamp(0.05, 50.0);
                }
                TiedParam::GaussianFraction => {
                    *gauss = val.clamp(0.0, 1.0);
                }
                TiedParam::SolvShift(k) => {
                    let r = solv_terms[k].ref_ppm;
                    let nv = val.clamp(r - 0.015, r + 0.015);
                    if (nv - solv_terms[k].center_ppm).abs() > 0.0 {
                        solv_terms[k].center_ppm = nv;
                        solv_changed = true;
                    }
                }
                TiedParam::SolvFwhm(k) => {
                    let nv = val.clamp(0.15, solv_terms[k].max_fwhm_hz);
                    if (nv - solv_terms[k].fwhm_hz).abs() > 0.0 {
                        solv_terms[k].fwhm_hz = nv;
                        solv_changed = true;
                    }
                }
            }
        }
        solv_changed
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate(
        &self,
        sys: &QmSpinSystem,
        native_fwhm: f64,
        native_gauss: f64,
        solv_terms: &[OverlappingSolventTerm],
        reuse_solv_cols: bool,
        cached_tr: Option<&[QmTransition]>,
    ) -> Result<TiedEvalCandidate, MultipletError> {
        let transitions = match cached_tr {
            Some(tr) => tr.to_vec(),
            None => self.provider.simulate(sys, 1e-6)?,
        };
        let (eff_fwhm, eff_gauss) = self.effective_lineshape(native_fwhm, native_gauss);
        let basis_active = evaluate_unit_basis_subset_mode(
            self.ppm_grid,
            self.active_indices,
            &transitions,
            sys.field_mhz,
            eff_fwhm,
            eff_gauss,
            self.area_normalize,
        );
        let dynamic_solv: Vec<Vec<f64>>;
        let solv_cols: &[Vec<f64>] =
            if reuse_solv_cols && self.solv_cols_cached.len() == solv_terms.len() {
                self.solv_cols_cached
            } else {
                dynamic_solv = evaluate_solvent_bases(
                    self.ppm_grid,
                    solv_terms,
                    sys.field_mhz,
                    self.extra_fwhm_hz,
                    self.kernel_gaussian_fraction,
                );
                &dynamic_solv
            };
        let proj = project_weighted_varpro_active(
            self.ppm_grid,
            self.target,
            self.weights,
            self.active_indices,
            &basis_active,
            self.b_other_active,
            solv_cols,
            self.outside,
            self.fit_baseline,
            self.ppm_mid,
            self.half_span,
            self.scale_floor,
        );
        Ok(TiedEvalCandidate {
            system: sys.clone(),
            native_fwhm_hz: native_fwhm,
            gaussian_fraction: native_gauss,
            scale: proj.scale,
            baseline_offset: proj.offset,
            baseline_slope: proj.slope,
            solv_terms: solv_terms.to_vec(),
            solv_amps: proj.solv_amps,
            transitions,
            res_active_w: proj.res_w,
            cost: proj.cost,
        })
    }

    fn compute_normal_eqs(
        &self,
        cur: &TiedEvalCandidate,
        reuse_solv_base_for_analyte: bool,
    ) -> Result<NormalEquations, MultipletError> {
        let m_act = self.active_indices.len();
        let p = self.params.len();
        let theta = self.extract_theta(
            &cur.system,
            cur.native_fwhm_hz,
            cur.gaussian_fraction,
            &cur.solv_terms,
        );
        let (eff_fwhm, _) = self.effective_lineshape(cur.native_fwhm_hz, cur.gaussian_fraction);

        let mut jac = vec![0.0_f64; p * m_act];
        for (col, param) in self.params.iter().enumerate() {
            let eps = match *param {
                TiedParam::ShiftOrbit(_) => {
                    (1e-4 * eff_fwhm / cur.system.field_mhz).clamp(1e-6, 1e-3)
                }
                TiedParam::CouplingOrbit(_) => 1e-3,
                TiedParam::Fwhm => (cur.native_fwhm_hz * 1e-3).clamp(1e-4, 2e-2),
                TiedParam::GaussianFraction => 1e-3,
                TiedParam::SolvShift(_) => {
                    (1e-4 * eff_fwhm / cur.system.field_mhz).clamp(1e-6, 1e-3)
                }
                TiedParam::SolvFwhm(k) => (cur.solv_terms[k].fwhm_hz * 1e-3).clamp(1e-4, 2e-2),
            };

            let mut th_p = theta.clone();
            let mut th_m = theta.clone();
            th_p[col] += eps;
            th_m[col] -= eps;

            let (reuse_tr, reuse_solv, span) = match *param {
                TiedParam::ShiftOrbit(o) => {
                    let (lo, hi) = self.shift_bounds[o];
                    (
                        None,
                        reuse_solv_base_for_analyte,
                        th_p[col].clamp(lo, hi) - th_m[col].clamp(lo, hi),
                    )
                }
                TiedParam::CouplingOrbit(_) => (
                    None,
                    reuse_solv_base_for_analyte,
                    th_p[col].clamp(-self.j_bound, self.j_bound)
                        - th_m[col].clamp(-self.j_bound, self.j_bound),
                ),
                TiedParam::Fwhm => (
                    Some(cur.transitions.as_slice()),
                    reuse_solv_base_for_analyte,
                    th_p[col].clamp(0.05, 50.0) - th_m[col].clamp(0.05, 50.0),
                ),
                TiedParam::GaussianFraction => (
                    Some(cur.transitions.as_slice()),
                    reuse_solv_base_for_analyte,
                    th_p[col].clamp(0.0, 1.0) - th_m[col].clamp(0.0, 1.0),
                ),
                TiedParam::SolvShift(k) => {
                    let r = cur.solv_terms[k].ref_ppm;
                    (
                        Some(cur.transitions.as_slice()),
                        false,
                        th_p[col].clamp(r - 0.015, r + 0.015)
                            - th_m[col].clamp(r - 0.015, r + 0.015),
                    )
                }
                TiedParam::SolvFwhm(k) => {
                    let mx = cur.solv_terms[k].max_fwhm_hz;
                    (
                        Some(cur.transitions.as_slice()),
                        false,
                        th_p[col].clamp(0.15, mx) - th_m[col].clamp(0.15, mx),
                    )
                }
            };
            if span.abs() <= 1e-12 {
                continue;
            }
            let inv_2h = 1.0 / span;

            let mut sys_p = cur.system.clone();
            let mut fw_p = cur.native_fwhm_hz;
            let mut ga_p = cur.gaussian_fraction;
            let mut st_p = cur.solv_terms.clone();
            self.apply_theta(&mut sys_p, &mut fw_p, &mut ga_p, &mut st_p, &th_p);
            let eval_p = self.evaluate(&sys_p, fw_p, ga_p, &st_p, reuse_solv, reuse_tr)?;

            let mut sys_m = cur.system.clone();
            let mut fw_m = cur.native_fwhm_hz;
            let mut ga_m = cur.gaussian_fraction;
            let mut st_m = cur.solv_terms.clone();
            self.apply_theta(&mut sys_m, &mut fw_m, &mut ga_m, &mut st_m, &th_m);
            let eval_m = self.evaluate(&sys_m, fw_m, ga_m, &st_m, reuse_solv, reuse_tr)?;

            let dst = &mut jac[col * m_act..(col + 1) * m_act];
            for (d, (&rp, &rm)) in dst
                .iter_mut()
                .zip(eval_p.res_active_w.iter().zip(eval_m.res_active_w.iter()))
            {
                *d = (rp - rm) * inv_2h;
            }
        }

        let mut jtj = vec![0.0_f64; p * p];
        let mut neg_jtr = vec![0.0_f64; p];
        for c1 in 0..p {
            let col1 = &jac[c1 * m_act..(c1 + 1) * m_act];
            let g: f64 = col1
                .iter()
                .zip(cur.res_active_w.iter())
                .map(|(&c, &r)| c * r)
                .sum();
            neg_jtr[c1] = -g;
            for c2 in c1..p {
                let col2 = &jac[c2 * m_act..(c2 + 1) * m_act];
                let dot: f64 = col1.iter().zip(col2.iter()).map(|(&a, &b)| a * b).sum();
                jtj[c1 * p + c2] = dot;
                jtj[c2 * p + c1] = dot;
            }
        }
        Ok((theta, jtj, neg_jtr))
    }
}

struct TiedLmOutput {
    best: TiedEvalCandidate,
    iterations: usize,
    converged: bool,
    stop_reason: QmStopReason,
}

#[allow(clippy::too_many_arguments)]
fn run_tied_lm<P: TransitionProvider>(
    ctx: &TiedLmCtx<'_, P>,
    start_sys: &QmSpinSystem,
    start_fwhm: f64,
    start_gauss: f64,
    start_solv_terms: &[OverlappingSolventTerm],
    max_iters: usize,
    tol_cost: f64,
    tol_step: f64,
) -> Result<TiedLmOutput, MultipletError> {
    let p = ctx.params.len();
    let mut cur_sys = start_sys.clone();
    let mut cur_fwhm = start_fwhm.clamp(0.05, 50.0);
    let mut cur_gauss = start_gauss.clamp(0.0, 1.0);
    let mut cur_solv = start_solv_terms.to_vec();
    let mut reuse_solv_cols = ctx.solv_cols_cached.len() == cur_solv.len();
    let mut cur = ctx.evaluate(
        &cur_sys,
        cur_fwhm,
        cur_gauss,
        &cur_solv,
        reuse_solv_cols,
        None,
    )?;

    if p == 0 {
        return Ok(TiedLmOutput {
            best: cur,
            iterations: 0,
            converged: true,
            stop_reason: QmStopReason::Converged,
        });
    }
    if max_iters == 0 {
        return Ok(TiedLmOutput {
            best: cur,
            iterations: 0,
            converged: false,
            stop_reason: QmStopReason::MaxIterations,
        });
    }

    let (eff_fwhm, _) = ctx.effective_lineshape(cur_fwhm, cur_gauss);
    let shift_cap_ppm = (2.0 * eff_fwhm / cur_sys.field_mhz).clamp(15.0 / cur_sys.field_mhz, 0.12);
    let mut lambda = 1e-3_f64;
    let mut iterations = 0usize;
    let mut converged = false;
    let mut stop_reason = QmStopReason::MaxIterations;

    for iter in 0..max_iters {
        iterations = iter + 1;
        let (theta, jtj, neg_jtr) = ctx.compute_normal_eqs(&cur, reuse_solv_cols)?;
        let grad_max = neg_jtr.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let max_diag = (0..p)
            .map(|i| jtj[i * p + i].max(0.0))
            .fold(0.0_f64, f64::max);
        let diag_floor = (1e-10 * max_diag).max(1e-14);

        let mut accepted = false;
        let mut best_cost_drop = 0.0_f64;
        let mut best_step_norm = 0.0_f64;
        let mut first_step_norm: Option<f64> = None;

        for _sub in 0..16 {
            let mut damped = jtj.clone();
            for i in 0..p {
                let d_i = damped[i * p + i].max(diag_floor);
                damped[i * p + i] += lambda * (d_i + diag_floor);
            }
            let Some(mut step) = solve_linear_system(&damped, &neg_jtr, p) else {
                lambda = (lambda * 8.0).clamp(1e-6, 1e10);
                continue;
            };

            let mut max_ratio = 1.0_f64;
            for (k_idx, param) in ctx.params.iter().enumerate() {
                let cap = match *param {
                    TiedParam::ShiftOrbit(_) => shift_cap_ppm,
                    TiedParam::CouplingOrbit(_) => 4.0,
                    TiedParam::Fwhm | TiedParam::SolvFwhm(_) => 2.5,
                    TiedParam::GaussianFraction => 0.25,
                    TiedParam::SolvShift(_) => 0.012,
                };
                if cap > 0.0 {
                    max_ratio = max_ratio.max(step[k_idx].abs() / cap);
                }
            }
            if max_ratio > 1.0 {
                let inv = 1.0 / max_ratio;
                for s in &mut step {
                    *s *= inv;
                }
            }

            if first_step_norm.is_none() {
                let sn = step
                    .iter()
                    .enumerate()
                    .map(|(i, s)| match ctx.params[i] {
                        TiedParam::ShiftOrbit(_) | TiedParam::SolvShift(_) => {
                            s.abs() * cur_sys.field_mhz
                        }
                        _ => s.abs(),
                    })
                    .fold(0.0_f64, f64::max);
                first_step_norm = Some(sn);
            }

            let mut trial_theta = theta.clone();
            for i in 0..p {
                trial_theta[i] += step[i];
            }
            let mut trial_sys = cur_sys.clone();
            let mut trial_fwhm = cur_fwhm;
            let mut trial_gauss = cur_gauss;
            let mut trial_solv = cur_solv.clone();
            let solv_changed = ctx.apply_theta(
                &mut trial_sys,
                &mut trial_fwhm,
                &mut trial_gauss,
                &mut trial_solv,
                &trial_theta,
            );
            let cand = ctx.evaluate(
                &trial_sys,
                trial_fwhm,
                trial_gauss,
                &trial_solv,
                reuse_solv_cols && !solv_changed,
                None,
            )?;

            if cand.cost < cur.cost {
                best_cost_drop = (cur.cost - cand.cost) / cur.cost.max(1e-18);
                best_step_norm = step
                    .iter()
                    .enumerate()
                    .map(|(i, s)| match ctx.params[i] {
                        TiedParam::ShiftOrbit(_) | TiedParam::SolvShift(_) => {
                            s.abs() * cur_sys.field_mhz
                        }
                        _ => s.abs(),
                    })
                    .fold(0.0_f64, f64::max);
                cur = cand;
                cur_sys = cur.system.clone();
                cur_fwhm = cur.native_fwhm_hz;
                cur_gauss = cur.gaussian_fraction;
                cur_solv = cur.solv_terms.clone();
                if solv_changed {
                    reuse_solv_cols = false;
                }
                lambda = (lambda * 0.35).max(1e-6);
                accepted = true;
                break;
            } else {
                lambda = (lambda * 8.0).clamp(1e-6, 1e10);
            }
        }

        if accepted {
            if best_cost_drop <= tol_cost || best_step_norm <= tol_step {
                converged = true;
                stop_reason = QmStopReason::Converged;
                break;
            }
        } else if cur.cost <= 1e-18
            || grad_max <= 1e-12
            || first_step_norm.is_some_and(|sn| sn <= tol_step)
        {
            converged = true;
            stop_reason = QmStopReason::Converged;
            break;
        } else {
            converged = false;
            stop_reason = QmStopReason::Stalled;
            break;
        }
    }

    Ok(TiedLmOutput {
        best: cur,
        iterations,
        converged,
        stop_reason,
    })
}

/// Configuration for single-system (`N <= MAX_QM_SPINS`) continuation + symmetry-tied fitting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct SymmetryTiedFitConfig {
    pub fit: QmFitConfig,
    pub continuation: ContinuationSchedule,
    pub nuisance_mask: NuisanceMaskConfig,
    pub apply_nuisance_mask: bool,
    /// Optional explicit per-bin weights (`0.0` masked, `1.0` active) combined with nuisance mask.
    pub point_weights: Option<Vec<f64>>,
}

/// Output of [`fit_qm_continuation`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContinuationFitReport {
    pub fit_result: QmFitResult,
    pub masked_r_squared: f64,
    pub masked_rms_residual: f64,
    pub stage_masked_r_squared: Vec<f64>,
    pub nuisance_mask: Option<NuisanceMaskResult>,
    /// Applied nuisance mask windows and jointly fitted overlapping solvent Lorentzians.
    pub applied_masks: Vec<NuisanceMaskWindow>,
}

/// Fit a single quantum-mechanical spin system (`<= MAX_QM_SPINS`) using broadened-to-sharp
/// homotopy continuation (`ContinuationSchedule`), optional `SymmetryConstraintMap` shift &
/// coupling orbit tying, and optional nuisance-singlet masking / overlapping solvent Lorentzian
/// decomposition (`T30.9a` + `T30.9b`).
pub fn fit_qm_continuation(
    ppm_grid: &[f64],
    observed: &[f64],
    initial: &QmSpinSystem,
    initial_lineshape: &QmLineshapeConfig,
    symmetry: Option<&SymmetryConstraintMap>,
    spin_to_mol_atom: Option<&[usize]>,
    config: &SymmetryTiedFitConfig,
) -> Result<ContinuationFitReport, MultipletError> {
    initial.validate()?;
    initial_lineshape.validate()?;
    let (ppm_min, ppm_max, _) = validate_spectrum_grid(ppm_grid, observed, initial.field_mhz)?;
    let m = ppm_grid.len();
    let ppm_mid = 0.5 * (ppm_min + ppm_max);
    let half_span = 0.5 * (ppm_max - ppm_min);

    if let Some(pw) = config.point_weights.as_ref() {
        if pw.len() != m || pw.iter().any(|w| !w.is_finite() || *w < 0.0) {
            return Err(MultipletError::InvalidParameter(
                "point_weights must match ppm_grid length and contain finite >= 0 weights"
                    .to_string(),
            ));
        }
    }

    let j_bound = config.fit.j_bound_hz.abs();
    if !j_bound.is_finite() || j_bound <= 0.0 {
        return Err(MultipletError::InvalidParameter(
            "j_bound_hz must be finite and > 0".to_string(),
        ));
    }

    let mut cur_sys = initial.clone();
    for c in &mut cur_sys.couplings {
        c.j_hz = c.j_hz.clamp(-j_bound, j_bound);
    }
    let orbits = build_symmetry_param_orbits(&cur_sys, symmetry, spin_to_mol_atom)?;
    synchronize_system_to_orbits(&mut cur_sys, &orbits);

    let (shift_min, shift_max) = config
        .fit
        .shift_bounds_ppm
        .unwrap_or((ppm_min - 0.5, ppm_max + 0.5));
    if !shift_min.is_finite() || !shift_max.is_finite() || shift_min >= shift_max {
        return Err(MultipletError::InvalidParameter(format!(
            "invalid shift_bounds_ppm ({shift_min}, {shift_max})"
        )));
    }
    let shift_bounds = vec![(shift_min, shift_max); orbits.shift_orbits.len()];

    // Compute nuisance-singlet mask & any overlapping known-solvent Lorentzian terms if requested.
    let active_shifts: Vec<f64> = cur_sys
        .spins
        .iter()
        .filter(|s| s.active)
        .map(|s| s.shift_ppm)
        .collect();
    let nuisance_mask = if config.apply_nuisance_mask {
        Some(detect_nuisance_singlet_masks(
            ppm_grid,
            observed,
            &active_shifts,
            cur_sys.field_mhz,
            &config.nuisance_mask,
        )?)
    } else {
        None
    };

    let mut cur_solv = if let Some(ref nm) = nuisance_mask {
        collect_overlapping_solvent_terms(
            ppm_grid,
            observed,
            &cur_sys,
            nm,
            &config.nuisance_mask,
            initial_lineshape.fwhm_hz,
        )
    } else {
        Vec::new()
    };

    let mut weights = vec![1.0_f64; m];
    if let Some(ref nm) = nuisance_mask {
        for (w, &nw) in weights.iter_mut().zip(nm.weights.iter()) {
            *w *= nw;
        }
    }
    if let Some(ref pw) = config.point_weights {
        for (w, &p) in weights.iter_mut().zip(pw.iter()) {
            *w *= p;
        }
    }
    if weights.iter().all(|&w| w <= 0.0) {
        return Err(MultipletError::EmptyOrInvalidSpectrum(
            "all spectral bins were masked out".to_string(),
        ));
    }

    let active_indices: Vec<usize> = (0..m).filter(|&i| weights[i] > 0.0).collect();
    let b_other_active = vec![0.0_f64; active_indices.len()];
    let provider = DirectClusterProvider;

    let mut cur_fwhm = initial_lineshape.fwhm_hz.clamp(0.05, 50.0);
    let mut cur_gauss = initial_lineshape.gaussian_fraction.clamp(0.0, 1.0);
    let stages = config.continuation.normalized_stages();
    let mut stage_r2 = Vec::with_capacity(stages.len());
    let mut total_iters = 0usize;
    let mut last_converged = true;
    let mut last_stop = QmStopReason::Converged;

    // Interpolated clean trace used strictly for broad continuation target convolution so masked
    // solvent spikes do not bleed into neighboring multiplets.
    let y_clean = interpolate_masked_bins(ppm_grid, observed, &weights);

    for &extra_fwhm in &stages {
        let is_native = extra_fwhm <= 1e-9;
        let target = if is_native {
            observed.to_vec()
        } else {
            convolve_spectrum_with_fwhm(
                ppm_grid,
                &y_clean,
                cur_sys.field_mhz,
                extra_fwhm,
                config.continuation.kernel_gaussian_fraction,
            )?
        };

        let mut params = Vec::new();
        if config.fit.fit_shifts {
            for o in 0..orbits.shift_orbits.len() {
                params.push(TiedParam::ShiftOrbit(o));
            }
        }
        // In wide broadening (>= 4 Hz), multiplets are coalesced, so hold couplings & FWHM fixed
        // while chemical shifts glide out of flat baseline valleys; unlock couplings + FWHM at <= 1.5 Hz.
        let allow_couplings = config.fit.fit_couplings && extra_fwhm < 4.0;
        if allow_couplings {
            for o in 0..orbits.coupling_orbits.len() {
                params.push(TiedParam::CouplingOrbit(o));
            }
        }
        if extra_fwhm < 4.0 && config.fit.fit_fwhm {
            params.push(TiedParam::Fwhm);
        }
        if is_native && config.fit.fit_gaussian_fraction {
            params.push(TiedParam::GaussianFraction);
        }
        if extra_fwhm < 4.0 {
            for ks in 0..cur_solv.len() {
                params.push(TiedParam::SolvShift(ks));
                params.push(TiedParam::SolvFwhm(ks));
            }
        }

        let max_it = if is_native {
            config.fit.max_iters
        } else {
            config.continuation.max_iters_per_stage
        };

        let outside = VarProOutsideStats::zero(cur_solv.len());
        let solv_cols = evaluate_solvent_bases(
            ppm_grid,
            &cur_solv,
            cur_sys.field_mhz,
            extra_fwhm,
            config.continuation.kernel_gaussian_fraction,
        );
        let ctx = TiedLmCtx {
            ppm_grid,
            target: &target,
            weights: &weights,
            active_indices: &active_indices,
            b_other_active: &b_other_active,
            outside: &outside,
            solv_cols_cached: &solv_cols,
            shift_orbits: &orbits.shift_orbits,
            coupling_orbits: &orbits.coupling_orbits,
            params: &params,
            shift_bounds: &shift_bounds,
            j_bound,
            fit_baseline: config.fit.fit_baseline,
            ppm_mid,
            half_span,
            extra_fwhm_hz: extra_fwhm,
            kernel_gaussian_fraction: config.continuation.kernel_gaussian_fraction,
            scale_floor: 1e-9,
            area_normalize: false,
            provider: &provider,
        };

        let run = run_tied_lm(
            &ctx,
            &cur_sys,
            cur_fwhm,
            cur_gauss,
            &cur_solv,
            max_it,
            config.fit.tol_cost,
            config.fit.tol_step,
        )?;
        cur_sys = run.best.system;
        cur_fwhm = run.best.native_fwhm_hz;
        cur_gauss = run.best.gaussian_fraction;
        cur_solv = run.best.solv_terms;
        let mut best_amps = run.best.solv_amps;
        total_iters += run.iterations;
        last_converged = run.converged;
        last_stop = run.stop_reason;

        // Probe relative J sign inversions at native stage when R^2 < 0.999.
        let mut best_cost = run.best.cost;
        let stage_solv_cols = evaluate_solvent_bases(
            ppm_grid,
            &cur_solv,
            cur_sys.field_mhz,
            extra_fwhm,
            config.continuation.kernel_gaussian_fraction,
        );
        let mut stage_pred = {
            let (ef, eg) = ctx.effective_lineshape(cur_fwhm, cur_gauss);
            let ls = QmLineshapeConfig {
                fwhm_hz: ef,
                gaussian_fraction: eg,
                scale: run.best.scale,
                baseline_offset: run.best.baseline_offset,
                baseline_slope: run.best.baseline_slope,
            };
            let mut pred =
                evaluate_qm_spectrum(ppm_grid, &run.best.transitions, cur_sys.field_mhz, &ls);
            for (ks, sc) in stage_solv_cols.iter().enumerate() {
                let amp = best_amps.get(ks).copied().unwrap_or(0.0);
                for (dst, &sv) in pred.iter_mut().zip(sc.iter()) {
                    *dst += amp * sv;
                }
            }
            pred
        };
        let (mut r2_stage, _) = compute_masked_r_squared(&target, &stage_pred, &weights);

        if is_native
            && config.fit.try_sign_flips
            && cur_sys.spins.len() >= 3
            && config.fit.fit_couplings
            && orbits.coupling_orbits.len() >= 2
            && r2_stage < 0.999
        {
            for orb in &orbits.coupling_orbits {
                if cur_sys.couplings[orb[0]].j_hz.abs() < 1e-3 {
                    continue;
                }
                let mut flipped = cur_sys.clone();
                for &k in orb {
                    flipped.couplings[k].j_hz = -flipped.couplings[k].j_hz;
                }
                let flip_run = run_tied_lm(
                    &ctx,
                    &flipped,
                    cur_fwhm,
                    cur_gauss,
                    &cur_solv,
                    (max_it / 2).clamp(20, 40),
                    config.fit.tol_cost,
                    config.fit.tol_step,
                )?;
                total_iters += flip_run.iterations;
                if flip_run.best.cost + 1e-12 < best_cost {
                    best_cost = flip_run.best.cost;
                    cur_sys = flip_run.best.system;
                    cur_fwhm = flip_run.best.native_fwhm_hz;
                    cur_gauss = flip_run.best.gaussian_fraction;
                    cur_solv = flip_run.best.solv_terms;
                    best_amps = flip_run.best.solv_amps;
                    last_converged = flip_run.converged;
                    last_stop = flip_run.stop_reason;
                    let ls = QmLineshapeConfig {
                        fwhm_hz: cur_fwhm,
                        gaussian_fraction: cur_gauss,
                        scale: flip_run.best.scale,
                        baseline_offset: flip_run.best.baseline_offset,
                        baseline_slope: flip_run.best.baseline_slope,
                    };
                    stage_pred = evaluate_qm_spectrum(
                        ppm_grid,
                        &flip_run.best.transitions,
                        cur_sys.field_mhz,
                        &ls,
                    );
                    let flip_sc = evaluate_solvent_bases(
                        ppm_grid,
                        &cur_solv,
                        cur_sys.field_mhz,
                        extra_fwhm,
                        config.continuation.kernel_gaussian_fraction,
                    );
                    for (ks, sc) in flip_sc.iter().enumerate() {
                        let amp = best_amps.get(ks).copied().unwrap_or(0.0);
                        for (dst, &sv) in stage_pred.iter_mut().zip(sc.iter()) {
                            *dst += amp * sv;
                        }
                    }
                    r2_stage = compute_masked_r_squared(&target, &stage_pred, &weights).0;
                }
            }
        }
        stage_r2.push(r2_stage);
    }

    // Final native evaluation & VarPro projection on unbroadened target.
    let final_tr = simulate_qm_transitions(&cur_sys, 1e-6)?;
    let final_basis_act = evaluate_unit_basis_subset(
        ppm_grid,
        &active_indices,
        &final_tr,
        cur_sys.field_mhz,
        cur_fwhm,
        cur_gauss,
    );
    let final_solv_cols = evaluate_solvent_bases(
        ppm_grid,
        &cur_solv,
        cur_sys.field_mhz,
        0.0,
        config.continuation.kernel_gaussian_fraction,
    );
    let final_outside = VarProOutsideStats::zero(cur_solv.len());
    let final_proj = project_weighted_varpro_active(
        ppm_grid,
        observed,
        &weights,
        &active_indices,
        &final_basis_act,
        &b_other_active,
        &final_solv_cols,
        &final_outside,
        config.fit.fit_baseline,
        ppm_mid,
        half_span,
        1e-9,
    );
    let final_ls = QmLineshapeConfig {
        fwhm_hz: cur_fwhm,
        gaussian_fraction: cur_gauss,
        scale: final_proj.scale,
        baseline_offset: final_proj.offset,
        baseline_slope: final_proj.slope,
    };
    let mut fitted_trace = evaluate_qm_spectrum(ppm_grid, &final_tr, cur_sys.field_mhz, &final_ls);
    for (ks, sc) in final_solv_cols.iter().enumerate() {
        let amp = final_proj.solv_amps.get(ks).copied().unwrap_or(0.0);
        for (dst, &sv) in fitted_trace.iter_mut().zip(sc.iter()) {
            *dst += amp * sv;
        }
    }
    let residual_trace: Vec<f64> = fitted_trace
        .iter()
        .zip(observed.iter())
        .map(|(&p, &y)| p - y)
        .collect();
    let (masked_r2, masked_rms) = compute_masked_r_squared(observed, &fitted_trace, &weights);
    let (full_r2, full_rms) = compute_masked_r_squared(observed, &fitted_trace, &vec![1.0; m]);
    let y_range = {
        let ymin = observed.iter().copied().fold(f64::INFINITY, f64::min);
        let ymax = observed.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (ymax - ymin).max(1e-12)
    };
    let applied_masks = match nuisance_mask.as_ref() {
        Some(nm) => build_applied_masks_summary(
            nm,
            &cur_solv,
            &final_proj.solv_amps,
            cur_sys.field_mhz,
            y_range,
        ),
        None => Vec::new(),
    };

    let n_spins = cur_sys.spins.len();
    let n_coupl = cur_sys.couplings.len();
    let fit_result = QmFitResult {
        fit_model: MultipletFitModel::Qm,
        fitted_system: cur_sys,
        first_order_couplings: Vec::new(),
        lineshape: final_ls,
        transitions: final_tr,
        fitted_trace,
        residual_trace,
        rms_residual: full_rms,
        normalized_rms: full_rms / y_range,
        r_squared: full_r2,
        iterations: total_iters,
        total_iterations_all_hypotheses: total_iters,
        converged: last_converged,
        stop_reason: last_stop,
        sign_flips_tested: 0,
        param_std_errors: QmParamStdErrors {
            shift_ppm_se: vec![0.0; n_spins],
            coupling_hz_se: vec![0.0; n_coupl],
            fwhm_hz_se: None,
            shift_ppm_identifiable: vec![false; n_spins],
            coupling_hz_identifiable: vec![false; n_coupl],
            fwhm_identifiable: false,
        },
        coupling_sign_status: vec![CouplingSignStatus::Undetermined; n_coupl],
        coupling_sign_delta_chi2: vec![0.0; n_coupl],
        sign_convention_note: "symmetry-tied continuation QM refinement".to_string(),
    };

    Ok(ContinuationFitReport {
        fit_result,
        masked_r_squared: masked_r2,
        masked_rms_residual: masked_rms,
        stage_masked_r_squared: stage_r2,
        nuisance_mask,
        applied_masks,
    })
}

// ============================================================================
// T30.10: Weak-Coupling Whole-Molecule Partitioning & Fitting
// ============================================================================

/// Configuration for decomposing a 15–30+ spin network into strongly coupled QM clusters (`T30.10`).
///
/// # Valid Weak-Coupling Partition Cutoff Regime
/// When an edge with coupling $J$ (Hz) and shift separation $\Delta\nu$ (Hz) is cut across
/// clusters with secular $J I_z S_z$ splitting, Pople–Schneider–Bernstein perturbation theory gives:
/// - Maximum line-position error: $\delta\nu_{\max} \approx \frac{J^2}{2\Delta\nu} = \frac{|J|}{2r}$
///   where $r = |\Delta\nu / J|$
/// - Relative transition intensity ("roofing") error: $\delta I_{\text{rel}} \approx \frac{1}{\sqrt{1 + r^2}}$
///
/// Cut-off regime guidance across $r \in [3.0, 32.0]$ (benchmarked at $J = 10$ Hz, FWHM $= 1.2$ Hz):
/// - $r < 12.0$: strong second-order AB roofing ($\ge 9\%$ relative intensity distortion, $\approx 46\%$
///   at $r = 3.0$); spin pairs below this cutoff should remain in the same exact QM block unless
///   [`Self::max_cluster_spins`] forces fallback cutting of the weakest link.
/// - $r = 15.0$: $\delta\nu_{\max} \approx 0.167$ Hz, $\delta I_{\text{rel}} \approx 7.1\%$, $R^2 \approx 0.958$.
/// - $r = 20.0$: $\delta\nu_{\max} \approx 0.125$ Hz, $\delta I_{\text{rel}} \approx 5.3\%$, $R^2 \approx 0.976$.
/// - $r = 25.0$: $\delta\nu_{\max} \approx 0.100$ Hz, $\delta I_{\text{rel}} \approx 4.2\%$, $R^2 \approx 0.985$.
/// - $r \ge 30.0$ (default): guarantees $\delta\nu_{\max} \le 0.0833$ Hz ($< 0.10$ Hz precision target),
///   $\delta I_{\text{rel}} \le 3.45\%$, and $R^2 \ge 0.989$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WholeMolPartitionConfig {
    /// Maximum `|Δν_ij / J_ij|` ratio classified as strongly coupled (default `30.0`, keeping
    /// cross-cluster second-order frequency errors strictly below `0.10` Hz at `|J| <= 10` Hz).
    pub strong_coupling_threshold: f64,
    /// Hard cap on active spins per QM cluster (`<= MAX_QM_SPINS = 10`).
    pub max_cluster_spins: usize,
    /// Minimum scalar coupling magnitude (Hz) retained in the spin graph.
    pub min_coupling_hz: f64,
    /// Maximum exact Pascal-grouped external sub-spectra per cluster before weak tail folding.
    pub max_exact_passive_configs: usize,
    /// Merge uncoupled equivalent spins sharing identical shift (`|Δν| <= 0.05 Hz`) and identical
    /// external coupling vectors into a single cluster when `combined_size <= max_cluster_spins`.
    pub merge_equivalent_uncoupled_groups: bool,
    /// Keep entire connected spin components exact (ignoring `strong_coupling_threshold`) whenever
    /// their spin count is `<= keep_connected_components_up_to.min(max_cluster_spins)`.
    /// Defaults to `0` (disabled) so legacy partitioning tests remain unchanged.
    #[serde(default)]
    pub keep_connected_components_up_to: usize,
}

impl Default for WholeMolPartitionConfig {
    fn default() -> Self {
        Self {
            strong_coupling_threshold: 30.0,
            max_cluster_spins: MAX_QM_SPINS,
            min_coupling_hz: 1e-6,
            max_exact_passive_configs: 256,
            merge_equivalent_uncoupled_groups: true,
            keep_connected_components_up_to: 0,
        }
    }
}

/// One strongly coupled spin cluster inside [`SpinNetworkPartition`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpinCluster {
    pub cluster_id: usize,
    /// Global spin indices (`0..system.spins.len()`) belonging to this cluster (`len <= MAX_QM_SPINS`).
    pub spin_indices: Vec<usize>,
    /// Indices into `system.couplings` strictly inside this cluster.
    pub intra_coupling_indices: Vec<usize>,
    /// Indices into `system.couplings` connecting a spin in this cluster to an external cluster.
    pub inter_coupling_indices: Vec<usize>,
}

/// Weak secular inter-cluster edge `(cluster_a, local_a) <-> (cluster_b, local_b)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InterClusterCoupling {
    pub coupling_index: usize,
    pub cluster_a: usize,
    pub local_spin_a: usize,
    pub global_spin_a: usize,
    pub cluster_b: usize,
    pub local_spin_b: usize,
    pub global_spin_b: usize,
    pub j_hz: f64,
    pub delta_nu_hz: f64,
    pub coupling_group: Option<usize>,
}

/// Complete decomposition of a whole-molecule spin network into strongly coupled clusters and
/// weak secular `J I_z S_z` inter-cluster edges.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpinNetworkPartition {
    pub system: QmSpinSystem,
    pub clusters: Vec<SpinCluster>,
    /// Maps each global spin index -> `(cluster_id, local_spin_index)`.
    pub spin_to_cluster: Vec<(usize, usize)>,
    pub inter_cluster_couplings: Vec<InterClusterCoupling>,
}

/// Analytical Pople–Schneider–Bernstein second-order weak-coupling partition error bounds across all
/// cut inter-cluster couplings in a [`SpinNetworkPartition`] (`T30.10` / `W4`).
///
/// Reports both per-edge worst-case bounds (`max_position_error_hz`,
/// `max_relative_intensity_error`) and per-spin accumulated bounds summed across all cut
/// inter-cluster edges incident on each global spin (`max_spin_position_error_hz`,
/// `max_spin_relative_intensity_error`). For a spin crossing a cluster boundary along a single edge
/// both values coincide; for a spin coupled across a boundary to multiple partners (e.g. a methine
/// adjacent to a partitioned `CH2`), the per-spin accumulated bound sums every incident edge.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PartitionErrorBound {
    /// Smallest `|Δν / J|` ratio across all cut inter-cluster edges (`f64::INFINITY` if none).
    pub min_delta_nu_over_j: f64,
    /// Worst-case single cut-edge neglected second-order line-position shift `0.5 * (sqrt(Δν^2 + J^2) - |Δν|)` (Hz).
    pub max_position_error_hz: f64,
    /// Worst-case per-spin accumulated second-order line-position shift summed over all cut edges incident on a spin (Hz).
    pub max_spin_position_error_hz: f64,
    /// Worst-case single cut-edge neglected relative line-intensity ("roofing") error `1 / (sqrt(1 + r^2) - 1)`.
    pub max_relative_intensity_error: f64,
    /// Worst-case per-spin accumulated relative intensity ("roofing") error summed over all cut edges incident on a spin.
    pub max_spin_relative_intensity_error: f64,
    /// Number of active inter-cluster scalar couplings cut across cluster boundaries.
    pub num_inter_cluster_edges: usize,
    /// `true` when every cut inter-cluster edge satisfies `max_position_error_hz <= 0.10` Hz.
    pub within_precision_target: bool,
}

/// Compute analytical Pople–Schneider–Bernstein weak-coupling error bounds for `partition`.
pub fn estimate_partition_error_bound(partition: &SpinNetworkPartition) -> PartitionErrorBound {
    let n_spins = partition.system.spins.len();
    let mut min_ratio = f64::INFINITY;
    let mut max_pos_err = 0.0_f64;
    let mut max_int_err = 0.0_f64;
    let mut spin_pos_err = vec![0.0_f64; n_spins];
    let mut spin_int_err = vec![0.0_f64; n_spins];
    let mut count = 0usize;
    let field = partition.system.field_mhz;

    for ic in &partition.inter_cluster_couplings {
        let j_hz = partition
            .system
            .couplings
            .get(ic.coupling_index)
            .map(|c| c.j_hz)
            .unwrap_or(ic.j_hz);
        let j_abs = j_hz.abs();
        if j_abs <= 1e-12 {
            continue;
        }
        count += 1;
        let dnu_hz = (partition.system.spins[ic.global_spin_a].shift_ppm
            - partition.system.spins[ic.global_spin_b].shift_ppm)
            .abs()
            * field;
        let ratio = dnu_hz / j_abs;
        min_ratio = min_ratio.min(ratio);
        let pos_err = 0.5 * ((dnu_hz * dnu_hz + j_abs * j_abs).sqrt() - dnu_hz);
        max_pos_err = max_pos_err.max(pos_err);
        let int_err = if ratio > 1e-6 {
            1.0 / ((1.0 + ratio * ratio).sqrt() - 1.0)
        } else {
            1.0
        };
        max_int_err = max_int_err.max(int_err);
        if ic.global_spin_a < n_spins {
            spin_pos_err[ic.global_spin_a] += pos_err;
            spin_int_err[ic.global_spin_a] += int_err;
        }
        if ic.global_spin_b < n_spins {
            spin_pos_err[ic.global_spin_b] += pos_err;
            spin_int_err[ic.global_spin_b] += int_err;
        }
    }
    let max_spin_pos_err = spin_pos_err.into_iter().fold(0.0_f64, f64::max);
    let max_spin_int_err = spin_int_err.into_iter().fold(0.0_f64, f64::max);

    PartitionErrorBound {
        min_delta_nu_over_j: min_ratio,
        max_position_error_hz: max_pos_err,
        max_spin_position_error_hz: max_spin_pos_err,
        max_relative_intensity_error: max_int_err,
        max_spin_relative_intensity_error: max_spin_int_err,
        num_inter_cluster_edges: count,
        within_precision_target: max_pos_err <= 0.10,
    }
}

impl SpinNetworkPartition {
    /// Compute analytical Pople–Schneider–Bernstein weak-coupling error bounds across cut bridges.
    pub fn error_bound(&self) -> PartitionErrorBound {
        estimate_partition_error_bound(self)
    }
}

struct PartitionDsu {
    parent: Vec<usize>,
    size: Vec<usize>,
}

impl PartitionDsu {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            size: vec![1; n],
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            if ra < rb {
                self.parent[rb] = ra;
                self.size[ra] += self.size[rb];
            } else {
                self.parent[ra] = rb;
                self.size[rb] += self.size[ra];
            }
        }
    }
}

fn split_oversized_cluster(
    nodes: &[usize],
    system: &QmSpinSystem,
    max_cluster_spins: usize,
    min_coupling_hz: f64,
) -> Vec<Vec<usize>> {
    if nodes.len() <= max_cluster_spins {
        return vec![nodes.to_vec()];
    }
    let m = nodes.len();
    let mut g2l: BTreeMap<usize, usize> = BTreeMap::new();
    for (li, &gi) in nodes.iter().enumerate() {
        g2l.insert(gi, li);
    }

    #[derive(Clone)]
    struct LocalEdge {
        u: usize,
        v: usize,
        weakness: f64,
        j_abs: f64,
    }

    let mut edges: Vec<LocalEdge> = Vec::new();
    for c in &system.couplings {
        if c.j_hz.abs() < min_coupling_hz {
            continue;
        }
        if let (Some(&lu), Some(&lv)) = (g2l.get(&c.spin_i), g2l.get(&c.spin_j)) {
            let dnu = ((system.spins[c.spin_i].shift_ppm - system.spins[c.spin_j].shift_ppm)
                * system.field_mhz)
                .abs();
            let j_abs = c.j_hz.abs().max(1e-9);
            edges.push(LocalEdge {
                u: lu,
                v: lv,
                weakness: dnu / j_abs,
                j_abs,
            });
        }
    }

    // Order weakest edges first (highest |Δν / J|, then smallest |J|).
    edges.sort_by(|a, b| {
        b.weakness
            .total_cmp(&a.weakness)
            .then_with(|| a.j_abs.total_cmp(&b.j_abs))
    });

    // Helper: compute connected components given active edge mask.
    let components_from_edges = |active_edges: &[bool]| -> Vec<Vec<usize>> {
        let mut dsu = PartitionDsu::new(m);
        for (ei, e) in edges.iter().enumerate() {
            if active_edges[ei] {
                dsu.union(e.u, e.v);
            }
        }
        let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (u, &node_u) in nodes.iter().enumerate().take(m) {
            groups.entry(dsu.find(u)).or_default().push(node_u);
        }
        groups.into_values().collect()
    };

    let mut active = vec![true; edges.len()];
    // First search for a single weakest bridge edge whose removal produces balanced split.
    let mut best_bridge: Option<(usize, usize)> = None;
    for ei in 0..edges.len() {
        active[ei] = false;
        let comps = components_from_edges(&active);
        active[ei] = true;
        if comps.len() > 1 {
            let max_c = comps.iter().map(Vec::len).max().unwrap_or(m);
            best_bridge = Some((ei, max_c));
            if max_c <= max_cluster_spins {
                break;
            }
        }
    }

    if let Some((ei, max_c)) = best_bridge {
        if max_c <= max_cluster_spins || edges.len() <= m {
            active[ei] = false;
            let comps = components_from_edges(&active);
            let mut out = Vec::new();
            for sub in comps {
                out.extend(split_oversized_cluster(
                    &sub,
                    system,
                    max_cluster_spins,
                    min_coupling_hz,
                ));
            }
            return out;
        }
    }

    // General cyclic fallback: peel weakest edges sequentially until cluster disconnects.
    for ei in 0..edges.len() {
        active[ei] = false;
        let comps = components_from_edges(&active);
        if comps.len() > 1 {
            let mut out = Vec::new();
            for sub in comps {
                out.extend(split_oversized_cluster(
                    &sub,
                    system,
                    max_cluster_spins,
                    min_coupling_hz,
                ));
            }
            return out;
        }
    }

    // Deterministic chunk fallback if somehow still single component.
    nodes
        .chunks(max_cluster_spins)
        .map(|ch| ch.to_vec())
        .collect()
}

/// Partition an arbitrary-size `QmSpinSystem` into strongly coupled clusters (`<= MAX_QM_SPINS` = 10)
/// and weak secular inter-cluster edges (`T30.10`).
pub fn partition_spin_network(
    system: &QmSpinSystem,
    config: &WholeMolPartitionConfig,
) -> Result<SpinNetworkPartition, MultipletError> {
    validate_whole_mol_system(system)?;
    if !config.strong_coupling_threshold.is_finite() || config.strong_coupling_threshold < 0.0 {
        return Err(MultipletError::InvalidParameter(format!(
            "strong_coupling_threshold must be finite and >= 0, got {}",
            config.strong_coupling_threshold
        )));
    }
    let max_cap = config.max_cluster_spins.clamp(1, MAX_QM_SPINS);
    let n = system.spins.len();

    let mut dsu = PartitionDsu::new(n);
    let keep_cap = config.keep_connected_components_up_to.min(max_cap);
    if keep_cap > 0 {
        let mut comp_dsu = PartitionDsu::new(n);
        for c in &system.couplings {
            let si = &system.spins[c.spin_i];
            let sj = &system.spins[c.spin_j];
            if !si.active || !sj.active || c.j_hz.abs() < config.min_coupling_hz {
                continue;
            }
            comp_dsu.union(c.spin_i, c.spin_j);
        }
        if config.merge_equivalent_uncoupled_groups {
            let mut adj_sig: Vec<Vec<(usize, i64)>> = vec![Vec::new(); n];
            for c in &system.couplings {
                if c.j_hz.abs() < config.min_coupling_hz {
                    continue;
                }
                let qj = (c.j_hz * 1000.0).round() as i64;
                adj_sig[c.spin_i].push((c.spin_j, qj));
                adj_sig[c.spin_j].push((c.spin_i, qj));
            }
            for s in &mut adj_sig {
                s.sort_unstable();
            }
            for i in 0..n {
                if !system.spins[i].active {
                    continue;
                }
                for j in (i + 1)..n {
                    if !system.spins[j].active {
                        continue;
                    }
                    let dnu_hz = ((system.spins[i].shift_ppm - system.spins[j].shift_ppm)
                        * system.field_mhz)
                        .abs();
                    if dnu_hz <= 0.05 && adj_sig[i] == adj_sig[j] {
                        comp_dsu.union(i, j);
                    }
                }
            }
        }
        let mut comps: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for i in 0..n {
            if system.spins[i].active {
                comps.entry(comp_dsu.find(i)).or_default().push(i);
            }
        }
        for members in comps.into_values() {
            if members.len() > 1 && members.len() <= keep_cap {
                let first = members[0];
                for &m_idx in &members[1..] {
                    dsu.union(first, m_idx);
                }
            }
        }
    }
    for c in &system.couplings {
        let si = &system.spins[c.spin_i];
        let sj = &system.spins[c.spin_j];
        if !si.active || !sj.active || c.j_hz.abs() < config.min_coupling_hz {
            continue;
        }
        let dnu_hz = ((si.shift_ppm - sj.shift_ppm) * system.field_mhz).abs();
        let ratio = dnu_hz / c.j_hz.abs().max(1e-12);
        if ratio <= config.strong_coupling_threshold {
            dsu.union(c.spin_i, c.spin_j);
        }
    }

    // Optionally merge uncoupled magnetically equivalent spins (e.g. CH3 / CH2 protons without explicit
    // geminal J edges) that have identical shifts and identical external neighbor coupling signatures.
    if config.merge_equivalent_uncoupled_groups {
        let mut adj_sig: Vec<Vec<(usize, i64)>> = vec![Vec::new(); n];
        for c in &system.couplings {
            if c.j_hz.abs() < config.min_coupling_hz {
                continue;
            }
            let qj = (c.j_hz * 1000.0).round() as i64;
            adj_sig[c.spin_i].push((c.spin_j, qj));
            adj_sig[c.spin_j].push((c.spin_i, qj));
        }
        for s in &mut adj_sig {
            s.sort_unstable();
        }
        for i in 0..n {
            if !system.spins[i].active {
                continue;
            }
            for j in (i + 1)..n {
                if !system.spins[j].active {
                    continue;
                }
                let dnu_hz = ((system.spins[i].shift_ppm - system.spins[j].shift_ppm)
                    * system.field_mhz)
                    .abs();
                if dnu_hz <= 0.05 && adj_sig[i] == adj_sig[j] {
                    let ri = dsu.find(i);
                    let rj = dsu.find(j);
                    if ri != rj && dsu.size[ri] + dsu.size[rj] <= max_cap {
                        dsu.union(i, j);
                    }
                }
            }
        }
    }

    let mut raw_groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for i in 0..n {
        raw_groups.entry(dsu.find(i)).or_default().push(i);
    }

    let mut cluster_lists: Vec<Vec<usize>> = Vec::new();
    for (_root, mut grp) in raw_groups {
        grp.sort_unstable();
        if grp.len() <= max_cap {
            cluster_lists.push(grp);
        } else {
            cluster_lists.extend(split_oversized_cluster(
                &grp,
                system,
                max_cap,
                config.min_coupling_hz,
            ));
        }
    }
    cluster_lists.sort_by_key(|v| v[0]);

    let mut spin_to_cluster = vec![(0usize, 0usize); n];
    let mut clusters: Vec<SpinCluster> = Vec::with_capacity(cluster_lists.len());
    for (cid, spins) in cluster_lists.into_iter().enumerate() {
        for (local_idx, &gi) in spins.iter().enumerate() {
            spin_to_cluster[gi] = (cid, local_idx);
        }
        clusters.push(SpinCluster {
            cluster_id: cid,
            spin_indices: spins,
            intra_coupling_indices: Vec::new(),
            inter_coupling_indices: Vec::new(),
        });
    }

    let mut inter_cluster_couplings = Vec::new();
    for (k, c) in system.couplings.iter().enumerate() {
        let (ca, la) = spin_to_cluster[c.spin_i];
        let (cb, lb) = spin_to_cluster[c.spin_j];
        if ca == cb {
            clusters[ca].intra_coupling_indices.push(k);
        } else {
            clusters[ca].inter_coupling_indices.push(k);
            clusters[cb].inter_coupling_indices.push(k);
            let dnu_hz = ((system.spins[c.spin_i].shift_ppm - system.spins[c.spin_j].shift_ppm)
                * system.field_mhz)
                .abs();
            inter_cluster_couplings.push(InterClusterCoupling {
                coupling_index: k,
                cluster_a: ca,
                local_spin_a: la,
                global_spin_a: c.spin_i,
                cluster_b: cb,
                local_spin_b: lb,
                global_spin_b: c.spin_j,
                j_hz: c.j_hz,
                delta_nu_hz: dnu_hz,
                coupling_group: c.coupling_group,
            });
        }
    }

    Ok(SpinNetworkPartition {
        system: system.clone(),
        clusters,
        spin_to_cluster,
        inter_cluster_couplings,
    })
}

fn build_cluster_local_system(
    global_sys: &QmSpinSystem,
    cluster: &SpinCluster,
) -> (QmSpinSystem, BTreeMap<usize, usize>) {
    let mut g2l = BTreeMap::new();
    let mut spins = Vec::with_capacity(cluster.spin_indices.len());
    for (li, &gi) in cluster.spin_indices.iter().enumerate() {
        g2l.insert(gi, li);
        spins.push(global_sys.spins[gi].clone());
    }
    let mut couplings = Vec::with_capacity(cluster.intra_coupling_indices.len());
    for &ki in &cluster.intra_coupling_indices {
        let c = &global_sys.couplings[ki];
        let la = g2l[&c.spin_i];
        let lb = g2l[&c.spin_j];
        let mut nc = QmCoupling::new(la, lb, c.j_hz);
        nc.coupling_group = c.coupling_group;
        couplings.push(nc);
    }
    (
        QmSpinSystem {
            spins,
            couplings,
            field_mhz: global_sys.field_mhz,
        },
        g2l,
    )
}

fn binomial_prob(n: usize, k: usize) -> f64 {
    let k = k.min(n - k);
    let mut coeff = 1.0_f64;
    for i in 0..k {
        coeff *= ((n - i) as f64) / ((i + 1) as f64);
    }
    coeff / 2.0_f64.powi(n as i32)
}

/// Simulate transitions of a single cluster `cluster_id` using the parameter values in `global_sys`
/// and the topology in `partition`, folding in all weak secular `J I_z S_z` inter-cluster couplings
/// via Pascal-grouped passive sub-spectrum enumeration (and frequency-domain convolution beyond cap).
fn simulate_cluster_transitions_with_system(
    global_sys: &QmSpinSystem,
    partition: &SpinNetworkPartition,
    cluster_id: usize,
    part_config: &WholeMolPartitionConfig,
    min_rel_intensity: f64,
) -> Result<Vec<QmTransition>, MultipletError> {
    let cluster = &partition.clusters[cluster_id];
    let m = cluster.spin_indices.len();
    let (base_sub, g2l) = build_cluster_local_system(global_sys, cluster);

    // Collect external coupling vectors keyed by external global spin index.
    let mut ext_vecs: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    for &ki in &cluster.inter_coupling_indices {
        let c = &global_sys.couplings[ki];
        if c.j_hz.abs() < part_config.min_coupling_hz {
            continue;
        }
        let (local_s, ext_s) = if let Some(&la) = g2l.get(&c.spin_i) {
            (la, c.spin_j)
        } else if let Some(&lb) = g2l.get(&c.spin_j) {
            (lb, c.spin_i)
        } else {
            continue;
        };
        let entry = ext_vecs.entry(ext_s).or_insert_with(|| vec![0.0_f64; m]);
        entry[local_s] += c.j_hz;
    }

    // Fast exact 1-spin analytic secular product when cluster has only 1 active spin.
    if m == 1 {
        if !base_sub.spins[0].active {
            return Ok(Vec::new());
        }
        let mut lines = vec![(base_sub.spins[0].shift_ppm * global_sys.field_mhz, 1.0_f64)];
        for jvec in ext_vecs.values() {
            let j_hz = jvec[0];
            if j_hz.abs() < part_config.min_coupling_hz {
                continue;
            }
            let mut next = Vec::with_capacity(lines.len() * 2);
            for &(freq_hz, amp) in &lines {
                next.push((freq_hz - 0.5 * j_hz, 0.5 * amp));
                next.push((freq_hz + 0.5 * j_hz, 0.5 * amp));
            }
            // Coalesce closely overlapping lines.
            next.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut merged: Vec<(f64, f64)> = Vec::with_capacity(next.len());
            for (f, a) in next {
                if let Some(prev) = merged.last_mut() {
                    if (prev.0 - f).abs() <= 1e-4 {
                        let tot = prev.1 + a;
                        if tot > 0.0 {
                            prev.0 = (prev.0 * prev.1 + f * a) / tot;
                        }
                        prev.1 = tot;
                        continue;
                    }
                }
                merged.push((f, a));
            }
            lines = merged;
        }
        let trs: Vec<QmTransition> = lines
            .into_iter()
            .filter(|&(_, amp)| amp >= min_rel_intensity)
            .map(|(freq_hz, intensity)| QmTransition {
                freq_hz,
                shift_ppm: freq_hz / global_sys.field_mhz,
                intensity,
                lower_block: 0,
                upper_block: 1,
            })
            .collect();
        return Ok(coalesce_transitions(trs, global_sys.field_mhz));
    }

    if ext_vecs.is_empty() {
        let tr = simulate_qm_transitions(&base_sub, min_rel_intensity)?;
        return Ok(coalesce_transitions(tr, global_sys.field_mhz));
    }

    // Group external spins with identical coupling signatures into Pascal groups (n_g, jvec).
    let mut sig_groups: BTreeMap<Vec<i64>, (usize, Vec<f64>)> = BTreeMap::new();
    for (_ext, jvec) in ext_vecs {
        let key: Vec<i64> = jvec.iter().map(|&j| (j * 1e6).round() as i64).collect();
        sig_groups
            .entry(key)
            .and_modify(|(cnt, _)| *cnt += 1)
            .or_insert((1, jvec));
    }
    let mut groups: Vec<(usize, Vec<f64>)> = sig_groups.into_values().collect();
    // Prioritize strongest / asymmetric external groups for exact sub-spectrum enumeration.
    groups.sort_by(|a, b| {
        let sa: f64 = a.1.iter().map(|x| x.abs()).sum();
        let sb: f64 = b.1.iter().map(|x| x.abs()).sum();
        sb.total_cmp(&sa)
    });

    let max_cfg = part_config.max_exact_passive_configs.max(1);
    let mut exact_groups = Vec::new();
    let mut tail_groups = Vec::new();
    let mut prod = 1usize;
    for g in groups {
        let mult = g.0 + 1;
        if prod.saturating_mul(mult) <= max_cfg {
            prod *= mult;
            exact_groups.push(g);
        } else {
            tail_groups.push(g);
        }
    }

    // Enumerate Cartesian product of exact Pascal groups.
    let mut configs: Vec<(f64, Vec<f64>)> = vec![(1.0_f64, vec![0.0_f64; m])];
    for (n_g, jvec) in &exact_groups {
        let mut next = Vec::with_capacity(configs.len() * (n_g + 1));
        for (prob, shift_hz) in &configs {
            for k in 0..=*n_g {
                let p_k = prob * binomial_prob(*n_g, k);
                let m_g = (k as f64) - 0.5 * (*n_g as f64);
                let mut ns = shift_hz.clone();
                for (dst, &j_a) in ns.iter_mut().zip(jvec.iter()) {
                    *dst += m_g * j_a;
                }
                next.push((p_k, ns));
            }
        }
        configs = next;
    }

    let mut all_tr = Vec::new();
    let inv_field = 1.0 / global_sys.field_mhz;
    for (prob, delta_hz) in configs {
        let mut sub = base_sub.clone();
        for (la, &dhz) in delta_hz.iter().enumerate() {
            if sub.spins[la].active {
                sub.spins[la].shift_ppm += dhz * inv_field;
            }
        }
        let sub_tr = simulate_qm_transitions(&sub, (min_rel_intensity * 0.25).min(1e-7))?;
        for mut t in sub_tr {
            t.intensity *= prob;
            if t.intensity >= min_rel_intensity * 0.1 {
                all_tr.push(t);
            }
        }
    }

    // Fold any residual tail groups beyond `max_exact_passive_configs` via mean secular cos product.
    for (n_g, jvec) in tail_groups {
        let mean_j: f64 = jvec.iter().filter(|j| j.abs() > 1e-6).copied().sum::<f64>()
            / (jvec.iter().filter(|j| j.abs() > 1e-6).count().max(1) as f64);
        if mean_j.abs() < part_config.min_coupling_hz {
            continue;
        }
        for _ in 0..n_g {
            let mut next = Vec::with_capacity(all_tr.len() * 2);
            for t in &all_tr {
                let mut t1 = *t;
                t1.freq_hz -= 0.5 * mean_j;
                t1.shift_ppm = t1.freq_hz * inv_field;
                t1.intensity *= 0.5;
                let mut t2 = *t;
                t2.freq_hz += 0.5 * mean_j;
                t2.shift_ppm = t2.freq_hz * inv_field;
                t2.intensity *= 0.5;
                next.push(t1);
                next.push(t2);
            }
            all_tr = coalesce_transitions(next, global_sys.field_mhz);
        }
    }

    let mut coalesced = coalesce_transitions(all_tr, global_sys.field_mhz);
    coalesced.retain(|t| t.intensity >= min_rel_intensity);
    Ok(coalesced)
}

/// Simulate all transitions across every cluster in `partition` with weak secular inter-cluster
/// `J I_z S_z` splittings (`T30.10`).
pub fn simulate_partitioned_transitions(
    partition: &SpinNetworkPartition,
    config: &WholeMolPartitionConfig,
    min_rel_intensity: f64,
) -> Result<Vec<QmTransition>, MultipletError> {
    if !min_rel_intensity.is_finite() || min_rel_intensity < 0.0 {
        return Err(MultipletError::InvalidParameter(format!(
            "min_rel_intensity must be finite and >= 0, got {min_rel_intensity}"
        )));
    }
    let mut all = Vec::new();
    for cid in 0..partition.clusters.len() {
        let ctr = simulate_cluster_transitions_with_system(
            &partition.system,
            partition,
            cid,
            config,
            min_rel_intensity,
        )?;
        all.extend(ctr);
    }
    Ok(coalesce_transitions(all, partition.system.field_mhz))
}

/// Synthesize a 1D pseudo-Voigt whole-molecule spectrum from a [`SpinNetworkPartition`] (`T30.10`).
pub fn simulate_partitioned_spectrum(
    ppm_grid: &[f64],
    partition: &SpinNetworkPartition,
    lineshape: &QmLineshapeConfig,
    config: &WholeMolPartitionConfig,
) -> Result<Vec<f64>, MultipletError> {
    lineshape.validate()?;
    if ppm_grid.is_empty() {
        return Ok(Vec::new());
    }
    let transitions = simulate_partitioned_transitions(partition, config, 1e-6)?;
    Ok(evaluate_qm_spectrum(
        ppm_grid,
        &transitions,
        partition.system.field_mhz,
        lineshape,
    ))
}

/// Per-cluster residual & convergence diagnostics emitted by [`fit_whole_molecule_1d`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClusterFitReport {
    pub cluster_id: usize,
    pub spin_indices: Vec<usize>,
    pub spin_labels: Vec<String>,
    pub window_ppm: (f64, f64),
    pub local_r_squared: f64,
    pub local_masked_r_squared: f64,
    pub local_rms_residual: f64,
    pub active_bins: usize,
    pub iterations: usize,
    /// Fitted native FWHM (Hz) for this cluster (equals global FWHM when `fit_per_cluster_fwhm=false`).
    #[serde(default)]
    pub fwhm_hz: f64,
    /// Equivalent peak-height-normalized scale factor for `evaluate_qm_spectrum` on this cluster.
    #[serde(default)]
    pub peak_height_scale: f64,
}

/// Configuration for whole-molecule 1D QM fitting (`fit_whole_molecule_1d`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WholeMolFitConfig {
    pub partition: WholeMolPartitionConfig,
    pub fit: QmFitConfig,
    pub continuation: ContinuationSchedule,
    pub nuisance_mask: NuisanceMaskConfig,
    pub apply_nuisance_mask: bool,
    /// Number of alternating Gauss-Seidel sweeps across all clusters per continuation stage.
    pub gauss_seidel_sweeps: usize,
    /// Minimum half-width padding (ppm) around each cluster's resonances for local window updates.
    pub cluster_window_pad_ppm: f64,
    /// Maximum per-spin drift allowed from `initial.shift_ppm` (prevents disconnected clusters from
    /// colliding onto unrelated peaks when `fit.shift_bounds_ppm` is `None`).
    pub max_shift_drift_ppm: Option<f64>,
    /// Fit an independent native FWHM (Hz) per cluster while area-normalizing lineshapes so one
    /// global VarPro scale preserves proton stoichiometry across clusters.
    #[serde(default)]
    pub fit_per_cluster_fwhm: bool,
}

impl Default for WholeMolFitConfig {
    fn default() -> Self {
        Self {
            partition: WholeMolPartitionConfig::default(),
            fit: QmFitConfig {
                max_iters: 35,
                try_sign_flips: true,
                assess_sign_identifiability: false,
                ..QmFitConfig::default()
            },
            continuation: ContinuationSchedule::default(),
            nuisance_mask: NuisanceMaskConfig::default(),
            apply_nuisance_mask: true,
            gauss_seidel_sweeps: 2,
            cluster_window_pad_ppm: 0.25,
            max_shift_drift_ppm: Some(0.35),
            fit_per_cluster_fwhm: false,
        }
    }
}

/// Output of whole-molecule 1D fitting ([`fit_whole_molecule_1d`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WholeMolFitReport {
    pub fitted_system: QmSpinSystem,
    pub partition: SpinNetworkPartition,
    /// Analytical weak-coupling second-order approximation error bounds across cut inter-cluster edges.
    pub partition_error_bound: PartitionErrorBound,
    pub lineshape: QmLineshapeConfig,
    /// Fitted native FWHM (Hz) per cluster in `partition.clusters` order.
    #[serde(default)]
    pub cluster_fwhm_hz: Vec<f64>,
    pub fitted_trace: Vec<f64>,
    pub residual_trace: Vec<f64>,
    pub nuisance_mask: NuisanceMaskResult,
    /// Every nuisance mask window and jointly fitted overlapping solvent term applied during fitting.
    pub applied_masks: Vec<NuisanceMaskWindow>,
    pub cluster_reports: Vec<ClusterFitReport>,
    pub global_r_squared: f64,
    pub global_masked_r_squared: f64,
    pub masked_rms_residual: f64,
    pub stage_masked_r_squared: Vec<f64>,
    pub total_iterations: usize,
    pub converged: bool,
}

fn compute_cluster_window(
    sys: &QmSpinSystem,
    cluster: &SpinCluster,
    eff_fwhm_hz: f64,
    min_pad_ppm: f64,
) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &si in &cluster.spin_indices {
        let s = sys.spins[si].shift_ppm;
        let mut j_sum = 0.0_f64;
        for &ki in cluster
            .intra_coupling_indices
            .iter()
            .chain(cluster.inter_coupling_indices.iter())
        {
            let c = &sys.couplings[ki];
            if c.spin_i == si || c.spin_j == si {
                j_sum += c.j_hz.abs();
            }
        }
        let span = (0.5 * j_sum + 6.0 * eff_fwhm_hz) / sys.field_mhz;
        lo = lo.min(s - span);
        hi = hi.max(s + span);
    }
    let pad = min_pad_ppm.max(12.0 * eff_fwhm_hz / sys.field_mhz);
    (lo - pad, hi + pad)
}

/// Fit an entire 15–30+ proton molecule's 1D NMR spectrum (`observed`) using weak-coupling spin
/// network partitioning, broadened-to-sharp continuation, symmetry-tied parameter optimization,
/// nuisance-singlet masking, and alternating Gauss-Seidel sweeps (`T30.9` + `T30.10`).
pub fn fit_whole_molecule_1d(
    ppm_grid: &[f64],
    observed: &[f64],
    initial: &QmSpinSystem,
    initial_lineshape: &QmLineshapeConfig,
    symmetry: Option<&SymmetryConstraintMap>,
    spin_to_mol_atom: Option<&[usize]>,
    config: &WholeMolFitConfig,
) -> Result<WholeMolFitReport, MultipletError> {
    initial_lineshape.validate()?;
    let (ppm_min, ppm_max, _) = validate_spectrum_grid(ppm_grid, observed, initial.field_mhz)?;
    validate_whole_mol_system(initial)?;

    let j_bound = config.fit.j_bound_hz.abs();
    if !j_bound.is_finite() || j_bound <= 0.0 {
        return Err(MultipletError::InvalidParameter(
            "j_bound_hz must be finite and > 0".to_string(),
        ));
    }

    let mut cur_sys = initial.clone();
    for c in &mut cur_sys.couplings {
        c.j_hz = c.j_hz.clamp(-j_bound, j_bound);
    }
    let orbits = build_symmetry_param_orbits(&cur_sys, symmetry, spin_to_mol_atom)?;
    synchronize_system_to_orbits(&mut cur_sys, &orbits);

    let partition = partition_spin_network(&cur_sys, &config.partition)?;
    let n_clusters = partition.clusters.len();
    let m = ppm_grid.len();
    let ppm_mid = 0.5 * (ppm_min + ppm_max);
    let half_span = 0.5 * (ppm_max - ppm_min);
    let inv_span = if half_span > 1e-12 {
        1.0 / half_span
    } else {
        1.0
    };

    // Build per-spin and per-coupling lookup to orbit indices.
    let mut spin_to_shift_orb: Vec<Option<usize>> = vec![None; cur_sys.spins.len()];
    for (oid, orb) in orbits.shift_orbits.iter().enumerate() {
        for &si in orb {
            spin_to_shift_orb[si] = Some(oid);
        }
    }
    let mut coupl_to_orb: Vec<usize> = vec![0; cur_sys.couplings.len()];
    for (oid, orb) in orbits.coupling_orbits.iter().enumerate() {
        for &ki in orb {
            coupl_to_orb[ki] = oid;
        }
    }

    // Shift bounds per orbit.
    let (global_smin, global_smax) = config
        .fit
        .shift_bounds_ppm
        .unwrap_or((ppm_min - 0.5, ppm_max + 0.5));
    let mut shift_bounds = Vec::with_capacity(orbits.shift_orbits.len());
    for orb in &orbits.shift_orbits {
        let mut lo = global_smin;
        let mut hi = global_smax;
        if let Some(drift) = config.max_shift_drift_ppm {
            let init_avg = orb
                .iter()
                .map(|&si| initial.spins[si].shift_ppm)
                .sum::<f64>()
                / (orb.len() as f64);
            lo = lo.max(init_avg - drift.abs());
            hi = hi.min(init_avg + drift.abs());
        }
        if lo >= hi {
            lo = global_smin;
            hi = global_smax;
        }
        shift_bounds.push((lo, hi));
    }

    // Nuisance-singlet mask: distant known solvents become zero-weight windows while known
    // solvents overlapping active multiplets are modeled via joint non-negative Lorentzian terms
    // so analyte points near e.g. `CDCl3` 7.26 keep full weight.
    let mut coupled_flag = vec![false; cur_sys.spins.len()];
    for c in &cur_sys.couplings {
        if c.j_hz.abs() >= config.partition.min_coupling_hz {
            coupled_flag[c.spin_i] = true;
            coupled_flag[c.spin_j] = true;
        }
    }
    let build_nuisance_mask =
        |sys: &QmSpinSystem, aligned: bool| -> Result<NuisanceMaskResult, MultipletError> {
            if !config.apply_nuisance_mask {
                return Ok(NuisanceMaskResult {
                    weights: vec![1.0; m],
                    windows: Vec::new(),
                    noise_sigma: 0.0,
                    baseline_estimate: 0.0,
                });
            }
            let active_shifts: Vec<f64> = sys
                .spins
                .iter()
                .filter(|s| s.active)
                .map(|s| s.shift_ppm)
                .collect();
            let mut nm = detect_nuisance_singlet_masks(
                ppm_grid,
                observed,
                &active_shifts,
                sys.field_mhz,
                &config.nuisance_mask,
            )?;
            // Before coarse alignment completes, do not mask isolated singlets near uncoupled
            // modeled singlet spins whose initial shifts may be perturbed by +-0.15 ppm.
            if !aligned {
                let uncoupled_shifts: Vec<f64> = sys
                    .spins
                    .iter()
                    .enumerate()
                    .filter(|&(i, s)| s.active && !coupled_flag[i])
                    .map(|(_, s)| s.shift_ppm)
                    .collect();
                if !uncoupled_shifts.is_empty() {
                    let guard = config.max_shift_drift_ppm.unwrap_or(0.20).min(0.22);
                    nm.windows.retain(|w| {
                        w.is_known_solvent
                            || uncoupled_shifts
                                .iter()
                                .all(|&us| (w.center_ppm - us).abs() > guard)
                    });
                    nm.weights.fill(1.0);
                    for (i, &ppm) in ppm_grid.iter().enumerate() {
                        if nm
                            .windows
                            .iter()
                            .any(|w| ppm >= w.min_ppm && ppm <= w.max_ppm)
                        {
                            nm.weights[i] = 0.0;
                        }
                    }
                }
            }
            Ok(nm)
        };

    let mut nuisance_mask = build_nuisance_mask(&cur_sys, false)?;
    if nuisance_mask.weights.iter().all(|&w| w <= 0.0) {
        return Err(MultipletError::EmptyOrInvalidSpectrum(
            "all spectral bins were masked by nuisance singlets".to_string(),
        ));
    }

    let area_norm = config.fit_per_cluster_fwhm;
    let mut cur_fwhm = initial_lineshape.fwhm_hz.clamp(0.05, 50.0);
    let mut cluster_fwhm = vec![cur_fwhm; n_clusters];
    let mut cur_gauss = initial_lineshape.gaussian_fraction.clamp(0.0, 1.0);
    let eff_ls_for = |nat_fwhm: f64, nat_gauss: f64, extra: f64, k_gauss: f64| -> (f64, f64) {
        if extra <= 1e-9 {
            (nat_fwhm, nat_gauss)
        } else {
            let ef = nat_fwhm + extra;
            let w_nat = nat_fwhm / ef.max(1e-9);
            (
                ef,
                (w_nat * nat_gauss + (1.0 - w_nat) * k_gauss).clamp(0.0, 1.0),
            )
        }
    };
    let mut cur_solv = if config.apply_nuisance_mask {
        collect_overlapping_solvent_terms(
            ppm_grid,
            observed,
            &cur_sys,
            &nuisance_mask,
            &config.nuisance_mask,
            cur_fwhm,
        )
    } else {
        Vec::new()
    };

    let mut y_clean = interpolate_masked_bins(ppm_grid, observed, &nuisance_mask.weights);
    let stages = config.continuation.normalized_stages();
    let mut stage_r2 = Vec::with_capacity(stages.len());
    let mut total_iters = 0usize;
    let mut last_converged = true;

    for (stage_idx, &extra_fwhm) in stages.iter().enumerate() {
        let is_native = extra_fwhm <= 1e-9;
        // Refresh nuisance mask & overlapping solvent list once spins have aligned under wide
        // continuation (>= 5 Hz) so separated solvents convert cleanly to ZeroWeightMask while
        // genuinely overlapping solvents remain FittedLorentzian.
        if stage_idx == 2 && config.apply_nuisance_mask {
            let refreshed = build_nuisance_mask(&cur_sys, true)?;
            if refreshed.weights.iter().any(|&w| w > 0.0) {
                nuisance_mask = refreshed;
                y_clean = interpolate_masked_bins(ppm_grid, observed, &nuisance_mask.weights);
                cur_solv = collect_overlapping_solvent_terms(
                    ppm_grid,
                    observed,
                    &cur_sys,
                    &nuisance_mask,
                    &config.nuisance_mask,
                    cur_fwhm,
                );
            }
        }
        let weights = &nuisance_mask.weights;
        let target = if is_native {
            observed.to_vec()
        } else {
            convolve_spectrum_with_fwhm(
                ppm_grid,
                &y_clean,
                cur_sys.field_mhz,
                extra_fwhm,
                config.continuation.kernel_gaussian_fraction,
            )?
        };

        let mut solv_cols = evaluate_solvent_bases(
            ppm_grid,
            &cur_solv,
            cur_sys.field_mhz,
            extra_fwhm,
            config.continuation.kernel_gaussian_fraction,
        );

        // Estimate physical area-conserving scale floor from masked target energy so Stage 1 VarPro
        // never collapses to zero when multiple clusters start far from their true peaks.
        let mut basis_clusters: Vec<Vec<f64>> = Vec::with_capacity(n_clusters);
        let mut b_total = vec![0.0_f64; m];
        for (cid, &c_fwhm) in cluster_fwhm.iter().enumerate().take(n_clusters) {
            let tr = simulate_cluster_transitions_with_system(
                &cur_sys,
                &partition,
                cid,
                &config.partition,
                1e-6,
            )?;
            let (ef_c, eg_c) = eff_ls_for(
                c_fwhm,
                cur_gauss,
                extra_fwhm,
                config.continuation.kernel_gaussian_fraction,
            );
            let bc = evaluate_unit_basis_on_grid_mode(
                ppm_grid,
                &tr,
                cur_sys.field_mhz,
                ef_c,
                eg_c,
                area_norm,
            );
            for (dst, &src) in b_total.iter_mut().zip(bc.iter()) {
                *dst += src;
            }
            basis_clusters.push(bc);
        }

        let area_scale_est = {
            let mut y_vals: Vec<f64> = target
                .iter()
                .zip(weights.iter())
                .filter_map(|(&y, &w)| (w > 0.0).then_some(y))
                .collect();
            y_vals.sort_by(|a, b| a.total_cmp(b));
            let y_base = y_vals[y_vals.len() / 5];
            let y_int: f64 = target
                .iter()
                .zip(weights.iter())
                .filter(|&(_, &w)| w > 0.0)
                .map(|(&y, _)| (y - y_base).max(0.0))
                .sum();
            let b_int: f64 = b_total
                .iter()
                .zip(weights.iter())
                .filter(|&(_, &w)| w > 0.0)
                .map(|(&b, _)| b)
                .sum();
            if b_int > 1e-12 {
                (y_int / b_int).max(1e-6)
            } else {
                1.0
            }
        };
        let scale_floor = if is_native {
            1e-9
        } else {
            0.20 * area_scale_est
        };

        let n_sweeps = config.gauss_seidel_sweeps.max(1);
        for sweep in 0..n_sweeps {
            // In Stage 1 Sweep 1, if initial global alignment is far off, decouple `B_other` across
            // distant clusters on each local cluster window so wrong initial guesses of other
            // clusters do not distort local VarPro alignment.
            let initial_global_pred = {
                let all_idx: Vec<usize> = (0..m).collect();
                let zero_other = vec![0.0_f64; m];
                let proj = project_weighted_varpro_active(
                    ppm_grid,
                    &target,
                    weights,
                    &all_idx,
                    &b_total,
                    &zero_other,
                    &solv_cols,
                    &VarProOutsideStats::zero(cur_solv.len()),
                    config.fit.fit_baseline,
                    ppm_mid,
                    half_span,
                    scale_floor,
                );
                ppm_grid
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| {
                        let mut p =
                            proj.scale * b_total[i] + proj.offset + proj.slope * (x - ppm_mid);
                        for (ks, sc) in solv_cols.iter().enumerate() {
                            p += proj.solv_amps.get(ks).copied().unwrap_or(0.0) * sc[i];
                        }
                        p
                    })
                    .collect::<Vec<f64>>()
            };
            let initial_r2_now = compute_masked_r_squared(&target, &initial_global_pred, weights).0;
            let isolate_local = stage_idx == 0 && sweep == 0 && initial_r2_now < 0.70;

            for cid in 0..n_clusters {
                let cluster = &partition.clusters[cid];
                let (w_lo, w_hi) = compute_cluster_window(
                    &cur_sys,
                    cluster,
                    cluster_fwhm[cid] + extra_fwhm,
                    config.cluster_window_pad_ppm,
                );
                let mut active_mask = vec![false; m];
                let mut active_indices = Vec::new();
                for (i, &ppm) in ppm_grid.iter().enumerate() {
                    if ppm >= w_lo && ppm <= w_hi {
                        active_mask[i] = true;
                        if weights[i] > 0.0 {
                            active_indices.push(i);
                        }
                    }
                }
                if active_indices.len() < 5 {
                    continue;
                }

                // Subtract current cluster `cid` from `b_total` to form `b_other`.
                let mut b_other = vec![0.0_f64; m];
                if !isolate_local {
                    for i in 0..m {
                        b_other[i] = b_total[i] - basis_clusters[cid][i];
                    }
                }
                let b_other_active: Vec<f64> = active_indices.iter().map(|&i| b_other[i]).collect();
                let outside = if isolate_local {
                    VarProOutsideStats::zero(cur_solv.len())
                } else {
                    VarProOutsideStats::from_outside_bins(
                        ppm_grid,
                        &target,
                        weights,
                        &b_other,
                        &solv_cols,
                        &active_mask,
                        ppm_mid,
                        inv_span,
                    )
                };

                // Collect unique tied shift orbits & coupling orbits belonging to this cluster.
                let mut shift_orbit_ids = Vec::new();
                if config.fit.fit_shifts {
                    for &si in &cluster.spin_indices {
                        if let Some(oid) = spin_to_shift_orb[si] {
                            if !shift_orbit_ids.contains(&oid) {
                                shift_orbit_ids.push(oid);
                            }
                        }
                    }
                }
                let mut coupl_orbit_ids = Vec::new();
                let allow_couplings = config.fit.fit_couplings && extra_fwhm < 4.0;
                if allow_couplings {
                    for &ki in cluster
                        .intra_coupling_indices
                        .iter()
                        .chain(cluster.inter_coupling_indices.iter())
                    {
                        let oid = coupl_to_orb[ki];
                        if !coupl_orbit_ids.contains(&oid) {
                            coupl_orbit_ids.push(oid);
                        }
                    }
                }

                let mut params: Vec<TiedParam> = Vec::new();
                for &oid in &shift_orbit_ids {
                    params.push(TiedParam::ShiftOrbit(oid));
                }
                for &oid in &coupl_orbit_ids {
                    params.push(TiedParam::CouplingOrbit(oid));
                }
                if config.fit_per_cluster_fwhm && config.fit.fit_fwhm && extra_fwhm < 4.0 {
                    params.push(TiedParam::Fwhm);
                }

                if params.is_empty() {
                    continue;
                }

                let max_it = if is_native {
                    config.fit.max_iters
                } else {
                    config.continuation.max_iters_per_stage
                };
                let provider = PartitionedClusterProvider {
                    partition: &partition,
                    cluster_id: cid,
                    part_config: &config.partition,
                };
                let ctx = TiedLmCtx {
                    ppm_grid,
                    target: &target,
                    weights,
                    active_indices: &active_indices,
                    b_other_active: &b_other_active,
                    outside: &outside,
                    solv_cols_cached: &solv_cols,
                    shift_orbits: &orbits.shift_orbits,
                    coupling_orbits: &orbits.coupling_orbits,
                    params: &params,
                    shift_bounds: &shift_bounds,
                    j_bound,
                    fit_baseline: config.fit.fit_baseline,
                    ppm_mid,
                    half_span,
                    extra_fwhm_hz: extra_fwhm,
                    kernel_gaussian_fraction: config.continuation.kernel_gaussian_fraction,
                    scale_floor,
                    area_normalize: area_norm,
                    provider: &provider,
                };

                let mut run = run_tied_lm(
                    &ctx,
                    &cur_sys,
                    cluster_fwhm[cid],
                    cur_gauss,
                    &cur_solv,
                    max_it,
                    config.fit.tol_cost,
                    config.fit.tol_step,
                )?;

                // If a multi-orbit cluster stalled or collapsed two orbits onto the same multiplet
                // while leaving a large positive unexplained residual peak inside its window,
                // relocate the most redundant orbit onto the unexplained peak and refit.
                if stage_idx <= 1 && shift_orbit_ids.len() >= 2 && shift_orbit_ids.len() <= 5 {
                    let (ef_chk, eg_chk) = ctx.effective_lineshape(cluster_fwhm[cid], cur_gauss);
                    let bc_chk = evaluate_unit_basis_subset_mode(
                        ppm_grid,
                        &active_indices,
                        &run.best.transitions,
                        cur_sys.field_mhz,
                        ef_chk,
                        eg_chk,
                        area_norm,
                    );
                    let mut loc_obs = Vec::with_capacity(active_indices.len());
                    let mut loc_pred = Vec::with_capacity(active_indices.len());
                    let mut loc_w = Vec::with_capacity(active_indices.len());
                    let mut max_pos_res = 0.0_f64;
                    let mut best_res_ppm = None;
                    let mut max_sig = 0.0_f64;
                    for (pos, &idx) in active_indices.iter().enumerate() {
                        let y = target[idx];
                        let mut p = run.best.scale * (bc_chk[pos] + b_other_active[pos])
                            + run.best.baseline_offset
                            + run.best.baseline_slope * (ppm_grid[idx] - ppm_mid);
                        for (ks, sc) in solv_cols.iter().enumerate() {
                            p += run.best.solv_amps.get(ks).copied().unwrap_or(0.0) * sc[idx];
                        }
                        loc_obs.push(y);
                        loc_pred.push(p);
                        loc_w.push(weights[idx]);
                        max_sig = max_sig.max(y - run.best.baseline_offset);
                        let r_pos = y - p;
                        if r_pos > max_pos_res {
                            max_pos_res = r_pos;
                            best_res_ppm = Some(ppm_grid[idx]);
                        }
                    }
                    let loc_r2 = compute_masked_r_squared(&loc_obs, &loc_pred, &loc_w).0;
                    if loc_r2 < 0.975 && max_pos_res > 0.25 * max_sig.max(1e-6) {
                        if let Some(pk_ppm) = best_res_ppm {
                            // Try relocating collapsed orbits ordered by proximity to `pk_ppm` in
                            // initial shift assignment so equal-cost fits never invert spin order.
                            let mut cand_oids = shift_orbit_ids.clone();
                            cand_oids.sort_by(|&oa, &ob| {
                                let ia = orbits.shift_orbits[oa]
                                    .iter()
                                    .map(|&si| initial.spins[si].shift_ppm)
                                    .sum::<f64>()
                                    / (orbits.shift_orbits[oa].len() as f64);
                                let ib = orbits.shift_orbits[ob]
                                    .iter()
                                    .map(|&si| initial.spins[si].shift_ppm)
                                    .sum::<f64>()
                                    / (orbits.shift_orbits[ob].len() as f64);
                                (ia - pk_ppm).abs().total_cmp(&(ib - pk_ppm).abs())
                            });
                            let base_cost = run.best.cost;
                            for &reloc_oid in &cand_oids {
                                let (lo, hi) = shift_bounds[reloc_oid];
                                if pk_ppm < lo || pk_ppm > hi {
                                    continue;
                                }
                                let mut cand_sys = run.best.system.clone();
                                for &si in &orbits.shift_orbits[reloc_oid] {
                                    cand_sys.spins[si].shift_ppm = pk_ppm;
                                }
                                if let Ok(reloc_run) = run_tied_lm(
                                    &ctx,
                                    &cand_sys,
                                    cluster_fwhm[cid],
                                    cur_gauss,
                                    &cur_solv,
                                    max_it,
                                    config.fit.tol_cost,
                                    config.fit.tol_step,
                                ) {
                                    if reloc_run.best.cost + 1e-4 * base_cost.max(1.0)
                                        < run.best.cost
                                        || (reloc_run.best.cost + 1e-12 < base_cost
                                            && run.best.cost == base_cost)
                                    {
                                        run = reloc_run;
                                    }
                                }
                            }
                        }
                    }
                }

                cur_sys = run.best.system;
                if config.fit_per_cluster_fwhm && config.fit.fit_fwhm && extra_fwhm < 4.0 {
                    cluster_fwhm[cid] = run.best.native_fwhm_hz;
                }
                total_iters += run.iterations;
                last_converged = run.converged;

                // Refresh this cluster's basis in `b_total` AND any peer clusters sharing modified orbits.
                let (new_ef, new_eg) = ctx.effective_lineshape(cluster_fwhm[cid], cur_gauss);
                let new_bc = evaluate_unit_basis_on_grid_mode(
                    ppm_grid,
                    &run.best.transitions,
                    cur_sys.field_mhz,
                    new_ef,
                    new_eg,
                    area_norm,
                );
                for i in 0..m {
                    b_total[i] = b_total[i] - basis_clusters[cid][i] + new_bc[i];
                }
                basis_clusters[cid] = new_bc;

                for (other_cid, other_basis) in
                    basis_clusters.iter_mut().enumerate().take(n_clusters)
                {
                    if other_cid == cid {
                        continue;
                    }
                    let other_c = &partition.clusters[other_cid];
                    let shares_shift = other_c.spin_indices.iter().any(|&si| {
                        spin_to_shift_orb[si].is_some_and(|oid| shift_orbit_ids.contains(&oid))
                    });
                    let shares_coupl = other_c
                        .intra_coupling_indices
                        .iter()
                        .chain(other_c.inter_coupling_indices.iter())
                        .any(|&ki| coupl_orbit_ids.contains(&coupl_to_orb[ki]));
                    if shares_shift || shares_coupl {
                        let otr = simulate_cluster_transitions_with_system(
                            &cur_sys,
                            &partition,
                            other_cid,
                            &config.partition,
                            1e-6,
                        )?;
                        let (oef, oeg) =
                            ctx.effective_lineshape(cluster_fwhm[other_cid], cur_gauss);
                        let obc = evaluate_unit_basis_on_grid_mode(
                            ppm_grid,
                            &otr,
                            cur_sys.field_mhz,
                            oef,
                            oeg,
                            area_norm,
                        );
                        for i in 0..m {
                            b_total[i] = b_total[i] - other_basis[i] + obc[i];
                        }
                        *other_basis = obc;
                    }
                }
            }

            // Global lineshape & overlapping solvent refinement at <= 1.5 Hz stage & native linewidth
            // with cached analyte transitions (zero extra eigensolves).
            let run_global_ls = if config.fit_per_cluster_fwhm {
                (is_native && config.fit.fit_gaussian_fraction) || !cur_solv.is_empty()
            } else {
                config.fit.fit_fwhm
                    || (is_native && config.fit.fit_gaussian_fraction)
                    || !cur_solv.is_empty()
            };
            if extra_fwhm < 4.0 && run_global_ls {
                let mut all_tr = Vec::new();
                for cid in 0..n_clusters {
                    all_tr.extend(simulate_cluster_transitions_with_system(
                        &cur_sys,
                        &partition,
                        cid,
                        &config.partition,
                        1e-6,
                    )?);
                }
                let all_tr = coalesce_transitions(all_tr, cur_sys.field_mhz);
                let all_idx: Vec<usize> = (0..m).collect();
                let zeros = vec![0.0_f64; m];
                let mut ls_params = Vec::new();
                if !config.fit_per_cluster_fwhm && config.fit.fit_fwhm {
                    ls_params.push(TiedParam::Fwhm);
                }
                if is_native && config.fit.fit_gaussian_fraction {
                    ls_params.push(TiedParam::GaussianFraction);
                }
                for ks in 0..cur_solv.len() {
                    ls_params.push(TiedParam::SolvShift(ks));
                    ls_params.push(TiedParam::SolvFwhm(ks));
                }
                struct CachedAllProvider<'b> {
                    tr: &'b [QmTransition],
                }
                impl<'b> TransitionProvider for CachedAllProvider<'b> {
                    fn simulate(
                        &self,
                        _system: &QmSpinSystem,
                        _min_rel_intensity: f64,
                    ) -> Result<Vec<QmTransition>, MultipletError> {
                        Ok(self.tr.to_vec())
                    }
                }
                let cached_prov = CachedAllProvider { tr: &all_tr };
                let ls_outside = VarProOutsideStats::zero(cur_solv.len());
                let ls_run = {
                    let ls_ctx = TiedLmCtx {
                        ppm_grid,
                        target: &target,
                        weights,
                        active_indices: &all_idx,
                        b_other_active: &zeros,
                        outside: &ls_outside,
                        solv_cols_cached: &solv_cols,
                        shift_orbits: &orbits.shift_orbits,
                        coupling_orbits: &orbits.coupling_orbits,
                        params: &ls_params,
                        shift_bounds: &shift_bounds,
                        j_bound,
                        fit_baseline: config.fit.fit_baseline,
                        ppm_mid,
                        half_span,
                        extra_fwhm_hz: extra_fwhm,
                        kernel_gaussian_fraction: config.continuation.kernel_gaussian_fraction,
                        scale_floor: if is_native { 1e-9 } else { scale_floor },
                        area_normalize: area_norm,
                        provider: &cached_prov,
                    };
                    run_tied_lm(
                        &ls_ctx,
                        &cur_sys,
                        cur_fwhm,
                        cur_gauss,
                        &cur_solv,
                        12,
                        config.fit.tol_cost,
                        config.fit.tol_step,
                    )?
                };
                if !config.fit_per_cluster_fwhm {
                    cur_fwhm = ls_run.best.native_fwhm_hz;
                    cluster_fwhm.fill(cur_fwhm);
                }
                cur_gauss = ls_run.best.gaussian_fraction;
                cur_solv = ls_run.best.solv_terms;
                solv_cols = evaluate_solvent_bases(
                    ppm_grid,
                    &cur_solv,
                    cur_sys.field_mhz,
                    extra_fwhm,
                    config.continuation.kernel_gaussian_fraction,
                );
                total_iters += ls_run.iterations;
                // Refresh per-cluster bases at updated lineshape.
                b_total.fill(0.0);
                for (cid, bslot) in basis_clusters.iter_mut().enumerate() {
                    let tr = simulate_cluster_transitions_with_system(
                        &cur_sys,
                        &partition,
                        cid,
                        &config.partition,
                        1e-6,
                    )?;
                    let (new_ef, new_eg) = eff_ls_for(
                        cluster_fwhm[cid],
                        cur_gauss,
                        extra_fwhm,
                        config.continuation.kernel_gaussian_fraction,
                    );
                    let bc = evaluate_unit_basis_on_grid_mode(
                        ppm_grid,
                        &tr,
                        cur_sys.field_mhz,
                        new_ef,
                        new_eg,
                        area_norm,
                    );
                    for (dst, &src) in b_total.iter_mut().zip(bc.iter()) {
                        *dst += src;
                    }
                    *bslot = bc;
                }
            }
        }

        // Recompute full stage R^2 after Gauss-Seidel sweeps.
        let mut stage_b = vec![0.0_f64; m];
        for (cid, &c_fwhm) in cluster_fwhm.iter().enumerate().take(n_clusters) {
            let tr = simulate_cluster_transitions_with_system(
                &cur_sys,
                &partition,
                cid,
                &config.partition,
                1e-6,
            )?;
            let (eff_f, eff_g) = eff_ls_for(
                c_fwhm,
                cur_gauss,
                extra_fwhm,
                config.continuation.kernel_gaussian_fraction,
            );
            let bc = evaluate_unit_basis_on_grid_mode(
                ppm_grid,
                &tr,
                cur_sys.field_mhz,
                eff_f,
                eff_g,
                area_norm,
            );
            for (dst, &src) in stage_b.iter_mut().zip(bc.iter()) {
                *dst += src;
            }
        }
        let all_idx: Vec<usize> = (0..m).collect();
        let zeros = vec![0.0_f64; m];
        let st_proj = project_weighted_varpro_active(
            ppm_grid,
            &target,
            weights,
            &all_idx,
            &stage_b,
            &zeros,
            &solv_cols,
            &VarProOutsideStats::zero(cur_solv.len()),
            config.fit.fit_baseline,
            ppm_mid,
            half_span,
            scale_floor,
        );
        let pred: Vec<f64> = ppm_grid
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let mut p =
                    st_proj.scale * stage_b[i] + st_proj.offset + st_proj.slope * (x - ppm_mid);
                for (ks, sc) in solv_cols.iter().enumerate() {
                    p += st_proj.solv_amps.get(ks).copied().unwrap_or(0.0) * sc[i];
                }
                p
            })
            .collect();
        stage_r2.push(compute_masked_r_squared(&target, &pred, weights).0);
    }

    // Final global evaluation and per-cluster diagnostic reports.
    let weights = &nuisance_mask.weights;
    let mut final_partition = partition;
    final_partition.system = cur_sys.clone();
    let mut total_basis = vec![0.0_f64; m];
    for (cid, &c_fwhm) in cluster_fwhm.iter().enumerate().take(n_clusters) {
        let tr = simulate_cluster_transitions_with_system(
            &cur_sys,
            &final_partition,
            cid,
            &config.partition,
            1e-6,
        )?;
        let bc = evaluate_unit_basis_on_grid_mode(
            ppm_grid,
            &tr,
            cur_sys.field_mhz,
            c_fwhm,
            cur_gauss,
            area_norm,
        );
        for (dst, &src) in total_basis.iter_mut().zip(bc.iter()) {
            *dst += src;
        }
    }
    let final_solv_cols = evaluate_solvent_bases(
        ppm_grid,
        &cur_solv,
        cur_sys.field_mhz,
        0.0,
        config.continuation.kernel_gaussian_fraction,
    );
    let all_idx: Vec<usize> = (0..m).collect();
    let zeros = vec![0.0_f64; m];
    let final_proj = project_weighted_varpro_active(
        ppm_grid,
        observed,
        weights,
        &all_idx,
        &total_basis,
        &zeros,
        &final_solv_cols,
        &VarProOutsideStats::zero(cur_solv.len()),
        config.fit.fit_baseline,
        ppm_mid,
        half_span,
        1e-9,
    );

    let final_fwhm = if config.fit_per_cluster_fwhm {
        let mut num = 0.0_f64;
        let mut den = 0usize;
        for (cid, cluster) in final_partition.clusters.iter().enumerate() {
            let w = cluster.spin_indices.len();
            num += cluster_fwhm[cid] * (w as f64);
            den += w;
        }
        if den > 0 {
            num / (den as f64)
        } else {
            cur_fwhm
        }
    } else {
        cur_fwhm
    };
    let final_ls = QmLineshapeConfig {
        fwhm_hz: final_fwhm,
        gaussian_fraction: cur_gauss,
        scale: final_proj.scale,
        baseline_offset: final_proj.offset,
        baseline_slope: final_proj.slope,
    };
    let fitted_trace: Vec<f64> = ppm_grid
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let mut p = final_ls.scale * total_basis[i]
                + final_ls.baseline_offset
                + final_ls.baseline_slope * (x - ppm_mid);
            for (ks, sc) in final_solv_cols.iter().enumerate() {
                p += final_proj.solv_amps.get(ks).copied().unwrap_or(0.0) * sc[i];
            }
            p
        })
        .collect();
    let residual_trace: Vec<f64> = fitted_trace
        .iter()
        .zip(observed.iter())
        .map(|(&p, &y)| p - y)
        .collect();
    let (global_masked_r2, masked_rms) = compute_masked_r_squared(observed, &fitted_trace, weights);
    let (global_r2, _) = compute_masked_r_squared(observed, &fitted_trace, &vec![1.0; m]);
    let y_range = {
        let ymin = observed.iter().copied().fold(f64::INFINITY, f64::min);
        let ymax = observed.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (ymax - ymin).max(1e-12)
    };
    let applied_masks = build_applied_masks_summary(
        &nuisance_mask,
        &cur_solv,
        &final_proj.solv_amps,
        cur_sys.field_mhz,
        y_range,
    );

    let mut cluster_reports = Vec::with_capacity(n_clusters);
    for (cid, cluster) in final_partition.clusters.iter().enumerate() {
        let win = compute_cluster_window(
            &cur_sys,
            cluster,
            cluster_fwhm[cid],
            config.cluster_window_pad_ppm,
        );
        let mut w_obs = Vec::new();
        let mut w_fit = Vec::new();
        let mut w_mask = Vec::new();
        let mut w_ones = Vec::new();
        for (i, &ppm) in ppm_grid.iter().enumerate() {
            if ppm >= win.0 && ppm <= win.1 {
                w_obs.push(observed[i]);
                w_fit.push(fitted_trace[i]);
                w_mask.push(weights[i]);
                w_ones.push(1.0);
            }
        }
        let active_bins = w_mask.iter().filter(|&&w| w > 0.0).count();
        let (loc_masked_r2, loc_rms) = compute_masked_r_squared(&w_obs, &w_fit, &w_mask);
        let (loc_r2, _) = compute_masked_r_squared(&w_obs, &w_fit, &w_ones);
        let labels = cluster
            .spin_indices
            .iter()
            .map(|&si| cur_sys.spins[si].label.clone())
            .collect();
        let peak_height_scale = if area_norm {
            let f = cluster_fwhm[cid].max(1e-6);
            final_proj.scale
                * ((1.0 - cur_gauss) / (PI * 0.5 * f)
                    + cur_gauss * (4.0 * std::f64::consts::LN_2 / PI).sqrt() / f)
        } else {
            final_proj.scale
        };
        cluster_reports.push(ClusterFitReport {
            cluster_id: cid,
            spin_indices: cluster.spin_indices.clone(),
            spin_labels: labels,
            window_ppm: win,
            local_r_squared: loc_r2,
            local_masked_r_squared: loc_masked_r2,
            local_rms_residual: loc_rms,
            active_bins,
            iterations: total_iters,
            fwhm_hz: cluster_fwhm[cid],
            peak_height_scale,
        });
    }

    let partition_error_bound = estimate_partition_error_bound(&final_partition);

    Ok(WholeMolFitReport {
        fitted_system: cur_sys,
        partition: final_partition,
        partition_error_bound,
        lineshape: final_ls,
        cluster_fwhm_hz: cluster_fwhm,
        fitted_trace,
        residual_trace,
        nuisance_mask,
        applied_masks,
        cluster_reports,
        global_r_squared: global_r2,
        global_masked_r_squared: global_masked_r2,
        masked_rms_residual: masked_rms,
        stage_masked_r_squared: stage_r2,
        total_iterations: total_iters,
        converged: last_converged,
    })
}
