//! Ligand titration 2D `HSQC` fast-exchange peak trajectory tracking (`O(N^3)` Hungarian /
//! Kuhn–Munkres smooth assignment), combined amide chemical shift perturbation (`CSP`),
//! Williamson (2013) iterative `2-sigma` binding-site threshold detection, dilution-aware `[P]_t`
//! correction, and per-residue + global exact quadratic `1:1` tight-binding `K_d` isotherm
//! fitting with Monte Carlo confidence intervals and TSV/JSON export (`T13.6`).
//!
//! Provenance: Clean-room original implementation grounded in peer-reviewed spectroscopy and
//! combinatorial optimization literature:
//! - Williamson, M. P. (*Prog. Nucl. Magn. Reson. Spectrosc.* 2013, 73, 1–16 — measuring ligand
//!   binding affinities and mapping protein interfaces from chemical shift perturbations,
//!   `alpha_N = 0.14` / `0.20` for `Gly`, iterative `2-sigma` threshold trimming, and exact
//!   quadratic tight-binding `K_d` isotherm).
//! - Fielding, L. (*Prog. Nucl. Magn. Reson. Spectrosc.* 2007, 51, 219–242 — NMR determination of
//!   protein–ligand dissociation constants and stoichiometry/dilution effects).
//! - Kuhn, H. W. (*Naval Res. Logist. Quart.* 1955, 2, 83–97) & Munkres, J. (*J. Soc. Indust.
//!   Appl. Math.* 1957, 5, 32–38 — polynomial minimum-cost bipartite matching).
//! - Goddard, T. D. & Kneller, D. G. (*SPARKY 3 Manual*, UCSF — Sparky `.list` assignment table
//!   conventions).
//! - Waudby, C. A., Ramos, A., Cabrita, L. D. & Christodoulou, J. (*Sci. Rep.* 2016, 6, 24826 —
//!   2D NMR lineshape/intensity analysis across fast, intermediate, and slow chemical exchange).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::rng::Rng;
use crate::spectrum::{estimate_2d_noise_mad, AxisPpm, Spectrum2D};

/// Selectable `15N`-to-`1H` chemical shift weighting factor `alpha_N` for combined amide CSPs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum CspAlphaMode {
    /// Williamson (2013): `0.20` for Glycine and `0.14` for all other residues.
    #[default]
    Williamson,
    /// Uniform `alpha_N` scaling factor applied across all residues (e.g. `0.10`, `0.15`, `0.20`).
    UniformAlphaN(f64),
}

impl CspAlphaMode {
    /// Return the `15N` scaling factor `alpha_N` for residue `res_name`.
    #[inline]
    pub fn alpha_for_residue(self, res_name: &str) -> f64 {
        match self {
            Self::Williamson => amide_alpha_n(res_name),
            Self::UniformAlphaN(alpha) => alpha.abs(),
        }
    }
}

/// Combined amide chemical shift perturbation `Delta_delta_comb = sqrt(dH^2 + (alpha_N * dN)^2)` (`ppm`)
/// using the selected [`CspAlphaMode`].
#[inline]
pub fn combined_amide_csp_with_mode(
    dh_ppm: f64,
    dn_ppm: f64,
    res_name: &str,
    mode: CspAlphaMode,
) -> f64 {
    let alpha = mode.alpha_for_residue(res_name);
    dh_ppm.hypot(alpha * dn_ppm)
}

/// Canonical `15N`-to-`1H` chemical shift scaling factor `alpha_N` per Williamson (*Prog. Nucl.
/// Magn. Reson. Spectrosc.* 2013): `0.20` for Glycine and `0.14` for all other residues.
#[inline]
pub fn amide_alpha_n(res_name: &str) -> f64 {
    let r = res_name.trim();
    if r.eq_ignore_ascii_case("GLY") || r.eq_ignore_ascii_case("G") {
        0.20
    } else {
        0.14
    }
}

/// Combined amide chemical shift perturbation `Delta_delta_comb = sqrt(dH^2 + (alpha_N * dN)^2)` (`ppm`).
#[inline]
pub fn combined_amide_csp_ppm(dh_ppm: f64, dn_ppm: f64, res_name: &str) -> f64 {
    let alpha = amide_alpha_n(res_name);
    dh_ppm.hypot(alpha * dn_ppm)
}

/// Canonical `13C`-to-`1H` methyl `HMQC` chemical shift scaling factor `alpha_C = 0.30` per
/// Williamson (*Prog. Nucl. Magn. Reson. Spectrosc.* 2013) and Tugarinov & Kay.
#[inline]
pub fn methyl_alpha_c(_res_name: &str) -> f64 {
    0.30
}

/// Combined `1H-13C` methyl `HMQC` chemical shift perturbation `sqrt(dH^2 + (0.30 * dC)^2)` (`ppm`).
#[inline]
pub fn combined_methyl_csp_ppm(dh_ppm: f64, dc_ppm: f64) -> f64 {
    dh_ppm.hypot(0.30 * dc_ppm)
}

/// Exact dilution-corrected `[P]_t` (`uM`) and `[L]_t` (`uM`) when adding `v_added_ul` of ligand
/// stock (`ligand_stock_um`) into an initial apo sample volume `v0_ul` (`initial_protein_um`).
#[inline]
pub fn diluted_conc_from_stock_addition(
    initial_protein_um: f64,
    v0_ul: f64,
    ligand_stock_um: f64,
    v_added_ul: f64,
) -> Result<(f64, f64), String> {
    if !v0_ul.is_finite() || v0_ul <= 0.0 || !v_added_ul.is_finite() || v_added_ul < 0.0 {
        return Err("invalid titration sample/addition volume".to_string());
    }
    if !initial_protein_um.is_finite()
        || initial_protein_um < 0.0
        || !ligand_stock_um.is_finite()
        || ligand_stock_um < 0.0
    {
        return Err("invalid protein or ligand stock concentration".to_string());
    }
    let v_tot = v0_ul + v_added_ul;
    let p_t = initial_protein_um * (v0_ul / v_tot);
    let l_t = ligand_stock_um * (v_added_ul / v_tot);
    Ok((p_t, l_t))
}

/// Dilution-corrected `[P]_t` (`uM`) as a function of target final `[L]_t` (`uM`) added from a
/// concentrated stock of `ligand_stock_um`: `[P]_t = [P]_0 * (1 - [L]_t / [L]_stock)`.
#[inline]
pub fn diluted_protein_conc_for_target_ligand(
    initial_protein_um: f64,
    ligand_stock_um: f64,
    target_ligand_um: f64,
) -> Result<f64, String> {
    if !ligand_stock_um.is_finite() || ligand_stock_um <= 0.0 {
        return Err("ligand_stock_um must be > 0".to_string());
    }
    if target_ligand_um < 0.0 || target_ligand_um >= ligand_stock_um {
        return Err(format!(
            "target_ligand_um ({target_ligand_um}) must satisfy 0 <= [L]_t < ligand_stock_um ({ligand_stock_um})"
        ));
    }
    Ok(initial_protein_um * (1.0 - target_ligand_um / ligand_stock_um))
}

/// Assigned apo `2D 1H-15N HSQC` cross-peak (`[L]_t = 0`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AssignedAmidePeak {
    /// `0`-based sequence index (`mol3d_overlay::QuantitativeTrackData` key).
    pub seq_index: usize,
    /// `1`-based or author sequence number (`seq_id`).
    pub seq_id: i32,
    pub res_name: String,
    pub h_ppm: f64,
    pub n_ppm: f64,
}

/// Unassigned `2D 1H-15N HSQC` peak coordinates at a titration point.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnassignedHsqcPeak {
    pub h_ppm: f64,
    pub n_ppm: f64,
}

/// One ligand titration spectrum step with unassigned `2D HSQC` cross-peaks.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnassignedTitrationStep {
    pub label: String,
    /// Total protein concentration `[P]_t` (`uM`) at this step (after any stock dilution).
    pub protein_conc_um: f64,
    /// Total ligand concentration `[L]_t` (`uM`) at this step.
    pub ligand_conc_um: f64,
    pub peaks: Vec<UnassignedHsqcPeak>,
}

/// Configuration for Hungarian smooth trajectory tracking and `K_d` fitting.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CspAnalysisConfig {
    /// Maximum allowed single-step combined shift jump (`ppm`) before treating a peak as broadened/missing.
    pub max_step_csp_ppm: f64,
    /// Weight penalizing perpendicular deviation from a linear fast-exchange shift vector.
    pub collinearity_penalty: f64,
    /// Uniform `1-sigma` combined `CSP` measurement uncertainty (`ppm`, e.g. `0.004`).
    pub csp_sigma_ppm: f64,
    /// Number of parametric Monte Carlo replicates for `95%` confidence intervals (`K_d` & `ddelta_max`).
    pub n_mc: usize,
    /// Deterministic PRNG seed for Monte Carlo confidence intervals.
    pub mc_seed: u64,
}

impl Default for CspAnalysisConfig {
    fn default() -> Self {
        Self {
            max_step_csp_ppm: 0.45,
            collinearity_penalty: 0.35,
            csp_sigma_ppm: 0.004,
            n_mc: 400,
            mc_seed: 20261306,
        }
    }
}

/// Tracked titration point for a single residue.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResidueTitrationPoint {
    pub protein_conc_um: f64,
    pub ligand_conc_um: f64,
    /// Observed `(h_ppm, n_ppm)` if peak was matched (`None` if exchange-broadened / missing).
    pub matched_peak: Option<(f64, f64)>,
    /// Combined shift perturbation `Delta_delta_comb` (`ppm`) relative to apo (`None` if unmatched).
    pub csp_ppm: Option<f64>,
}

/// Tracked titration trajectory across all `[L]_t` points for one residue.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResidueCspTrajectory {
    pub seq_index: usize,
    pub seq_id: i32,
    pub res_name: String,
    pub apo_h_ppm: f64,
    pub apo_n_ppm: f64,
    pub points: Vec<ResidueTitrationPoint>,
    /// Maximum observed `Delta_delta_comb` (`ppm`) across the titration.
    pub max_observed_csp_ppm: f64,
}

/// Williamson (2013) iterative `2-sigma`-trimmed binding-site detection summary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrimmedCspThresholds {
    pub baseline_mean_ppm: f64,
    pub baseline_sd_ppm: f64,
    pub threshold_1sigma_ppm: f64,
    pub threshold_2sigma_ppm: f64,
    pub iterations: usize,
    pub significant_seq_ids: Vec<i32>,
}

/// Single-residue `1:1` isotherm fit result (exact quadratic tight-binding + naive MM comparison).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResidueKdFit {
    pub seq_index: usize,
    pub seq_id: i32,
    pub res_name: String,
    pub max_observed_csp_ppm: f64,
    pub significant_binding_site: bool,
    pub kd_um: f64,
    pub kd_sd_um: f64,
    pub kd_ci95_low_um: f64,
    pub kd_ci95_high_um: f64,
    pub ddelta_max_ppm: f64,
    pub ddelta_max_sd_ppm: f64,
    /// Naive Michaelis–Menten (`[L]_free ≈ [L]_t`) apparent `K_d` (`uM`) for comparison.
    pub naive_mm_kd_um: f64,
    pub chi2: f64,
    pub n_points: usize,
}

/// Complete global + per-residue ligand titration `CSP` & tight-binding `K_d` analysis report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CspGlobalFitResult {
    /// Global exact quadratic `1:1` tight-binding dissociation constant `K_d` (`uM`).
    pub global_kd_um: f64,
    pub global_kd_sd_um: f64,
    pub global_kd_ci95_low_um: f64,
    pub global_kd_ci95_high_um: f64,
    /// Global naive Michaelis–Menten (`[L]_free ≈ [L]_t`) `K_d` (`uM`), exposing depletion bias
    /// when `K_d <= [P]_t`.
    pub global_naive_mm_kd_um: f64,
    pub global_chi2: f64,
    pub global_reduced_chi2: f64,
    pub global_dof: usize,
    pub thresholds: TrimmedCspThresholds,
    pub trajectories: Vec<ResidueCspTrajectory>,
    /// Per-residue `ddelta_max` at the global `K_d` (`seq_id -> ddelta_max_ppm`) plus individual fits.
    pub residue_fits: Vec<ResidueKdFit>,
    pub global_ddelta_max_by_seq_id: Vec<(i32, f64, f64)>,
}

// ============================================================================
// 1. Exact O(N^3) Kuhn–Munkres / Hungarian Minimum-Cost Smooth Peak Tracker
// ============================================================================

/// Solve the minimum-cost rectangular assignment problem (`n_rows <= n_cols`) in exact
/// `O(n_rows^2 * n_cols)` time using potentials `(u, v)` and shortest augmenting paths
/// (Kuhn 1955; Munkres 1957; Jonker & Volgenant 1987).
///
/// Returns `row_to_col` of length `n_rows` (`0`-based column indices) and total minimum cost.
pub fn hungarian_min_cost_assignment(cost: &[Vec<f64>]) -> Result<(Vec<usize>, f64), String> {
    let n = cost.len();
    if n == 0 {
        return Ok((Vec::new(), 0.0));
    }
    let m = cost[0].len();
    if m < n {
        return Err(format!(
            "hungarian_min_cost_assignment requires n_cols ({m}) >= n_rows ({n})"
        ));
    }
    for (r, row) in cost.iter().enumerate() {
        if row.len() != m {
            return Err(format!("row {r} length {} != {m}", row.len()));
        }
        if row.iter().any(|v| !v.is_finite()) {
            return Err(format!("non-finite cost in row {r}"));
        }
    }

    // 1-indexed arrays `u[0..=n]`, `v[0..=m]`, `p[0..=m]` (col -> matched row), `way[0..=m]`
    let mut u = vec![0.0f64; n + 1];
    let mut v = vec![0.0f64; m + 1];
    let mut p = vec![0usize; m + 1];
    let mut way = vec![0usize; m + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![f64::INFINITY; m + 1];
        let mut used = vec![false; m + 1];

        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;

            for j in 1..=m {
                if !used[j] {
                    let cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }

            for j in 0..=m {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }

            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }

        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut row_to_col = vec![0usize; n];
    let mut total_cost = 0.0;
    for j in 1..=m {
        if p[j] > 0 {
            let r = p[j] - 1;
            row_to_col[r] = j - 1;
            total_cost += cost[r][j - 1];
        }
    }
    Ok((row_to_col, total_cost))
}

/// Track fast-exchange `2D 1H-15N HSQC` peaks across ligand titration steps sorted by `[L]_t`,
/// combining directional linear-trajectory extrapolation with exact Hungarian global minimum-cost matching.
pub fn track_titration_trajectories(
    apo_peaks: &[AssignedAmidePeak],
    steps: &[UnassignedTitrationStep],
    config: &CspAnalysisConfig,
) -> Result<Vec<ResidueCspTrajectory>, String> {
    track_titration_trajectories_with_alpha(apo_peaks, steps, config, amide_alpha_n)
}

/// Track fast-exchange `2D 1H-15N HSQC` peaks across ligand titration steps using an explicit [`CspAlphaMode`].
pub fn track_titration_trajectories_with_alpha_mode(
    apo_peaks: &[AssignedAmidePeak],
    steps: &[UnassignedTitrationStep],
    config: &CspAnalysisConfig,
    alpha_mode: CspAlphaMode,
) -> Result<Vec<ResidueCspTrajectory>, String> {
    track_titration_trajectories_with_alpha(apo_peaks, steps, config, |res| {
        alpha_mode.alpha_for_residue(res)
    })
}

/// Track fast-exchange `2D 1H-13C HMQC` methyl peaks across ligand titration steps sorted by
/// `[L]_t` (`alpha_C = 0.30` heteronuclear shift scaling), returning smooth [`ResidueCspTrajectory`]
/// isotherms directly compatible with [`fit_csp_global_kd`].
pub fn track_methyl_hmqc_trajectories(
    apo_peaks: &[AssignedAmidePeak],
    steps: &[UnassignedTitrationStep],
    config: &CspAnalysisConfig,
) -> Result<Vec<ResidueCspTrajectory>, String> {
    track_titration_trajectories_with_alpha(apo_peaks, steps, config, methyl_alpha_c)
}

fn track_titration_trajectories_with_alpha<FAlpha>(
    apo_peaks: &[AssignedAmidePeak],
    steps: &[UnassignedTitrationStep],
    config: &CspAnalysisConfig,
    alpha_fn: FAlpha,
) -> Result<Vec<ResidueCspTrajectory>, String>
where
    FAlpha: Fn(&str) -> f64,
{
    if apo_peaks.is_empty() {
        return Err(
            "track_titration_trajectories requires at least one assigned apo peak".to_string(),
        );
    }

    let mut sorted_steps: Vec<&UnassignedTitrationStep> = steps.iter().collect();
    sorted_steps.sort_by(|a, b| a.ligand_conc_um.total_cmp(&b.ligand_conc_um));

    let n_res = apo_peaks.len();
    let mut trajectories: Vec<ResidueCspTrajectory> = apo_peaks
        .iter()
        .map(|ap| ResidueCspTrajectory {
            seq_index: ap.seq_index,
            seq_id: ap.seq_id,
            res_name: ap.res_name.clone(),
            apo_h_ppm: ap.h_ppm,
            apo_n_ppm: ap.n_ppm,
            points: vec![ResidueTitrationPoint {
                protein_conc_um: sorted_steps
                    .first()
                    .map(|s| s.protein_conc_um)
                    .unwrap_or(100.0),
                ligand_conc_um: 0.0,
                matched_peak: Some((ap.h_ppm, ap.n_ppm)),
                csp_ppm: Some(0.0),
            }],
            max_observed_csp_ppm: 0.0,
        })
        .collect();

    // Maintain last matched `(h, n, l_conc)` and previous `(h, n, l_conc)` for smooth linear prediction
    let mut last_pos: Vec<(f64, f64, f64)> = apo_peaks
        .iter()
        .map(|ap| (ap.h_ppm, ap.n_ppm, 0.0))
        .collect();
    let mut prev_pos: Vec<Option<(f64, f64, f64)>> = vec![None; n_res];

    let max_gate_cost = config.max_step_csp_ppm.max(0.05).powi(2);

    for step in sorted_steps {
        if !step.ligand_conc_um.is_finite() || step.ligand_conc_um < 0.0 {
            return Err(format!(
                "titration step '{}' has invalid negative or non-finite ligand_conc_um ({})",
                step.label, step.ligand_conc_um
            ));
        }
        // If caller explicitly passed an apo `[L]_t == 0` spectrum in `steps`, merge its
        // `[P]_t` into the initial apo point instead of double-counting `[L]_t = 0`.
        if step.ligand_conc_um <= 1e-12 {
            if step.protein_conc_um.is_finite() && step.protein_conc_um > 0.0 {
                for traj in &mut trajectories {
                    traj.points[0].protein_conc_um = step.protein_conc_um;
                }
            }
            continue;
        }

        let n_peaks = step.peaks.len();
        // Columns `0..n_peaks` = observed HSQC/HMQC peaks; columns `n_peaks .. n_peaks + n_res` = slack unmatched slots
        let n_cols = n_peaks + n_res;
        let mut cost = vec![vec![max_gate_cost * 4.0; n_cols]; n_res];

        for r in 0..n_res {
            let alpha = alpha_fn(&apo_peaks[r].res_name);
            let (lh, ln, ll) = last_pos[r];

            // Extrapolate expected position along fast-exchange chord with damped saturation cap
            let (pred_h, pred_n) = if let Some((ph, pn, pl)) = prev_pos[r] {
                let dl_prev = (ll - pl).max(1e-6);
                let dl_cur = (step.ligand_conc_um - ll).max(0.0);
                // Bound saturation damping: chord slope decays as [L]_t grows, cap gain <= 0.85
                let gain = (dl_cur / dl_prev).clamp(0.0, 0.85);
                (lh + gain * (lh - ph), ln + gain * (ln - pn))
            } else {
                (lh, ln)
            };

            // Established chord unit vector from apo in `(dH, alpha * dX)` space
            let chord_x = lh - apo_peaks[r].h_ppm;
            let chord_y = alpha * (ln - apo_peaks[r].n_ppm);
            let chord_len = chord_x.hypot(chord_y);

            for (c, pk) in step.peaks.iter().enumerate() {
                let dx_pred = pk.h_ppm - pred_h;
                let dy_pred = alpha * (pk.n_ppm - pred_n);
                let mut c_val = dx_pred * dx_pred + dy_pred * dy_pred;

                // Also penalize backward motion or perpendicular kink when chord is already established
                if chord_len > 0.015 {
                    let ux = chord_x / chord_len;
                    let uy = chord_y / chord_len;
                    let tot_x = pk.h_ppm - apo_peaks[r].h_ppm;
                    let tot_y = alpha * (pk.n_ppm - apo_peaks[r].n_ppm);
                    let perp = tot_x * uy - tot_y * ux;
                    let step_along = (pk.h_ppm - lh) * ux + alpha * (pk.n_ppm - ln) * uy;
                    c_val += config.collinearity_penalty * perp * perp;
                    if step_along < -0.01 {
                        c_val += 2.0 * step_along * step_along;
                    }
                }
                cost[r][c] = c_val;
            }

            // Dedicated slack column for residue `r`
            cost[r][n_peaks + r] = max_gate_cost;
        }

        let (assignment, _) = hungarian_min_cost_assignment(&cost)?;
        for (r, &col) in assignment.iter().enumerate() {
            if col < n_peaks && cost[r][col] <= max_gate_cost {
                let pk = step.peaks[col];
                let alpha = alpha_fn(&apo_peaks[r].res_name);
                let csp =
                    (pk.h_ppm - apo_peaks[r].h_ppm).hypot(alpha * (pk.n_ppm - apo_peaks[r].n_ppm));
                prev_pos[r] = Some(last_pos[r]);
                last_pos[r] = (pk.h_ppm, pk.n_ppm, step.ligand_conc_um);
                trajectories[r].max_observed_csp_ppm =
                    trajectories[r].max_observed_csp_ppm.max(csp);
                trajectories[r].points.push(ResidueTitrationPoint {
                    protein_conc_um: step.protein_conc_um,
                    ligand_conc_um: step.ligand_conc_um,
                    matched_peak: Some((pk.h_ppm, pk.n_ppm)),
                    csp_ppm: Some(csp),
                });
            } else {
                trajectories[r].points.push(ResidueTitrationPoint {
                    protein_conc_um: step.protein_conc_um,
                    ligand_conc_um: step.ligand_conc_um,
                    matched_peak: None,
                    csp_ppm: None,
                });
            }
        }
    }

    Ok(trajectories)
}

// ============================================================================
// 2. Williamson (2013) Iterative 2-Sigma Trimmed Binding-Site Detection
// ============================================================================

/// Compute iterative `2-sigma`-trimmed baseline statistics and binding-site residue calls
/// (`Delta_delta_comb >= mu_trim + 2 * sigma_trim`, Williamson *Prog. NMR Spectrosc.* 2013, §3.1).
pub fn compute_williamson_2sigma_threshold(seq_ids_and_csp: &[(i32, f64)]) -> TrimmedCspThresholds {
    if seq_ids_and_csp.is_empty() {
        return TrimmedCspThresholds {
            baseline_mean_ppm: 0.0,
            baseline_sd_ppm: 0.0,
            threshold_1sigma_ppm: 0.0,
            threshold_2sigma_ppm: 0.0,
            iterations: 0,
            significant_seq_ids: Vec::new(),
        };
    }

    let min_keep = (seq_ids_and_csp.len() / 2)
        .max(3)
        .min(seq_ids_and_csp.len());
    let mut active: Vec<f64> = seq_ids_and_csp.iter().map(|&(_, v)| v.max(0.0)).collect();
    active.sort_by(|a, b| a.total_cmp(b));

    let mut mean = 0.0;
    let mut sd = 0.0;
    let mut iters = 0usize;

    for iter in 1..=25 {
        iters = iter;
        let n = active.len() as f64;
        mean = active.iter().sum::<f64>() / n;
        let var = if active.len() > 1 {
            active.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)
        } else {
            0.0
        };
        sd = var.sqrt();
        let cutoff = mean + 2.0 * sd;

        if active.len() <= min_keep {
            break;
        }
        let next_len = active
            .iter()
            .filter(|&&v| v <= cutoff)
            .count()
            .max(min_keep);
        if next_len == active.len() {
            break;
        }
        active.truncate(next_len);
    }

    let t1 = mean + sd;
    let t2 = mean + 2.0 * sd;
    let sig_ids: Vec<i32> = seq_ids_and_csp
        .iter()
        .filter(|&&(_, v)| v >= t2 && v > 0.0)
        .map(|&(id, _)| id)
        .collect();

    TrimmedCspThresholds {
        baseline_mean_ppm: mean,
        baseline_sd_ppm: sd,
        threshold_1sigma_ppm: t1,
        threshold_2sigma_ppm: t2,
        iterations: iters,
        significant_seq_ids: sig_ids,
    }
}

// ============================================================================
// 3. Exact Quadratic 1:1 Tight-Binding & Naive Michaelis–Menten Isotherms
// ============================================================================

/// Exact `1:1` stoichiometric bound fraction `f_B([P]_t, [L]_t, K_d) in [0, 1]`:
/// `(([P]_t + [L]_t + K_d) - sqrt(([P]_t + [L]_t + K_d)^2 - 4 [P]_t [L]_t)) / (2 [P]_t)`.
#[inline]
pub fn quadratic_bound_fraction(protein_conc_um: f64, ligand_conc_um: f64, kd_um: f64) -> f64 {
    let l = ligand_conc_um.max(0.0);
    let kd = kd_um.max(1e-12);
    if l == 0.0 {
        return 0.0;
    }
    let p = protein_conc_um.max(0.0);
    if p <= 1e-12 {
        return l / (l + kd);
    }
    let sum = p + l + kd;
    // Numerically stable quadratic root avoiding cancellation when `4*p*l << sum^2`:
    // `(sum - sqrt(sum^2 - 4*p*l)) / (2*p) == (2 * l) / (sum + sqrt(sum^2 - 4*p*l))`!
    let disc = (sum * sum - 4.0 * p * l).max(0.0);
    ((2.0 * l) / (sum + disc.sqrt())).clamp(0.0, 1.0)
}

/// Exact quadratic `1:1` tight-binding chemical shift perturbation `Delta_delta_obs` (`ppm`).
#[inline]
pub fn quadratic_tight_binding_csp(
    ddelta_max_ppm: f64,
    protein_conc_um: f64,
    ligand_conc_um: f64,
    kd_um: f64,
) -> f64 {
    ddelta_max_ppm * quadratic_bound_fraction(protein_conc_um, ligand_conc_um, kd_um)
}

/// Naive Michaelis–Menten / Langmuir isotherm assuming `[L]_free ≈ [L]_t` (neglecting ligand
/// depletion by protein: `ddelta_max * [L]_t / ([L]_t + K_d)`).
#[inline]
pub fn naive_michaelis_menten_csp(ddelta_max_ppm: f64, ligand_conc_um: f64, kd_um: f64) -> f64 {
    let l = ligand_conc_um.max(0.0);
    let kd = kd_um.max(1e-12);
    if l == 0.0 {
        0.0
    } else {
        ddelta_max_ppm * (l / (l + kd))
    }
}

/// Fit naive Michaelis–Menten (`[L]_free ≈ [L]_t`) `K_d` across one or more residue curves via
/// exact 1D Variable Projection (`VarPro`) over `ln(K_d)`.
pub fn fit_naive_michaelis_menten_kd(
    curves: &[&[(f64, f64, f64)]],
    sigma_ppm: f64,
) -> (f64, Vec<f64>, f64) {
    let w = 1.0 / sigma_ppm.max(1e-5).powi(2);
    let eval_kd = |kd: f64| -> (f64, Vec<f64>) {
        let mut chi2 = 0.0;
        let mut dmax_vec = Vec::with_capacity(curves.len());
        for c in curves {
            let mut ff = 0.0;
            let mut fy = 0.0;
            for &(_p_t, l_t, y) in *c {
                let f = if l_t <= 0.0 { 0.0 } else { l_t / (l_t + kd) };
                ff += f * f;
                fy += f * y;
            }
            let dmax = if ff > 1e-18 { (fy / ff).max(0.0) } else { 0.0 };
            for &(_p_t, l_t, y) in *c {
                let f = if l_t <= 0.0 { 0.0 } else { l_t / (l_t + kd) };
                let r = y - dmax * f;
                chi2 += w * r * r;
            }
            dmax_vec.push(dmax);
        }
        (chi2, dmax_vec)
    };

    optimize_1d_varpro_kd(eval_kd)
}

/// Fit exact quadratic `1:1` tight-binding `K_d` across one or more residue curves `[(p_t_um, l_t_um, csp_ppm)]`
/// using globally convergent `VarPro` (`240`-point log grid across `1e-4 .. 1e6 uM` + 40-step
/// golden-section polish to `< 1e-10` relative `K_d` precision!).
pub fn fit_quadratic_tight_binding_varpro(
    curves: &[&[(f64, f64, f64)]],
    sigma_ppm: f64,
) -> (f64, Vec<f64>, f64) {
    let w = 1.0 / sigma_ppm.max(1e-5).powi(2);
    let eval_kd = |kd: f64| -> (f64, Vec<f64>) {
        let mut chi2 = 0.0;
        let mut dmax_vec = Vec::with_capacity(curves.len());
        for c in curves {
            let mut ff = 0.0;
            let mut fy = 0.0;
            for &(p_t, l_t, y) in *c {
                let f = quadratic_bound_fraction(p_t, l_t, kd);
                ff += f * f;
                fy += f * y;
            }
            let dmax = if ff > 1e-18 { (fy / ff).max(0.0) } else { 0.0 };
            for &(p_t, l_t, y) in *c {
                let f = quadratic_bound_fraction(p_t, l_t, kd);
                let r = y - dmax * f;
                chi2 += w * r * r;
            }
            dmax_vec.push(dmax);
        }
        (chi2, dmax_vec)
    };

    optimize_1d_varpro_kd(eval_kd)
}

fn optimize_1d_varpro_kd<F>(eval_kd: F) -> (f64, Vec<f64>, f64)
where
    F: Fn(f64) -> (f64, Vec<f64>),
{
    let n_grid = 240usize;
    let ln_min = (1e-4_f64).ln();
    let ln_max = (1e6_f64).ln();
    let step = (ln_max - ln_min) / ((n_grid - 1) as f64);

    let mut best_i = 0usize;
    let mut best_c2 = f64::INFINITY;
    for i in 0..n_grid {
        let ln_k = ln_min + (i as f64) * step;
        let (c2, _) = eval_kd(ln_k.exp());
        if c2 < best_c2 {
            best_c2 = c2;
            best_i = i;
        }
    }

    let mut lo = ln_min + ((best_i.saturating_sub(2)) as f64) * step;
    let mut hi = (ln_min + ((best_i + 2).min(n_grid - 1) as f64) * step).max(lo + 1e-6);
    let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut x1 = hi - phi * (hi - lo);
    let mut x2 = lo + phi * (hi - lo);
    let (mut f1, _) = eval_kd(x1.exp());
    let (mut f2, _) = eval_kd(x2.exp());

    for _ in 0..48 {
        if f1 < f2 {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - phi * (hi - lo);
            (f1, _) = eval_kd(x1.exp());
        } else {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + phi * (hi - lo);
            (f2, _) = eval_kd(x2.exp());
        }
    }

    let opt_kd = (0.5 * (lo + hi)).exp();
    let (opt_c2, opt_dmax) = eval_kd(opt_kd);
    (opt_kd, opt_dmax, opt_c2)
}

/// Perform full per-residue and global quadratic `1:1` tight-binding `K_d` analysis on tracked
/// [`ResidueCspTrajectory`] records, including Williamson `2-sigma` interface detection and
/// parametric Monte Carlo `95%` confidence intervals.
pub fn fit_csp_global_kd(
    trajectories: &[ResidueCspTrajectory],
    config: &CspAnalysisConfig,
) -> Result<CspGlobalFitResult, String> {
    if trajectories.is_empty() {
        return Err("fit_csp_global_kd requires at least one residue trajectory".to_string());
    }

    let sat_pairs: Vec<(i32, f64)> = trajectories
        .iter()
        .map(|t| (t.seq_id, t.max_observed_csp_ppm))
        .collect();
    let thresholds = compute_williamson_2sigma_threshold(&sat_pairs);

    // Extract `(p_t, l_t, csp)` tuples per residue (including apo `l_t = 0` and `l_t > 0` points)
    let obs_tuples: Vec<Vec<(f64, f64, f64)>> = trajectories
        .iter()
        .map(|t| {
            t.points
                .iter()
                .filter_map(|pt| {
                    pt.csp_ppm
                        .map(|y| (pt.protein_conc_um, pt.ligand_conc_um, y))
                })
                .collect()
        })
        .collect();

    // Determine residues used for the global `K_d` fit: significant `>= 2 sigma` binding-site hits
    // with `>= 4` points (falling back to top-perturbation residues if all shifts are uniform).
    let mut global_indices: Vec<usize> = trajectories
        .iter()
        .enumerate()
        .filter(|(i, t)| {
            thresholds.significant_seq_ids.contains(&t.seq_id) && obs_tuples[*i].len() >= 4
        })
        .map(|(i, _)| i)
        .collect();

    if global_indices.is_empty() {
        let mut ranked: Vec<usize> = (0..trajectories.len())
            .filter(|&i| obs_tuples[i].len() >= 4 && trajectories[i].max_observed_csp_ppm > 0.01)
            .collect();
        ranked.sort_by(|&a, &b| {
            trajectories[b]
                .max_observed_csp_ppm
                .total_cmp(&trajectories[a].max_observed_csp_ppm)
        });
        global_indices = ranked.into_iter().take(8.min(trajectories.len())).collect();
    }
    if global_indices.is_empty() {
        return Err(
            "insufficient matched titration points (>= 4 with CSP > 0.01 ppm) to fit Kd"
                .to_string(),
        );
    }

    let global_refs: Vec<&[(f64, f64, f64)]> = global_indices
        .iter()
        .map(|&i| obs_tuples[i].as_slice())
        .collect();
    let (global_kd_um, global_dmax_vec, global_chi2) =
        fit_quadratic_tight_binding_varpro(&global_refs, config.csp_sigma_ppm);
    let (global_naive_mm_kd_um, _, _) =
        fit_naive_michaelis_menten_kd(&global_refs, config.csp_sigma_ppm);

    // Parametric Monte Carlo bootstrap for global `K_d` & `ddelta_max` CIs
    let mut rng = Rng::new(config.mc_seed);
    let n_mc = config.n_mc;
    let mut mc_kds = Vec::with_capacity(n_mc);
    let mut mc_dmax = vec![Vec::with_capacity(n_mc); global_indices.len()];

    for _ in 0..n_mc {
        let mut syn_curves: Vec<Vec<(f64, f64, f64)>> = Vec::with_capacity(global_indices.len());
        for (gi, &ri) in global_indices.iter().enumerate() {
            let dmax = global_dmax_vec[gi];
            let mut sc = Vec::with_capacity(obs_tuples[ri].len());
            for &(p_t, l_t, _) in &obs_tuples[ri] {
                let y_true = quadratic_tight_binding_csp(dmax, p_t, l_t, global_kd_um);
                let y_noisy = if l_t == 0.0 {
                    0.0
                } else {
                    (y_true + rng.normal(0.0, config.csp_sigma_ppm)).max(0.0)
                };
                sc.push((p_t, l_t, y_noisy));
            }
            syn_curves.push(sc);
        }
        let refs: Vec<&[(f64, f64, f64)]> = syn_curves.iter().map(|v| v.as_slice()).collect();
        let (k_mc, dm_mc, _) = fit_quadratic_tight_binding_varpro(&refs, config.csp_sigma_ppm);
        mc_kds.push(k_mc);
        for (gi, &dm) in dm_mc.iter().enumerate() {
            mc_dmax[gi].push(dm);
        }
    }

    let (global_kd_sd_um, global_kd_ci95_low_um, global_kd_ci95_high_um) =
        summarize_mc_samples(&mut mc_kds, global_kd_um);

    let mut global_ddelta_max_by_seq_id = Vec::with_capacity(global_indices.len());
    for (gi, &ri) in global_indices.iter().enumerate() {
        let (sd_dm, _, _) = summarize_mc_samples(&mut mc_dmax[gi], global_dmax_vec[gi]);
        global_ddelta_max_by_seq_id.push((trajectories[ri].seq_id, global_dmax_vec[gi], sd_dm));
    }

    // Per-residue individual fits (fitted independently for all binding-site / informative residues)
    let mut residue_fits = Vec::with_capacity(trajectories.len());
    for (ri, traj) in trajectories.iter().enumerate() {
        let is_sig = thresholds.significant_seq_ids.contains(&traj.seq_id);
        let pts = &obs_tuples[ri];
        if pts.len() >= 3 && traj.max_observed_csp_ppm >= 0.015 {
            let single_ref = [pts.as_slice()];
            let (rkd, rdm, rc2) =
                fit_quadratic_tight_binding_varpro(&single_ref, config.csp_sigma_ppm);
            let (r_mm_kd, _, _) = fit_naive_michaelis_menten_kd(&single_ref, config.csp_sigma_ppm);

            let n_res_mc = (config.n_mc / 2).clamp(40, 200);
            let mut r_mc_kds = Vec::with_capacity(n_res_mc);
            let mut r_mc_dms = Vec::with_capacity(n_res_mc);
            for _ in 0..n_res_mc {
                let sc: Vec<(f64, f64, f64)> = pts
                    .iter()
                    .map(|&(p_t, l_t, _)| {
                        let yt = quadratic_tight_binding_csp(rdm[0], p_t, l_t, rkd);
                        let yn = if l_t == 0.0 {
                            0.0
                        } else {
                            (yt + rng.normal(0.0, config.csp_sigma_ppm)).max(0.0)
                        };
                        (p_t, l_t, yn)
                    })
                    .collect();
                let sref = [sc.as_slice()];
                let (km, dmm, _) = fit_quadratic_tight_binding_varpro(&sref, config.csp_sigma_ppm);
                r_mc_kds.push(km);
                r_mc_dms.push(dmm[0]);
            }
            let (ksd, klo, khi) = summarize_mc_samples(&mut r_mc_kds, rkd);
            let (dmsd, _, _) = summarize_mc_samples(&mut r_mc_dms, rdm[0]);

            residue_fits.push(ResidueKdFit {
                seq_index: traj.seq_index,
                seq_id: traj.seq_id,
                res_name: traj.res_name.clone(),
                max_observed_csp_ppm: traj.max_observed_csp_ppm,
                significant_binding_site: is_sig,
                kd_um: rkd,
                kd_sd_um: ksd,
                kd_ci95_low_um: klo,
                kd_ci95_high_um: khi,
                ddelta_max_ppm: rdm[0],
                ddelta_max_sd_ppm: dmsd,
                naive_mm_kd_um: r_mm_kd,
                chi2: rc2,
                n_points: pts.len(),
            });
        } else {
            residue_fits.push(ResidueKdFit {
                seq_index: traj.seq_index,
                seq_id: traj.seq_id,
                res_name: traj.res_name.clone(),
                max_observed_csp_ppm: traj.max_observed_csp_ppm,
                significant_binding_site: is_sig,
                kd_um: global_kd_um,
                kd_sd_um: 0.0,
                kd_ci95_low_um: global_kd_um,
                kd_ci95_high_um: global_kd_um,
                ddelta_max_ppm: traj.max_observed_csp_ppm,
                ddelta_max_sd_ppm: 0.0,
                naive_mm_kd_um: global_naive_mm_kd_um,
                chi2: 0.0,
                n_points: pts.len(),
            });
        }
    }

    let global_pts: usize = global_indices.iter().map(|&i| obs_tuples[i].len()).sum();
    let global_params = 1 + global_indices.len();
    let global_dof = global_pts.saturating_sub(global_params);

    Ok(CspGlobalFitResult {
        global_kd_um,
        global_kd_sd_um,
        global_kd_ci95_low_um,
        global_kd_ci95_high_um,
        global_naive_mm_kd_um,
        global_chi2,
        global_reduced_chi2: global_chi2 / (global_dof.max(1) as f64),
        global_dof,
        thresholds,
        trajectories: trajectories.to_vec(),
        residue_fits,
        global_ddelta_max_by_seq_id,
    })
}

fn summarize_mc_samples(samples: &mut [f64], point_est: f64) -> (f64, f64, f64) {
    if samples.is_empty() {
        return (0.0, point_est, point_est);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let n = samples.len();
    let mean = samples.iter().sum::<f64>() / (n as f64);
    let sd = if n > 1 {
        (samples.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / ((n - 1) as f64)).sqrt()
    } else {
        0.0
    };
    let lo = samples[(n * 25 / 1000).min(n - 1)];
    let hi = samples[(n * 975 / 1000).min(n - 1)];
    (sd, lo, hi)
}

// ============================================================================
// 4. TSV & JSON Export Helpers
// ============================================================================

/// Format a [`CspGlobalFitResult`] summary table as TSV.
pub fn format_csp_tsv(res: &CspGlobalFitResult) -> String {
    let mut out = format!(
        "# global_kd_um={:.4}\tglobal_kd_sd_um={:.4}\tci95=[{:.4},{:.4}]\tnaive_mm_kd_um={:.4}\tthreshold_1sigma={:.5}\tthreshold_2sigma={:.5}\n",
        res.global_kd_um,
        res.global_kd_sd_um,
        res.global_kd_ci95_low_um,
        res.global_kd_ci95_high_um,
        res.global_naive_mm_kd_um,
        res.thresholds.threshold_1sigma_ppm,
        res.thresholds.threshold_2sigma_ppm,
    );
    out.push_str(
        "seq_index\tseq_id\tres_name\tmax_csp_ppm\tsignificant\tkd_um\tkd_sd_um\tddelta_max_ppm\tnaive_mm_kd_um\tn_points\n",
    );
    for r in &res.residue_fits {
        out.push_str(&format!(
            "{}\t{}\t{}\t{:.5}\t{}\t{:.4}\t{:.4}\t{:.5}\t{:.4}\t{}\n",
            r.seq_index,
            r.seq_id,
            r.res_name,
            r.max_observed_csp_ppm,
            r.significant_binding_site,
            r.kd_um,
            r.kd_sd_um,
            r.ddelta_max_ppm,
            r.naive_mm_kd_um,
            r.n_points,
        ));
    }
    out
}

/// Export tracked peak trajectories across all `[L]_t` steps as TSV.
pub fn write_csp_trajectories_tsv(trajectories: &[ResidueCspTrajectory]) -> String {
    let mut out = String::from(
        "seq_index\tseq_id\tres_name\tprotein_conc_um\tligand_conc_um\th_ppm\tn_ppm\tcsp_ppm\n",
    );
    for t in trajectories {
        for pt in &t.points {
            let (h_str, n_str, c_str) = match (pt.matched_peak, pt.csp_ppm) {
                (Some((h, n)), Some(c)) => {
                    (format!("{h:.5}"), format!("{n:.5}"), format!("{c:.5}"))
                }
                _ => ("NA".to_string(), "NA".to_string(), "NA".to_string()),
            };
            out.push_str(&format!(
                "{}\t{}\t{}\t{:.4}\t{:.4}\t{}\t{}\t{}\n",
                t.seq_index,
                t.seq_id,
                t.res_name,
                pt.protein_conc_um,
                pt.ligand_conc_um,
                h_str,
                n_str,
                c_str,
            ));
        }
    }
    out
}

/// Format a [`CspGlobalFitResult`] as pretty JSON.
pub fn format_csp_json(res: &CspGlobalFitResult) -> Result<String, String> {
    serde_json::to_string_pretty(res).map_err(|e| format!("failed to serialize CSP JSON: {e}"))
}

// ============================================================================
// 5. Sparky `.list` Peak List Parser & Sequence Offset Helper
// ============================================================================

/// Parsed Sparky `.list` 2D peak table entry (`Assignment w1 w2 [Data Height] [Volume]`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SparkyPeakRecord {
    pub assignment: String,
    pub seq_id: i32,
    pub res_name: String,
    pub atom_n: String,
    pub atom_h: String,
    pub h_ppm: f64,
    pub n_ppm: f64,
    pub is_sidechain: bool,
    pub data_height: Option<f64>,
    pub volume: Option<f64>,
}

fn aa1_to_aa3(c: char) -> Option<&'static str> {
    match c.to_ascii_uppercase() {
        'A' => Some("ALA"),
        'C' => Some("CYS"),
        'D' => Some("ASP"),
        'E' => Some("GLU"),
        'F' => Some("PHE"),
        'G' => Some("GLY"),
        'H' => Some("HIS"),
        'I' => Some("ILE"),
        'K' => Some("LYS"),
        'L' => Some("LEU"),
        'M' => Some("MET"),
        'N' => Some("ASN"),
        'P' => Some("PRO"),
        'Q' => Some("GLN"),
        'R' => Some("ARG"),
        'S' => Some("SER"),
        'T' => Some("THR"),
        'V' => Some("VAL"),
        'W' => Some("TRP"),
        'Y' => Some("TYR"),
        _ => None,
    }
}

fn normalize_aa_code(raw: &str) -> Option<&'static str> {
    let up = raw.trim().to_ascii_uppercase();
    match up.as_str() {
        "ALA" => Some("ALA"),
        "CYS" | "CYX" | "CYM" | "CSS" => Some("CYS"),
        "ASP" | "ASH" => Some("ASP"),
        "GLU" | "GLH" => Some("GLU"),
        "PHE" => Some("PHE"),
        "GLY" => Some("GLY"),
        "HIS" | "HID" | "HIE" | "HIP" => Some("HIS"),
        "ILE" => Some("ILE"),
        "LYS" | "LYN" => Some("LYS"),
        "LEU" => Some("LEU"),
        "MET" => Some("MET"),
        "ASN" => Some("ASN"),
        "PRO" => Some("PRO"),
        "GLN" => Some("GLN"),
        "ARG" => Some("ARG"),
        "SER" => Some("SER"),
        "THR" => Some("THR"),
        "VAL" => Some("VAL"),
        "TRP" => Some("TRP"),
        "TYR" => Some("TYR"),
        _ if up.len() == 1 => aa1_to_aa3(up.chars().next()?),
        _ => None,
    }
}

fn parse_seq_and_atom_suffix(rest: &str) -> Option<(i32, String)> {
    let s = rest.trim_start_matches(['.', '_']);
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut end = if bytes[0] == b'-' { 1 } else { 0 };
    while end < bytes.len() && bytes[end].is_ascii_digit() {
        end += 1;
    }
    if end == 0 || (end == 1 && bytes[0] == b'-') {
        return None;
    }
    let seq_id: i32 = s[..end].parse().ok()?;
    let atom = s[end..].trim_start_matches(['.', '_']).trim();
    if atom.is_empty() {
        return None;
    }
    Some((seq_id, atom.to_string()))
}

type ParsedSparkyAssignment = (String, i32, String, String, bool);

fn parse_sparky_assignment_token(raw_tok: &str) -> Option<Result<ParsedSparkyAssignment, String>> {
    let tok = raw_tok.trim();
    if tok.is_empty()
        || tok.contains('?')
        || tok == "."
        || tok == "-"
        || tok.eq_ignore_ascii_case("none")
    {
        return None;
    }
    let body = match tok.split_once(':') {
        Some((_, after_chain)) => after_chain.trim(),
        None => tok,
    };
    let (left_raw, right_raw) = match body.rsplit_once('-').or_else(|| body.rsplit_once('/')) {
        Some(pair) => pair,
        None => {
            return Some(Err(format!(
                "invalid Sparky assignment {tok:?}: expected `<Res><Seq><Atom1>-<Atom2>`"
            )))
        }
    };
    let left = left_raw.trim();
    let atom2 = right_raw
        .trim()
        .trim_start_matches(['.', '_'])
        .trim_end_matches('*')
        .to_string();
    if atom2.is_empty() {
        return Some(Err(format!(
            "missing second atom in Sparky assignment {tok:?}"
        )));
    }

    let mut parsed_left: Option<(&'static str, i32, String)> = None;
    if left.len() >= 4 && left.is_ascii() && left[..3].chars().all(|c| c.is_ascii_alphabetic()) {
        if let Some(aa3) = normalize_aa_code(&left[..3]) {
            if let Some((sid, atom1)) = parse_seq_and_atom_suffix(&left[3..]) {
                parsed_left = Some((aa3, sid, atom1));
            }
        }
    }
    if parsed_left.is_none() && left.len() >= 2 && left.is_ascii() {
        if let Some(first_ch) = left.chars().next() {
            if let Some(aa3) = aa1_to_aa3(first_ch) {
                if let Some((sid, atom1)) = parse_seq_and_atom_suffix(&left[1..]) {
                    parsed_left = Some((aa3, sid, atom1));
                }
            }
        }
    }
    let (res_name, seq_id, atom1_raw) = match parsed_left {
        Some(v) => v,
        None => {
            return Some(Err(format!(
                "cannot parse residue/seq_id/atom in Sparky assignment {tok:?}"
            )))
        }
    };
    let atom1 = atom1_raw.trim_end_matches('*').to_string();
    let a1_up = atom1.to_ascii_uppercase();
    let a2_up = atom2.to_ascii_uppercase();
    let (atom_n, atom_h) = if a1_up.starts_with('H') && a2_up.starts_with('N') {
        (a2_up, a1_up)
    } else {
        (a1_up, a2_up)
    };
    let is_backbone_amide = atom_n == "N" && (atom_h == "H" || atom_h == "HN" || atom_h == "H1");
    Some(Ok((
        res_name.to_string(),
        seq_id,
        atom_n,
        atom_h,
        !is_backbone_amide,
    )))
}

/// Parse a Sparky `.list` `1H-15N` peak table string (`Assignment w1 w2 ...`).
///
/// Auto-detects whether `(w1, w2)` is ordered `(15N, 1H)` or `(1H, 15N)` from chemical-shift
/// ranges (`15N` ~`95..140` ppm vs `1H` ~`5..12` ppm), parses backbone `N-HN`/`N-H` assignments,
/// flags sidechain correlations (`NE1-HE1`, `NE2-HE21`, `ND2-HD21`, `NE-HE`, ...), and safely
/// ignores unassigned `?-?` rows.
pub fn parse_sparky_peak_list_str(text: &str) -> Result<Vec<SparkyPeakRecord>, String> {
    struct RawSparkyRow {
        assignment: String,
        res_name: String,
        seq_id: i32,
        atom_n: String,
        atom_h: String,
        is_sidechain: bool,
        w1: f64,
        w2: f64,
        col3: Option<f64>,
        col4: Option<f64>,
    }

    let mut rows: Vec<RawSparkyRow> = Vec::new();
    let mut vol_before_height = false;

    for (line_idx, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty()
            || line.starts_with('#')
            || line.starts_with(';')
            || line.starts_with("--")
        {
            continue;
        }
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.is_empty() {
            continue;
        }
        let t0_low = toks[0].to_ascii_lowercase();
        if t0_low == "assignment" || t0_low == "peak" || t0_low == "w1" {
            let hdr_low = line.to_ascii_lowercase();
            if let (Some(v_pos), Some(h_pos)) = (hdr_low.find("volume"), hdr_low.find("height")) {
                vol_before_height = v_pos < h_pos;
            }
            continue;
        }
        if toks.len() < 3 {
            continue;
        }
        // Skip secondary column headers such as `Group w1 w2`
        if toks[1].eq_ignore_ascii_case("w1")
            || toks[1].eq_ignore_ascii_case("f1")
            || toks[1].eq_ignore_ascii_case("15n")
            || toks[1].eq_ignore_ascii_case("1h")
        {
            continue;
        }
        let parsed = match parse_sparky_assignment_token(toks[0]) {
            None => continue, // Unassigned `?-?` / `?` safely ignored
            Some(Ok(v)) => v,
            Some(Err(e)) => {
                return Err(format!("Sparky .list line {}: {e}", line_idx + 1));
            }
        };

        let w1: f64 = toks[1].parse().map_err(|e| {
            format!(
                "Sparky .list line {}: invalid w1 {:?}: {e}",
                line_idx + 1,
                toks[1]
            )
        })?;
        let w2: f64 = toks[2].parse().map_err(|e| {
            format!(
                "Sparky .list line {}: invalid w2 {:?}: {e}",
                line_idx + 1,
                toks[2]
            )
        })?;
        if !w1.is_finite() || !w2.is_finite() {
            return Err(format!(
                "Sparky .list line {}: non-finite chemical shifts ({w1}, {w2})",
                line_idx + 1
            ));
        }

        let col3 = toks
            .get(3)
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite());
        let col4 = toks
            .get(4)
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite());

        rows.push(RawSparkyRow {
            assignment: toks[0].to_string(),
            res_name: parsed.0,
            seq_id: parsed.1,
            atom_n: parsed.2,
            atom_h: parsed.3,
            is_sidechain: parsed.4,
            w1,
            w2,
            col3,
            col4,
        });
    }

    let mut score_w1_n_w2_h = 0i64;
    let mut score_w1_h_w2_n = 0i64;
    for r in &rows {
        let w1_n_strict = (95.0..=140.0).contains(&r.w1);
        let w1_n_wide = (80.0..=155.0).contains(&r.w1);
        let w2_n_strict = (95.0..=140.0).contains(&r.w2);
        let w2_n_wide = (80.0..=155.0).contains(&r.w2);
        let w1_h_strict = (5.0..=12.0).contains(&r.w1);
        let w1_h_wide = (3.5..=14.0).contains(&r.w1);
        let w2_h_strict = (5.0..=12.0).contains(&r.w2);
        let w2_h_wide = (3.5..=14.0).contains(&r.w2);

        if w1_n_strict && w2_h_strict {
            score_w1_n_w2_h += 4;
        } else if w1_n_wide && w2_h_wide {
            score_w1_n_w2_h += 2;
        }
        if w1_h_strict && w2_n_strict {
            score_w1_h_w2_n += 4;
        } else if w1_h_wide && w2_n_wide {
            score_w1_h_w2_n += 2;
        }
    }
    let w1_is_n = score_w1_n_w2_h >= score_w1_h_w2_n;

    let records = rows
        .into_iter()
        .map(|r| {
            let (n_ppm, h_ppm) = if w1_is_n { (r.w1, r.w2) } else { (r.w2, r.w1) };
            let (data_height, volume) = if vol_before_height {
                (r.col4, r.col3)
            } else {
                (r.col3, r.col4)
            };
            SparkyPeakRecord {
                assignment: r.assignment,
                seq_id: r.seq_id,
                res_name: r.res_name,
                atom_n: r.atom_n,
                atom_h: r.atom_h,
                h_ppm,
                n_ppm,
                is_sidechain: r.is_sidechain,
                data_height,
                volume,
            }
        })
        .collect();

    Ok(records)
}

/// Read and parse a Sparky `.list` peak file from disk.
pub fn read_sparky_peak_list(path: impl AsRef<Path>) -> Result<Vec<SparkyPeakRecord>, String> {
    let p = path.as_ref();
    let txt = fs::read_to_string(p)
        .map_err(|e| format!("failed to read Sparky peak list '{}': {e}", p.display()))?;
    parse_sparky_peak_list_str(&txt)
}

/// Convert parsed [`SparkyPeakRecord`]s into [`AssignedAmidePeak`] entries.
///
/// When `include_sidechains` is `false`, sidechain resonances (e.g. Trp `NE1-HE1`, Gln/Asn `NH2`)
/// are excluded so only backbone amide `N-H` / `N-HN` correlations remain.
pub fn sparky_records_to_assigned_peaks(
    records: &[SparkyPeakRecord],
    include_sidechains: bool,
) -> Vec<AssignedAmidePeak> {
    records
        .iter()
        .filter(|r| include_sidechains || !r.is_sidechain)
        .enumerate()
        .map(|(seq_index, r)| AssignedAmidePeak {
            seq_index,
            seq_id: r.seq_id,
            res_name: r.res_name.clone(),
            h_ppm: r.h_ppm,
            n_ppm: r.n_ppm,
        })
        .collect()
}

/// Estimate the integer residue-numbering offset `delta` (`target_seq_id = query_seq_id + delta`)
/// maximizing residue-type agreement between an NMR peak/shift list and a 3D structure sequence.
pub fn estimate_sequence_alignment_offset(
    query_seq: &[(i32, &str)],
    target_seq: &[(i32, &str)],
) -> i32 {
    if query_seq.is_empty() || target_seq.is_empty() {
        return 0;
    }
    let mut votes: BTreeMap<i32, usize> = BTreeMap::new();
    for &(qid, qres) in query_seq {
        let Some(qn) = normalize_aa_code(qres) else {
            continue;
        };
        for &(tid, tres) in target_seq {
            let Some(tn) = normalize_aa_code(tres) else {
                continue;
            };
            if qn == tn {
                *votes.entry(tid - qid).or_insert(0) += 1;
            }
        }
    }
    votes
        .into_iter()
        .max_by(|(d1, c1), (d2, c2)| c1.cmp(c2).then_with(|| d2.abs().cmp(&d1.abs())))
        .map(|(delta, _)| delta)
        .unwrap_or(0)
}

// ============================================================================
// 6. 2D Local Maxima Extraction & Empirical TROSY <-> HSQC Alignment
// ============================================================================

/// Configuration for [`align_peak_list_to_2d_spectrum`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Alignment2DConfig {
    pub delta_h_min_ppm: f64,
    pub delta_h_max_ppm: f64,
    pub delta_n_min_ppm: f64,
    pub delta_n_max_ppm: f64,
    pub coarse_step_h_ppm: f64,
    pub coarse_step_n_ppm: f64,
    pub min_peak_snr: f64,
    pub rescue_min_snr: f64,
    pub match_gate_ppm: f64,
    pub shoulder_rescue_radius_h_ppm: f64,
    pub shoulder_rescue_radius_n_ppm: f64,
    pub alpha_mode: CspAlphaMode,
}

impl Default for Alignment2DConfig {
    fn default() -> Self {
        Self {
            delta_h_min_ppm: -0.15,
            delta_h_max_ppm: 0.15,
            delta_n_min_ppm: -1.20,
            delta_n_max_ppm: 1.20,
            coarse_step_h_ppm: 0.005,
            coarse_step_n_ppm: 0.04,
            min_peak_snr: 5.0,
            rescue_min_snr: 3.0,
            match_gate_ppm: 0.09,
            shoulder_rescue_radius_h_ppm: 0.045,
            shoulder_rescue_radius_n_ppm: 0.35,
            alpha_mode: CspAlphaMode::Williamson,
        }
    }
}

/// Per-peak registration result from [`align_peak_list_to_2d_spectrum`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AlignedPeakEntry {
    pub seq_index: usize,
    pub seq_id: i32,
    pub res_name: String,
    pub original_h_ppm: f64,
    pub original_n_ppm: f64,
    pub aligned_h_ppm: f64,
    pub aligned_n_ppm: f64,
    pub residual_h_ppm: f64,
    pub residual_n_ppm: f64,
    pub combined_residual_ppm: f64,
    pub intensity: f64,
    pub snr: f64,
    pub matched: bool,
    pub rescued_shoulder: bool,
}

/// Global 2D translation + per-peak Hungarian & shoulder-rescue alignment summary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Alignment2DReport {
    /// Applied global `1H` shift (`observed ≈ reference + delta_h_ppm`).
    pub delta_h_ppm: f64,
    /// Applied global `15N` shift (`observed ≈ reference + delta_n_ppm`).
    pub delta_n_ppm: f64,
    pub matched_count: usize,
    pub rescued_count: usize,
    pub unmatched_count: usize,
    pub rms_residual_h_ppm: f64,
    pub rms_residual_n_ppm: f64,
    pub rms_combined_residual_ppm: f64,
    pub median_residual_h_ppm: f64,
    pub median_residual_n_ppm: f64,
    pub noise_mad: f64,
    pub entries: Vec<AlignedPeakEntry>,
    pub aligned_peaks: Vec<AssignedAmidePeak>,
}

#[derive(Clone, Copy, Debug)]
struct LocalMax2D {
    ih: usize,
    in_idx: usize,
    h_ppm: f64,
    n_ppm: f64,
    intensity: f64,
    snr: f64,
}

#[inline]
fn parabolic_subvoxel_offset(vm: f64, vc: f64, vp: f64) -> f64 {
    let cur = vm - 2.0 * vc + vp;
    if cur >= -1e-18 || !cur.is_finite() {
        return 0.0;
    }
    (0.5 * (vm - vp) / cur).clamp(-0.5, 0.5)
}

fn is_1h_like_axis(ax: &AxisPpm) -> bool {
    let up = ax.label.to_ascii_uppercase();
    if up.contains('H') {
        return true;
    }
    if up.contains('N') || up.contains('C') || up.contains('P') || up.contains('F') {
        return false;
    }
    ax.max_ppm() <= 22.0 && ax.min_ppm() >= -5.0
}

fn resolve_2d_hn_axes(spec: &Spectrum2D) -> (&AxisPpm, &AxisPpm, bool) {
    let x_h = is_1h_like_axis(&spec.axis_x);
    let y_h = is_1h_like_axis(&spec.axis_y);
    if !x_h && y_h {
        (&spec.axis_y, &spec.axis_x, true)
    } else {
        (&spec.axis_x, &spec.axis_y, false)
    }
}

#[inline]
fn get_2d_hn(spec: &Spectrum2D, ih: usize, in_idx: usize, transposed: bool) -> f64 {
    let v = if transposed {
        spec.get(in_idx, ih)
    } else {
        spec.get(ih, in_idx)
    };
    v as f64
}

fn median_sorted_or_unsorted(vals: &mut [f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

fn extract_2d_local_maxima(
    spec: &Spectrum2D,
    min_snr: f64,
    restrict_amide: bool,
) -> (f64, Vec<LocalMax2D>) {
    let (h_ax, n_ax, transposed) = resolve_2d_hn_axes(spec);
    let nh = h_ax.size;
    let nn = n_ax.size;
    if nh < 3 || nn < 3 || spec.data.len() < spec.nx() * spec.ny() {
        return (0.0, Vec::new());
    }

    let sigma_mad = estimate_2d_noise_mad(spec);
    let max_abs = spec.max_abs() as f64;
    if max_abs <= 0.0 || !max_abs.is_finite() {
        return (sigma_mad, Vec::new());
    }
    let thresh = if sigma_mad > 1e-12 {
        min_snr * sigma_mad
    } else {
        max_abs * 1e-4
    };

    let apply_amide_h_gate =
        restrict_amide && h_ax.min_ppm() < 4.5 && h_ax.max_ppm() > 5.5 && n_ax.max_ppm() >= 80.0;
    let apply_amide_n_gate =
        restrict_amide && n_ax.min_ppm() < 80.0 && n_ax.max_ppm() > 150.0 && n_ax.max_ppm() >= 90.0;

    let mut peaks = Vec::new();
    for in_idx in 1..(nn - 1) {
        if apply_amide_n_gate {
            let np = n_ax.index_to_ppm(in_idx as f64);
            if !(90.0..=148.0).contains(&np) {
                continue;
            }
        }
        for ih in 1..(nh - 1) {
            if apply_amide_h_gate {
                let hp = h_ax.index_to_ppm(ih as f64);
                if !(5.2..=12.5).contains(&hp) {
                    continue;
                }
            }
            let vc = get_2d_hn(spec, ih, in_idx, transposed);
            if !vc.is_finite() || vc < thresh {
                continue;
            }
            let mut is_max = true;
            'nbr: for dn in -1isize..=1 {
                for dh in -1isize..=1 {
                    if dh == 0 && dn == 0 {
                        continue;
                    }
                    let nv = get_2d_hn(
                        spec,
                        (ih as isize + dh) as usize,
                        (in_idx as isize + dn) as usize,
                        transposed,
                    );
                    if !nv.is_finite() {
                        is_max = false;
                        break 'nbr;
                    }
                    // Break exact plateaus deterministically without dropping true peaks
                    let strictly_earlier = dn < 0 || (dn == 0 && dh < 0);
                    if (strictly_earlier && nv >= vc) || (!strictly_earlier && nv > vc) {
                        is_max = false;
                        break 'nbr;
                    }
                }
            }
            if !is_max {
                continue;
            }
            let vh_m = get_2d_hn(spec, ih - 1, in_idx, transposed);
            let vh_p = get_2d_hn(spec, ih + 1, in_idx, transposed);
            let vn_m = get_2d_hn(spec, ih, in_idx - 1, transposed);
            let vn_p = get_2d_hn(spec, ih, in_idx + 1, transposed);
            let dh = parabolic_subvoxel_offset(vh_m, vc, vh_p);
            let dn = parabolic_subvoxel_offset(vn_m, vc, vn_p);
            let h_ppm = h_ax.index_to_ppm(ih as f64 + dh);
            let n_ppm = n_ax.index_to_ppm(in_idx as f64 + dn);
            let snr = if sigma_mad > 1e-12 {
                vc / sigma_mad
            } else {
                (vc / max_abs) * 1000.0
            };
            peaks.push(LocalMax2D {
                ih,
                in_idx,
                h_ppm,
                n_ppm,
                intensity: vc,
                snr,
            });
        }
    }

    peaks.sort_by(|a, b| b.intensity.total_cmp(&a.intensity));
    (sigma_mad, peaks)
}

/// Align an assigned peak list (e.g., HSQC Sparky `.list` or NMR-STAR) onto an observed 2D spectrum
/// (e.g., BEST-TROSY `2rr`):
/// 1. Coarse 2D translation scan (`Δ1H` in `[-0.15, +0.15]`, `Δ15N` in `[-1.2, +1.2]` ppm) against
///    2D local maxima + local refinement;
/// 2. Iterative median-offset refinement;
/// 3. Clean-room `O(n^3)` Hungarian bipartite assignment with distance gate;
/// 4. Sub-grid quadratic local-maximum / shoulder rescue on `Spectrum2D` for missed peaks.
pub fn align_peak_list_to_2d_spectrum(
    ref_peaks: &[AssignedAmidePeak],
    spec: &Spectrum2D,
    config: &Alignment2DConfig,
) -> Result<Alignment2DReport, String> {
    if ref_peaks.is_empty() {
        return Err(
            "align_peak_list_to_2d_spectrum requires at least one reference peak".to_string(),
        );
    }

    let (sigma_mad, obs_peaks) = extract_2d_local_maxima(spec, config.min_peak_snr, true);
    if obs_peaks.is_empty() {
        return Err("target 2D spectrum contains no local maxima above SNR threshold".to_string());
    }

    let sig_h = 0.015_f64;
    let sig_n = 0.12_f64;
    let inv_2sh2 = 0.5 / (sig_h * sig_h);
    let inv_2sn2 = 0.5 / (sig_n * sig_n);

    // Pre-filter candidate observed peaks per reference peak within the translation box + 3 sigma
    let h_pad = 3.0 * sig_h;
    let n_pad = 3.0 * sig_n;
    let cands_per_ref: Vec<Vec<(f64, f64)>> = ref_peaks
        .iter()
        .map(|rp| {
            obs_peaks
                .iter()
                .filter_map(|op| {
                    let dh = op.h_ppm - rp.h_ppm;
                    let dn = op.n_ppm - rp.n_ppm;
                    (dh >= config.delta_h_min_ppm - h_pad
                        && dh <= config.delta_h_max_ppm + h_pad
                        && dn >= config.delta_n_min_ppm - n_pad
                        && dn <= config.delta_n_max_ppm + n_pad)
                        .then_some((dh, dn))
                })
                .collect()
        })
        .collect();

    let eval_offset = |dh: f64, dn: f64| -> f64 {
        let mut total = 0.0;
        for cands in &cands_per_ref {
            let mut best = 0.0_f64;
            for &(cand_dh, cand_dn) in cands {
                let eh = dh - cand_dh;
                let en = dn - cand_dn;
                let k = (-eh * eh * inv_2sh2 - en * en * inv_2sn2).exp();
                if k > best {
                    best = k;
                }
            }
            total += best;
        }
        total
    };

    let step_h = config.coarse_step_h_ppm.max(1e-4);
    let step_n = config.coarse_step_n_ppm.max(1e-3);
    let nh_steps =
        (((config.delta_h_max_ppm - config.delta_h_min_ppm) / step_h).round() as usize).max(1);
    let nn_steps =
        (((config.delta_n_max_ppm - config.delta_n_min_ppm) / step_n).round() as usize).max(1);

    let mut best_dh = 0.0;
    let mut best_dn = 0.0;
    let mut best_score = -1.0;

    for j in 0..=nn_steps {
        let dn = config.delta_n_min_ppm + (j as f64) * step_n;
        for i in 0..=nh_steps {
            let dh = config.delta_h_min_ppm + (i as f64) * step_h;
            let s = eval_offset(dh, dn);
            if s > best_score {
                best_score = s;
                best_dh = dh;
                best_dn = dn;
            }
        }
    }

    // Fine 2D scan around the coarse winner before median refinement
    let fine_step_h = (step_h * 0.2).max(0.0005);
    let fine_step_n = (step_n * 0.2).max(0.004);
    let fine_center_h = best_dh;
    let fine_center_n = best_dn;
    for j in -6isize..=6 {
        let dn = (fine_center_n + (j as f64) * fine_step_n)
            .clamp(config.delta_n_min_ppm, config.delta_n_max_ppm);
        for i in -6isize..=6 {
            let dh = (fine_center_h + (i as f64) * fine_step_h)
                .clamp(config.delta_h_min_ppm, config.delta_h_max_ppm);
            let s = eval_offset(dh, dn);
            if s > best_score {
                best_score = s;
                best_dh = dh;
                best_dn = dn;
            }
        }
    }

    // Iterative median offset refinement over well-matched pairs
    for _ in 0..2 {
        let mut dhs = Vec::new();
        let mut dns = Vec::new();
        for rp in ref_peaks {
            let pred_h = rp.h_ppm + best_dh;
            let pred_n = rp.n_ppm + best_dn;
            let mut nearest: Option<&LocalMax2D> = None;
            let mut best_d2 = f64::INFINITY;
            for op in &obs_peaks {
                let eh = (op.h_ppm - pred_h) / 0.045;
                let en = (op.n_ppm - pred_n) / 0.35;
                let d2 = eh * eh + en * en;
                if d2 <= 1.0 && d2 < best_d2 {
                    best_d2 = d2;
                    nearest = Some(op);
                }
            }
            if let Some(op) = nearest {
                dhs.push(op.h_ppm - rp.h_ppm);
                dns.push(op.n_ppm - rp.n_ppm);
            }
        }
        if !dhs.is_empty() {
            best_dh = median_sorted_or_unsorted(&mut dhs);
            best_dn = median_sorted_or_unsorted(&mut dns);
        }
    }

    // Hungarian O(n^3) bipartite assignment with distance gate
    let n_ref = ref_peaks.len();
    let n_obs = obs_peaks.len();
    let gate_sq = config.match_gate_ppm.max(0.01).powi(2);
    let mut cost = vec![vec![gate_sq * 4.0; n_obs + n_ref]; n_ref];
    for r in 0..n_ref {
        let alpha = config.alpha_mode.alpha_for_residue(&ref_peaks[r].res_name);
        let pred_h = ref_peaks[r].h_ppm + best_dh;
        let pred_n = ref_peaks[r].n_ppm + best_dn;
        for c in 0..n_obs {
            let dh = obs_peaks[c].h_ppm - pred_h;
            let dn = obs_peaks[c].n_ppm - pred_n;
            cost[r][c] = dh * dh + (alpha * dn) * (alpha * dn);
        }
        cost[r][n_obs + r] = gate_sq;
    }

    let (assignment, _) = hungarian_min_cost_assignment(&cost)?;
    let mut used_obs = vec![false; n_obs];
    let mut entries = Vec::with_capacity(n_ref);

    for r in 0..n_ref {
        let col = assignment[r];
        let rp = &ref_peaks[r];
        let pred_h = rp.h_ppm + best_dh;
        let pred_n = rp.n_ppm + best_dn;
        if col < n_obs && cost[r][col] <= gate_sq {
            used_obs[col] = true;
            let op = obs_peaks[col];
            let rh = op.h_ppm - pred_h;
            let rn = op.n_ppm - pred_n;
            let comb = combined_amide_csp_with_mode(rh, rn, &rp.res_name, config.alpha_mode);
            entries.push(AlignedPeakEntry {
                seq_index: rp.seq_index,
                seq_id: rp.seq_id,
                res_name: rp.res_name.clone(),
                original_h_ppm: rp.h_ppm,
                original_n_ppm: rp.n_ppm,
                aligned_h_ppm: op.h_ppm,
                aligned_n_ppm: op.n_ppm,
                residual_h_ppm: rh,
                residual_n_ppm: rn,
                combined_residual_ppm: comb,
                intensity: op.intensity,
                snr: op.snr,
                matched: true,
                rescued_shoulder: false,
            });
        } else {
            entries.push(AlignedPeakEntry {
                seq_index: rp.seq_index,
                seq_id: rp.seq_id,
                res_name: rp.res_name.clone(),
                original_h_ppm: rp.h_ppm,
                original_n_ppm: rp.n_ppm,
                aligned_h_ppm: pred_h,
                aligned_n_ppm: pred_n,
                residual_h_ppm: 0.0,
                residual_n_ppm: 0.0,
                combined_residual_ppm: 0.0,
                intensity: 0.0,
                snr: 0.0,
                matched: false,
                rescued_shoulder: false,
            });
        }
    }

    // Sub-grid quadratic local-max / shoulder rescue on `Spectrum2D` for unmatched peaks
    let (h_ax, n_ax, transposed) = resolve_2d_hn_axes(spec);
    let nh = h_ax.size;
    let nn = n_ax.size;
    let max_abs = spec.max_abs() as f64;
    let rescue_thresh = if sigma_mad > 1e-12 {
        config.rescue_min_snr * sigma_mad
    } else {
        max_abs * 1e-4
    };

    if nh >= 3 && nn >= 3 && max_abs > 0.0 {
        let matched_grid_pts: Vec<(usize, usize)> = assignment
            .iter()
            .enumerate()
            .filter(|&(r, &col)| col < n_obs && cost[r][col] <= gate_sq)
            .map(|(_, &col)| (obs_peaks[col].ih, obs_peaks[col].in_idx))
            .collect();

        for (r, entry) in entries.iter_mut().enumerate() {
            if entry.matched {
                continue;
            }
            let pred_h = entry.original_h_ppm + best_dh;
            let pred_n = entry.original_n_ppm + best_dn;
            let alpha = config.alpha_mode.alpha_for_residue(&entry.res_name);

            let h0 = h_ax.ppm_to_index(pred_h + config.shoulder_rescue_radius_h_ppm);
            let h1 = h_ax.ppm_to_index(pred_h - config.shoulder_rescue_radius_h_ppm);
            let n0 = n_ax.ppm_to_index(pred_n + config.shoulder_rescue_radius_n_ppm);
            let n1 = n_ax.ppm_to_index(pred_n - config.shoulder_rescue_radius_n_ppm);

            let ih_lo = (h0.min(h1).floor() as isize).clamp(1, (nh - 2) as isize) as usize;
            let ih_hi = (h0.max(h1).ceil() as isize).clamp(1, (nh - 2) as isize) as usize;
            let in_lo = (n0.min(n1).floor() as isize).clamp(1, (nn - 2) as isize) as usize;
            let in_hi = (n0.max(n1).ceil() as isize).clamp(1, (nn - 2) as isize) as usize;

            let mut best_cand: Option<(f64, f64, f64, f64, f64)> = None; // (obj, h, n, val, snr)
            for in_idx in in_lo..=in_hi {
                for ih in ih_lo..=ih_hi {
                    if matched_grid_pts
                        .iter()
                        .any(|&(mh, mn)| mh.abs_diff(ih) <= 1 && mn.abs_diff(in_idx) <= 1)
                    {
                        continue;
                    }
                    let vc = get_2d_hn(spec, ih, in_idx, transposed);
                    if !vc.is_finite() || vc < rescue_thresh {
                        continue;
                    }
                    let vh_m = get_2d_hn(spec, ih - 1, in_idx, transposed);
                    let vh_p = get_2d_hn(spec, ih + 1, in_idx, transposed);
                    let vn_m = get_2d_hn(spec, ih, in_idx - 1, transposed);
                    let vn_p = get_2d_hn(spec, ih, in_idx + 1, transposed);
                    let conc_h = 2.0 * vc - vh_m - vh_p;
                    let conc_n = 2.0 * vc - vn_m - vn_p;
                    // Require local ridge/maximum concavity in at least one dimension (shoulder or weak peak)
                    if conc_h <= 0.0 && conc_n <= 0.0 {
                        continue;
                    }
                    let dh_sub = parabolic_subvoxel_offset(vh_m, vc, vh_p);
                    let dn_sub = parabolic_subvoxel_offset(vn_m, vc, vn_p);
                    let h_cand = h_ax.index_to_ppm(ih as f64 + dh_sub);
                    let n_cand = n_ax.index_to_ppm(in_idx as f64 + dn_sub);
                    let dist = (h_cand - pred_h).hypot(alpha * (n_cand - pred_n));
                    if dist > config.match_gate_ppm {
                        continue;
                    }
                    let snr = if sigma_mad > 1e-12 {
                        vc / sigma_mad
                    } else {
                        (vc / max_abs) * 1000.0
                    };
                    let obj = dist * dist - 1e-5 * snr.min(50.0);
                    if best_cand.is_none_or(|b| obj < b.0) {
                        best_cand = Some((obj, h_cand, n_cand, vc, snr));
                    }
                }
            }

            if let Some((_, h_c, n_c, vc, snr)) = best_cand {
                let rh = h_c - pred_h;
                let rn = n_c - pred_n;
                let comb = rh.hypot(alpha * rn);
                entry.aligned_h_ppm = h_c;
                entry.aligned_n_ppm = n_c;
                entry.residual_h_ppm = rh;
                entry.residual_n_ppm = rn;
                entry.combined_residual_ppm = comb;
                entry.intensity = vc;
                entry.snr = snr;
                entry.matched = true;
                entry.rescued_shoulder = true;
                let _ = r;
            }
        }
    }

    let mut matched_count = 0usize;
    let mut rescued_count = 0usize;
    let mut unmatched_count = 0usize;
    let mut sum_rh2 = 0.0;
    let mut sum_rn2 = 0.0;
    let mut sum_rc2 = 0.0;
    let mut res_h_list = Vec::new();
    let mut res_n_list = Vec::new();
    let mut aligned_peaks = Vec::new();

    for e in &entries {
        if e.matched {
            matched_count += 1;
            if e.rescued_shoulder {
                rescued_count += 1;
            }
            sum_rh2 += e.residual_h_ppm * e.residual_h_ppm;
            sum_rn2 += e.residual_n_ppm * e.residual_n_ppm;
            sum_rc2 += e.combined_residual_ppm * e.combined_residual_ppm;
            res_h_list.push(e.residual_h_ppm);
            res_n_list.push(e.residual_n_ppm);
            aligned_peaks.push(AssignedAmidePeak {
                seq_index: e.seq_index,
                seq_id: e.seq_id,
                res_name: e.res_name.clone(),
                h_ppm: e.aligned_h_ppm,
                n_ppm: e.aligned_n_ppm,
            });
        } else {
            unmatched_count += 1;
        }
    }

    let denom = matched_count.max(1) as f64;
    Ok(Alignment2DReport {
        delta_h_ppm: best_dh,
        delta_n_ppm: best_dn,
        matched_count,
        rescued_count,
        unmatched_count,
        rms_residual_h_ppm: (sum_rh2 / denom).sqrt(),
        rms_residual_n_ppm: (sum_rn2 / denom).sqrt(),
        rms_combined_residual_ppm: (sum_rc2 / denom).sqrt(),
        median_residual_h_ppm: median_sorted_or_unsorted(&mut res_h_list),
        median_residual_n_ppm: median_sorted_or_unsorted(&mut res_n_list),
        noise_mad: sigma_mad,
        entries,
        aligned_peaks,
    })
}

// ============================================================================
// 7. Folded-Core Intensity Normalization (NC_proc / Receiver-Gain Correction)
// ============================================================================

/// Output of [`normalize_2d_spectra_by_folded_core`].
#[derive(Clone, Debug)]
pub struct FoldedCoreNormalizationResult {
    /// Multiplicative factor applied to each spectrum (`normalized = raw * factor`, `scale_factors[0] == 1.0`).
    pub scale_factors: Vec<f64>,
    /// Measured median unperturbed core intensity ratio `I_k / I_0` prior to inversion (`raw_core_ratios[0] == 1.0`).
    pub raw_core_ratios: Vec<f64>,
    /// Number of high-SNR core peaks used to estimate the scale ratio for each spectrum.
    pub n_core_peaks_used: Vec<usize>,
    /// Normalized copies of the input spectra scaled onto `spectra[0]`'s intensity frame.
    pub normalized_spectra: Vec<Spectrum2D>,
}

fn sample_2d_peak_intensity(
    spec: &Spectrum2D,
    h_ppm: f64,
    n_ppm: f64,
    tol_h_ppm: f64,
    tol_n_ppm: f64,
) -> f64 {
    let (h_ax, n_ax, transposed) = resolve_2d_hn_axes(spec);
    let nh = h_ax.size;
    let nn = n_ax.size;
    if nh == 0 || nn == 0 || spec.data.len() < spec.nx() * spec.ny() {
        return 0.0;
    }
    let ch = (h_ax.ppm_to_index(h_ppm).round() as isize).clamp(0, (nh - 1) as isize) as usize;
    let cn = (n_ax.ppm_to_index(n_ppm).round() as isize).clamp(0, (nn - 1) as isize) as usize;

    let h0 = h_ax.ppm_to_index(h_ppm + tol_h_ppm);
    let h1 = h_ax.ppm_to_index(h_ppm - tol_h_ppm);
    let n0 = n_ax.ppm_to_index(n_ppm + tol_n_ppm);
    let n1 = n_ax.ppm_to_index(n_ppm - tol_n_ppm);

    let ih_lo =
        ((h0.min(h1).floor() as isize).min(ch as isize)).clamp(0, (nh - 1) as isize) as usize;
    let ih_hi =
        ((h0.max(h1).ceil() as isize).max(ch as isize)).clamp(0, (nh - 1) as isize) as usize;
    let in_lo =
        ((n0.min(n1).floor() as isize).min(cn as isize)).clamp(0, (nn - 1) as isize) as usize;
    let in_hi =
        ((n0.max(n1).ceil() as isize).max(cn as isize)).clamp(0, (nn - 1) as isize) as usize;

    let mut best = 0.0_f64;
    for in_idx in in_lo..=in_hi {
        for ih in ih_lo..=ih_hi {
            let v = get_2d_hn(spec, ih, in_idx, transposed);
            if v.is_finite() && v > best {
                best = v;
            }
        }
    }
    best
}

fn locate_ref_peak_coord(
    spec: &Spectrum2D,
    h_ppm: f64,
    n_ppm: f64,
    tol_h_ppm: f64,
    tol_n_ppm: f64,
) -> (f64, f64) {
    let (h_ax, n_ax, transposed) = resolve_2d_hn_axes(spec);
    let nh = h_ax.size;
    let nn = n_ax.size;
    if nh < 3 || nn < 3 || spec.data.len() < spec.nx() * spec.ny() {
        return (h_ppm, n_ppm);
    }
    let ch = (h_ax.ppm_to_index(h_ppm).round() as isize).clamp(0, (nh - 1) as isize) as usize;
    let cn = (n_ax.ppm_to_index(n_ppm).round() as isize).clamp(0, (nn - 1) as isize) as usize;
    let h0 = h_ax.ppm_to_index(h_ppm + tol_h_ppm);
    let h1 = h_ax.ppm_to_index(h_ppm - tol_h_ppm);
    let n0 = n_ax.ppm_to_index(n_ppm + tol_n_ppm);
    let n1 = n_ax.ppm_to_index(n_ppm - tol_n_ppm);
    let ih_lo =
        ((h0.min(h1).floor() as isize).min(ch as isize)).clamp(0, (nh - 1) as isize) as usize;
    let ih_hi =
        ((h0.max(h1).ceil() as isize).max(ch as isize)).clamp(0, (nh - 1) as isize) as usize;
    let in_lo =
        ((n0.min(n1).floor() as isize).min(cn as isize)).clamp(0, (nn - 1) as isize) as usize;
    let in_hi =
        ((n0.max(n1).ceil() as isize).max(cn as isize)).clamp(0, (nn - 1) as isize) as usize;

    let mut best_ih = ch;
    let mut best_in = cn;
    let mut best_v = f64::NEG_INFINITY;
    for in_idx in in_lo..=in_hi {
        for ih in ih_lo..=ih_hi {
            let v = get_2d_hn(spec, ih, in_idx, transposed);
            if v.is_finite() && v > best_v {
                best_v = v;
                best_ih = ih;
                best_in = in_idx;
            }
        }
    }
    if best_ih > 0 && best_ih + 1 < nh && best_in > 0 && best_in + 1 < nn && best_v.is_finite() {
        let dh = parabolic_subvoxel_offset(
            get_2d_hn(spec, best_ih - 1, best_in, transposed),
            best_v,
            get_2d_hn(spec, best_ih + 1, best_in, transposed),
        );
        let dn = parabolic_subvoxel_offset(
            get_2d_hn(spec, best_ih, best_in - 1, transposed),
            best_v,
            get_2d_hn(spec, best_ih, best_in + 1, transposed),
        );
        (
            h_ax.index_to_ppm(best_ih as f64 + dh),
            n_ax.index_to_ppm(best_in as f64 + dn),
        )
    } else {
        (
            h_ax.index_to_ppm(best_ih as f64),
            n_ax.index_to_ppm(best_in as f64),
        )
    }
}

fn sample_2d_bilinear(spec: &Spectrum2D, h_ppm: f64, n_ppm: f64) -> f64 {
    let (h_ax, n_ax, transposed) = resolve_2d_hn_axes(spec);
    let nh = h_ax.size;
    let nn = n_ax.size;
    if nh == 0 || nn == 0 || spec.data.len() < spec.nx() * spec.ny() {
        return 0.0;
    }
    let fh = h_ax.ppm_to_index(h_ppm).clamp(0.0, (nh - 1) as f64);
    let fn_idx = n_ax.ppm_to_index(n_ppm).clamp(0.0, (nn - 1) as f64);
    let ih0 = (fh.floor() as usize).min(nh.saturating_sub(1));
    let in0 = (fn_idx.floor() as usize).min(nn.saturating_sub(1));
    let ih1 = (ih0 + 1).min(nh - 1);
    let in1 = (in0 + 1).min(nn - 1);
    let wh = fh - ih0 as f64;
    let wn = fn_idx - in0 as f64;
    let v00 = get_2d_hn(spec, ih0, in0, transposed);
    let v10 = get_2d_hn(spec, ih1, in0, transposed);
    let v01 = get_2d_hn(spec, ih0, in1, transposed);
    let v11 = get_2d_hn(spec, ih1, in1, transposed);
    let val = (1.0 - wh) * (1.0 - wn) * v00
        + wh * (1.0 - wn) * v10
        + (1.0 - wh) * wn * v01
        + wh * wn * v11;
    if val.is_finite() {
        val
    } else {
        0.0
    }
}

/// Normalize a 2D spectrum series onto `spectra[0]`'s intensity scale using median intensity ratios
/// over unperturbed high-SNR "folded core" peaks (correcting Bruker `NC_proc` exponent and
/// receiver-gain / scan-count scaling differences across acquisitions).
pub fn normalize_2d_spectra_by_folded_core(
    spectra: &[Spectrum2D],
    reference_peaks: Option<&[AssignedAmidePeak]>,
    min_snr: f64,
) -> Result<FoldedCoreNormalizationResult, String> {
    if spectra.is_empty() {
        return Err(
            "normalize_2d_spectra_by_folded_core requires at least one spectrum".to_string(),
        );
    }

    let ref_spec = &spectra[0];
    let sigma_0 = estimate_2d_noise_mad(ref_spec);
    let tol_h = 0.015_f64;
    let tol_n = 0.12_f64;

    let mut core_coords: Vec<(f64, f64, f64)> = Vec::new();
    if let Some(peaks) = reference_peaks.filter(|p| !p.is_empty()) {
        for pk in peaks {
            let i0 = sample_2d_peak_intensity(ref_spec, pk.h_ppm, pk.n_ppm, tol_h, tol_n);
            let passes = if sigma_0 > 1e-12 {
                i0 >= min_snr * sigma_0
            } else {
                i0 > 0.0
            };
            if passes {
                core_coords.push((pk.h_ppm, pk.n_ppm, i0));
            }
        }
    }
    if core_coords.is_empty() {
        let (_, picked) = extract_2d_local_maxima(ref_spec, min_snr.max(8.0), true);
        let fallback = if picked.is_empty() {
            extract_2d_local_maxima(ref_spec, min_snr, true).1
        } else {
            picked
        };
        for pk in fallback {
            core_coords.push((pk.h_ppm, pk.n_ppm, pk.intensity));
        }
    }

    let mut scale_factors = Vec::with_capacity(spectra.len());
    let mut raw_core_ratios = Vec::with_capacity(spectra.len());
    let mut n_core_peaks_used = Vec::with_capacity(spectra.len());
    let mut normalized_spectra = Vec::with_capacity(spectra.len());

    scale_factors.push(1.0);
    raw_core_ratios.push(1.0);
    n_core_peaks_used.push(core_coords.len());
    normalized_spectra.push(ref_spec.clone());

    for spec_k in &spectra[1..] {
        let sigma_k = estimate_2d_noise_mad(spec_k);
        let mut ratios: Vec<f64> = core_coords
            .iter()
            .filter_map(|&(h, n, i0)| {
                let ik = sample_2d_peak_intensity(spec_k, h, n, tol_h, tol_n);
                let ok = if sigma_k > 1e-12 {
                    ik >= min_snr * sigma_k
                } else {
                    ik > 0.0
                };
                (ok && i0 > 0.0).then_some(ik / i0)
            })
            .collect();

        let (ratio_k, used_k) = if ratios.len() >= 2 {
            ratios.sort_by(|a, b| a.total_cmp(b));
            // Anchor to unperturbed surviving reference peaks (top quintile on larger sets >=16,
            // immune even when >60% of a covalent/allosteric core attenuates).
            let upper_start = if ratios.len() >= 16 {
                (ratios.len() * 4) / 5
            } else {
                ratios.len() / 2
            };
            let mut upper = ratios[upper_start..].to_vec();
            let s_init = median_sorted_or_unsorted(&mut upper);
            let mut inliers: Vec<f64> = ratios
                .iter()
                .copied()
                .filter(|&r| r >= 0.65 * s_init && r <= 1.35 * s_init)
                .collect();
            if inliers.len() >= 3 {
                let cnt = inliers.len();
                (median_sorted_or_unsorted(&mut inliers), cnt)
            } else {
                (s_init, upper.len())
            }
        } else if sigma_0 > 1e-12 && sigma_k > 1e-12 {
            (sigma_k / sigma_0, 0)
        } else {
            (1.0, 0)
        };

        let safe_ratio = if ratio_k.is_finite() && ratio_k > 1e-12 {
            ratio_k
        } else {
            1.0
        };
        let scale_k = 1.0 / safe_ratio;
        let mut scaled = spec_k.clone();
        for v in &mut scaled.data {
            *v = ((*v as f64) * scale_k) as f32;
        }
        scale_factors.push(scale_k);
        raw_core_ratios.push(safe_ratio);
        n_core_peaks_used.push(used_k);
        normalized_spectra.push(scaled);
    }

    Ok(FoldedCoreNormalizationResult {
        scale_factors,
        raw_core_ratios,
        n_core_peaks_used,
        normalized_spectra,
    })
}

// ============================================================================
// 8. Unified Fast + Slow/Intermediate Ligand Series & Quadratic Kd Engine
// ============================================================================

/// Chemical exchange regime selection for 2D ligand-binding series analysis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExchangeMode {
    /// Automatically classify dominant regime (`Fast` vs `Slow`) from trajectory migration vs
    /// apo intensity depletion and emerging bound peaks.
    #[default]
    Auto,
    /// Fast-exchange chemical shift trajectory tracking (`CSP`) and `K_d` fitting.
    Fast,
    /// Slow-exchange apo peak retention (`I_k / I_0`), unattributed bound-peak CSP (`min_bound_csp_ppm`),
    /// and `1:1` quadratic `K_d` fitting on apo depletion and bound-peak growth.
    Slow,
}

impl ExchangeMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Fast => "fast",
            Self::Slow => "slow",
        }
    }
}

/// One ordered 2D spectrum condition in a ligand screening or titration series (`conditions[0]` = apo).
#[derive(Clone, Debug)]
pub struct LigandSeriesCondition {
    pub label: String,
    pub spectrum: Spectrum2D,
    /// Total protein concentration `[P]_t` (`uM`) at this condition.
    pub protein_conc_um: f64,
    /// Total ligand concentration `[L]_t` (`uM`) at this condition (`0.0` for apo).
    pub ligand_conc_um: f64,
}

/// Configuration for [`analyze_2d_ligand_series`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LigandSeriesConfig {
    pub alpha_mode: CspAlphaMode,
    pub exchange_mode: ExchangeMode,
    pub align_to_apo_spectrum: bool,
    pub alignment: Alignment2DConfig,
    pub normalize_folded_core: bool,
    /// Minimum apo SNR (`I_0 / sigma_0`) below which slow-exchange `I_k/I_0` sets `low_snr = true`.
    pub min_apo_snr: f64,
    /// Minimum SNR for unattributed new bound peaks in slow exchange (default `9.0`).
    pub bound_peak_min_snr: f64,
    /// Combined CSP radius (`ppm`) within which a peak in condition `k` is attributed to an apo site.
    pub apo_unperturbed_gate_ppm: f64,
    /// Maximum CSP radius (`ppm`) when pairing attenuated residues to emerging slow-exchange bound peaks.
    pub max_bound_search_csp_ppm: f64,
    pub max_step_csp_ppm: f64,
    pub collinearity_penalty: f64,
    pub csp_sigma_ppm: f64,
    /// Assumed fractional intensity uncertainty for slow-exchange depletion/growth `K_d` chi-square & MC.
    pub fraction_sigma: f64,
    pub n_mc: usize,
    pub mc_seed: u64,
}

impl Default for LigandSeriesConfig {
    fn default() -> Self {
        Self {
            alpha_mode: CspAlphaMode::Williamson,
            exchange_mode: ExchangeMode::Auto,
            align_to_apo_spectrum: false,
            alignment: Alignment2DConfig::default(),
            normalize_folded_core: false,
            min_apo_snr: 5.0,
            bound_peak_min_snr: 9.0,
            apo_unperturbed_gate_ppm: 0.035,
            max_bound_search_csp_ppm: 0.85,
            max_step_csp_ppm: 0.45,
            collinearity_penalty: 0.35,
            csp_sigma_ppm: 0.004,
            fraction_sigma: 0.035,
            n_mc: 300,
            mc_seed: 20262804,
        }
    }
}

/// Global `1:1` tight-binding `K_d` fit summary for slow-exchange intensity observables.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SlowExchangeKdFit {
    pub kd_um: f64,
    pub kd_sd_um: f64,
    pub kd_ci95_low_um: f64,
    pub kd_ci95_high_um: f64,
    pub naive_mm_kd_um: f64,
    pub chi2: f64,
    pub n_residues: usize,
    pub observable: String,
}

/// Per-residue fast/slow exchange summary across a 2D ligand series.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResidueLigandSeriesEntry {
    pub seq_index: usize,
    pub seq_id: i32,
    pub res_name: String,
    pub apo_h_ppm: f64,
    pub apo_n_ppm: f64,
    pub apo_intensity: f64,
    pub apo_snr: f64,
    pub low_snr: bool,
    pub fast_csp_ppm: f64,
    pub apo_retention_min: Option<f64>,
    pub apo_retention_last: Option<f64>,
    pub apo_retention_by_step: Vec<Option<f64>>,
    pub apo_depletion_max: Option<f64>,
    pub min_bound_csp_ppm: Option<f64>,
    pub matched_bound_peak: Option<(f64, f64)>,
    pub bound_intensity_by_step: Vec<f64>,
    pub bound_growth_by_step: Vec<Option<f64>>,
    pub effective_csp_ppm: f64,
    pub significant_binding_site: bool,
    pub residue_kd_um: Option<f64>,
    pub fast_trajectory: Option<ResidueCspTrajectory>,
}

/// Complete unified fast + slow-exchange 2D ligand-binding series analysis output.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LigandSeriesAnalysisResult {
    pub resolved_mode: ExchangeMode,
    pub alpha_mode: CspAlphaMode,
    pub condition_labels: Vec<String>,
    pub protein_concs_um: Vec<f64>,
    pub ligand_concs_um: Vec<f64>,
    pub noise_mad_by_step: Vec<f64>,
    pub scale_factors: Vec<f64>,
    pub raw_core_ratios: Vec<f64>,
    pub apo_alignment: Option<Alignment2DReport>,
    pub thresholds: TrimmedCspThresholds,
    pub fast_kd_fit: Option<CspGlobalFitResult>,
    pub apo_depletion_kd_fit: Option<SlowExchangeKdFit>,
    pub bound_growth_kd_fit: Option<SlowExchangeKdFit>,
    pub primary_kd_um: Option<f64>,
    pub primary_kd_sd_um: Option<f64>,
    pub primary_kd_ci95_um: Option<(f64, f64)>,
    pub residues: Vec<ResidueLigandSeriesEntry>,
    /// `(seq_id, effective_csp_ppm)` vector ready for 3D PDB pocket mapping.
    pub scores_3d: Vec<(i32, f64)>,
    /// `(seq_id, 1.0 - apo_retention_last)` attenuation vector for slow-exchange 3D mapping.
    pub depletion_scores_3d: Vec<(i32, f64)>,
    pub warnings: Vec<String>,
}

fn fit_slow_fraction_curves_with_mc(
    curves: &[Vec<(f64, f64, f64)>],
    sigma: f64,
    n_mc: usize,
    mc_seed: u64,
    observable: &str,
) -> Option<SlowExchangeKdFit> {
    if curves.is_empty() {
        return None;
    }
    let refs: Vec<&[(f64, f64, f64)]> = curves.iter().map(Vec::as_slice).collect();
    let (kd_um, dmax_vec, chi2) = fit_quadratic_tight_binding_varpro(&refs, sigma);
    let (naive_mm_kd_um, _, _) = fit_naive_michaelis_menten_kd(&refs, sigma);

    let mut rng = Rng::new(mc_seed);
    let mut mc_kds = Vec::with_capacity(n_mc);
    for _ in 0..n_mc {
        let mut syn = Vec::with_capacity(curves.len());
        for (ci, c) in curves.iter().enumerate() {
            let amp = dmax_vec[ci];
            let sc: Vec<(f64, f64, f64)> = c
                .iter()
                .map(|&(p_t, l_t, _)| {
                    if l_t <= 0.0 {
                        (p_t, l_t, 0.0)
                    } else {
                        let yt = amp * quadratic_bound_fraction(p_t, l_t, kd_um);
                        (p_t, l_t, (yt + rng.normal(0.0, sigma)).clamp(0.0, 1.5))
                    }
                })
                .collect();
            syn.push(sc);
        }
        let srefs: Vec<&[(f64, f64, f64)]> = syn.iter().map(Vec::as_slice).collect();
        let (k_mc, _, _) = fit_quadratic_tight_binding_varpro(&srefs, sigma);
        mc_kds.push(k_mc);
    }
    let (kd_sd_um, kd_ci95_low_um, kd_ci95_high_um) = summarize_mc_samples(&mut mc_kds, kd_um);

    Some(SlowExchangeKdFit {
        kd_um,
        kd_sd_um,
        kd_ci95_low_um,
        kd_ci95_high_um,
        naive_mm_kd_um,
        chi2,
        n_residues: curves.len(),
        observable: observable.to_string(),
    })
}

/// Analyze an ordered 2D ligand-binding series (`conditions[0]` = apo reference) across both
/// fast-exchange peak shifts (`CSP`) and slow-exchange apo depletion / emerging bound peaks (`I_k / I_0`,
/// `min_bound_csp_ppm`), optionally performing TROSY/HSQC alignment and folded-core intensity normalization.
pub fn analyze_2d_ligand_series(
    apo_peaks_in: &[AssignedAmidePeak],
    conditions: &[LigandSeriesCondition],
    config: &LigandSeriesConfig,
) -> Result<LigandSeriesAnalysisResult, String> {
    if apo_peaks_in.is_empty() {
        return Err("analyze_2d_ligand_series requires at least one assigned apo peak".to_string());
    }
    if conditions.len() < 2 {
        return Err(
            "analyze_2d_ligand_series requires at least 2 conditions (apo + >= 1 ligand/comparison spectrum)"
                .to_string(),
        );
    }

    let mut warnings = Vec::new();
    let (apo_peaks, apo_alignment) = if config.align_to_apo_spectrum {
        let mut acfg = config.alignment.clone();
        acfg.alpha_mode = config.alpha_mode;
        let rep = align_peak_list_to_2d_spectrum(apo_peaks_in, &conditions[0].spectrum, &acfg)?;
        if rep.aligned_peaks.is_empty() {
            return Err("apo 2D spectrum alignment matched 0 peaks".to_string());
        }
        if rep.unmatched_count > 0 {
            warnings.push(format!(
                "apo alignment matched {}/{} peaks ({} rescued shoulders, {} unmatched)",
                rep.matched_count,
                apo_peaks_in.len(),
                rep.rescued_count,
                rep.unmatched_count
            ));
        }
        (rep.aligned_peaks.clone(), Some(rep))
    } else {
        (apo_peaks_in.to_vec(), None)
    };

    let raw_spectra: Vec<Spectrum2D> = conditions.iter().map(|c| c.spectrum.clone()).collect();
    let (spectra, scale_factors, raw_core_ratios) = if config.normalize_folded_core {
        let norm = normalize_2d_spectra_by_folded_core(
            &raw_spectra,
            Some(&apo_peaks),
            config.min_apo_snr,
        )?;
        (
            norm.normalized_spectra,
            norm.scale_factors,
            norm.raw_core_ratios,
        )
    } else {
        let n = raw_spectra.len();
        (raw_spectra, vec![1.0; n], vec![1.0; n])
    };

    let n_cond = conditions.len();
    let n_res = apo_peaks.len();
    let noise_mad_by_step: Vec<f64> = spectra.iter().map(estimate_2d_noise_mad).collect();
    let sigma_0 = noise_mad_by_step[0];

    let tol_h = 0.012_f64;
    let tol_n = 0.10_f64;
    let mut apo_intensities_by_res: Vec<Vec<f64>> = vec![Vec::with_capacity(n_cond); n_res];
    let mut retentions_by_res: Vec<Vec<Option<f64>>> = vec![Vec::with_capacity(n_cond); n_res];
    let mut apo_snr_by_res = Vec::with_capacity(n_res);
    let mut low_snr_by_res = Vec::with_capacity(n_res);

    for (r, ap) in apo_peaks.iter().enumerate() {
        let (apo_h_ref, apo_n_ref) =
            locate_ref_peak_coord(&spectra[0], ap.h_ppm, ap.n_ppm, tol_h, tol_n);
        let i0 = sample_2d_bilinear(&spectra[0], apo_h_ref, apo_n_ref).max(0.0);
        let snr0 = if sigma_0 > 1e-12 {
            i0 / sigma_0
        } else if i0 > 0.0 {
            1.0e6
        } else {
            0.0
        };
        let is_low = if sigma_0 > 1e-12 {
            i0 < config.min_apo_snr * sigma_0
        } else {
            i0 <= 0.0
        };
        apo_snr_by_res.push(snr0);
        low_snr_by_res.push(is_low);

        for s in &spectra {
            // Evaluate at fixed sub-grid apo coordinate to avoid extreme-value `max` noise bias.
            let ik = sample_2d_bilinear(s, apo_h_ref, apo_n_ref).max(0.0);
            apo_intensities_by_res[r].push(ik);
            if is_low || i0 <= 0.0 {
                retentions_by_res[r].push(None);
            } else {
                retentions_by_res[r].push(Some((ik / i0).max(0.0)));
            }
        }
    }

    // Determine whether real ligand concentrations were provided (`>= 1` step > 0)
    let has_positive_ligand_concs = conditions[1..].iter().any(|c| c.ligand_conc_um > 1e-12);
    let mut distinct_pos_concs: Vec<f64> = conditions[1..]
        .iter()
        .filter_map(|c| (c.ligand_conc_um > 1e-12).then_some(c.ligand_conc_um))
        .collect();
    distinct_pos_concs.sort_by(|a, b| a.total_cmp(b));
    distinct_pos_concs.dedup_by(|a, b| (*a - *b).abs() <= 1e-9);
    let can_fit_kd = conditions.len() >= 3 && distinct_pos_concs.len() >= 2;

    // Pick 2D peaks on conditions 1.. for both fast-exchange trajectory tracking and bound-peak search
    let mut picked_fast_by_cond: Vec<Vec<LocalMax2D>> = Vec::with_capacity(n_cond);
    for (k, spec) in spectra.iter().enumerate() {
        if k == 0 {
            picked_fast_by_cond.push(Vec::new());
        } else {
            let (_, pks) = extract_2d_local_maxima(spec, config.min_apo_snr, true);
            picked_fast_by_cond.push(pks);
        }
    }

    let track_steps: Vec<UnassignedTitrationStep> = (1..n_cond)
        .map(|k| {
            let l_conc = if has_positive_ligand_concs {
                conditions[k].ligand_conc_um
            } else {
                k as f64
            };
            UnassignedTitrationStep {
                label: conditions[k].label.clone(),
                protein_conc_um: conditions[k].protein_conc_um,
                ligand_conc_um: l_conc,
                peaks: picked_fast_by_cond[k]
                    .iter()
                    .map(|p| UnassignedHsqcPeak {
                        h_ppm: p.h_ppm,
                        n_ppm: p.n_ppm,
                    })
                    .collect(),
            }
        })
        .collect();

    let csp_cfg = CspAnalysisConfig {
        max_step_csp_ppm: config.max_step_csp_ppm,
        collinearity_penalty: config.collinearity_penalty,
        csp_sigma_ppm: config.csp_sigma_ppm,
        n_mc: config.n_mc,
        mc_seed: config.mc_seed,
    };
    let fast_trajectories = track_titration_trajectories_with_alpha_mode(
        &apo_peaks,
        &track_steps,
        &csp_cfg,
        config.alpha_mode,
    )?;

    // Slow-exchange unattributed new bound-peak detection on the highest-ligand (or last) spectrum
    let k_ref = (1..n_cond)
        .max_by(|&a, &b| {
            conditions[a]
                .ligand_conc_um
                .total_cmp(&conditions[b].ligand_conc_um)
                .then_with(|| a.cmp(&b))
        })
        .unwrap_or(n_cond - 1);

    let (_, ref_high_snr_peaks) =
        extract_2d_local_maxima(&spectra[k_ref], config.bound_peak_min_snr, true);

    // Attribute peaks in `k_ref` that remain close to any apo peak via Hungarian matching
    let unattributed_bound_peaks: Vec<LocalMax2D> = if ref_high_snr_peaks.is_empty() {
        Vec::new()
    } else {
        let n_pk = ref_high_snr_peaks.len();
        let gate_sq = config.apo_unperturbed_gate_ppm.max(0.01).powi(2);
        let mut cost = vec![vec![gate_sq * 4.0; n_pk + n_res]; n_res];
        for r in 0..n_res {
            let alpha = config.alpha_mode.alpha_for_residue(&apo_peaks[r].res_name);
            for c in 0..n_pk {
                let dh = ref_high_snr_peaks[c].h_ppm - apo_peaks[r].h_ppm;
                let dn = ref_high_snr_peaks[c].n_ppm - apo_peaks[r].n_ppm;
                cost[r][c] = dh * dh + (alpha * dn) * (alpha * dn);
            }
            cost[r][n_pk + r] = gate_sq;
        }
        let (assign, _) = hungarian_min_cost_assignment(&cost)?;
        let mut attributed = vec![false; n_pk];
        for (r, &col) in assign.iter().enumerate() {
            if col < n_pk && cost[r][col] <= gate_sq {
                attributed[col] = true;
            }
        }
        // Also avoid misclassifying residual peaks sitting directly on top of any apo coordinate
        for (c, pk) in ref_high_snr_peaks.iter().enumerate() {
            if !attributed[c]
                && apo_peaks.iter().any(|ap| {
                    let alpha = config.alpha_mode.alpha_for_residue(&ap.res_name);
                    (pk.h_ppm - ap.h_ppm).hypot(alpha * (pk.n_ppm - ap.n_ppm))
                        <= 0.65 * config.apo_unperturbed_gate_ppm
                })
            {
                attributed[c] = true;
            }
        }
        ref_high_snr_peaks
            .into_iter()
            .enumerate()
            .filter_map(|(c, pk)| (!attributed[c]).then_some(pk))
            .collect()
    };

    // Pair attenuated residues (`apo_depletion_max >= 0.20`) with unattributed bound peaks via Hungarian
    let mut matched_bound_by_res: Vec<Option<LocalMax2D>> = vec![None; n_res];
    let mut min_bound_csp_by_res: Vec<Option<f64>> = vec![None; n_res];
    let attenuated_indices: Vec<usize> = (0..n_res)
        .filter(|&r| {
            !low_snr_by_res[r]
                && retentions_by_res[r][1..]
                    .iter()
                    .flatten()
                    .copied()
                    .fold(1.0_f64, f64::min)
                    <= 0.80
        })
        .collect();

    if !attenuated_indices.is_empty() && !unattributed_bound_peaks.is_empty() {
        let n_att = attenuated_indices.len();
        let n_ub = unattributed_bound_peaks.len();
        let bound_gate_sq = config.max_bound_search_csp_ppm.max(0.1).powi(2);
        let mut cost = vec![vec![bound_gate_sq * 4.0; n_ub + n_att]; n_att];

        for (ai, &r) in attenuated_indices.iter().enumerate() {
            let ap = &apo_peaks[r];
            let mut nearest_d = f64::INFINITY;
            for (bi, bp) in unattributed_bound_peaks.iter().enumerate() {
                let d = combined_amide_csp_with_mode(
                    bp.h_ppm - ap.h_ppm,
                    bp.n_ppm - ap.n_ppm,
                    &ap.res_name,
                    config.alpha_mode,
                );
                if d < nearest_d {
                    nearest_d = d;
                }
                cost[ai][bi] = d * d;
            }
            cost[ai][n_ub + ai] = bound_gate_sq;
            if nearest_d.is_finite() {
                min_bound_csp_by_res[r] = Some(nearest_d);
            }
        }

        let (b_assign, _) = hungarian_min_cost_assignment(&cost)?;
        for (ai, &col) in b_assign.iter().enumerate() {
            let r = attenuated_indices[ai];
            if col < n_ub && cost[ai][col] <= bound_gate_sq {
                let bp = unattributed_bound_peaks[col];
                matched_bound_by_res[r] = Some(bp);
                let d = combined_amide_csp_with_mode(
                    bp.h_ppm - apo_peaks[r].h_ppm,
                    bp.n_ppm - apo_peaks[r].n_ppm,
                    &apo_peaks[r].res_name,
                    config.alpha_mode,
                );
                min_bound_csp_by_res[r] = Some(d);
            }
        }
    }

    // Track bound-peak intensities across all steps `0..n_cond`
    let mut bound_intensities_by_res = vec![vec![0.0_f64; n_cond]; n_res];
    let mut bound_growth_by_res = vec![vec![None; n_cond]; n_res];
    for r in 0..n_res {
        if let Some(bp) = matched_bound_by_res[r] {
            let mut max_b = 0.0_f64;
            for (k, s) in spectra.iter().enumerate() {
                let val = sample_2d_bilinear(s, bp.h_ppm, bp.n_ppm).max(0.0);
                bound_intensities_by_res[r][k] = val;
                if k >= 1 && val > max_b {
                    max_b = val;
                }
            }
            if max_b > 0.0 {
                for k in 0..n_cond {
                    bound_growth_by_res[r][k] =
                        Some((bound_intensities_by_res[r][k] / max_b).clamp(0.0, 1.5));
                }
            }
        }
    }

    // Decide resolved exchange mode (`Fast` vs `Slow`) when `ExchangeMode::Auto`
    let mut n_fast_shifters = 0usize;
    let mut n_slow_depleters = 0usize;
    let mut n_attenuated_in_fast = 0usize;

    for r in 0..n_res {
        let traj = &fast_trajectories[r];
        let matched_pts: Vec<_> = traj
            .points
            .iter()
            .skip(1)
            .filter_map(|p| Some((p.matched_peak?, p.csp_ppm?)))
            .collect();
        let n_pos_steps = n_cond.saturating_sub(1).max(1);
        let smooth_intermediate = n_cond >= 3
            && matched_pts.len() >= n_pos_steps.div_ceil(2)
            && matched_pts
                .iter()
                .any(|&(_, c)| c >= 0.015 && (traj.max_observed_csp_ppm - c).abs() >= 0.015);
        let tracked_retention_ok = if !low_snr_by_res[r] && apo_intensities_by_res[r][0] > 0.0 {
            let mut sum_ratio = 0.0;
            let mut cnt = 0usize;
            for (k, pt) in traj.points.iter().skip(1).enumerate() {
                if let Some((mh, mn)) = pt.matched_peak {
                    let ik = sample_2d_peak_intensity(&spectra[k + 1], mh, mn, tol_h, tol_n);
                    sum_ratio += ik / apo_intensities_by_res[r][0];
                    cnt += 1;
                }
            }
            cnt > 0 && (sum_ratio / cnt as f64) >= 0.45
        } else {
            false
        };

        let ret_last = retentions_by_res[r].last().copied().flatten();
        let ret_min = retentions_by_res[r][1..]
            .iter()
            .flatten()
            .copied()
            .reduce(f64::min);

        if traj.max_observed_csp_ppm >= 0.025
            && (smooth_intermediate || n_cond == 2)
            && tracked_retention_ok
        {
            n_fast_shifters += 1;
            if ret_min.is_some_and(|v| v < 0.50) && !smooth_intermediate {
                n_attenuated_in_fast += 1;
            }
        } else if !low_snr_by_res[r]
            && (ret_last.is_some_and(|v| v <= 0.68) || ret_min.is_some_and(|v| v <= 0.65))
        {
            // Check whether intermediate points sat near apo (slow) rather than migrating smoothly
            let intermediate_stuck_near_apo = matched_pts.is_empty()
                || matched_pts.iter().all(|&(_, c)| c < 0.025)
                || min_bound_csp_by_res[r].is_some();
            if intermediate_stuck_near_apo {
                n_slow_depleters += 1;
                if traj.max_observed_csp_ppm >= 0.025 {
                    n_attenuated_in_fast += 1;
                }
            }
        }
    }

    let resolved_mode = match config.exchange_mode {
        ExchangeMode::Fast => ExchangeMode::Fast,
        ExchangeMode::Slow => ExchangeMode::Slow,
        ExchangeMode::Auto => {
            if n_slow_depleters > 0 && (n_slow_depleters >= n_fast_shifters || n_fast_shifters < 2)
            {
                ExchangeMode::Slow
            } else {
                ExchangeMode::Fast
            }
        }
    };

    if resolved_mode == ExchangeMode::Fast && (n_slow_depleters > 0 || n_attenuated_in_fast > 0) {
        warnings.push(format!(
            "Exchange-regime note (|Delta_omega|/k_ex): {} residue(s) show strong apo intensity attenuation (< 50-65% retention) consistent with intermediate/slow exchange; inspect --mode slow or coupled 2D lineshape analysis.",
            n_slow_depleters.max(n_attenuated_in_fast)
        ));
    }

    // Fit Fast-exchange Kd (when `can_fit_kd`)
    let fast_kd_fit = if can_fit_kd {
        match fit_csp_global_kd(&fast_trajectories, &csp_cfg) {
            Ok(f) => Some(f),
            Err(e) => {
                if resolved_mode == ExchangeMode::Fast {
                    warnings.push(format!("Fast-exchange Kd fit unavailable: {e}"));
                }
                None
            }
        }
    } else {
        None
    };

    // Fit Slow-exchange Apo-Depletion & Bound-Growth Kd (when `can_fit_kd`)
    let mut dep_curves: Vec<Vec<(f64, f64, f64)>> = Vec::new();
    let mut dep_res_indices: Vec<usize> = Vec::new();
    let mut grow_curves: Vec<Vec<(f64, f64, f64)>> = Vec::new();
    let mut grow_res_indices: Vec<usize> = Vec::new();

    if can_fit_kd {
        for r in 0..n_res {
            if !low_snr_by_res[r] {
                let dep_max = retentions_by_res[r][1..]
                    .iter()
                    .flatten()
                    .map(|&ret| (1.0 - ret).clamp(0.0, 1.0))
                    .fold(0.0_f64, f64::max);
                if dep_max >= 0.25 {
                    let mut c = vec![(conditions[0].protein_conc_um, 0.0, 0.0)];
                    for k in 1..n_cond {
                        if conditions[k].ligand_conc_um > 1e-12 {
                            if let Some(ret) = retentions_by_res[r][k] {
                                c.push((
                                    conditions[k].protein_conc_um,
                                    conditions[k].ligand_conc_um,
                                    (1.0 - ret).clamp(0.0, 1.0),
                                ));
                            }
                        }
                    }
                    if c.len() >= 3 {
                        dep_curves.push(c);
                        dep_res_indices.push(r);
                    }
                }
            }

            if let Some(bp) = matched_bound_by_res[r] {
                if bp.snr >= config.bound_peak_min_snr {
                    let mut c = vec![(conditions[0].protein_conc_um, 0.0, 0.0)];
                    for k in 1..n_cond {
                        if conditions[k].ligand_conc_um > 1e-12 {
                            if let Some(g) = bound_growth_by_res[r][k] {
                                c.push((
                                    conditions[k].protein_conc_um,
                                    conditions[k].ligand_conc_um,
                                    g,
                                ));
                            }
                        }
                    }
                    if c.len() >= 3 {
                        grow_curves.push(c);
                        grow_res_indices.push(r);
                    }
                }
            }
        }
    }

    let apo_depletion_kd_fit = fit_slow_fraction_curves_with_mc(
        &dep_curves,
        config.fraction_sigma,
        config.n_mc,
        config.mc_seed,
        "apo_depletion",
    );
    let bound_growth_kd_fit = fit_slow_fraction_curves_with_mc(
        &grow_curves,
        config.fraction_sigma,
        config.n_mc,
        config.mc_seed.wrapping_add(17),
        "bound_growth",
    );

    // Combined joint slow-exchange fit when both observables exist
    let joint_slow_fit = if !dep_curves.is_empty() && !grow_curves.is_empty() {
        let mut both = Vec::with_capacity(dep_curves.len() + grow_curves.len());
        both.extend(dep_curves.iter().cloned());
        both.extend(grow_curves.iter().cloned());
        fit_slow_fraction_curves_with_mc(
            &both,
            config.fraction_sigma,
            config.n_mc,
            config.mc_seed.wrapping_add(31),
            "apo_depletion+bound_growth",
        )
    } else {
        None
    };

    let (primary_kd_um, primary_kd_sd_um, primary_kd_ci95_um) = match resolved_mode {
        ExchangeMode::Fast => match &fast_kd_fit {
            Some(f) => (
                Some(f.global_kd_um),
                Some(f.global_kd_sd_um),
                Some((f.global_kd_ci95_low_um, f.global_kd_ci95_high_um)),
            ),
            None => (None, None, None),
        },
        ExchangeMode::Slow | ExchangeMode::Auto => {
            if let Some(ref jf) = joint_slow_fit {
                (
                    Some(jf.kd_um),
                    Some(jf.kd_sd_um),
                    Some((jf.kd_ci95_low_um, jf.kd_ci95_high_um)),
                )
            } else if let Some(ref df) = apo_depletion_kd_fit {
                (
                    Some(df.kd_um),
                    Some(df.kd_sd_um),
                    Some((df.kd_ci95_low_um, df.kd_ci95_high_um)),
                )
            } else if let Some(ref gf) = bound_growth_kd_fit {
                (
                    Some(gf.kd_um),
                    Some(gf.kd_sd_um),
                    Some((gf.kd_ci95_low_um, gf.kd_ci95_high_um)),
                )
            } else if let Some(ref f) = fast_kd_fit {
                (
                    Some(f.global_kd_um),
                    Some(f.global_kd_sd_um),
                    Some((f.global_kd_ci95_low_um, f.global_kd_ci95_high_um)),
                )
            } else {
                (None, None, None)
            }
        }
    };

    // Per-residue effective CSPs, thresholds, and 3D projection vectors
    let effective_csps: Vec<f64> = (0..n_res)
        .map(|r| match resolved_mode {
            ExchangeMode::Fast => fast_trajectories[r].max_observed_csp_ppm,
            ExchangeMode::Slow | ExchangeMode::Auto => {
                min_bound_csp_by_res[r].unwrap_or_else(|| {
                    if resolved_mode == ExchangeMode::Auto {
                        fast_trajectories[r].max_observed_csp_ppm
                    } else {
                        0.0
                    }
                })
            }
        })
        .collect();

    let seq_and_eff: Vec<(i32, f64)> = apo_peaks
        .iter()
        .enumerate()
        .map(|(r, ap)| (ap.seq_id, effective_csps[r]))
        .collect();
    let thresholds = compute_williamson_2sigma_threshold(&seq_and_eff);

    let mut residues = Vec::with_capacity(n_res);
    let mut scores_3d = Vec::with_capacity(n_res);
    let mut depletion_scores_3d = Vec::with_capacity(n_res);

    for (r, ap) in apo_peaks.iter().enumerate() {
        let ret_min = retentions_by_res[r][1..]
            .iter()
            .flatten()
            .copied()
            .reduce(f64::min);
        let ret_last = retentions_by_res[r].last().copied().flatten();
        let dep_max = ret_min.map(|v| (1.0 - v).clamp(0.0, 1.0));
        let eff = effective_csps[r];
        let is_sig = thresholds.significant_seq_ids.contains(&ap.seq_id)
            || (resolved_mode == ExchangeMode::Slow && dep_max.is_some_and(|d| d >= 0.35));

        let residue_kd_um = match resolved_mode {
            ExchangeMode::Fast => fast_kd_fit
                .as_ref()
                .and_then(|f| f.residue_fits.get(r))
                .filter(|rf| rf.n_points >= 3 && rf.max_observed_csp_ppm >= 0.015)
                .map(|rf| rf.kd_um),
            ExchangeMode::Slow | ExchangeMode::Auto => {
                if let Some(pos) = dep_res_indices.iter().position(|&idx| idx == r) {
                    let sref = [dep_curves[pos].as_slice()];
                    Some(fit_quadratic_tight_binding_varpro(&sref, config.fraction_sigma).0)
                } else if let Some(pos) = grow_res_indices.iter().position(|&idx| idx == r) {
                    let sref = [grow_curves[pos].as_slice()];
                    Some(fit_quadratic_tight_binding_varpro(&sref, config.fraction_sigma).0)
                } else {
                    None
                }
            }
        };

        scores_3d.push((ap.seq_id, eff));
        depletion_scores_3d.push((
            ap.seq_id,
            ret_last.map(|v| (1.0 - v).clamp(0.0, 1.0)).unwrap_or(0.0),
        ));

        residues.push(ResidueLigandSeriesEntry {
            seq_index: ap.seq_index,
            seq_id: ap.seq_id,
            res_name: ap.res_name.clone(),
            apo_h_ppm: ap.h_ppm,
            apo_n_ppm: ap.n_ppm,
            apo_intensity: apo_intensities_by_res[r][0],
            apo_snr: apo_snr_by_res[r],
            low_snr: low_snr_by_res[r],
            fast_csp_ppm: fast_trajectories[r].max_observed_csp_ppm,
            apo_retention_min: ret_min,
            apo_retention_last: ret_last,
            apo_retention_by_step: retentions_by_res[r].clone(),
            apo_depletion_max: dep_max,
            min_bound_csp_ppm: min_bound_csp_by_res[r],
            matched_bound_peak: matched_bound_by_res[r].map(|b| (b.h_ppm, b.n_ppm)),
            bound_intensity_by_step: bound_intensities_by_res[r].clone(),
            bound_growth_by_step: bound_growth_by_res[r].clone(),
            effective_csp_ppm: eff,
            significant_binding_site: is_sig,
            residue_kd_um,
            fast_trajectory: Some(fast_trajectories[r].clone()),
        });
    }

    Ok(LigandSeriesAnalysisResult {
        resolved_mode,
        alpha_mode: config.alpha_mode,
        condition_labels: conditions.iter().map(|c| c.label.clone()).collect(),
        protein_concs_um: conditions.iter().map(|c| c.protein_conc_um).collect(),
        ligand_concs_um: conditions.iter().map(|c| c.ligand_conc_um).collect(),
        noise_mad_by_step,
        scale_factors,
        raw_core_ratios,
        apo_alignment,
        thresholds,
        fast_kd_fit,
        apo_depletion_kd_fit,
        bound_growth_kd_fit,
        primary_kd_um,
        primary_kd_sd_um,
        primary_kd_ci95_um,
        residues,
        scores_3d,
        depletion_scores_3d,
        warnings,
    })
}

fn format_ligand_series_table(res: &LigandSeriesAnalysisResult, sep: char) -> String {
    let mut out = String::new();
    if sep == '\t' {
        out.push_str(&format!(
            "# mode={}\talpha_mode={:?}\tthreshold_2sigma={:.5}",
            res.resolved_mode.as_str(),
            res.alpha_mode,
            res.thresholds.threshold_2sigma_ppm,
        ));
        if let Some(kd) = res.primary_kd_um {
            out.push_str(&format!("\tprimary_kd_um={kd:.4}"));
        }
        if let Some(ref dep) = res.apo_depletion_kd_fit {
            out.push_str(&format!("\tapo_depletion_kd_um={:.4}", dep.kd_um));
        }
        if let Some(ref gr) = res.bound_growth_kd_fit {
            out.push_str(&format!("\tbound_growth_kd_um={:.4}", gr.kd_um));
        }
        out.push('\n');
    }
    let headers = [
        "seq_index",
        "seq_id",
        "res_name",
        "apo_h_ppm",
        "apo_n_ppm",
        "apo_intensity",
        "apo_snr",
        "low_snr",
        "fast_csp_ppm",
        "apo_retention_min",
        "apo_retention_last",
        "min_bound_csp_ppm",
        "effective_csp_ppm",
        "significant",
        "residue_kd_um",
    ];
    out.push_str(&headers.join(&sep.to_string()));
    out.push('\n');

    let opt_f = |v: Option<f64>, prec: usize| -> String {
        match v {
            Some(x) if x.is_finite() => format!("{x:.prec$}"),
            _ => "NA".to_string(),
        }
    };

    for r in &res.residues {
        let fields = [
            r.seq_index.to_string(),
            r.seq_id.to_string(),
            r.res_name.clone(),
            format!("{:.5}", r.apo_h_ppm),
            format!("{:.5}", r.apo_n_ppm),
            format!("{:.3}", r.apo_intensity),
            format!("{:.2}", r.apo_snr),
            r.low_snr.to_string(),
            format!("{:.5}", r.fast_csp_ppm),
            opt_f(r.apo_retention_min, 4),
            opt_f(r.apo_retention_last, 4),
            opt_f(r.min_bound_csp_ppm, 5),
            format!("{:.5}", r.effective_csp_ppm),
            r.significant_binding_site.to_string(),
            opt_f(r.residue_kd_um, 4),
        ];
        out.push_str(&fields.join(&sep.to_string()));
        out.push('\n');
    }
    out
}

/// Format a [`LigandSeriesAnalysisResult`] summary table as TSV.
pub fn format_ligand_series_tsv(res: &LigandSeriesAnalysisResult) -> String {
    format_ligand_series_table(res, '\t')
}

/// Format a [`LigandSeriesAnalysisResult`] summary table as CSV.
pub fn format_ligand_series_csv(res: &LigandSeriesAnalysisResult) -> String {
    format_ligand_series_table(res, ',')
}

/// Format a [`LigandSeriesAnalysisResult`] as pretty JSON.
pub fn format_ligand_series_json(res: &LigandSeriesAnalysisResult) -> Result<String, String> {
    serde_json::to_string_pretty(res)
        .map_err(|e| format!("failed to serialize ligand series JSON: {e}"))
}

// ============================================================================
// 9. Unit Tests (Sparky, Alpha Modes, TROSY Alignment, Core Norm, Slow Kd)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn build_gaussian_2d_spectrum(
        name: &str,
        peaks: &[(f64, f64, f64)],
        nh: usize,
        nn: usize,
        noise_sigma: f64,
        seed: u64,
    ) -> Spectrum2D {
        let axis_x = AxisPpm::from_bounds("1H", nh, 10.5, 6.5, 600.13);
        let axis_y = AxisPpm::from_bounds("15N", nn, 134.0, 104.0, 60.81);
        let mut data = vec![0.0_f32; nh * nn];
        let sig_h = 0.018_f64;
        let sig_n = 0.14_f64;

        let mut rng = Rng::new(seed);
        if noise_sigma > 0.0 {
            for v in &mut data {
                *v = rng.normal(0.0, noise_sigma) as f32;
            }
        }
        for &(hp, np, amp) in peaks {
            let ih_c = axis_x.ppm_to_index(hp).round() as isize;
            let in_c = axis_y.ppm_to_index(np).round() as isize;
            for dn in -5isize..=5 {
                let in_idx = in_c + dn;
                if in_idx < 0 || in_idx >= nn as isize {
                    continue;
                }
                let n_val = axis_y.index_to_ppm(in_idx as f64);
                let gn = ((n_val - np) / sig_n).powi(2);
                for dh in -5isize..=5 {
                    let ih_idx = ih_c + dh;
                    if ih_idx < 0 || ih_idx >= nh as isize {
                        continue;
                    }
                    let h_val = axis_x.index_to_ppm(ih_idx as f64);
                    let gh = ((h_val - hp) / sig_h).powi(2);
                    let contrib = amp * (-0.5 * (gh + gn)).exp();
                    let off = (in_idx as usize) * nh + (ih_idx as usize);
                    data[off] += contrib as f32;
                }
            }
        }
        Spectrum2D {
            name: name.to_string(),
            axis_x,
            axis_y,
            data,
        }
    }

    #[test]
    fn test_sparky_list_parser_column_order_sidechains_and_unassigned() {
        let list_n_first = "\
      Assignment         w1         w2    Data Height
       A29N-HN      121.345      8.412     150000
       G140N-H      108.910      8.204     120000
     W45NE1-HE1     129.120     10.115      95000
         ?-?        118.400      8.100      11000
";
        let recs_a = parse_sparky_peak_list_str(list_n_first).expect("parse w1=15N w2=1H");
        assert_eq!(recs_a.len(), 3, "?-? must be ignored safely");
        assert_eq!(recs_a[0].seq_id, 29);
        assert_eq!(recs_a[0].res_name, "ALA");
        assert!(!recs_a[0].is_sidechain);
        assert!((recs_a[0].h_ppm - 8.412).abs() < 1e-6);
        assert!((recs_a[0].n_ppm - 121.345).abs() < 1e-6);
        assert_eq!(recs_a[1].seq_id, 140);
        assert_eq!(recs_a[1].res_name, "GLY");
        assert!(!recs_a[1].is_sidechain);
        assert_eq!(recs_a[2].seq_id, 45);
        assert_eq!(recs_a[2].res_name, "TRP");
        assert!(recs_a[2].is_sidechain);

        // Swapped w1=1H, w2=15N order must auto-detect identically
        let list_h_first = "\
      Assignment         w1         w2
       A29N-HN        8.412    121.345
       G140N-H        8.204    108.910
     W45NE1-HE1      10.115    129.120
";
        let recs_b = parse_sparky_peak_list_str(list_h_first).expect("parse w1=1H w2=15N");
        assert_eq!(recs_b.len(), 3);
        for (a, b) in recs_a.iter().zip(recs_b.iter()) {
            assert!((a.h_ppm - b.h_ppm).abs() < 1e-6);
            assert!((a.n_ppm - b.n_ppm).abs() < 1e-6);
            assert_eq!(a.is_sidechain, b.is_sidechain);
        }

        let backbone_only = sparky_records_to_assigned_peaks(&recs_a, false);
        assert_eq!(backbone_only.len(), 2);
        let with_sc = sparky_records_to_assigned_peaks(&recs_a, true);
        assert_eq!(with_sc.len(), 3);
    }

    #[test]
    fn test_csp_uniform_alpha_n_010_and_williamson() {
        let c_010 =
            combined_amide_csp_with_mode(0.0, 1.0, "GLY", CspAlphaMode::UniformAlphaN(0.10));
        assert!((c_010 - 0.10).abs() < 1e-12);
        let c_010_ala =
            combined_amide_csp_with_mode(0.03, 0.40, "ALA", CspAlphaMode::UniformAlphaN(0.10));
        assert!((c_010_ala - 0.05).abs() < 1e-12);
        let c_will_gly = combined_amide_csp_with_mode(0.0, 1.0, "GLY", CspAlphaMode::Williamson);
        assert!((c_will_gly - 0.20).abs() < 1e-12);
    }

    #[test]
    fn test_trosy_hsqc_2d_alignment_recovery_and_shoulder_rescue() {
        let true_dh = -0.04;
        let true_dn = 0.50;

        let mut ref_peaks = Vec::new();
        let mut trosy_gaussians = Vec::new();
        for idx in 0..20usize {
            let gx = (idx % 5) as f64;
            let gy = (idx / 5) as f64;
            let h0 = 7.1 + 0.65 * gx;
            let n0 = 108.0 + 5.2 * gy;
            ref_peaks.push(AssignedAmidePeak {
                seq_index: idx,
                seq_id: (idx + 1) as i32,
                res_name: if idx % 7 == 0 { "GLY" } else { "ALA" }.to_string(),
                h_ppm: h0,
                n_ppm: n0,
            });
            // Make peak 19 a weak shoulder peak (SNR ~ 4.0) to exercise shoulder rescue below min_peak_snr=5
            let amp = if idx == 19 { 4.2 } else { 35.0 };
            trosy_gaussians.push((h0 + true_dh, n0 + true_dn, amp));
        }
        let spec = build_gaussian_2d_spectrum("trosy_apo", &trosy_gaussians, 320, 240, 1.0, 42);
        let rep = align_peak_list_to_2d_spectrum(&ref_peaks, &spec, &Alignment2DConfig::default())
            .expect("align TROSY");

        assert!(
            (rep.delta_h_ppm - true_dh).abs() < 0.008,
            "recovered delta_h={} vs true={true_dh}",
            rep.delta_h_ppm
        );
        assert!(
            (rep.delta_n_ppm - true_dn).abs() < 0.06,
            "recovered delta_n={} vs true={true_dn}",
            rep.delta_n_ppm
        );
        assert_eq!(rep.matched_count, 20);
        assert!(rep.rescued_count >= 1, "weak peak 19 should be rescued");
    }

    #[test]
    fn test_slow_exchange_2d_series_kd_and_min_bound_csp_recovery() {
        let kd_true = 15.0;
        let p0_um = 100.0;
        let l_stock_um = 10_000.0;
        let l_steps = [0.0, 15.0, 35.0, 60.0, 90.0, 125.0, 180.0, 320.0];
        let pocket_indices = [2usize, 6, 11];

        let mut apo_peaks = Vec::new();
        let mut bound_shifts = Vec::new();
        for idx in 0..16usize {
            let gx = (idx % 4) as f64;
            let gy = (idx / 4) as f64;
            let h0 = 7.2 + 0.72 * gx;
            let n0 = 108.5 + 5.8 * gy;
            apo_peaks.push(AssignedAmidePeak {
                seq_index: idx,
                seq_id: (idx + 1) as i32,
                res_name: "LEU".to_string(),
                h_ppm: h0,
                n_ppm: n0,
            });
            let is_pocket = pocket_indices.contains(&idx);
            bound_shifts.push(if is_pocket { (0.24, 1.25) } else { (0.0, 0.0) });
        }

        let mut conditions = Vec::with_capacity(l_steps.len());
        for (si, &l_t) in l_steps.iter().enumerate() {
            let p_t = diluted_protein_conc_for_target_ligand(p0_um, l_stock_um, l_t).unwrap();
            let fb = quadratic_bound_fraction(p_t, l_t, kd_true);
            let mut gauss = Vec::new();
            for (r, ap) in apo_peaks.iter().enumerate() {
                if pocket_indices.contains(&r) {
                    let apo_amp = 45.0 * (1.0 - fb);
                    if apo_amp > 0.2 {
                        gauss.push((ap.h_ppm, ap.n_ppm, apo_amp));
                    }
                    let bnd_amp = 45.0 * fb;
                    if bnd_amp > 0.2 {
                        let (dh, dn) = bound_shifts[r];
                        gauss.push((ap.h_ppm + dh, ap.n_ppm + dn, bnd_amp));
                    }
                } else {
                    gauss.push((ap.h_ppm, ap.n_ppm, 45.0));
                }
            }
            let spec = build_gaussian_2d_spectrum(
                &format!("step_{si}"),
                &gauss,
                256,
                192,
                1.0,
                900 + si as u64,
            );
            conditions.push(LigandSeriesCondition {
                label: format!("{l_t:.0}uM"),
                spectrum: spec,
                protein_conc_um: p_t,
                ligand_conc_um: l_t,
            });
        }

        let cfg = LigandSeriesConfig {
            alpha_mode: CspAlphaMode::UniformAlphaN(0.10),
            exchange_mode: ExchangeMode::Auto,
            n_mc: 80,
            ..Default::default()
        };
        let res = analyze_2d_ligand_series(&apo_peaks, &conditions, &cfg)
            .expect("analyze slow exchange series");
        assert_eq!(res.resolved_mode, ExchangeMode::Slow);
        let fit_kd = res.primary_kd_um.expect("slow Kd must be fitted");
        let rel_err = (fit_kd - kd_true).abs() / kd_true;
        assert!(
            rel_err < 0.15,
            "slow-exchange Kd={fit_kd:.2} uM vs true={kd_true:.1} uM (err={rel_err:.3})"
        );
        for &pi in &pocket_indices {
            let entry = &res.residues[pi];
            let expected_csp = 0.24_f64.hypot(0.10 * 1.25);
            let got = entry
                .min_bound_csp_ppm
                .expect("pocket residue must detect bound peak");
            assert!(
                (got - expected_csp).abs() < 0.04,
                "pocket min_bound_csp_ppm={got:.4} vs expected={expected_csp:.4}"
            );
            assert!(entry.apo_retention_last.unwrap() < 0.25);
        }
    }

    #[test]
    fn test_sequence_alignment_offset_recovery() {
        let query = vec![(1, "MET"), (2, "GLN"), (3, "ILE"), (4, "PHE"), (5, "VAL")];
        let target = vec![
            (103, "GLY"),
            (104, "SER"),
            (105, "MET"),
            (106, "GLN"),
            (107, "ILE"),
            (108, "PHE"),
            (109, "VAL"),
        ];
        assert_eq!(estimate_sequence_alignment_offset(&query, &target), 104);
    }

    #[test]
    fn test_folded_core_4x_nc_proc_normalization_and_low_snr_guard() {
        // Construct apo + ligand 2D spectra where condition 1 is scaled 4x (simulating Bruker NC_proc +2 / RG 4x)
        // and includes a depleted binding-site peak + a weak low_snr peak (< 5*sigma_0).
        let mut apo_peaks = Vec::new();
        let mut apo_gauss = Vec::new();
        let mut holo_gauss = Vec::new();
        for idx in 0..10usize {
            let h0 = 7.2 + 0.25 * ((idx % 5) as f64);
            let n0 = 112.0 + 7.5 * ((idx / 5) as f64);
            apo_peaks.push(AssignedAmidePeak {
                seq_index: idx,
                seq_id: (idx + 1) as i32,
                res_name: "VAL".to_string(),
                h_ppm: h0,
                n_ppm: n0,
            });
            if idx == 9 {
                // Weak low_snr peak: amp = 2.0 < 5.0 * sigma_0 (= 5.0)
                apo_gauss.push((h0, n0, 2.0));
                holo_gauss.push((h0, n0, 8.0));
            } else if idx == 0 || idx == 1 {
                // Pocket peaks: depleted to 20% at holo (4x scaled => 4 * 0.20 * 50 = 40)
                apo_gauss.push((h0, n0, 50.0));
                holo_gauss.push((h0, n0, 40.0));
                holo_gauss.push((h0 + 0.18, n0 + 1.1, 160.0));
            } else {
                // Unperturbed core peaks: 4x scale => 50 -> 200
                apo_gauss.push((h0, n0, 50.0));
                holo_gauss.push((h0, n0, 200.0));
            }
        }
        let spec0 = build_gaussian_2d_spectrum("apo", &apo_gauss, 192, 128, 1.0, 55);
        let spec1 = build_gaussian_2d_spectrum("holo_4x", &holo_gauss, 192, 128, 4.0, 56);

        let norm = normalize_2d_spectra_by_folded_core(
            &[spec0.clone(), spec1.clone()],
            Some(&apo_peaks),
            5.0,
        )
        .expect("normalize 4x core");
        assert!(
            (norm.raw_core_ratios[1] - 4.0).abs() < 0.25,
            "expected ~4x raw ratio, got {}",
            norm.raw_core_ratios[1]
        );
        assert!(
            (norm.scale_factors[1] - 0.25).abs() < 0.02,
            "expected ~0.25 scale factor, got {}",
            norm.scale_factors[1]
        );

        let conds = vec![
            LigandSeriesCondition {
                label: "Apo".to_string(),
                spectrum: spec0,
                protein_conc_um: 100.0,
                ligand_conc_um: 0.0,
            },
            LigandSeriesCondition {
                label: "Holo_4x".to_string(),
                spectrum: spec1,
                protein_conc_um: 100.0,
                ligand_conc_um: 0.0,
            },
        ];
        let cfg = LigandSeriesConfig {
            normalize_folded_core: true,
            exchange_mode: ExchangeMode::Slow,
            min_apo_snr: 5.0,
            bound_peak_min_snr: 9.0,
            ..Default::default()
        };
        let res = analyze_2d_ligand_series(&apo_peaks, &conds, &cfg).expect("analyze 4x slow");
        assert!(res.residues[9].low_snr, "weak peak must flag low_snr=true");
        assert!(
            res.residues[9].apo_retention_last.is_none(),
            "low_snr residue must guard retention as None"
        );
        let ret_pocket = res.residues[0].apo_retention_last.unwrap();
        assert!(
            (ret_pocket - 0.20).abs() < 0.05,
            "after 4x NC_proc normalization, pocket retention must be ~0.20 (got {ret_pocket:.3})"
        );
        let ret_core = res.residues[4].apo_retention_last.unwrap();
        assert!(
            (ret_core - 1.00).abs() < 0.08,
            "after 4x NC_proc normalization, core retention must be ~1.00 (got {ret_core:.3})"
        );
    }
}
