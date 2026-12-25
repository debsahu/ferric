//! Quantitative concentration trajectories, shared-shape pseudo-Voigt deconvolution,
//! analytical & ODE kinetic model fitting, `VTNA`, and Eyring/Arrhenius thermodynamics (`T33.3`).
//!
//! # Clean-Room Provenance
//! - Burnham, K. P. & Anderson, D. R. *Model Selection and Multimodel Inference*, 2nd ed.,
//!   Springer **2002** (`AICc` / `BIC` and Akaike model weights).
//! - Burés, J. *Angew. Chem. Int. Ed.* **2016**, 55, 2028–2031 & 16084–16087
//!   (Variable Time Normalization Analysis, `VTNA`).
//! - Eyring, H. *J. Chem. Phys.* **1935**, 3, 107–115; Arrhenius, S. *Z. Phys. Chem.* **1889**,
//!   4, 226–248 (transition-state & Arrhenius activation thermodynamics).
//! - Fritsch, F. N. & Carlson, R. E. *SIAM J. Numer. Anal.* **1980**, 17, 238–246
//!   (monotone piecewise cubic Hermite interpolation, `PCHIP`, for `VTNA` curve overlay).
//! - Lawson, C. L. & Hanson, R. J. *Solving Least Squares Problems*, Prentice-Hall **1974**
//!   (via [`crate::dosy::solve_nnls_lawson_hanson`]).

use std::f64::consts::{LN_2, PI};

use crate::dosy::solve_nnls_lawson_hanson;
use crate::nmr1d::Spectrum1D;

use super::{
    ArrheniusResult, DeconvPeakSpec, EyringResult, KineticFitConfig, KineticFitResult,
    KineticModelKind, KineticParameterEstimate, ModelComparisonRow, ReactionSeries, RoiSpec,
    SpeciesRole, SpeciesTrajectory, TempRatePoint, TrajectoryTable, VtnaOrderCandidate, VtnaResult,
    VtnaRun,
};

/// CODATA 2018 exact Boltzmann constant `k_B` (`J / K`).
const BOLTZMANN_J_PER_K: f64 = 1.380_649e-23;
/// CODATA 2018 exact Planck constant `h` (`J * s`).
const PLANCK_J_S: f64 = 6.626_070_15e-34;
/// CODATA 2018 exact molar gas constant `R` (`J / (mol * K)`).
const GAS_CONST_J_PER_MOL_K: f64 = 8.314_462_618;
/// Reference temperature for reporting `ΔG‡` (`298.15 K`).
const REF_TEMP_K: f64 = 298.15;

/// Compute `qNMR`-normalized ROI concentration trajectories and optional mass-balance closure.
pub fn extract_roi_trajectories(
    series: &ReactionSeries,
    rois: &[RoiSpec],
    ref_roi_name: Option<&str>,
    ref_concentration: Option<f64>,
    concentration_unit: &str,
) -> Result<TrajectoryTable, String> {
    if series.points.is_empty() {
        return Err("ROI extraction requires a non-empty ReactionSeries".to_string());
    }
    if rois.is_empty() {
        return Err("ROI extraction requires at least one RoiSpec".to_string());
    }
    for roi in rois {
        if !roi.lo_ppm.is_finite() || !roi.hi_ppm.is_finite() {
            return Err(format!("ROI '{}' has non-finite ppm bounds", roi.name));
        }
        if !roi.proton_count.is_finite() || roi.proton_count <= 0.0 {
            return Err(format!(
                "ROI '{}' proton_count must be finite and > 0",
                roi.name
            ));
        }
    }

    let mut warnings = Vec::new();
    let (ref_idx, ref_conc) = resolve_reference(
        rois.iter().map(|r| r.name.as_str()),
        ref_roi_name,
        ref_concentration,
        &mut warnings,
    )?;

    let n_t = series.points.len();
    let n_s = rois.len();
    let mut times_s = Vec::with_capacity(n_t);
    let mut raw_integrals = vec![vec![0.0; n_t]; n_s];
    let mut raw_errs = vec![vec![0.0; n_t]; n_s];

    for (ti, pt) in series.points.iter().enumerate() {
        if !pt.time_s.is_finite() {
            return Err(format!("Non-finite time_s at timepoint {ti}"));
        }
        validate_spectrum_finite(&pt.spectrum, ti)?;
        times_s.push(pt.time_s);
        let sigma = estimate_noise_sigma_mad(&pt.spectrum.real);

        for (si, roi) in rois.iter().enumerate() {
            let (area, err) =
                integrate_window_trapezoid(&pt.spectrum, roi.lo_ppm, roi.hi_ppm, sigma)?;
            raw_integrals[si][ti] = area;
            raw_errs[si][ti] = err;
        }
    }

    let (concentrations, std_errs) = normalize_trajectories(
        &raw_integrals,
        &raw_errs,
        &rois.iter().map(|r| r.proton_count).collect::<Vec<_>>(),
        ref_idx,
        ref_conc,
    )?;

    let species: Vec<SpeciesTrajectory> = rois
        .iter()
        .enumerate()
        .map(|(i, roi)| SpeciesTrajectory {
            name: roi.name.clone(),
            role: roi.role,
            proton_count: roi.proton_count,
            raw_integrals: raw_integrals[i].clone(),
            concentrations: concentrations[i].clone(),
            std_errs: std_errs[i].clone(),
        })
        .collect();

    let mass_balance_pct = compute_mass_balance_pct(&species, n_t, &mut warnings);

    Ok(TrajectoryTable {
        times_s,
        concentration_unit: concentration_unit.to_string(),
        reference_name: ref_roi_name.map(str::to_string),
        reference_concentration: ref_idx.map(|_| ref_conc),
        species,
        mass_balance_pct,
        warnings,
    })
}

/// Deconvolve overlapped peaks across all timepoints using shared-shape pseudo-Voigt profiles.
pub fn deconvolve_shared_voigt_series(
    series: &ReactionSeries,
    peaks: &[DeconvPeakSpec],
    ref_peak_name: Option<&str>,
    ref_concentration: Option<f64>,
    concentration_unit: &str,
) -> Result<TrajectoryTable, String> {
    if series.points.is_empty() {
        return Err("Deconvolution requires a non-empty ReactionSeries".to_string());
    }
    if peaks.is_empty() {
        return Err("Deconvolution requires at least one DeconvPeakSpec".to_string());
    }
    for p in peaks {
        if !p.center_ppm.is_finite() {
            return Err(format!("Peak '{}' has non-finite center_ppm", p.name));
        }
        if !p.fwhm_ppm.is_finite() || p.fwhm_ppm <= 0.0 {
            return Err(format!("Peak '{}' fwhm_ppm must be finite and > 0", p.name));
        }
        if !p.eta.is_finite() || !(0.0..=1.0).contains(&p.eta) {
            return Err(format!(
                "Peak '{}' eta must be finite and within [0, 1]",
                p.name
            ));
        }
        if !p.proton_count.is_finite() || p.proton_count <= 0.0 {
            return Err(format!(
                "Peak '{}' proton_count must be finite and > 0",
                p.name
            ));
        }
    }

    let first_axis = &series.points[0].spectrum.axis;
    let n_ppm = first_axis.size;
    if n_ppm == 0 {
        return Err("Deconvolution spectra are empty".to_string());
    }

    let mut warnings = Vec::new();
    let (ref_idx, ref_conc) = resolve_reference(
        peaks.iter().map(|p| p.name.as_str()),
        ref_peak_name,
        ref_concentration,
        &mut warnings,
    )?;

    let n_t = series.points.len();
    let n_p = peaks.len();

    // Build shared-shape pseudo-Voigt basis matrix A (n_ppm x n_p), row-major.
    let mut a_flat = vec![0.0; n_ppm * n_p];
    for r in 0..n_ppm {
        let x = first_axis.index_to_ppm(r as f64);
        for (c, pk) in peaks.iter().enumerate() {
            a_flat[r * n_p + c] = pseudo_voigt_unit_area(x, pk.center_ppm, pk.fwhm_ppm, pk.eta);
        }
    }

    // Precompute (A^T A)^-1 diagonal for parameter standard-error propagation.
    let mut ata = vec![0.0; n_p * n_p];
    for i in 0..n_p {
        for j in i..n_p {
            let mut s = 0.0_f64;
            for r in 0..n_ppm {
                s += a_flat[r * n_p + i] * a_flat[r * n_p + j];
            }
            ata[i * n_p + j] = s;
            ata[j * n_p + i] = s;
        }
    }
    let ata_inv_diag = invert_matrix_diag(&ata, n_p);

    let mut times_s = Vec::with_capacity(n_t);
    let mut raw_integrals = vec![vec![0.0; n_t]; n_p];
    let mut raw_errs = vec![vec![0.0; n_t]; n_p];

    for (ti, pt) in series.points.iter().enumerate() {
        if !pt.time_s.is_finite() {
            return Err(format!("Non-finite time_s at timepoint {ti}"));
        }
        if pt.spectrum.real.len() != n_ppm {
            return Err(format!(
                "Deconvolution grid mismatch at timepoint {ti}: expected {n_ppm}, got {}",
                pt.spectrum.real.len()
            ));
        }
        validate_spectrum_finite(&pt.spectrum, ti)?;
        times_s.push(pt.time_s);

        let y = &pt.spectrum.real;
        let max_abs = y.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        if max_abs == 0.0 {
            continue;
        }
        let inv_scale = 1.0 / max_abs;
        let y_scaled: Vec<f64> = y.iter().map(|&v| v * inv_scale).collect();
        let mut amps = solve_nnls_lawson_hanson(&a_flat, &y_scaled, n_ppm, n_p)
            .map_err(|e| format!("Pseudo-Voigt NNLS deconvolution failed at t={ti}: {e}"))?;
        for v in &mut amps {
            *v *= max_abs;
        }

        let mut rss = 0.0_f64;
        for (r, &yr) in y.iter().enumerate() {
            let mut pred = 0.0_f64;
            for (c, &ac) in amps.iter().enumerate() {
                pred += a_flat[r * n_p + c] * ac;
            }
            let diff = yr - pred;
            rss += diff * diff;
        }
        let df = n_ppm.saturating_sub(n_p).max(1) as f64;
        let res_sigma = (rss / df).sqrt();
        let base_sigma = estimate_noise_sigma_mad(y);
        let sigma = res_sigma.max(base_sigma);

        for (c, &amp) in amps.iter().enumerate() {
            raw_integrals[c][ti] = amp;
            raw_errs[c][ti] = sigma * ata_inv_diag[c].max(0.0).sqrt();
        }
    }

    let (concentrations, std_errs) = normalize_trajectories(
        &raw_integrals,
        &raw_errs,
        &peaks.iter().map(|p| p.proton_count).collect::<Vec<_>>(),
        ref_idx,
        ref_conc,
    )?;

    let species: Vec<SpeciesTrajectory> = peaks
        .iter()
        .enumerate()
        .map(|(i, pk)| SpeciesTrajectory {
            name: pk.name.clone(),
            role: pk.role,
            proton_count: pk.proton_count,
            raw_integrals: raw_integrals[i].clone(),
            concentrations: concentrations[i].clone(),
            std_errs: std_errs[i].clone(),
        })
        .collect();

    let mass_balance_pct = compute_mass_balance_pct(&species, n_t, &mut warnings);

    Ok(TrajectoryTable {
        times_s,
        concentration_unit: concentration_unit.to_string(),
        reference_name: ref_peak_name.map(str::to_string),
        reference_concentration: ref_idx.map(|_| ref_conc),
        species,
        mass_balance_pct,
        warnings,
    })
}

/// Fit a single analytical or ODE kinetic model to a [`TrajectoryTable`].
pub fn fit_kinetic_model(
    table: &TrajectoryTable,
    model: KineticModelKind,
    config: &KineticFitConfig,
) -> Result<KineticFitResult, String> {
    fit_kinetic_model_inner(table, model, config, false)
}

fn fit_kinetic_model_inner(
    table: &TrajectoryTable,
    model: KineticModelKind,
    config: &KineticFitConfig,
    include_unmodeled_species: bool,
) -> Result<KineticFitResult, String> {
    validate_trajectory_table(table)?;
    if config.max_iter == 0 {
        return Err("Kinetic fit max_iter must be >= 1".to_string());
    }
    if !config.tol.is_finite() || config.tol <= 0.0 {
        return Err("Kinetic fit tol must be finite and > 0".to_string());
    }
    if let Some(b0) = config.initial_b0 {
        if !b0.is_finite() || b0 <= 0.0 {
            return Err("Kinetic fit initial_b0 must be finite and > 0".to_string());
        }
    }

    let t0 = table.times_s[0];
    let rel_t: Vec<f64> = table.times_s.iter().map(|&t| t - t0).collect();
    let t_span = rel_t.last().copied().unwrap_or(0.0);
    if t_span <= 0.0 {
        return Err("Kinetic fit requires positive time span".to_string());
    }
    let dt_min = rel_t
        .windows(2)
        .map(|w| w[1] - w[0])
        .fold(f64::INFINITY, f64::min);

    let (fit_spec, warnings_init) =
        build_fit_problem(table, model, config, include_unmodeled_species)?;
    let n_obs = fit_spec.observed.iter().map(Vec::len).sum::<usize>();
    let n_params = fit_spec.param_names.len();
    if n_obs < n_params {
        return Err(format!(
            "Insufficient observations ({n_obs}) for {model:?} ({n_params} parameters)"
        ));
    }

    if model == KineticModelKind::NoReaction {
        let mut fitted: Vec<Vec<f64>> = Vec::with_capacity(fit_spec.observed.len());
        let mut residuals: Vec<Vec<f64>> = Vec::with_capacity(fit_spec.observed.len());
        let mut parameters = Vec::with_capacity(fit_spec.observed.len());
        let mut warnings = warnings_init;

        for (si, obs_row) in fit_spec.observed.iter().enumerate() {
            let n_t = obs_row.len();
            let n_t_f = n_t as f64;
            let mean = if n_t > 0 {
                obs_row.iter().sum::<f64>() / n_t_f
            } else {
                0.0
            };
            let var = if n_t > 1 {
                obs_row
                    .iter()
                    .map(|&v| (v - mean) * (v - mean))
                    .sum::<f64>()
                    / ((n_t - 1) as f64)
            } else {
                0.0
            };
            let se_raw = if n_t > 1 { (var / n_t_f).sqrt() } else { 0.0 };
            let se = if se_raw.is_finite() { se_raw } else { 0.0 };
            let t_crit = t_crit_95(n_t.saturating_sub(1).max(1));
            let ci_lo_raw = mean - t_crit * se;
            let ci_hi_raw = mean + t_crit * se;
            let ci95_lo = if ci_lo_raw.is_finite() {
                ci_lo_raw
            } else {
                mean
            };
            let ci95_hi = if ci_hi_raw.is_finite() {
                ci_hi_raw
            } else {
                mean
            };
            fitted.push(vec![mean; n_t]);
            residuals.push(obs_row.iter().map(|&o| o - mean).collect());
            parameters.push(KineticParameterEstimate {
                name: fit_spec.param_names[si].clone(),
                value: mean,
                std_err: se,
                ci95_lo,
                ci95_hi,
                unit: fit_spec.param_units[si].clone(),
                bound_hit: false,
                unidentifiable: false,
            });
        }

        let rss: f64 = residuals
            .iter()
            .flat_map(|row| row.iter())
            .map(|&r| r * r)
            .sum();
        let rmse = (rss / (n_obs as f64)).sqrt();
        let mean_obs = fit_spec
            .observed
            .iter()
            .flat_map(|row| row.iter())
            .sum::<f64>()
            / (n_obs as f64);
        let tss: f64 = fit_spec
            .observed
            .iter()
            .flat_map(|row| row.iter())
            .map(|&o| (o - mean_obs) * (o - mean_obs))
            .sum();
        let r_squared = if tss > 0.0 { 1.0 - rss / tss } else { 1.0 };

        let n_f = n_obs as f64;
        let k_f = (n_params + 1) as f64;
        let rss_safe = (rss / n_f).max(1e-24);
        let aic = n_f * rss_safe.ln() + 2.0 * k_f;
        let aicc = if n_f > k_f + 1.0 {
            aic + (2.0 * k_f * (k_f + 1.0)) / (n_f - k_f - 1.0)
        } else {
            warnings.push(
                "Sample size too small for finite-sample AICc correction; using AIC".to_string(),
            );
            aic
        };
        let bic = n_f * rss_safe.ln() + k_f * n_f.ln();
        let mass_balance_max_err_pct =
            compute_fit_mass_balance_err_pct(&fit_spec.observed, &fit_spec.stoich_weights);

        return Ok(KineticFitResult {
            model,
            parameters,
            times_s: table.times_s.clone(),
            species_names: fit_spec.species_names,
            observed: fit_spec.observed,
            fitted,
            residuals,
            rss,
            rmse,
            r_squared,
            aicc,
            bic,
            mass_balance_max_err_pct,
            converged: true,
            iterations: 1,
            warnings,
        });
    }

    let mut warnings = warnings_init;
    let starts = build_multi_starts(&fit_spec, model, t_span);
    let mut best_theta = starts[0].clone();
    let mut best_rss = f64::INFINITY;
    let mut best_iters = 0usize;
    let mut best_conv = false;

    for start in starts {
        let (theta, rss, iters, conv) = levenberg_marquardt_mixed(
            &rel_t,
            &fit_spec,
            model,
            &start,
            config.max_iter,
            config.tol,
        );
        if rss.is_finite() && rss < best_rss {
            best_rss = rss;
            best_theta = theta;
            best_iters = iters;
            best_conv = conv;
        }
    }

    if !best_rss.is_finite() {
        return Err(format!("Kinetic fit for {model:?} failed to converge"));
    }
    if !best_conv {
        warnings.push(format!(
            "Kinetic fit for {model:?} reached max_iter ({}) without meeting tol",
            config.max_iter
        ));
    }

    let params = unpack_params(&best_theta, &fit_spec.is_log_param);
    let fitted = eval_model(&rel_t, &params, &fit_spec, model);
    let residuals: Vec<Vec<f64>> = fit_spec
        .observed
        .iter()
        .zip(fitted.iter())
        .map(|(obs_row, fit_row)| {
            obs_row
                .iter()
                .zip(fit_row.iter())
                .map(|(&o, &f)| o - f)
                .collect()
        })
        .collect();

    let rss: f64 = residuals
        .iter()
        .flat_map(|row| row.iter())
        .map(|&r| r * r)
        .sum();
    let rmse = (rss / (n_obs as f64)).sqrt();
    let mean_obs = fit_spec
        .observed
        .iter()
        .flat_map(|row| row.iter())
        .sum::<f64>()
        / (n_obs as f64);
    let tss: f64 = fit_spec
        .observed
        .iter()
        .flat_map(|row| row.iter())
        .map(|&o| (o - mean_obs) * (o - mean_obs))
        .sum();
    let r_squared = if tss > 0.0 { 1.0 - rss / tss } else { 1.0 };

    // Lack-of-fit diagnostics (B1).
    if r_squared < 0.95 {
        warnings.push(format!(
            "Lack of fit for {model:?}: R²={r_squared:.4} < 0.95 (possible model mis-specification)"
        ));
    }
    let mut max_lof_rho1 = 0.0_f64;
    for (si, (obs_row, res_row)) in fit_spec.observed.iter().zip(residuals.iter()).enumerate() {
        if res_row.len() >= 6 {
            let sp_rmse =
                (res_row.iter().map(|&r| r * r).sum::<f64>() / (res_row.len() as f64)).sqrt();
            let data_scale = obs_row.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            if sp_rmse > 1e-6 * data_scale.max(1e-12) {
                let n_f = res_row.len() as f64;
                let mean_r = res_row.iter().sum::<f64>() / n_f;
                let denom: f64 = res_row.iter().map(|&r| (r - mean_r) * (r - mean_r)).sum();
                if denom > 1e-30 {
                    let num: f64 = res_row
                        .windows(2)
                        .map(|w| (w[0] - mean_r) * (w[1] - mean_r))
                        .sum();
                    let rho1 = num / denom;
                    if rho1 > 0.55 {
                        max_lof_rho1 = max_lof_rho1.max(rho1);
                        warnings.push(format!(
                            "Structured residuals (lack of fit) in species '{}' for {model:?}: lag-1 autocorrelation rho1={rho1:.3} > 0.55",
                            fit_spec.species_names[si]
                        ));
                    }
                }
            }
        }
    }

    // Asymptotic covariance Cov(p) = s^2 * (J_p^T J_p)^-1 in linear parameter space.
    let df = n_obs.saturating_sub(n_params).max(1);
    let s2 = rss / (df as f64);
    let (cov_diag, near_singular) =
        compute_linear_param_cov_diag(&rel_t, &params, &fit_spec, model, s2);
    // Inflate SEs and Wald 95% CIs by Bartlett effective-sample factor when structured
    // lag-1 autocorrelation (lack of fit) is detected (capped at rho1=0.90 to avoid blow-up).
    let se_inflation = if max_lof_rho1 > 0.55 {
        let r = max_lof_rho1.min(0.90);
        let factor = ((1.0 + r) / (1.0 - r)).sqrt();
        warnings.push(format!(
            "Wald SEs and 95% CIs inflated by {factor:.2}x (Bartlett lag-1 autocorrelation factor for rho1={max_lof_rho1:.3}); CIs may still under-cover systematic ROI wing/truncation bias or model mismatch"
        ));
        factor
    } else {
        1.0
    };
    let t_crit = t_crit_95(df);

    let a0_val = params[fit_spec.idx_a0].max(1e-12);
    let b0_val = fit_spec
        .idx_b0
        .map(|i| params[i])
        .or(fit_spec.fixed_b0)
        .unwrap_or(a0_val)
        .max(1e-12);

    let parameters: Vec<KineticParameterEstimate> = fit_spec
        .param_names
        .iter()
        .enumerate()
        .map(|(j, name)| {
            let val = params[j];
            let se_raw = cov_diag[j].max(0.0).sqrt() * se_inflation;
            let se = if se_raw.is_finite() { se_raw } else { 0.0 };
            let ci_lo_raw = val - t_crit * se;
            let ci_hi_raw = val + t_crit * se;
            let ci95_lo = if ci_lo_raw.is_finite() {
                ci_lo_raw
            } else {
                val
            };
            let ci95_hi = if ci_hi_raw.is_finite() {
                ci_hi_raw
            } else {
                val
            };

            let mut bound_hit = false;
            let mut unidentifiable = false;
            let mut reasons = Vec::new();

            if fit_spec.is_log_param[j] {
                if best_theta[j].abs() >= 34.5 {
                    bound_hit = true;
                    unidentifiable = true;
                    reasons.push(format!("hit log-space clamp theta={:.2}", best_theta[j]));
                }
                let k_eff = match model {
                    KineticModelKind::ZeroOrder => val / a0_val,
                    KineticModelKind::FirstOrder
                    | KineticModelKind::ReversibleFirstOrder
                    | KineticModelKind::ConsecutiveFirstOrder => val,
                    KineticModelKind::SecondOrderHomodimer => val * a0_val,
                    KineticModelKind::SecondOrderHetero => val * a0_val.max(b0_val),
                    KineticModelKind::SecondOrderConsecutiveAbip => {
                        if Some(j) == fit_spec.idx_k1 {
                            val * a0_val.max(b0_val)
                        } else {
                            val
                        }
                    }
                    KineticModelKind::NoReaction => 0.0,
                };
                if dt_min.is_finite() && k_eff * dt_min > 3.0 {
                    unidentifiable = true;
                    reasons.push(format!(
                        "exceeds sampling resolution (k_eff*dt_min={:.2} > 3.0)",
                        k_eff * dt_min
                    ));
                }
                if k_eff * t_span < 1e-4 {
                    unidentifiable = true;
                    reasons.push(format!(
                        "below time-span sensitivity (k_eff*t_span={:.2e} < 1e-4)",
                        k_eff * t_span
                    ));
                }
                if near_singular[j] {
                    unidentifiable = true;
                    reasons.push("near-singular Jacobian curvature".to_string());
                }
                if val > 0.0 && se / val > 1.0 {
                    unidentifiable = true;
                    reasons.push(format!("relative SE {:.2} > 1.0", se / val));
                }
            }

            if bound_hit || unidentifiable {
                warnings.push(format!(
                    "Parameter '{name}' in {model:?} is {} (value={val:.3e}): {}",
                    if bound_hit {
                        "bound-hit and unidentifiable"
                    } else {
                        "unidentifiable"
                    },
                    reasons.join("; ")
                ));
            }

            KineticParameterEstimate {
                name: name.clone(),
                value: val,
                std_err: se,
                ci95_lo,
                ci95_hi,
                unit: fit_spec.param_units[j].clone(),
                bound_hit,
                unidentifiable,
            }
        })
        .collect();

    // Information criteria (Burnham & Anderson 2002): K = n_params + 1 (includes residual variance).
    let n_f = n_obs as f64;
    let k_f = (n_params + 1) as f64;
    let rss_safe = (rss / n_f).max(1e-24);
    let aic = n_f * rss_safe.ln() + 2.0 * k_f;
    let aicc = if n_f > k_f + 1.0 {
        aic + (2.0 * k_f * (k_f + 1.0)) / (n_f - k_f - 1.0)
    } else {
        warnings
            .push("Sample size too small for finite-sample AICc correction; using AIC".to_string());
        aic
    };
    let bic = n_f * rss_safe.ln() + k_f * n_f.ln();

    let mass_balance_max_err_pct =
        compute_fit_mass_balance_err_pct(&fit_spec.observed, &fit_spec.stoich_weights);

    Ok(KineticFitResult {
        model,
        parameters,
        times_s: table.times_s.clone(),
        species_names: fit_spec.species_names,
        observed: fit_spec.observed,
        fitted,
        residuals,
        rss,
        rmse,
        r_squared,
        aicc,
        bic,
        mass_balance_max_err_pct,
        converged: best_conv,
        iterations: best_iters,
        warnings,
    })
}

/// Fit all candidate kinetic models on an identical common observation set and rank them by
/// `AICc` (returning the best fit and Akaike weights).
pub fn select_best_kinetic_model(
    table: &TrajectoryTable,
    candidates: &[KineticModelKind],
    config: &KineticFitConfig,
) -> Result<(KineticFitResult, Vec<ModelComparisonRow>), String> {
    if candidates.is_empty() {
        return Err("Model selection requires at least one candidate KineticModelKind".to_string());
    }

    let mut eval_candidates = Vec::with_capacity(candidates.len() + 1);
    for &model in candidates {
        if !eval_candidates.contains(&model) {
            eval_candidates.push(model);
        }
    }
    if candidates.len() >= 2 && !eval_candidates.contains(&KineticModelKind::NoReaction) {
        eval_candidates.push(KineticModelKind::NoReaction);
    }

    let mut fits = Vec::with_capacity(eval_candidates.len());
    let mut skipped_warnings = Vec::new();
    for model in eval_candidates {
        match fit_kinetic_model_inner(table, model, config, true) {
            Ok(res) => fits.push(res),
            Err(err) => skipped_warnings.push(format!("Skipped {model:?}: {err}")),
        }
    }
    if fits.is_empty() {
        return Err(format!(
            "All candidate kinetic models failed: {}",
            skipped_warnings.join("; ")
        ));
    }

    fits.sort_by(|a, b| {
        a.aicc
            .total_cmp(&b.aicc)
            .then_with(|| a.rss.total_cmp(&b.rss))
    });
    let min_aicc = fits[0].aicc;
    let raw_weights: Vec<f64> = fits
        .iter()
        .map(|f| (-0.5 * (f.aicc - min_aicc)).exp())
        .collect();
    let w_sum: f64 = raw_weights.iter().sum();

    let rows: Vec<ModelComparisonRow> = fits
        .iter()
        .zip(raw_weights.iter())
        .map(|(f, &w)| ModelComparisonRow {
            model: f.model,
            num_params: f.parameters.len(),
            rss: f.rss,
            rmse: f.rmse,
            r_squared: f.r_squared,
            aicc: f.aicc,
            bic: f.bic,
            akaike_weight: if w_sum > 0.0 { w / w_sum } else { 0.0 },
        })
        .collect();

    let mut best_fit = fits.remove(0);
    if best_fit
        .parameters
        .iter()
        .any(|p| p.unidentifiable || p.bound_hit)
    {
        best_fit.warnings.push(
            "Top AICc model contains unidentifiable or bound-hit rate parameter(s); prefer a simpler model or NoReaction."
                .to_string(),
        );
    }
    best_fit.warnings.extend(skipped_warnings);
    Ok((best_fit, rows))
}

/// Perform Burés (2016) catalytic Variable Time Normalization Analysis (`VTNA`) over candidate orders.
pub fn analyze_vtna(runs: &[VtnaRun], order_grid: &[f64]) -> Result<VtnaResult, String> {
    if runs.len() < 2 {
        return Err("VTNA requires at least two experimental runs".to_string());
    }
    if order_grid.is_empty() {
        return Err("VTNA requires a non-empty order_grid".to_string());
    }
    for &order in order_grid {
        if !order.is_finite() {
            return Err("VTNA order_grid contains non-finite value".to_string());
        }
    }
    for run in runs {
        let n = run.times_s.len();
        if n < 2 {
            return Err(format!(
                "VTNA run '{}' must have at least 2 timepoints",
                run.label
            ));
        }
        if run.catalyst_conc.len() != n || run.product_or_substrate_conc.len() != n {
            return Err(format!(
                "VTNA run '{}' has mismatched vector lengths",
                run.label
            ));
        }
        for i in 0..n {
            if !run.times_s[i].is_finite()
                || !run.catalyst_conc[i].is_finite()
                || !run.product_or_substrate_conc[i].is_finite()
            {
                return Err(format!(
                    "VTNA run '{}' contains non-finite values at index {i}",
                    run.label
                ));
            }
            if run.catalyst_conc[i] < 0.0 {
                return Err(format!(
                    "VTNA run '{}' has negative catalyst concentration at index {i}",
                    run.label
                ));
            }
            if i > 0 && run.times_s[i] <= run.times_s[i - 1] {
                return Err(format!(
                    "VTNA run '{}' times_s must be strictly increasing",
                    run.label
                ));
            }
        }
    }

    let mut candidates = Vec::with_capacity(order_grid.len());
    let mut best_order = f64::NAN;
    let mut best_rmse = f64::INFINITY;
    let mut best_r2 = 0.0_f64;
    let mut best_norm_times = Vec::new();

    for &order in order_grid {
        let Some(norm_times) = compute_vtna_normalized_times(runs, order) else {
            continue;
        };
        let u_lo = norm_times
            .iter()
            .filter_map(|u| u.first().copied())
            .fold(f64::NEG_INFINITY, f64::max);
        let u_hi = norm_times
            .iter()
            .filter_map(|u| u.last().copied())
            .fold(f64::INFINITY, f64::min);
        if !u_lo.is_finite() || !u_hi.is_finite() || u_hi <= u_lo {
            continue;
        }

        let eval_grid = build_vtna_eval_grid(&norm_times, u_lo, u_hi);
        if eval_grid.len() < 2 {
            continue;
        }
        let splines: Vec<PchipSpline> = norm_times
            .iter()
            .zip(runs.iter())
            .map(|(u, r)| PchipSpline::build(u, &r.product_or_substrate_conc))
            .collect();

        let n_runs = runs.len();
        let n_grid = eval_grid.len();
        let mut interp = vec![vec![0.0; n_runs]; n_grid];
        let mut total_y = 0.0_f64;
        for (&u, grid_row) in eval_grid.iter().zip(interp.iter_mut()) {
            for (r, sp) in splines.iter().enumerate() {
                let y = sp.eval(u);
                grid_row[r] = y;
                total_y += y;
            }
        }
        let n_total = (n_runs * n_grid) as f64;
        let global_mean = total_y / n_total;

        let mut ss_res = 0.0_f64;
        let mut ss_tot = 0.0_f64;
        for grid_row in &interp {
            let mean_g = grid_row.iter().sum::<f64>() / (n_runs as f64);
            for &val in grid_row {
                let d_res = val - mean_g;
                let d_tot = val - global_mean;
                ss_res += d_res * d_res;
                ss_tot += d_tot * d_tot;
            }
        }
        let rmse = (ss_res / n_total).sqrt();
        let r2 = if ss_tot > 0.0 {
            1.0 - ss_res / ss_tot
        } else {
            1.0
        };
        candidates.push(VtnaOrderCandidate {
            order,
            overlay_rmse: rmse,
            overlay_r2: r2,
        });
        if rmse < best_rmse {
            best_rmse = rmse;
            best_r2 = r2;
            best_order = order;
            best_norm_times = norm_times;
        }
    }

    if candidates.is_empty() {
        return Err(
            "No VTNA candidate order produced a valid overlapping normalized time axis".to_string(),
        );
    }

    let order_uncertainty = compute_vtna_order_uncertainty(&candidates, best_order, best_rmse);

    Ok(VtnaResult {
        candidates,
        best_order,
        best_rmse,
        best_r2,
        normalized_times: best_norm_times,
        order_uncertainty,
    })
}

/// Fit Eyring transition-state (`ΔH‡`, `ΔS‡`) and Arrhenius (`Ea`, `ln A`) parameters from rate vs temperature data.
pub fn fit_eyring_arrhenius(
    points: &[TempRatePoint],
) -> Result<(EyringResult, ArrheniusResult), String> {
    if points.len() < 3 {
        return Err(
            "Eyring/Arrhenius regression requires at least 3 (T, k) points for 95% CIs".to_string(),
        );
    }
    for (i, pt) in points.iter().enumerate() {
        if !pt.temperature_k.is_finite() || pt.temperature_k <= 0.0 {
            return Err(format!("Temperature at index {i} must be finite and > 0 K"));
        }
        if !pt.rate_constant.is_finite() || pt.rate_constant <= 0.0 {
            return Err(format!("Rate constant at index {i} must be finite and > 0"));
        }
    }

    let inv_t: Vec<f64> = points.iter().map(|p| 1.0 / p.temperature_k).collect();
    let y_eyring: Vec<f64> = points
        .iter()
        .map(|p| (p.rate_constant / p.temperature_k).ln())
        .collect();
    let y_arrh: Vec<f64> = points.iter().map(|p| p.rate_constant.ln()).collect();

    let ey = ols_line(&inv_t, &y_eyring)?;
    let ar = ols_line(&inv_t, &y_arrh)?;
    let df = points.len() - 2;
    let t_crit = t_crit_95(df);

    let ln_kb_over_h = (BOLTZMANN_J_PER_K / PLANCK_J_S).ln();
    let dh_kj = -ey.slope * GAS_CONST_J_PER_MOL_K / 1000.0;
    let dh_se = ey.se_slope * GAS_CONST_J_PER_MOL_K / 1000.0;
    let ds_j = (ey.intercept - ln_kb_over_h) * GAS_CONST_J_PER_MOL_K;
    let ds_se = ey.se_intercept * GAS_CONST_J_PER_MOL_K;
    let dg_298 = dh_kj - REF_TEMP_K * ds_j / 1000.0;

    let eyring = EyringResult {
        dh_kj_per_mol: KineticParameterEstimate {
            name: "dH_dagger".to_string(),
            value: dh_kj,
            std_err: dh_se,
            ci95_lo: dh_kj - t_crit * dh_se,
            ci95_hi: dh_kj + t_crit * dh_se,
            unit: "kJ/mol".to_string(),
            bound_hit: false,
            unidentifiable: false,
        },
        ds_j_per_mol_k: KineticParameterEstimate {
            name: "dS_dagger".to_string(),
            value: ds_j,
            std_err: ds_se,
            ci95_lo: ds_j - t_crit * ds_se,
            ci95_hi: ds_j + t_crit * ds_se,
            unit: "J/(mol*K)".to_string(),
            bound_hit: false,
            unidentifiable: false,
        },
        dg_298_kj_per_mol: dg_298,
        r_squared: ey.r_squared,
        residuals: ey.residuals,
    };

    let ea_kj = -ar.slope * GAS_CONST_J_PER_MOL_K / 1000.0;
    let ea_se = ar.se_slope * GAS_CONST_J_PER_MOL_K / 1000.0;
    let arrhenius = ArrheniusResult {
        ea_kj_per_mol: KineticParameterEstimate {
            name: "Ea".to_string(),
            value: ea_kj,
            std_err: ea_se,
            ci95_lo: ea_kj - t_crit * ea_se,
            ci95_hi: ea_kj + t_crit * ea_se,
            unit: "kJ/mol".to_string(),
            bound_hit: false,
            unidentifiable: false,
        },
        ln_a: KineticParameterEstimate {
            name: "ln_A".to_string(),
            value: ar.intercept,
            std_err: ar.se_intercept,
            ci95_lo: ar.intercept - t_crit * ar.se_intercept,
            ci95_hi: ar.intercept + t_crit * ar.se_intercept,
            unit: "ln(unit)".to_string(),
            bound_hit: false,
            unidentifiable: false,
        },
        r_squared: ar.r_squared,
        residuals: ar.residuals,
    };

    Ok((eyring, arrhenius))
}

// ============================================================================
// Internal Helpers: Integration, Deconvolution & Normalization
// ============================================================================

fn validate_spectrum_finite(spec: &Spectrum1D, ti: usize) -> Result<(), String> {
    if spec.real.is_empty() {
        return Err(format!("Empty spectrum at timepoint {ti}"));
    }
    if spec.real.len() != spec.axis.size {
        return Err(format!("Spectrum axis/data mismatch at timepoint {ti}"));
    }
    if spec.real.iter().any(|v| !v.is_finite()) {
        return Err(format!("Non-finite spectral intensity at timepoint {ti}"));
    }
    Ok(())
}

fn estimate_noise_sigma_mad(y: &[f64]) -> f64 {
    if y.len() < 3 {
        return 0.0;
    }
    let mut diffs: Vec<f64> = y.windows(2).map(|w| (w[1] - w[0]).abs()).collect();
    diffs.sort_by(|a, b| a.total_cmp(b));
    let mid = diffs.len() / 2;
    let mad = if diffs.len() % 2 == 1 {
        diffs[mid]
    } else {
        0.5 * (diffs[mid - 1] + diffs[mid])
    };
    mad / (0.674_489_750_196_081_7 * 2.0_f64.sqrt())
}

fn integrate_window_trapezoid(
    spec: &Spectrum1D,
    a: f64,
    b: f64,
    sigma: f64,
) -> Result<(f64, f64), String> {
    let lo = a.min(b);
    let hi = a.max(b);
    if lo == hi {
        return Err(format!("Zero-width ROI window [{lo:.4}, {hi:.4}] ppm"));
    }

    let axis = &spec.axis;
    let mut pts: Vec<(f64, f64)> = Vec::new();
    for (i, &val) in spec.real.iter().enumerate() {
        let ppm = axis.index_to_ppm(i as f64);
        if ppm > lo && ppm < hi {
            pts.push((ppm, val));
        }
    }

    // Add interpolated endpoints when within the axis domain for bin-edge accuracy.
    if lo >= axis.min_ppm() && lo <= axis.max_ppm() {
        pts.push((lo, sample_spectrum_ppm(spec, lo)));
    }
    if hi >= axis.min_ppm() && hi <= axis.max_ppm() {
        pts.push((hi, sample_spectrum_ppm(spec, hi)));
    }

    pts.sort_by(|p, q| p.0.total_cmp(&q.0));
    if pts.len() < 2 {
        return Err(format!(
            "ROI window [{lo:.4}, {hi:.4}] ppm contains fewer than 2 points"
        ));
    }

    let mut area = 0.0_f64;
    let mut w_sq = 0.0_f64;
    let n = pts.len();
    for i in 0..n {
        if i + 1 < n {
            let dx = pts[i + 1].0 - pts[i].0;
            area += 0.5 * (pts[i].1 + pts[i + 1].1) * dx;
        }
        let w = if i == 0 {
            0.5 * (pts[1].0 - pts[0].0)
        } else if i + 1 == n {
            0.5 * (pts[n - 1].0 - pts[n - 2].0)
        } else {
            0.5 * (pts[i + 1].0 - pts[i - 1].0)
        };
        w_sq += w * w;
    }
    Ok((area, sigma * w_sq.sqrt()))
}

fn sample_spectrum_ppm(spec: &Spectrum1D, ppm: f64) -> f64 {
    let fidx = spec.axis.ppm_to_index(ppm);
    let max_i = spec.real.len() - 1;
    if fidx <= 0.0 {
        return spec.real[0];
    }
    if fidx >= max_i as f64 {
        return spec.real[max_i];
    }
    let i0 = fidx.floor() as usize;
    let frac = fidx - (i0 as f64);
    spec.real[i0] * (1.0 - frac) + spec.real[i0 + 1] * frac
}

fn pseudo_voigt_unit_area(x: f64, x0: f64, fwhm: f64, eta: f64) -> f64 {
    let dx = x - x0;
    let gamma = 0.5 * fwhm;
    let lorentz = (gamma / PI) / (dx * dx + gamma * gamma);
    let sigma = fwhm / (2.0 * (2.0 * LN_2).sqrt());
    let gauss = (-0.5 * (dx / sigma) * (dx / sigma)).exp() / (sigma * (2.0 * PI).sqrt());
    eta * lorentz + (1.0 - eta) * gauss
}

fn resolve_reference<'a>(
    names: impl Iterator<Item = &'a str>,
    ref_name: Option<&str>,
    ref_concentration: Option<f64>,
    warnings: &mut Vec<String>,
) -> Result<(Option<usize>, f64), String> {
    let Some(name) = ref_name else {
        if let Some(c) = ref_concentration {
            if !c.is_finite() || c <= 0.0 {
                return Err("ref_concentration must be finite and > 0".to_string());
            }
        }
        return Ok((None, 1.0));
    };
    let idx = names
        .enumerate()
        .find_map(|(i, n)| if n == name { Some(i) } else { None })
        .ok_or_else(|| format!("Reference species '{name}' not found"))?;
    let c_std = match ref_concentration {
        Some(c) => {
            if !c.is_finite() || c <= 0.0 {
                return Err("ref_concentration must be finite and > 0".to_string());
            }
            c
        }
        None => {
            warnings.push(format!(
                "No ref_concentration provided for '{name}'; normalizing relative to 1.0"
            ));
            1.0
        }
    };
    Ok((Some(idx), c_std))
}

type NormalizedSeries = (Vec<Vec<f64>>, Vec<Vec<f64>>);

fn normalize_trajectories(
    raw_integrals: &[Vec<f64>],
    raw_errs: &[Vec<f64>],
    proton_counts: &[f64],
    ref_idx: Option<usize>,
    ref_conc: f64,
) -> Result<NormalizedSeries, String> {
    let n_s = raw_integrals.len();
    let n_t = raw_integrals[0].len();
    let mut concs = vec![vec![0.0; n_t]; n_s];
    let mut errs = vec![vec![0.0; n_t]; n_s];

    for t in 0..n_t {
        if let Some(ri) = ref_idx {
            let i_std = raw_integrals[ri][t];
            if !i_std.is_finite() || i_std <= 0.0 {
                return Err(format!(
                    "Internal standard integral must be positive and finite at timepoint {t} (got {i_std})"
                ));
            }
            let norm_std = i_std / proton_counts[ri];
            let rel_err_std = raw_errs[ri][t] / i_std;
            for i in 0..n_s {
                let norm_i = raw_integrals[i][t] / proton_counts[i];
                let c = ref_conc * norm_i / norm_std;
                concs[i][t] = c;
                errs[i][t] = if i == ri {
                    0.0
                } else {
                    let scale = ref_conc / (proton_counts[i] * norm_std);
                    (scale * raw_errs[i][t]).hypot(c * rel_err_std)
                };
            }
        } else {
            for i in 0..n_s {
                concs[i][t] = raw_integrals[i][t] / proton_counts[i];
                errs[i][t] = raw_errs[i][t] / proton_counts[i];
            }
        }
    }
    Ok((concs, errs))
}

fn compute_mass_balance_pct(
    species: &[SpeciesTrajectory],
    n_t: usize,
    warnings: &mut Vec<String>,
) -> Vec<f64> {
    let reacting: Vec<&SpeciesTrajectory> = species
        .iter()
        .filter(|s| {
            matches!(
                s.role,
                SpeciesRole::Reactant | SpeciesRole::Intermediate | SpeciesRole::Product
            )
        })
        .collect();
    if reacting.is_empty() {
        return Vec::new();
    }
    let sum0: f64 = reacting.iter().map(|s| s.concentrations[0]).sum();
    if !sum0.is_finite() || sum0 <= 0.0 {
        warnings.push("Mass balance skipped because initial reacting sum is <= 0".to_string());
        return Vec::new();
    }
    (0..n_t)
        .map(|t| {
            let sum_t: f64 = reacting.iter().map(|s| s.concentrations[t]).sum();
            100.0 * sum_t / sum0
        })
        .collect()
}

// ============================================================================
// Internal Helpers: Kinetic Models & Levenberg-Marquardt
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpeciesSlot {
    A,
    /// Intermediate `I` (or `B` in `A -> B -> C` / `A + B -> I -> P`).
    B,
    /// Product `P` (or `C` in `A -> B -> C`).
    C,
    /// Secondary reactant `B` in bimolecular models; predicted as constant `B0_spectator`
    /// in non-bimolecular models when included in the common observation set.
    ReactantB,
}

struct FitProblem {
    species_names: Vec<String>,
    slots: Vec<SpeciesSlot>,
    observed: Vec<Vec<f64>>,
    stoich_weights: Vec<f64>,
    param_names: Vec<String>,
    param_units: Vec<String>,
    is_log_param: Vec<bool>,
    param_lo: Vec<f64>,
    idx_k1: Option<usize>,
    idx_k2: Option<usize>,
    idx_a0: usize,
    idx_b0: Option<usize>,
    idx_i0: Option<usize>,
    idx_p0: Option<usize>,
    idx_b_spec: Option<usize>,
    fixed_b0: Option<f64>,
}

fn validate_trajectory_table(table: &TrajectoryTable) -> Result<(), String> {
    let n_t = table.times_s.len();
    if n_t < 3 {
        return Err("Kinetic fitting requires at least 3 timepoints".to_string());
    }
    if table.species.is_empty() {
        return Err("Kinetic fitting requires at least one species trajectory".to_string());
    }
    for i in 0..n_t {
        if !table.times_s[i].is_finite() {
            return Err(format!("Non-finite time_s at index {i}"));
        }
        if i > 0 && table.times_s[i] <= table.times_s[i - 1] {
            return Err("Trajectory times_s must be strictly increasing".to_string());
        }
    }
    for sp in &table.species {
        if sp.concentrations.len() != n_t {
            return Err(format!(
                "Species '{}' length mismatch: expected {n_t}, got {}",
                sp.name,
                sp.concentrations.len()
            ));
        }
        if sp.concentrations.iter().any(|v| !v.is_finite()) {
            return Err(format!(
                "Species '{}' contains non-finite concentration values",
                sp.name
            ));
        }
    }
    Ok(())
}

fn build_fit_problem(
    table: &TrajectoryTable,
    model: KineticModelKind,
    config: &KineticFitConfig,
    include_unmodeled_species: bool,
) -> Result<(FitProblem, Vec<String>), String> {
    let mut warnings = Vec::new();
    let unit = if table.concentration_unit.is_empty() {
        "conc".to_string()
    } else {
        table.concentration_unit.clone()
    };

    let reactants: Vec<&SpeciesTrajectory> = table
        .species
        .iter()
        .filter(|s| s.role == SpeciesRole::Reactant)
        .collect();
    let intermediates: Vec<&SpeciesTrajectory> = table
        .species
        .iter()
        .filter(|s| s.role == SpeciesRole::Intermediate)
        .collect();
    let products: Vec<&SpeciesTrajectory> = table
        .species
        .iter()
        .filter(|s| s.role == SpeciesRole::Product)
        .collect();
    let fallback: Vec<&SpeciesTrajectory> = table
        .species
        .iter()
        .filter(|s| !matches!(s.role, SpeciesRole::InternalStandard | SpeciesRole::Solvent))
        .collect();

    let pick_a = reactants
        .first()
        .or_else(|| fallback.first())
        .copied()
        .ok_or_else(|| "No reactant species available for kinetic fitting".to_string())?;
    let pick_rb = reactants.get(1).copied();
    let pick_i = intermediates.first().copied().or_else(|| {
        if reactants.is_empty() && fallback.len() >= 2 {
            Some(fallback[1])
        } else {
            None
        }
    });
    let pick_p = products.first().copied().or_else(|| {
        if reactants.is_empty() && fallback.len() >= 3 {
            Some(fallback[2])
        } else {
            None
        }
    });

    let is_bimolecular = matches!(
        model,
        KineticModelKind::SecondOrderHetero | KineticModelKind::SecondOrderConsecutiveAbip
    );
    let has_intermediate = matches!(
        model,
        KineticModelKind::ConsecutiveFirstOrder | KineticModelKind::SecondOrderConsecutiveAbip
    );

    if is_bimolecular && config.initial_b0.is_none() && pick_rb.is_none() {
        return Err(format!(
            "{model:?} requires either a second Reactant species or config.initial_b0"
        ));
    }

    // Build canonical observation list: always [A, ReactantB?, I?, P?] when in common-set mode.
    let mut species_names = Vec::new();
    let mut slots = Vec::new();
    let mut observed = Vec::new();
    let mut stoich_weights = Vec::new();

    species_names.push(pick_a.name.clone());
    slots.push(SpeciesSlot::A);
    observed.push(pick_a.concentrations.clone());
    stoich_weights.push(1.0);

    let mut obs_rb = false;
    let mut obs_i = false;
    let mut obs_p = false;

    if config.fit_all_available_species {
        let is_null = model == KineticModelKind::NoReaction;
        if let Some(rb) = pick_rb {
            if is_null || is_bimolecular || include_unmodeled_species {
                species_names.push(rb.name.clone());
                slots.push(SpeciesSlot::ReactantB);
                observed.push(rb.concentrations.clone());
                // Track A (+ I) + P separately for stoichiometric mass-balance closure.
                stoich_weights.push(0.0);
                obs_rb = true;
            }
        }
        if let Some(inter) = pick_i {
            if is_null || has_intermediate || include_unmodeled_species {
                species_names.push(inter.name.clone());
                slots.push(SpeciesSlot::B);
                observed.push(inter.concentrations.clone());
                stoich_weights.push(if has_intermediate { 1.0 } else { 0.0 });
                obs_i = true;
            }
        }
        if let Some(prod) = pick_p {
            species_names.push(prod.name.clone());
            slots.push(SpeciesSlot::C);
            observed.push(prod.concentrations.clone());
            stoich_weights.push(if model == KineticModelKind::SecondOrderHomodimer {
                2.0
            } else {
                1.0
            });
            obs_p = true;
        }
    }

    // Build parameter layout explicitly (no fragile positional indexing).
    let mut param_names = Vec::new();
    let mut param_units = Vec::new();
    let mut is_log_param = Vec::new();
    let mut param_lo = Vec::new();

    if model == KineticModelKind::NoReaction {
        for sp in &table.species {
            if !matches!(
                sp.role,
                SpeciesRole::InternalStandard | SpeciesRole::Solvent
            ) && !species_names.contains(&sp.name)
            {
                warnings.push(format!(
                    "Tracked species '{}' (role={:?}) was omitted from the kinetic observation set; assign Reactant/Intermediate/Product role to include it.",
                    sp.name, sp.role
                ));
            }
        }
        for name in &species_names {
            param_names.push(format!("{name}_mean"));
            param_units.push(unit.clone());
            is_log_param.push(false);
            param_lo.push(f64::NEG_INFINITY);
        }
        return Ok((
            FitProblem {
                species_names,
                slots,
                observed,
                stoich_weights,
                param_names,
                param_units,
                is_log_param,
                param_lo,
                idx_k1: None,
                idx_k2: None,
                idx_a0: 0,
                idx_b0: None,
                idx_i0: None,
                idx_p0: None,
                idx_b_spec: None,
                fixed_b0: None,
            },
            warnings,
        ));
    }

    let mut push_param = |name: &str, punit: String, is_log: bool, lo: f64| -> usize {
        let idx = param_names.len();
        param_names.push(name.to_string());
        param_units.push(punit);
        is_log_param.push(is_log);
        param_lo.push(lo);
        idx
    };

    let (idx_k1, idx_k2) = match model {
        KineticModelKind::ZeroOrder => {
            let k1 = push_param("k", format!("{unit}/s"), true, -35.0);
            (Some(k1), None)
        }
        KineticModelKind::FirstOrder => {
            let k1 = push_param("k", "s^-1".to_string(), true, -35.0);
            (Some(k1), None)
        }
        KineticModelKind::ReversibleFirstOrder => {
            let kf = push_param("kf", "s^-1".to_string(), true, -35.0);
            let kr = push_param("kr", "s^-1".to_string(), true, -35.0);
            (Some(kf), Some(kr))
        }
        KineticModelKind::ConsecutiveFirstOrder => {
            let k1 = push_param("k1", "s^-1".to_string(), true, -35.0);
            let k2 = push_param("k2", "s^-1".to_string(), true, -35.0);
            (Some(k1), Some(k2))
        }
        KineticModelKind::SecondOrderHomodimer => {
            let k = push_param("k", format!("{unit}^-1 s^-1"), true, -35.0);
            (Some(k), None)
        }
        KineticModelKind::SecondOrderHetero => {
            let k = push_param("k", format!("{unit}^-1 s^-1"), true, -35.0);
            (Some(k), None)
        }
        KineticModelKind::SecondOrderConsecutiveAbip => {
            let k1 = push_param("k1", format!("{unit}^-1 s^-1"), true, -35.0);
            let k2 = push_param("k2", "s^-1".to_string(), true, -35.0);
            (Some(k1), Some(k2))
        }
        KineticModelKind::NoReaction => (None, None),
    };

    let idx_a0 = push_param("A0", unit.clone(), false, 1e-12);
    let idx_b0 = if is_bimolecular && config.initial_b0.is_none() {
        Some(push_param("B0", unit.clone(), false, 1e-12))
    } else {
        None
    };
    let idx_i0 = if has_intermediate && obs_i {
        Some(push_param("I0", unit.clone(), false, 0.0))
    } else {
        None
    };
    let idx_p0 = if obs_p {
        Some(push_param("P0", unit.clone(), false, 0.0))
    } else {
        None
    };
    let idx_b_spec = if !is_bimolecular && obs_rb {
        Some(push_param("B0_spectator", unit, false, 0.0))
    } else {
        None
    };

    for sp in &table.species {
        if !matches!(
            sp.role,
            SpeciesRole::InternalStandard | SpeciesRole::Solvent
        ) && !species_names.contains(&sp.name)
        {
            warnings.push(format!(
                "Tracked species '{}' (role={:?}) was omitted from the kinetic observation set; assign Reactant/Intermediate/Product role to include it.",
                sp.name, sp.role
            ));
        }
    }

    Ok((
        FitProblem {
            species_names,
            slots,
            observed,
            stoich_weights,
            param_names,
            param_units,
            is_log_param,
            param_lo,
            idx_k1,
            idx_k2,
            idx_a0,
            idx_b0,
            idx_i0,
            idx_p0,
            idx_b_spec,
            fixed_b0: config.initial_b0,
        },
        warnings,
    ))
}

fn eval_model(
    rel_t: &[f64],
    params: &[f64],
    spec: &FitProblem,
    model: KineticModelKind,
) -> Vec<Vec<f64>> {
    let n_t = rel_t.len();
    let mut out = vec![vec![0.0; n_t]; spec.slots.len()];
    let a0 = params[spec.idx_a0];
    let p0 = spec.idx_p0.map(|i| params[i]).unwrap_or(0.0);
    let i0 = spec.idx_i0.map(|i| params[i]).unwrap_or(0.0);
    let b_spec = spec.idx_b_spec.map(|i| params[i]).unwrap_or(0.0);

    if model == KineticModelKind::NoReaction {
        for (si, row) in out.iter_mut().enumerate() {
            let c = params.get(si).copied().unwrap_or(0.0);
            row.fill(c);
        }
        return out;
    }

    if model == KineticModelKind::SecondOrderConsecutiveAbip {
        let k1 = spec.idx_k1.map(|i| params[i]).unwrap_or(0.0);
        let k2 = spec.idx_k2.map(|i| params[i]).unwrap_or(0.0);
        let b0 = spec
            .idx_b0
            .map(|i| params[i])
            .or(spec.fixed_b0)
            .unwrap_or(a0);
        let traj = eval_abip_trajectory(rel_t, a0, b0, i0, p0, k1, k2);
        for (ti, st) in traj.iter().enumerate() {
            for (si, slot) in spec.slots.iter().enumerate() {
                out[si][ti] = match slot {
                    SpeciesSlot::A => st[0],
                    SpeciesSlot::ReactantB => st[1],
                    SpeciesSlot::B => st[2],
                    SpeciesSlot::C => st[3],
                };
            }
        }
        return out;
    }

    for (ti, &t) in rel_t.iter().enumerate() {
        let (a_val, b_val, c_val, rb_val) = match model {
            KineticModelKind::ZeroOrder => {
                let k = spec.idx_k1.map(|i| params[i]).unwrap_or(0.0);
                let a = (a0 - k * t).max(0.0);
                (a, 0.0, p0 + (a0 - a), b_spec)
            }
            KineticModelKind::FirstOrder => {
                let k = spec.idx_k1.map(|i| params[i]).unwrap_or(0.0);
                let e = (-k * t).exp();
                (a0 * e, 0.0, p0 + a0 * (1.0 - e), b_spec)
            }
            KineticModelKind::ReversibleFirstOrder => {
                let kf = spec.idx_k1.map(|i| params[i]).unwrap_or(0.0);
                let kr = spec.idx_k2.map(|i| params[i]).unwrap_or(0.0);
                let m = a0 + p0;
                let s = kf + kr;
                if s <= 0.0 {
                    (a0, 0.0, p0, b_spec)
                } else {
                    let a_eq = m * kr / s;
                    let a = a_eq + (a0 - a_eq) * (-s * t).exp();
                    let c = m - a;
                    (a, 0.0, c, b_spec)
                }
            }
            KineticModelKind::ConsecutiveFirstOrder => {
                let k1 = spec.idx_k1.map(|i| params[i]).unwrap_or(0.0);
                let k2 = spec.idx_k2.map(|i| params[i]).unwrap_or(0.0);
                let a = a0 * (-k1 * t).exp();
                let eps = k2 - k1;
                let k_avg = 0.5 * (k1 + k2);
                let x = 0.5 * eps * t;
                // Cancellation-free evaluation of (exp(-k1*t) - exp(-k2*t)) / (k2 - k1).
                let diff_ratio = if x.abs() < 1e-4 {
                    t * (-k_avg * t).exp() * (1.0 + (x * x) / 6.0 + (x * x * x * x) / 120.0)
                } else {
                    ((-k1 * t).exp() - (-k2 * t).exp()) / eps
                };
                let b = i0 * (-k2 * t).exp() + a0 * k1 * diff_ratio;
                let c = p0 + (a0 - a) + (i0 - b);
                (a, b, c, b_spec)
            }
            KineticModelKind::SecondOrderHomodimer => {
                let k = spec.idx_k1.map(|i| params[i]).unwrap_or(0.0);
                let a = a0 / (1.0 + 2.0 * k * a0 * t);
                let c = p0 + 0.5 * (a0 - a);
                (a, 0.0, c, b_spec)
            }
            KineticModelKind::SecondOrderHetero => {
                let k = spec.idx_k1.map(|i| params[i]).unwrap_or(0.0);
                let b0 = spec
                    .idx_b0
                    .map(|i| params[i])
                    .or(spec.fixed_b0)
                    .unwrap_or(a0);
                let a = eval_second_order_hetero_a(a0, b0, k, t);
                let c = p0 + (a0 - a);
                let rb = b0 - (a0 - a);
                (a, 0.0, c, rb)
            }
            KineticModelKind::SecondOrderConsecutiveAbip | KineticModelKind::NoReaction => {
                unreachable!()
            }
        };

        for (si, slot) in spec.slots.iter().enumerate() {
            out[si][ti] = match slot {
                SpeciesSlot::A => a_val,
                SpeciesSlot::B => b_val,
                SpeciesSlot::C => c_val,
                SpeciesSlot::ReactantB => rb_val,
            };
        }
    }
    out
}

/// Integrate `A + B -> I -> P` from `(a0, b0, i0, p0)` with rate constants `k1, k2`.
///
/// Uses 4th-order Runge–Kutta with sub-stepping for non-stiff intervals (accuracy `< 1e-8`)
/// and switches to exact analytical `[A](t), [B](t)` plus a quadratic exponential integrator
/// for `[I](t)` when stiffness (`k2 * dt` or `k1 * max(A,B) * dt > 10`) would degrade explicit RK4.
fn eval_abip_trajectory(
    rel_t: &[f64],
    a0: f64,
    b0: f64,
    i0: f64,
    p0: f64,
    k1: f64,
    k2: f64,
) -> Vec<[f64; 4]> {
    let n_t = rel_t.len();
    let mut out = Vec::with_capacity(n_t);
    if n_t == 0 {
        return out;
    }

    let k1 = k1.max(0.0);
    let k2 = k2.max(0.0);
    let mut state = [a0.max(0.0), b0.max(0.0), i0.max(0.0), p0.max(0.0)];
    let deriv = |y: [f64; 4]| -> [f64; 4] {
        let a = y[0].max(0.0);
        let b = y[1].max(0.0);
        let inter = y[2].max(0.0);
        let r1 = k1 * a * b;
        let r2 = k2 * inter;
        [-r1, -r1, r1 - r2, r2]
    };
    let add = |y: [f64; 4], d: [f64; 4], s: f64| -> [f64; 4] {
        [
            y[0] + s * d[0],
            y[1] + s * d[1],
            y[2] + s * d[2],
            y[3] + s * d[3],
        ]
    };
    let rate_ab = |t: f64| -> f64 {
        let a = eval_second_order_hetero_a(a0, b0, k1, t);
        let b = (b0 - (a0 - a)).max(0.0);
        k1 * a * b
    };

    for (ti, &t) in rel_t.iter().enumerate() {
        if ti > 0 {
            let t_prev = rel_t[ti - 1];
            let dt = (t - t_prev).max(0.0);
            if dt > 0.0 {
                let r1_max = k1 * state[0].max(state[1]);
                if k2 * dt <= 10.0 && r1_max * dt <= 10.0 {
                    // Non-stiff RK4 with step size bounded by max_rate * h <= 0.025 (error < 1e-8).
                    let max_rate = r1_max + k2;
                    let n_sub = ((dt * max_rate * 40.0).ceil() as usize).clamp(8, 2048);
                    let h = dt / (n_sub as f64);
                    for _ in 0..n_sub {
                        let d1 = deriv(state);
                        let d2 = deriv(add(state, d1, 0.5 * h));
                        let d3 = deriv(add(state, d2, 0.5 * h));
                        let d4 = deriv(add(state, d3, h));
                        state = [
                            (state[0] + (h / 6.0) * (d1[0] + 2.0 * d2[0] + 2.0 * d3[0] + d4[0]))
                                .max(0.0),
                            (state[1] + (h / 6.0) * (d1[1] + 2.0 * d2[1] + 2.0 * d3[1] + d4[1]))
                                .max(0.0),
                            (state[2] + (h / 6.0) * (d1[2] + 2.0 * d2[2] + 2.0 * d3[2] + d4[2]))
                                .max(0.0),
                            (state[3] + (h / 6.0) * (d1[3] + 2.0 * d2[3] + 2.0 * d3[3] + d4[3]))
                                .max(0.0),
                        ];
                    }
                } else {
                    // Stiff regime: exact analytical A(t), B(t) + quadratic exponential integrator for I(t).
                    let mut i_cur = state[2];
                    let mut s_cur = t_prev;
                    let mut knots: Vec<f64> = Vec::new();
                    let tau_ab = if r1_max > 0.0 {
                        (1.0 / r1_max).min(dt)
                    } else {
                        dt
                    };
                    if r1_max * dt > 2.0 {
                        // Resolve rapid initial decay geometrically on the 1/(k1*max(A,B)) timescale.
                        let mut step = (0.05 * tau_ab).max(dt * 1e-12);
                        while s_cur + step < t && knots.len() < 128 {
                            s_cur += step;
                            knots.push(s_cur);
                            step *= 1.35;
                        }
                    } else {
                        let n_sub = ((dt * r1_max * 20.0).ceil() as usize).clamp(16, 128);
                        for k in 1..n_sub {
                            knots.push(t_prev + dt * (k as f64) / (n_sub as f64));
                        }
                    }
                    knots.push(t);

                    let mut s0 = t_prev;
                    for s1 in knots {
                        let h = s1 - s0;
                        if h <= 0.0 {
                            continue;
                        }
                        let r_a = rate_ab(s0);
                        let r_m = rate_ab(0.5 * (s0 + s1));
                        let r_b = rate_ab(s1);
                        let u = k2 * h;
                        let exp_neg_u = (-u).exp();
                        let integral = if u < 1e-3 {
                            (h / 6.0) * (r_a * exp_neg_u + 4.0 * r_m * (-0.5 * u).exp() + r_b)
                        } else {
                            let inv_u = 1.0 / u;
                            let i0_m = (1.0 - exp_neg_u) * inv_u;
                            let i1_m = (1.0 - (1.0 + u) * exp_neg_u) * inv_u * inv_u;
                            let i2_m =
                                (2.0 - (2.0 + 2.0 * u + u * u) * exp_neg_u) * inv_u * inv_u * inv_u;
                            let w_a = 2.0 * i2_m - i1_m;
                            let w_m = 4.0 * i1_m - 4.0 * i2_m;
                            let w_b = i0_m - 3.0 * i1_m + 2.0 * i2_m;
                            h * (w_a * r_a + w_m * r_m + w_b * r_b)
                        };
                        i_cur = (i_cur * exp_neg_u + integral).max(0.0);
                        s0 = s1;
                    }

                    let a_cur = eval_second_order_hetero_a(a0, b0, k1, t);
                    let b_cur = (b0 - (a0 - a_cur)).max(0.0);
                    let p_cur = (p0 + (a0 - a_cur) + (i0 - i_cur)).max(0.0);
                    state = [a_cur, b_cur, i_cur, p_cur];
                }
            }
        }
        out.push(state);
    }
    out
}

/// Exact, overflow-free, cancellation-free analytical `[A](t)` for `A + B -> P`.
fn eval_second_order_hetero_a(a0: f64, b0: f64, k: f64, t: f64) -> f64 {
    if t <= 0.0 || k <= 0.0 || a0 <= 0.0 || b0 <= 0.0 {
        return a0.max(0.0);
    }
    let delta = b0 - a0;
    if delta >= 0.0 {
        let r = delta / a0;
        let x = k * a0 * t;
        let rx = r * x;
        if rx < 1e-4 {
            let s = if rx.abs() < 1e-12 {
                x
            } else {
                -(-rx).exp_m1() / r
            };
            a0 * (-rx).exp() / (1.0 + s)
        } else {
            let e = (-delta * k * t).exp();
            a0 * delta * e / (b0 - a0 * e)
        }
    } else {
        // Symmetric swap: d = a0 - b0 > 0, so [B](t) = eval_pos(b0, a0) and [A](t) = d + [B](t).
        let d = a0 - b0;
        let f = (-d * k * t).exp();
        a0 * d / (a0 - b0 * f)
    }
}

fn unpack_params(theta: &[f64], is_log_param: &[bool]) -> Vec<f64> {
    theta
        .iter()
        .zip(is_log_param.iter())
        .map(|(&th, &is_log)| if is_log { th.exp() } else { th })
        .collect()
}

fn build_multi_starts(spec: &FitProblem, model: KineticModelKind, t_span: f64) -> Vec<Vec<f64>> {
    let a0_est = spec.observed[0].first().copied().unwrap_or(1.0).max(1e-6);
    let b0_est = spec
        .slots
        .iter()
        .position(|s| matches!(s, SpeciesSlot::ReactantB))
        .and_then(|idx| spec.observed[idx].first().copied())
        .or(spec.fixed_b0)
        .unwrap_or(a0_est)
        .max(1e-6);
    let b_spec_est = spec
        .slots
        .iter()
        .position(|s| matches!(s, SpeciesSlot::ReactantB))
        .map(|idx| {
            let row = &spec.observed[idx];
            if row.is_empty() {
                0.0
            } else {
                (row.iter().sum::<f64>() / (row.len() as f64)).max(0.0)
            }
        })
        .unwrap_or(0.0);
    let i0_est = spec
        .slots
        .iter()
        .position(|s| matches!(s, SpeciesSlot::B))
        .and_then(|idx| spec.observed[idx].first().copied())
        .unwrap_or(0.0)
        .max(0.0);
    let p0_est = spec
        .slots
        .iter()
        .position(|s| matches!(s, SpeciesSlot::C))
        .and_then(|idx| spec.observed[idx].first().copied())
        .unwrap_or(0.0)
        .max(0.0);

    let k_base = 2.0 / t_span.max(1e-6);
    let make_vec = |k1_val: f64, k2_val: Option<f64>| -> Vec<f64> {
        let mut th = vec![0.0; spec.param_names.len()];
        if let Some(i) = spec.idx_k1 {
            th[i] = k1_val.max(1e-12).ln().clamp(-35.0, 35.0);
        }
        if let (Some(i), Some(v)) = (spec.idx_k2, k2_val) {
            th[i] = v.max(1e-12).ln().clamp(-35.0, 35.0);
        }
        th[spec.idx_a0] = a0_est.max(spec.param_lo[spec.idx_a0]);
        if let Some(i) = spec.idx_b0 {
            th[i] = b0_est.max(spec.param_lo[i]);
        }
        if let Some(i) = spec.idx_i0 {
            th[i] = i0_est.max(spec.param_lo[i]);
        }
        if let Some(i) = spec.idx_p0 {
            th[i] = p0_est.max(spec.param_lo[i]);
        }
        if let Some(i) = spec.idx_b_spec {
            th[i] = b_spec_est.max(spec.param_lo[i]);
        }
        th
    };

    let mut starts = Vec::new();
    match model {
        KineticModelKind::ZeroOrder => {
            for &mult in &[0.1, 0.5, 1.0, 2.0] {
                starts.push(make_vec(mult * a0_est / t_span, None));
            }
        }
        KineticModelKind::FirstOrder => {
            for &mult in &[0.1, 0.5, 1.0, 3.0, 10.0] {
                starts.push(make_vec(mult * k_base, None));
            }
        }
        KineticModelKind::ReversibleFirstOrder => {
            for &kf_m in &[0.2, 1.0, 4.0] {
                for &ratio in &[0.2, 1.0, 3.0] {
                    let kf = (kf_m * k_base).max(1e-12);
                    starts.push(make_vec(kf, Some(kf * ratio)));
                }
            }
        }
        KineticModelKind::ConsecutiveFirstOrder => {
            for &m1 in &[0.2, 1.0, 3.0] {
                for &m2 in &[0.2, 1.0, 3.0] {
                    starts.push(make_vec(m1 * k_base, Some(m2 * k_base)));
                }
            }
            // Explicit equal-rate start for k1 == k2.
            starts.push(make_vec(k_base, Some(1.02 * k_base)));
        }
        KineticModelKind::SecondOrderHomodimer => {
            for &mult in &[0.1, 0.5, 1.0, 3.0, 10.0] {
                starts.push(make_vec(mult * k_base / a0_est, None));
            }
        }
        KineticModelKind::SecondOrderHetero => {
            let denom = a0_est.max(b0_est);
            for &mult in &[0.1, 0.5, 1.0, 3.0, 10.0] {
                starts.push(make_vec(mult * k_base / denom, None));
            }
        }
        KineticModelKind::SecondOrderConsecutiveAbip => {
            let denom = a0_est.max(b0_est);
            for &m1 in &[0.2, 1.0, 3.0] {
                for &m2 in &[0.2, 1.0, 3.0] {
                    starts.push(make_vec(m1 * k_base / denom, Some(m2 * k_base)));
                }
            }
            starts.push(make_vec(k_base / denom, Some(1.02 * k_base)));
        }
        KineticModelKind::NoReaction => {
            let means: Vec<f64> = spec
                .observed
                .iter()
                .map(|row| {
                    if row.is_empty() {
                        0.0
                    } else {
                        row.iter().sum::<f64>() / (row.len() as f64)
                    }
                })
                .collect();
            starts.push(means);
        }
    }
    starts
}

fn residual_vec(
    rel_t: &[f64],
    params: &[f64],
    spec: &FitProblem,
    model: KineticModelKind,
) -> Vec<f64> {
    let pred = eval_model(rel_t, params, spec, model);
    let mut r = Vec::new();
    for (obs_row, pred_row) in spec.observed.iter().zip(pred.iter()) {
        for (&o, &p) in obs_row.iter().zip(pred_row.iter()) {
            r.push(o - p);
        }
    }
    r
}

fn levenberg_marquardt_mixed(
    rel_t: &[f64],
    spec: &FitProblem,
    model: KineticModelKind,
    init_theta: &[f64],
    max_iter: usize,
    tol: f64,
) -> (Vec<f64>, f64, usize, bool) {
    let p = init_theta.len();
    let conc_scale = spec
        .observed
        .iter()
        .flat_map(|row| row.iter())
        .fold(1.0_f64, |acc, &v| acc.max(v.abs()));

    let clamp_vec = |v: &[f64]| -> Vec<f64> {
        v.iter()
            .enumerate()
            .map(|(j, &x)| {
                if spec.is_log_param[j] {
                    x.clamp(-35.0, 35.0)
                } else {
                    x.max(spec.param_lo[j])
                }
            })
            .collect()
    };

    let mut theta = clamp_vec(init_theta);
    let params_init = unpack_params(&theta, &spec.is_log_param);
    let mut res = residual_vec(rel_t, &params_init, spec, model);
    let mut rss: f64 = res.iter().map(|&v| v * v).sum();
    let n = res.len();
    let mut lambda = 1e-3_f64;
    let mut converged = false;
    let mut iters = 0usize;

    for iter in 0..max_iter {
        iters = iter + 1;
        // Finite-difference Jacobian J = d(pred) / d(theta) = -d(res) / d(theta), respecting bounds.
        let mut j_flat = vec![0.0; n * p];
        for j in 0..p {
            if spec.is_log_param[j] {
                let h = 1e-6_f64;
                let mut th_p = theta.clone();
                let mut th_m = theta.clone();
                th_p[j] = (th_p[j] + h).clamp(-35.0, 35.0);
                th_m[j] = (th_m[j] - h).clamp(-35.0, 35.0);
                let denom = th_p[j] - th_m[j];
                if denom.abs() < 1e-12 {
                    continue;
                }
                let pr_p = unpack_params(&th_p, &spec.is_log_param);
                let pr_m = unpack_params(&th_m, &spec.is_log_param);
                let r_p = residual_vec(rel_t, &pr_p, spec, model);
                let r_m = residual_vec(rel_t, &pr_m, spec, model);
                for i in 0..n {
                    j_flat[i * p + j] = (r_m[i] - r_p[i]) / denom;
                }
            } else {
                let h = (theta[j].abs() * 1e-6).max(1e-9 * conc_scale);
                let lo = spec.param_lo[j];
                let mut th_p = theta.clone();
                th_p[j] = theta[j] + h;
                if theta[j] - h >= lo {
                    let mut th_m = theta.clone();
                    th_m[j] = theta[j] - h;
                    let denom = th_p[j] - th_m[j];
                    let pr_p = unpack_params(&th_p, &spec.is_log_param);
                    let pr_m = unpack_params(&th_m, &spec.is_log_param);
                    let r_p = residual_vec(rel_t, &pr_p, spec, model);
                    let r_m = residual_vec(rel_t, &pr_m, spec, model);
                    for i in 0..n {
                        j_flat[i * p + j] = (r_m[i] - r_p[i]) / denom;
                    }
                } else {
                    // Forward finite difference at lower bound (>= 0.0).
                    let pr_p = unpack_params(&th_p, &spec.is_log_param);
                    let r_p = residual_vec(rel_t, &pr_p, spec, model);
                    for i in 0..n {
                        j_flat[i * p + j] = (res[i] - r_p[i]) / h;
                    }
                }
            }
        }

        let mut jtj = vec![0.0; p * p];
        let mut g = vec![0.0; p];
        for j in 0..p {
            let mut s_g = 0.0_f64;
            for i in 0..n {
                s_g += j_flat[i * p + j] * res[i];
            }
            g[j] = s_g;
            for k in j..p {
                let mut s = 0.0_f64;
                for i in 0..n {
                    s += j_flat[i * p + j] * j_flat[i * p + k];
                }
                jtj[j * p + k] = s;
                jtj[k * p + j] = s;
            }
        }

        let mut accepted = false;
        for _ in 0..16 {
            let mut lhs = jtj.clone();
            for j in 0..p {
                let d = lhs[j * p + j].abs().max(1e-12);
                lhs[j * p + j] += lambda * d;
            }
            let Some(delta) = solve_dense_linear(&lhs, &g, p) else {
                lambda = (lambda * 10.0).min(1e12);
                continue;
            };
            let th_raw: Vec<f64> = theta
                .iter()
                .zip(delta.iter())
                .map(|(&t, &d)| t + d)
                .collect();
            let th_new = clamp_vec(&th_raw);
            let max_step = theta
                .iter()
                .zip(th_new.iter())
                .map(|(&a, &b)| (b - a).abs())
                .fold(0.0_f64, f64::max);
            if max_step == 0.0 {
                converged = true;
                accepted = true;
                break;
            }
            let pr_new = unpack_params(&th_new, &spec.is_log_param);
            if pr_new.iter().any(|v| !v.is_finite()) {
                lambda = (lambda * 5.0).min(1e12);
                continue;
            }
            let r_new = residual_vec(rel_t, &pr_new, spec, model);
            let rss_new: f64 = r_new.iter().map(|&v| v * v).sum();

            if rss_new.is_finite() && rss_new < rss {
                let rel_improv = (rss - rss_new) / rss.max(1e-30);
                theta = th_new;
                res = r_new;
                rss = rss_new;
                lambda = (lambda / 3.0).max(1e-12);
                accepted = true;
                if rel_improv < tol || max_step < tol.sqrt() || rss <= 1e-28 {
                    converged = true;
                }
                break;
            } else {
                lambda = (lambda * 5.0).min(1e12);
            }
        }

        if converged || (!accepted && lambda >= 1e12) {
            if !accepted && rss <= 1e-24 {
                converged = true;
            }
            break;
        }
    }

    (theta, rss, iters, converged)
}

fn compute_linear_param_cov_diag(
    rel_t: &[f64],
    params: &[f64],
    spec: &FitProblem,
    model: KineticModelKind,
    s2: f64,
) -> (Vec<f64>, Vec<bool>) {
    let p = params.len();
    let r0 = residual_vec(rel_t, params, spec, model);
    let n = r0.len();
    let mut j_flat = vec![0.0; n * p];

    for j in 0..p {
        let lo = if spec.is_log_param[j] {
            0.0
        } else {
            spec.param_lo[j]
        };
        let h = (params[j].abs() * 1e-6).max(1e-12);
        let mut p_plus = params.to_vec();
        p_plus[j] += h;
        if params[j] - h >= lo {
            let mut p_minus = params.to_vec();
            p_minus[j] -= h;
            let denom = p_plus[j] - p_minus[j];
            if denom <= 0.0 {
                continue;
            }
            let r_p = residual_vec(rel_t, &p_plus, spec, model);
            let r_m = residual_vec(rel_t, &p_minus, spec, model);
            for i in 0..n {
                j_flat[i * p + j] = (r_m[i] - r_p[i]) / denom;
            }
        } else {
            let r_p = residual_vec(rel_t, &p_plus, spec, model);
            for i in 0..n {
                j_flat[i * p + j] = (r0[i] - r_p[i]) / h;
            }
        }
    }

    let mut jtj = vec![0.0; p * p];
    for j in 0..p {
        for k in j..p {
            let mut s = 0.0_f64;
            for i in 0..n {
                s += j_flat[i * p + j] * j_flat[i * p + k];
            }
            jtj[j * p + k] = s;
            jtj[k * p + j] = s;
        }
    }

    // Scale-invariant curvature check using dimensionless sensitivity J_j * param_j.
    let mut diag_scaled = vec![0.0_f64; p];
    for j in 0..p {
        diag_scaled[j] = jtj[j * p + j] * params[j] * params[j];
    }
    let max_scaled = diag_scaled.iter().copied().fold(0.0_f64, f64::max);
    let mut near_singular = vec![false; p];
    for j in 0..p {
        if !diag_scaled[j].is_finite()
            || diag_scaled[j] <= 1e-18
            || (max_scaled > 0.0 && diag_scaled[j] < 1e-12 * max_scaled)
        {
            near_singular[j] = true;
        }
    }

    let inv_diag = invert_matrix_diag(&jtj, p);
    let cov = inv_diag
        .into_iter()
        .map(|d| {
            let v = s2 * d;
            if v.is_finite() && v > 0.0 {
                v
            } else {
                0.0
            }
        })
        .collect();
    (cov, near_singular)
}

fn compute_fit_mass_balance_err_pct(observed: &[Vec<f64>], weights: &[f64]) -> f64 {
    let active_w: f64 = weights.iter().sum();
    if observed.len() < 2 || active_w <= 0.0 {
        return 0.0;
    }
    let n_t = observed[0].len();
    let sum0: f64 = observed
        .iter()
        .zip(weights.iter())
        .map(|(row, &w)| w * row[0])
        .sum();
    if sum0.abs() <= 1e-12 {
        return 0.0;
    }
    let mut max_err = 0.0_f64;
    for t in 0..n_t {
        let sum_t: f64 = observed
            .iter()
            .zip(weights.iter())
            .map(|(row, &w)| w * row[t])
            .sum();
        let err = 100.0 * (sum_t - sum0).abs() / sum0.abs();
        if err > max_err {
            max_err = err;
        }
    }
    max_err
}

// ============================================================================
// Internal Helpers: VTNA & Eyring / Arrhenius Regression
// ============================================================================

fn compute_vtna_normalized_times(runs: &[VtnaRun], order: f64) -> Option<Vec<Vec<f64>>> {
    let mut out = Vec::with_capacity(runs.len());
    for run in runs {
        let n = run.times_s.len();
        let mut u = Vec::with_capacity(n);
        u.push(0.0);
        for i in 1..n {
            let c0 = run.catalyst_conc[i - 1];
            let c1 = run.catalyst_conc[i];
            if order < 0.0 && (c0 <= 0.0 || c1 <= 0.0) {
                return None;
            }
            let p0 = if order == 0.0 { 1.0 } else { c0.powf(order) };
            let p1 = if order == 0.0 { 1.0 } else { c1.powf(order) };
            if !p0.is_finite() || !p1.is_finite() {
                return None;
            }
            let dt = run.times_s[i] - run.times_s[i - 1];
            let next = u[i - 1] + 0.5 * (p0 + p1) * dt;
            if !next.is_finite() {
                return None;
            }
            u.push(next);
        }
        out.push(u);
    }
    Some(out)
}

/// Monotone piecewise cubic Hermite interpolant (`PCHIP`, Fritsch & Carlson 1980).
struct PchipSpline {
    xs: Vec<f64>,
    ys: Vec<f64>,
    slopes: Vec<f64>,
}

impl PchipSpline {
    fn build(xs_in: &[f64], ys_in: &[f64]) -> Self {
        let mut xs: Vec<f64> = Vec::with_capacity(xs_in.len());
        let mut ys: Vec<f64> = Vec::with_capacity(ys_in.len());
        for (&x, &y) in xs_in.iter().zip(ys_in.iter()) {
            if let Some(&last_x) = xs.last() {
                if (x - last_x).abs() <= 1e-30 {
                    if let Some(last_y) = ys.last_mut() {
                        *last_y = 0.5 * (*last_y + y);
                    }
                    continue;
                }
            }
            xs.push(x);
            ys.push(y);
        }

        let n = xs.len();
        let mut slopes = vec![0.0_f64; n];
        if n == 2 {
            let h = xs[1] - xs[0];
            if h.abs() > 1e-30 {
                let d = (ys[1] - ys[0]) / h;
                slopes[0] = d;
                slopes[1] = d;
            }
            return Self { xs, ys, slopes };
        }
        if n < 2 {
            return Self { xs, ys, slopes };
        }

        let mut h = Vec::with_capacity(n - 1);
        let mut delta = Vec::with_capacity(n - 1);
        for i in 0..(n - 1) {
            let hi = xs[i + 1] - xs[i];
            h.push(hi);
            delta.push(if hi.abs() > 1e-30 {
                (ys[i + 1] - ys[i]) / hi
            } else {
                0.0
            });
        }

        // Interior slopes via weighted harmonic mean (preserves monotonicity & C1 continuity).
        for i in 1..(n - 1) {
            let d_prev = delta[i - 1];
            let d_next = delta[i];
            if d_prev == 0.0 || d_next == 0.0 || (d_prev > 0.0) != (d_next > 0.0) {
                slopes[i] = 0.0;
            } else {
                let w1 = 2.0 * h[i] + h[i - 1];
                let w2 = h[i] + 2.0 * h[i - 1];
                slopes[i] = (w1 + w2) / (w1 / d_prev + w2 / d_next);
            }
        }

        // Shape-preserving non-centered three-point endpoint slopes.
        let endpoint_slope = |h0: f64, h1: f64, d0: f64, d1: f64| -> f64 {
            if d0 == 0.0 || (h0 + h1).abs() <= 1e-30 {
                return 0.0;
            }
            let mut s = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
            if s.signum() != d0.signum() {
                s = 0.0;
            } else if (d0.signum() != d1.signum()) && (s.abs() > 3.0 * d0.abs()) {
                s = 3.0 * d0;
            }
            s
        };
        slopes[0] = endpoint_slope(h[0], h[1], delta[0], delta[1]);
        slopes[n - 1] = endpoint_slope(h[n - 2], h[n - 3], delta[n - 2], delta[n - 3]);

        Self { xs, ys, slopes }
    }

    fn eval(&self, x: f64) -> f64 {
        let n = self.xs.len();
        if n == 0 {
            return 0.0;
        }
        if n == 1 || x <= self.xs[0] {
            return self.ys[0];
        }
        if x >= self.xs[n - 1] {
            return self.ys[n - 1];
        }
        let idx = self.xs.partition_point(|&v| v < x);
        let i0 = idx.saturating_sub(1);
        let i1 = idx.min(n - 1);
        let h = self.xs[i1] - self.xs[i0];
        if h.abs() <= 1e-30 {
            return self.ys[i0];
        }
        let s = (x - self.xs[i0]) / h;
        let s2 = s * s;
        let s3 = s2 * s;
        let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
        let h10 = s3 - 2.0 * s2 + s;
        let h01 = -2.0 * s3 + 3.0 * s2;
        let h11 = s3 - s2;
        h00 * self.ys[i0]
            + h10 * h * self.slopes[i0]
            + h01 * self.ys[i1]
            + h11 * h * self.slopes[i1]
    }
}

/// Union of all runs' sampled normalized timepoints inside `[u_lo, u_hi]`,
/// supplemented evenly when fewer than 12 distinct points fall in the overlap.
fn build_vtna_eval_grid(norm_times: &[Vec<f64>], u_lo: f64, u_hi: f64) -> Vec<f64> {
    let tol = 1e-12 * (u_hi - u_lo).max(1e-30);
    let mut pts = Vec::new();
    for run_u in norm_times {
        for &u in run_u {
            if u >= u_lo - tol && u <= u_hi + tol {
                pts.push(u.clamp(u_lo, u_hi));
            }
        }
    }
    pts.sort_by(|a, b| a.total_cmp(b));
    let mut dedup: Vec<f64> = Vec::with_capacity(pts.len());
    for u in pts {
        if dedup.last().is_none_or(|&prev| (u - prev).abs() > tol) {
            dedup.push(u);
        }
    }
    if dedup.len() < 12 {
        let n_fill = 12usize;
        for g in 0..n_fill {
            let frac = (g as f64) / ((n_fill - 1) as f64);
            dedup.push(u_lo + frac * (u_hi - u_lo));
        }
        dedup.sort_by(|a, b| a.total_cmp(b));
        let mut merged: Vec<f64> = Vec::with_capacity(dedup.len());
        for u in dedup {
            if merged.last().is_none_or(|&prev| (u - prev).abs() > tol) {
                merged.push(u);
            }
        }
        return merged;
    }
    dedup
}

/// Half-width of the `sqrt(2.0) * best_rmse` uncertainty band around `best_order`.
fn compute_vtna_order_uncertainty(
    candidates: &[VtnaOrderCandidate],
    best_order: f64,
    best_rmse: f64,
) -> Option<f64> {
    if candidates.len() < 2 || !best_rmse.is_finite() || best_rmse <= 0.0 {
        return None;
    }
    let mut sorted = candidates.to_vec();
    sorted.sort_by(|a, b| a.order.total_cmp(&b.order));
    let max_rmse = sorted
        .iter()
        .map(|c| c.overlay_rmse)
        .fold(0.0_f64, f64::max);
    if !max_rmse.is_finite() || max_rmse <= best_rmse * (1.0 + 1e-12) {
        return None;
    }
    let best_idx = sorted
        .iter()
        .position(|c| (c.order - best_order).abs() <= 1e-15)
        .or_else(|| {
            sorted
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.overlay_rmse.total_cmp(&b.1.overlay_rmse))
                .map(|(i, _)| i)
        })?;
    let thresh = 2.0_f64.sqrt() * best_rmse;

    let mut lo_ord = sorted[best_idx].order;
    let mut i = best_idx;
    while i > 0 {
        let cur = &sorted[i];
        let prev = &sorted[i - 1];
        if prev.overlay_rmse <= thresh {
            lo_ord = prev.order;
            i -= 1;
        } else {
            let denom = prev.overlay_rmse - cur.overlay_rmse;
            if denom > 0.0 {
                let frac = ((thresh - cur.overlay_rmse) / denom).clamp(0.0, 1.0);
                lo_ord = cur.order + frac * (prev.order - cur.order);
            }
            break;
        }
    }

    let mut hi_ord = sorted[best_idx].order;
    let mut j = best_idx;
    while j + 1 < sorted.len() {
        let cur = &sorted[j];
        let next = &sorted[j + 1];
        if next.overlay_rmse <= thresh {
            hi_ord = next.order;
            j += 1;
        } else {
            let denom = next.overlay_rmse - cur.overlay_rmse;
            if denom > 0.0 {
                let frac = ((thresh - cur.overlay_rmse) / denom).clamp(0.0, 1.0);
                hi_ord = cur.order + frac * (next.order - cur.order);
            }
            break;
        }
    }

    let half_w = 0.5 * (hi_ord - lo_ord);
    (half_w.is_finite() && half_w > 0.0).then_some(half_w)
}

struct OlsResult {
    slope: f64,
    intercept: f64,
    se_slope: f64,
    se_intercept: f64,
    r_squared: f64,
    residuals: Vec<f64>,
}

fn ols_line(x: &[f64], y: &[f64]) -> Result<OlsResult, String> {
    let n = x.len();
    let n_f = n as f64;
    let x_bar = x.iter().sum::<f64>() / n_f;
    let y_bar = y.iter().sum::<f64>() / n_f;
    let mut s_xx = 0.0_f64;
    let mut s_xy = 0.0_f64;
    let mut s_yy = 0.0_f64;
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let dx = xi - x_bar;
        let dy = yi - y_bar;
        s_xx += dx * dx;
        s_xy += dx * dy;
        s_yy += dy * dy;
    }
    if s_xx <= 1e-30 {
        return Err("Linear regression requires distinct temperature values".to_string());
    }
    let slope = s_xy / s_xx;
    let intercept = y_bar - slope * x_bar;
    let residuals: Vec<f64> = x
        .iter()
        .zip(y.iter())
        .map(|(&xi, &yi)| yi - (intercept + slope * xi))
        .collect();
    let rss: f64 = residuals.iter().map(|&r| r * r).sum();
    let s2 = rss / ((n - 2) as f64);
    let se_slope = (s2 / s_xx).max(0.0).sqrt();
    let se_intercept = (s2 * (1.0 / n_f + (x_bar * x_bar) / s_xx)).max(0.0).sqrt();
    let r_squared = if s_yy > 0.0 { 1.0 - rss / s_yy } else { 1.0 };

    Ok(OlsResult {
        slope,
        intercept,
        se_slope,
        se_intercept,
        r_squared,
        residuals,
    })
}

// ============================================================================
// Internal Helpers: Dense Linear Algebra & Student-t Quantile
// ============================================================================

fn solve_dense_linear(a_in: &[f64], b_in: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    for k in 0..n {
        let mut piv_row = k;
        let mut piv_abs = a[k * n + k].abs();
        for i in (k + 1)..n {
            let v = a[i * n + k].abs();
            if v > piv_abs {
                piv_abs = v;
                piv_row = i;
            }
        }
        if piv_abs <= 1e-20 || !piv_abs.is_finite() {
            return None;
        }
        if piv_row != k {
            for j in k..n {
                a.swap(k * n + j, piv_row * n + j);
            }
            b.swap(k, piv_row);
        }
        let piv = a[k * n + k];
        for i in (k + 1)..n {
            let factor = a[i * n + k] / piv;
            a[i * n + k] = 0.0;
            for j in (k + 1)..n {
                a[i * n + j] -= factor * a[k * n + j];
            }
            b[i] -= factor * b[k];
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for j in (i + 1)..n {
            sum -= a[i * n + j] * x[j];
        }
        let v = sum / a[i * n + i];
        if !v.is_finite() {
            return None;
        }
        x[i] = v;
    }
    Some(x)
}

fn invert_matrix_diag(mat: &[f64], n: usize) -> Vec<f64> {
    let mut diag = vec![0.0; n];
    let max_d = (0..n).fold(0.0_f64, |acc, i| acc.max(mat[i * n + i].abs()));
    let mut reg_mat = mat.to_vec();
    let reg = 1e-14 * max_d.max(1.0);
    for i in 0..n {
        reg_mat[i * n + i] += reg;
    }
    for col in 0..n {
        let mut e = vec![0.0; n];
        e[col] = 1.0;
        if let Some(x) = solve_dense_linear(&reg_mat, &e, n) {
            diag[col] = x[col].max(0.0);
        }
    }
    diag
}

/// Two-sided 95% Student-t critical value `t_{0.975, df}`.
fn t_crit_95(df: usize) -> f64 {
    const TABLE: [f64; 30] = [
        12.706_205, 4.302_653, 3.182_446, 2.776_445, 2.570_582, 2.446_912, 2.364_624, 2.306_004,
        2.262_157, 2.228_139, 2.200_985, 2.178_813, 2.160_369, 2.144_787, 2.131_450, 2.119_905,
        2.109_816, 2.100_922, 2.093_024, 2.085_963, 2.079_614, 2.073_873, 2.068_658, 2.063_899,
        2.059_539, 2.055_529, 2.051_831, 2.048_407, 2.045_230, 2.042_272,
    ];
    if df == 0 {
        return 1.959_964;
    }
    if df <= TABLE.len() {
        return TABLE[df - 1];
    }
    let d = df as f64;
    1.959_963_984_540_054 + 2.372_28 / d + 2.822_5 / (d * d)
}
