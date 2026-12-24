//! Automatic cross-acquisition reacting-mixture drift detector (`T33.2`).
//!
//! # Clean-Room Provenance
//! - Mann, H. B. *Econometrica* **1945**, 13, 245–259 (Mann–Kendall trend test).
//! - Kendall, M. G. *Biometrika* **1938**, 30, 81–93.
//! - Sen, P. K. *J. Am. Stat. Assoc.* **1968**, 63, 1379–1389 (Theil–Sen slope estimator).
//! - Benjamini, Y. & Hochberg, Y. *J. R. Stat. Soc. B* **1995**, 57, 289–300 (BH FDR control).
//! - Abramowitz, M. & Stegun, I. A. *Handbook of Mathematical Functions* **1964**,
//!   Eqs. 7.1.6 & 7.1.14 (series and Laplace continued fraction for `erfc`).

use std::collections::BTreeSet;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI, SQRT_2};

use crate::evidence_graph::{EvidenceGraph, ExperimentKind, SpectralAnchor, SpectralObservation};
use crate::nmr1d::Spectrum1D;

use super::{
    DriftDetectionConfig, DriftReport, MannKendallResult, PeakDriftObservation, PeakTrendKind,
    ReactionSeries, ShiftDriftSummary, SpeciesRole,
};

/// Scale factor converting Median Absolute Deviation (MAD) to Gaussian standard deviation.
const MAD_TO_SIGMA: f64 = 1.482_602_218_505_602;

/// Pure-Rust complementary error function `erfc(x)` accurate to `< 1e-13` across `f64`.
///
/// Uses the strictly positive power series (Abramowitz & Stegun 7.1.6) for `|x| < 1.5`
/// and Laplace's continued fraction (A&S 7.1.14) via modified Lentz iteration for `|x| >= 1.5`.
fn erfc_approx(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let ax = x.abs();
    if ax > 27.5 {
        return if x >= 0.0 { 0.0 } else { 2.0 };
    }
    let erfc_pos = if ax < 1.5 {
        // erf(ax) = (2/sqrt(pi)) * ax * exp(-ax^2) * sum_{n>=0} (2*ax^2)^n / (1*3*...*(2n+1))
        let two_x2 = 2.0 * ax * ax;
        let mut term = 1.0_f64;
        let mut sum = 1.0_f64;
        for n in 1..200 {
            term *= two_x2 / ((2 * n + 1) as f64);
            sum += term;
            if term <= 1e-16 * sum {
                break;
            }
        }
        let erf_val = FRAC_2_SQRT_PI * ax * (-ax * ax).exp() * sum;
        (1.0 - erf_val).clamp(0.0, 1.0)
    } else {
        // Laplace continued fraction for erfc(ax):
        // erfc(ax) = (exp(-ax^2) / sqrt(pi)) * [1 / (ax + (1/2) / (ax + 1 / (ax + (3/2) / ...)))]
        // Evaluated with modified Lentz's algorithm (strictly positive coefficients).
        const TINY: f64 = 1e-300;
        let mut f = ax;
        let mut c = f;
        let mut d = 0.0_f64;
        for k in 1..200 {
            let a_k = 0.5 * (k as f64);
            d = ax + a_k * d;
            if d.abs() < TINY {
                d = TINY;
            }
            c = ax + a_k / c;
            if c.abs() < TINY {
                c = TINY;
            }
            d = 1.0 / d;
            let delta = c * d;
            f *= delta;
            if (delta - 1.0).abs() <= 1e-15 {
                break;
            }
        }
        let inv_sqrt_pi = 0.5 * FRAC_2_SQRT_PI;
        (inv_sqrt_pi * (-ax * ax).exp() / f).clamp(0.0, 1.0)
    };
    if x >= 0.0 {
        erfc_pos
    } else {
        (2.0 - erfc_pos).clamp(0.0, 2.0)
    }
}

/// Internal Mann–Kendall core permitting `n >= 3` (used by split-half turn detection).
fn mann_kendall_core(values: &[f64], min_len: usize) -> Result<MannKendallResult, String> {
    let n = values.len();
    if n < min_len {
        return Err(format!(
            "mann_kendall_test requires at least {min_len} observations, got {n}"
        ));
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err("mann_kendall_test received non-finite values".to_string());
    }

    let mut s: i128 = 0;
    for i in 0..n {
        let xi = values[i];
        for &xj in &values[(i + 1)..] {
            if xj > xi {
                s += 1;
            } else if xj < xi {
                s -= 1;
            }
        }
    }

    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mut tie_correction: i128 = 0;
    let mut run_start = 0usize;
    while run_start < n {
        let mut run_end = run_start + 1;
        while run_end < n && sorted[run_end] == sorted[run_start] {
            run_end += 1;
        }
        let t = (run_end - run_start) as i128;
        if t > 1 {
            tie_correction += t * (t - 1) * (2 * t + 5);
        }
        run_start = run_end;
    }

    let ni = n as i128;
    let var_num = ni * (ni - 1) * (2 * ni + 5) - tie_correction;
    let variance = (var_num.max(0) as f64) / 18.0;
    if variance == 0.0 {
        return Ok(MannKendallResult {
            tau: 0.0,
            s_stat: s as f64,
            variance: 0.0,
            z_score: 0.0,
            p_value: 1.0,
        });
    }

    let n_pairs = (n * (n - 1)) as f64 * 0.5;
    let tau = ((s as f64) / n_pairs).clamp(-1.0, 1.0);
    let z_score = if s > 0 {
        ((s - 1) as f64) / variance.sqrt()
    } else if s < 0 {
        ((s + 1) as f64) / variance.sqrt()
    } else {
        0.0
    };
    let p_value = erfc_approx(z_score.abs() / SQRT_2).clamp(0.0, 1.0);

    Ok(MannKendallResult {
        tau,
        s_stat: s as f64,
        variance,
        z_score,
        p_value,
    })
}

/// Compute the tie-corrected Mann–Kendall nonparametric monotonic trend test.
pub fn mann_kendall_test(values: &[f64]) -> Result<MannKendallResult, String> {
    mann_kendall_core(values, 4)
}

/// Compute Benjamini–Hochberg FDR-adjusted q-values for a slice of two-sided p-values.
pub fn benjamini_hochberg_fdr(p_values: &[f64]) -> Vec<f64> {
    let m = p_values.len();
    if m == 0 {
        return Vec::new();
    }

    let clamped: Vec<f64> = p_values
        .iter()
        .map(|&p| {
            if p.is_finite() {
                p.clamp(0.0, 1.0)
            } else {
                1.0
            }
        })
        .collect();

    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| clamped[a].total_cmp(&clamped[b]));

    let mut q_values = vec![1.0_f64; m];
    let mut running_min = 1.0_f64;
    let mf = m as f64;
    for rank_idx in (0..m).rev() {
        let orig_idx = order[rank_idx];
        let rank = (rank_idx + 1) as f64;
        let adjusted = (clamped[orig_idx] * mf / rank).clamp(0.0, 1.0);
        if adjusted < running_min {
            running_min = adjusted;
        }
        q_values[orig_idx] = running_min;
    }

    q_values
}

/// Compute the median of a non-empty mutable slice of finite `f64` values.
fn median_in_place(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    if n == 0 {
        return 0.0;
    }
    let mid = n / 2;
    if n % 2 == 1 {
        values[mid]
    } else {
        0.5 * (values[mid - 1] + values[mid])
    }
}

/// Compute the robust Theil–Sen median pairwise slope `Δy / Δt`.
pub fn theil_sen_slope(times: &[f64], values: &[f64]) -> Result<f64, String> {
    if times.len() != values.len() {
        return Err(format!(
            "theil_sen_slope length mismatch: times={} values={}",
            times.len(),
            values.len()
        ));
    }
    let n = times.len();
    if n < 2 {
        return Err(format!(
            "theil_sen_slope requires at least 2 points, got {n}"
        ));
    }
    if times.iter().any(|t| !t.is_finite()) || values.iter().any(|v| !v.is_finite()) {
        return Err("theil_sen_slope received non-finite inputs".to_string());
    }

    let mut slopes = Vec::with_capacity(n * (n - 1) / 2);
    for i in 0..n {
        for j in (i + 1)..n {
            let dt = times[j] - times[i];
            if dt > 0.0 {
                slopes.push((values[j] - values[i]) / dt);
            } else if dt < 0.0 {
                slopes.push((values[i] - values[j]) / (-dt));
            }
        }
    }
    if slopes.is_empty() {
        return Err("theil_sen_slope found no pairs with distinct timestamps".to_string());
    }
    let slope = median_in_place(&mut slopes);
    if !slope.is_finite() {
        return Err("theil_sen_slope produced a non-finite slope".to_string());
    }
    Ok(slope)
}

/// Exact CDF survival probability for two independent opposite-trend one-sided p-values
/// `(p_left, p_right)` combined via their product `t = (p_left / 2) * (p_right / 2)`
/// (mathematically identical to Fisher's combined test with `df = 4`, doubled for both
/// `RiseThenDecay` and `DecayThenRise` orientations).
fn opposite_turn_pair_pvalue(p_left_two_sided: f64, p_right_two_sided: f64) -> f64 {
    let t = 0.25 * p_left_two_sided.clamp(0.0, 1.0) * p_right_two_sided.clamp(0.0, 1.0);
    if !t.is_finite() || t <= 0.0 {
        return 0.0;
    }
    (2.0 * t * (1.0 - t.ln())).clamp(0.0, 1.0)
}

/// Internal intermediate-turn detector returning `(apex_index, is_rise_then_decay, p_turn_adj)`.
///
/// Enforces per-half significance (`<= alpha`), prominence above endpoints (`>= 4 * noise_sigma`
/// when `noise_sigma > 0`), and split-Bonferroni-corrected joint opposite-trend significance
/// evaluated on the strictly disjoint halves excluding the shared apex `values[s]`.
fn detect_intermediate_turn_with_p(
    times: &[f64],
    values: &[f64],
    noise_sigma: f64,
    alpha: f64,
) -> Option<(usize, bool, f64)> {
    let n = values.len();
    if n < 6 || times.len() != n {
        return None;
    }
    if !alpha.is_finite() || alpha <= 0.0 || alpha > 1.0 {
        return None;
    }
    if !noise_sigma.is_finite() || noise_sigma < 0.0 {
        return None;
    }
    if times.iter().any(|t| !t.is_finite()) || values.iter().any(|v| !v.is_finite()) {
        return None;
    }

    let start_val = values[0];
    let end_val = values[n - 1];
    let min_prom = if noise_sigma > 0.0 {
        4.0 * noise_sigma
    } else {
        0.0
    };
    let n_splits = (n - 4) as f64;

    let mut best: Option<(f64, usize, bool, f64)> = None;
    for s in 2..=(n - 3) {
        let Ok(left) = mann_kendall_core(&values[..=s], 3) else {
            continue;
        };
        let Ok(right) = mann_kendall_core(&values[s..], 3) else {
            continue;
        };
        if left.p_value > alpha || right.p_value > alpha {
            continue;
        }

        let apex = values[s];
        let (is_rise_then_decay, prominence) = if left.tau > 0.0 && right.tau < 0.0 {
            (true, (apex - start_val).min(apex - end_val))
        } else if left.tau < 0.0 && right.tau > 0.0 {
            (false, (start_val - apex).min(end_val - apex))
        } else {
            continue;
        };

        if prominence <= 0.0 || prominence < min_prom {
            continue;
        }

        // Evaluate the joint opposite-trend p-value on strictly disjoint halves excluding the
        // shared apex `values[s]` so a single outlier spike cannot drive both halves at once.
        let (Ok(left_ind), Ok(right_ind)) = (
            mann_kendall_core(&values[..s], 3),
            mann_kendall_core(&values[(s + 1)..], 3),
        ) else {
            continue;
        };
        let same_orientation = if is_rise_then_decay {
            left_ind.tau > 0.0 && right_ind.tau < 0.0
        } else {
            left_ind.tau < 0.0 && right_ind.tau > 0.0
        };
        if !same_orientation {
            continue;
        }
        let p_pair = opposite_turn_pair_pvalue(left_ind.p_value, right_ind.p_value);
        let p_turn_adj = (p_pair * n_splits).clamp(0.0, 1.0);
        if p_turn_adj > alpha {
            continue;
        }

        let score = (left.z_score.abs() + right.z_score.abs()) * prominence;
        if best.is_none_or(|(best_score, _, _, _)| score > best_score) {
            best = Some((score, s, is_rise_then_decay, p_turn_adj));
        }
    }

    best.map(|(_, idx, is_rise, p_adj)| (idx, is_rise, p_adj))
}

/// Detect unimodal `RiseThenDecay` or `DecayThenRise` intermediate turning points across a time series.
///
/// Returns `Some((apex_index, is_rise_then_decay))` when both halves exhibit significant opposite trends,
/// the split-Bonferroni-corrected disjoint-half joint opposite-trend p-value is `<= alpha`,
/// and apex prominence above the endpoints exceeds the noise threshold (`4 * noise_sigma` when `noise_sigma > 0`).
pub fn detect_intermediate_turn(
    times: &[f64],
    values: &[f64],
    noise_sigma: f64,
    alpha: f64,
) -> Option<(usize, bool)> {
    detect_intermediate_turn_with_p(times, values, noise_sigma, alpha)
        .map(|(idx, is_rise, _)| (idx, is_rise))
}

/// Exact white-noise std attenuation factor introduced by sub-bin linear interpolation
/// for a shift of `applied_shift_ppm` on a uniform axis with step `step_ppm`.
///
/// For stride-2 second differences `y[i] - 2*y[i+2] + y[i+4]`, the six underlying
/// unshifted noise samples are disjoint, so there are no cross-terms and the std scales
/// strictly by `sqrt((1-f)^2 + f^2)` (reducing to `1.0` when `f == 0`).
fn linear_interp_std_factor(applied_shift_ppm: f64, step_ppm: f64) -> f64 {
    if !applied_shift_ppm.is_finite()
        || applied_shift_ppm == 0.0
        || !step_ppm.is_finite()
        || step_ppm == 0.0
    {
        return 1.0;
    }
    let frac = (-applied_shift_ppm / step_ppm).rem_euclid(1.0);
    let var_factor = (1.0 - frac) * (1.0 - frac) + frac * frac;
    var_factor.sqrt().clamp(FRAC_1_SQRT_2, 1.0)
}

/// Robustly estimate baseline per-bin noise `sigma` from second differences via `1.4826 * MAD`.
///
/// Uses stride-2 second differences (`y[i] - 2*y[i+2] + y[i+4]`) to eliminate lag-1
/// autocorrelation cross-terms introduced by sub-bin linear interpolation in alignment, and
/// de-attenuates by the exact linear-interpolation std factor `sqrt((1-f)^2 + f^2)`.
fn estimate_spectrum_noise_sigma(values: &[f64], applied_shift_ppm: f64, step_ppm: f64) -> f64 {
    let n = values.len();
    if n == 0 {
        return 0.0;
    }
    let (mut samples, atten_factor): (Vec<f64>, f64) = if n >= 8 {
        let inv_sqrt6 = 1.0 / 6.0_f64.sqrt();
        let s = values
            .windows(5)
            .map(|w| (w[0] - 2.0 * w[2] + w[4]) * inv_sqrt6)
            .collect();
        (s, linear_interp_std_factor(applied_shift_ppm, step_ppm))
    } else if n >= 4 {
        let inv_sqrt6 = 1.0 / 6.0_f64.sqrt();
        let s = values
            .windows(3)
            .map(|w| (w[0] - 2.0 * w[1] + w[2]) * inv_sqrt6)
            .collect();
        let atten = if applied_shift_ppm.is_finite()
            && applied_shift_ppm != 0.0
            && step_ppm.is_finite()
            && step_ppm != 0.0
        {
            let frac = (-applied_shift_ppm / step_ppm).rem_euclid(1.0);
            ((6.0 - 20.0 * frac * (1.0 - frac)) / 6.0)
                .max(1.0 / 6.0)
                .sqrt()
        } else {
            1.0
        };
        (s, atten)
    } else {
        (values.to_vec(), 1.0)
    };
    let med = median_in_place(&mut samples);
    let mut abs_dev: Vec<f64> = samples.into_iter().map(|v| (v - med).abs()).collect();
    let mad = median_in_place(&mut abs_dev);
    (MAD_TO_SIGMA * mad / atten_factor).max(0.0)
}

/// Check whether `ppm` lies inside any excluded window (bounds auto-ordered).
fn is_excluded_ppm(ppm: f64, excluded: &[(f64, f64)]) -> bool {
    excluded.iter().any(|&(a, b)| {
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        ppm >= lo && ppm <= hi
    })
}

/// Sub-bin 3-point parabolic refinement around local extremum index `idx`.
fn refine_peak_ppm(spec: &Spectrum1D, idx: usize) -> f64 {
    let n = spec.real.len();
    if idx == 0 || idx + 1 >= n {
        return spec.ppm_at(idx);
    }
    let yl = spec.real[idx - 1];
    let yc = spec.real[idx];
    let yr = spec.real[idx + 1];
    let denom = yl - 2.0 * yc + yr;
    let offset = if denom.abs() > 1e-18 {
        (0.5 * (yl - yr) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    spec.axis.index_to_ppm((idx as f64) + offset)
}

#[derive(Clone, Debug)]
struct RawPeakDetection {
    time_idx: usize,
    ppm: f64,
    height: f64,
}

#[derive(Clone, Debug)]
struct PeakCluster {
    center_ppm: f64,
    min_det_ppm: f64,
    max_det_ppm: f64,
    seen_times: BTreeSet<usize>,
}

/// Compute the exact topographic prominence of local maximum `idx` above its higher flanking valley.
///
/// Rejects noise ripples sitting on broad Lorentzian skirts while retaining genuine resolved peaks
/// emerging on top of neighboring tails.
fn local_peak_prominence(y: &[f64], idx: usize) -> f64 {
    let peak = y[idx];
    let mut left_min = peak;
    let mut j = idx;
    while j > 0 {
        j -= 1;
        let v = y[j];
        if v > peak {
            break;
        }
        if v < left_min {
            left_min = v;
        }
    }

    let mut right_min = peak;
    let mut k = idx + 1;
    while k < y.len() {
        let v = y[k];
        if v > peak {
            break;
        }
        if v < right_min {
            right_min = v;
        }
        k += 1;
    }

    (peak - left_min.max(right_min)).max(0.0)
}

/// Discover consensus peaks across ALL timepoints so emerging intermediates/products absent at `t=0`
/// are captured alongside starting reactants and smoothly shift-drifting peaks.
fn discover_consensus_peaks(
    ordered_specs: &[&Spectrum1D],
    noise_sigma: f64,
    config: &DriftDetectionConfig,
) -> Vec<(f64, f64, f64)> {
    let mut global_max = 0.0_f64;
    for spec in ordered_specs {
        for &v in &spec.real {
            if v > global_max {
                global_max = v;
            }
        }
    }
    if global_max <= 0.0 {
        return Vec::new();
    }

    let threshold = if noise_sigma > 0.0 {
        config.min_snr * noise_sigma
    } else {
        1e-9 * global_max
    };

    let mut detections = Vec::new();
    for (time_idx, spec) in ordered_specs.iter().enumerate() {
        let y = &spec.real;
        let n = y.len();
        if n < 3 {
            continue;
        }
        let mut i = 1usize;
        while i + 1 < n {
            if y[i] > threshold && y[i] >= y[i - 1] && y[i] >= y[i + 1] {
                // Handle flat plateaus by taking the plateau midpoint.
                let mut end = i;
                while end + 1 < n && y[end + 1] == y[i] {
                    end += 1;
                }
                let is_peak = end + 1 < n && y[i] > y[i - 1] && y[end] > y[end + 1];
                if is_peak {
                    let peak_idx = (i + end) / 2;
                    let prominence = local_peak_prominence(y, peak_idx);
                    if prominence >= threshold {
                        let ppm = refine_peak_ppm(spec, peak_idx);
                        if !is_excluded_ppm(ppm, &config.excluded_windows_ppm) {
                            detections.push(RawPeakDetection {
                                time_idx,
                                ppm,
                                height: y[peak_idx],
                            });
                        }
                    }
                }
                i = end + 1;
            } else {
                i += 1;
            }
        }
    }

    // Merge detections strongest-first while forbidding two peaks from the same spectrum to merge.
    detections.sort_by(|a, b| b.height.total_cmp(&a.height));
    let tol = config.peak_match_tol_ppm;
    let max_cluster_span = 5.0 * tol;
    let mut clusters: Vec<PeakCluster> = Vec::new();

    for det in detections {
        let mut best_match: Option<(usize, f64)> = None;
        for (ci, cl) in clusters.iter().enumerate() {
            if cl.seen_times.contains(&det.time_idx) {
                continue;
            }
            let dist_center = (det.ppm - cl.center_ppm).abs();
            let dist_interval = if det.ppm < cl.min_det_ppm {
                cl.min_det_ppm - det.ppm
            } else if det.ppm > cl.max_det_ppm {
                det.ppm - cl.max_det_ppm
            } else {
                0.0
            };
            let new_span = cl.max_det_ppm.max(det.ppm) - cl.min_det_ppm.min(det.ppm);
            let within =
                dist_center <= tol || (dist_interval <= tol && new_span <= max_cluster_span);
            if within
                && best_match.is_none_or(|(_, bd)| {
                    dist_interval < bd || (dist_interval == bd && dist_center < bd)
                })
            {
                best_match = Some((ci, dist_interval.min(dist_center)));
            }
        }

        if let Some((ci, _)) = best_match {
            let cl = &mut clusters[ci];
            cl.min_det_ppm = cl.min_det_ppm.min(det.ppm);
            cl.max_det_ppm = cl.max_det_ppm.max(det.ppm);
            cl.seen_times.insert(det.time_idx);
        } else {
            let mut seen_times = BTreeSet::new();
            seen_times.insert(det.time_idx);
            clusters.push(PeakCluster {
                center_ppm: det.ppm,
                min_det_ppm: det.ppm,
                max_det_ppm: det.ppm,
                seen_times,
            });
        }
    }

    // Order ascending by center_ppm for deterministic IDs and non-overlapping boundary splits.
    clusters.sort_by(|a, b| a.center_ppm.total_cmp(&b.center_ppm));

    let axis_lo = ordered_specs[0].axis.min_ppm();
    let axis_hi = ordered_specs[0].axis.max_ppm();
    let mut windows: Vec<(f64, f64, f64)> = clusters
        .iter()
        .map(|cl| {
            let lo = (cl.min_det_ppm - tol).max(axis_lo);
            let hi = (cl.max_det_ppm + tol).min(axis_hi);
            (cl.center_ppm, lo, hi.max(lo))
        })
        .collect();

    // Prevent neighboring consensus peak windows from overlapping and double-counting signal.
    for i in 0..windows.len().saturating_sub(1) {
        if windows[i].2 > windows[i + 1].1 {
            let mid = 0.5 * (windows[i].0 + windows[i + 1].0);
            windows[i].2 = mid;
            windows[i + 1].1 = mid;
        }
    }

    // Trim integration edges away from excluded windows (e.g. internal standard peaks).
    for &(ex_a, ex_b) in &config.excluded_windows_ppm {
        let (ex_lo, ex_hi) = if ex_a <= ex_b {
            (ex_a, ex_b)
        } else {
            (ex_b, ex_a)
        };
        for w in &mut windows {
            if w.2 > ex_lo && w.1 < ex_hi {
                if w.0 < ex_lo {
                    w.2 = w.2.min(ex_lo);
                } else if w.0 > ex_hi {
                    w.1 = w.1.max(ex_hi);
                }
            }
        }
    }

    windows.retain(|w| w.2 >= w.1);
    windows
}

/// Integrate `spec.real` across bins inside `[lo_ppm, hi_ppm]` using the trapezoidal rule.
/// Also returns the propagated integral noise factor `sqrt(sum w_i^2)` (where `w_i` are in ppm).
fn integrate_window_and_peak_pos(
    spec: &Spectrum1D,
    lo_ppm: f64,
    hi_ppm: f64,
    fallback_ppm: f64,
    pos_snr_thresh: f64,
) -> (f64, f64, Option<f64>) {
    let dx = spec.bin_width_ppm();
    let mut idxs: Vec<usize> = Vec::new();
    for i in 0..spec.real.len() {
        let p = spec.ppm_at(i);
        if p >= lo_ppm && p <= hi_ppm {
            idxs.push(i);
        }
    }
    if idxs.is_empty() {
        return (0.0, dx, None);
    }

    let (integral, weight_sq_sum) = if idxs.len() == 1 {
        let i0 = idxs[0];
        (spec.real[i0] * dx, dx * dx)
    } else {
        let mut sum = 0.0_f64;
        let mut w2 = 0.0_f64;
        for (pos, &bin) in idxs.iter().enumerate() {
            let w = if pos == 0 || pos + 1 == idxs.len() {
                0.5 * dx
            } else {
                dx
            };
            sum += w * spec.real[bin];
            w2 += w * w;
        }
        (sum, w2)
    };

    let mut max_bin = idxs[0];
    let mut max_val = spec.real[max_bin];
    for &bin in &idxs[1..] {
        if spec.real[bin] > max_val {
            max_val = spec.real[bin];
            max_bin = bin;
        }
    }

    let pos_opt = if max_val >= pos_snr_thresh && max_val.is_finite() {
        Some(refine_peak_ppm(spec, max_bin))
    } else {
        let _ = fallback_ppm;
        None
    };

    (integral, weight_sq_sum.sqrt(), pos_opt)
}

/// Validate config parameters before running drift detection.
fn validate_drift_config(config: &DriftDetectionConfig) -> Result<(), String> {
    if !config.fdr_alpha.is_finite() || config.fdr_alpha <= 0.0 || config.fdr_alpha > 1.0 {
        return Err(format!(
            "invalid fdr_alpha {}: expected (0, 1]",
            config.fdr_alpha
        ));
    }
    if !config.min_snr.is_finite() || config.min_snr <= 0.0 {
        return Err(format!("invalid min_snr {}: expected > 0", config.min_snr));
    }
    if !config.min_slope_to_noise.is_finite() || config.min_slope_to_noise < 0.0 {
        return Err(format!(
            "invalid min_slope_to_noise {}: expected >= 0",
            config.min_slope_to_noise
        ));
    }
    if !config.min_rel_change.is_finite() || config.min_rel_change < 0.0 {
        return Err(format!(
            "invalid min_rel_change {}: expected >= 0",
            config.min_rel_change
        ));
    }
    if !config.peak_match_tol_ppm.is_finite() || config.peak_match_tol_ppm <= 0.0 {
        return Err(format!(
            "invalid peak_match_tol_ppm {}: expected > 0",
            config.peak_match_tol_ppm
        ));
    }
    if !config.min_shift_drift_ppm.is_finite() || config.min_shift_drift_ppm < 0.0 {
        return Err(format!(
            "invalid min_shift_drift_ppm {}: expected >= 0",
            config.min_shift_drift_ppm
        ));
    }
    for &(a, b) in &config.excluded_windows_ppm {
        if !a.is_finite() || !b.is_finite() {
            return Err("excluded_windows_ppm contains non-finite bounds".to_string());
        }
    }
    Ok(())
}

/// Scan a [`ReactionSeries`] to flag growing, decaying, intermediate, and shift-drifting peaks.
pub fn detect_reacting_mixture_drift(
    series: &ReactionSeries,
    config: &DriftDetectionConfig,
) -> Result<DriftReport, String> {
    validate_drift_config(config)?;
    let n_tp = series.points.len();
    if n_tp < 3 {
        return Err(format!(
            "detect_reacting_mixture_drift requires at least 3 timepoints, got {n_tp}"
        ));
    }

    let expected_len = series.points[0].spectrum.real.len();
    if expected_len == 0 {
        return Err("detect_reacting_mixture_drift received an empty spectrum".to_string());
    }
    for (i, pt) in series.points.iter().enumerate() {
        if !pt.time_s.is_finite() {
            return Err(format!("timepoint {i} has non-finite time_s"));
        }
        let spec = &pt.spectrum;
        if spec.real.len() != expected_len {
            return Err(format!(
                "spectrum length mismatch at timepoint {i}: expected {expected_len}, got {}",
                spec.real.len()
            ));
        }
        if !spec.axis.first_ppm.is_finite()
            || !spec.axis.step_ppm.is_finite()
            || spec.axis.step_ppm == 0.0
        {
            return Err(format!("timepoint {i} has invalid spectral axis"));
        }
        if spec.real.iter().any(|v| !v.is_finite()) {
            return Err(format!(
                "timepoint {i} contains non-finite intensity values"
            ));
        }
    }

    let mut order: Vec<usize> = (0..n_tp).collect();
    order.sort_by(|&a, &b| series.points[a].time_s.total_cmp(&series.points[b].time_s));
    let times_s: Vec<f64> = order.iter().map(|&i| series.points[i].time_s).collect();
    let times_min: Vec<f64> = times_s.iter().map(|&t| t / 60.0).collect();
    let ordered_pts: Vec<_> = order.iter().map(|&i| &series.points[i]).collect();
    let ordered_specs: Vec<&Spectrum1D> = ordered_pts.iter().map(|p| &p.spectrum).collect();
    let duration_s = (times_s[n_tp - 1] - times_s[0]).max(0.0);
    let duration_min = duration_s / 60.0;

    let mut warnings = series.warnings.clone();
    if n_tp == 3 {
        warnings.push(
            "only 3 timepoints supplied; >= 4 timepoints recommended for Mann-Kendall trend testing"
                .to_string(),
        );
    }

    // Robust baseline noise sigma across all timepoints (corrected for sub-bin linear interpolation).
    let mut per_spec_sigma: Vec<f64> = ordered_pts
        .iter()
        .map(|pt| {
            estimate_spectrum_noise_sigma(
                &pt.spectrum.real,
                pt.applied_shift_ppm,
                pt.spectrum.axis.step_ppm,
            )
        })
        .collect();
    let noise_sigma = median_in_place(&mut per_spec_sigma);

    let peak_windows = discover_consensus_peaks(&ordered_specs, noise_sigma, config);
    if peak_windows.is_empty() {
        warnings.push("no consensus peaks exceeded min_snr * noise_sigma".to_string());
        return Ok(DriftReport {
            series_label: series.label.clone(),
            n_timepoints: n_tp,
            duration_s,
            is_reacting: false,
            fdr_alpha: config.fdr_alpha,
            noise_sigma,
            total_peaks_tested: 0,
            growing_count: 0,
            decaying_count: 0,
            intermediate_count: 0,
            shift_drift_count: 0,
            observations: Vec::new(),
            shift_drift_summary: ShiftDriftSummary::default(),
            warnings,
        });
    }

    let neutral_mk = MannKendallResult {
        tau: 0.0,
        s_stat: 0.0,
        variance: 0.0,
        z_score: 0.0,
        p_value: 1.0,
    };

    struct PendingPeak {
        id: String,
        center_ppm: f64,
        lo_ppm: f64,
        hi_ppm: f64,
        integrals: Vec<f64>,
        peak_positions_ppm: Vec<f64>,
        mk: MannKendallResult,
        slope_per_min: f64,
        slope_to_noise: f64,
        relative_change: f64,
        intermediate_turn: Option<(usize, bool)>,
        turn_p_value: f64,
        max_shift_drift_ppm: f64,
        shift_drift_ppm_per_min: f64,
        shift_mk_p: f64,
    }

    let pos_snr_thresh = if noise_sigma > 0.0 {
        0.5 * config.min_snr * noise_sigma
    } else {
        1e-12
    };

    let mut pending = Vec::with_capacity(peak_windows.len());
    for (pi, &(center_ppm, lo_ppm, hi_ppm)) in peak_windows.iter().enumerate() {
        let mut integrals = Vec::with_capacity(n_tp);
        let mut peak_positions_ppm = Vec::with_capacity(n_tp);
        let mut valid_shift_times_min = Vec::with_capacity(n_tp);
        let mut valid_shift_ppms = Vec::with_capacity(n_tp);
        let mut weight_norm_acc = 0.0_f64;

        for (ti, spec) in ordered_specs.iter().enumerate() {
            let (area, w_norm, pos_opt) =
                integrate_window_and_peak_pos(spec, lo_ppm, hi_ppm, center_ppm, pos_snr_thresh);
            integrals.push(area);
            weight_norm_acc += w_norm;
            if let Some(pos) = pos_opt {
                peak_positions_ppm.push(pos);
                valid_shift_times_min.push(times_min[ti]);
                valid_shift_ppms.push(pos);
            } else {
                peak_positions_ppm.push(center_ppm);
            }
        }

        let avg_weight_norm = weight_norm_acc / (n_tp as f64);
        let integrated_noise = noise_sigma * avg_weight_norm;

        let max_int = integrals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let min_int = integrals.iter().copied().fold(f64::INFINITY, f64::min);
        let relative_change = if max_int.is_finite() && min_int.is_finite() {
            ((max_int - min_int) / max_int.max(1e-12)).max(0.0)
        } else {
            0.0
        };

        let mk = if n_tp >= 4 {
            mann_kendall_test(&integrals)?
        } else {
            neutral_mk
        };
        let slope_per_min = if duration_min > 0.0 {
            theil_sen_slope(&times_min, &integrals).unwrap_or(0.0)
        } else {
            0.0
        };
        let slope_to_noise = (slope_per_min * duration_min).abs() / integrated_noise.max(1e-12);

        let (intermediate_turn, turn_p_value) = match detect_intermediate_turn_with_p(
            &times_s,
            &integrals,
            integrated_noise,
            config.fdr_alpha,
        ) {
            Some((idx, is_rise, p_turn)) => (Some((idx, is_rise)), p_turn),
            None => (None, 1.0),
        };

        let (max_shift_drift_ppm, shift_drift_ppm_per_min, shift_mk_p) =
            if valid_shift_ppms.len() >= 2 {
                let s_min = valid_shift_ppms
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min);
                let s_max = valid_shift_ppms
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max);
                let drift_excursion = (s_max - s_min).max(0.0);
                let shift_slope =
                    theil_sen_slope(&valid_shift_times_min, &valid_shift_ppms).unwrap_or(0.0);
                let shift_p = if valid_shift_ppms.len() >= 4 {
                    mann_kendall_test(&valid_shift_ppms)
                        .map(|r| r.p_value)
                        .unwrap_or(1.0)
                } else {
                    1.0
                };
                (drift_excursion, shift_slope, shift_p)
            } else {
                (0.0, 0.0, 1.0)
            };

        pending.push(PendingPeak {
            id: format!("drift_pk_{pi}"),
            center_ppm,
            lo_ppm,
            hi_ppm,
            integrals,
            peak_positions_ppm,
            mk,
            slope_per_min,
            slope_to_noise,
            relative_change,
            intermediate_turn,
            turn_p_value,
            max_shift_drift_ppm,
            shift_drift_ppm_per_min,
            shift_mk_p,
        });
    }

    let raw_p: Vec<f64> = pending.iter().map(|p| p.mk.p_value).collect();
    let q_values = benjamini_hochberg_fdr(&raw_p);
    let raw_turn_p: Vec<f64> = pending.iter().map(|p| p.turn_p_value).collect();
    let turn_q_values = benjamini_hochberg_fdr(&raw_turn_p);
    let raw_shift_p: Vec<f64> = pending.iter().map(|p| p.shift_mk_p).collect();
    let shift_q_values = benjamini_hochberg_fdr(&raw_shift_p);

    let mut observations = Vec::with_capacity(pending.len());
    let mut growing_count = 0usize;
    let mut decaying_count = 0usize;
    let mut intermediate_count = 0usize;
    let mut shift_drift_count = 0usize;
    let mut shift_excursions = Vec::with_capacity(pending.len());

    for (idx, p) in pending.into_iter().enumerate() {
        let q_value = q_values[idx];
        let turn_q_value = turn_q_values[idx];
        let shift_q_value = shift_q_values[idx];
        shift_excursions.push(p.max_shift_drift_ppm);

        let (trend, is_significant, apex_index, apex_time_s, rationale) =
            if let Some((apex_idx, is_rise_then_decay)) = p.intermediate_turn.filter(|_| {
                turn_q_value <= config.fdr_alpha && p.relative_change >= config.min_rel_change
            }) {
                let kind = if is_rise_then_decay {
                    PeakTrendKind::RiseThenDecay
                } else {
                    PeakTrendKind::DecayThenRise
                };
                let desc = if is_rise_then_decay {
                    "significant rise-then-decay intermediate turn"
                } else {
                    "significant decay-then-rise turn"
                };
                (
                    kind,
                    true,
                    Some(apex_idx),
                    Some(times_s[apex_idx]),
                    format!(
                        "{desc} at t={:.1} s (q_turn={:.2e}, rel_change={:.1}%)",
                        times_s[apex_idx],
                        turn_q_value,
                        p.relative_change * 100.0
                    ),
                )
            } else if q_value <= config.fdr_alpha
                && p.slope_to_noise >= config.min_slope_to_noise
                && p.relative_change >= config.min_rel_change
                && p.mk.tau != 0.0
            {
                let kind = if p.mk.tau > 0.0 {
                    PeakTrendKind::Growing
                } else {
                    PeakTrendKind::Decaying
                };
                (
                    kind,
                    true,
                    None,
                    None,
                    format!(
                    "monotonic trend tau={:+.3}, q={:.2e}, slope/noise={:.1}, rel_change={:.1}%",
                    p.mk.tau,
                    q_value,
                    p.slope_to_noise,
                    p.relative_change * 100.0
                ),
                )
            } else if p.max_shift_drift_ppm >= config.min_shift_drift_ppm
                && shift_q_value <= config.fdr_alpha
            {
                (
                    PeakTrendKind::ShiftDrift,
                    true,
                    None,
                    None,
                    format!(
                        "site-specific shift drift {:.4} ppm ({:+.5} ppm/min, q_shift={:.2e})",
                        p.max_shift_drift_ppm, p.shift_drift_ppm_per_min, shift_q_value
                    ),
                )
            } else {
                (
                    PeakTrendKind::Stationary,
                    false,
                    None,
                    None,
                    format!(
                        "stationary (tau={:+.3}, q={:.3}, slope/noise={:.2}, rel_change={:.1}%)",
                        p.mk.tau,
                        q_value,
                        p.slope_to_noise,
                        p.relative_change * 100.0
                    ),
                )
            };

        let suggested_role = match trend {
            PeakTrendKind::Decaying => {
                decaying_count += 1;
                SpeciesRole::Reactant
            }
            PeakTrendKind::RiseThenDecay => {
                intermediate_count += 1;
                SpeciesRole::Intermediate
            }
            PeakTrendKind::DecayThenRise => {
                intermediate_count += 1;
                SpeciesRole::Unknown
            }
            PeakTrendKind::Growing => {
                growing_count += 1;
                SpeciesRole::Product
            }
            PeakTrendKind::ShiftDrift => {
                shift_drift_count += 1;
                SpeciesRole::Unknown
            }
            PeakTrendKind::Stationary => SpeciesRole::Unknown,
        };

        observations.push(PeakDriftObservation {
            id: p.id,
            center_ppm: p.center_ppm,
            lo_ppm: p.lo_ppm,
            hi_ppm: p.hi_ppm,
            trend,
            suggested_role,
            integrals: p.integrals,
            peak_positions_ppm: p.peak_positions_ppm,
            mann_kendall: p.mk,
            q_value,
            slope_per_min: p.slope_per_min,
            slope_to_noise: p.slope_to_noise,
            relative_change: p.relative_change,
            apex_index,
            apex_time_s,
            max_shift_drift_ppm: p.max_shift_drift_ppm,
            shift_drift_ppm_per_min: p.shift_drift_ppm_per_min,
            is_significant,
            rationale,
        });
    }

    let max_abs_shift_ppm = shift_excursions.iter().copied().fold(0.0_f64, f64::max);
    let median_abs_shift_ppm = if shift_excursions.is_empty() {
        0.0
    } else {
        median_in_place(&mut shift_excursions)
    };

    let is_reacting = growing_count + decaying_count + intermediate_count > 0;
    Ok(DriftReport {
        series_label: series.label.clone(),
        n_timepoints: n_tp,
        duration_s,
        is_reacting,
        fdr_alpha: config.fdr_alpha,
        noise_sigma,
        total_peaks_tested: observations.len(),
        growing_count,
        decaying_count,
        intermediate_count,
        shift_drift_count,
        observations,
        shift_drift_summary: ShiftDriftSummary {
            median_abs_shift_ppm,
            max_abs_shift_ppm,
            drifting_peak_count: shift_drift_count,
        },
        warnings,
    })
}

fn trend_label(kind: PeakTrendKind) -> &'static str {
    match kind {
        PeakTrendKind::Stationary => "stationary",
        PeakTrendKind::Growing => "growing",
        PeakTrendKind::Decaying => "decaying",
        PeakTrendKind::RiseThenDecay => "rise_then_decay",
        PeakTrendKind::DecayThenRise => "decay_then_rise",
        PeakTrendKind::ShiftDrift => "shift_drift",
    }
}

fn sanitize_id_component(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_underscore = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_underscore = false;
        } else if !prev_underscore && !out.is_empty() {
            out.push('_');
            prev_underscore = true;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    if out.is_empty() {
        "series".to_string()
    } else {
        out
    }
}

/// Emit significant drift and kinetic-trend observations from a [`DriftReport`] into an [`EvidenceGraph`].
pub fn emit_drift_to_evidence_graph(
    report: &DriftReport,
    graph: &mut EvidenceGraph,
) -> Result<usize, String> {
    let mut existing_ids: BTreeSet<String> =
        graph.observations.iter().map(|o| o.id.clone()).collect();
    let series_slug = sanitize_id_component(&report.series_label);
    let mut emitted = 0usize;

    for obs in &report.observations {
        if !obs.is_significant {
            continue;
        }
        if !obs.center_ppm.is_finite()
            || !obs.lo_ppm.is_finite()
            || !obs.hi_ppm.is_finite()
            || obs.lo_ppm > obs.hi_ppm
        {
            return Err(format!(
                "observation '{}' has invalid ppm anchor ({}, {}, {})",
                obs.id, obs.center_ppm, obs.lo_ppm, obs.hi_ppm
            ));
        }

        let obs_id = format!(
            "obs_rxn_drift_{}_{}",
            series_slug,
            sanitize_id_component(&obs.id)
        );
        if existing_ids.contains(&obs_id) {
            continue;
        }

        let mut notes = format!(
            "tau={:.4}; q_value={:.4e}; slope_per_min={:.6}; slope_to_noise={:.3}; max_shift_drift_ppm={:.5}; shift_drift_ppm_per_min={:.6}; role={:?}",
            obs.mann_kendall.tau,
            obs.q_value,
            obs.slope_per_min,
            obs.slope_to_noise,
            obs.max_shift_drift_ppm,
            obs.shift_drift_ppm_per_min,
            obs.suggested_role,
        );
        if let Some(apex_t) = obs.apex_time_s {
            notes.push_str(&format!("; apex_time_s={apex_t:.2}"));
        }

        let spec_obs = SpectralObservation {
            id: obs_id.clone(),
            experiment: ExperimentKind::H1,
            experiment_label: format!(
                "reaction_drift:{} ({})",
                trend_label(obs.trend),
                report.series_label
            ),
            anchor: SpectralAnchor::Point1D {
                ppm: obs.center_ppm,
                lo_ppm: obs.lo_ppm,
                hi_ppm: obs.hi_ppm,
            },
            referencing: None,
            fit_summary: None,
            assigned_resonance_ids: Vec::new(),
            notes,
        };

        graph
            .add_observation(spec_obs)
            .map_err(|e| format!("failed to add drift observation '{obs_id}': {e}"))?;
        existing_ids.insert(obs_id);
        emitted += 1;
    }

    Ok(emitted)
}
