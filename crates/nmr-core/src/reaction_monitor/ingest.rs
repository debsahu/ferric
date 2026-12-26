//! Sequential 1D / pseudo-2D reaction-monitoring ingest, vendor timestamp parsing,
//! receiver-gain normalization, and internal-reference chemical-shift alignment (`T33.1`).
//!
//! # Clean-Room Provenance
//! Open Bruker `acqus`/`procs`/`vdlist`, Varian/Agilent `procpar`, and JCAMP-DX v5.0
//! text specifications (McDonald & Wilks, *Appl. Spectrosc.* **1988**, 42, 151–162).

use std::collections::HashMap;
#[cfg(not(target_arch = "wasm32"))]
use std::fs;
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

use crate::chem_analyt::jcamp_spec1d::read_jcamp;
use crate::nmr1d::{Experiment1DKind, Spectrum1D};
use crate::spectrum::AxisPpm;

use super::{
    BrukerAcqusMeta, IngestConfig, IngestNormalization, ReactionSeries, TimeAxisSource,
    TimePointSpectrum,
};

const MAX_VARIAN_PAD_LEN: usize = 65_536;
const MAX_NC_PROC_ABS: i32 = 128;

// ============================================================================
// Vendor Parameter Parsing Helpers
// ============================================================================

/// Parse a numeric value with optional time unit suffix into seconds.
///
/// Supported suffixes (case-insensitive): `s`/`sec`/`secs`, `ms`/`msec`,
/// `us`/`µs`/`usec`, `m`/`min`/`mins`, `h`/`hr`/`hrs`. Bare numbers are seconds.
fn parse_time_token_seconds(token: &str) -> Result<f64, String> {
    let trimmed = token.trim();
    if trimmed.is_empty() {
        return Err("empty time token".to_string());
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower == "nan"
        || lower == "+nan"
        || lower == "-nan"
        || lower == "inf"
        || lower == "+inf"
        || lower == "-inf"
        || lower == "infinity"
        || lower == "-infinity"
    {
        return Err(format!("non-finite time token '{trimmed}'"));
    }

    // Split numeric prefix from unit suffix at the first ASCII alphabetic or 'µ' char
    // that is not part of scientific notation (`e`/`E` followed by digit or `+`/`-`).
    let bytes = trimmed.as_bytes();
    let mut split = trimmed.len();
    let mut idx = 0usize;
    let mut saw_digit = false;
    let mut saw_dot = false;
    while idx < bytes.len() {
        let b = bytes[idx];
        if b.is_ascii_digit() {
            saw_digit = true;
            idx += 1;
        } else if b == b'.' && !saw_dot {
            saw_dot = true;
            idx += 1;
        } else if (b == b'+' || b == b'-') && idx == 0 {
            idx += 1;
        } else if (b == b'e' || b == b'E') && saw_digit {
            // Check whether this is scientific notation (next byte is digit, +, or -)
            if let Some(&next) = bytes.get(idx + 1) {
                if next.is_ascii_digit() || next == b'+' || next == b'-' {
                    idx += 2;
                    while idx < bytes.len() && bytes[idx].is_ascii_digit() {
                        idx += 1;
                    }
                    continue;
                }
            }
            split = idx;
            break;
        } else {
            split = idx;
            break;
        }
    }

    if !saw_digit || split == 0 {
        return Err(format!("malformed time token '{trimmed}'"));
    }

    let num_str = &trimmed[..split];
    let unit_str = trimmed[split..].trim().to_ascii_lowercase();
    let val = num_str
        .parse::<f64>()
        .map_err(|_| format!("invalid numeric time value '{num_str}' in '{trimmed}'"))?;
    if !val.is_finite() {
        return Err(format!("non-finite time value '{trimmed}'"));
    }
    if val < 0.0 {
        return Err(format!("negative time value '{trimmed}' is not allowed"));
    }

    let mult = unit_multiplier(&unit_str)
        .ok_or_else(|| format!("unknown time unit suffix '{unit_str}' in '{trimmed}'"))?;
    let seconds = val * mult;
    if !seconds.is_finite() {
        return Err(format!("time value overflow for '{trimmed}'"));
    }
    Ok(seconds)
}

fn unit_multiplier(unit_lower: &str) -> Option<f64> {
    match unit_lower {
        "" | "s" | "sec" | "secs" => Some(1.0),
        "ms" | "msec" => Some(1e-3),
        "us" | "µs" | "usec" => Some(1e-6),
        "m" | "min" | "mins" => Some(60.0),
        "h" | "hr" | "hrs" => Some(3600.0),
        _ => None,
    }
}

fn is_comment_start(line: &str) -> &str {
    let mut end = line.len();
    for marker in ["#", ";", "$$"] {
        if let Some(pos) = line.find(marker) {
            if pos < end {
                end = pos;
            }
        }
    }
    &line[..end]
}

/// Parse a Bruker `vdlist` text file (seconds, with optional `s`/`ms`/`us`/`m`/`h` suffixes).
pub fn parse_bruker_vdlist_str(raw: &str) -> Result<Vec<f64>, String> {
    let mut delays = Vec::new();
    for (line_no, raw_line) in raw.lines().enumerate() {
        let stripped = is_comment_start(raw_line).trim();
        if stripped.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = stripped.split_whitespace().collect();
        if tokens.is_empty() {
            continue;
        }
        if tokens.len() == 2 && unit_multiplier(&tokens[1].to_ascii_lowercase()).is_some() {
            let combined = format!("{}{}", tokens[0], tokens[1]);
            let s = parse_time_token_seconds(&combined)
                .map_err(|e| format!("vdlist line {}: {e}", line_no + 1))?;
            delays.push(s);
        } else {
            for tok in tokens {
                let s = parse_time_token_seconds(tok)
                    .map_err(|e| format!("vdlist line {}: {e}", line_no + 1))?;
                delays.push(s);
            }
        }
    }
    if delays.is_empty() {
        return Err("empty Bruker vdlist: no valid delay entries found".to_string());
    }
    Ok(delays)
}

fn parse_bruker_jcamp_scalars(text: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for line in text.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("##$") {
            if let Some((k, v)) = rest.split_once('=') {
                map.insert(k.trim().to_ascii_uppercase(), v.trim().to_string());
            }
        }
    }
    map
}

/// Parse timestamp (`DATE_START`/`DATE`), receiver gain (`RG`), `NC_proc`, `TE`, `NS`,
/// `AQ`/`D1` duration, and timestamp provenance from Bruker `acqus`/`procs` text.
/// Prefers `DATE_START` over `DATE`.
pub fn parse_bruker_acqus_time_and_gain(acqus: &str, procs: Option<&str>) -> BrukerAcqusMeta {
    let amap = parse_bruker_jcamp_scalars(acqus);
    let pmap = procs.map(parse_bruker_jcamp_scalars);

    let parse_nonneg_f64 = |val: &str| -> Option<f64> {
        val.split_whitespace()
            .next()
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
    };
    let parse_pos_f64 = |val: &str| -> Option<f64> {
        val.split_whitespace()
            .next()
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
    };

    let (epoch_s, used_date_start) =
        if let Some(t) = amap.get("DATE_START").and_then(|s| parse_nonneg_f64(s)) {
            (Some(t), Some(true))
        } else if let Some(t) = amap.get("DATE").and_then(|s| parse_nonneg_f64(s)) {
            (Some(t), Some(false))
        } else {
            (None, None)
        };
    let receiver_gain = amap.get("RG").and_then(|s| parse_pos_f64(s));
    let temperature_k = amap.get("TE").and_then(|s| parse_pos_f64(s));
    let num_scans = amap
        .get("NS")
        .and_then(|s| s.split_whitespace().next())
        .and_then(|s| s.parse::<u32>().ok());
    let nc_proc = pmap
        .as_ref()
        .and_then(|m| m.get("NC_PROC"))
        .and_then(|s| s.split_whitespace().next())
        .and_then(|s| s.parse::<i32>().ok())
        .filter(|v| (-MAX_NC_PROC_ABS..=MAX_NC_PROC_ABS).contains(v));

    let aq_s = amap
        .get("AQ")
        .and_then(|s| parse_nonneg_f64(s))
        .or_else(|| {
            let td = amap.get("TD").and_then(|s| parse_pos_f64(s))?;
            let sw_h = amap.get("SW_H").and_then(|s| parse_pos_f64(s))?;
            Some((0.5 * td) / sw_h).filter(|v| v.is_finite() && *v >= 0.0)
        });
    let d1_s = amap
        .get("D1")
        .and_then(|s| parse_nonneg_f64(s))
        .or_else(|| parse_bruker_d_array_element(acqus, 1));
    let acquisition_duration_s = match (num_scans, aq_s, d1_s) {
        (Some(ns), Some(aq), d1_opt) if ns > 0 => {
            let dur = (ns as f64) * (aq + d1_opt.unwrap_or(0.0));
            (dur.is_finite() && dur > 0.0).then_some(dur)
        }
        (Some(ns), None, Some(d1)) if ns > 0 => {
            let dur = (ns as f64) * d1;
            (dur.is_finite() && dur > 0.0).then_some(dur)
        }
        _ => None,
    };

    BrukerAcqusMeta {
        epoch_s,
        receiver_gain,
        nc_proc,
        temperature_k,
        num_scans,
        used_date_start,
        acquisition_duration_s,
    }
}

/// Extract element `index` from a Bruker JCAMP array such as `##$D= (0..63)\n0 1.5 ...`.
fn parse_bruker_d_array_element(text: &str, index: usize) -> Option<f64> {
    let mut collecting = false;
    let mut values = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        if !collecting {
            if let Some(rest) = t.strip_prefix("##$") {
                if let Some((k, v)) = rest.split_once('=') {
                    if k.trim().eq_ignore_ascii_case("D") {
                        let vt = v.trim();
                        if vt.starts_with('(') {
                            collecting = true;
                            if let Some((_, after_paren)) = vt.split_once(')') {
                                for tok in after_paren.split_whitespace() {
                                    if let Ok(val) = tok.parse::<f64>() {
                                        values.push(val);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else {
            if t.starts_with("##") || t.starts_with("$$") {
                break;
            }
            for tok in t.split_whitespace() {
                if let Ok(val) = tok.parse::<f64>() {
                    values.push(val);
                }
            }
            if values.len() > index {
                break;
            }
        }
    }
    values
        .get(index)
        .copied()
        .filter(|v| v.is_finite() && *v >= 0.0)
}

/// Parse a Varian/Agilent `procpar` `pad` pre-acquisition delay array (seconds).
pub fn parse_varian_procpar_pad(procpar: &str) -> Result<Vec<f64>, String> {
    let lines: Vec<&str> = procpar.lines().collect();
    let mut i = 0usize;
    while i < lines.len() {
        let trimmed = lines[i].trim();
        let mut head_iter = trimmed.split_whitespace();
        if head_iter.next() == Some("pad") {
            let Some(count_line) = lines.get(i + 1) else {
                return Err(
                    "Varian procpar 'pad' parameter is missing its value count line".to_string(),
                );
            };
            let mut val_tokens = count_line.split_whitespace();
            let Some(count_str) = val_tokens.next() else {
                return Err("Varian procpar 'pad' value count line is empty".to_string());
            };
            let count = count_str
                .parse::<usize>()
                .map_err(|_| format!("invalid Varian procpar 'pad' array count '{count_str}'"))?;
            if count == 0 || count > MAX_VARIAN_PAD_LEN {
                return Err(format!(
                    "Varian procpar 'pad' array count ({count}) out of range 1..={MAX_VARIAN_PAD_LEN}"
                ));
            }

            let mut values = Vec::with_capacity(count);
            for tok in val_tokens {
                if values.len() == count {
                    break;
                }
                let v = tok
                    .parse::<f64>()
                    .map_err(|_| format!("malformed Varian procpar 'pad' value '{tok}'"))?;
                if !v.is_finite() {
                    return Err(format!("non-finite Varian procpar 'pad' value '{tok}'"));
                }
                if v < 0.0 {
                    return Err(format!("negative Varian procpar 'pad' value '{tok}'"));
                }
                values.push(v);
            }

            // Collect continuation lines if the array wraps across multiple lines.
            let mut line_idx = i + 2;
            while values.len() < count && line_idx < lines.len() {
                let cont = lines[line_idx].trim();
                if cont.is_empty() {
                    line_idx += 1;
                    continue;
                }
                for tok in cont.split_whitespace() {
                    if values.len() == count {
                        break;
                    }
                    let v = tok.parse::<f64>().map_err(|_| {
                        format!("truncated or malformed Varian procpar 'pad' value '{tok}'")
                    })?;
                    if !v.is_finite() {
                        return Err(format!("non-finite Varian procpar 'pad' value '{tok}'"));
                    }
                    if v < 0.0 {
                        return Err(format!("negative Varian procpar 'pad' value '{tok}'"));
                    }
                    values.push(v);
                }
                line_idx += 1;
            }

            if values.len() != count {
                return Err(format!(
                    "truncated Varian procpar 'pad' array: expected {count} values, got {}",
                    values.len()
                ));
            }
            return Ok(values);
        }
        i += 1;
    }
    Err("Varian procpar parameter 'pad' not found".to_string())
}

// ============================================================================
// Normalization & Alignment
// ============================================================================

fn validate_axis_and_data(spec: &Spectrum1D, idx: usize) -> Result<(), String> {
    if spec.real.len() < 2 {
        return Err(format!(
            "spectrum {idx} has fewer than 2 points ({})",
            spec.real.len()
        ));
    }
    if spec.axis.size != spec.real.len() {
        return Err(format!(
            "spectrum {idx} axis size ({}) does not match real data length ({})",
            spec.axis.size,
            spec.real.len()
        ));
    }
    if !spec.axis.first_ppm.is_finite()
        || !spec.axis.step_ppm.is_finite()
        || !spec.axis.obs_mhz.is_finite()
    {
        return Err(format!("spectrum {idx} has non-finite axis parameters"));
    }
    if spec.axis.step_ppm >= 0.0 {
        return Err(format!(
            "spectrum {idx} axis must be descending ppm (got step_ppm={})",
            spec.axis.step_ppm
        ));
    }
    if spec.axis.obs_mhz <= 0.0 {
        return Err(format!(
            "spectrum {idx} observation frequency must be positive (got {} MHz)",
            spec.axis.obs_mhz
        ));
    }
    if let Some(pos) = spec.real.iter().position(|v| !v.is_finite()) {
        return Err(format!(
            "spectrum {idx} contains non-finite real value at index {pos}"
        ));
    }
    if let Some(ref im) = spec.imag {
        if im.len() != spec.real.len() {
            return Err(format!(
                "spectrum {idx} imag length does not match real length"
            ));
        }
        if let Some(pos) = im.iter().position(|v| !v.is_finite()) {
            return Err(format!(
                "spectrum {idx} contains non-finite imag value at index {pos}"
            ));
        }
    }
    Ok(())
}

fn validate_grid_match(ref_axis: &AxisPpm, axis: &AxisPpm, idx: usize) -> Result<(), String> {
    if axis.size != ref_axis.size {
        return Err(format!(
            "grid mismatch at spectrum {idx}: expected {} points, got {}",
            ref_axis.size, axis.size
        ));
    }
    if (axis.first_ppm - ref_axis.first_ppm).abs() > 1e-6 {
        return Err(format!(
            "grid mismatch at spectrum {idx}: expected first_ppm={:.6}, got {:.6}",
            ref_axis.first_ppm, axis.first_ppm
        ));
    }
    if (axis.step_ppm - ref_axis.step_ppm).abs() > 1e-9 {
        return Err(format!(
            "grid mismatch at spectrum {idx}: expected step_ppm={:.9}, got {:.9}",
            ref_axis.step_ppm, axis.step_ppm
        ));
    }
    Ok(())
}

/// Shift a uniformly sampled 1D spectrum by `+shift_ppm` onto the same axis using linear
/// interpolation (zero outside the acquired spectral range).
fn shift_spectrum_linear(axis: &AxisPpm, values: &[f64], shift_ppm: f64) -> Vec<f64> {
    let n = values.len();
    let max_idx = (n - 1) as f64;
    let mut out = vec![0.0_f64; n];
    for (i, slot) in out.iter_mut().enumerate() {
        let x = axis.index_to_ppm(i as f64);
        let src_idx = axis.ppm_to_index(x - shift_ppm);
        if src_idx < 0.0 || src_idx > max_idx || !src_idx.is_finite() {
            *slot = 0.0;
            continue;
        }
        let i0 = src_idx.floor() as usize;
        let frac = src_idx - i0 as f64;
        if i0 >= n - 1 {
            *slot = values[n - 1];
        } else {
            *slot = values[i0] * (1.0 - frac) + values[i0 + 1] * frac;
        }
    }
    out
}

/// Trapezoidal integral of a real 1D spectrum over `[lo_ppm, hi_ppm]` (descending-ppm axis).
fn trapezoidal_integral_ppm(axis: &AxisPpm, real: &[f64], lo_ppm: f64, hi_ppm: f64) -> f64 {
    let n = real.len();
    if n < 2 {
        return 0.0;
    }
    let lo = lo_ppm.min(hi_ppm);
    let hi = lo_ppm.max(hi_ppm);
    let mut area = 0.0_f64;
    for i in 0..(n - 1) {
        let x0 = axis.index_to_ppm(i as f64);
        let x1 = axis.index_to_ppm((i + 1) as f64);
        let seg_lo = x0.min(x1);
        let seg_hi = x0.max(x1);
        if seg_hi <= lo || seg_lo >= hi {
            continue;
        }
        let a = seg_lo.max(lo);
        let b = seg_hi.min(hi);
        let span = seg_hi - seg_lo;
        if span <= 1e-18 {
            continue;
        }
        let (y_lo, y_hi) = if x0 <= x1 {
            (real[i], real[i + 1])
        } else {
            (real[i + 1], real[i])
        };
        let ta = (a - seg_lo) / span;
        let tb = (b - seg_lo) / span;
        let ya = y_lo + ta * (y_hi - y_lo);
        let yb = y_lo + tb * (y_hi - y_lo);
        area += 0.5 * (ya + yb) * (b - a);
    }
    area
}

/// Apply receiver-gain scaling, sub-bin internal-reference alignment, and optional area
/// normalization in place.
pub fn normalize_and_align_series(
    series: &mut ReactionSeries,
    config: &IngestConfig,
) -> Result<(), String> {
    if series.points.is_empty() {
        return Err("cannot normalize an empty reaction series".to_string());
    }
    if !config.max_ref_drift_ppm.is_finite() || config.max_ref_drift_ppm < 0.0 {
        return Err(format!(
            "invalid max_ref_drift_ppm ({})",
            config.max_ref_drift_ppm
        ));
    }

    let use_rg = matches!(
        config.normalization,
        IngestNormalization::ReceiverGain | IngestNormalization::ReceiverGainAndRefArea
    );
    let use_ref_area = matches!(
        config.normalization,
        IngestNormalization::InternalRefArea | IngestNormalization::ReceiverGainAndRefArea
    );

    if let Some(target_ppm) = config.ref_target_ppm {
        if !target_ppm.is_finite() {
            return Err(format!("non-finite ref_target_ppm ({target_ppm})"));
        }
        if !config.ref_search_half_width_ppm.is_finite() || config.ref_search_half_width_ppm < 0.0 {
            return Err(format!(
                "invalid ref_search_half_width_ppm ({})",
                config.ref_search_half_width_ppm
            ));
        }
    }

    let ref_area_window = if use_ref_area {
        if !config.ref_target_area.is_finite() || config.ref_target_area <= 0.0 {
            return Err(format!(
                "invalid ref_target_area ({}): must be positive and finite",
                config.ref_target_area
            ));
        }
        let (a, b) = if let Some(win) = config.ref_integral_window_ppm {
            win
        } else if let Some(target) = config.ref_target_ppm {
            (target - 0.1, target + 0.1)
        } else {
            return Err(
                "InternalRefArea normalization requires ref_integral_window_ppm or ref_target_ppm"
                    .to_string(),
            );
        };
        if !a.is_finite() || !b.is_finite() || (a - b).abs() <= 1e-12 {
            return Err(format!("invalid ref_integral_window_ppm ({a}, {b})"));
        }
        Some((a.min(b), a.max(b)))
    } else {
        None
    };

    let ref_axis = series.points[0].spectrum.axis.clone();
    for (i, pt) in series.points.iter().enumerate() {
        validate_axis_and_data(&pt.spectrum, i)?;
        if i > 0 {
            validate_grid_match(&ref_axis, &pt.spectrum.axis, i)?;
        }
    }

    let mut new_warnings = Vec::new();
    for pt in &mut series.points {
        // 1. Receiver-gain & NC_proc scaling.
        if use_rg {
            let rg_val = match pt.receiver_gain {
                Some(rg) => {
                    if !rg.is_finite() || rg <= 0.0 {
                        return Err(format!(
                            "invalid receiver_gain ({rg}) at timepoint {}: must be positive and finite",
                            pt.index
                        ));
                    }
                    Some(rg)
                }
                None => None,
            };
            let nc_val = match pt.nc_proc {
                Some(nc) => {
                    if !(-MAX_NC_PROC_ABS..=MAX_NC_PROC_ABS).contains(&nc) {
                        return Err(format!(
                            "nc_proc ({nc}) at timepoint {} out of bounds [-{MAX_NC_PROC_ABS}, {MAX_NC_PROC_ABS}]",
                            pt.index
                        ));
                    }
                    Some(nc)
                }
                None => None,
            };

            if rg_val.is_some() || nc_val.is_some() {
                let rg = rg_val.unwrap_or(1.0);
                let nc = nc_val.unwrap_or(0);
                let denom = rg * 2.0_f64.powi(nc);
                if !denom.is_finite() || denom <= 0.0 {
                    return Err(format!(
                        "invalid RG/NC_proc scaling denominator ({denom}) at timepoint {}",
                        pt.index
                    ));
                }
                let factor = 1.0 / denom;
                if !factor.is_finite() || factor <= 0.0 {
                    return Err(format!(
                        "non-finite RG/NC_proc scaling factor at timepoint {}",
                        pt.index
                    ));
                }
                for v in &mut pt.spectrum.real {
                    *v *= factor;
                }
                if let Some(ref mut im) = pt.spectrum.imag {
                    for v in im {
                        *v *= factor;
                    }
                }
                pt.normalization_scale *= factor;
            }
        }

        // 2. Internal-reference sub-bin peak alignment.
        if let Some(target_ppm) = config.ref_target_ppm {
            let n = pt.spectrum.real.len();
            let hw = config.ref_search_half_width_ppm;
            let mut best_i: Option<usize> = None;
            let mut best_y = f64::NEG_INFINITY;
            for i in 0..n {
                let x = pt.spectrum.axis.index_to_ppm(i as f64);
                if (x - target_ppm).abs() <= hw {
                    let y = pt.spectrum.real[i];
                    if y > best_y {
                        best_y = y;
                        best_i = Some(i);
                    }
                }
            }

            if let Some(bi) = best_i {
                let delta_bin = if bi > 0 && bi + 1 < n {
                    let y0 = pt.spectrum.real[bi - 1];
                    let y1 = pt.spectrum.real[bi];
                    let y2 = pt.spectrum.real[bi + 1];
                    let denom = y0 - 2.0 * y1 + y2;
                    if denom.abs() > 1e-18 {
                        (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5)
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                let obs_ppm = pt.spectrum.axis.index_to_ppm(bi as f64 + delta_bin);
                let shift_ppm = target_ppm - obs_ppm;
                if shift_ppm.abs() > config.max_ref_drift_ppm {
                    let msg = format!(
                        "timepoint {} reference drift {:.5} ppm exceeds max_ref_drift_ppm {:.5} ppm",
                        pt.index, shift_ppm, config.max_ref_drift_ppm
                    );
                    pt.spectrum.processing_warnings.push(msg.clone());
                    new_warnings.push(msg);
                }
                if shift_ppm.abs() > 1e-12 {
                    let shifted_real =
                        shift_spectrum_linear(&pt.spectrum.axis, &pt.spectrum.real, shift_ppm);
                    pt.spectrum.real = shifted_real;
                    if let Some(ref im) = pt.spectrum.imag {
                        pt.spectrum.imag =
                            Some(shift_spectrum_linear(&pt.spectrum.axis, im, shift_ppm));
                    }
                    pt.applied_shift_ppm += shift_ppm;
                }
            } else {
                let msg = format!(
                    "timepoint {}: no spectral bins found within ±{hw:.4} ppm of ref_target_ppm {target_ppm:.4}",
                    pt.index
                );
                pt.spectrum.processing_warnings.push(msg.clone());
                new_warnings.push(msg);
            }
        }

        // 3. Internal-reference area normalization.
        if let Some((lo_ppm, hi_ppm)) = ref_area_window {
            let area =
                trapezoidal_integral_ppm(&pt.spectrum.axis, &pt.spectrum.real, lo_ppm, hi_ppm);
            if !area.is_finite() || area <= 0.0 {
                return Err(format!(
                    "invalid internal reference area ({area}) at timepoint {} in [{lo_ppm:.4}, {hi_ppm:.4}] ppm: must be positive and finite",
                    pt.index
                ));
            }
            let scale = config.ref_target_area / area;
            if !scale.is_finite() || scale <= 0.0 {
                return Err(format!(
                    "non-finite area normalization factor at timepoint {}",
                    pt.index
                ));
            }
            for v in &mut pt.spectrum.real {
                *v *= scale;
            }
            if let Some(ref mut im) = pt.spectrum.imag {
                for v in im {
                    *v *= scale;
                }
            }
            pt.normalization_scale *= scale;
        }
    }

    if config.ref_target_ppm.is_some() {
        series.ref_target_ppm = config.ref_target_ppm;
    }
    series.warnings.extend(new_warnings);
    Ok(())
}

// ============================================================================
// In-Memory & String Series Ingest
// ============================================================================

/// Ingest a sequence of 1D spectra with optional explicit timestamps (seconds) and apply
/// alignment/normalization.
pub fn ingest_spectra_series(
    label: impl Into<String>,
    spectra: Vec<Spectrum1D>,
    explicit_times_s: Option<&[f64]>,
    config: &IngestConfig,
) -> Result<ReactionSeries, String> {
    if spectra.is_empty() {
        return Err("cannot ingest an empty list of spectra".to_string());
    }
    if let Some(times) = explicit_times_s {
        if times.len() != spectra.len() {
            return Err(format!(
                "timestamp count ({}) does not match spectrum count ({})",
                times.len(),
                spectra.len()
            ));
        }
        for (i, &t) in times.iter().enumerate() {
            if !t.is_finite() || t < 0.0 {
                return Err(format!(
                    "invalid timestamp at index {i} ({t}): must be finite and >= 0"
                ));
            }
        }
    } else if !config.fallback_step_s.is_finite() || config.fallback_step_s <= 0.0 {
        return Err(format!(
            "invalid fallback_step_s ({}): must be finite and > 0",
            config.fallback_step_s
        ));
    }

    let ref_axis = spectra[0].axis.clone();
    let mut points = Vec::with_capacity(spectra.len());
    for (i, spec) in spectra.into_iter().enumerate() {
        validate_axis_and_data(&spec, i)?;
        if i > 0 {
            validate_grid_match(&ref_axis, &spec.axis, i)?;
        }
        let (time_s, time_source) = match explicit_times_s {
            Some(times) => (times[i], TimeAxisSource::Explicit),
            None => (
                i as f64 * config.fallback_step_s,
                TimeAxisSource::IndexFallback,
            ),
        };
        let temperature_k = spec.temperature_k;
        points.push(TimePointSpectrum {
            index: i,
            time_s,
            time_source,
            temperature_k,
            receiver_gain: None,
            nc_proc: None,
            applied_shift_ppm: 0.0,
            normalization_scale: 1.0,
            spectrum: spec,
        });
    }

    points.sort_by(|a, b| a.time_s.total_cmp(&b.time_s).then(a.index.cmp(&b.index)));
    let mut series = ReactionSeries {
        label: label.into(),
        points,
        ref_target_ppm: config.ref_target_ppm,
        warnings: Vec::new(),
    };
    normalize_and_align_series(&mut series, config)?;
    Ok(series)
}

fn parse_header_time_s(raw_header: &str) -> Result<Option<f64>, String> {
    let cleaned = raw_header.trim().trim_matches(['"', '\'']).trim();
    if cleaned.is_empty() {
        return Ok(None);
    }
    let candidate = if let Some((_, rhs)) = cleaned.rsplit_once('=') {
        rhs.trim()
    } else {
        cleaned
    };
    let lower = candidate.to_ascii_lowercase();
    if lower == "nan"
        || lower == "+nan"
        || lower == "-nan"
        || lower == "inf"
        || lower == "+inf"
        || lower == "-inf"
        || lower == "infinity"
        || lower == "-infinity"
    {
        return Err(format!("non-finite timestamp in header '{raw_header}'"));
    }

    // Strip optional leading "time_" / "time " / "t_" / "t " prefix if followed by digit or sign.
    let stripped = if let Some(rest) = lower
        .strip_prefix("time_")
        .or_else(|| lower.strip_prefix("time "))
        .or_else(|| lower.strip_prefix("t_"))
        .or_else(|| lower.strip_prefix("t "))
    {
        rest.trim()
    } else if let Some(rest) = lower.strip_prefix('t') {
        if rest.starts_with(|c: char| c.is_ascii_digit() || c == '-' || c == '+') {
            rest
        } else {
            lower.as_str()
        }
    } else {
        lower.as_str()
    };

    if stripped.starts_with(|c: char| c.is_ascii_digit() || c == '-' || c == '+' || c == '.') {
        let secs = parse_time_token_seconds(stripped)
            .map_err(|e| format!("invalid header timestamp '{raw_header}': {e}"))?;
        Ok(Some(secs))
    } else {
        Ok(None)
    }
}

/// Ingest a stacked CSV/TSV reaction series (`ppm` column + time-labeled intensity columns).
pub fn ingest_stacked_csv_str(
    label: impl Into<String>,
    raw: &str,
    obs_mhz: f64,
    config: &IngestConfig,
) -> Result<ReactionSeries, String> {
    if !obs_mhz.is_finite() || obs_mhz <= 0.0 {
        return Err(format!(
            "invalid obs_mhz ({obs_mhz}): must be positive and finite"
        ));
    }

    let lines: Vec<&str> = raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect();
    if lines.is_empty() {
        return Err("empty stacked CSV/TSV input".to_string());
    }

    let header_line = lines[0];
    let delim = if header_line.contains('\t') {
        '\t'
    } else {
        ','
    };
    let headers: Vec<&str> = header_line.split(delim).map(str::trim).collect();
    if headers.len() < 2 {
        return Err(format!(
            "stacked CSV/TSV must have at least 2 columns (ppm + >=1 timepoint), got {}",
            headers.len()
        ));
    }

    let n_cols = headers.len();
    let n_specs = n_cols - 1;
    let mut parsed_times = Vec::with_capacity(n_specs);
    let mut all_times_present = true;
    for h in &headers[1..] {
        match parse_header_time_s(h)? {
            Some(t) => parsed_times.push(t),
            None => all_times_present = false,
        }
    }
    if !all_times_present && (!config.fallback_step_s.is_finite() || config.fallback_step_s <= 0.0)
    {
        return Err(format!(
            "invalid fallback_step_s ({}): must be finite and > 0",
            config.fallback_step_s
        ));
    }

    if lines.len() < 3 {
        return Err("stacked CSV/TSV must contain at least 2 data rows".to_string());
    }

    let n_rows = lines.len() - 1;
    let mut ppms = Vec::with_capacity(n_rows);
    let mut columns: Vec<Vec<f64>> = (0..n_specs).map(|_| Vec::with_capacity(n_rows)).collect();

    for (r_idx, line) in lines[1..].iter().enumerate() {
        let cells: Vec<&str> = line.split(delim).map(str::trim).collect();
        if cells.len() != n_cols {
            return Err(format!(
                "ragged row {} in stacked CSV/TSV: expected {n_cols} columns, got {}",
                r_idx + 2,
                cells.len()
            ));
        }
        let ppm = cells[0].parse::<f64>().map_err(|_| {
            format!(
                "malformed ppm value '{}' at data row {}",
                cells[0],
                r_idx + 1
            )
        })?;
        if !ppm.is_finite() {
            return Err(format!(
                "non-finite ppm value '{}' at data row {}",
                cells[0],
                r_idx + 1
            ));
        }
        ppms.push(ppm);
        for (c_idx, cell) in cells[1..].iter().enumerate() {
            let y = cell.parse::<f64>().map_err(|_| {
                format!(
                    "malformed intensity '{cell}' at data row {}, col {}",
                    r_idx + 1,
                    c_idx + 2
                )
            })?;
            if !y.is_finite() {
                return Err(format!(
                    "non-finite intensity '{cell}' at data row {}, col {}",
                    r_idx + 1,
                    c_idx + 2
                ));
            }
            columns[c_idx].push(y);
        }
    }

    // Ensure strictly descending ppm order.
    let mut ascending = true;
    let mut descending = true;
    for w in ppms.windows(2) {
        if w[1] <= w[0] {
            ascending = false;
        }
        if w[1] >= w[0] {
            descending = false;
        }
    }
    if ascending {
        ppms.reverse();
        for col in &mut columns {
            col.reverse();
        }
    } else if !descending {
        return Err("stacked CSV/TSV ppm axis must be strictly monotonic".to_string());
    }

    let ppm_max = ppms[0];
    let ppm_min = ppms[ppms.len() - 1];
    let axis = AxisPpm::from_bounds("1H", ppms.len(), ppm_max, ppm_min, obs_mhz);
    let mut warnings = Vec::new();
    let expected_step = axis.step_ppm.abs();
    let max_dev = ppms
        .windows(2)
        .map(|w| ((w[0] - w[1]) - expected_step).abs())
        .fold(0.0_f64, f64::max);
    if expected_step > 0.0 && max_dev > 0.05 * expected_step {
        warnings.push(format!(
            "stacked CSV/TSV ppm spacing deviates from uniform grid by up to {max_dev:.6} ppm"
        ));
    }

    let mut points = Vec::with_capacity(n_specs);
    for (i, col) in columns.into_iter().enumerate() {
        let (time_s, time_source) = if all_times_present {
            (parsed_times[i], TimeAxisSource::StackedFileHeader)
        } else {
            (
                i as f64 * config.fallback_step_s,
                TimeAxisSource::IndexFallback,
            )
        };
        let spec = Spectrum1D::new(
            headers[i + 1],
            Experiment1DKind::Proton1D,
            axis.clone(),
            col,
            None,
        );
        points.push(TimePointSpectrum {
            index: i,
            time_s,
            time_source,
            temperature_k: None,
            receiver_gain: None,
            nc_proc: None,
            applied_shift_ppm: 0.0,
            normalization_scale: 1.0,
            spectrum: spec,
        });
    }

    points.sort_by(|a, b| a.time_s.total_cmp(&b.time_s).then(a.index.cmp(&b.index)));
    let mut series = ReactionSeries {
        label: label.into(),
        points,
        ref_target_ppm: config.ref_target_ppm,
        warnings,
    };
    normalize_and_align_series(&mut series, config)?;
    Ok(series)
}

fn extract_jcamp_block_times(raw: &str) -> Vec<Option<f64>> {
    let mut times = Vec::new();
    let mut in_block = false;
    let mut is_link = false;
    let mut block_time: Option<f64> = None;

    let flush = |times: &mut Vec<Option<f64>>,
                 in_block: &mut bool,
                 is_link: &mut bool,
                 block_time: &mut Option<f64>| {
        if *in_block && !*is_link {
            times.push(*block_time);
        }
        *in_block = false;
        *is_link = false;
        *block_time = None;
    };

    for line in raw.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with("$$") {
            continue;
        }
        let u = t.to_ascii_uppercase();
        if u.starts_with("##TITLE=") {
            flush(&mut times, &mut in_block, &mut is_link, &mut block_time);
            in_block = true;
            if let Some((_, val)) = t.split_once('=') {
                block_time = extract_time_from_text(val);
            }
            continue;
        }
        if u.starts_with("##END=") {
            flush(&mut times, &mut in_block, &mut is_link, &mut block_time);
            continue;
        }
        if !in_block {
            continue;
        }
        if (u.starts_with("##DATA TYPE=") || u.starts_with("##DATATYPE=")) && u.contains("LINK") {
            is_link = true;
        } else if (u.starts_with("##TIME=") || u.starts_with("##$TIME=")) && block_time.is_none() {
            if let Some((_, val)) = t.split_once('=') {
                if let Ok(sec) = parse_time_token_seconds(val.trim()) {
                    block_time = Some(sec);
                }
            }
        }
    }
    flush(&mut times, &mut in_block, &mut is_link, &mut block_time);
    times
}

fn extract_time_from_text(text: &str) -> Option<f64> {
    let lower = text.to_ascii_lowercase();
    for key in ["time=", "t="] {
        if let Some(pos) = lower.find(key) {
            let after = &text[pos + key.len()..];
            let tok = after
                .trim_start()
                .split(|c: char| c.is_whitespace() || c == ',' || c == ';' || c == ')' || c == ']')
                .next()
                .unwrap_or("");
            if let Ok(s) = parse_time_token_seconds(tok) {
                return Some(s);
            }
        }
    }
    None
}

/// Ingest a multi-block stacked JCAMP-DX `.jdx` reaction series.
pub fn ingest_stacked_jcamp_str(
    label: impl Into<String>,
    raw: &str,
    config: &IngestConfig,
) -> Result<ReactionSeries, String> {
    let jcamp_specs = read_jcamp(raw)?;
    let block_times = extract_jcamp_block_times(raw);
    let mut parsed_times: Vec<f64> = Vec::with_capacity(jcamp_specs.len());
    let mut all_have_times = jcamp_specs.len() == block_times.len();

    for (i, _) in jcamp_specs.iter().enumerate() {
        match block_times.get(i).copied().flatten() {
            Some(t) => parsed_times.push(t),
            None => all_have_times = false,
        }
    }

    if !all_have_times && (!config.fallback_step_s.is_finite() || config.fallback_step_s <= 0.0) {
        return Err(format!(
            "invalid fallback_step_s ({}): must be finite and > 0",
            config.fallback_step_s
        ));
    }

    let mut spectra = Vec::with_capacity(jcamp_specs.len());
    for (i, sp) in jcamp_specs.into_iter().enumerate() {
        if sp.y.len() < 2 {
            return Err(format!(
                "JCAMP block {i} has fewer than 2 points ({})",
                sp.y.len()
            ));
        }
        if let Some(pos) = sp.y.iter().position(|v| !v.is_finite()) {
            return Err(format!(
                "JCAMP block {i} has non-finite value at index {pos}"
            ));
        }
        if !sp.first_x.is_finite()
            || !sp.last_x.is_finite()
            || (sp.first_x - sp.last_x).abs() <= 1e-12
        {
            return Err(format!(
                "JCAMP block {i} has invalid x bounds ({}, {})",
                sp.first_x, sp.last_x
            ));
        }
        let obs_mhz = sp.mhz.unwrap_or(400.0);
        let mut y = sp.y;
        let (hi, lo) = if sp.first_x > sp.last_x {
            (sp.first_x, sp.last_x)
        } else {
            y.reverse();
            (sp.last_x, sp.first_x)
        };
        let axis = AxisPpm::from_bounds("1H", y.len(), hi, lo, obs_mhz);
        let exp = match sp.nucleus.as_deref() {
            Some(nuc) => Experiment1DKind::from_pulse_program("", nuc),
            None => Experiment1DKind::Proton1D,
        };
        spectra.push(Spectrum1D::new(sp.title, exp, axis, y, None));
    }

    let ref_axis = spectra[0].axis.clone();
    let mut points = Vec::with_capacity(spectra.len());
    for (i, spec) in spectra.into_iter().enumerate() {
        if i > 0 {
            validate_grid_match(&ref_axis, &spec.axis, i)?;
        }
        let (time_s, time_source) = if all_have_times {
            (parsed_times[i], TimeAxisSource::StackedFileHeader)
        } else {
            (
                i as f64 * config.fallback_step_s,
                TimeAxisSource::IndexFallback,
            )
        };
        points.push(TimePointSpectrum {
            index: i,
            time_s,
            time_source,
            temperature_k: None,
            receiver_gain: None,
            nc_proc: None,
            applied_shift_ppm: 0.0,
            normalization_scale: 1.0,
            spectrum: spec,
        });
    }

    points.sort_by(|a, b| a.time_s.total_cmp(&b.time_s).then(a.index.cmp(&b.index)));
    let mut series = ReactionSeries {
        label: label.into(),
        points,
        ref_target_ppm: config.ref_target_ppm,
        warnings: Vec::new(),
    };
    normalize_and_align_series(&mut series, config)?;
    Ok(series)
}

// ============================================================================
// Filesystem Ingest (non-wasm32)
// ============================================================================

/// Typed error category for [`ingest_directory_series_bounded`].
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirectoryIngestErrorKind {
    SymlinkRejected,
    SpecialFileRejected,
    FileTooLarge,
    FileCountExceeded,
    TotalSizeExceeded,
    DepthExceeded,
    Io,
    Parse,
}

/// Typed error returned by [`ingest_directory_series_bounded`] so callers never classify
/// failures by matching substrings of paths or error messages.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirectoryIngestError {
    pub kind: DirectoryIngestErrorKind,
    pub message: String,
}

#[cfg(not(target_arch = "wasm32"))]
impl DirectoryIngestError {
    fn new(kind: DirectoryIngestErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl std::fmt::Display for DirectoryIngestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl std::error::Error for DirectoryIngestError {}

/// Security and resource bounds for single-pass bounded directory ingest.
/// On Unix, regular files are opened with `O_NOFOLLOW` and verified against `(dev, ino)`
/// from `symlink_metadata`.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectoryIngestLimits {
    /// Maximum subdirectory nesting depth below the root directory.
    pub max_depth: usize,
    /// Maximum number of regular files read from the directory tree.
    pub max_files: usize,
    /// Maximum bytes allowed for any single regular file.
    pub max_file_bytes: u64,
    /// Maximum aggregate bytes read across all files in the directory tree.
    pub max_total_bytes: u64,
    /// When `true`, refuse any symlink encountered anywhere inside the directory tree.
    pub reject_symlinks: bool,
}

#[cfg(not(target_arch = "wasm32"))]
fn open_regular_file_nofollow(
    path: &Path,
    reject_symlinks: bool,
) -> Result<fs::File, DirectoryIngestError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // Platform `O_NOFOLLOW` constants (no external crate required).
        #[cfg(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "netbsd",
            target_os = "openbsd",
            target_os = "dragonfly"
        ))]
        const O_NOFOLLOW_FLAG: i32 = 0x0100;
        #[cfg(all(
            any(target_os = "linux", target_os = "android"),
            any(target_arch = "aarch64", target_arch = "arm")
        ))]
        const O_NOFOLLOW_FLAG: i32 = 0x8000;
        #[cfg(all(
            any(target_os = "linux", target_os = "android"),
            not(any(target_arch = "aarch64", target_arch = "arm"))
        ))]
        const O_NOFOLLOW_FLAG: i32 = 0x0002_0000;
        #[cfg(not(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "netbsd",
            target_os = "openbsd",
            target_os = "dragonfly",
            target_os = "linux",
            target_os = "android"
        )))]
        const O_NOFOLLOW_FLAG: i32 = 0;

        let mut opts = fs::OpenOptions::new();
        opts.read(true);
        if reject_symlinks && O_NOFOLLOW_FLAG != 0 {
            opts.custom_flags(O_NOFOLLOW_FLAG);
        }
        opts.open(path).map_err(|e| {
            // `ELOOP` (62 on BSD/macOS, 40 on Linux) indicates a symlink when `O_NOFOLLOW` is set.
            if reject_symlinks && matches!(e.raw_os_error(), Some(40) | Some(62)) {
                DirectoryIngestError::new(
                    DirectoryIngestErrorKind::SymlinkRejected,
                    format!("refusing to follow symlink {}", path.display()),
                )
            } else {
                DirectoryIngestError::new(
                    DirectoryIngestErrorKind::Io,
                    format!("failed to open {}: {e}", path.display()),
                )
            }
        })
    }
    #[cfg(not(unix))]
    {
        let _ = reject_symlinks;
        fs::File::open(path).map_err(|e| {
            DirectoryIngestError::new(
                DirectoryIngestErrorKind::Io,
                format!("failed to open {}: {e}", path.display()),
            )
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct BoundedReadBudget {
    limits: DirectoryIngestLimits,
    files_read: usize,
    bytes_read: u64,
}

#[cfg(not(target_arch = "wasm32"))]
impl BoundedReadBudget {
    fn new(limits: DirectoryIngestLimits) -> Self {
        Self {
            limits,
            files_read: 0,
            bytes_read: 0,
        }
    }

    fn inspect_entry(&self, path: &Path) -> Result<fs::Metadata, DirectoryIngestError> {
        let meta = fs::symlink_metadata(path).map_err(|e| {
            DirectoryIngestError::new(
                DirectoryIngestErrorKind::Io,
                format!("unable to inspect metadata for {}: {e}", path.display()),
            )
        })?;
        if self.limits.reject_symlinks && meta.file_type().is_symlink() {
            return Err(DirectoryIngestError::new(
                DirectoryIngestErrorKind::SymlinkRejected,
                format!(
                    "refusing to follow symlink {} inside reaction directory",
                    path.display()
                ),
            ));
        }
        if !meta.file_type().is_dir() && !meta.file_type().is_file() {
            return Err(DirectoryIngestError::new(
                DirectoryIngestErrorKind::SpecialFileRejected,
                format!(
                    "refusing to read non-regular entry {} inside reaction directory",
                    path.display()
                ),
            ));
        }
        Ok(meta)
    }

    fn read_file_bytes(&mut self, path: &Path) -> Result<Vec<u8>, DirectoryIngestError> {
        use std::io::Read;
        let pre = self.inspect_entry(path)?;
        if !pre.file_type().is_file() {
            return Err(DirectoryIngestError::new(
                DirectoryIngestErrorKind::SpecialFileRejected,
                format!("expected regular file: {}", path.display()),
            ));
        }
        let max_file = self.limits.max_file_bytes;
        if pre.len() > max_file {
            return Err(DirectoryIngestError::new(
                DirectoryIngestErrorKind::FileTooLarge,
                format!(
                    "file {} ({} bytes) exceeds maximum allowed size ({max_file} bytes)",
                    path.display(),
                    pre.len()
                ),
            ));
        }
        let file = open_regular_file_nofollow(path, self.limits.reject_symlinks)?;
        let fd_meta = file.metadata().map_err(|e| {
            DirectoryIngestError::new(
                DirectoryIngestErrorKind::Io,
                format!("failed to stat open handle for {}: {e}", path.display()),
            )
        })?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if self.limits.reject_symlinks
                && (fd_meta.dev() != pre.dev() || fd_meta.ino() != pre.ino())
            {
                return Err(DirectoryIngestError::new(
                    DirectoryIngestErrorKind::SymlinkRejected,
                    format!("file identity changed during open for {}", path.display()),
                ));
            }
        }
        if !fd_meta.file_type().is_file() {
            return Err(DirectoryIngestError::new(
                DirectoryIngestErrorKind::SpecialFileRejected,
                format!("open handle for {} is not a regular file", path.display()),
            ));
        }
        if fd_meta.len() > max_file {
            return Err(DirectoryIngestError::new(
                DirectoryIngestErrorKind::FileTooLarge,
                format!(
                    "file {} ({} bytes) exceeds maximum allowed size ({max_file} bytes)",
                    path.display(),
                    fd_meta.len()
                ),
            ));
        }
        self.files_read = self.files_read.saturating_add(1);
        if self.files_read > self.limits.max_files {
            return Err(DirectoryIngestError::new(
                DirectoryIngestErrorKind::FileCountExceeded,
                format!(
                    "reaction directory exceeds maximum allowed file count ({})",
                    self.limits.max_files
                ),
            ));
        }
        let remaining_total = self.limits.max_total_bytes.saturating_sub(self.bytes_read);
        let read_cap = max_file.min(remaining_total);
        let mut buf = Vec::with_capacity((fd_meta.len() as usize).min(64 * 1024));
        file.take(read_cap.saturating_add(1))
            .read_to_end(&mut buf)
            .map_err(|e| {
                DirectoryIngestError::new(
                    DirectoryIngestErrorKind::Io,
                    format!("failed to read {}: {e}", path.display()),
                )
            })?;
        let got = buf.len() as u64;
        if got > max_file {
            return Err(DirectoryIngestError::new(
                DirectoryIngestErrorKind::FileTooLarge,
                format!(
                    "file {} grew beyond maximum allowed size ({max_file} bytes)",
                    path.display()
                ),
            ));
        }
        self.bytes_read = self.bytes_read.saturating_add(got);
        if self.bytes_read > self.limits.max_total_bytes {
            return Err(DirectoryIngestError::new(
                DirectoryIngestErrorKind::TotalSizeExceeded,
                format!(
                    "reaction directory exceeds maximum allowed total size ({} bytes)",
                    self.limits.max_total_bytes
                ),
            ));
        }
        Ok(buf)
    }

    fn read_file_string(&mut self, path: &Path) -> Result<String, DirectoryIngestError> {
        let bytes = self.read_file_bytes(path)?;
        String::from_utf8(bytes).map_err(|e| {
            DirectoryIngestError::new(
                DirectoryIngestErrorKind::Parse,
                format!("file {} is not valid UTF-8 text: {e}", path.display()),
            )
        })
    }
}

/// Ingest a directory containing sequential Bruker 1D experiment folders (`1/`, `2/`, ...)
/// or stacked `.jdx`/`.csv`/`.tsv` files with single-pass bounded reads (`O_NOFOLLOW` +
/// `(dev, ino)` verification on Unix) and typed [`DirectoryIngestError`] reporting.
#[cfg(not(target_arch = "wasm32"))]
pub fn ingest_directory_series_bounded(
    dir: impl AsRef<Path>,
    config: &IngestConfig,
    limits: DirectoryIngestLimits,
) -> Result<ReactionSeries, DirectoryIngestError> {
    let dir = dir.as_ref();
    let root_meta = fs::symlink_metadata(dir).map_err(|e| {
        DirectoryIngestError::new(
            DirectoryIngestErrorKind::Io,
            format!(
                "unable to inspect reaction directory {}: {e}",
                dir.display()
            ),
        )
    })?;
    if limits.reject_symlinks && root_meta.file_type().is_symlink() {
        return Err(DirectoryIngestError::new(
            DirectoryIngestErrorKind::SymlinkRejected,
            format!(
                "refusing to follow symlink reaction directory {}",
                dir.display()
            ),
        ));
    }
    if !root_meta.file_type().is_dir() {
        return Err(DirectoryIngestError::new(
            DirectoryIngestErrorKind::Io,
            format!(
                "reaction directory does not exist or is not a directory: {}",
                dir.display()
            ),
        ));
    }
    let label = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("reaction_series")
        .to_string();

    let mut budget = BoundedReadBudget::new(limits);
    let entries = fs::read_dir(dir).map_err(|e| {
        DirectoryIngestError::new(
            DirectoryIngestErrorKind::Io,
            format!("failed to read directory {}: {e}", dir.display()),
        )
    })?;
    let mut numbered_dirs: Vec<(u64, PathBuf)> = Vec::new();
    let mut data_files: Vec<PathBuf> = Vec::new();

    for entry in entries {
        let entry = entry.map_err(|e| {
            DirectoryIngestError::new(
                DirectoryIngestErrorKind::Io,
                format!("failed to read directory entry in {}: {e}", dir.display()),
            )
        })?;
        let path = entry.path();
        let meta = budget.inspect_entry(&path)?;
        if meta.file_type().is_dir() {
            if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                if let Ok(num) = name.parse::<u64>() {
                    if limits.max_depth == 0 {
                        return Err(DirectoryIngestError::new(
                            DirectoryIngestErrorKind::DepthExceeded,
                            format!(
                                "reaction directory {} exceeds maximum nesting depth ({})",
                                path.display(),
                                limits.max_depth
                            ),
                        ));
                    }
                    numbered_dirs.push((num, path));
                }
            }
        } else if meta.file_type().is_file() {
            if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
                let ext_l = ext.to_ascii_lowercase();
                if matches!(ext_l.as_str(), "csv" | "tsv" | "jdx" | "dx") {
                    data_files.push(path);
                }
            }
        }
    }

    if !numbered_dirs.is_empty() {
        numbered_dirs.sort_by_key(|(num, _)| *num);
        let root_vdlist = dir.join("vdlist");
        let vd_times = match fs::symlink_metadata(&root_vdlist) {
            Ok(m) => {
                if limits.reject_symlinks && m.file_type().is_symlink() {
                    return Err(DirectoryIngestError::new(
                        DirectoryIngestErrorKind::SymlinkRejected,
                        format!(
                            "refusing to follow symlink {} inside reaction directory",
                            root_vdlist.display()
                        ),
                    ));
                }
                if m.file_type().is_file() {
                    let txt = budget.read_file_string(&root_vdlist)?;
                    Some(parse_bruker_vdlist_str(&txt).map_err(|e| {
                        DirectoryIngestError::new(DirectoryIngestErrorKind::Parse, e)
                    })?)
                } else {
                    None
                }
            }
            Err(_) => None,
        };

        let mut loaded: Vec<(Spectrum1D, BrukerAcqusMeta)> =
            Vec::with_capacity(numbered_dirs.len());
        let mut warnings = Vec::new();
        for (exp_no, exp_dir) in numbered_dirs {
            let pdata_candidates = [
                (exp_dir.clone(), 1usize),
                (exp_dir.join("pdata").join("1"), 3usize),
            ];
            let mut found_spec: Option<(Spectrum1D, Option<String>)> = None;
            let acqus_txt = ["acqus", "acqu"]
                .iter()
                .map(|name| exp_dir.join(name))
                .find_map(|p| {
                    let m = fs::symlink_metadata(&p).ok()?;
                    if limits.reject_symlinks && m.file_type().is_symlink() {
                        return Some(Err(DirectoryIngestError::new(
                            DirectoryIngestErrorKind::SymlinkRejected,
                            format!(
                                "refusing to follow symlink {} inside reaction directory",
                                p.display()
                            ),
                        )));
                    }
                    m.file_type().is_file().then_some(Ok(p))
                })
                .transpose()?
                .map(|p| budget.read_file_string(&p))
                .transpose()?
                .unwrap_or_default();

            for (pdir, rel_depth) in pdata_candidates {
                if rel_depth > limits.max_depth {
                    continue;
                }
                let procs_path = pdir.join("procs");
                let r1_path = pdir.join("1r");
                let procs_meta = match fs::symlink_metadata(&procs_path) {
                    Ok(m) => {
                        if limits.reject_symlinks && m.file_type().is_symlink() {
                            return Err(DirectoryIngestError::new(
                                DirectoryIngestErrorKind::SymlinkRejected,
                                format!(
                                    "refusing to follow symlink {} inside reaction directory",
                                    procs_path.display()
                                ),
                            ));
                        }
                        m.file_type().is_file()
                    }
                    Err(_) => false,
                };
                let r1_meta = match fs::symlink_metadata(&r1_path) {
                    Ok(m) => {
                        if limits.reject_symlinks && m.file_type().is_symlink() {
                            return Err(DirectoryIngestError::new(
                                DirectoryIngestErrorKind::SymlinkRejected,
                                format!(
                                    "refusing to follow symlink {} inside reaction directory",
                                    r1_path.display()
                                ),
                            ));
                        }
                        m.file_type().is_file()
                    }
                    Err(_) => false,
                };
                if !procs_meta || !r1_meta {
                    continue;
                }
                let procs_txt = budget.read_file_string(&procs_path)?;
                let bytes_1r = budget.read_file_bytes(&r1_path)?;
                let i1_path = pdir.join("1i");
                let bytes_1i = match fs::symlink_metadata(&i1_path) {
                    Ok(m) => {
                        if limits.reject_symlinks && m.file_type().is_symlink() {
                            return Err(DirectoryIngestError::new(
                                DirectoryIngestErrorKind::SymlinkRejected,
                                format!(
                                    "refusing to follow symlink {} inside reaction directory",
                                    i1_path.display()
                                ),
                            ));
                        }
                        if m.file_type().is_file() {
                            Some(budget.read_file_bytes(&i1_path)?)
                        } else {
                            None
                        }
                    }
                    Err(_) => None,
                };
                let spec_name = exp_dir
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("bruker_1d");
                let spec = crate::nmr1d::decode_bruker_pdata_1d_bytes(
                    spec_name,
                    &procs_txt,
                    &bytes_1r,
                    bytes_1i.as_deref(),
                    (!acqus_txt.is_empty()).then_some(acqus_txt.as_str()),
                    None,
                )
                .map_err(|e| DirectoryIngestError::new(DirectoryIngestErrorKind::Parse, e))?;
                found_spec = Some((spec, Some(procs_txt)));
                break;
            }
            let Some((spec, procs_txt)) = found_spec else {
                warnings.push(format!(
                    "skipped experiment directory {exp_no}: no Bruker pdata 1r found"
                ));
                continue;
            };
            let meta = parse_bruker_acqus_time_and_gain(&acqus_txt, procs_txt.as_deref());
            loaded.push((spec, meta));
        }
        if loaded.is_empty() {
            return Err(DirectoryIngestError::new(
                DirectoryIngestErrorKind::Parse,
                format!(
                    "no readable Bruker 1D pdata directories found under {}",
                    dir.display()
                ),
            ));
        }

        let all_have_epoch = loaded.iter().all(|(_, m)| m.epoch_s.is_some());
        let has_date_start = loaded
            .iter()
            .any(|(_, m)| m.epoch_s.is_some() && m.used_date_start == Some(true));
        let has_date_only = loaded
            .iter()
            .any(|(_, m)| m.epoch_s.is_some() && m.used_date_start == Some(false));
        if all_have_epoch && has_date_start && has_date_only {
            warnings.push(
                "Mixed DATE_START and DATE-only Bruker acqus timestamps detected; relative timing may be shifted by acquisition duration".to_string(),
            );
        }
        let effective_epoch = |m: &BrukerAcqusMeta| -> Option<f64> {
            let e = m.epoch_s?;
            if m.used_date_start == Some(true) {
                if let Some(dur) = m.acquisition_duration_s {
                    if dur.is_finite() && dur > 0.0 {
                        return Some(e + 0.5 * dur);
                    }
                }
            }
            Some(e)
        };
        let min_epoch = if all_have_epoch {
            loaded
                .iter()
                .filter_map(|(_, m)| effective_epoch(m))
                .fold(f64::INFINITY, f64::min)
        } else {
            0.0
        };
        let use_vdlist =
            !all_have_epoch && vd_times.as_ref().is_some_and(|v| v.len() >= loaded.len());

        let mut points = Vec::with_capacity(loaded.len());
        let ref_axis = loaded[0].0.axis.clone();
        for (i, (spec, meta)) in loaded.into_iter().enumerate() {
            validate_axis_and_data(&spec, i)
                .map_err(|e| DirectoryIngestError::new(DirectoryIngestErrorKind::Parse, e))?;
            if i > 0 {
                validate_grid_match(&ref_axis, &spec.axis, i)
                    .map_err(|e| DirectoryIngestError::new(DirectoryIngestErrorKind::Parse, e))?;
            }
            let (time_s, time_source) = if all_have_epoch {
                let epoch = effective_epoch(&meta).unwrap_or(min_epoch);
                (
                    (epoch - min_epoch).max(0.0),
                    TimeAxisSource::BrukerAcqusDate,
                )
            } else if use_vdlist {
                let t = vd_times
                    .as_ref()
                    .and_then(|v| v.get(i).copied())
                    .unwrap_or(0.0);
                (t, TimeAxisSource::BrukerVdlist)
            } else {
                (
                    i as f64 * config.fallback_step_s,
                    TimeAxisSource::IndexFallback,
                )
            };
            points.push(TimePointSpectrum {
                index: i,
                time_s,
                time_source,
                temperature_k: meta.temperature_k.or(spec.temperature_k),
                receiver_gain: meta.receiver_gain,
                nc_proc: None,
                applied_shift_ppm: 0.0,
                normalization_scale: 1.0,
                spectrum: spec,
            });
        }

        points.sort_by(|a, b| a.time_s.total_cmp(&b.time_s).then(a.index.cmp(&b.index)));
        let mut series = ReactionSeries {
            label,
            points,
            ref_target_ppm: config.ref_target_ppm,
            warnings,
        };
        normalize_and_align_series(&mut series, config)
            .map_err(|e| DirectoryIngestError::new(DirectoryIngestErrorKind::Parse, e))?;
        return Ok(series);
    }

    data_files.sort();
    if let Some(first) = data_files.first() {
        let ext = first
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let text = budget.read_file_string(first)?;
        if ext == "csv" || ext == "tsv" {
            return ingest_stacked_csv_str(label, &text, 400.0, config)
                .map_err(|e| DirectoryIngestError::new(DirectoryIngestErrorKind::Parse, e));
        }
        if data_files.len() == 1 {
            return ingest_stacked_jcamp_str(label, &text, config)
                .map_err(|e| DirectoryIngestError::new(DirectoryIngestErrorKind::Parse, e));
        }
        let mut combined = text;
        if !combined.ends_with('\n') {
            combined.push('\n');
        }
        for p in &data_files[1..] {
            let chunk = budget.read_file_string(p)?;
            combined.push_str(&chunk);
            if !combined.ends_with('\n') {
                combined.push('\n');
            }
        }
        return ingest_stacked_jcamp_str(label, &combined, config)
            .map_err(|e| DirectoryIngestError::new(DirectoryIngestErrorKind::Parse, e));
    }

    Err(DirectoryIngestError::new(
        DirectoryIngestErrorKind::Parse,
        format!(
            "no numbered Bruker 1D folders or .csv/.tsv/.jdx files found in {}",
            dir.display()
        ),
    ))
}

/// Ingest a directory containing sequential Bruker 1D experiment folders (`1/`, `2/`, ...)
/// or stacked `.jdx`/`.csv`/`.tsv` files.
#[cfg(not(target_arch = "wasm32"))]
pub fn ingest_directory_series(
    dir: impl AsRef<Path>,
    config: &IngestConfig,
) -> Result<ReactionSeries, String> {
    let dir = dir.as_ref();
    if !dir.is_dir() {
        return Err(format!(
            "reaction directory does not exist or is not a directory: {}",
            dir.display()
        ));
    }
    let label = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("reaction_series")
        .to_string();

    let entries = fs::read_dir(dir)
        .map_err(|e| format!("failed to read directory {}: {e}", dir.display()))?;
    let mut numbered_dirs: Vec<(u64, PathBuf)> = Vec::new();
    let mut data_files: Vec<PathBuf> = Vec::new();

    for entry in entries {
        let entry = entry
            .map_err(|e| format!("failed to read directory entry in {}: {e}", dir.display()))?;
        let path = entry.path();
        if path.is_dir() {
            if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                if let Ok(num) = name.parse::<u64>() {
                    numbered_dirs.push((num, path));
                }
            }
        } else if path.is_file() {
            if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
                let ext_l = ext.to_ascii_lowercase();
                if matches!(ext_l.as_str(), "csv" | "tsv" | "jdx" | "dx") {
                    data_files.push(path);
                }
            }
        }
    }

    if !numbered_dirs.is_empty() {
        numbered_dirs.sort_by_key(|(num, _)| *num);
        let root_vdlist = dir.join("vdlist");
        let vd_times = if root_vdlist.is_file() {
            let txt = fs::read_to_string(&root_vdlist)
                .map_err(|e| format!("failed to read {}: {e}", root_vdlist.display()))?;
            Some(parse_bruker_vdlist_str(&txt)?)
        } else {
            None
        };

        let mut loaded: Vec<(Spectrum1D, BrukerAcqusMeta)> =
            Vec::with_capacity(numbered_dirs.len());
        let mut warnings = Vec::new();
        for (exp_no, exp_dir) in numbered_dirs {
            let Some(spec) = crate::nmr1d::load_bruker_pdata_1d_dir(&exp_dir, None)? else {
                warnings.push(format!(
                    "skipped experiment directory {exp_no}: no Bruker pdata 1r found"
                ));
                continue;
            };
            let acqus_txt = ["acqus", "acqu"]
                .iter()
                .map(|name| exp_dir.join(name))
                .find(|p| p.is_file())
                .and_then(|p| fs::read_to_string(p).ok())
                .unwrap_or_default();
            let procs_txt = [
                exp_dir.join("pdata").join("1").join("procs"),
                exp_dir.join("procs"),
            ]
            .into_iter()
            .find(|p| p.is_file())
            .and_then(|p| fs::read_to_string(p).ok());
            let meta = parse_bruker_acqus_time_and_gain(&acqus_txt, procs_txt.as_deref());
            loaded.push((spec, meta));
        }
        if loaded.is_empty() {
            return Err(format!(
                "no readable Bruker 1D pdata directories found under {}",
                dir.display()
            ));
        }

        let all_have_epoch = loaded.iter().all(|(_, m)| m.epoch_s.is_some());
        let has_date_start = loaded
            .iter()
            .any(|(_, m)| m.epoch_s.is_some() && m.used_date_start == Some(true));
        let has_date_only = loaded
            .iter()
            .any(|(_, m)| m.epoch_s.is_some() && m.used_date_start == Some(false));
        if all_have_epoch && has_date_start && has_date_only {
            warnings.push(
                "Mixed DATE_START and DATE-only Bruker acqus timestamps detected; relative timing may be shifted by acquisition duration".to_string(),
            );
        }
        let effective_epoch = |m: &BrukerAcqusMeta| -> Option<f64> {
            let e = m.epoch_s?;
            if m.used_date_start == Some(true) {
                if let Some(dur) = m.acquisition_duration_s {
                    if dur.is_finite() && dur > 0.0 {
                        return Some(e + 0.5 * dur);
                    }
                }
            }
            Some(e)
        };
        let min_epoch = if all_have_epoch {
            loaded
                .iter()
                .filter_map(|(_, m)| effective_epoch(m))
                .fold(f64::INFINITY, f64::min)
        } else {
            0.0
        };
        let use_vdlist =
            !all_have_epoch && vd_times.as_ref().is_some_and(|v| v.len() >= loaded.len());

        let mut points = Vec::with_capacity(loaded.len());
        let ref_axis = loaded[0].0.axis.clone();
        for (i, (spec, meta)) in loaded.into_iter().enumerate() {
            validate_axis_and_data(&spec, i)?;
            if i > 0 {
                validate_grid_match(&ref_axis, &spec.axis, i)?;
            }
            let (time_s, time_source) = if all_have_epoch {
                let epoch = effective_epoch(&meta).unwrap_or(min_epoch);
                (
                    (epoch - min_epoch).max(0.0),
                    TimeAxisSource::BrukerAcqusDate,
                )
            } else if use_vdlist {
                let t = vd_times
                    .as_ref()
                    .and_then(|v| v.get(i).copied())
                    .unwrap_or(0.0);
                (t, TimeAxisSource::BrukerVdlist)
            } else {
                (
                    i as f64 * config.fallback_step_s,
                    TimeAxisSource::IndexFallback,
                )
            };
            // Note: `load_bruker_pdata_1d_dir` already applies `2^NC_proc` during decode;
            // store `nc_proc: None` here so `normalize_and_align_series` does not double-scale.
            points.push(TimePointSpectrum {
                index: i,
                time_s,
                time_source,
                temperature_k: meta.temperature_k.or(spec.temperature_k),
                receiver_gain: meta.receiver_gain,
                nc_proc: None,
                applied_shift_ppm: 0.0,
                normalization_scale: 1.0,
                spectrum: spec,
            });
        }

        points.sort_by(|a, b| a.time_s.total_cmp(&b.time_s).then(a.index.cmp(&b.index)));
        let mut series = ReactionSeries {
            label,
            points,
            ref_target_ppm: config.ref_target_ppm,
            warnings,
        };
        normalize_and_align_series(&mut series, config)?;
        return Ok(series);
    }

    data_files.sort();
    if let Some(first) = data_files.first() {
        let ext = first
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let text = fs::read_to_string(first)
            .map_err(|e| format!("failed to read {}: {e}", first.display()))?;
        if ext == "csv" || ext == "tsv" {
            return ingest_stacked_csv_str(label, &text, 400.0, config);
        }
        if data_files.len() == 1 {
            return ingest_stacked_jcamp_str(label, &text, config);
        }
        let mut combined = String::new();
        for p in &data_files {
            let chunk = fs::read_to_string(p)
                .map_err(|e| format!("failed to read {}: {e}", p.display()))?;
            combined.push_str(&chunk);
            if !combined.ends_with('\n') {
                combined.push('\n');
            }
        }
        return ingest_stacked_jcamp_str(label, &combined, config);
    }

    Err(format!(
        "no numbered Bruker 1D folders or .csv/.tsv/.jdx files found in {}",
        dir.display()
    ))
}

/// Ingest a Bruker pseudo-2D reaction monitoring directory (`ser`/`acqus`/`vdlist` or processed `2rr`).
#[cfg(not(target_arch = "wasm32"))]
pub fn ingest_bruker_pseudo2d_dir(
    dir: impl AsRef<Path>,
    config: &IngestConfig,
) -> Result<ReactionSeries, String> {
    let dir = dir.as_ref();
    if !dir.is_dir() {
        return Err(format!(
            "Bruker pseudo-2D directory does not exist: {}",
            dir.display()
        ));
    }
    let acqus_path = ["acqus", "acqu"]
        .iter()
        .map(|name| dir.join(name))
        .find(|p| p.is_file())
        .ok_or_else(|| format!("missing Bruker acqus/acqu in {}", dir.display()))?;
    let acqus_txt = fs::read_to_string(&acqus_path)
        .map_err(|e| format!("failed to read {}: {e}", acqus_path.display()))?;

    let vdlist_path = dir.join("vdlist");
    let vd_times = if vdlist_path.is_file() {
        let txt = fs::read_to_string(&vdlist_path)
            .map_err(|e| format!("failed to read {}: {e}", vdlist_path.display()))?;
        Some(parse_bruker_vdlist_str(&txt)?)
    } else {
        None
    };

    let pdata_candidates = [dir.join("pdata").join("1"), dir.to_path_buf()];
    let pdata_2rr = pdata_candidates.iter().find(|p| {
        p.join("2rr").is_file() && p.join("procs").is_file() && p.join("proc2s").is_file()
    });

    let label = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("bruker_pseudo2d")
        .to_string();

    if let Some(pdir) = pdata_2rr {
        let procs_txt = fs::read_to_string(pdir.join("procs")).ok();
        let meta = parse_bruker_acqus_time_and_gain(&acqus_txt, procs_txt.as_deref());
        let loaded = crate::spectrum::read_bruker_pdata_2d_with_meta(pdir)?;
        let spec2d = loaded.spectrum;
        let nx = spec2d.nx();
        let ny = spec2d.ny();
        if nx < 2 || ny == 0 {
            return Err(format!(
                "Bruker pseudo-2D 2rr has invalid dimensions {nx} x {ny}"
            ));
        }

        let mut points = Vec::with_capacity(ny);
        let mut warnings = loaded.warnings;
        if let Some(ref vd) = vd_times {
            if vd.len() < ny {
                warnings.push(format!(
                    "vdlist has {} entries but 2rr has {ny} rows; falling back to uniform step for extra rows",
                    vd.len()
                ));
            }
        }
        for row in 0..ny {
            let start = row * nx;
            let real: Vec<f64> = spec2d.data[start..start + nx]
                .iter()
                .map(|&v| v as f64)
                .collect();
            let (time_s, time_source) =
                if let Some(t) = vd_times.as_ref().and_then(|v| v.get(row).copied()) {
                    (t, TimeAxisSource::BrukerVdlist)
                } else {
                    (
                        row as f64 * config.fallback_step_s,
                        TimeAxisSource::IndexFallback,
                    )
                };
            let mut spec = Spectrum1D::new(
                format!("{label}_row_{row}"),
                Experiment1DKind::Proton1D,
                spec2d.axis_x.clone(),
                real,
                None,
            );
            spec.temperature_k = meta.temperature_k;
            // `read_bruker_pdata_2d_with_meta` already scales by `2^NC_proc`.
            points.push(TimePointSpectrum {
                index: row,
                time_s,
                time_source,
                temperature_k: meta.temperature_k,
                receiver_gain: meta.receiver_gain,
                nc_proc: None,
                applied_shift_ppm: 0.0,
                normalization_scale: 1.0,
                spectrum: spec,
            });
        }

        points.sort_by(|a, b| a.time_s.total_cmp(&b.time_s).then(a.index.cmp(&b.index)));
        let mut series = ReactionSeries {
            label,
            points,
            ref_target_ppm: config.ref_target_ppm,
            warnings,
        };
        normalize_and_align_series(&mut series, config)?;
        return Ok(series);
    }

    let ser_path = dir.join("ser");
    if ser_path.is_file() {
        return ingest_bruker_raw_ser(
            &label,
            &ser_path,
            &acqus_txt,
            dir,
            vd_times.as_deref(),
            config,
        );
    }

    Err(format!(
        "Bruker pseudo-2D directory {} contains neither processed 2rr (with procs/proc2s) nor raw ser",
        dir.display()
    ))
}

#[cfg(not(target_arch = "wasm32"))]
fn ingest_bruker_raw_ser(
    label: &str,
    ser_path: &Path,
    acqus_txt: &str,
    dir: &Path,
    vd_times: Option<&[f64]>,
    config: &IngestConfig,
) -> Result<ReactionSeries, String> {
    let amap = parse_bruker_jcamp_scalars(acqus_txt);
    let acqu2s_txt = ["acqu2s", "acqu2"]
        .iter()
        .map(|name| dir.join(name))
        .find(|p| p.is_file())
        .and_then(|p| fs::read_to_string(p).ok())
        .unwrap_or_default();
    let a2map = parse_bruker_jcamp_scalars(&acqu2s_txt);
    let meta = parse_bruker_acqus_time_and_gain(acqus_txt, None);

    let td = amap
        .get("TD")
        .and_then(|s| s.parse::<usize>().ok())
        .ok_or_else(|| "missing ##$TD in Bruker acqus".to_string())?;
    if td < 4 || td % 2 != 0 {
        return Err(format!("invalid Bruker acqus TD={td} (must be even >= 4)"));
    }
    let td2 = a2map
        .get("TD")
        .and_then(|s| s.parse::<usize>().ok())
        .or_else(|| vd_times.map(|v| v.len()))
        .ok_or_else(|| "missing ##$TD in Bruker acqu2s and no vdlist available".to_string())?;
    if td2 == 0 {
        return Err("Bruker pseudo-2D row count TD2 is zero".to_string());
    }
    let sfo1 = amap
        .get("SFO1")
        .or_else(|| amap.get("BF1"))
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or_else(|| "missing or invalid ##$SFO1/##$BF1 in Bruker acqus".to_string())?;
    let sw_h = amap
        .get("SW_H")
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or_else(|| "missing or invalid ##$SW_h in Bruker acqus".to_string())?;
    let o1p = amap
        .get("O1P")
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .or_else(|| {
            amap.get("O1")
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|v| v.is_finite())
                .map(|o1| o1 / sfo1)
        })
        .unwrap_or(4.7);
    let big_endian = amap.get("BYTORDA").map(String::as_str) == Some("1");
    let dtypa = amap
        .get("DTYPA")
        .and_then(|s| s.parse::<u8>().ok())
        .unwrap_or(0);
    let word_bytes = match dtypa {
        0 => 4usize,
        2 => 8usize,
        other => return Err(format!("unsupported Bruker acqus DTYPA={other}")),
    };

    let n_complex = td / 2;
    let row_bytes = td
        .checked_mul(word_bytes)
        .ok_or_else(|| "Bruker ser row size overflow".to_string())?;
    let total_bytes = row_bytes
        .checked_mul(td2)
        .ok_or_else(|| "Bruker ser total size overflow".to_string())?;
    let raw =
        fs::read(ser_path).map_err(|e| format!("failed to read {}: {e}", ser_path.display()))?;
    if raw.len() < total_bytes {
        return Err(format!(
            "Bruker ser truncated: expected at least {total_bytes} bytes for {td2}x{td}, got {}",
            raw.len()
        ));
    }

    let sw_ppm = sw_h / sfo1;
    let high_ppm = o1p + 0.5 * sw_ppm;
    let low_ppm = o1p - 0.5 * sw_ppm;
    let axis = AxisPpm::from_bounds("1H", n_complex, high_ppm, low_ppm, sfo1);
    let mut points = Vec::with_capacity(td2);
    for row in 0..td2 {
        let base = row * row_bytes;
        let mut buf = Vec::with_capacity(n_complex);
        for k in 0..n_complex {
            let re_off = base + (2 * k) * word_bytes;
            let im_off = re_off + word_bytes;
            let (re, im) = if dtypa == 0 {
                let re_b: [u8; 4] = raw[re_off..re_off + 4]
                    .try_into()
                    .map_err(|_| "truncated ser int32 real word".to_string())?;
                let im_b: [u8; 4] = raw[im_off..im_off + 4]
                    .try_into()
                    .map_err(|_| "truncated ser int32 imag word".to_string())?;
                let rv = if big_endian {
                    i32::from_be_bytes(re_b)
                } else {
                    i32::from_le_bytes(re_b)
                };
                let iv = if big_endian {
                    i32::from_be_bytes(im_b)
                } else {
                    i32::from_le_bytes(im_b)
                };
                (rv as f64, iv as f64)
            } else {
                let re_b: [u8; 8] = raw[re_off..re_off + 8]
                    .try_into()
                    .map_err(|_| "truncated ser f64 real word".to_string())?;
                let im_b: [u8; 8] = raw[im_off..im_off + 8]
                    .try_into()
                    .map_err(|_| "truncated ser f64 imag word".to_string())?;
                let rv = if big_endian {
                    f64::from_be_bytes(re_b)
                } else {
                    f64::from_le_bytes(re_b)
                };
                let iv = if big_endian {
                    f64::from_be_bytes(im_b)
                } else {
                    f64::from_le_bytes(im_b)
                };
                (rv, iv)
            };
            buf.push([re, im]);
        }
        crate::ops::fft_arbitrary_in_place(&mut buf, false);
        // Shift zero-frequency to the center and map descending ppm.
        let half = n_complex / 2;
        let mut real = Vec::with_capacity(n_complex);
        for k in 0..n_complex {
            real.push(buf[(k + half) % n_complex][0]);
        }
        let (time_s, time_source) = if let Some(t) = vd_times.and_then(|v| v.get(row).copied()) {
            (t, TimeAxisSource::BrukerVdlist)
        } else {
            (
                row as f64 * config.fallback_step_s,
                TimeAxisSource::IndexFallback,
            )
        };
        let mut spec = Spectrum1D::new(
            format!("{label}_ser_{row}"),
            Experiment1DKind::Proton1D,
            axis.clone(),
            real,
            None,
        );
        spec.temperature_k = meta.temperature_k;
        points.push(TimePointSpectrum {
            index: row,
            time_s,
            time_source,
            temperature_k: meta.temperature_k,
            receiver_gain: meta.receiver_gain,
            nc_proc: None,
            applied_shift_ppm: 0.0,
            normalization_scale: 1.0,
            spectrum: spec,
        });
    }

    points.sort_by(|a, b| a.time_s.total_cmp(&b.time_s).then(a.index.cmp(&b.index)));
    let mut series = ReactionSeries {
        label: label.to_string(),
        points,
        ref_target_ppm: config.ref_target_ppm,
        warnings: vec![
            "raw Bruker ser FFT applied without digital-filter group-delay correction".to_string(),
        ],
    };
    normalize_and_align_series(&mut series, config)?;
    Ok(series)
}
