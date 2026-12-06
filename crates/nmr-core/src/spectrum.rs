//! Processed 2D and 3D NMR spectrum representation and Bruker `pdata`, NMRPipe, and UCSF Sparky I/O.
//!
//! Provenance: Original clean-room implementation of `docs/specs/01-data-io.md` from public
//! format specifications:
//! - NMRPipe 512-float header specification (Delaglio et al., *J. Biomol. NMR* 6, 277-293, 1995).
//! - Bruker TopSpin JCAMP-DX `procs`/`proc2s`/`proc3s` and submatrix `2rr`/`3rrr` binary layout.
//! - UCSF Sparky v2 `.ucsf` binary format specification (Goddard & Kneller, *SPARKY 3 Manual —
//!   UCSF NMR Data Format*, University of California, San Francisco: 180-byte global header,
//!   128-byte big-endian axis headers, and zero-padded big-endian IEEE 754 `f32` data tiles).

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

/// Absolute point cap for any single loaded spectrum on 64-bit native targets (`2^30` `f32`
/// points = 4 GiB of `f32`). Header-declared dimensions beyond this are rejected before any
/// allocation (`v0150:P0-2`, `20.W1:P2-6`).
pub const MAX_SPECTRUM_POINTS_NATIVE: u64 = 1 << 30;
/// Absolute point cap on `wasm32` (`2^26` `f32` points = 256 MiB), where `usize` is 32 bits and the
/// linear memory never shrinks.
pub const MAX_SPECTRUM_POINTS_WASM: u64 = 1 << 26;
/// Point cap in force for the current target pointer width.
#[cfg(target_pointer_width = "32")]
pub const MAX_SPECTRUM_POINTS: u64 = MAX_SPECTRUM_POINTS_WASM;
/// Point cap in force for the current target pointer width.
#[cfg(not(target_pointer_width = "32"))]
pub const MAX_SPECTRUM_POINTS: u64 = MAX_SPECTRUM_POINTS_NATIVE;

/// Overflow-checked product of header-declared dimensions in `u64` (never wraps).
fn checked_product_u64(what: &str, dims: &[usize]) -> Result<u64, String> {
    let mut acc: u64 = 1;
    for &d in dims {
        acc = acc
            .checked_mul(d as u64)
            .ok_or_else(|| format!("{what}: header dimension product {dims:?} overflows u64"))?;
    }
    Ok(acc)
}

/// Overflow-checked, capped point count `prod(dims)` (`1 ..= MAX_SPECTRUM_POINTS`) as `usize`.
fn checked_points(what: &str, dims: &[usize]) -> Result<usize, String> {
    let n = checked_product_u64(what, dims)?;
    if n == 0 {
        return Err(format!("{what}: zero-sized spectrum {dims:?}"));
    }
    if n > MAX_SPECTRUM_POINTS {
        return Err(format!(
            "{what}: {dims:?} = {n} points exceeds the {MAX_SPECTRUM_POINTS}-point loader cap"
        ));
    }
    usize::try_from(n).map_err(|_| format!("{what}: {n} points exceed addressable memory"))
}

/// Zero-padded extent `ceil(n / t) * t` of a tiled axis in `u64` (checked, never wraps).
fn padded_extent(n: usize, t: usize) -> Option<u64> {
    let (n, t) = (n as u64, t.max(1) as u64);
    n.div_ceil(t).checked_mul(t)
}

/// Verify `header_bytes + points * elem_bytes <= have_bytes` using checked `u64` arithmetic,
/// strictly BEFORE any payload-sized allocation.
fn require_payload_bytes(
    what: &str,
    header_bytes: u64,
    points: u64,
    elem_bytes: u64,
    have_bytes: u64,
) -> Result<(), String> {
    let need = points
        .checked_mul(elem_bytes)
        .and_then(|b| b.checked_add(header_bytes))
        .ok_or_else(|| format!("{what}: expected payload size overflows u64"))?;
    if need > have_bytes {
        return Err(format!(
            "{what} truncated: header declares {need} bytes but only {have_bytes} are present"
        ));
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct AxisPpm {
    pub label: String,
    pub size: usize,
    /// Chemical shift (ppm) at index `0` (high-ppm edge).
    pub first_ppm: f64,
    /// Signed step per point in ppm (typically negative: `-sw_ppm / size`).
    pub step_ppm: f64,
    /// Spectrometer observation frequency in MHz.
    pub obs_mhz: f64,
}

impl AxisPpm {
    /// Construct a standard descending NMR axis spanning `[low_ppm, high_ppm]` across `size` points.
    pub fn from_bounds(
        label: impl Into<String>,
        size: usize,
        high_ppm: f64,
        low_ppm: f64,
        obs_mhz: f64,
    ) -> Self {
        let step_ppm = if size > 1 {
            (low_ppm - high_ppm) / ((size - 1) as f64)
        } else {
            -0.01
        };
        Self {
            label: label.into(),
            size,
            first_ppm: high_ppm,
            step_ppm,
            obs_mhz,
        }
    }

    #[inline]
    pub fn sw_ppm(&self) -> f64 {
        (self.step_ppm.abs()) * (self.size as f64)
    }

    #[inline]
    pub fn last_ppm(&self) -> f64 {
        self.index_to_ppm((self.size.saturating_sub(1)) as f64)
    }

    #[inline]
    pub fn max_ppm(&self) -> f64 {
        self.first_ppm.max(self.last_ppm())
    }

    #[inline]
    pub fn min_ppm(&self) -> f64 {
        self.first_ppm.min(self.last_ppm())
    }

    #[inline]
    pub fn index_to_ppm(&self, idx: f64) -> f64 {
        self.first_ppm + idx * self.step_ppm
    }

    #[inline]
    pub fn ppm_to_index(&self, ppm: f64) -> f64 {
        (ppm - self.first_ppm) / self.step_ppm
    }
}

/// 2D processed spectrum stored row-major `[y_indirect * nx + x_direct]`.
/// Typically `axis_x` is `1H` (direct) and `axis_y` is `15N` or `13C` (indirect).
#[derive(Clone, Debug)]
pub struct Spectrum2D {
    pub name: String,
    pub axis_x: AxisPpm,
    pub axis_y: AxisPpm,
    pub data: Vec<f32>,
}

impl Spectrum2D {
    #[inline]
    pub fn nx(&self) -> usize {
        self.axis_x.size
    }

    #[inline]
    pub fn ny(&self) -> usize {
        self.axis_y.size
    }

    #[inline]
    pub fn get(&self, ix: usize, iy: usize) -> f32 {
        self.data[iy * self.axis_x.size + ix]
    }

    pub fn max_abs(&self) -> f32 {
        self.data.iter().fold(0.0_f32, |m, &v| m.max(v.abs()))
    }
}

/// 3D processed spectrum stored `[iz * (ny * nx) + iy * nx + ix]`.
/// Typically `axis_x` is `1H`, `axis_y` is `15N`, and `axis_z` is `13C` (or `axis_y`/`axis_z` swapped).
#[derive(Clone, Debug)]
pub struct Spectrum3D {
    pub name: String,
    pub exp: String,
    pub axis_x: AxisPpm,
    pub axis_y: AxisPpm,
    pub axis_z: AxisPpm,
    pub data: Vec<f32>,
}

impl Spectrum3D {
    #[inline]
    pub fn nx(&self) -> usize {
        self.axis_x.size
    }

    #[inline]
    pub fn ny(&self) -> usize {
        self.axis_y.size
    }

    #[inline]
    pub fn nz(&self) -> usize {
        self.axis_z.size
    }

    #[inline]
    pub fn get(&self, ix: usize, iy: usize, iz: usize) -> f32 {
        let nx = self.axis_x.size;
        let ny = self.axis_y.size;
        self.data[(iz * ny + iy) * nx + ix]
    }

    pub fn max_abs(&self) -> f32 {
        self.data.iter().fold(0.0_f32, |m, &v| m.max(v.abs()))
    }

    /// Extract a 2D `(1H strip_width x 13C full_axis)` strip around `(h_ppm, n_ppm)`.
    /// Output has `axis_x` = 1H window and `axis_y` = 13C axis for vertical strip plotting.
    pub fn extract_strip(&self, h_ppm: f64, n_ppm: f64, half_width_h_ppm: f64) -> Spectrum2D {
        // Identify which indirect axis is 15N vs 13C by label or ppm range
        let y_is_n = self.axis_y.label.contains('N')
            || (self.axis_y.max_ppm() > 95.0
                && self.axis_y.min_ppm() < 145.0
                && !self.axis_z.label.contains('N'));

        let (n_axis, c_axis) = if y_is_n {
            (&self.axis_y, &self.axis_z)
        } else {
            (&self.axis_z, &self.axis_y)
        };

        let in_idx = n_axis
            .ppm_to_index(n_ppm)
            .round()
            .clamp(0.0, (n_axis.size.saturating_sub(1)) as f64) as usize;

        let idx_hi = self.axis_x.ppm_to_index(h_ppm + half_width_h_ppm);
        let idx_lo = self.axis_x.ppm_to_index(h_ppm - half_width_h_ppm);
        let x0 = idx_hi.min(idx_lo).floor().max(0.0) as usize;
        let x1 = idx_hi
            .max(idx_lo)
            .ceil()
            .min((self.axis_x.size.saturating_sub(1)) as f64) as usize;
        let sub_nx = (x1.saturating_sub(x0) + 1).max(1);
        let sub_ny = c_axis.size;

        let mut strip_data = vec![0.0f32; sub_ny * sub_nx];
        for ic in 0..sub_ny {
            for (dx, ix) in (x0..x0 + sub_nx).enumerate() {
                let v = if y_is_n {
                    self.get(ix, in_idx, ic)
                } else {
                    self.get(ix, ic, in_idx)
                };
                strip_data[ic * sub_nx + dx] = v;
            }
        }

        let strip_axis_x = AxisPpm {
            label: self.axis_x.label.clone(),
            size: sub_nx,
            first_ppm: self.axis_x.index_to_ppm(x0 as f64),
            step_ppm: self.axis_x.step_ppm,
            obs_mhz: self.axis_x.obs_mhz,
        };

        Spectrum2D {
            name: format!("{} strip", self.exp),
            axis_x: strip_axis_x,
            axis_y: c_axis.clone(),
            data: strip_data,
        }
    }
}

// ============================================================================
// Bruker TopSpin pdata reader & writer
// ============================================================================

fn parse_jcamp_params(text: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("##$") {
            if let Some((k, v)) = rest.split_once('=') {
                let clean_v = v.trim().trim_matches(|c| c == '<' || c == '>').trim();
                map.insert(k.trim().to_string(), clean_v.to_string());
            }
        }
    }
    map
}

fn parse_bruker_axis(
    params: &HashMap<String, String>,
    fallback_label: &str,
) -> Result<(AxisPpm, usize, i32, i32, i32), String> {
    let si: usize = params
        .get("SI")
        .ok_or("missing ##$SI in Bruker procs")?
        .parse()
        .map_err(|e| format!("invalid SI: {e}"))?;
    if si == 0 {
        return Err("invalid Bruker SI=0".to_string());
    }
    let xdim: usize = params
        .get("XDIM")
        .and_then(|v| v.parse().ok())
        .unwrap_or(si)
        .max(1);
    let sw_hz: f64 = params
        .get("SW_p")
        .ok_or("missing ##$SW_p in Bruker procs")?
        .parse()
        .map_err(|e| format!("invalid SW_p: {e}"))?;
    let sf_mhz: f64 = params
        .get("SF")
        .ok_or("missing ##$SF in Bruker procs")?
        .parse()
        .map_err(|e| format!("invalid SF: {e}"))?;
    let offset_ppm: f64 = params
        .get("OFFSET")
        .ok_or("missing ##$OFFSET in Bruker procs")?
        .parse()
        .map_err(|e| format!("invalid OFFSET: {e}"))?;
    let bytordp: i32 = params
        .get("BYTORDP")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let dtypp: i32 = params
        .get("DTYPP")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let nc_proc: i32 = params
        .get("NC_proc")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let label = params
        .get("AXNUC")
        .cloned()
        .filter(|s| !s.is_empty() && s != "off")
        .unwrap_or_else(|| fallback_label.to_string());

    let sw_ppm = sw_hz / sf_mhz.max(1e-9);
    let step_ppm = -sw_ppm / (si.max(1) as f64);

    Ok((
        AxisPpm {
            label,
            size: si,
            first_ppm: offset_ppm,
            step_ppm,
            obs_mhz: sf_mhz,
        },
        xdim,
        bytordp,
        dtypp,
        nc_proc,
    ))
}

fn decode_bruker_words(
    bytes: &[u8],
    bytordp: i32,
    dtypp: i32,
    nc_proc: i32,
    expected: usize,
) -> Result<Vec<f32>, String> {
    let scale = 2.0_f64.powi(nc_proc);
    let big_endian = bytordp != 0;
    if dtypp == 2 {
        // 64-bit float
        let need_bytes = expected
            .checked_mul(8)
            .ok_or_else(|| "Bruker data byte count overflow".to_string())?;
        if bytes.len() < need_bytes {
            return Err(format!(
                "Bruker data truncated: need {need_bytes} bytes, got {}",
                bytes.len()
            ));
        }
        let mut out = Vec::with_capacity(expected);
        for chunk in bytes[..need_bytes].chunks_exact(8) {
            let arr: [u8; 8] = chunk.try_into().unwrap_or_default();
            let v = if big_endian {
                f64::from_be_bytes(arr)
            } else {
                f64::from_le_bytes(arr)
            };
            out.push((v * scale) as f32);
        }
        Ok(out)
    } else {
        // 32-bit int (dtypp == 0) or 32-bit float (dtypp == 1)
        let need_bytes = expected
            .checked_mul(4)
            .ok_or_else(|| "Bruker data byte count overflow".to_string())?;
        if bytes.len() < need_bytes {
            return Err(format!(
                "Bruker data truncated: need {need_bytes} bytes, got {}",
                bytes.len()
            ));
        }
        let mut out = Vec::with_capacity(expected);
        for chunk in bytes[..need_bytes].chunks_exact(4) {
            let arr: [u8; 4] = chunk.try_into().unwrap_or_default();
            let v = if dtypp == 1 {
                let f = if big_endian {
                    f32::from_be_bytes(arr)
                } else {
                    f32::from_le_bytes(arr)
                };
                (f as f64) * scale
            } else {
                let i = if big_endian {
                    i32::from_be_bytes(arr)
                } else {
                    i32::from_le_bytes(arr)
                };
                (i as f64) * scale
            };
            out.push(v as f32);
        }
        Ok(out)
    }
}

fn has_explicit_bruker_axnuc(params: &HashMap<String, String>) -> bool {
    params
        .get("AXNUC")
        .is_some_and(|s| !s.is_empty() && !s.eq_ignore_ascii_case("off"))
}

fn proton_equiv_mhz(nuc: &str, sf_mhz: f64) -> Option<f64> {
    if !sf_mhz.is_finite() || sf_mhz <= 1.0 {
        return None;
    }
    match nuc.to_ascii_uppercase().as_str() {
        "1H" | "H1" | "H" | "HN" => Some(sf_mhz),
        "13C" | "C13" | "C" | "CA" | "CB" | "CO" => Some(sf_mhz * 3.976_933),
        "15N" | "N15" | "N" | "NH" => Some(sf_mhz * 9.869_062),
        "31P" | "P31" | "P" => Some(sf_mhz * 2.470_376),
        "19F" | "F19" | "F" => Some(sf_mhz * 1.062_918),
        _ => None,
    }
}

fn infer_bruker_2d_axis_nuclei(
    p1: &HashMap<String, String>,
    p2: &HashMap<String, String>,
    axis_x: &mut AxisPpm,
    axis_y: &mut AxisPpm,
    acqu_nuc_x: Option<&str>,
    acqu_nuc_y: Option<&str>,
) {
    let mut x_known = has_explicit_bruker_axnuc(p1);
    let mut y_known = has_explicit_bruker_axnuc(p2);
    if !x_known {
        if let Some(nx) = acqu_nuc_x.filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("off")) {
            axis_x.label = nx.to_string();
            x_known = true;
        }
    }
    if !y_known {
        if let Some(ny) = acqu_nuc_y.filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("off")) {
            axis_y.label = ny.to_string();
            y_known = true;
        }
    }
    if x_known && y_known {
        return;
    }

    let sf_x = axis_x.obs_mhz;
    let sf_y = axis_y.obs_mhz;
    let ratio = sf_y / sf_x.max(1e-6);

    if !x_known && !y_known {
        // 15N/13C (0.40298) vs 31P/1H (0.4048) is ambiguous by ratio alone: also require physically
        // possible ABSOLUTE frequencies (13C <= 330 MHz, 15N <= 134 MHz at 1.3 GHz).
        let plausible =
            |sf_c: f64, sf_n: f64| sf_c > 0.0 && sf_n > 0.0 && sf_c <= 330.0 && sf_n <= 134.0;
        if (ratio - 0.40298).abs() < 0.025 && plausible(sf_x, sf_y) {
            axis_x.label = "13C".to_string();
            axis_y.label = "15N".to_string();
        } else if (ratio - 2.4815).abs() < 0.12 && plausible(sf_y, sf_x) {
            axis_x.label = "15N".to_string();
            axis_y.label = "13C".to_string();
        } else if (ratio - 1.0).abs() < 0.03 {
            let iso = if axis_x.max_ppm() > 35.0 || axis_y.max_ppm() > 35.0 {
                "13C"
            } else {
                "1H"
            };
            axis_x.label = iso.to_string();
            axis_y.label = iso.to_string();
        } else if (ratio - 0.10133).abs() < 0.015 {
            axis_x.label = "1H".to_string();
            axis_y.label = "15N".to_string();
        } else if (ratio - 0.25145).abs() < 0.02 {
            axis_x.label = "1H".to_string();
            axis_y.label = "13C".to_string();
        } else if (ratio - 0.4048).abs() < 0.025 {
            axis_x.label = "1H".to_string();
            axis_y.label = "31P".to_string();
        } else if (ratio - 2.4704).abs() < 0.12 {
            axis_x.label = "31P".to_string();
            axis_y.label = "1H".to_string();
        } else if (ratio - 0.9408).abs() < 0.025 {
            axis_x.label = "1H".to_string();
            axis_y.label = "19F".to_string();
        } else if (ratio - 1.0629).abs() < 0.03 {
            axis_x.label = "19F".to_string();
            axis_y.label = "1H".to_string();
        } else if (ratio - 3.9769).abs() < 0.15 {
            axis_x.label = "13C".to_string();
            axis_y.label = "1H".to_string();
        } else if (ratio - 9.8691).abs() < 0.35 {
            axis_x.label = "15N".to_string();
            axis_y.label = "1H".to_string();
        } else if axis_x.max_ppm() > 140.0 && sf_x < 320.0 {
            axis_x.label = "13C".to_string();
        }
    } else if !x_known {
        if let Some(bmhz) = proton_equiv_mhz(&axis_y.label, sf_y) {
            let rx = sf_x / bmhz;
            if (rx - 1.0).abs() < 0.04 {
                axis_x.label = "1H".to_string();
            } else if (rx - 0.25145).abs() < 0.025 {
                axis_x.label = "13C".to_string();
            } else if (rx - 0.10133).abs() < 0.02 {
                axis_x.label = "15N".to_string();
            } else if (rx - 0.4048).abs() < 0.025 {
                axis_x.label = "31P".to_string();
            } else if (rx - 0.9408).abs() < 0.025 {
                axis_x.label = "19F".to_string();
            }
        }
    } else if !y_known {
        if let Some(bmhz) = proton_equiv_mhz(&axis_x.label, sf_x) {
            let ry = sf_y / bmhz;
            if (ry - 1.0).abs() < 0.04 {
                axis_y.label = "1H".to_string();
            } else if (ry - 0.25145).abs() < 0.025 {
                axis_y.label = "13C".to_string();
            } else if (ry - 0.10133).abs() < 0.02 {
                axis_y.label = "15N".to_string();
            } else if (ry - 0.4048).abs() < 0.025 {
                axis_y.label = "31P".to_string();
            } else if (ry - 0.9408).abs() < 0.025 {
                axis_y.label = "19F".to_string();
            }
        }
    }
}

/// Resolve a Bruker processed directory (`dir` itself when `bin_name` is present, or the lowest
/// numeric `pdata/<procno>` subdirectory containing `bin_name`).
pub fn resolve_bruker_pdata_dir(base: &Path, bin_name: &str) -> std::path::PathBuf {
    if base.join(bin_name).is_file() && base.join("procs").is_file() {
        return base.to_path_buf();
    }
    let pdata_container = if base
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| n.eq_ignore_ascii_case("pdata"))
    {
        base.to_path_buf()
    } else {
        base.join("pdata")
    };
    if pdata_container.is_dir() {
        let mut procnos: Vec<(usize, std::path::PathBuf)> = fs::read_dir(&pdata_container)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| {
                let s = e.file_name().into_string().ok()?;
                let n = s.parse::<usize>().ok()?;
                e.file_type().ok()?.is_dir().then_some((n, e.path()))
            })
            .collect();
        procnos.sort_by_key(|(n, _)| *n);
        if let Some((_, p)) = procnos
            .iter()
            .find(|(_, p)| p.join(bin_name).is_file() && p.join("procs").is_file())
        {
            return p.clone();
        }
        if let Some((_, p)) = procnos.into_iter().next() {
            return p;
        }
    }
    base.to_path_buf()
}

fn read_sibling_bruker_acqu_params(
    pdata_dir: &Path,
    acqu_filename: &str,
    fallback_filename: &str,
) -> Option<HashMap<String, String>> {
    let mut candidates = Vec::with_capacity(4);
    candidates.push(pdata_dir.join(acqu_filename));
    candidates.push(pdata_dir.join(fallback_filename));
    if let Some(exp_dir) = pdata_dir.parent().and_then(|p| p.parent()) {
        candidates.push(exp_dir.join(acqu_filename));
        candidates.push(exp_dir.join(fallback_filename));
    }
    for cand in candidates {
        if cand.is_file() {
            if let Ok(txt) = fs::read_to_string(&cand) {
                return Some(parse_jcamp_params(&txt));
            }
        }
    }
    None
}

fn read_sibling_bruker_acqu_nuc1(pdata_dir: &Path, acqu_filename: &str) -> Option<String> {
    let fallback = acqu_filename.trim_end_matches('s');
    let map = read_sibling_bruker_acqu_params(pdata_dir, acqu_filename, fallback)?;
    map.get("NUC1")
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("off"))
        .cloned()
}

/// Validate a processed Bruker `procNs` `SF` (and scale) against its sibling `acquNs` `BF1` (`±1%`).
///
/// When `SF` fails the `±1%` consistency check against `BF1` (or `OFFSET`/`SW` are corrupt, as seen on
/// real `BT_HNCACONH` cubes), rebuilds the axis scale from `acquNs` (`carrier = (SFO1 - BF1) / BF1 * 1e6`,
/// `SW`) while retaining the processed point count `SI`, and returns a diagnostic warning (`RD-12`).
pub fn reconcile_bruker_proc_axis_with_acqu(
    axis: &mut AxisPpm,
    proc_params: &HashMap<String, String>,
    acqu_params: &HashMap<String, String>,
    axis_label: &str,
) -> Option<String> {
    if !has_explicit_bruker_axnuc(proc_params) {
        if let Some(nuc) = acqu_params
            .get("NUC1")
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("off"))
        {
            axis.label = nuc.clone();
        }
    }

    let bf1 = acqu_params
        .get("BF1")
        .or_else(|| acqu_params.get("SFO1"))
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 1.0)?;
    let sfo1 = acqu_params
        .get("SFO1")
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 1.0)
        .unwrap_or(bf1);

    let proc_sf = proc_params
        .get("SF")
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(0.0);
    let proc_offset = proc_params
        .get("OFFSET")
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(f64::NAN);

    let sf_ok = proc_sf.is_finite() && proc_sf > 1.0 && ((proc_sf - bf1).abs() / bf1) <= 0.01;
    let offset_ok = proc_offset.is_finite()
        && proc_offset.abs() <= 1000.0
        && axis.step_ppm.is_finite()
        && axis.sw_ppm() > 0.0
        && axis.sw_ppm() <= 500.0;
    if sf_ok && offset_ok {
        return None;
    }

    let carrier = (sfo1 - bf1) / bf1 * 1.0e6;
    let sw_ppm = acqu_params
        .get("SW")
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|&w| w.is_finite() && w > 0.0)
        .or_else(|| {
            acqu_params
                .get("SW_h")
                .and_then(|v| v.parse::<f64>().ok())
                .map(|hz| hz / bf1)
        })
        .or_else(|| {
            proc_params
                .get("SW_p")
                .and_then(|v| v.parse::<f64>().ok())
                .map(|hz| hz / bf1)
        })
        .filter(|&w| w.is_finite() && w > 0.0 && w <= 500.0)
        .unwrap_or_else(|| axis.sw_ppm());

    let n = axis.size.max(1);
    axis.first_ppm = carrier + 0.5 * sw_ppm;
    axis.step_ppm = -sw_ppm / (n as f64);
    axis.obs_mhz = sfo1;

    Some(format!(
        "RD-12: {axis_label} ({}) proc SF={proc_sf:.6} MHz (OFFSET={proc_offset:.3}) invalid vs acqu BF1={bf1:.6} MHz (±1%); rebuilt from acquNs (carrier={carrier:.3} ppm, SW={sw_ppm:.3} ppm)",
        axis.label
    ))
}

/// Decode a Bruker TopSpin 2D processed dataset directly from in-memory `procs`, `proc2s`, and `2rr` byte slices.
pub fn read_bruker_pdata_2d_from_bytes(
    name: &str,
    procs_txt: &str,
    proc2s_txt: &str,
    raw_bytes: &[u8],
) -> Result<Spectrum2D, String> {
    let p1 = parse_jcamp_params(procs_txt);
    let p2 = parse_jcamp_params(proc2s_txt);
    let (mut axis_x, xdim_x, bytordp, dtypp, nc_proc) = parse_bruker_axis(&p1, "1H")?;
    let (mut axis_y, xdim_y, ..) = parse_bruker_axis(&p2, "15N")?;
    infer_bruker_2d_axis_nuclei(&p1, &p2, &mut axis_x, &mut axis_y, None, None);

    let nx = axis_x.size;
    let ny = axis_y.size;
    let n = checked_points("Bruker 2rr", &[nx, ny])?;
    let word = if dtypp == 2 { 8 } else { 4 };
    require_payload_bytes("Bruker 2rr", 0, n as u64, word, raw_bytes.len() as u64)?;
    let raw = decode_bruker_words(raw_bytes, bytordp, dtypp, nc_proc, n)?;

    let tx = xdim_x.min(nx).max(1);
    let ty = xdim_y.min(ny).max(1);
    let nbx = nx.div_ceil(tx);
    let nby = ny.div_ceil(ty);

    let mut data = vec![0.0f32; n];
    let mut idx = 0usize;
    for by in 0..nby {
        for bx in 0..nbx {
            for ly in 0..ty {
                for lx in 0..tx {
                    let gx = bx * tx + lx;
                    let gy = by * ty + ly;
                    if idx < raw.len() {
                        if gx < nx && gy < ny {
                            data[gy * nx + gx] = raw[idx];
                        }
                        idx += 1;
                    }
                }
            }
        }
    }

    Ok(Spectrum2D {
        name: name.to_string(),
        axis_x,
        axis_y,
        data,
    })
}

/// Read a Bruker TopSpin 2D processed directory (`procs`, `proc2s`, and `2rr`, or its parent `<expno>`),
/// reconciling corrupt `procNs SF` against sibling `acquNs BF1 (±1%)` and returning any warnings.
pub fn read_bruker_pdata_2d_with_warnings(
    pdata_dir: impl AsRef<Path>,
) -> Result<(Spectrum2D, Vec<String>), String> {
    let dir = resolve_bruker_pdata_dir(pdata_dir.as_ref(), "2rr");
    let procs_txt = fs::read_to_string(dir.join("procs"))
        .map_err(|e| format!("failed to read {}: {e}", dir.join("procs").display()))?;
    let proc2s_txt = fs::read_to_string(dir.join("proc2s"))
        .map_err(|e| format!("failed to read {}: {e}", dir.join("proc2s").display()))?;
    // Pre-read verification: never slurp a multi-GiB `2rr` whose header geometry cannot match it.
    {
        let p1h = parse_jcamp_params(&procs_txt);
        let p2h = parse_jcamp_params(&proc2s_txt);
        let (ax_h, _, _, dtypp_h, _) = parse_bruker_axis(&p1h, "1H")?;
        let (ay_h, ..) = parse_bruker_axis(&p2h, "15N")?;
        let n_h = checked_points("Bruker 2rr", &[ax_h.size, ay_h.size])?;
        let have = fs::metadata(dir.join("2rr"))
            .map_err(|e| format!("failed to stat {}: {e}", dir.join("2rr").display()))?
            .len();
        let word = if dtypp_h == 2 { 8 } else { 4 };
        require_payload_bytes("Bruker 2rr", 0, n_h as u64, word, have)?;
    }
    let raw_bytes = fs::read(dir.join("2rr"))
        .map_err(|e| format!("failed to read {}: {e}", dir.join("2rr").display()))?;
    let name = pdata_dir
        .as_ref()
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("2rr");
    let mut spec = read_bruker_pdata_2d_from_bytes(name, &procs_txt, &proc2s_txt, &raw_bytes)?;
    let p1 = parse_jcamp_params(&procs_txt);
    let p2 = parse_jcamp_params(&proc2s_txt);
    if !has_explicit_bruker_axnuc(&p1) || !has_explicit_bruker_axnuc(&p2) {
        let acq1 = read_sibling_bruker_acqu_nuc1(&dir, "acqus")
            .or_else(|| read_sibling_bruker_acqu_nuc1(&dir, "acqu"));
        let acq2 = read_sibling_bruker_acqu_nuc1(&dir, "acqu2s")
            .or_else(|| read_sibling_bruker_acqu_nuc1(&dir, "acqu2"));
        infer_bruker_2d_axis_nuclei(
            &p1,
            &p2,
            &mut spec.axis_x,
            &mut spec.axis_y,
            acq1.as_deref(),
            acq2.as_deref(),
        );
    }
    let mut warnings = Vec::new();
    let a1 = read_sibling_bruker_acqu_params(&dir, "acqus", "acqu");
    if let Some(ref a1_map) = a1 {
        if let Some(w) = reconcile_bruker_proc_axis_with_acqu(&mut spec.axis_x, &p1, a1_map, "X/F2")
        {
            warnings.push(w);
        }
    }
    let a2 = read_sibling_bruker_acqu_params(&dir, "acqu2s", "acqu2");
    if let Some(ref a2_map) = a2 {
        if let Some(w) = reconcile_bruker_proc_axis_with_acqu(&mut spec.axis_y, &p2, a2_map, "Y/F1")
        {
            warnings.push(w);
        }
    }
    let exp_2d = infer_2d_exp_for_axis_check(&spec, a1.as_ref());
    for (idx, (ax, fallback, pmap, amap)) in [
        (&spec.axis_x, "X/F2", &p1, a1.as_ref()),
        (&spec.axis_y, "Y/F1", &p2, a2.as_ref()),
    ]
    .into_iter()
    .enumerate()
    {
        let lbl = if ax.label.is_empty() {
            fallback
        } else {
            ax.label.as_str()
        };
        let sf_eq_bf = bruker_proc_sf_equals_acqu_bf(pmap, amap);
        if let Some(w) = check_axis_shift_window(
            idx,
            2,
            lbl,
            &ax.label,
            ax.min_ppm(),
            ax.max_ppm(),
            &exp_2d,
            sf_eq_bf,
        ) {
            warnings.push(w.message);
        }
    }
    Ok((spec, warnings))
}

fn bruker_proc_sf_equals_acqu_bf(
    pmap: &HashMap<String, String>,
    amap: Option<&HashMap<String, String>>,
) -> Option<bool> {
    let sf = pmap
        .get("SF")
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 1.0)?;
    let bf1 = amap?
        .get("BF1")
        .or_else(|| amap?.get("SFO1"))
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 1.0)?;
    Some((sf - bf1).abs() <= 1e-4 * bf1)
}

fn infer_2d_exp_for_axis_check(
    spec: &Spectrum2D,
    acqus: Option<&HashMap<String, String>>,
) -> String {
    if expected_axis_shift_window(&spec.name, 0, 2, &spec.axis_x.label).is_some()
        || expected_axis_shift_window(&spec.name, 1, 2, &spec.axis_y.label).is_some()
    {
        return spec.name.clone();
    }
    let pp = acqus
        .and_then(|m| m.get("PULPROG"))
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let nx = canonical_sanity_nucleus(&spec.axis_x.label);
    let ny = canonical_sanity_nucleus(&spec.axis_y.label);
    if nx == "13C" && ny == "15N" {
        return "CON2D".to_string();
    }
    if nx == "13C" && ny == "13C" && pp.contains("caco") {
        return "CACO2D".to_string();
    }
    if nx == "1H" && ny == "15N" {
        return "N15HSQC".to_string();
    }
    if nx == "1H" && ny == "13C" {
        return "C13HSQC".to_string();
    }
    spec.name.clone()
}

/// Read a Bruker TopSpin 2D processed directory (containing `procs`, `proc2s`, and `2rr`, or its parent `<expno>`).
pub fn read_bruker_pdata_2d(pdata_dir: impl AsRef<Path>) -> Result<Spectrum2D, String> {
    let (spec, warnings) = read_bruker_pdata_2d_with_warnings(pdata_dir)?;
    for w in &warnings {
        eprintln!("[nmr-core::spectrum warning] {w}");
    }
    Ok(spec)
}

/// Normalize raw Bruker `pdata/<procno>/title` bytes into a single-line summary string.
pub fn format_bruker_title_bytes(bytes: &[u8]) -> Option<String> {
    let joined = String::from_utf8_lossy(bytes)
        .lines()
        .map(|l| l.trim_matches(|c: char| c.is_whitespace() || c == '\0'))
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" | ");
    (!joined.is_empty()).then_some(joined)
}

fn format_bruker_raw_title_bytes(bytes: &[u8]) -> Option<String> {
    let normalized = String::from_utf8_lossy(bytes)
        .replace('\0', "")
        .replace("\r\n", "\n");
    let trimmed = normalized.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

fn resolve_bruker_title_path(pdata_dir: &Path) -> Option<std::path::PathBuf> {
    let base = if pdata_dir.is_file() {
        pdata_dir.parent()?
    } else {
        pdata_dir
    };
    let direct = base.join("title");
    if direct.is_file() {
        return Some(direct);
    }
    let pdata_container = if base
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| n.eq_ignore_ascii_case("pdata"))
    {
        base.to_path_buf()
    } else {
        base.join("pdata")
    };
    if !pdata_container.is_dir() {
        return None;
    }
    let mut procnos: Vec<(usize, std::path::PathBuf)> = fs::read_dir(&pdata_container)
        .ok()?
        .flatten()
        .filter_map(|e| {
            let s = e.file_name().into_string().ok()?;
            let n = s.parse::<usize>().ok()?;
            e.file_type().ok()?.is_dir().then_some((n, e.path()))
        })
        .collect();
    procnos.sort_by_key(|(n, _)| *n);
    if let Some((_, p)) = procnos.iter().find(|(_, p)| {
        p.join("title").is_file()
            && ["2rr", "3rrr", "1r", "4rrrr"]
                .iter()
                .any(|b| p.join(b).is_file())
    }) {
        return Some(p.join("title"));
    }
    procnos
        .into_iter()
        .map(|(_, p)| p.join("title"))
        .find(|t| t.is_file())
}

/// Read Bruker `pdata/<procno>/title` from either a `pdata/<procno>` directory, a `pdata`
/// directory, or its parent `<expno>` directory, returning `None` when absent or empty.
pub fn read_bruker_pdata_title(pdata_dir: &Path) -> Option<String> {
    let title_path = resolve_bruker_title_path(pdata_dir)?;
    let bytes = fs::read(title_path).ok()?;
    format_bruker_title_bytes(&bytes)
}

/// Parse Bruker `##$NC_proc=` scaling exponent from a `procs` file (or its parent `pdata`/`expno` directory).
pub fn parse_bruker_nc_proc(procs_path: &Path) -> Option<i32> {
    let resolved = if procs_path.is_file() {
        procs_path.to_path_buf()
    } else if procs_path.is_dir() {
        let p_direct = procs_path.join("procs");
        if p_direct.is_file() {
            p_direct
        } else {
            let p_fb = procs_path.join("proc");
            if p_fb.is_file() {
                p_fb
            } else {
                let pdata = resolve_bruker_pdata_dir(procs_path, "2rr");
                if pdata.join("procs").is_file() {
                    pdata.join("procs")
                } else {
                    pdata.join("proc")
                }
            }
        }
    } else {
        return None;
    };
    let txt = fs::read_to_string(resolved).ok()?;
    let params = parse_jcamp_params(&txt);
    params
        .get("NC_proc")
        .or_else(|| {
            params
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("nc_proc"))
                .map(|(_, v)| v)
        })
        .and_then(|v| v.trim().parse::<i32>().ok())
}

fn exact_median_f64(vals: &mut [f64]) -> f64 {
    let n = vals.len();
    if n == 0 {
        return 0.0;
    }
    let mid = n / 2;
    let (_, upper, _) = vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let u = *upper;
    if n % 2 == 1 {
        u
    } else {
        let (_, lower, _) = vals[..mid].select_nth_unstable_by(mid - 1, |a, b| a.total_cmp(b));
        0.5 * (*lower + u)
    }
}

/// Estimate 2D spectrum noise `sigma_MAD = 1.4826 * median(|x - median(x)|)` over finite values.
///
/// Uses deterministic strided sampling above 262,144 points for sub-millisecond performance on
/// large processed matrices.
pub fn estimate_2d_noise_mad(spec: &Spectrum2D) -> f64 {
    if spec.data.is_empty() {
        return 0.0;
    }
    let stride = (spec.data.len() / 262_144).max(1);
    let mut sample: Vec<f64> = spec
        .data
        .iter()
        .step_by(stride)
        .copied()
        .filter(|v| v.is_finite())
        .map(f64::from)
        .collect();
    if sample.len() < 16 {
        sample = spec
            .data
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .take(262_144)
            .map(f64::from)
            .collect();
    }
    if sample.is_empty() {
        return 0.0;
    }
    let med = exact_median_f64(&mut sample);
    let mut devs: Vec<f64> = sample.into_iter().map(|v| (v - med).abs()).collect();
    1.4826 * exact_median_f64(&mut devs)
}

/// Loaded 2D Bruker `pdata` spectrum bundled with `title`, `NC_proc`, `sigma_MAD`, and axis warnings.
#[derive(Clone, Debug)]
pub struct BrukerPdata2DLoaded {
    pub spectrum: Spectrum2D,
    pub title: Option<String>,
    pub raw_title: Option<String>,
    pub nc_proc: Option<i32>,
    pub noise_mad: f64,
    pub warnings: Vec<String>,
    pub resolved_pdata_dir: std::path::PathBuf,
}

/// Read a Bruker TopSpin 2D processed directory (`procs`, `proc2s`, `2rr`, `title`) together
/// with `title`, `NC_proc`, `sigma_MAD`, and RD-9/RD-12 axis diagnostics.
pub fn read_bruker_pdata_2d_with_meta(pdata_dir: &Path) -> Result<BrukerPdata2DLoaded, String> {
    let dir = resolve_bruker_pdata_dir(pdata_dir, "2rr");
    let (spectrum, warnings) = read_bruker_pdata_2d_with_warnings(pdata_dir)?;
    let title = read_bruker_pdata_title(&dir).or_else(|| read_bruker_pdata_title(pdata_dir));
    let raw_title = resolve_bruker_title_path(&dir)
        .or_else(|| resolve_bruker_title_path(pdata_dir))
        .and_then(|p| fs::read(p).ok())
        .and_then(|b| format_bruker_raw_title_bytes(&b));
    let nc_proc = parse_bruker_nc_proc(&dir.join("procs"))
        .or_else(|| parse_bruker_nc_proc(&dir.join("proc")));
    let noise_mad = estimate_2d_noise_mad(&spectrum);
    Ok(BrukerPdata2DLoaded {
        spectrum,
        title,
        raw_title,
        nc_proc,
        noise_mad,
        warnings,
        resolved_pdata_dir: dir,
    })
}

/// Write a Bruker TopSpin 2D processed directory (`procs`, `proc2s`, `2rr`) for round-trip testing and export.
pub fn write_bruker_pdata_2d(pdata_dir: impl AsRef<Path>, spec: &Spectrum2D) -> Result<(), String> {
    let dir = pdata_dir.as_ref();
    fs::create_dir_all(dir).map_err(|e| format!("failed to create {}: {e}", dir.display()))?;

    let max_abs = spec.max_abs().max(1e-12) as f64;
    let target_max = 1.0e8_f64;
    let nc_proc = (max_abs / target_max).log2().ceil() as i32;
    let inv_scale = 1.0 / 2.0_f64.powi(nc_proc);

    let write_proc = |path: &Path, ax: &AxisPpm| -> Result<(), String> {
        let sw_hz = ax.sw_ppm() * ax.obs_mhz;
        let content = format!(
            "##TITLE= ferric pdata\n\
             ##$SI= {}\n\
             ##$XDIM= {}\n\
             ##$SW_p= {:.6}\n\
             ##$SF= {:.6}\n\
             ##$OFFSET= {:.6}\n\
             ##$AXNUC= <{}>\n\
             ##$BYTORDP= 0\n\
             ##$DTYPP= 0\n\
             ##$NC_proc= {}\n\
             ##END=\n",
            ax.size, ax.size, sw_hz, ax.obs_mhz, ax.first_ppm, ax.label, nc_proc
        );
        fs::write(path, content).map_err(|e| format!("failed to write {}: {e}", path.display()))
    };

    write_proc(&dir.join("procs"), &spec.axis_x)?;
    write_proc(&dir.join("proc2s"), &spec.axis_y)?;

    // With XDIM == SI, single submatrix equals row-major array
    let mut bytes = Vec::with_capacity(spec.data.len() * 4);
    for &v in &spec.data {
        let q = ((v as f64) * inv_scale)
            .round()
            .clamp(i32::MIN as f64, i32::MAX as f64) as i32;
        bytes.extend_from_slice(&q.to_le_bytes());
    }
    fs::write(dir.join("2rr"), bytes).map_err(|e| format!("failed to write 2rr: {e}"))
}

/// Decode a Bruker TopSpin 3D processed dataset directly from in-memory `procs`, `proc2s`, `proc3s`, and `3rrr` byte slices.
pub fn read_bruker_pdata_3d_from_bytes(
    name: &str,
    exp: &str,
    procs_txt: &str,
    proc2s_txt: &str,
    proc3s_txt: &str,
    raw_bytes: &[u8],
) -> Result<Spectrum3D, String> {
    read_bruker_pdata_3d_from_reader(
        name,
        exp,
        procs_txt,
        proc2s_txt,
        proc3s_txt,
        raw_bytes.len() as u64,
        std::io::Cursor::new(raw_bytes),
    )
}

fn decode_bruker_word(buf: &[u8], bytordp: i32, dtypp: i32, scale: f64) -> f32 {
    let big_endian = bytordp != 0;
    if dtypp == 2 {
        let arr: [u8; 8] = buf[..8].try_into().unwrap_or([0; 8]);
        let v = if big_endian {
            f64::from_be_bytes(arr)
        } else {
            f64::from_le_bytes(arr)
        };
        (v * scale) as f32
    } else if dtypp == 1 {
        let arr: [u8; 4] = buf[..4].try_into().unwrap_or([0; 4]);
        let v = if big_endian {
            f32::from_be_bytes(arr)
        } else {
            f32::from_le_bytes(arr)
        };
        (v as f64 * scale) as f32
    } else {
        let arr: [u8; 4] = buf[..4].try_into().unwrap_or([0; 4]);
        let v = if big_endian {
            i32::from_be_bytes(arr)
        } else {
            i32::from_le_bytes(arr)
        };
        (v as f64 * scale) as f32
    }
}

fn read_bruker_pdata_3d_from_reader<R: Read>(
    name: &str,
    exp: &str,
    procs_txt: &str,
    proc2s_txt: &str,
    proc3s_txt: &str,
    total_len: u64,
    mut reader: R,
) -> Result<Spectrum3D, String> {
    let p1 = parse_jcamp_params(procs_txt);
    let p2 = parse_jcamp_params(proc2s_txt);
    let p3 = parse_jcamp_params(proc3s_txt);

    let (axis_x, xdim_x, bytordp, dtypp, nc_proc) = parse_bruker_axis(&p1, "1H")?;
    let (mut axis_y, xdim_y, ..) = parse_bruker_axis(&p2, "15N")?;
    let exp_norm = exp.trim().to_ascii_uppercase().replace(['(', ')', '-'], "");
    let z_default = if matches!(
        exp_norm.as_str(),
        "HNCAHA" | "HBHACONH" | "N15NOESY" | "NOESY15N" | "HCCCONH"
    ) {
        "1H"
    } else {
        "13C"
    };
    let (mut axis_z, xdim_z, ..) = parse_bruker_axis(&p3, z_default)?;

    let (nx, ny, nz) = (axis_x.size, axis_y.size, axis_z.size);
    let tx = xdim_x.min(nx).max(1);
    let ty = xdim_y.min(ny).max(1);
    let tz = xdim_z.min(nz).max(1);
    let nbx = nx.div_ceil(tx);
    let nby = ny.div_ceil(ty);
    let nbz = nz.div_ceil(tz);

    let word_bytes: usize = if dtypp == 2 { 8 } else { 4 };
    let scale = 2.0_f64.powi(nc_proc);
    // Checked geometry + payload verification strictly BEFORE any allocation.
    let n = checked_points("Bruker 3rrr", &[nx, ny, nz])?;
    let padded = padded_extent(nx, tx)
        .and_then(|px| px.checked_mul(padded_extent(ny, ty)?))
        .and_then(|pxy| pxy.checked_mul(padded_extent(nz, tz)?))
        .ok_or_else(|| "Bruker 3rrr padded submatrices overflow u64".to_string())?;
    require_payload_bytes("Bruker 3rrr", 0, padded, word_bytes as u64, total_len)?;
    let row_bytes = tx
        .checked_mul(word_bytes)
        .ok_or_else(|| "Bruker 3rrr row buffer byte count overflow".to_string())?;
    let mut row_buf = vec![0u8; row_bytes];
    let mut data = vec![0.0f32; n];

    for bz in 0..nbz {
        for by in 0..nby {
            for bx in 0..nbx {
                for lz in 0..tz {
                    let gz = bz * tz + lz;
                    for ly in 0..ty {
                        let gy = by * ty + ly;
                        reader.read_exact(&mut row_buf).map_err(|e| {
                            format!(
                                "Bruker 3rrr data truncated (expected {}x{}x{}): {e}",
                                nx, ny, nz
                            )
                        })?;
                        if gz < nz && gy < ny {
                            let row_off = (gz * ny + gy) * nx;
                            for lx in 0..tx {
                                let gx = bx * tx + lx;
                                if gx < nx {
                                    let off = lx * word_bytes;
                                    data[row_off + gx] =
                                        decode_bruker_word(&row_buf[off..], bytordp, dtypp, scale);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let swap_yz = !axis_y.label.contains('N')
        && (axis_z.label.contains('N')
            || (axis_z.max_ppm() > 95.0 && axis_z.min_ppm() < 145.0 && axis_y.max_ppm() < 80.0));
    if swap_yz {
        let mut swapped = vec![0.0f32; n];
        for iz_n in 0..nz {
            for iy_c in 0..ny {
                let src_row = (iz_n * ny + iy_c) * nx;
                let dst_row = (iy_c * nz + iz_n) * nx;
                swapped[dst_row..dst_row + nx].copy_from_slice(&data[src_row..src_row + nx]);
            }
        }
        data = swapped;
        std::mem::swap(&mut axis_y, &mut axis_z);
    }

    Ok(Spectrum3D {
        name: name.to_string(),
        exp: exp.to_string(),
        axis_x,
        axis_y,
        axis_z,
        data,
    })
}

/// Read a Bruker TopSpin 3D processed directory (`procs`, `proc2s`, `proc3s`, and `3rrr`, or its parent `<expno>`),
/// reconciling corrupt `procNs SF` against sibling `acquNs BF1 (±1%)` and returning any warnings.
pub fn read_bruker_pdata_3d_with_warnings(
    pdata_dir: impl AsRef<Path>,
    exp: &str,
) -> Result<(Spectrum3D, Vec<String>), String> {
    let dir = resolve_bruker_pdata_dir(pdata_dir.as_ref(), "3rrr");
    let procs_txt =
        fs::read_to_string(dir.join("procs")).map_err(|e| format!("failed to read procs: {e}"))?;
    let proc2s_txt = fs::read_to_string(dir.join("proc2s"))
        .map_err(|e| format!("failed to read proc2s: {e}"))?;
    let proc3s_txt = fs::read_to_string(dir.join("proc3s"))
        .map_err(|e| format!("failed to read proc3s: {e}"))?;
    let file = File::open(dir.join("3rrr")).map_err(|e| format!("failed to open 3rrr: {e}"))?;
    let total_len = file
        .metadata()
        .map_err(|e| format!("failed to stat 3rrr: {e}"))?
        .len();
    let reader = BufReader::with_capacity(1024 * 1024, file);
    let name = pdata_dir
        .as_ref()
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("3rrr");
    let mut spec = read_bruker_pdata_3d_from_reader(
        name,
        exp,
        &procs_txt,
        &proc2s_txt,
        &proc3s_txt,
        total_len,
        reader,
    )?;

    let p1 = parse_jcamp_params(&procs_txt);
    let p2 = parse_jcamp_params(&proc2s_txt);
    let p3 = parse_jcamp_params(&proc3s_txt);
    let mut warnings = Vec::new();
    let a1 = read_sibling_bruker_acqu_params(&dir, "acqus", "acqu");
    if let Some(ref a1_map) = a1 {
        if let Some(w) = reconcile_bruker_proc_axis_with_acqu(&mut spec.axis_x, &p1, a1_map, "X/F3")
        {
            warnings.push(w);
        }
    }
    let a2 = read_sibling_bruker_acqu_params(&dir, "acqu2s", "acqu2");
    if let Some(ref a2_map) = a2 {
        if let Some(w) = reconcile_bruker_proc_axis_with_acqu(&mut spec.axis_y, &p2, a2_map, "Y/F2")
        {
            warnings.push(w);
        }
    }
    let a3 = read_sibling_bruker_acqu_params(&dir, "acqu3s", "acqu3");
    if let Some(ref a3_map) = a3 {
        if let Some(w) = reconcile_bruker_proc_axis_with_acqu(&mut spec.axis_z, &p3, a3_map, "Z/F1")
        {
            warnings.push(w);
        }
    }
    for (idx, (ax, fallback, pmap, amap)) in [
        (&spec.axis_x, "X/F3", &p1, a1.as_ref()),
        (&spec.axis_y, "Y/F2", &p2, a2.as_ref()),
        (&spec.axis_z, "Z/F1", &p3, a3.as_ref()),
    ]
    .into_iter()
    .enumerate()
    {
        let lbl = if ax.label.is_empty() {
            fallback
        } else {
            ax.label.as_str()
        };
        let sf_eq_bf = bruker_proc_sf_equals_acqu_bf(pmap, amap);
        if let Some(w) = check_axis_shift_window(
            idx,
            3,
            lbl,
            &ax.label,
            ax.min_ppm(),
            ax.max_ppm(),
            &spec.exp,
            sf_eq_bf,
        ) {
            warnings.push(w.message);
        }
    }
    Ok((spec, warnings))
}

/// Read a Bruker TopSpin 3D processed directory (`procs`, `proc2s`, `proc3s`, and `3rrr`, or its parent `<expno>`).
pub fn read_bruker_pdata_3d(pdata_dir: impl AsRef<Path>, exp: &str) -> Result<Spectrum3D, String> {
    let (spec, warnings) = read_bruker_pdata_3d_with_warnings(pdata_dir, exp)?;
    for w in &warnings {
        eprintln!("[nmr-core::spectrum warning] {w}");
    }
    Ok(spec)
}

/// Write a Bruker TopSpin 3D processed directory (`procs`, `proc2s`, `proc3s`, `3rrr`) for round-trip export.
pub fn write_bruker_pdata_3d(pdata_dir: impl AsRef<Path>, spec: &Spectrum3D) -> Result<(), String> {
    let dir = pdata_dir.as_ref();
    fs::create_dir_all(dir).map_err(|e| format!("failed to create {}: {e}", dir.display()))?;

    let max_abs = spec.max_abs().max(1e-12) as f64;
    let target_max = 1.0e8_f64;
    let nc_proc = (max_abs / target_max).log2().ceil() as i32;
    let inv_scale = 1.0 / 2.0_f64.powi(nc_proc);

    let write_proc = |path: &Path, ax: &AxisPpm| -> Result<(), String> {
        let sw_hz = ax.sw_ppm() * ax.obs_mhz;
        let content = format!(
            "##TITLE= ferric pdata\n\
             ##$SI= {}\n\
             ##$XDIM= {}\n\
             ##$SW_p= {:.6}\n\
             ##$SF= {:.6}\n\
             ##$OFFSET= {:.6}\n\
             ##$AXNUC= <{}>\n\
             ##$BYTORDP= 0\n\
             ##$DTYPP= 0\n\
             ##$NC_proc= {}\n\
             ##END=\n",
            ax.size, ax.size, sw_hz, ax.obs_mhz, ax.first_ppm, ax.label, nc_proc
        );
        fs::write(path, content).map_err(|e| format!("failed to write {}: {e}", path.display()))
    };

    write_proc(&dir.join("procs"), &spec.axis_x)?;
    write_proc(&dir.join("proc2s"), &spec.axis_y)?;
    write_proc(&dir.join("proc3s"), &spec.axis_z)?;

    let out_path = dir.join("3rrr");
    let file = File::create(&out_path)
        .map_err(|e| format!("failed to create {}: {e}", out_path.display()))?;
    let mut writer = BufWriter::with_capacity(1024 * 1024, file);
    for &v in &spec.data {
        let q = ((v as f64) * inv_scale)
            .round()
            .clamp(i32::MIN as f64, i32::MAX as f64) as i32;
        writer
            .write_all(&q.to_le_bytes())
            .map_err(|e| format!("failed to write 3rrr: {e}"))?;
    }
    writer
        .flush()
        .map_err(|e| format!("failed to flush 3rrr: {e}"))
}

// ============================================================================
// NMRPipe .ft2 / .ft3 reader & writer (512-float 2048-byte header)
// ============================================================================

const PIPE_HEADER_FLOATS: usize = 512;
const PIPE_HEADER_BYTES: usize = 2048;

// Parameter slot indices for F2 (slot 0), F1 (slot 1), F3 (slot 2), F4 (slot 3)
const PIPE_SW_IDX: [usize; 4] = [100, 229, 11, 29];
const PIPE_ORIG_IDX: [usize; 4] = [101, 249, 12, 30];
const PIPE_OBS_IDX: [usize; 4] = [119, 218, 10, 28];
const PIPE_LABEL_IDX: [usize; 4] = [16, 18, 20, 22];

fn decode_pipe_header(bytes: &[u8]) -> Result<(Vec<f32>, bool), String> {
    if bytes.len() < PIPE_HEADER_BYTES {
        return Err("NMRPipe file shorter than 2048-byte header".to_string());
    }
    let order_le = f32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let order_be = f32::from_be_bytes(bytes[8..12].try_into().unwrap());
    let big_endian = if (order_le - 2.345).abs() < 1e-2 {
        false
    } else if (order_be - 2.345).abs() < 1e-2 {
        true
    } else {
        return Err(format!(
            "unrecognized NMRPipe byte-order magic (le={order_le}, be={order_be})"
        ));
    };

    let mut hdr = Vec::with_capacity(PIPE_HEADER_FLOATS);
    for chunk in bytes[..PIPE_HEADER_BYTES].chunks_exact(4) {
        let arr: [u8; 4] = chunk.try_into().unwrap();
        hdr.push(if big_endian {
            f32::from_be_bytes(arr)
        } else {
            f32::from_le_bytes(arr)
        });
    }
    Ok((hdr, big_endian))
}

fn pipe_label(raw_header: &[u8], slot: usize) -> String {
    let start = PIPE_LABEL_IDX[slot] * 4;
    let slice = &raw_header[start..start + 8];
    let end = slice.iter().position(|&b| b == 0).unwrap_or(8);
    let s = String::from_utf8_lossy(&slice[..end]).trim().to_string();
    if s.is_empty() {
        format!("F{}", slot + 1)
    } else {
        s
    }
}

fn pipe_axis(hdr: &[f32], raw_header: &[u8], slot: usize, size: usize) -> AxisPpm {
    let sw_hz = (hdr[PIPE_SW_IDX[slot]] as f64).max(1e-3);
    let orig_hz = hdr[PIPE_ORIG_IDX[slot]] as f64;
    let obs_mhz = (hdr[PIPE_OBS_IDX[slot]] as f64).max(1e-3);
    let n = size.max(1) as f64;
    // In NMRPipe, ORIG is the frequency in Hz at the last point (size - 1).
    let first_hz = orig_hz + sw_hz * ((n - 1.0) / n);
    let first_ppm = first_hz / obs_mhz;
    let step_ppm = -sw_hz / (obs_mhz * n);
    AxisPpm {
        label: pipe_label(raw_header, slot),
        size,
        first_ppm,
        step_ppm,
        obs_mhz,
    }
}

/// Validate a header-stored NMRPipe size/count float (finite, non-negative, integral within
/// tolerance, `<= MAX_SPECTRUM_POINTS`) BEFORE casting to `usize`. `0` maps to `1` (legacy).
fn pipe_dim_from_header(what: &str, v: f32) -> Result<usize, String> {
    if !v.is_finite() {
        return Err(format!("NMRPipe {what} is not finite ({v})"));
    }
    if v < 0.0 {
        return Err(format!("NMRPipe {what} is negative ({v})"));
    }
    let r = (v as f64).round();
    if r > MAX_SPECTRUM_POINTS as f64 {
        return Err(format!(
            "NMRPipe {what}={v} exceeds the {MAX_SPECTRUM_POINTS}-point loader cap"
        ));
    }
    Ok((r as usize).max(1))
}

fn pipe_slot_for_dim(hdr: &[f32], dim_idx: usize) -> usize {
    let v = hdr[24 + dim_idx].round() as isize;
    // NMRPipe FDDIMORDER stores 1-based parameter codes where 2->F2(slot 0), 1->F1(slot 1), 3->F3(slot 2), 4->F4(slot 3)
    match v {
        2 => 0,
        1 => 1,
        3 => 2,
        4 => 3,
        _ => dim_idx.min(3),
    }
}

/// Refuse to slurp an NMRPipe file larger than header + `MAX_SPECTRUM_POINTS` floats.
fn precheck_pipe_file_len(p: &Path) -> Result<(), String> {
    let len = fs::metadata(p)
        .map_err(|e| format!("failed to stat {}: {e}", p.display()))?
        .len();
    let max = MAX_SPECTRUM_POINTS
        .saturating_mul(4)
        .saturating_add(PIPE_HEADER_BYTES as u64);
    if len > max {
        return Err(format!(
            "NMRPipe file {} is {len} bytes, above the {max}-byte loader cap",
            p.display()
        ));
    }
    Ok(())
}

/// Decode an NMRPipe 2D spectrum (`.ft2` / `.dat`) directly from an in-memory byte slice.
pub fn read_nmrpipe_2d_from_bytes(name: &str, bytes: &[u8]) -> Result<Spectrum2D, String> {
    let (hdr, big_endian) = decode_pipe_header(bytes)?;

    let nx = pipe_dim_from_header("FDSIZE", hdr[99])?;
    let ny = pipe_dim_from_header("FDSPECNUM", hdr[219])?;
    let slot_x = pipe_slot_for_dim(&hdr, 0);
    let slot_y = pipe_slot_for_dim(&hdr, 1);

    let axis_x = pipe_axis(&hdr, &bytes[..PIPE_HEADER_BYTES], slot_x, nx);
    let axis_y = pipe_axis(&hdr, &bytes[..PIPE_HEADER_BYTES], slot_y, ny);

    let expected = checked_points("NMRPipe 2D", &[nx, ny])?;
    let body = &bytes[PIPE_HEADER_BYTES..];
    require_payload_bytes("NMRPipe 2D body", 0, expected as u64, 4, body.len() as u64)?;
    let body_bytes = expected
        .checked_mul(4)
        .ok_or_else(|| "NMRPipe 2D body byte count overflow".to_string())?;

    let mut data = Vec::with_capacity(expected);
    for chunk in body[..body_bytes].chunks_exact(4) {
        let arr: [u8; 4] = chunk.try_into().unwrap_or_default();
        data.push(if big_endian {
            f32::from_be_bytes(arr)
        } else {
            f32::from_le_bytes(arr)
        });
    }

    Ok(Spectrum2D {
        name: name.to_string(),
        axis_x,
        axis_y,
        data,
    })
}

/// Read an NMRPipe 2D spectrum (`.ft2` / `.dat`).
pub fn read_nmrpipe_2d(path: impl AsRef<Path>) -> Result<Spectrum2D, String> {
    let p = path.as_ref();
    precheck_pipe_file_len(p)?;
    let bytes = fs::read(p).map_err(|e| format!("failed to read {}: {e}", p.display()))?;
    let name = p
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("nmrpipe.ft2");
    let spec = read_nmrpipe_2d_from_bytes(name, &bytes)?;
    for w in check_spectrum2d_axis_ranges(&spec, None) {
        eprintln!("[nmr-core::spectrum warning] {}", w.message);
    }
    Ok(spec)
}

/// Write an NMRPipe 2D spectrum (`.ft2`) with complete frequency referencing.
pub fn write_nmrpipe_2d(path: impl AsRef<Path>, spec: &Spectrum2D) -> Result<(), String> {
    let mut hdr = [0.0f32; PIPE_HEADER_FLOATS];
    hdr[0] = 0.0;
    hdr[1] = f32::from_bits(0xeeee_eeee);
    hdr[2] = 2.345;
    hdr[9] = 2.0; // FDDIMCOUNT
    hdr[24] = 2.0; // dim 0 -> F2 (slot 0)
    hdr[25] = 1.0; // dim 1 -> F1 (slot 1)
    hdr[26] = 3.0;
    hdr[27] = 4.0;
    hdr[56] = 1.0; // FDQUADFLAG: real
    hdr[106] = 1.0;
    hdr[55] = 1.0;
    hdr[99] = spec.nx() as f32; // FDSIZE
    hdr[219] = spec.ny() as f32; // FDSPECNUM

    let set_slot = |hdr: &mut [f32; PIPE_HEADER_FLOATS], slot: usize, ax: &AxisPpm| {
        let n = ax.size.max(1) as f64;
        let sw_hz = ax.sw_ppm() * ax.obs_mhz;
        let last_ppm = ax.index_to_ppm(n - 1.0);
        let orig_hz = last_ppm * ax.obs_mhz;
        hdr[PIPE_SW_IDX[slot]] = sw_hz as f32;
        hdr[PIPE_ORIG_IDX[slot]] = orig_hz as f32;
        hdr[PIPE_OBS_IDX[slot]] = ax.obs_mhz as f32;
    };
    set_slot(&mut hdr, 0, &spec.axis_x);
    set_slot(&mut hdr, 1, &spec.axis_y);

    let mut bytes = Vec::with_capacity(PIPE_HEADER_BYTES + spec.data.len() * 4);
    for &w in &hdr {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    // Write 8-byte ASCII labels
    let write_label = |buf: &mut [u8], slot: usize, label: &str| {
        let start = PIPE_LABEL_IDX[slot] * 4;
        let mut raw = [0u8; 8];
        let b = label.as_bytes();
        let len = b.len().min(8);
        raw[..len].copy_from_slice(&b[..len]);
        buf[start..start + 8].copy_from_slice(&raw);
    };
    write_label(&mut bytes[..PIPE_HEADER_BYTES], 0, &spec.axis_x.label);
    write_label(&mut bytes[..PIPE_HEADER_BYTES], 1, &spec.axis_y.label);

    for &v in &spec.data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path.as_ref(), bytes)
        .map_err(|e| format!("failed to write {}: {e}", path.as_ref().display()))
}

/// Decode a single-stream NMRPipe 3D file (`.ft3`) directly from an in-memory byte slice.
pub fn read_nmrpipe_3d_from_bytes(
    name: &str,
    exp: &str,
    bytes: &[u8],
) -> Result<Spectrum3D, String> {
    let (hdr, big_endian) = decode_pipe_header(bytes)?;

    let nx = pipe_dim_from_header("FDSIZE", hdr[99])?;
    let ny = pipe_dim_from_header("FDSPECNUM", hdr[219])?;
    let nz = pipe_dim_from_header("FDF3SIZE", hdr[15])?;

    let slot_x = pipe_slot_for_dim(&hdr, 0);
    let slot_y = pipe_slot_for_dim(&hdr, 1);
    let slot_z = pipe_slot_for_dim(&hdr, 2);

    let axis_x = pipe_axis(&hdr, &bytes[..PIPE_HEADER_BYTES], slot_x, nx);
    let axis_y = pipe_axis(&hdr, &bytes[..PIPE_HEADER_BYTES], slot_y, ny);
    let axis_z = pipe_axis(&hdr, &bytes[..PIPE_HEADER_BYTES], slot_z, nz);

    let expected = checked_points("NMRPipe 3D", &[nx, ny, nz])?;
    let body = &bytes[PIPE_HEADER_BYTES..];
    require_payload_bytes("NMRPipe 3D body", 0, expected as u64, 4, body.len() as u64)?;
    let body_bytes = expected
        .checked_mul(4)
        .ok_or_else(|| "NMRPipe 3D body byte count overflow".to_string())?;

    let mut data = Vec::with_capacity(expected);
    for chunk in body[..body_bytes].chunks_exact(4) {
        let arr: [u8; 4] = chunk.try_into().unwrap_or_default();
        data.push(if big_endian {
            f32::from_be_bytes(arr)
        } else {
            f32::from_le_bytes(arr)
        });
    }

    Ok(Spectrum3D {
        name: name.to_string(),
        exp: exp.to_string(),
        axis_x,
        axis_y,
        axis_z,
        data,
    })
}

/// Read a single-stream NMRPipe 3D file (`.ft3`).
pub fn read_nmrpipe_3d(path: impl AsRef<Path>, exp: &str) -> Result<Spectrum3D, String> {
    let p = path.as_ref();
    precheck_pipe_file_len(p)?;
    let bytes = fs::read(p).map_err(|e| format!("failed to read {}: {e}", p.display()))?;
    let name = p
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("nmrpipe.ft3");
    let spec = read_nmrpipe_3d_from_bytes(name, exp, &bytes)?;
    for w in check_spectrum3d_axis_ranges(&spec, None) {
        eprintln!("[nmr-core::spectrum warning] {}", w.message);
    }
    Ok(spec)
}

/// Write a single-stream NMRPipe 3D file (`.ft3`) with complete frequency referencing.
pub fn write_nmrpipe_3d(path: impl AsRef<Path>, spec: &Spectrum3D) -> Result<(), String> {
    let p = path.as_ref();
    if let Some(parent) = p.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
        }
    }

    let mut hdr = [0.0f32; PIPE_HEADER_FLOATS];
    hdr[0] = 0.0;
    hdr[1] = f32::from_bits(0xeeee_eeee);
    hdr[2] = 2.345;
    hdr[9] = 3.0; // FDDIMCOUNT
    hdr[24] = 2.0; // dim 0 -> F2 (slot 0)
    hdr[25] = 1.0; // dim 1 -> F1 (slot 1)
    hdr[26] = 3.0; // dim 2 -> F3 (slot 2)
    hdr[27] = 4.0;
    hdr[57] = 1.0; // FDPIPEFLAG: single-stream 3D pipe
    hdr[56] = 1.0; // FDQUADFLAG: real
    hdr[106] = 1.0; // FDF2QUADFLAG: real
    hdr[55] = 1.0; // FDF1QUADFLAG: real
    hdr[51] = 1.0; // FDF3QUADFLAG: real
    hdr[99] = spec.nx() as f32; // FDSIZE
    hdr[219] = spec.ny() as f32; // FDSPECNUM
    hdr[15] = spec.nz() as f32; // FDZSIZE

    let set_slot = |hdr: &mut [f32; PIPE_HEADER_FLOATS], slot: usize, ax: &AxisPpm| {
        let n = ax.size.max(1) as f64;
        let sw_hz = ax.sw_ppm() * ax.obs_mhz;
        let last_ppm = ax.index_to_ppm(n - 1.0);
        let orig_hz = last_ppm * ax.obs_mhz;
        hdr[PIPE_SW_IDX[slot]] = sw_hz as f32;
        hdr[PIPE_ORIG_IDX[slot]] = orig_hz as f32;
        hdr[PIPE_OBS_IDX[slot]] = ax.obs_mhz as f32;
    };
    set_slot(&mut hdr, 0, &spec.axis_x);
    set_slot(&mut hdr, 1, &spec.axis_y);
    set_slot(&mut hdr, 2, &spec.axis_z);

    let mut hdr_bytes = [0u8; PIPE_HEADER_BYTES];
    for (i, &w) in hdr.iter().enumerate() {
        hdr_bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    let write_label = |buf: &mut [u8], slot: usize, label: &str| {
        let start = PIPE_LABEL_IDX[slot] * 4;
        let mut raw = [0u8; 8];
        let b = label.as_bytes();
        let len = b.len().min(8);
        raw[..len].copy_from_slice(&b[..len]);
        buf[start..start + 8].copy_from_slice(&raw);
    };
    write_label(&mut hdr_bytes, 0, &spec.axis_x.label);
    write_label(&mut hdr_bytes, 1, &spec.axis_y.label);
    write_label(&mut hdr_bytes, 2, &spec.axis_z.label);

    let file = File::create(p).map_err(|e| format!("failed to create {}: {e}", p.display()))?;
    let mut writer = BufWriter::with_capacity(1024 * 1024, file);
    writer
        .write_all(&hdr_bytes)
        .map_err(|e| format!("failed to write header to {}: {e}", p.display()))?;
    for &v in &spec.data {
        writer
            .write_all(&v.to_le_bytes())
            .map_err(|e| format!("failed to write body to {}: {e}", p.display()))?;
    }
    writer
        .flush()
        .map_err(|e| format!("failed to flush {}: {e}", p.display()))
}

// ============================================================================
// UCSF Sparky v2 .ucsf reader & writer (180-byte header + N*128-byte axis headers + BE f32 tiles)
// ============================================================================

const UCSF_FILE_HEADER_BYTES: usize = 180;
const UCSF_AXIS_HEADER_BYTES: usize = 128;
const UCSF_MAGIC_PREFIX: &[u8; 8] = b"UCSF NMR";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UcsfNuc {
    H,
    N,
    C,
}

/// Check whether an in-memory buffer starts with the UCSF NMR magic signature (`"UCSF NMR\0\0"`).
pub fn is_ucsf_bytes(bytes: &[u8]) -> bool {
    bytes.len() >= 10 && &bytes[..8] == UCSF_MAGIC_PREFIX && bytes[8] == 0
}

/// Check whether `path` is a UCSF Sparky spectrum file by sniffing its 10-byte magic header
/// (or `.ucsf` extension if unreadable).
pub fn is_ucsf_file(path: impl AsRef<Path>) -> bool {
    let p = path.as_ref();
    if p.is_dir() {
        return false;
    }
    if let Ok(mut f) = File::open(p) {
        let mut magic = [0u8; 10];
        if f.read_exact(&mut magic).is_ok() {
            return is_ucsf_bytes(&magic);
        }
    }
    p.extension().and_then(|s| s.to_str()).is_some_and(|ext| {
        ext.eq_ignore_ascii_case("ucsf")
            || ext.eq_ignore_ascii_case("usf")
            || ext.eq_ignore_ascii_case("sp2")
    })
}

fn classify_ucsf_nucleus(ax: &AxisPpm) -> UcsfNuc {
    let up = ax.label.to_ascii_uppercase();
    if up.contains('N') {
        UcsfNuc::N
    } else if up.contains('C') {
        UcsfNuc::C
    } else if up.contains('H') || (ax.max_ppm() <= 20.0 && ax.min_ppm() >= -5.0) {
        UcsfNuc::H
    } else if ax.min_ppm() >= 90.0 && ax.max_ppm() <= 150.0 && ax.sw_ppm() < 60.0 {
        UcsfNuc::N
    } else {
        UcsfNuc::C
    }
}

fn parse_ucsf_file_header(hdr: &[u8], expected_ndim: u8) -> Result<(), String> {
    if hdr.len() < UCSF_FILE_HEADER_BYTES {
        return Err(format!(
            "UCSF file shorter than {UCSF_FILE_HEADER_BYTES}-byte global header ({} bytes)",
            hdr.len()
        ));
    }
    if !is_ucsf_bytes(hdr) {
        return Err("unrecognized UCSF magic header (expected 'UCSF NMR\\0\\0')".to_string());
    }
    let ndim = hdr[10];
    if ndim != expected_ndim {
        return Err(format!(
            "UCSF dimension mismatch: file has ndim={ndim}, expected {expected_ndim}"
        ));
    }
    let ncomp = hdr[11];
    if ncomp != 1 {
        return Err(format!(
            "unsupported UCSF ncomponents={ncomp} (expected 1 for real spectrum)"
        ));
    }
    let encoding = hdr[12];
    if encoding != 0 {
        return Err(format!(
            "unsupported UCSF encoding={encoding} (expected 0 for IEEE 754 float32)"
        ));
    }
    let version = hdr[13];
    if version != 2 {
        return Err(format!(
            "unsupported UCSF format version={version} (expected 2)"
        ));
    }
    Ok(())
}

fn parse_ucsf_axis_header(ax_hdr: &[u8], axis_idx: usize) -> Result<(AxisPpm, usize), String> {
    if ax_hdr.len() < UCSF_AXIS_HEADER_BYTES {
        return Err(format!(
            "UCSF axis[{axis_idx}] header shorter than {UCSF_AXIS_HEADER_BYTES} bytes"
        ));
    }
    let nuc_slice = &ax_hdr[0..6];
    let nuc_end = nuc_slice.iter().position(|&b| b == 0).unwrap_or(6);
    let raw_label = String::from_utf8_lossy(&nuc_slice[..nuc_end])
        .trim()
        .to_string();
    let label = if raw_label.is_empty() {
        format!("W{}", axis_idx + 1)
    } else {
        raw_label
    };

    let npoints_i32 = i32::from_be_bytes(ax_hdr[8..12].try_into().unwrap());
    if npoints_i32 <= 0 {
        return Err(format!(
            "invalid UCSF axis[{axis_idx}] npoints={npoints_i32}"
        ));
    }
    let npoints = npoints_i32 as usize;

    let tile_i32 = i32::from_be_bytes(ax_hdr[16..20].try_into().unwrap());
    if tile_i32 <= 0 {
        return Err(format!(
            "invalid UCSF axis[{axis_idx}] tile_size={tile_i32}"
        ));
    }
    let tile_size = tile_i32 as usize;

    let obs_mhz = f32::from_be_bytes(ax_hdr[20..24].try_into().unwrap()) as f64;
    let sw_hz = f32::from_be_bytes(ax_hdr[24..28].try_into().unwrap()) as f64;
    let xmtr_ppm = f32::from_be_bytes(ax_hdr[28..32].try_into().unwrap()) as f64;

    if !obs_mhz.is_finite() || obs_mhz <= 0.0 {
        return Err(format!(
            "invalid UCSF axis[{axis_idx}] spectrometer_mhz={obs_mhz}"
        ));
    }
    if !sw_hz.is_finite() || sw_hz <= 0.0 {
        return Err(format!(
            "invalid UCSF axis[{axis_idx}] spectral_width_hz={sw_hz}"
        ));
    }
    if !xmtr_ppm.is_finite() {
        return Err(format!("invalid UCSF axis[{axis_idx}] xmtr_ppm={xmtr_ppm}"));
    }

    // In UCSF v2, byte offset 28..32 stores the carrier/center chemical shift (xmtr_ppm),
    // so index 0 (high-ppm edge) sits at xmtr_ppm + 0.5 * (sw_hz / obs_mhz) with step -(sw_hz / obs_mhz) / npoints.
    let sw_ppm = sw_hz / obs_mhz;
    let first_ppm = xmtr_ppm + 0.5 * sw_ppm;
    let step_ppm = -sw_ppm / (npoints as f64);

    Ok((
        AxisPpm {
            label,
            size: npoints,
            first_ppm,
            step_ppm,
            obs_mhz,
        },
        tile_size,
    ))
}

fn encode_ucsf_file_header(ndim: u8) -> [u8; UCSF_FILE_HEADER_BYTES] {
    let mut hdr = [0u8; UCSF_FILE_HEADER_BYTES];
    hdr[..8].copy_from_slice(UCSF_MAGIC_PREFIX);
    hdr[8] = 0;
    hdr[9] = 0;
    hdr[10] = ndim;
    hdr[11] = 1; // ncomponents = 1 (real)
    hdr[12] = 0; // encoding = 0 (IEEE 754 float32)
    hdr[13] = 2; // format version = 2
    let comment = b"ferric UCSF v2 spectrum";
    hdr[46..46 + comment.len()].copy_from_slice(comment);
    hdr
}

fn encode_ucsf_axis_header(ax: &AxisPpm, tile_size: usize) -> [u8; UCSF_AXIS_HEADER_BYTES] {
    let mut buf = [0u8; UCSF_AXIS_HEADER_BYTES];
    let lbl_bytes = ax.label.as_bytes();
    let copy_len = lbl_bytes.len().min(5);
    buf[..copy_len].copy_from_slice(&lbl_bytes[..copy_len]);

    let npts = (ax.size.max(1)) as i32;
    let tsize = (tile_size.max(1)) as i32;
    let obs_mhz = (ax.obs_mhz.max(1e-3)) as f32;
    let sw_ppm = ax.sw_ppm();
    let sw_hz = (sw_ppm * ax.obs_mhz.max(1e-3)) as f32;
    let xmtr_ppm = (ax.first_ppm - 0.5 * sw_ppm) as f32;

    buf[8..12].copy_from_slice(&npts.to_be_bytes());
    buf[12..16].copy_from_slice(&npts.to_be_bytes());
    buf[16..20].copy_from_slice(&tsize.to_be_bytes());
    buf[20..24].copy_from_slice(&obs_mhz.to_be_bytes());
    buf[24..28].copy_from_slice(&sw_hz.to_be_bytes());
    buf[28..32].copy_from_slice(&xmtr_ppm.to_be_bytes());
    buf
}

/// Read a 2D UCSF Sparky spectrum (`.ucsf`), mapping `1H` to `axis_x` and the indirect
/// heteronucleus (`15N` / `13C`) to `axis_y`.
/// Decode a 2D UCSF Sparky spectrum (`.ucsf`) from an in-memory byte slice.
pub fn read_ucsf_2d_from_bytes(name: &str, bytes: &[u8]) -> Result<Spectrum2D, String> {
    read_ucsf_2d_from_reader(name, bytes.len() as u64, std::io::Cursor::new(bytes))
}

fn read_ucsf_2d_from_reader<R: Read>(
    name: &str,
    total_len: u64,
    mut reader: R,
) -> Result<Spectrum2D, String> {
    let mut hdr = [0u8; UCSF_FILE_HEADER_BYTES + 2 * UCSF_AXIS_HEADER_BYTES];
    reader
        .read_exact(&mut hdr)
        .map_err(|e| format!("failed to read UCSF 2D header from {name}: {e}"))?;
    parse_ucsf_file_header(&hdr[..UCSF_FILE_HEADER_BYTES], 2)?;

    let (ax0, t0) = parse_ucsf_axis_header(
        &hdr[UCSF_FILE_HEADER_BYTES..UCSF_FILE_HEADER_BYTES + UCSF_AXIS_HEADER_BYTES],
        0,
    )?;
    let (ax1, t1) =
        parse_ucsf_axis_header(&hdr[UCSF_FILE_HEADER_BYTES + UCSF_AXIS_HEADER_BYTES..], 1)?;

    let n0 = ax0.size;
    let n1 = ax1.size;
    let nt0 = n0.div_ceil(t0);
    let nt1 = n1.div_ceil(t1);

    // Checked geometry + payload verification strictly BEFORE any allocation (`v0150:P0-2`).
    let n_points = checked_points("UCSF 2D", &[n0, n1])?;
    let padded = padded_extent(n0, t0)
        .and_then(|p0| p0.checked_mul(padded_extent(n1, t1)?))
        .ok_or_else(|| format!("UCSF 2D tile payload of {name} overflows u64"))?;
    require_payload_bytes(
        "UCSF 2D",
        (UCSF_FILE_HEADER_BYTES + 2 * UCSF_AXIS_HEADER_BYTES) as u64,
        padded,
        4,
        total_len,
    )?;
    let tile_points = checked_points("UCSF 2D tile", &[t0, t1])?;
    let tile_byte_len = tile_points
        .checked_mul(4)
        .ok_or_else(|| format!("UCSF 2D tile byte size {t0}x{t1} overflows in {name}"))?;

    let nuc0 = classify_ucsf_nucleus(&ax0);
    let nuc1 = classify_ucsf_nucleus(&ax1);
    let transpose = (nuc0 == UcsfNuc::H && nuc1 != UcsfNuc::H)
        || (nuc0 == UcsfNuc::C && nuc1 == UcsfNuc::N)
        || (nuc0 == UcsfNuc::C
            && nuc1 == UcsfNuc::C
            && ax0.min_ppm() > 150.0
            && ax1.max_ppm() < 120.0);
    let (axis_x, axis_y) = if transpose { (ax0, ax1) } else { (ax1, ax0) };
    let nx = axis_x.size;
    let ny = axis_y.size;

    debug_assert_eq!(nx * ny, n_points);
    let mut data = vec![0.0f32; n_points];
    let mut tile_bytes = vec![0u8; tile_byte_len];

    for bt0 in 0..nt0 {
        let base0 = bt0 * t0;
        let valid0 = (n0 - base0).min(t0);
        for bt1 in 0..nt1 {
            let base1 = bt1 * t1;
            let valid1 = (n1 - base1).min(t1);
            reader
                .read_exact(&mut tile_bytes)
                .map_err(|e| format!("UCSF 2D tile ({bt0},{bt1}) truncated in {name}: {e}"))?;
            if !transpose {
                for l0 in 0..valid0 {
                    let gy = base0 + l0;
                    let dst_row = &mut data[gy * nx + base1..gy * nx + base1 + valid1];
                    let src_off = l0 * t1 * 4;
                    let src_slice = &tile_bytes[src_off..src_off + valid1 * 4];
                    for (dst, chunk) in dst_row.iter_mut().zip(src_slice.chunks_exact(4)) {
                        *dst = f32::from_be_bytes(chunk.try_into().unwrap_or_default());
                    }
                }
            } else {
                for l0 in 0..valid0 {
                    let gx = base0 + l0;
                    let src_off = l0 * t1 * 4;
                    let src_slice = &tile_bytes[src_off..src_off + valid1 * 4];
                    for (l1, chunk) in src_slice.chunks_exact(4).enumerate() {
                        let gy = base1 + l1;
                        data[gy * nx + gx] =
                            f32::from_be_bytes(chunk.try_into().unwrap_or_default());
                    }
                }
            }
        }
    }

    Ok(Spectrum2D {
        name: name.to_string(),
        axis_x,
        axis_y,
        data,
    })
}

pub fn read_ucsf_2d(path: impl AsRef<Path>) -> Result<Spectrum2D, String> {
    let p = path.as_ref();
    let file = File::open(p).map_err(|e| format!("failed to open {}: {e}", p.display()))?;
    let total_len = file
        .metadata()
        .map_err(|e| format!("failed to stat {}: {e}", p.display()))?
        .len();
    let reader = BufReader::with_capacity(256 * 1024, file);
    let name = p
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("spectrum.ucsf");
    let spec = read_ucsf_2d_from_reader(name, total_len, reader)?;
    for w in check_spectrum2d_axis_ranges(&spec, None) {
        eprintln!("[nmr-core::spectrum warning] {}", w.message);
    }
    Ok(spec)
}

/// Write a 2D UCSF Sparky spectrum (`.ucsf`) using standard tile sizes (`64 x 256` capped to axis size).
pub fn write_ucsf_2d(path: impl AsRef<Path>, spec: &Spectrum2D) -> Result<(), String> {
    let ty = spec.ny().clamp(1, 64);
    let tx = spec.nx().clamp(1, 256);
    write_ucsf_2d_tiled(path, spec, ty, tx)
}

/// Write a 2D UCSF Sparky spectrum (`.ucsf`) with explicit `(tile_y, tile_x)` dimensions,
/// zero-padding partial boundary tiles per the UCSF v2 format specification.
pub fn write_ucsf_2d_tiled(
    path: impl AsRef<Path>,
    spec: &Spectrum2D,
    tile_y: usize,
    tile_x: usize,
) -> Result<(), String> {
    let p = path.as_ref();
    let file = File::create(p).map_err(|e| format!("failed to create {}: {e}", p.display()))?;
    let mut writer = BufWriter::with_capacity(256 * 1024, file);

    let t0 = tile_y.max(1);
    let t1 = tile_x.max(1);
    writer
        .write_all(&encode_ucsf_file_header(2))
        .map_err(|e| format!("write error {}: {e}", p.display()))?;
    // UCSF convention: axis[0] = indirect (axis_y), axis[1] = direct (axis_x)
    writer
        .write_all(&encode_ucsf_axis_header(&spec.axis_y, t0))
        .map_err(|e| format!("write error {}: {e}", p.display()))?;
    writer
        .write_all(&encode_ucsf_axis_header(&spec.axis_x, t1))
        .map_err(|e| format!("write error {}: {e}", p.display()))?;

    let ny = spec.ny();
    let nx = spec.nx();
    let nt0 = ny.div_ceil(t0);
    let nt1 = nx.div_ceil(t1);
    let mut tile_bytes = vec![0u8; t0 * t1 * 4];

    for bt0 in 0..nt0 {
        let base0 = bt0 * t0;
        for bt1 in 0..nt1 {
            let base1 = bt1 * t1;
            tile_bytes.fill(0);
            let valid0 = (ny.saturating_sub(base0)).min(t0);
            let valid1 = (nx.saturating_sub(base1)).min(t1);
            for l0 in 0..valid0 {
                let gy = base0 + l0;
                let row_off = l0 * t1 * 4;
                for l1 in 0..valid1 {
                    let gx = base1 + l1;
                    let val = spec.data[gy * nx + gx];
                    let dst = row_off + l1 * 4;
                    tile_bytes[dst..dst + 4].copy_from_slice(&val.to_be_bytes());
                }
            }
            writer
                .write_all(&tile_bytes)
                .map_err(|e| format!("write error {}: {e}", p.display()))?;
        }
    }
    writer
        .flush()
        .map_err(|e| format!("flush error {}: {e}", p.display()))
}

fn choose_ucsf_3d_axis_perm(axes: &[AxisPpm; 3]) -> (usize, usize, usize) {
    let nucs = [
        classify_ucsf_nucleus(&axes[0]),
        classify_ucsf_nucleus(&axes[1]),
        classify_ucsf_nucleus(&axes[2]),
    ];
    let h_dims: Vec<usize> = (0..3).filter(|&i| nucs[i] == UcsfNuc::H).collect();
    let n_dims: Vec<usize> = (0..3).filter(|&i| nucs[i] == UcsfNuc::N).collect();
    let c_dims: Vec<usize> = (0..3).filter(|&i| nucs[i] == UcsfNuc::C).collect();

    if h_dims.len() == 1 && n_dims.len() == 1 && c_dims.len() == 1 {
        // Triple-resonance (1H, 15N, 13C) -> Spectrum3D(X=1H, Y=15N, Z=13C)
        (h_dims[0], n_dims[0], c_dims[0])
    } else if h_dims.len() == 2 && (n_dims.len() == 1 || c_dims.len() == 1) {
        // 3D NOESY / HCCCONH / HCCH-TOCSY / HN(CA)HA / HBHA(CO)NH -> X = direct 1H (amide / highest axis), Y = heavy (15N/13C), Z = indirect 1H
        let heavy = if n_dims.len() == 1 {
            n_dims[0]
        } else {
            c_dims[0]
        };
        let d_lo = *h_dims.iter().min().unwrap();
        let d_hi = *h_dims.iter().max().unwrap();
        let is_aliphatic_band = |ax: &AxisPpm| -> bool {
            let (lo, hi) = (ax.min_ppm(), ax.max_ppm());
            lo >= -2.5 && hi <= 7.2 && lo <= 3.5
        };
        let is_amide_band = |ax: &AxisPpm| -> bool {
            let (lo, hi) = (ax.min_ppm(), ax.max_ppm());
            hi >= 8.2 && lo >= 3.8
        };
        let (x_dim, z_dim) = if is_amide_band(&axes[d_lo]) && is_aliphatic_band(&axes[d_hi]) {
            (d_lo, d_hi)
        } else {
            (d_hi, d_lo)
        };
        (x_dim, heavy, z_dim)
    } else if h_dims.len() == 1 {
        // One 1H axis + two heavy axes (e.g. CCCONH or custom 3D) -> X = 1H, Y/Z preserve indirect order
        let x_dim = h_dims[0];
        let others: Vec<usize> = (0..3).filter(|&i| i != x_dim).collect();
        (x_dim, others[1], others[0])
    } else {
        (2, 1, 0)
    }
}

/// Read a 3D UCSF Sparky spectrum (`.ucsf`), assembling big-endian `f32` tiles (including
/// zero-padded partial boundary tiles) and ordering dimensions into `Spectrum3D(X=1H, Y=15N, Z=13C)`.
/// Decode a 3D UCSF Sparky spectrum (`.ucsf`) from an in-memory byte slice.
pub fn read_ucsf_3d_from_bytes(name: &str, exp: &str, bytes: &[u8]) -> Result<Spectrum3D, String> {
    read_ucsf_3d_from_reader(name, exp, bytes.len() as u64, std::io::Cursor::new(bytes))
}

fn read_ucsf_3d_from_reader<R: Read>(
    name: &str,
    exp: &str,
    total_len: u64,
    mut reader: R,
) -> Result<Spectrum3D, String> {
    let mut hdr = [0u8; UCSF_FILE_HEADER_BYTES + 3 * UCSF_AXIS_HEADER_BYTES];
    reader
        .read_exact(&mut hdr)
        .map_err(|e| format!("failed to read UCSF 3D header from {name}: {e}"))?;
    parse_ucsf_file_header(&hdr[..UCSF_FILE_HEADER_BYTES], 3)?;

    let (ax0, t0) = parse_ucsf_axis_header(
        &hdr[UCSF_FILE_HEADER_BYTES..UCSF_FILE_HEADER_BYTES + UCSF_AXIS_HEADER_BYTES],
        0,
    )?;
    let (ax1, t1) = parse_ucsf_axis_header(
        &hdr[UCSF_FILE_HEADER_BYTES + UCSF_AXIS_HEADER_BYTES
            ..UCSF_FILE_HEADER_BYTES + 2 * UCSF_AXIS_HEADER_BYTES],
        1,
    )?;
    let (ax2, t2) = parse_ucsf_axis_header(
        &hdr[UCSF_FILE_HEADER_BYTES + 2 * UCSF_AXIS_HEADER_BYTES..],
        2,
    )?;

    let raw_axes = [ax0, ax1, ax2];
    let (x_dim, y_dim, z_dim) = choose_ucsf_3d_axis_perm(&raw_axes);
    let axis_x = raw_axes[x_dim].clone();
    let axis_y = raw_axes[y_dim].clone();
    let axis_z = raw_axes[z_dim].clone();

    let (n0, n1, n2) = (raw_axes[0].size, raw_axes[1].size, raw_axes[2].size);
    let (nt0, nt1, nt2) = (n0.div_ceil(t0), n1.div_ceil(t1), n2.div_ceil(t2));
    let (nx, ny, nz) = (axis_x.size, axis_y.size, axis_z.size);

    // Checked geometry + payload verification strictly BEFORE any allocation (`20.W1:P2-6`).
    let n_points = checked_points("UCSF 3D", &[n0, n1, n2])?;
    let padded = padded_extent(n0, t0)
        .and_then(|p0| p0.checked_mul(padded_extent(n1, t1)?))
        .and_then(|p01| p01.checked_mul(padded_extent(n2, t2)?))
        .ok_or_else(|| format!("UCSF 3D tile payload of {name} overflows u64"))?;
    require_payload_bytes(
        "UCSF 3D",
        (UCSF_FILE_HEADER_BYTES + 3 * UCSF_AXIS_HEADER_BYTES) as u64,
        padded,
        4,
        total_len,
    )?;
    let tile_points = checked_points("UCSF 3D tile", &[t0, t1, t2])?;
    let tile_byte_len = tile_points
        .checked_mul(4)
        .ok_or_else(|| format!("UCSF 3D tile byte size {t0}x{t1}x{t2} overflows in {name}"))?;
    debug_assert_eq!(nx * ny * nz, n_points);

    let mut data = vec![0.0f32; n_points];
    let mut tile_bytes = vec![0u8; tile_byte_len];
    let direct_zyx = (x_dim, y_dim, z_dim) == (2, 1, 0);

    for bt0 in 0..nt0 {
        let base0 = bt0 * t0;
        let valid0 = (n0 - base0).min(t0);
        for bt1 in 0..nt1 {
            let base1 = bt1 * t1;
            let valid1 = (n1 - base1).min(t1);
            for bt2 in 0..nt2 {
                let base2 = bt2 * t2;
                let valid2 = (n2 - base2).min(t2);
                reader.read_exact(&mut tile_bytes).map_err(|e| {
                    format!("UCSF 3D tile ({bt0},{bt1},{bt2}) truncated in {name}: {e}")
                })?;

                if direct_zyx {
                    for l0 in 0..valid0 {
                        let gz = base0 + l0;
                        for l1 in 0..valid1 {
                            let gy = base1 + l1;
                            let dst_start = (gz * ny + gy) * nx + base2;
                            let dst_row = &mut data[dst_start..dst_start + valid2];
                            let src_off = (l0 * t1 + l1) * t2 * 4;
                            let src_slice = &tile_bytes[src_off..src_off + valid2 * 4];
                            for (dst, chunk) in dst_row.iter_mut().zip(src_slice.chunks_exact(4)) {
                                *dst = f32::from_be_bytes(chunk.try_into().unwrap_or_default());
                            }
                        }
                    }
                } else {
                    for l0 in 0..valid0 {
                        let g0 = base0 + l0;
                        for l1 in 0..valid1 {
                            let g1 = base1 + l1;
                            let src_off = (l0 * t1 + l1) * t2 * 4;
                            let src_slice = &tile_bytes[src_off..src_off + valid2 * 4];
                            for (l2, chunk) in src_slice.chunks_exact(4).enumerate() {
                                let coords = [g0, g1, base2 + l2];
                                let gx = coords[x_dim];
                                let gy = coords[y_dim];
                                let gz = coords[z_dim];
                                data[(gz * ny + gy) * nx + gx] =
                                    f32::from_be_bytes(chunk.try_into().unwrap_or_default());
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(Spectrum3D {
        name: name.to_string(),
        exp: exp.to_string(),
        axis_x,
        axis_y,
        axis_z,
        data,
    })
}

pub fn read_ucsf_3d(path: impl AsRef<Path>, exp: &str) -> Result<Spectrum3D, String> {
    let p = path.as_ref();
    let file = File::open(p).map_err(|e| format!("failed to open {}: {e}", p.display()))?;
    let total_len = file
        .metadata()
        .map_err(|e| format!("failed to stat {}: {e}", p.display()))?
        .len();
    let reader = BufReader::with_capacity(1024 * 1024, file);
    let name = p
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("spectrum3d.ucsf");
    let spec = read_ucsf_3d_from_reader(name, exp, total_len, reader)?;
    for w in check_spectrum3d_axis_ranges(&spec, None) {
        eprintln!("[nmr-core::spectrum warning] {}", w.message);
    }
    Ok(spec)
}

/// Write a 3D UCSF Sparky spectrum (`.ucsf`) using standard tile sizes (`32 x 8 x 128` capped to axis size).
pub fn write_ucsf_3d(path: impl AsRef<Path>, spec: &Spectrum3D) -> Result<(), String> {
    let tz = spec.nz().clamp(1, 32);
    let ty = spec.ny().clamp(1, 8);
    let tx = spec.nx().clamp(1, 128);
    write_ucsf_3d_tiled(path, spec, tz, ty, tx)
}

/// Write a 3D UCSF Sparky spectrum (`.ucsf`) with explicit `(tile_z, tile_y, tile_x)` dimensions,
/// zero-padding partial boundary tiles per the UCSF v2 format specification.
pub fn write_ucsf_3d_tiled(
    path: impl AsRef<Path>,
    spec: &Spectrum3D,
    tile_z: usize,
    tile_y: usize,
    tile_x: usize,
) -> Result<(), String> {
    let p = path.as_ref();
    let file = File::create(p).map_err(|e| format!("failed to create {}: {e}", p.display()))?;
    let mut writer = BufWriter::with_capacity(1024 * 1024, file);

    let (t0, t1, t2) = (tile_z.max(1), tile_y.max(1), tile_x.max(1));
    writer
        .write_all(&encode_ucsf_file_header(3))
        .map_err(|e| format!("write error {}: {e}", p.display()))?;
    // UCSF convention: axis[0] = Z (13C), axis[1] = Y (15N), axis[2] = X (1H)
    writer
        .write_all(&encode_ucsf_axis_header(&spec.axis_z, t0))
        .map_err(|e| format!("write error {}: {e}", p.display()))?;
    writer
        .write_all(&encode_ucsf_axis_header(&spec.axis_y, t1))
        .map_err(|e| format!("write error {}: {e}", p.display()))?;
    writer
        .write_all(&encode_ucsf_axis_header(&spec.axis_x, t2))
        .map_err(|e| format!("write error {}: {e}", p.display()))?;

    let (nz, ny, nx) = (spec.nz(), spec.ny(), spec.nx());
    let (nt0, nt1, nt2) = (nz.div_ceil(t0), ny.div_ceil(t1), nx.div_ceil(t2));
    let mut tile_bytes = vec![0u8; t0 * t1 * t2 * 4];

    for bt0 in 0..nt0 {
        let base0 = bt0 * t0;
        let valid0 = (nz.saturating_sub(base0)).min(t0);
        for bt1 in 0..nt1 {
            let base1 = bt1 * t1;
            let valid1 = (ny.saturating_sub(base1)).min(t1);
            for bt2 in 0..nt2 {
                let base2 = bt2 * t2;
                let valid2 = (nx.saturating_sub(base2)).min(t2);
                tile_bytes.fill(0);
                for l0 in 0..valid0 {
                    let gz = base0 + l0;
                    for l1 in 0..valid1 {
                        let gy = base1 + l1;
                        let dst_row_off = (l0 * t1 + l1) * t2 * 4;
                        let src_row_off = (gz * ny + gy) * nx + base2;
                        for l2 in 0..valid2 {
                            let val = spec.data[src_row_off + l2];
                            let dst = dst_row_off + l2 * 4;
                            tile_bytes[dst..dst + 4].copy_from_slice(&val.to_be_bytes());
                        }
                    }
                }
                writer
                    .write_all(&tile_bytes)
                    .map_err(|e| format!("write error {}: {e}", p.display()))?;
            }
        }
    }
    writer
        .flush()
        .map_err(|e| format!("flush error {}: {e}", p.display()))
}

// ============================================================================
// Processed axis chemical-shift window sanity checking (`RD-9`)
// ============================================================================

/// Expected chemical-shift window (in ppm) for a spectral axis in a specific experiment class.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AxisShiftWindow {
    pub min_ppm: f64,
    pub max_ppm: f64,
    pub label: &'static str,
}

/// Diagnostic warning emitted when a processed spectral axis misses its expected chemical-shift window.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AxisRangeWarning {
    pub axis_label: String,
    pub nucleus: String,
    pub observed_min_ppm: f64,
    pub observed_max_ppm: f64,
    pub expected_min_ppm: f64,
    pub expected_max_ppm: f64,
    pub expected_label: String,
    pub miss_ppm: f64,
    pub message: String,
}

fn canonical_sanity_nucleus(raw: &str) -> &'static str {
    let up = raw
        .trim()
        .trim_matches(|c| c == '<' || c == '>')
        .to_ascii_uppercase();
    if up == "1H" || up == "H1" || up == "H" || up == "HN" || up.starts_with("1H") {
        "1H"
    } else if up == "15N" || up == "N15" || up == "N" || up == "NH" || up.starts_with("15N") {
        "15N"
    } else if up == "13C"
        || up == "C13"
        || up == "C"
        || up == "CA"
        || up == "CB"
        || up == "CAB"
        || up == "CO"
        || up == "C'"
        || up.starts_with("13C")
    {
        "13C"
    } else {
        ""
    }
}

/// Return the expected processed chemical-shift window for `(axis_index, nucleus)` given
/// the experiment/class name (`PulseSequenceClass::as_str()`, `canonical_solver_exp()`, or `Spectrum3D.exp`).
pub fn expected_axis_shift_window(
    exp_or_class: &str,
    axis_index: usize,
    total_axes: usize,
    nucleus: &str,
) -> Option<AxisShiftWindow> {
    let nuc = canonical_sanity_nucleus(nucleus);
    let key: String = exp_or_class
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_uppercase())
        .collect();

    match nuc {
        "1H" => {
            if matches!(
                key.as_str(),
                "N15HSQC"
                    | "HSQC"
                    | "C13HSQC"
                    | "C13HMQC"
                    | "HNCO"
                    | "HNCACO"
                    | "HNCACONH"
                    | "HNCOCANH"
                    | "HNN"
                    | "HNCA"
                    | "HNCOCA"
                    | "HNCACB"
                    | "CBCACONH"
                    | "HNCAHA"
                    | "HBHACONH"
                    | "CCCONH"
                    | "HCCCONH"
                    | "HCCHTOCSY"
                    | "N15NOESY"
                    | "C13NOESY"
                    | "RELAXR1"
                    | "RELAXR2"
                    | "HETNOE"
                    | "CPMG"
                    | "CEST"
            ) {
                Some(AxisShiftWindow {
                    min_ppm: -2.0,
                    max_ppm: 16.0,
                    label: "1H",
                })
            } else {
                None
            }
        }
        "15N" => {
            if matches!(
                key.as_str(),
                "N15HSQC"
                    | "HSQC"
                    | "HNCO"
                    | "HNCACO"
                    | "HNCACONH"
                    | "HNCOCANH"
                    | "HNN"
                    | "HNCA"
                    | "HNCOCA"
                    | "HNCACB"
                    | "CBCACONH"
                    | "HNCAHA"
                    | "HBHACONH"
                    | "CCCONH"
                    | "HCCCONH"
                    | "N15NOESY"
                    | "CON2D"
                    | "CON"
                    | "CASCACON2D"
                    | "CASCANCO2D"
                    | "CANCO3D"
                    | "CANCO"
                    | "CBCACO3D"
                    | "CBCACON"
                    | "CBCACO"
                    | "CBCANCO"
                    | "HNCACON3D"
                    | "HNCACON"
                    | "CCCON3D"
                    | "CCCON"
                    | "HCCCON"
                    | "CACOCON"
                    | "NCACO"
                    | "NCACO3D"
                    | "RELAXR1"
                    | "RELAXR2"
                    | "HETNOE"
                    | "CPMG"
                    | "CEST"
            ) {
                Some(AxisShiftWindow {
                    min_ppm: 95.0,
                    max_ppm: 145.0,
                    label: "amide 15N",
                })
            } else {
                None
            }
        }
        "13C" => match key.as_str() {
            "HNCO" | "HNCACO" | "CON2D" | "CON" | "CASCACON2D" | "CASCANCO2D" | "HNCACON3D"
            | "HNCACON" => Some(AxisShiftWindow {
                min_ppm: 165.0,
                max_ppm: 185.0,
                label: "carbonyl 13C'",
            }),
            "HNCA" | "HNCOCA" | "HNCACB" | "CBCACONH" | "CCCONH" | "HCCCONH" | "HCCHTOCSY"
            | "C13HMQC" => Some(AxisShiftWindow {
                min_ppm: -5.0,
                max_ppm: 90.0,
                label: "aliphatic 13C",
            }),
            "C13HSQC" | "C13NOESY" => Some(AxisShiftWindow {
                min_ppm: -5.0,
                max_ppm: 150.0,
                label: "13C aliphatic/aromatic",
            }),
            "CACO2D" | "CACO" | "CANCO3D" | "CANCO" | "CBCACO3D" | "CBCACON" | "CBCACO"
            | "CBCANCO" | "CCCON3D" | "CCCON" | "HCCCON" | "CACOCON" | "NCACO" | "NCACO3D" => {
                if total_axes >= 2 && axis_index == 0 {
                    Some(AxisShiftWindow {
                        min_ppm: 165.0,
                        max_ppm: 185.0,
                        label: "carbonyl 13C'",
                    })
                } else {
                    Some(AxisShiftWindow {
                        min_ppm: -5.0,
                        max_ppm: 90.0,
                        label: "aliphatic 13C",
                    })
                }
            }
            _ => None,
        },
        _ => None,
    }
}

/// Check a single processed spectral axis range `[obs_min_ppm, obs_max_ppm]` against the
/// expected window for `(exp_or_class, axis_index, total_axes, nucleus)`.
///
/// Emits a warning whenever coordinates are non-finite / corrupt, when overlap with
/// `[expected.min_ppm, expected.max_ppm]` is `< 50%` of the observed axis span, or when the
/// observed axis center lies outside `[expected.min_ppm, expected.max_ppm]`, suggesting an
/// `SR`/`SF` referencing check.
#[allow(clippy::too_many_arguments)]
pub fn check_axis_shift_window(
    axis_index: usize,
    total_axes: usize,
    axis_label: &str,
    nucleus: &str,
    obs_min_ppm: f64,
    obs_max_ppm: f64,
    exp_or_class: &str,
    sf_equals_bf: Option<bool>,
) -> Option<AxisRangeWarning> {
    let expected = expected_axis_shift_window(exp_or_class, axis_index, total_axes, nucleus)?;
    let (obs_min, obs_max) = if obs_min_ppm <= obs_max_ppm {
        (obs_min_ppm, obs_max_ppm)
    } else {
        (obs_max_ppm, obs_min_ppm)
    };
    let width = obs_max - obs_min;
    if !obs_min.is_finite()
        || !obs_max.is_finite()
        || width <= 0.0
        || width > 500.0
        || obs_min.abs() > 1000.0
        || obs_max.abs() > 1000.0
    {
        return Some(AxisRangeWarning {
            axis_label: axis_label.to_string(),
            nucleus: nucleus.to_string(),
            observed_min_ppm: obs_min,
            observed_max_ppm: obs_max,
            expected_min_ppm: expected.min_ppm,
            expected_max_ppm: expected.max_ppm,
            expected_label: expected.label.to_string(),
            miss_ppm: f64::INFINITY,
            message: format!(
                "processed {axis_label} ({nucleus}) scale [{obs_min:.3}..{obs_max:.3} ppm] is invalid or corrupt vs expected {} window [{:.0}..{:.0} ppm] (check SF/SR/OFFSET referencing parameters)",
                expected.label, expected.min_ppm, expected.max_ppm
            ),
        });
    }

    let gap = if obs_max < expected.min_ppm {
        expected.min_ppm - obs_max
    } else if obs_min > expected.max_ppm {
        obs_min - expected.max_ppm
    } else {
        0.0
    };
    let overlap = (obs_max.min(expected.max_ppm) - obs_min.max(expected.min_ppm)).max(0.0);
    let expected_width = (expected.max_ppm - expected.min_ppm).max(1e-9);
    let center = 0.5 * (obs_min + obs_max);
    let center_outside = center < expected.min_ppm || center > expected.max_ppm;
    let low_overlap = overlap < 0.5 * width.min(expected_width);
    if low_overlap || center_outside {
        let ref_hint = if sf_equals_bf == Some(true) {
            "SF == BF with unadjusted carrier offset; likely missing SR/SF referencing error"
        } else {
            "likely SR/SF referencing or carrier offset error"
        };
        let (miss_ppm, message) = if gap > 0.0 {
            (
                gap,
                format!(
                    "processed {axis_label} ({nucleus}) window [{obs_min:.1}..{obs_max:.1} ppm] misses expected {} window [{:.0}..{:.0} ppm] by {gap:.1} ppm ({ref_hint})",
                    expected.label, expected.min_ppm, expected.max_ppm
                ),
            )
        } else {
            let center_miss = if center < expected.min_ppm {
                expected.min_ppm - center
            } else if center > expected.max_ppm {
                center - expected.max_ppm
            } else {
                0.0
            };
            let overlap_pct = (overlap / width.max(1e-9)) * 100.0;
            (
                center_miss.max(width - overlap),
                format!(
                    "processed {axis_label} ({nucleus}) window [{obs_min:.1}..{obs_max:.1} ppm] (center {center:.1} ppm, overlap {overlap_pct:.0}%) is misaligned with expected {} window [{:.0}..{:.0} ppm] ({ref_hint})",
                    expected.label, expected.min_ppm, expected.max_ppm
                ),
            )
        };
        return Some(AxisRangeWarning {
            axis_label: axis_label.to_string(),
            nucleus: nucleus.to_string(),
            observed_min_ppm: obs_min,
            observed_max_ppm: obs_max,
            expected_min_ppm: expected.min_ppm,
            expected_max_ppm: expected.max_ppm,
            expected_label: expected.label.to_string(),
            miss_ppm,
            message,
        });
    }
    None
}

/// Check all axes of a processed [`Spectrum2D`] against expected shift windows (`exp_or_class`
/// defaults to `spec.name` when `None`).
pub fn check_spectrum2d_axis_ranges(
    spec: &Spectrum2D,
    exp_or_class: Option<&str>,
) -> Vec<AxisRangeWarning> {
    let cls = exp_or_class.unwrap_or(&spec.name);
    let axes = [(&spec.axis_x, "X/F2"), (&spec.axis_y, "Y/F1")];
    axes.into_iter()
        .enumerate()
        .filter_map(|(idx, (ax, fallback))| {
            let lbl = if ax.label.is_empty() {
                fallback
            } else {
                ax.label.as_str()
            };
            check_axis_shift_window(
                idx,
                2,
                lbl,
                &ax.label,
                ax.min_ppm(),
                ax.max_ppm(),
                cls,
                None,
            )
        })
        .collect()
}

/// Check all axes of a processed [`Spectrum3D`] against expected shift windows (`exp_or_class`
/// defaults to `spec.exp` when `None`).
pub fn check_spectrum3d_axis_ranges(
    spec: &Spectrum3D,
    exp_or_class: Option<&str>,
) -> Vec<AxisRangeWarning> {
    let cls = exp_or_class.unwrap_or(&spec.exp);
    let axes = [
        (&spec.axis_x, "X/F3"),
        (&spec.axis_y, "Y/F2"),
        (&spec.axis_z, "Z/F1"),
    ];
    axes.into_iter()
        .enumerate()
        .filter_map(|(idx, (ax, fallback))| {
            let lbl = if ax.label.is_empty() {
                fallback
            } else {
                ax.label.as_str()
            };
            check_axis_shift_window(
                idx,
                3,
                lbl,
                &ax.label,
                ax.min_ppm(),
                ax.max_ppm(),
                cls,
                None,
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use std::process;

    #[test]
    fn test_ucsf_permuted_axis_orders_and_partial_tiles() {
        let dir = env::temp_dir().join(format!("nmr_ucsf_perm_test_{}", process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // 1. 2D UCSF stored in transposed order: axis[0] = 1H (nx=13, t0=5), axis[1] = 15N (ny=9, t1=4)
        let ax_h = AxisPpm::from_bounds("1H", 13, 10.2, 6.0, 600.13);
        let ax_n = AxisPpm::from_bounds("15N", 9, 130.0, 106.0, 60.81);
        let (t0, t1) = (5usize, 4usize);
        let p2 = dir.join("transposed_2d.ucsf");
        {
            let mut f = File::create(&p2).unwrap();
            f.write_all(&encode_ucsf_file_header(2)).unwrap();
            f.write_all(&encode_ucsf_axis_header(&ax_h, t0)).unwrap();
            f.write_all(&encode_ucsf_axis_header(&ax_n, t1)).unwrap();
            let nt0 = ax_h.size.div_ceil(t0);
            let nt1 = ax_n.size.div_ceil(t1);
            for bt0 in 0..nt0 {
                for bt1 in 0..nt1 {
                    let mut tile = vec![0u8; t0 * t1 * 4];
                    for l0 in 0..t0 {
                        let gx = bt0 * t0 + l0;
                        for l1 in 0..t1 {
                            let gy = bt1 * t1 + l1;
                            let val = if gx < ax_h.size && gy < ax_n.size {
                                (gy * 100 + gx + 1) as f32
                            } else {
                                -999.0 // boundary padding sentinel must be ignored by reader
                            };
                            let off = (l0 * t1 + l1) * 4;
                            tile[off..off + 4].copy_from_slice(&val.to_be_bytes());
                        }
                    }
                    f.write_all(&tile).unwrap();
                }
            }
        }
        assert!(is_ucsf_file(&p2));
        let s2 = read_ucsf_2d(&p2).unwrap();
        assert_eq!(s2.nx(), 13);
        assert_eq!(s2.ny(), 9);
        assert_eq!(s2.axis_x.label, "1H");
        assert_eq!(s2.axis_y.label, "15N");
        for gy in 0..9 {
            for gx in 0..13 {
                assert_eq!(s2.get(gx, gy), (gy * 100 + gx + 1) as f32);
            }
        }

        // 2. 3D UCSF stored in non-standard order: axis[0] = 1H (nx=7, t0=3), axis[1] = 13C (nz=6, t1=4), axis[2] = 15N (ny=5, t2=2)
        let ax3_h = AxisPpm::from_bounds("1H", 7, 9.8, 7.0, 500.13);
        let ax3_c = AxisPpm::from_bounds("13C", 6, 70.0, 20.0, 125.76);
        let ax3_n = AxisPpm::from_bounds("15N", 5, 128.0, 108.0, 50.68);
        let (u0, u1, u2) = (3usize, 4usize, 2usize);
        let p3 = dir.join("permuted_3d.ucsf");
        {
            let mut f = File::create(&p3).unwrap();
            f.write_all(&encode_ucsf_file_header(3)).unwrap();
            f.write_all(&encode_ucsf_axis_header(&ax3_h, u0)).unwrap();
            f.write_all(&encode_ucsf_axis_header(&ax3_c, u1)).unwrap();
            f.write_all(&encode_ucsf_axis_header(&ax3_n, u2)).unwrap();
            for bt0 in 0..ax3_h.size.div_ceil(u0) {
                for bt1 in 0..ax3_c.size.div_ceil(u1) {
                    for bt2 in 0..ax3_n.size.div_ceil(u2) {
                        let mut tile = vec![0u8; u0 * u1 * u2 * 4];
                        for l0 in 0..u0 {
                            let gx = bt0 * u0 + l0;
                            for l1 in 0..u1 {
                                let gz = bt1 * u1 + l1;
                                for l2 in 0..u2 {
                                    let gy = bt2 * u2 + l2;
                                    let val =
                                        if gx < ax3_h.size && gz < ax3_c.size && gy < ax3_n.size {
                                            (gz * 1000 + gy * 10 + gx + 1) as f32
                                        } else {
                                            -777.0
                                        };
                                    let off = ((l0 * u1 + l1) * u2 + l2) * 4;
                                    tile[off..off + 4].copy_from_slice(&val.to_be_bytes());
                                }
                            }
                        }
                        f.write_all(&tile).unwrap();
                    }
                }
            }
        }
        let s3 = read_ucsf_3d(&p3, "HNCA").unwrap();
        assert_eq!((s3.nx(), s3.ny(), s3.nz()), (7, 5, 6));
        assert_eq!(s3.axis_x.label, "1H");
        assert_eq!(s3.axis_y.label, "15N");
        assert_eq!(s3.axis_z.label, "13C");
        for gz in 0..6 {
            for gy in 0..5 {
                for gx in 0..7 {
                    assert_eq!(s3.get(gx, gy, gz), (gz * 1000 + gy * 10 + gx + 1) as f32);
                }
            }
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_point_cap_constants() {
        assert_eq!(MAX_SPECTRUM_POINTS_NATIVE, 1u64 << 30);
        assert_eq!(MAX_SPECTRUM_POINTS_WASM, 1u64 << 26);
        #[cfg(target_pointer_width = "64")]
        assert_eq!(MAX_SPECTRUM_POINTS, MAX_SPECTRUM_POINTS_NATIVE);
        #[cfg(target_pointer_width = "32")]
        assert_eq!(MAX_SPECTRUM_POINTS, MAX_SPECTRUM_POINTS_WASM);
    }

    #[test]
    fn test_rd9_processed_axis_range_sanity_and_sf_equals_bf_warning() {
        // Real-data bug (`091119/10008` shape): 3D `(H)CC(CO)N` processed aliphatic 13C axis `Z/F1`
        // left with `SF == BF1` and `OFFSET = 211.95` puts it at `132.1..211.9 ppm` instead of `-5..90 ppm`.
        let bad_c_z = AxisPpm::from_bounds("13C", 64, 211.95, 132.05, 201.22302255);
        let good_n_y = AxisPpm::from_bounds("15N", 128, 142.0, 106.0, 81.0886);
        let good_co_x = AxisPpm::from_bounds("13C", 1024, 176.0, 168.0, 201.22302255);
        let bad_cube = Spectrum3D {
            name: "cccon_bad".to_string(),
            exp: "CCCON".to_string(),
            axis_x: good_co_x.clone(),
            axis_y: good_n_y.clone(),
            axis_z: bad_c_z,
            data: vec![0.0; 8],
        };
        let warns = check_spectrum3d_axis_ranges(&bad_cube, Some("Cccon3D"));
        assert_eq!(
            warns.len(),
            1,
            "expected exactly F1 aliphatic warning: {warns:?}"
        );
        assert_eq!(warns[0].nucleus, "13C");
        assert!(
            warns[0].message.contains("SR/SF") && warns[0].message.contains("aliphatic 13C"),
            "warning={}",
            warns[0].message
        );

        // With `SF == BF1` flag passed explicitly from Bruker headers, mentions `SF == BF`
        let direct_warn =
            check_axis_shift_window(2, 3, "F1", "13C", 132.05, 211.95, "Cccon3D", Some(true))
                .expect("should warn when SF == BF leaves 172 ppm carrier in aliphatic axis");
        assert!(
            direct_warn.message.contains("SF == BF"),
            "{}",
            direct_warn.message
        );

        // Reprocessed (`091119/8000` shape) aliphatic `3.1..83.0 ppm` passes cleanly with zero warnings
        let ok_c_z = AxisPpm::from_bounds("13C", 64, 83.0, 3.1, 201.24897);
        let ok_cube = Spectrum3D {
            name: "cccon_ok".to_string(),
            exp: "CCCON".to_string(),
            axis_x: good_co_x,
            axis_y: good_n_y,
            axis_z: ok_c_z,
            data: vec![0.0; 8],
        };
        assert!(check_spectrum3d_axis_ranges(&ok_cube, Some("Cccon3D")).is_empty());

        // 173.cls:P1-8 (`IDPR1_MG_112019/10007` shape): `106.0..241.02 ppm` has zero overlap with
        // `-5..90 ppm` and center `173.5 ppm` outside window, even though `gap = 16.0 < 0.5 * 135`.
        let warn_10007 =
            check_axis_shift_window(2, 3, "F1", "13C", 106.0, 241.02, "Cccon3D", Some(true))
                .expect("106..241 ppm aliphatic axis must warn (zero overlap, center outside)");
        assert!(
            warn_10007.message.contains("16.0 ppm") && warn_10007.message.contains("SF == BF"),
            "{}",
            warn_10007.message
        );

        // Valid wide-sweep carbonyl axis (`091119/6` shape: `153.1..193.9 ppm` centered at `173.5 ppm`)
        // fully encloses `[165..185 ppm]` with center inside -> must NOT false-warn.
        assert!(
            check_axis_shift_window(0, 2, "F2", "13C", 153.1, 193.9, "Con2D", Some(true)).is_none(),
            "wide-sweep carbonyl axis enclosing [165..185] centered at 173.5 must not false-warn"
        );

        // Partial overlap (< 50% of observed span) with center outside window also warns.
        let warn_partial =
            check_axis_shift_window(2, 3, "F1", "13C", 60.0, 140.0, "HCCCON", Some(false))
                .expect("60..140 ppm aliphatic axis has 37.5% overlap and center 100 > 90");
        assert!(
            warn_partial.message.contains("misaligned") && warn_partial.message.contains("38%"),
            "{}",
            warn_partial.message
        );

        // `read_bruker_pdata_3d_with_warnings` runs RD-9 axis checks directly on load.
        let dir = env::temp_dir().join(format!("nmr_rd9_load_10007_{}", process::id()));
        let _ = fs::remove_dir_all(&dir);
        let pdata = dir.join("pdata").join("1");
        fs::create_dir_all(&pdata).unwrap();
        fs::write(
            dir.join("acqus"),
            "##$PULPROG= <c_hcccon_ia3d>\n##$NUC1= <13C>\n##$SFO1= 201.257935\n##$BF1= 201.223023\n##$SW= 6.901\n##$TD= 8\n",
        )
        .unwrap();
        fs::write(
            dir.join("acqu2s"),
            "##$NUC1= <15N>\n##$SFO1= 81.098602\n##$BF1= 81.088628\n##$SW= 34.006\n##$TD= 4\n",
        )
        .unwrap();
        fs::write(
            dir.join("acqu3s"),
            "##$NUC1= <13C>\n##$SFO1= 201.257935\n##$BF1= 201.223023\n##$SW= 135.020\n##$TD= 4\n",
        )
        .unwrap();
        fs::write(
            pdata.join("procs"),
            "##$SI= 4\n##$XDIM= 4\n##$SW_p= 1388.89\n##$SF= 201.223023\n##$OFFSET= 176.95\n##$BYTORDP= 0\n##$DTYPP= 0\n##$NC_proc= 0\n##$AXNUC= <13C>\n",
        )
        .unwrap();
        fs::write(
            pdata.join("proc2s"),
            "##$SI= 4\n##$XDIM= 4\n##$SW_p= 2757.86\n##$SF= 81.088628\n##$OFFSET= 140.01\n##$BYTORDP= 0\n##$DTYPP= 0\n##$NC_proc= 0\n##$AXNUC= <15N>\n",
        )
        .unwrap();
        fs::write(
            pdata.join("proc3s"),
            "##$SI= 4\n##$XDIM= 4\n##$SW_p= 27173.91\n##$SF= 201.223023\n##$OFFSET= 241.02\n##$BYTORDP= 0\n##$DTYPP= 0\n##$NC_proc= 0\n##$AXNUC= <13C>\n",
        )
        .unwrap();
        fs::write(pdata.join("3rrr"), vec![0u8; 4 * 4 * 4 * 4]).unwrap();
        let (_spec_10007, load_warns) =
            read_bruker_pdata_3d_with_warnings(&dir, "HCCCON").expect("load 10007 3rrr");
        assert!(
            load_warns
                .iter()
                .any(|w| w.contains("aliphatic 13C") && w.contains("SF == BF")),
            "expected RD-9 load warning on 10007-shaped 3rrr, got {load_warns:?}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_rd6_3rrr_reader_uses_proc_si_xdim_not_acqu_td() {
        // Simulate a 3D NUS folder where `acqu2s TD=4096` / `acqu3s TD=1` are bogus NUS bookkeeping
        // while `procs/proc2s/proc3s` define small `SI` and `XDIM` for `3rrr`.
        let dir = env::temp_dir().join(format!("nmr_3rrr_si_xdim_{}", process::id()));
        let _ = fs::remove_dir_all(&dir);
        let pdata = dir.join("pdata").join("1");
        fs::create_dir_all(&pdata).unwrap();
        // Deliberately write decoy `acqu2s` / `acqu3s` in parent expno dir
        fs::write(dir.join("acqu2s"), "##$TD= 4096\n##$NusTD= 4\n").unwrap();
        fs::write(dir.join("acqu3s"), "##$TD= 1\n##$NusTD= 6\n").unwrap();

        let (nx, ny, nz) = (6usize, 4usize, 4usize);
        let (tx, ty, tz) = (3usize, 2usize, 2usize);
        let mk_proc = |si: usize, xdim: usize, sw_p: f64, sf: f64, off: f64, nuc: &str| {
            format!(
                "##$SI= {si}\n##$XDIM= {xdim}\n##$SW_p= {sw_p}\n##$SF= {sf}\n##$OFFSET= {off}\n##$BYTORDP= 0\n##$DTYPP= 0\n##$NC_proc= 0\n##$AXNUC= <{nuc}>\n"
            )
        };
        fs::write(
            pdata.join("procs"),
            mk_proc(nx, tx, 2000.0, 201.22, 178.0, "13C"),
        )
        .unwrap();
        fs::write(
            pdata.join("proc2s"),
            mk_proc(ny, ty, 2800.0, 81.09, 138.0, "15N"),
        )
        .unwrap();
        fs::write(
            pdata.join("proc3s"),
            mk_proc(nz, tz, 16000.0, 201.25, 80.0, "13C"),
        )
        .unwrap();

        let nbx = nx / tx;
        let nby = ny / ty;
        let nbz = nz / tz;
        let mut raw = Vec::with_capacity(nx * ny * nz * 4);
        for bz in 0..nbz {
            for by in 0..nby {
                for bx in 0..nbx {
                    for lz in 0..tz {
                        let gz = bz * tz + lz;
                        for ly in 0..ty {
                            let gy = by * ty + ly;
                            for lx in 0..tx {
                                let gx = bx * tx + lx;
                                let val = ((gz * 100 + gy * 10 + gx + 1) as i32).to_le_bytes();
                                raw.extend_from_slice(&val);
                            }
                        }
                    }
                }
            }
        }
        fs::write(pdata.join("3rrr"), &raw).unwrap();

        let spec = read_bruker_pdata_3d(&dir, "CCCON").expect("read 3rrr using proc SI/XDIM");
        assert_eq!((spec.nx(), spec.ny(), spec.nz()), (nx, ny, nz));
        assert_eq!(spec.get(5, 3, 2), 236.0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_rd12_rebuilds_corrupt_proc_sf_axes_from_acqu_and_emits_warning() {
        // Exact `021320/16` (`BT_HNCACONH`, `1H, 15N, 15N`) corruption pattern:
        // `proc2s` (`SF=0.0723`, `OFFSET=1.12e9`) and `proc3s` (`SF=0.448`, `OFFSET=4.48e8`).
        let dir = env::temp_dir().join(format!("nmr_rd12_sf_bf_{}", process::id()));
        let _ = fs::remove_dir_all(&dir);
        let pdata = dir.join("pdata").join("1");
        fs::create_dir_all(&pdata).unwrap();

        fs::write(
            dir.join("acqus"),
            "##$PULPROG= <BT_HNCACONH>\n##$NUC1= <1H>\n##$SFO1= 800.253761\n##$BF1= 800.250000\n##$SW= 12.0154\n##$TD= 8\n##END=\n",
        )
        .unwrap();
        let acqu_n = "##$NUC1= <15N>\n##$SFO1= 81.098197\n##$BF1= 81.088628\n##$SW= 36.0000\n##$TD= 4\n##END=\n";
        fs::write(dir.join("acqu2s"), acqu_n).unwrap();
        fs::write(dir.join("acqu3s"), acqu_n).unwrap();

        let (nx, ny, nz) = (4usize, 4usize, 4usize);
        fs::write(
            pdata.join("procs"),
            "##$SI= 4\n##$XDIM= 4\n##$SW_p= 9615.38\n##$SF= 800.250000\n##$OFFSET= 10.7077\n##$BYTORDP= 0\n##$DTYPP= 0\n##$NC_proc= 0\n##END=\n",
        )
        .unwrap();
        fs::write(
            pdata.join("proc2s"),
            "##$SI= 4\n##$XDIM= 4\n##$SW_p= 2919.49\n##$SF= 0.072335989\n##$OFFSET= 1.120152e+09\n##$BYTORDP= 0\n##$DTYPP= 0\n##$NC_proc= 0\n##END=\n",
        )
        .unwrap();
        fs::write(
            pdata.join("proc3s"),
            "##$SI= 4\n##$XDIM= 4\n##$SW_p= 2919.49\n##$SF= 0.448000\n##$OFFSET= 4.480000e+08\n##$BYTORDP= 0\n##$DTYPP= 0\n##$NC_proc= 0\n##END=\n",
        )
        .unwrap();

        let mut raw = Vec::with_capacity(nx * ny * nz * 4);
        for v in 1..=(nx * ny * nz) as i32 {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(pdata.join("3rrr"), &raw).unwrap();

        let (spec, warns) = read_bruker_pdata_3d_with_warnings(&dir, "HNN").expect("read 3rrr");
        assert_eq!(warns.len(), 2, "expected Y and Z RD-12 warnings: {warns:?}");
        assert!(
            warns[0].contains("Y/F2") && warns[0].contains("BF1"),
            "{}",
            warns[0]
        );
        assert!(
            warns[1].contains("Z/F1") && warns[1].contains("BF1"),
            "{}",
            warns[1]
        );

        // Rebuilt 15N indirect axes have carrier = (81.098197 - 81.088628) / 81.088628 * 1e6 ≈ 118.0067 ppm, SW = 36.0
        for ax in [&spec.axis_y, &spec.axis_z] {
            assert_eq!(ax.label, "15N");
            assert!((ax.obs_mhz - 81.098197).abs() < 1e-4);
            assert!((ax.sw_ppm() - 36.0).abs() < 1e-3);
            let mid_ppm = ax.first_ppm - 0.5 * ax.sw_ppm();
            assert!(
                (mid_ppm - 118.0067).abs() < 0.05 && ax.max_ppm() <= 136.5 && ax.min_ppm() >= 99.5,
                "corrupt proc2s/proc3s should rebuild to valid 15N window: first={}, last={}, sw={}",
                ax.first_ppm,
                ax.last_ppm(),
                ax.sw_ppm()
            );
        }
        assert!(check_spectrum3d_axis_ranges(&spec, Some("Hncaconh")).is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_bruker_pdata_title_nc_proc_mad_noise_and_with_meta() {
        let dir = env::temp_dir().join(format!("nmr_bruker_meta_test_{}", process::id()));
        let _ = fs::remove_dir_all(&dir);
        let pdata = dir.join("pdata").join("1");
        fs::create_dir_all(&pdata).unwrap();

        // Missing title gracefully returns None
        assert_eq!(read_bruker_pdata_title(&dir), None);

        // Multi-line title normalized to single line with " | "
        fs::write(
            pdata.join("title"),
            b"BT-TROSY 15N apo\r\n100 uM protein, pH 6.8\n\n",
        )
        .unwrap();
        assert_eq!(
            read_bruker_pdata_title(&pdata).as_deref(),
            Some("BT-TROSY 15N apo | 100 uM protein, pH 6.8")
        );
        assert_eq!(
            read_bruker_pdata_title(&dir).as_deref(),
            Some("BT-TROSY 15N apo | 100 uM protein, pH 6.8")
        );

        let (nx, ny) = (32usize, 24usize);
        let procs_txt = "##TITLE= test\n##$SI= 32\n##$XDIM= 32\n##$SW_p= 3000.0\n##$SF= 600.13\n##$OFFSET= 10.5\n##$AXNUC= <1H>\n##$BYTORDP= 0\n##$DTYPP= 0\n##$NC_proc= 2\n##END=\n";
        let proc2s_txt = "##TITLE= test\n##$SI= 24\n##$XDIM= 24\n##$SW_p= 2000.0\n##$SF= 60.81\n##$OFFSET= 134.0\n##$AXNUC= <15N>\n##$BYTORDP= 0\n##$DTYPP= 0\n##$NC_proc= 2\n##END=\n";
        fs::write(pdata.join("procs"), procs_txt).unwrap();
        fs::write(pdata.join("proc2s"), proc2s_txt).unwrap();

        assert_eq!(parse_bruker_nc_proc(&pdata.join("procs")), Some(2));
        assert_eq!(parse_bruker_nc_proc(&dir), Some(2));

        // Deterministic noise background + 1 strong signal peak
        let mut rng_state: u64 = 123456789;
        let mut next_u = || {
            rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((rng_state >> 33) as f64) / ((1u64 << 31) as f64)
        };
        let mut raw = Vec::with_capacity(nx * ny * 4);
        for iy in 0..ny {
            for ix in 0..nx {
                // Box-Muller Gaussian(0, 10) in raw integer counts -> * 2^2 = sigma 40
                let u1 = next_u().max(1e-9);
                let u2 = next_u();
                let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
                let mut val = (10.0 * z).round() as i32;
                if ix == 16 && iy == 12 {
                    val = 5000;
                }
                raw.extend_from_slice(&val.to_le_bytes());
            }
        }
        fs::write(pdata.join("2rr"), raw).unwrap();

        let loaded = read_bruker_pdata_2d_with_meta(&dir).expect("read_bruker_pdata_2d_with_meta");
        assert_eq!(
            loaded.title.as_deref(),
            Some("BT-TROSY 15N apo | 100 uM protein, pH 6.8")
        );
        assert!(loaded
            .raw_title
            .as_deref()
            .is_some_and(|r| r.contains('\n')));
        assert_eq!(loaded.nc_proc, Some(2));
        // Peak decoded with 2^2 = 4x scale
        assert!((loaded.spectrum.get(16, 12) - 20_000.0).abs() < 1e-2);
        // MAD noise ~ 40.0
        assert!(
            (loaded.noise_mad - 40.0).abs() < 6.0,
            "expected MAD noise ~40, got {}",
            loaded.noise_mad
        );

        let zero_spec = Spectrum2D {
            name: "z".to_string(),
            axis_x: AxisPpm::from_bounds("1H", 8, 10.0, 6.0, 600.0),
            axis_y: AxisPpm::from_bounds("15N", 8, 130.0, 110.0, 60.8),
            data: vec![0.0; 64],
        };
        assert_eq!(estimate_2d_noise_mad(&zero_spec), 0.0);

        let _ = fs::remove_dir_all(&dir);
    }
}
