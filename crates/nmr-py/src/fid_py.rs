//! Pure-Rust `PyO3` bindings for 1D/2D/3D FID reading, spectrum processing, and
//! processed 2D/3D spectrum I/O (`nmr-core::fid`, `nmr-core::process`, `nmr-core::spectrum`).
//!
//! Provenance: Original clean-room thin wrapper around `nmr-core` public APIs, matching
//! `ferric process` CLI defaults (`crates/nmr-cli/src/main.rs`).

use std::io::Read;
use std::path::Path;

use nmr_core::fid::{
    self, Complex64, Fid1D, Fid2D, Fid3D, FidAxisMeta, FidVendor, QuadMode, RawFid, StoredDimProc,
};
use nmr_core::process::{self, BaselineConfig, PhaseSource, ProcessingRecipe};
use nmr_core::spectrum::{self, AxisPpm, Spectrum2D, Spectrum3D};
use numpy::ndarray::{Array2, Array3};
use numpy::{
    IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyIOError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use serde_json::Value;

use crate::{extract_path, json_to_py, require_finite, run_released};

const MAX_SI_1D: usize = 1 << 22;
const MAX_SI_2D_AXIS: usize = 1 << 16;
const MAX_SI_2D_TOTAL: u64 = 1u64 << 30;
const MAX_SI_3D_AXIS: usize = 1 << 16;
const MAX_SI_3D_TOTAL: u64 = 1u64 << 32;

const ALLOWED_AXIS_KEYS: &[&str] = &[
    "label",
    "nucleus",
    "vendor",
    "n_points",
    "td_raw",
    "sw_hz",
    "obs_mhz",
    "carrier_mhz",
    "carrier_ppm",
    "first_ppm",
    "quadrature",
    "group_delay",
    "states_recombined",
    "conjugate_for_fft",
    "nus_schedule",
    "si",
    "stored_proc",
];

// ============================================================================
// Internal metadata & array conversion helpers
// ============================================================================

fn quad_mode_str(q: QuadMode) -> &'static str {
    match q {
        QuadMode::Dqd => "dqd",
        QuadMode::Qf => "qf",
        QuadMode::States => "states",
        QuadMode::StatesTppi => "states-tppi",
        QuadMode::EchoAntiecho => "echo-antiecho",
    }
}

fn parse_quad_mode(raw: &str, default: QuadMode) -> PyResult<QuadMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" => Ok(default),
        "dqd" | "complex" => Ok(QuadMode::Dqd),
        "qf" | "magnitude" | "real" => Ok(QuadMode::Qf),
        "states" => Ok(QuadMode::States),
        "states-tppi" | "states_tppi" | "statestppi" => Ok(QuadMode::StatesTppi),
        "echo-antiecho" | "echo_antiecho" | "ea" | "rance-kay" => Ok(QuadMode::EchoAntiecho),
        other => Err(PyValueError::new_err(format!(
            "unknown quadrature mode '{other}' (expected dqd, qf, states, states-tppi, or echo-antiecho)"
        ))),
    }
}

fn vendor_str(v: FidVendor) -> &'static str {
    match v {
        FidVendor::Bruker => "Bruker",
        FidVendor::Varian => "Varian",
    }
}

fn parse_vendor(raw: &str) -> PyResult<FidVendor> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "bruker" => Ok(FidVendor::Bruker),
        "varian" | "agilent" | "vnmrj" => Ok(FidVendor::Varian),
        other => Err(PyValueError::new_err(format!(
            "unknown vendor '{other}' (expected 'Bruker' or 'Varian')"
        ))),
    }
}

fn resolve_array_vendor(
    axes: &[&Bound<'_, PyDict>],
    explicit_vendor: Option<&str>,
) -> PyResult<(FidVendor, bool)> {
    let mut from_axes: Option<(usize, FidVendor)> = None;
    for (idx, ax) in axes.iter().enumerate() {
        if let Some(v_obj) = ax.get_item("vendor")? {
            if !v_obj.is_none() {
                let s: String = v_obj.extract().map_err(|_| {
                    PyTypeError::new_err(format!("axes[{idx}]['vendor'] must be a str"))
                })?;
                let v = parse_vendor(&s)?;
                if let Some((prev_idx, prev_v)) = from_axes {
                    if prev_v != v {
                        return Err(PyValueError::new_err(format!(
                            "inconsistent vendor across axes: axes[{prev_idx}]='{}' vs axes[{idx}]='{}'",
                            vendor_str(prev_v),
                            vendor_str(v)
                        )));
                    }
                } else {
                    from_axes = Some((idx, v));
                }
            }
        }
    }
    if let Some(ev) = explicit_vendor {
        let parsed = parse_vendor(ev)?;
        if let Some((ax_idx, ax_v)) = from_axes {
            if ax_v != parsed {
                return Err(PyValueError::new_err(format!(
                    "conflicting vendor: vendor='{}' contradicts axes[{ax_idx}]['vendor']='{}'",
                    vendor_str(parsed),
                    vendor_str(ax_v)
                )));
            }
        }
        Ok((parsed, true))
    } else if let Some((_, v)) = from_axes {
        Ok((v, true))
    } else {
        Ok((FidVendor::Bruker, false))
    }
}

fn validate_vendor_for_stored_phases(
    axes: &[&FidAxisMeta],
    vendor_explicit: bool,
) -> PyResult<()> {
    if vendor_explicit {
        return Ok(());
    }
    for (idx, ax) in axes.iter().enumerate() {
        let p0_nz = ax.stored_proc.p0_deg.is_some_and(|v| v != 0.0);
        let p1_nz = ax.stored_proc.p1_deg.is_some_and(|v| v != 0.0);
        if p0_nz || p1_nz {
            return Err(PyValueError::new_err(format!(
                "axes[{idx}]['stored_proc'] specifies non-zero stored phases (p0_deg/p1_deg), which are vendor-dependent; pass vendor='Bruker' or vendor='Varian' (or set axes[{idx}]['vendor'])"
            )));
        }
    }
    Ok(())
}

fn infer_nucleus_from_meta(axis: &FidAxisMeta) -> String {
    let up = axis.label.trim().to_ascii_uppercase();
    if up.contains("15N") || up == "N" || up == "N15" {
        "15N".to_string()
    } else if up.contains("13C") || up == "C" || up == "C13" {
        "13C".to_string()
    } else if up.contains("19F") || up == "F" || up == "F19" {
        "19F".to_string()
    } else if up.contains("31P") || up == "P" || up == "P31" {
        "31P".to_string()
    } else if up.contains("1H") || up == "H" || up == "H1" {
        "1H".to_string()
    } else {
        axis.label.clone()
    }
}

fn fid_axis_to_pydict(
    py: Python<'_>,
    ax: &FidAxisMeta,
    vendor: FidVendor,
    nus_schedule: Option<PyObject>,
) -> PyResult<PyObject> {
    let d = PyDict::new_bound(py);
    let carrier_ppm = if ax.obs_mhz.is_finite() && ax.obs_mhz > 0.0 {
        (ax.carrier_mhz - ax.obs_mhz) / ax.obs_mhz * 1.0e6
    } else {
        ax.first_ppm - 0.5 * (ax.sw_hz / ax.obs_mhz.max(1.0))
    };
    let sp_val = serde_json::to_value(&ax.stored_proc)
        .map_err(|e| PyValueError::new_err(format!("stored_proc serialization error: {e}")))?;
    d.set_item("label", &ax.label)?;
    d.set_item("nucleus", infer_nucleus_from_meta(ax))?;
    d.set_item("vendor", vendor_str(vendor))?;
    d.set_item("n_points", ax.complex_points)?;
    d.set_item("td_raw", ax.td_raw)?;
    d.set_item("sw_hz", ax.sw_hz)?;
    d.set_item("obs_mhz", ax.obs_mhz)?;
    d.set_item("carrier_mhz", ax.carrier_mhz)?;
    d.set_item("carrier_ppm", carrier_ppm)?;
    d.set_item("first_ppm", ax.first_ppm)?;
    d.set_item("quadrature", quad_mode_str(ax.quad_mode))?;
    d.set_item("group_delay", ax.group_delay)?;
    d.set_item("states_recombined", ax.states_recombined)?;
    d.set_item("conjugate_for_fft", ax.conjugate_for_fft)?;
    d.set_item("si", ax.stored_proc.si)?;
    d.set_item("stored_proc", json_to_py(py, &sp_val)?)?;
    d.set_item("nus_schedule", nus_schedule.unwrap_or_else(|| py.None()))?;
    Ok(d.into_any().unbind())
}

fn axis_ppm_values(ax: &AxisPpm) -> Vec<f64> {
    (0..ax.size).map(|i| ax.index_to_ppm(i as f64)).collect()
}

fn axis_ppm_to_pyarray(py: Python<'_>, ax: &AxisPpm) -> Py<PyArray1<f64>> {
    PyArray1::from_vec_bound(py, axis_ppm_values(ax)).unbind()
}

fn axis_ppm_to_meta(py: Python<'_>, ax: &AxisPpm) -> PyResult<PyObject> {
    let d = PyDict::new_bound(py);
    d.set_item("label", &ax.label)?;
    d.set_item("size", ax.size)?;
    d.set_item("first_ppm", ax.first_ppm)?;
    d.set_item("step_ppm", ax.step_ppm)?;
    d.set_item("sw_ppm", ax.sw_ppm())?;
    d.set_item("obs_mhz", ax.obs_mhz)?;
    Ok(d.into_any().unbind())
}

fn default_stored_proc() -> StoredDimProc {
    StoredDimProc {
        p0_deg: None,
        p1_deg: None,
        window: None,
        si: None,
        td_eff: None,
        fcor: None,
        reverse: false,
        bc_mod: None,
        bcfw_ppm: None,
        pulprog_p1_deg: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_axis_meta(
    label: &str,
    complex_points: usize,
    sw_hz: f64,
    obs_mhz: f64,
    carrier_ppm: f64,
    quad_mode: QuadMode,
    group_delay: f64,
    conjugate_for_fft: bool,
) -> PyResult<FidAxisMeta> {
    if complex_points < 2 {
        return Err(PyValueError::new_err(format!(
            "axis '{label}' must have at least 2 points, got {complex_points}"
        )));
    }
    if !sw_hz.is_finite() || sw_hz <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "sw_hz for axis '{label}' must be finite and positive, got {sw_hz}"
        )));
    }
    if !obs_mhz.is_finite() || obs_mhz <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "obs_mhz for axis '{label}' must be finite and positive, got {obs_mhz}"
        )));
    }
    require_finite(carrier_ppm, &format!("carrier_ppm for axis '{label}'"))?;
    require_finite(group_delay, &format!("group_delay for axis '{label}'"))?;
    if group_delay < 0.0 {
        return Err(PyValueError::new_err(format!(
            "group_delay for axis '{label}' must be >= 0, got {group_delay}"
        )));
    }
    let carrier_mhz = obs_mhz * (1.0 + carrier_ppm * 1.0e-6);
    let sw_ppm = sw_hz / obs_mhz;
    let first_ppm = carrier_ppm + 0.5 * sw_ppm;
    Ok(FidAxisMeta {
        label: label.to_string(),
        td_raw: if quad_mode == QuadMode::Qf {
            complex_points
        } else {
            complex_points * 2
        },
        complex_points,
        sw_hz,
        obs_mhz,
        carrier_mhz,
        first_ppm,
        quad_mode,
        states_recombined: true,
        group_delay,
        conjugate_for_fft,
        stored_proc: default_stored_proc(),
    })
}

fn validate_axis_keys(obj: &Bound<'_, PyDict>, idx: usize) -> PyResult<()> {
    let mut unknown = Vec::new();
    for k_obj in obj.keys().iter() {
        let k: String = k_obj
            .extract()
            .map_err(|_| PyTypeError::new_err(format!("axes[{idx}] keys must be strings")))?;
        if !ALLOWED_AXIS_KEYS.contains(&k.as_str()) {
            unknown.push(k);
        }
    }
    if !unknown.is_empty() {
        unknown.sort();
        return Err(PyValueError::new_err(format!(
            "unknown key(s) in axes[{idx}]: {}; allowed keys are {:?}",
            unknown.join(", "),
            ALLOWED_AXIS_KEYS
        )));
    }
    Ok(())
}

fn axis_meta_from_dict(
    py: Python<'_>,
    obj: &Bound<'_, PyDict>,
    idx: usize,
    complex_points: usize,
    default_label: &str,
    default_quad: QuadMode,
    max_si: usize,
) -> PyResult<FidAxisMeta> {
    validate_axis_keys(obj, idx)?;
    let sw_hz: f64 = obj
        .get_item("sw_hz")?
        .ok_or_else(|| PyValueError::new_err(format!("axes[{idx}] missing required key 'sw_hz'")))?
        .extract()?;
    let obs_mhz: f64 = obj
        .get_item("obs_mhz")?
        .ok_or_else(|| {
            PyValueError::new_err(format!("axes[{idx}] missing required key 'obs_mhz'"))
        })?
        .extract()?;
    let carrier_ppm: f64 = match obj.get_item("carrier_ppm")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => match obj.get_item("carrier_mhz")? {
            Some(v) if !v.is_none() => {
                let cm: f64 = v.extract()?;
                (cm - obs_mhz) / obs_mhz * 1.0e6
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "axes[{idx}] missing required key 'carrier_ppm'"
                )));
            }
        },
    };
    let label: String = match obj.get_item("label")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => match obj.get_item("nucleus")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => default_label.to_string(),
        },
    };
    let quad_mode = match obj.get_item("quadrature")? {
        Some(v) if !v.is_none() => {
            let s: String = v.extract()?;
            parse_quad_mode(&s, default_quad)?
        }
        _ => default_quad,
    };
    let group_delay: f64 = match obj.get_item("group_delay")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => 0.0,
    };
    let conjugate_for_fft: bool = match obj.get_item("conjugate_for_fft")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => true,
    };
    let mut meta = build_axis_meta(
        &label,
        complex_points,
        sw_hz,
        obs_mhz,
        carrier_ppm,
        quad_mode,
        group_delay,
        conjugate_for_fft,
    )?;
    if let Some(v) = obj.get_item("first_ppm")? {
        if !v.is_none() {
            let fp: f64 = v.extract()?;
            meta.first_ppm = require_finite(fp, &format!("first_ppm for axes[{idx}]"))?;
        }
    }
    if let Some(v) = obj.get_item("states_recombined")? {
        if !v.is_none() {
            meta.states_recombined = v.extract()?;
        }
    }
    if let Some(v) = obj.get_item("stored_proc")? {
        if !v.is_none() {
            let json_mod = py.import_bound("json")?;
            let dumped: String = json_mod.call_method1("dumps", (v,))?.extract()?;
            meta.stored_proc = serde_json::from_str(&dumped)
                .map_err(|e| PyValueError::new_err(format!("invalid stored_proc dict: {e}")))?;
            if let Some(si) = meta.stored_proc.si {
                if si < 2 || si > max_si {
                    return Err(PyValueError::new_err(format!(
                        "stored_proc.si for axes[{idx}] must be in 2..={max_si}, got {si}"
                    )));
                }
            }
        }
    }
    if let Some(v) = obj.get_item("si")? {
        if !v.is_none() {
            let si: usize = v.extract()?;
            if si < 2 || si > max_si {
                return Err(PyValueError::new_err(format!(
                    "si for axes[{idx}] must be in 2..={max_si}, got {si}"
                )));
            }
            meta.stored_proc.si = Some(si);
        }
    }
    Ok(meta)
}

fn c64_to_numpy_c128(data: &[Complex64]) -> Vec<numpy::Complex64> {
    data.iter()
        .map(|&[re, im]| numpy::Complex64::new(re, im))
        .collect()
}

fn ensure_all_finite_complex(data: &[Complex64], name: &str) -> PyResult<()> {
    for (i, &[re, im]) in data.iter().enumerate() {
        if !re.is_finite() || !im.is_finite() {
            return Err(PyValueError::new_err(format!(
                "{name} contains non-finite (NaN/Inf) value at index {i}"
            )));
        }
    }
    Ok(())
}

fn extract_complex_vec_1d(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<Complex64>> {
    let out: Vec<Complex64> =
        if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, numpy::Complex64>>() {
            arr.as_array().iter().map(|c| [c.re, c.im]).collect()
        } else if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, numpy::Complex32>>() {
            arr.as_array()
                .iter()
                .map(|c| [c.re as f64, c.im as f64])
                .collect()
        } else if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
            arr.as_array().iter().map(|&r| [r, 0.0]).collect()
        } else if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
            arr.as_array().iter().map(|&r| [r as f64, 0.0]).collect()
        } else if obj.hasattr("astype")? {
            let casted = obj.call_method1("astype", ("complex128",)).map_err(|_| {
                PyTypeError::new_err(format!("{name} must be a 1D complex or real NumPy array"))
            })?;
            let arr = casted.extract::<PyReadonlyArray1<'_, numpy::Complex64>>()?;
            arr.as_array().iter().map(|c| [c.re, c.im]).collect()
        } else {
            return Err(PyTypeError::new_err(format!(
                "{name} must be a 1D complex or real NumPy array"
            )));
        };
    ensure_all_finite_complex(&out, name)?;
    Ok(out)
}

fn extract_complex_arr_2d(
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<(Vec<Complex64>, usize, usize)> {
    let (out, r, c): (Vec<Complex64>, usize, usize) =
        if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, numpy::Complex64>>() {
            let shape = arr.shape();
            (
                arr.as_array().iter().map(|c| [c.re, c.im]).collect(),
                shape[0],
                shape[1],
            )
        } else if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, numpy::Complex32>>() {
            let shape = arr.shape();
            (
                arr.as_array()
                    .iter()
                    .map(|c| [c.re as f64, c.im as f64])
                    .collect(),
                shape[0],
                shape[1],
            )
        } else if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
            let shape = arr.shape();
            (
                arr.as_array().iter().map(|&r| [r, 0.0]).collect(),
                shape[0],
                shape[1],
            )
        } else if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f32>>() {
            let shape = arr.shape();
            (
                arr.as_array().iter().map(|&r| [r as f64, 0.0]).collect(),
                shape[0],
                shape[1],
            )
        } else if obj.hasattr("astype")? {
            let casted = obj.call_method1("astype", ("complex128",)).map_err(|_| {
                PyTypeError::new_err(format!("{name} must be a 2D complex or real NumPy array"))
            })?;
            let arr = casted.extract::<PyReadonlyArray2<'_, numpy::Complex64>>()?;
            let shape = arr.shape();
            (
                arr.as_array().iter().map(|c| [c.re, c.im]).collect(),
                shape[0],
                shape[1],
            )
        } else {
            return Err(PyTypeError::new_err(format!(
                "{name} must be a 2D complex or real NumPy array"
            )));
        };
    ensure_all_finite_complex(&out, name)?;
    Ok((out, r, c))
}

fn extract_complex_arr_3d(
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<(Vec<Complex64>, usize, usize, usize)> {
    let (out, z, y, x): (Vec<Complex64>, usize, usize, usize) =
        if let Ok(arr) = obj.extract::<PyReadonlyArray3<'_, numpy::Complex64>>() {
            let shape = arr.shape();
            (
                arr.as_array().iter().map(|c| [c.re, c.im]).collect(),
                shape[0],
                shape[1],
                shape[2],
            )
        } else if let Ok(arr) = obj.extract::<PyReadonlyArray3<'_, numpy::Complex32>>() {
            let shape = arr.shape();
            (
                arr.as_array()
                    .iter()
                    .map(|c| [c.re as f64, c.im as f64])
                    .collect(),
                shape[0],
                shape[1],
                shape[2],
            )
        } else if let Ok(arr) = obj.extract::<PyReadonlyArray3<'_, f64>>() {
            let shape = arr.shape();
            (
                arr.as_array().iter().map(|&r| [r, 0.0]).collect(),
                shape[0],
                shape[1],
                shape[2],
            )
        } else if let Ok(arr) = obj.extract::<PyReadonlyArray3<'_, f32>>() {
            let shape = arr.shape();
            (
                arr.as_array().iter().map(|&r| [r as f64, 0.0]).collect(),
                shape[0],
                shape[1],
                shape[2],
            )
        } else if obj.hasattr("astype")? {
            let casted = obj.call_method1("astype", ("complex128",)).map_err(|_| {
                PyTypeError::new_err(format!("{name} must be a 3D complex or real NumPy array"))
            })?;
            let arr = casted.extract::<PyReadonlyArray3<'_, numpy::Complex64>>()?;
            let shape = arr.shape();
            (
                arr.as_array().iter().map(|c| [c.re, c.im]).collect(),
                shape[0],
                shape[1],
                shape[2],
            )
        } else {
            return Err(PyTypeError::new_err(format!(
                "{name} must be a 3D complex or real NumPy array"
            )));
        };
    ensure_all_finite_complex(&out, name)?;
    Ok((out, z, y, x))
}

fn extract_nus_mask_2d(obj: &Bound<'_, PyAny>, n1_cplx: usize) -> PyResult<Vec<bool>> {
    let mask = if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, bool>>() {
        arr.as_array().iter().copied().collect::<Vec<_>>()
    } else if let Ok(v) = obj.extract::<Vec<bool>>() {
        v
    } else {
        return Err(PyTypeError::new_err(
            "nus_schedule for 2D FID must be a 1D boolean NumPy array or list of bools",
        ));
    };
    if mask.len() != n1_cplx {
        return Err(PyValueError::new_err(format!(
            "2D nus_schedule length ({}) must match indirect complex points ({n1_cplx})",
            mask.len()
        )));
    }
    Ok(mask)
}

fn extract_nus_mask_3d(
    obj: &Bound<'_, PyAny>,
    n2_cplx: usize,
    n1_cplx: usize,
) -> PyResult<Vec<bool>> {
    let (mask, r, c) = if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, bool>>() {
        let shape = arr.shape();
        (
            arr.as_array().iter().copied().collect::<Vec<_>>(),
            shape[0],
            shape[1],
        )
    } else if let Ok(rows) = obj.extract::<Vec<Vec<bool>>>() {
        let r = rows.len();
        let c = rows.first().map_or(0, Vec::len);
        if rows.iter().any(|row| row.len() != c) {
            return Err(PyValueError::new_err(
                "3D nus_schedule rows must all have equal length",
            ));
        }
        (rows.into_iter().flatten().collect::<Vec<_>>(), r, c)
    } else {
        return Err(PyTypeError::new_err(
            "nus_schedule for 3D FID must be a 2D boolean NumPy array or nested list of bools",
        ));
    };
    if r != n2_cplx || c != n1_cplx {
        return Err(PyValueError::new_err(format!(
            "3D nus_schedule shape ({r}, {c}) must match indirect complex shape ({n2_cplx}, {n1_cplx})"
        )));
    }
    Ok(mask)
}

fn is_path_like(py: Python<'_>, obj: &Bound<'_, PyAny>) -> bool {
    if obj.extract::<String>().is_ok() {
        return true;
    }
    py.import_bound("os")
        .and_then(|os| os.call_method1("fspath", (obj,)))
        .is_ok()
}

fn is_ucsf_file(path: &Path) -> bool {
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("ucsf"))
    {
        return true;
    }
    if let Ok(mut f) = std::fs::File::open(path) {
        let mut magic = [0u8; 8];
        if f.read_exact(&mut magic).is_ok() {
            return &magic == b"UCSF NMR";
        }
    }
    false
}

fn detect_spectrum_ndim(path: &Path) -> PyResult<Option<usize>> {
    if path.is_dir() {
        let has_3 = path.join("proc3s").is_file() || path.join("3rrr").is_file();
        let has_2 = path.join("proc2s").is_file() || path.join("2rr").is_file();
        return Ok(Some(if has_3 {
            3
        } else if has_2 {
            2
        } else {
            1
        }));
    }
    if let Some(fname) = path.file_name().and_then(|s| s.to_str()) {
        if fname == "2rr" {
            return Ok(Some(2));
        }
        if fname == "3rrr" {
            return Ok(Some(3));
        }
    }
    let mut f = std::fs::File::open(path)
        .map_err(|e| PyIOError::new_err(format!("failed to open {}: {e}", path.display())))?;
    let mut head = [0u8; 2048];
    let n = f
        .read(&mut head)
        .map_err(|e| PyIOError::new_err(format!("failed to read {}: {e}", path.display())))?;
    let buf = &head[..n];
    if buf.len() >= 11 && &buf[..8] == b"UCSF NMR" {
        return Ok(Some(buf[10] as usize));
    }
    if buf.len() >= 40 {
        let read_f32_le = |off: usize| f32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
        let read_f32_be = |off: usize| f32::from_be_bytes(buf[off..off + 4].try_into().unwrap());
        let order_le = read_f32_le(8);
        let order_be = read_f32_be(8);
        let dim = if (order_le - 2.3456789).abs() < 0.01 {
            read_f32_le(36).round() as usize
        } else if (order_be - 2.3456789).abs() < 0.01 {
            read_f32_be(36).round() as usize
        } else {
            0
        };
        if dim == 2 || dim == 3 {
            return Ok(Some(dim));
        }
    }
    Ok(None)
}

fn infer_3d_exp_from_path(path: &Path) -> Option<String> {
    const EXP_MAP: &[(&str, &str)] = &[
        ("HNCOCACB", "CBCACONH"),
        ("CBCACONH", "CBCACONH"),
        ("HNCOCA", "HNCOCA"),
        ("HNCACO", "HNCACO"),
        ("HNCACB", "HNCACB"),
        ("HNCAHA", "HNCAHA"),
        ("HBHACONH", "HBHACONH"),
        ("CBCACON", "CBCACON"),
        ("CCCOCON", "CCCOCON"),
        ("CCCON", "CCCON"),
        ("CANCO", "CANCO"),
        ("NCACO", "NCACO"),
        ("HNCO", "HNCO"),
        ("HNCA", "HNCA"),
    ];
    let match_token = |raw: &str| -> Option<String> {
        let norm: String = raw
            .chars()
            .filter(|c| !matches!(c, '-' | '_' | '(' | ')'))
            .map(|c| c.to_ascii_uppercase())
            .collect();
        for &(pat, canonical) in EXP_MAP {
            if norm.contains(pat) {
                return Some(canonical.to_string());
            }
        }
        None
    };

    if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
        if let Some(found) = match_token(stem) {
            return Some(found);
        }
    }

    // Only check the nearest meaningful parent directory (skipping Bruker 3rrr, numeric procno, and pdata).
    for anc in path.ancestors().skip(1) {
        let Some(name) = anc.file_name().and_then(|s| s.to_str()) else {
            break;
        };
        let low = name.to_ascii_lowercase();
        if low == "3rrr"
            || low == "pdata"
            || (!name.is_empty() && name.bytes().all(|b| b.is_ascii_digit()))
        {
            continue;
        }
        return match_token(name);
    }
    None
}

fn load_recipe_override(
    py: Python<'_>,
    recipe_opt: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<ProcessingRecipe>> {
    let Some(obj) = recipe_opt else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    if is_path_like(py, obj) {
        let p = extract_path(py, obj, "recipe")?;
        let r = ProcessingRecipe::read_json(&p).map_err(PyValueError::new_err)?;
        return Ok(Some(r));
    }
    let json_mod = py.import_bound("json")?;
    let dumped: String = json_mod.call_method1("dumps", (obj,))?.extract()?;
    let r: ProcessingRecipe = serde_json::from_str(&dumped)
        .map_err(|e| PyValueError::new_err(format!("invalid recipe dict: {e}")))?;
    Ok(Some(r))
}

fn apply_nus_method(recipe: &mut ProcessingRecipe, nus_method: &str) -> PyResult<()> {
    match nus_method.trim().to_ascii_lowercase().as_str() {
        "ist" => {
            if recipe.nus.is_some() {
                recipe.set_nus_method_fista(false);
            }
            Ok(())
        }
        "fista" => {
            if recipe.nus.is_some() {
                recipe.set_nus_method_fista(true);
            }
            Ok(())
        }
        "fidnet" | "fid-net" => Err(PyValueError::new_err(
            "nus_method='fidnet' requires a SHA-256-verified weight bundle via `ferric process --nus-method fidnet --fidnet-weights ...`",
        )),
        other => Err(PyValueError::new_err(format!(
            "unknown nus_method '{other}' (expected 'ist' or 'fista')"
        ))),
    }
}

fn check_si_product(dims: &[usize], max_axis: usize, max_total: u64, label: &str) -> PyResult<()> {
    let mut total: u64 = 1;
    for (i, &d) in dims.iter().enumerate() {
        if d < 2 || d > max_axis {
            return Err(PyValueError::new_err(format!(
                "{label} dim[{i}] size ({d}) must be in 2..={max_axis}"
            )));
        }
        total = total.checked_mul(d as u64).ok_or_else(|| {
            PyValueError::new_err(format!("{label} dimensions {dims:?} overflow u64"))
        })?;
    }
    if total > max_total {
        return Err(PyValueError::new_err(format!(
            "{label} dimensions {dims:?} = {total} exceed total element cap ({max_total})"
        )));
    }
    Ok(())
}

fn validate_zerofill_arg(
    zf: Option<usize>,
    dim_name: &str,
    max_dim: usize,
) -> PyResult<Option<usize>> {
    if let Some(n) = zf {
        if n < 2 || n > max_dim {
            return Err(PyValueError::new_err(format!(
                "zerofill for {dim_name} must be in 2..={max_dim}, got {n}"
            )));
        }
        Ok(Some(n))
    } else {
        Ok(None)
    }
}

fn recipe_to_pydict(py: Python<'_>, recipe: &ProcessingRecipe) -> PyResult<PyObject> {
    let val: Value = serde_json::to_value(recipe)
        .map_err(|e| PyValueError::new_err(format!("recipe serialization failed: {e}")))?;
    json_to_py(py, &val)
}

fn spectrum_2d_to_pydict(py: Python<'_>, spec: Spectrum2D) -> PyResult<PyObject> {
    let (ny, nx) = (spec.ny(), spec.nx());
    let arr = Array2::from_shape_vec((ny, nx), spec.data)
        .map_err(|e| PyValueError::new_err(format!("invalid 2D spectrum shape: {e}")))?;
    let out = PyDict::new_bound(py);
    out.set_item("name", &spec.name)?;
    out.set_item("data", arr.into_pyarray_bound(py))?;
    out.set_item("axis_h", axis_ppm_to_pyarray(py, &spec.axis_x))?;
    out.set_item("axis_n", axis_ppm_to_pyarray(py, &spec.axis_y))?;
    out.set_item("axis_x_meta", axis_ppm_to_meta(py, &spec.axis_x)?)?;
    out.set_item("axis_y_meta", axis_ppm_to_meta(py, &spec.axis_y)?)?;
    Ok(out.into_any().unbind())
}

fn spectrum_3d_to_pydict(py: Python<'_>, spec: Spectrum3D) -> PyResult<PyObject> {
    let (nz, ny, nx) = (spec.nz(), spec.ny(), spec.nx());
    let arr = Array3::from_shape_vec((nz, ny, nx), spec.data)
        .map_err(|e| PyValueError::new_err(format!("invalid 3D spectrum shape: {e}")))?;
    let out = PyDict::new_bound(py);
    out.set_item("name", &spec.name)?;
    out.set_item("experiment", &spec.exp)?;
    out.set_item("data", arr.into_pyarray_bound(py))?;
    out.set_item("axis_h", axis_ppm_to_pyarray(py, &spec.axis_x))?;
    out.set_item("axis_n", axis_ppm_to_pyarray(py, &spec.axis_y))?;
    out.set_item("axis_c", axis_ppm_to_pyarray(py, &spec.axis_z))?;
    out.set_item("axis_x_meta", axis_ppm_to_meta(py, &spec.axis_x)?)?;
    out.set_item("axis_y_meta", axis_ppm_to_meta(py, &spec.axis_y)?)?;
    out.set_item("axis_z_meta", axis_ppm_to_meta(py, &spec.axis_z)?)?;
    Ok(out.into_any().unbind())
}

fn read_fid_title(path: &Path) -> String {
    let pdata_dir = path.join("pdata").join("1");
    spectrum::read_bruker_pdata_title(&pdata_dir).unwrap_or_default()
}

// ============================================================================
// Exported Python functions
// ============================================================================

/// Read a raw 1D, 2D, or 3D Bruker or Varian FID directory into NumPy arrays and metadata.
///
/// The returned `axes` dicts include `group_delay`, `conjugate_for_fft`, `si`, and
/// `stored_proc` so they can be passed directly into `process_fid_1d`/`2d`/`3d`.
#[pyfunction]
#[pyo3(signature = (path, *, allow_truncated=false))]
pub fn read_fid(
    py: Python<'_>,
    path: &Bound<'_, PyAny>,
    allow_truncated: bool,
) -> PyResult<PyObject> {
    let path_str = extract_path(py, path, "path")?;
    let (raw, title) = run_released(py, move || {
        let p = Path::new(&path_str);
        let fid = fid::read_fid_auto_opts(p, allow_truncated).map_err(PyIOError::new_err)?;
        let title = read_fid_title(p);
        Ok((fid, title))
    })?;

    let out = PyDict::new_bound(py);
    out.set_item("title", title)?;
    match raw {
        RawFid::Dim1(f) => {
            out.set_item("ndim", 1usize)?;
            out.set_item("vendor", vendor_str(f.vendor))?;
            out.set_item("name", &f.name)?;
            out.set_item("pulprog", &f.pulse_program)?;
            out.set_item(
                "data",
                PyArray1::from_vec_bound(py, c64_to_numpy_c128(&f.data)),
            )?;
            let axes = PyList::empty_bound(py);
            axes.append(fid_axis_to_pydict(py, &f.axis_x, f.vendor, None)?)?;
            out.set_item("axes", axes)?;
            out.set_item("nus_schedule", py.None())?;
            out.set_item("truncated_traces", py.None())?;
        }
        RawFid::Dim2(f) => {
            let n0 = f.axis_x.complex_points;
            let n1_rows = f.axis_y.complex_points * 2;
            let c_data = c64_to_numpy_c128(&f.data);
            let arr = Array2::from_shape_vec((n1_rows, n0), c_data)
                .map_err(|e| PyValueError::new_err(format!("invalid 2D FID shape: {e}")))?;
            let nus_obj = f
                .nus_mask
                .as_ref()
                .map(|m| PyArray1::from_slice_bound(py, m).into_any().unbind());
            out.set_item("ndim", 2usize)?;
            out.set_item("vendor", vendor_str(f.vendor))?;
            out.set_item("name", &f.name)?;
            out.set_item("pulprog", &f.pulse_program)?;
            out.set_item("data", arr.into_pyarray_bound(py))?;
            let axes = PyList::empty_bound(py);
            axes.append(fid_axis_to_pydict(py, &f.axis_x, f.vendor, None)?)?;
            axes.append(fid_axis_to_pydict(
                py,
                &f.axis_y,
                f.vendor,
                nus_obj.as_ref().map(|o| o.clone_ref(py)),
            )?)?;
            out.set_item("axes", axes)?;
            out.set_item("nus_schedule", nus_obj.unwrap_or_else(|| py.None()))?;
            out.set_item("truncated_traces", f.truncated_traces)?;
        }
        RawFid::Dim3(f) => {
            let n0 = f.axis_x.complex_points;
            let n1 = f.axis_y.complex_points;
            let n2 = f.axis_z.complex_points;
            let c_data = c64_to_numpy_c128(&f.data);
            let arr = Array3::from_shape_vec((n2 * 2, n1 * 2, n0), c_data)
                .map_err(|e| PyValueError::new_err(format!("invalid 3D FID shape: {e}")))?;
            let nus_obj = if let Some(ref m) = f.nus_mask {
                let m2 = Array2::from_shape_vec((n2, n1), m.clone()).map_err(|e| {
                    PyValueError::new_err(format!("invalid 3D NUS mask shape: {e}"))
                })?;
                Some(m2.into_pyarray_bound(py).into_any().unbind())
            } else {
                None
            };
            out.set_item("ndim", 3usize)?;
            out.set_item("vendor", vendor_str(f.vendor))?;
            out.set_item("name", &f.name)?;
            out.set_item("pulprog", &f.pulse_program)?;
            out.set_item("data", arr.into_pyarray_bound(py))?;
            let axes = PyList::empty_bound(py);
            axes.append(fid_axis_to_pydict(py, &f.axis_x, f.vendor, None)?)?;
            axes.append(fid_axis_to_pydict(py, &f.axis_y, f.vendor, None)?)?;
            axes.append(fid_axis_to_pydict(
                py,
                &f.axis_z,
                f.vendor,
                nus_obj.as_ref().map(|o| o.clone_ref(py)),
            )?)?;
            out.set_item("axes", axes)?;
            out.set_item("nus_schedule", nus_obj.unwrap_or_else(|| py.None()))?;
            out.set_item("truncated_traces", f.truncated_traces)?;
        }
    }
    Ok(out.into_any().unbind())
}

/// Process a 1D FID directory or 1D NumPy array into `(ppm, intensity)`.
///
/// For raw NumPy arrays, pass either `axes=raw["axes"]` (preserving Bruker digital-filter
/// `group_delay`, `conjugate_for_fft`, `nucleus`, and stored `si`) or explicit `sw_hz`,
/// `obs_mhz`, `carrier_ppm`, and optional `group_delay` / `conjugate_for_fft` / `nucleus`.
/// When `recipe` is supplied, `auto_phase=None` and `baseline=None` preserve the recipe's
/// phase and baseline settings; explicit `True`/`False` values always override.
#[pyfunction]
#[pyo3(signature = (
    fid_or_path,
    *,
    axes=None,
    vendor=None,
    sw_hz=None,
    obs_mhz=None,
    carrier_ppm=None,
    group_delay=None,
    conjugate_for_fft=None,
    nucleus=None,
    zerofill=None,
    auto_phase=None,
    baseline=None,
    ph0_deg=None,
    ph1_deg=None,
    recipe=None,
    allow_truncated=false
))]
#[allow(clippy::too_many_arguments)]
pub fn process_fid_1d(
    py: Python<'_>,
    fid_or_path: &Bound<'_, PyAny>,
    axes: Option<&Bound<'_, PyList>>,
    vendor: Option<&str>,
    sw_hz: Option<f64>,
    obs_mhz: Option<f64>,
    carrier_ppm: Option<f64>,
    group_delay: Option<f64>,
    conjugate_for_fft: Option<bool>,
    nucleus: Option<&str>,
    zerofill: Option<usize>,
    auto_phase: Option<bool>,
    baseline: Option<bool>,
    ph0_deg: Option<f64>,
    ph1_deg: Option<f64>,
    recipe: Option<&Bound<'_, PyAny>>,
    allow_truncated: bool,
) -> PyResult<PyObject> {
    if let Some(p0) = ph0_deg {
        require_finite(p0, "ph0_deg")?;
    }
    if let Some(p1) = ph1_deg {
        require_finite(p1, "ph1_deg")?;
    }
    let zf = validate_zerofill_arg(zerofill, "1D FID", MAX_SI_1D)?;
    let recipe_override = load_recipe_override(py, recipe)?;
    let from_array = !is_path_like(py, fid_or_path);

    let fid1: Fid1D = if !from_array {
        if axes.is_some()
            || vendor.is_some()
            || sw_hz.is_some()
            || obs_mhz.is_some()
            || carrier_ppm.is_some()
            || group_delay.is_some()
            || conjugate_for_fft.is_some()
            || nucleus.is_some()
        {
            return Err(PyValueError::new_err(
                "axes, vendor, sw_hz, obs_mhz, carrier_ppm, group_delay, conjugate_for_fft, and nucleus cannot be passed with a FID directory path",
            ));
        }
        let path_str = extract_path(py, fid_or_path, "fid_or_path")?;
        run_released(py, move || {
            match fid::read_fid_auto_opts(&path_str, allow_truncated).map_err(PyIOError::new_err)? {
                RawFid::Dim1(f) => {
                    ensure_all_finite_complex(&f.data, "1D FID")?;
                    Ok(f)
                }
                RawFid::Dim2(_) => Err(PyValueError::new_err(
                    "expected a 1D FID directory, got 2D FID (use process_fid_2d)",
                )),
                RawFid::Dim3(_) => Err(PyValueError::new_err(
                    "expected a 1D FID directory, got 3D FID (use process_fid_3d)",
                )),
            }
        })?
    } else {
        let data = extract_complex_vec_1d(fid_or_path, "fid_or_path")?;
        let (ax, resolved_vendor) = if let Some(ax_list) = axes {
            if sw_hz.is_some() || obs_mhz.is_some() || carrier_ppm.is_some() {
                return Err(PyValueError::new_err(
                    "sw_hz, obs_mhz, and carrier_ppm cannot be passed together with axes",
                ));
            }
            if ax_list.len() != 1 {
                return Err(PyValueError::new_err(format!(
                    "axes must have length 1 for 1D FID, got {}",
                    ax_list.len()
                )));
            }
            let ax0 = ax_list
                .get_item(0)?
                .downcast_into::<PyDict>()
                .map_err(|_| PyTypeError::new_err("axes[0] must be a dict"))?;
            let (v, vendor_explicit) = resolve_array_vendor(&[&ax0], vendor)?;
            let mut m =
                axis_meta_from_dict(py, &ax0, 0, data.len(), "1H", QuadMode::Dqd, MAX_SI_1D)?;
            validate_vendor_for_stored_phases(&[&m], vendor_explicit)?;
            if let Some(gd) = group_delay {
                require_finite(gd, "group_delay")?;
                if gd < 0.0 {
                    return Err(PyValueError::new_err("group_delay must be >= 0"));
                }
                m.group_delay = gd;
            }
            if let Some(conj) = conjugate_for_fft {
                m.conjugate_for_fft = conj;
            }
            if let Some(nuc) = nucleus {
                m.label = nuc.to_string();
            }
            (m, v)
        } else {
            let (v, _vendor_explicit) = resolve_array_vendor(&[], vendor)?;
            let sw = sw_hz.ok_or_else(|| {
                PyValueError::new_err(
                    "sw_hz (or axes=raw['axes']) is required when passing a raw 1D NumPy FID array",
                )
            })?;
            let obs = obs_mhz.ok_or_else(|| {
                PyValueError::new_err(
                    "obs_mhz (or axes=raw['axes']) is required when passing a raw 1D NumPy FID array",
                )
            })?;
            let car = carrier_ppm.ok_or_else(|| {
                PyValueError::new_err(
                    "carrier_ppm (or axes=raw['axes']) is required when passing a raw 1D NumPy FID array",
                )
            })?;
            let m = build_axis_meta(
                nucleus.unwrap_or("1H"),
                data.len(),
                sw,
                obs,
                car,
                QuadMode::Dqd,
                group_delay.unwrap_or(0.0),
                conjugate_for_fft.unwrap_or(true),
            )?;
            (m, v)
        };
        Fid1D {
            name: "array_1d".to_string(),
            vendor: resolved_vendor,
            pulse_program: String::new(),
            axis_x: ax,
            data,
        }
    };

    let vendor = vendor_str(fid1.vendor).to_string();
    let pulprog = fid1.pulse_program.clone();
    let group_delay_used = fid1.axis_x.group_delay;
    let (ax_out, vals, rec_out) = run_released(py, move || {
        let has_recipe = recipe_override.is_some();
        let enforce_si_cap = from_array || zf.is_some() || has_recipe;
        let mut rec = recipe_override.unwrap_or_else(|| ProcessingRecipe::from_fid_1d(&fid1));
        if rec.dims.is_empty() {
            return Err(PyValueError::new_err(
                "recipe must contain at least 1 dimension for 1D processing",
            ));
        }
        // Keep the full 1D spectral width unless the caller supplies an explicit recipe ROI.
        if !has_recipe {
            rec.dims[0].roi_ppm = None;
        }
        if let Some(n) = zf {
            rec.dims[0].si = n;
        }
        if enforce_si_cap {
            check_si_product(
                &[rec.dims[0].si],
                MAX_SI_1D,
                MAX_SI_1D as u64,
                "1D recipe si",
            )?;
        }
        match (ph0_deg, ph1_deg) {
            (Some(p0), Some(p1)) => rec.dims[0].set_explicit_phase(p0, p1),
            (Some(p0), None) => rec.dims[0].set_explicit_phase(p0, 0.0),
            (None, Some(p1)) => rec.dims[0].set_explicit_phase(0.0, p1),
            (None, None) => {
                let want_auto = auto_phase.unwrap_or(!has_recipe);
                if want_auto {
                    rec.dims[0].set_auto_phase();
                } else if auto_phase == Some(false)
                    && matches!(
                        rec.dims[0].phase_source,
                        PhaseSource::Auto | PhaseSource::AutoChen2002
                    )
                {
                    rec.dims[0].phase_source = PhaseSource::DefaultZero;
                    rec.dims[0].p0_deg = Some(0.0);
                    rec.dims[0].p1_deg = Some(0.0);
                }
            }
        }
        match baseline {
            Some(true) => rec.dims[0].baseline = Some(BaselineConfig::default()),
            Some(false) => rec.dims[0].baseline = None,
            None => {
                if !has_recipe {
                    rec.dims[0].baseline = Some(BaselineConfig::default());
                }
            }
        }
        let (ax, y_f32) =
            process::process_fid_1d_mut(&fid1, &mut rec).map_err(PyValueError::new_err)?;
        let y_f64: Vec<f64> = y_f32.into_iter().map(f64::from).collect();
        Ok((ax, y_f64, rec))
    })?;

    let meta = PyDict::new_bound(py);
    meta.set_item("vendor", vendor)?;
    meta.set_item("pulprog", pulprog)?;
    meta.set_item("label", &ax_out.label)?;
    meta.set_item("obs_mhz", ax_out.obs_mhz)?;
    meta.set_item("sw_ppm", ax_out.sw_ppm())?;
    meta.set_item("first_ppm", ax_out.first_ppm)?;
    meta.set_item("step_ppm", ax_out.step_ppm)?;
    meta.set_item("size", ax_out.size)?;
    meta.set_item("group_delay", group_delay_used)?;
    meta.set_item("p0_deg", rec_out.dims[0].p0_deg)?;
    meta.set_item("p1_deg", rec_out.dims[0].p1_deg)?;

    let out = PyDict::new_bound(py);
    out.set_item("ppm", axis_ppm_to_pyarray(py, &ax_out))?;
    out.set_item("intensity", PyArray1::from_vec_bound(py, vals))?;
    out.set_item("metadata", meta)?;
    out.set_item("recipe", recipe_to_pydict(py, &rec_out)?)?;
    Ok(out.into_any().unbind())
}

/// Process a 2D FID directory or 2D hypercomplex NumPy array into a `Spectrum2D` dict.
///
/// Defaults match `ferric process` (when `auto_phase=None`, stored/`FnMODE` phases are kept;
/// pass `auto_phase=True` to force blind automatic phasing). For NUS NumPy arrays, pass
/// `nus_schedule=raw["nus_schedule"]`.
#[pyfunction]
#[pyo3(signature = (
    fid_or_path,
    *,
    axes=None,
    vendor=None,
    nus_schedule=None,
    nus_method="ist",
    zerofill=None,
    auto_phase=None,
    recipe=None,
    allow_truncated=false
))]
#[allow(clippy::too_many_arguments)]
pub fn process_fid_2d(
    py: Python<'_>,
    fid_or_path: &Bound<'_, PyAny>,
    axes: Option<&Bound<'_, PyList>>,
    vendor: Option<&str>,
    nus_schedule: Option<&Bound<'_, PyAny>>,
    nus_method: &str,
    zerofill: Option<(usize, usize)>,
    auto_phase: Option<bool>,
    recipe: Option<&Bound<'_, PyAny>>,
    allow_truncated: bool,
) -> PyResult<PyObject> {
    let zf_x = validate_zerofill_arg(zerofill.map(|z| z.0), "2D axis_x", MAX_SI_2D_AXIS)?;
    let zf_y = validate_zerofill_arg(zerofill.map(|z| z.1), "2D axis_y", MAX_SI_2D_AXIS)?;
    if let (Some(x), Some(y)) = (zf_x, zf_y) {
        check_si_product(&[x, y], MAX_SI_2D_AXIS, MAX_SI_2D_TOTAL, "2D zerofill")?;
    }
    let nus_owned = nus_method.to_string();
    let recipe_override = load_recipe_override(py, recipe)?;
    let from_array = !is_path_like(py, fid_or_path);

    let fid2: Fid2D = if !from_array {
        if axes.is_some() || vendor.is_some() || nus_schedule.is_some() {
            return Err(PyValueError::new_err(
                "axes, vendor, and nus_schedule cannot be passed with a FID directory path",
            ));
        }
        let path_str = extract_path(py, fid_or_path, "fid_or_path")?;
        run_released(py, move || {
            match fid::read_fid_auto_opts(&path_str, allow_truncated).map_err(PyIOError::new_err)? {
                RawFid::Dim2(f) => {
                    ensure_all_finite_complex(&f.data, "2D FID")?;
                    Ok(f)
                }
                RawFid::Dim1(_) => Err(PyValueError::new_err(
                    "expected a 2D FID directory, got 1D FID (use process_fid_1d)",
                )),
                RawFid::Dim3(_) => Err(PyValueError::new_err(
                    "expected a 2D FID directory, got 3D FID (use process_fid_3d)",
                )),
            }
        })?
    } else {
        let (data, n1_rows, n0) = extract_complex_arr_2d(fid_or_path, "fid_or_path")?;
        if n1_rows < 4 || n1_rows % 2 != 0 {
            return Err(PyValueError::new_err(format!(
                "raw 2D hypercomplex FID array must have an even number of indirect rows >= 4, got shape ({n1_rows}, {n0})"
            )));
        }
        let n1_cplx = n1_rows / 2;
        let ax_list = axes.ok_or_else(|| {
            PyValueError::new_err("axes=[ax_x, ax_y] is required when passing a raw 2D NumPy array")
        })?;
        if ax_list.len() != 2 {
            return Err(PyValueError::new_err(format!(
                "axes must have length 2 for 2D FID, got {}",
                ax_list.len()
            )));
        }
        let ax0 = ax_list
            .get_item(0)?
            .downcast_into::<PyDict>()
            .map_err(|_| PyTypeError::new_err("axes[0] must be a dict"))?;
        let ax1 = ax_list
            .get_item(1)?
            .downcast_into::<PyDict>()
            .map_err(|_| PyTypeError::new_err("axes[1] must be a dict"))?;
        let (resolved_vendor, vendor_explicit) = resolve_array_vendor(&[&ax0, &ax1], vendor)?;
        let axis_x = axis_meta_from_dict(py, &ax0, 0, n0, "1H", QuadMode::Dqd, MAX_SI_2D_AXIS)?;
        let axis_y = axis_meta_from_dict(
            py,
            &ax1,
            1,
            n1_cplx,
            "15N",
            QuadMode::States,
            MAX_SI_2D_AXIS,
        )?;
        validate_vendor_for_stored_phases(&[&axis_x, &axis_y], vendor_explicit)?;
        let nus_mask = match nus_schedule {
            Some(ns) if !ns.is_none() => Some(extract_nus_mask_2d(ns, n1_cplx)?),
            _ => match ax1.get_item("nus_schedule")? {
                Some(ns) if !ns.is_none() => Some(extract_nus_mask_2d(&ns, n1_cplx)?),
                _ => None,
            },
        };
        if nus_mask.is_none() && recipe_override.as_ref().is_some_and(|r| r.nus.is_some()) {
            return Err(PyValueError::new_err(
                "recipe contains a 'nus' section; nus_schedule is required for raw 2D NumPy array inputs",
            ));
        }
        Fid2D {
            name: "array_2d".to_string(),
            vendor: resolved_vendor,
            pulse_program: String::new(),
            axis_x,
            axis_y,
            data,
            nus_mask,
            truncated_traces: None,
        }
    };

    let vendor = vendor_str(fid2.vendor).to_string();
    let pulprog = fid2.pulse_program.clone();
    let is_nus = fid2.nus_mask.is_some();
    let truncated = fid2.truncated_traces;
    let has_recipe = recipe_override.is_some();
    let (spec, rec_out) = run_released(py, move || {
        let enforce_si_cap = from_array || zf_x.is_some() || zf_y.is_some() || has_recipe;
        let mut rec = recipe_override.unwrap_or_else(|| ProcessingRecipe::from_fid_2d(&fid2));
        if rec.dims.len() < 2 {
            return Err(PyValueError::new_err(
                "recipe must contain 2 dimensions for 2D processing",
            ));
        }
        apply_nus_method(&mut rec, &nus_owned)?;
        if let Some(n) = zf_x {
            rec.dims[0].si = n;
        }
        if let Some(n) = zf_y {
            rec.dims[1].si = n;
        }
        if enforce_si_cap {
            check_si_product(
                &[rec.dims[0].si, rec.dims[1].si],
                MAX_SI_2D_AXIS,
                MAX_SI_2D_TOTAL,
                "2D recipe si",
            )?;
        }
        match auto_phase {
            Some(true) => rec.set_auto_phase(),
            Some(false) => {
                for d in &mut rec.dims {
                    if matches!(
                        d.phase_source,
                        PhaseSource::Auto | PhaseSource::AutoChen2002
                    ) {
                        d.phase_source = PhaseSource::DefaultZero;
                        d.p0_deg = Some(0.0);
                        d.p1_deg = Some(0.0);
                    }
                }
            }
            None => {}
        }
        let s = process::process_fid_2d_mut(&fid2, &mut rec).map_err(PyValueError::new_err)?;
        Ok((s, rec))
    })?;

    let meta = PyDict::new_bound(py);
    meta.set_item("vendor", vendor)?;
    meta.set_item("pulprog", pulprog)?;
    meta.set_item("is_nus", is_nus)?;
    meta.set_item("truncated_traces", truncated)?;
    meta.set_item("shape", (spec.ny(), spec.nx()))?;
    meta.set_item("axis_x", axis_ppm_to_meta(py, &spec.axis_x)?)?;
    meta.set_item("axis_y", axis_ppm_to_meta(py, &spec.axis_y)?)?;

    let (ny, nx) = (spec.ny(), spec.nx());
    let arr = Array2::from_shape_vec((ny, nx), spec.data)
        .map_err(|e| PyValueError::new_err(format!("invalid 2D output shape: {e}")))?;
    let out = PyDict::new_bound(py);
    out.set_item("data", arr.into_pyarray_bound(py))?;
    out.set_item("axis_h", axis_ppm_to_pyarray(py, &spec.axis_x))?;
    out.set_item("axis_n", axis_ppm_to_pyarray(py, &spec.axis_y))?;
    out.set_item("metadata", meta)?;
    out.set_item("recipe", recipe_to_pydict(py, &rec_out)?)?;
    Ok(out.into_any().unbind())
}

/// Process a 3D FID directory or 3D hypercomplex NumPy array into a `Spectrum3D` dict.
///
/// Defaults match `ferric process` (when `auto_phase=None`, stored/`FnMODE` phases are kept;
/// pass `auto_phase=True` to force blind automatic phasing). For NUS NumPy arrays, pass
/// `nus_schedule=raw["nus_schedule"]`.
#[pyfunction]
#[pyo3(signature = (
    fid_or_path,
    *,
    axes=None,
    vendor=None,
    nus_schedule=None,
    exp_hint=None,
    nus_method="ist",
    zerofill=None,
    auto_phase=None,
    recipe=None,
    allow_truncated=false
))]
#[allow(clippy::too_many_arguments)]
pub fn process_fid_3d(
    py: Python<'_>,
    fid_or_path: &Bound<'_, PyAny>,
    axes: Option<&Bound<'_, PyList>>,
    vendor: Option<&str>,
    nus_schedule: Option<&Bound<'_, PyAny>>,
    exp_hint: Option<&str>,
    nus_method: &str,
    zerofill: Option<(usize, usize, usize)>,
    auto_phase: Option<bool>,
    recipe: Option<&Bound<'_, PyAny>>,
    allow_truncated: bool,
) -> PyResult<PyObject> {
    let zf_x = validate_zerofill_arg(zerofill.map(|z| z.0), "3D axis_x", MAX_SI_3D_AXIS)?;
    let zf_y = validate_zerofill_arg(zerofill.map(|z| z.1), "3D axis_y", MAX_SI_3D_AXIS)?;
    let zf_z = validate_zerofill_arg(zerofill.map(|z| z.2), "3D axis_z", MAX_SI_3D_AXIS)?;
    if let (Some(x), Some(y), Some(z)) = (zf_x, zf_y, zf_z) {
        check_si_product(&[x, y, z], MAX_SI_3D_AXIS, MAX_SI_3D_TOTAL, "3D zerofill")?;
    }
    let nus_owned = nus_method.to_string();
    let exp_hint_owned = exp_hint.map(str::to_string);
    let recipe_override = load_recipe_override(py, recipe)?;
    let from_array = !is_path_like(py, fid_or_path);

    let fid3: Fid3D = if !from_array {
        if axes.is_some() || vendor.is_some() || nus_schedule.is_some() {
            return Err(PyValueError::new_err(
                "axes, vendor, and nus_schedule cannot be passed with a FID directory path",
            ));
        }
        let path_str = extract_path(py, fid_or_path, "fid_or_path")?;
        run_released(py, move || {
            match fid::read_fid_auto_opts(&path_str, allow_truncated).map_err(PyIOError::new_err)? {
                RawFid::Dim3(f) => {
                    ensure_all_finite_complex(&f.data, "3D FID")?;
                    Ok(f)
                }
                RawFid::Dim1(_) => Err(PyValueError::new_err(
                    "expected a 3D FID directory, got 1D FID (use process_fid_1d)",
                )),
                RawFid::Dim2(_) => Err(PyValueError::new_err(
                    "expected a 3D FID directory, got 2D FID (use process_fid_2d)",
                )),
            }
        })?
    } else {
        let (data, n2_rows, n1_rows, n0) = extract_complex_arr_3d(fid_or_path, "fid_or_path")?;
        if n2_rows < 4 || n2_rows % 2 != 0 || n1_rows < 4 || n1_rows % 2 != 0 {
            return Err(PyValueError::new_err(format!(
                "raw 3D hypercomplex FID array must have even indirect dims >= 4, got shape ({n2_rows}, {n1_rows}, {n0})"
            )));
        }
        let ax_list = axes.ok_or_else(|| {
            PyValueError::new_err(
                "axes=[ax_x, ax_y, ax_z] is required when passing a raw 3D NumPy array",
            )
        })?;
        if ax_list.len() != 3 {
            return Err(PyValueError::new_err(format!(
                "axes must have length 3 for 3D FID, got {}",
                ax_list.len()
            )));
        }
        let ax0 = ax_list
            .get_item(0)?
            .downcast_into::<PyDict>()
            .map_err(|_| PyTypeError::new_err("axes[0] must be a dict"))?;
        let ax1 = ax_list
            .get_item(1)?
            .downcast_into::<PyDict>()
            .map_err(|_| PyTypeError::new_err("axes[1] must be a dict"))?;
        let ax2 = ax_list
            .get_item(2)?
            .downcast_into::<PyDict>()
            .map_err(|_| PyTypeError::new_err("axes[2] must be a dict"))?;
        let (resolved_vendor, vendor_explicit) =
            resolve_array_vendor(&[&ax0, &ax1, &ax2], vendor)?;
        let (n2_cplx, n1_cplx) = (n2_rows / 2, n1_rows / 2);
        let axis_x = axis_meta_from_dict(py, &ax0, 0, n0, "1H", QuadMode::Dqd, MAX_SI_3D_AXIS)?;
        let axis_y = axis_meta_from_dict(
            py,
            &ax1,
            1,
            n1_cplx,
            "15N",
            QuadMode::States,
            MAX_SI_3D_AXIS,
        )?;
        let axis_z = axis_meta_from_dict(
            py,
            &ax2,
            2,
            n2_cplx,
            "13C",
            QuadMode::States,
            MAX_SI_3D_AXIS,
        )?;
        validate_vendor_for_stored_phases(&[&axis_x, &axis_y, &axis_z], vendor_explicit)?;
        let nus_mask = match nus_schedule {
            Some(ns) if !ns.is_none() => Some(extract_nus_mask_3d(ns, n2_cplx, n1_cplx)?),
            _ => {
                let m2 = match ax2.get_item("nus_schedule")? {
                    Some(ns) if !ns.is_none() => Some(extract_nus_mask_3d(&ns, n2_cplx, n1_cplx)?),
                    _ => None,
                };
                let m1 = match ax1.get_item("nus_schedule")? {
                    Some(ns) if !ns.is_none() => Some(extract_nus_mask_3d(&ns, n2_cplx, n1_cplx)?),
                    _ => None,
                };
                match (m2, m1) {
                    (Some(a), Some(b)) => {
                        if a != b {
                            return Err(PyValueError::new_err(
                                "conflicting nus_schedule in axes[1] and axes[2]",
                            ));
                        }
                        Some(a)
                    }
                    (Some(a), None) | (None, Some(a)) => Some(a),
                    (None, None) => None,
                }
            }
        };
        if nus_mask.is_none() && recipe_override.as_ref().is_some_and(|r| r.nus.is_some()) {
            return Err(PyValueError::new_err(
                "recipe contains a 'nus' section; nus_schedule is required for raw 3D NumPy array inputs",
            ));
        }
        Fid3D {
            name: "array_3d".to_string(),
            vendor: resolved_vendor,
            pulse_program: String::new(),
            axis_x,
            axis_y,
            axis_z,
            data,
            nus_mask,
            truncated_traces: None,
        }
    };

    let vendor = vendor_str(fid3.vendor).to_string();
    let pulprog = fid3.pulse_program.clone();
    let is_nus = fid3.nus_mask.is_some();
    let truncated = fid3.truncated_traces;
    let has_recipe = recipe_override.is_some();
    let (spec, rec_out) = run_released(py, move || {
        let enforce_si_cap =
            from_array || zf_x.is_some() || zf_y.is_some() || zf_z.is_some() || has_recipe;
        let exp = process::resolve_3d_experiment_label(&fid3, exp_hint_owned.as_deref());
        let mut rec = recipe_override.unwrap_or_else(|| ProcessingRecipe::from_fid_3d(&fid3));
        if rec.dims.len() < 3 {
            return Err(PyValueError::new_err(
                "recipe must contain 3 dimensions for 3D processing",
            ));
        }
        apply_nus_method(&mut rec, &nus_owned)?;
        if let Some(n) = zf_x {
            rec.dims[0].si = n;
        }
        if let Some(n) = zf_y {
            rec.dims[1].si = n;
        }
        if let Some(n) = zf_z {
            rec.dims[2].si = n;
        }
        if enforce_si_cap {
            check_si_product(
                &[rec.dims[0].si, rec.dims[1].si, rec.dims[2].si],
                MAX_SI_3D_AXIS,
                MAX_SI_3D_TOTAL,
                "3D recipe si",
            )?;
        }
        match auto_phase {
            Some(true) => rec.set_auto_phase(),
            Some(false) => {
                for d in &mut rec.dims {
                    if matches!(
                        d.phase_source,
                        PhaseSource::Auto | PhaseSource::AutoChen2002
                    ) {
                        d.phase_source = PhaseSource::DefaultZero;
                        d.p0_deg = Some(0.0);
                        d.p1_deg = Some(0.0);
                    }
                }
            }
            None => {}
        }
        let s =
            process::process_fid_3d_mut(&fid3, &exp, &mut rec).map_err(PyValueError::new_err)?;
        Ok((s, rec))
    })?;

    let meta = PyDict::new_bound(py);
    meta.set_item("vendor", vendor)?;
    meta.set_item("pulprog", pulprog)?;
    meta.set_item("is_nus", is_nus)?;
    meta.set_item("truncated_traces", truncated)?;
    meta.set_item("shape", (spec.nz(), spec.ny(), spec.nx()))?;
    meta.set_item("axis_x", axis_ppm_to_meta(py, &spec.axis_x)?)?;
    meta.set_item("axis_y", axis_ppm_to_meta(py, &spec.axis_y)?)?;
    meta.set_item("axis_z", axis_ppm_to_meta(py, &spec.axis_z)?)?;

    let (nz, ny, nx) = (spec.nz(), spec.ny(), spec.nx());
    let arr = Array3::from_shape_vec((nz, ny, nx), spec.data)
        .map_err(|e| PyValueError::new_err(format!("invalid 3D output shape: {e}")))?;
    let out = PyDict::new_bound(py);
    out.set_item("experiment", &spec.exp)?;
    out.set_item("data", arr.into_pyarray_bound(py))?;
    out.set_item("axis_h", axis_ppm_to_pyarray(py, &spec.axis_x))?;
    out.set_item("axis_n", axis_ppm_to_pyarray(py, &spec.axis_y))?;
    out.set_item("axis_c", axis_ppm_to_pyarray(py, &spec.axis_z))?;
    out.set_item("metadata", meta)?;
    out.set_item("recipe", recipe_to_pydict(py, &rec_out)?)?;
    Ok(out.into_any().unbind())
}

/// Read a processed 2D spectrum (Bruker `pdata`, NMRPipe `.ft2`, or Sparky `.ucsf`).
#[pyfunction]
pub fn read_spectrum_2d(py: Python<'_>, path: &Bound<'_, PyAny>) -> PyResult<PyObject> {
    let path_str = extract_path(py, path, "path")?;
    let spec = run_released(py, move || {
        let p = Path::new(&path_str);
        if let Some(ndim) = detect_spectrum_ndim(p)? {
            if ndim != 2 {
                return Err(PyValueError::new_err(format!(
                    "expected a 2D spectrum, got {ndim}D file/directory: {path_str}"
                )));
            }
        }
        if p.is_dir() {
            spectrum::read_bruker_pdata_2d(p)
        } else if p.file_name().and_then(|s| s.to_str()) == Some("2rr") {
            spectrum::read_bruker_pdata_2d(p.parent().unwrap_or(p))
        } else if is_ucsf_file(p) {
            spectrum::read_ucsf_2d(p)
        } else {
            spectrum::read_nmrpipe_2d(p)
        }
        .map_err(PyIOError::new_err)
    })?;
    spectrum_2d_to_pydict(py, spec)
}

/// Read a processed 3D spectrum (Bruker `pdata`, NMRPipe `.ft3`, or Sparky `.ucsf`).
#[pyfunction]
#[pyo3(signature = (path, *, exp=None))]
pub fn read_spectrum_3d(
    py: Python<'_>,
    path: &Bound<'_, PyAny>,
    exp: Option<&str>,
) -> PyResult<PyObject> {
    let path_str = extract_path(py, path, "path")?;
    let exp_opt = exp.map(|s| s.trim().to_ascii_uppercase());
    let spec = run_released(py, move || {
        let p = Path::new(&path_str);
        if let Some(ndim) = detect_spectrum_ndim(p)? {
            if ndim != 3 {
                return Err(PyValueError::new_err(format!(
                    "expected a 3D spectrum, got {ndim}D file/directory: {path_str}"
                )));
            }
        }
        let exp_owned = exp_opt
            .or_else(|| infer_3d_exp_from_path(p))
            .ok_or_else(|| {
                PyValueError::new_err(
                    "could not infer 3D experiment label from path; please pass exp=...",
                )
            })?;
        if p.is_dir() {
            spectrum::read_bruker_pdata_3d(p, &exp_owned)
        } else if p.file_name().and_then(|s| s.to_str()) == Some("3rrr") {
            spectrum::read_bruker_pdata_3d(p.parent().unwrap_or(p), &exp_owned)
        } else if is_ucsf_file(p) {
            spectrum::read_ucsf_3d(p, &exp_owned)
        } else {
            spectrum::read_nmrpipe_3d(p, &exp_owned)
        }
        .map_err(PyIOError::new_err)
    })?;
    spectrum_3d_to_pydict(py, spec)
}
