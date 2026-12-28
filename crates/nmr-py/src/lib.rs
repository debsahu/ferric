//! Pure-Rust `PyO3` / `maturin` Python bindings (`ferric_nmr`) for `nmr-core`.
//!
//! Provenance: Original clean-room thin wrapper around `nmr-core` public APIs
//! (`docs/specs/00-architecture.md` through `docs/specs/26-clean-room-2d-chem-engine.md`).
//! Licensed under the MIT License; zero third-party GPL/AGPL or proprietary code.

// `pyo3 0.22` `#[pyfunction]` macro expansion emits `.map_err(Into::into)` on `PyResult` returns.
#![allow(clippy::useless_conversion)]

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use nmr_core::chem_analyt::conformer_gen::{
    self, conformer_to_sdf_block, conformer_to_xyz, ConformerGenConfig,
};
use nmr_core::chem_analyt::conformer_shifts::compute_boltzmann_weights;
use nmr_core::chem_analyt::elucidation::{
    self, CandidateValidationSpec, ForwardSimulationConfig, ObservedSpectra, ScoringConfig,
    SuggestionConfig,
};
use nmr_core::chem_analyt::familiarity::SignalFamiliarity;
use nmr_core::chem_analyt::heteronuclei_nmrexp::{
    self, HeteroNucleus, HeteroPredictorMode, HeteroShiftPrediction,
};
use nmr_core::chem_analyt::isomer_search::{self, IsomerExpansionConfig};
use nmr_core::chem_analyt::nmr_predict::{
    self, NmrNucleus, NmrPredictOptions, NmrPrediction, NmrSignal,
};
use nmr_core::chem_analyt::AnalytMol;
use nmr_core::dosy::{self, DosyExpModelFit, DosyFitConfig, ModelSelectionCriterion};
use nmr_core::evo_graph::{self, EvoGraphConfig};
use nmr_core::multiplet::{self, MultipletConfig};
use nmr_core::nef;
use nmr_core::neural_picker::{self, NeuralPickerConfig};
use nmr_core::nmrstar::{self, Reference};
use nmr_core::peaks::{self, Peak};
use nmr_core::picker::{self, PickerConfig};
use nmr_core::potenci::{self, PotenciConditions, PotenciResidueShifts};
use nmr_core::priors::Priors;
use nmr_core::sequence;
use nmr_core::solver::{self, AnnealConfig, ScoreConfig};
use nmr_core::spectrum::{AxisPpm, Spectrum2D};
use nmr_core::spinsystems::{self, Tolerances};
use nmr_core::xeasy_io::{self, ProtEntry, ProtList, XeasyPeak, XeasyPeakList};
use nmr_core::VERSION;
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIOError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList};
use serde_json::Value;
use std::panic::{catch_unwind, AssertUnwindSafe};

mod fid_py;
mod idp_joint_py;
mod zz_exchange_py;

// ============================================================================
// Internal conversion, validation & GIL/panic safety helpers
// ============================================================================

/// Release the Python GIL while executing `f`, converting any Rust panic into `PyRuntimeError`.
pub(crate) fn run_released<T, F>(py: Python<'_>, f: F) -> PyResult<T>
where
    T: Send,
    F: FnOnce() -> PyResult<T> + Send,
{
    let outcome = py.allow_threads(|| catch_unwind(AssertUnwindSafe(f)));
    match outcome {
        Ok(res) => res,
        Err(payload) => {
            let msg = payload
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("unexpected internal error in nmr-core");
            Err(PyRuntimeError::new_err(format!(
                "ferric_nmr internal error: {msg}"
            )))
        }
    }
}

/// Extract a filesystem path from a `str` or any `os.PathLike` (e.g. `pathlib.Path`).
pub(crate) fn extract_path(py: Python<'_>, obj: &Bound<'_, PyAny>, name: &str) -> PyResult<String> {
    if let Ok(s) = obj.extract::<String>() {
        return Ok(s);
    }
    let os_mod = py.import_bound("os")?;
    let fspath = os_mod
        .call_method1("fspath", (obj,))
        .map_err(|_| PyTypeError::new_err(format!("{name} must be a str or os.PathLike")))?;
    if let Ok(s) = fspath.extract::<String>() {
        return Ok(s);
    }
    if let Ok(b) = fspath.extract::<Vec<u8>>() {
        return String::from_utf8(b)
            .map_err(|_| PyValueError::new_err(format!("{name} bytes path must be valid UTF-8")));
    }
    Err(PyTypeError::new_err(format!(
        "{name} must be a str or os.PathLike"
    )))
}

/// Extract either a path (`str` / `os.PathLike`) or raw text content (`str`).
/// Returns `(value, from_pathlike)`.
fn extract_path_or_text(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<(String, bool)> {
    if let Ok(s) = obj.extract::<String>() {
        return Ok((s, false));
    }
    let s = extract_path(py, obj, name)?;
    Ok((s, true))
}

pub(crate) fn json_to_py(py: Python<'_>, val: &Value) -> PyResult<PyObject> {
    match val {
        Value::Null => Ok(py.None()),
        Value::Bool(b) => Ok(PyBool::new_bound(py, *b).to_owned().into_any().unbind()),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i.into_py(py))
            } else if let Some(u) = n.as_u64() {
                Ok(u.into_py(py))
            } else if let Some(f) = n.as_f64() {
                Ok(f.into_py(py))
            } else {
                Err(PyValueError::new_err(format!(
                    "unsupported JSON number: {n}"
                )))
            }
        }
        Value::String(s) => Ok(s.into_py(py)),
        Value::Array(items) => {
            let list = PyList::empty_bound(py);
            for item in items {
                list.append(json_to_py(py, item)?)?;
            }
            Ok(list.into_any().unbind())
        }
        Value::Object(map) => {
            let dict = PyDict::new_bound(py);
            for (k, v) in map {
                dict.set_item(k, json_to_py(py, v)?)?;
            }
            Ok(dict.into_any().unbind())
        }
    }
}

fn reject_complex_array(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<()> {
    if let Ok(dtype) = obj.getattr("dtype") {
        if let Ok(kind_obj) = dtype.getattr("kind") {
            if let Ok(kind) = kind_obj.extract::<String>() {
                if kind == "c" {
                    return Err(PyValueError::new_err(format!(
                        "{name} has complex dtype; complex arrays are not supported (pass array.real after phasing)"
                    )));
                }
            }
        }
    }
    Ok(())
}

fn extract_f64_1d(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    reject_complex_array(obj, name)?;
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        let view = arr.as_array();
        return Ok(view.iter().copied().collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
        let view = arr.as_array();
        return Ok(view.iter().map(|&v| v as f64).collect());
    }
    if obj.hasattr("__array_interface__")? || obj.hasattr("astype")? {
        if let Ok(casted) = obj.call_method1("astype", ("float64",)) {
            if let Ok(arr) = casted.extract::<PyReadonlyArray1<'_, f64>>() {
                let view = arr.as_array();
                return Ok(view.iter().copied().collect());
            }
        }
    }
    if let Ok(vec) = obj.extract::<Vec<f64>>() {
        return Ok(vec);
    }
    Err(PyTypeError::new_err(format!(
        "{name} must be a 1D numeric NumPy array or sequence of floats"
    )))
}

fn extract_f32_2d(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<(Vec<f32>, usize, usize)> {
    reject_complex_array(obj, name)?;
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let shape = arr.shape();
        let (ny, nx) = (shape[0], shape[1]);
        let view = arr.as_array();
        let mut out = Vec::with_capacity(ny * nx);
        for v in view.iter() {
            out.push(*v as f32);
        }
        return Ok((out, ny, nx));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f32>>() {
        let shape = arr.shape();
        let (ny, nx) = (shape[0], shape[1]);
        let view = arr.as_array();
        let mut out = Vec::with_capacity(ny * nx);
        for v in view.iter() {
            out.push(*v);
        }
        return Ok((out, ny, nx));
    }
    if obj.hasattr("astype")? {
        if let Ok(casted) = obj.call_method1("astype", ("float64",)) {
            if let Ok(arr) = casted.extract::<PyReadonlyArray2<'_, f64>>() {
                let shape = arr.shape();
                let (ny, nx) = (shape[0], shape[1]);
                let view = arr.as_array();
                let mut out = Vec::with_capacity(ny * nx);
                for v in view.iter() {
                    out.push(*v as f32);
                }
                return Ok((out, ny, nx));
            }
        }
    }
    Err(PyTypeError::new_err(format!(
        "{name} must be a 2D numeric NumPy array"
    )))
}

fn build_axis_from_coords(label: &str, coords: &[f64], obs_mhz: f64) -> PyResult<AxisPpm> {
    if !obs_mhz.is_finite() || obs_mhz <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "obs_mhz for axis '{label}' must be finite and positive, got {obs_mhz}"
        )));
    }
    if coords.len() < 3 {
        return Err(PyValueError::new_err(format!(
            "axis '{label}' must have at least 3 points, got {}",
            coords.len()
        )));
    }
    if coords.iter().any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err(format!(
            "axis '{label}' contains non-finite values"
        )));
    }
    let first = coords[0];
    let last = coords[coords.len() - 1];
    let step = (last - first) / ((coords.len() - 1) as f64);
    if !step.is_finite() || step.abs() <= f64::EPSILON {
        return Err(PyValueError::new_err(format!(
            "axis '{label}' must have a non-zero span"
        )));
    }
    let tol = (0.05 * step.abs()).max(0.001);
    for (i, &val) in coords.iter().enumerate() {
        if i > 0 && (val - coords[i - 1]) * step <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "axis '{label}' must be strictly monotonic (non-monotonic at index {i}: {} -> {val})",
                coords[i - 1]
            )));
        }
        let expected = first + (i as f64) * step;
        if (val - expected).abs() > tol {
            return Err(PyValueError::new_err(format!(
                "axis '{label}' must be uniformly spaced (index {i} is {val}, expected {expected:.6}, step {step:.6})"
            )));
        }
    }
    Ok(AxisPpm {
        label: label.to_string(),
        size: coords.len(),
        first_ppm: first,
        step_ppm: step,
        obs_mhz,
    })
}

fn familiarity_to_pydict(py: Python<'_>, fam: &SignalFamiliarity) -> PyResult<PyObject> {
    let d = PyDict::new_bound(py);
    d.set_item("is_familiar", fam.is_familiar)?;
    d.set_item("unfamiliar", !fam.is_familiar)?;
    d.set_item("score", fam.score)?;
    d.set_item("support_r1", fam.support_r1)?;
    d.set_item("support_r2", fam.support_r2)?;
    d.set_item("sigma_multiplier", fam.sigma_multiplier)?;
    d.set_item("reason", fam.reason.as_deref())?;
    d.set_item("warning", fam.reason.as_deref())?;
    d.set_item("insufficient_data", fam.insufficient_data)?;
    Ok(d.into_any().unbind())
}

fn signal_to_pydict(py: Python<'_>, sig: &NmrSignal, nuc: NmrNucleus) -> PyResult<PyObject> {
    let d = PyDict::new_bound(py);
    d.set_item("atoms", &sig.atoms)?;
    d.set_item("shift_ppm", sig.shift_ppm)?;
    d.set_item("sd_ppm", sig.sd_ppm)?;
    let (lo68, hi68) = sig.interval_68_ppm();
    let (lo95, hi95) = sig.interval_95_ppm();
    d.set_item("interval_68_ppm", (lo68, hi68))?;
    d.set_item("interval_95_ppm", (lo95, hi95))?;
    d.set_item("nuclei", sig.nuclei)?;
    d.set_item("multiplicity", sig.multiplicity())?;
    d.set_item("broad", sig.broad)?;
    d.set_item("group_label", &sig.group_label)?;
    d.set_item("source", sig.source.as_str())?;
    d.set_item("quality", sig.quality(nuc).as_str())?;
    d.set_item("sphere_level", sig.sphere_level)?;
    d.set_item("solvent", &sig.solvent)?;
    match &sig.familiarity {
        Some(fam) => {
            d.set_item("familiarity", familiarity_to_pydict(py, fam)?)?;
            d.set_item("is_familiar", fam.is_familiar)?;
            d.set_item("unfamiliar", !fam.is_familiar)?;
            d.set_item("warning", fam.reason.as_deref())?;
            d.set_item("insufficient_data", fam.insufficient_data)?;
        }
        None => {
            d.set_item("familiarity", py.None())?;
            d.set_item("is_familiar", py.None())?;
            d.set_item("unfamiliar", py.None())?;
            d.set_item("warning", py.None())?;
            d.set_item("insufficient_data", false)?;
        }
    }
    let couplings = PyList::empty_bound(py);
    for c in &sig.couplings {
        let cd = PyDict::new_bound(py);
        cd.set_item("j_hz", c.j_hz)?;
        cd.set_item("count", c.count)?;
        cd.set_item("coupled_atoms", &c.coupled_atoms)?;
        cd.set_item("kind", &c.kind)?;
        couplings.append(cd)?;
    }
    d.set_item("couplings", couplings)?;
    Ok(d.into_any().unbind())
}

fn prediction_list(py: Python<'_>, pred: &NmrPrediction) -> PyResult<PyObject> {
    let list = PyList::empty_bound(py);
    for sig in &pred.signals {
        list.append(signal_to_pydict(py, sig, pred.nucleus)?)?;
    }
    Ok(list.into_any().unbind())
}

fn hetero_to_pydict(py: Python<'_>, p: &HeteroShiftPrediction) -> PyResult<PyObject> {
    let d = PyDict::new_bound(py);
    d.set_item("nucleus", p.nucleus.as_str())?;
    d.set_item("atom_indices", &p.atom_indices)?;
    d.set_item("shift_ppm", p.shift_ppm)?;
    d.set_item("sigma_ppm", p.sigma_ppm)?;
    d.set_item("reference", &p.reference)?;
    d.set_item("environment_label", &p.environment_label)?;
    d.set_item("h_count", p.h_count)?;
    d.set_item("multiplicity", &p.multiplicity)?;
    d.set_item("source", &p.source)?;
    match &p.familiarity {
        Some(fam) => {
            d.set_item("familiarity", familiarity_to_pydict(py, fam)?)?;
            d.set_item("is_familiar", fam.is_familiar)?;
            d.set_item("unfamiliar", !fam.is_familiar)?;
            d.set_item("warning", fam.reason.as_deref())?;
            d.set_item("insufficient_data", fam.insufficient_data)?;
            let label = if !fam.is_familiar {
                "unfamiliar chemistry warning: widened ±σ (uncalibrated; atom environment outside training support)"
            } else if fam.insufficient_data {
                "insufficient calibration data (not calibrated)"
            } else if p.source == heteronuclei_nmrexp::NMREXP_GNN_SOURCE_TAG {
                "within training environment support"
            } else {
                heteronuclei_nmrexp::NMREXP_RULE_UNCERTAINTY_LABEL
            };
            d.set_item("uncertainty_label", label)?;
        }
        None => {
            d.set_item("familiarity", py.None())?;
            d.set_item("is_familiar", py.None())?;
            d.set_item("unfamiliar", py.None())?;
            d.set_item("warning", py.None())?;
            d.set_item("insufficient_data", false)?;
            d.set_item("uncertainty_label", "familiarity check unavailable")?;
        }
    }
    let couplings = PyList::empty_bound(py);
    for c in &p.couplings {
        let cd = PyDict::new_bound(py);
        cd.set_item("j_hz", c.j_hz)?;
        cd.set_item("n_bonds", c.n_bonds)?;
        cd.set_item("partner_element", &c.partner_element)?;
        cd.set_item("partner_atoms", &c.partner_atoms)?;
        cd.set_item("multiplicity_count", c.multiplicity_count)?;
        cd.set_item("label", &c.label)?;
        couplings.append(cd)?;
    }
    d.set_item("couplings", couplings)?;
    Ok(d.into_any().unbind())
}

fn potenci_to_pydict(py: Python<'_>, r: &PotenciResidueShifts) -> PyResult<PyObject> {
    let d = PyDict::new_bound(py);
    d.set_item("res_index", r.res_index)?;
    d.set_item("aa", r.aa.to_string())?;
    d.set_item("hn", r.hn)?;
    d.set_item("n15", r.n15)?;
    d.set_item("ca", r.ca)?;
    d.set_item("cb", r.cb)?;
    d.set_item("c_prime", r.c_prime)?;
    d.set_item("ha", r.ha)?;
    Ok(d.into_any().unbind())
}

fn peak_to_pydict(py: Python<'_>, p: &Peak) -> PyResult<PyObject> {
    let d = PyDict::new_bound(py);
    d.set_item("exp", &p.exp)?;
    d.set_item("h", p.h)?;
    d.set_item("n", p.n)?;
    d.set_item("c", p.c)?;
    d.set_item("sign", p.sign)?;
    d.set_item("height", p.height)?;
    d.set_item("volume", p.volume)?;
    d.set_item("h2", p.h2)?;
    Ok(d.into_any().unbind())
}

pub(crate) fn root_label_priority(exp: &str) -> Option<u8> {
    match exp {
        "HSQC" => Some(0),
        "15NHSQC" | "N15HSQC" => Some(1),
        "TROSY" | "15NTROSY" | "N15TROSY" | "HSQCTROSY" => Some(2),
        _ => None,
    }
}

fn normalize_and_validate_experiment(raw: &str) -> PyResult<String> {
    let norm = raw.trim().to_ascii_uppercase().replace(['(', ')', '-'], "");
    let exp = match norm.as_str() {
        "HN_CA_HA" | "HNCA_HA" => "HNCAHA".to_string(),
        "HBHACONNH" | "HBHACOCANH" | "HBHA_CO_NH" | "HBHA_CONH" => "HBHACONH".to_string(),
        "AROMC13HSQC" => "AROM_C13HSQC".to_string(),
        "AROMHCCHTOCSY" | "AROMHCCHCOSY" => "AROM_HCCH_TOCSY".to_string(),
        "HISLRN15HMQC" | "LRN15HMQC" => "HIS_LR_N15HMQC".to_string(),
        "TRPINDN15HSQC" => "TRP_IND_N15HSQC".to_string(),
        "AROMHBNOE" => "AROM_HB_NOE".to_string(),
        "HBCBGCDCE" => "HBCBCGCDCEHE".to_string(),
        "HBCBGCDHD" => "HBCBCGCDHD".to_string(),
        _ => norm,
    };
    if root_label_priority(&exp).is_none() && !peaks::is_known_experiment(&exp) {
        return Err(PyValueError::new_err(format!(
            "unknown experiment '{raw}'; expected one of {:?} (or 15N-HSQC/TROSY root alias)",
            peaks::ALL_EXPERIMENT_NAMES
        )));
    }
    Ok(exp)
}

pub(crate) fn select_single_hsqc_root_list(
    all_peaks: Vec<Peak>,
) -> PyResult<(Vec<Peak>, String, Vec<String>)> {
    let sel = spinsystems::select_canonical_root_peaks(&all_peaks, &Tolerances::default());
    let Some(winner) = sel.winner_label else {
        return Err(PyValueError::new_err("an HSQC peak list is required"));
    };
    Ok((sel.peaks, winner, sel.warnings))
}

pub(crate) fn emit_python_warnings(py: Python<'_>, warnings: &[String]) -> PyResult<()> {
    if warnings.is_empty() {
        return Ok(());
    }
    let warnings_mod = py.import_bound("warnings")?;
    let user_warn = py.get_type_bound::<pyo3::exceptions::PyUserWarning>();
    for msg in warnings {
        warnings_mod.call_method1("warn", (msg.as_str(), &user_warn))?;
    }
    Ok(())
}

fn validate_star_token(token: &str, label: &str) -> PyResult<()> {
    if token.is_empty() || token.chars().any(char::is_whitespace) {
        return Err(PyValueError::new_err(format!(
            "{label} must be non-empty and contain no whitespace, got {token:?}"
        )));
    }
    if token.starts_with(['#', '\'', '"', ';']) {
        return Err(PyValueError::new_err(format!(
            "{label} must not start with STAR quote or comment character, got {token:?}"
        )));
    }
    let low = token.to_ascii_lowercase();
    if matches!(
        low.as_str(),
        "loop_" | "stop_" | "save_" | "data_" | "global_"
    ) {
        return Err(PyValueError::new_err(format!(
            "{label} must not be a reserved NMR-STAR keyword, got {token:?}"
        )));
    }
    Ok(())
}

pub(crate) fn require_finite(val: f64, label: &str) -> PyResult<f64> {
    if !val.is_finite() {
        return Err(PyValueError::new_err(format!(
            "{label} must be finite, got {val}"
        )));
    }
    Ok(val)
}

const ALLOWED_PEAK_KEYS: &[&str] = &["exp", "h", "n", "c", "h2", "sign", "height", "volume"];

fn pydict_to_peak(obj: &Bound<'_, PyAny>) -> PyResult<Peak> {
    let d = obj
        .downcast::<PyDict>()
        .map_err(|_| PyTypeError::new_err("each peak must be a dict"))?;
    let mut unknown = Vec::new();
    for k_obj in d.keys().iter() {
        let k: String = k_obj
            .extract()
            .map_err(|_| PyTypeError::new_err("peak dict keys must be strings"))?;
        if !ALLOWED_PEAK_KEYS.contains(&k.as_str()) {
            unknown.push(k);
        }
    }
    if !unknown.is_empty() {
        unknown.sort();
        return Err(PyValueError::new_err(format!(
            "unknown peak dict key(s): {}; allowed keys are {:?}",
            unknown.join(", "),
            ALLOWED_PEAK_KEYS
        )));
    }
    let raw_exp: String = d
        .get_item("exp")?
        .ok_or_else(|| PyValueError::new_err("peak dict missing required key 'exp'"))?
        .extract()?;
    let exp = normalize_and_validate_experiment(&raw_exp)?;
    let h = require_finite(
        d.get_item("h")?
            .ok_or_else(|| PyValueError::new_err("peak dict missing required key 'h'"))?
            .extract()?,
        "peak 'h'",
    )?;
    let n = require_finite(
        d.get_item("n")?
            .ok_or_else(|| PyValueError::new_err("peak dict missing required key 'n'"))?
            .extract()?,
        "peak 'n'",
    )?;
    let c: Option<f64> = match d.get_item("c")? {
        Some(v) if !v.is_none() => Some(require_finite(v.extract()?, "peak 'c'")?),
        _ => None,
    };
    let sign: i32 = match d.get_item("sign")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => 1,
    };
    let height: Option<f64> = match d.get_item("height")? {
        Some(v) if !v.is_none() => Some(require_finite(v.extract()?, "peak 'height'")?),
        _ => None,
    };
    let volume: Option<f64> = match d.get_item("volume")? {
        Some(v) if !v.is_none() => Some(require_finite(v.extract()?, "peak 'volume'")?),
        _ => None,
    };
    let h2: Option<f64> = match d.get_item("h2")? {
        Some(v) if !v.is_none() => Some(require_finite(v.extract()?, "peak 'h2'")?),
        _ => None,
    };
    Ok(Peak {
        exp,
        h,
        n,
        c,
        sign,
        height,
        volume,
        h2,
    })
}

fn dosy_fit_to_pydict(py: Python<'_>, fit: &DosyExpModelFit) -> PyResult<PyObject> {
    let d = PyDict::new_bound(py);
    d.set_item("k_components", fit.k_components)?;
    let comps = PyList::empty_bound(py);
    for c in &fit.components {
        let cd = PyDict::new_bound(py);
        cd.set_item("amplitude", c.amplitude)?;
        cd.set_item("fraction", c.fraction)?;
        cd.set_item("d_m2_s", c.d_m2_s)?;
        cd.set_item("log10_d", c.log10_d)?;
        cd.set_item("ci95_d_m2_s", (c.ci95_d_m2_s.0, c.ci95_d_m2_s.1))?;
        cd.set_item("sd_log10_d", c.sd_log10_d)?;
        comps.append(cd)?;
    }
    d.set_item("components", comps)?;
    d.set_item("rss", fit.rss)?;
    d.set_item("rmse", fit.rmse)?;
    d.set_item("aic", fit.aic)?;
    d.set_item("bic", fit.bic)?;
    d.set_item("is_well_resolved", fit.is_well_resolved)?;
    d.set_item("lm_iterations", fit.lm_iterations)?;
    d.set_item(
        "fitted_curve",
        PyArray1::from_slice_bound(py, &fit.fitted_curve),
    )?;
    d.set_item("residuals", PyArray1::from_slice_bound(py, &fit.residuals))?;
    Ok(d.into_any().unbind())
}

fn reference_to_pydict(py: Python<'_>, r: &Reference) -> PyResult<PyObject> {
    let d = PyDict::new_bound(py);
    d.set_item("sequence", &r.sequence)?;
    d.set_item("seq_ids", &r.seq_ids)?;
    d.set_item("one_letter", r.one_letter())?;
    let shifts = PyList::empty_bound(py);
    for (&(idx, ref atom), &val) in &r.shifts {
        let row = PyDict::new_bound(py);
        row.set_item("res_index", idx)?;
        row.set_item("seq_id", r.seq_ids.get(idx).copied().unwrap_or(0))?;
        row.set_item(
            "res_name",
            r.sequence.get(idx).map(String::as_str).unwrap_or("UNK"),
        )?;
        row.set_item("atom", atom)?;
        row.set_item("shift_ppm", val)?;
        row.set_item(
            "ambiguity_code",
            r.ambiguity_codes.get(&(idx, atom.clone())).copied(),
        )?;
        shifts.append(row)?;
    }
    d.set_item("shifts", shifts)?;
    Ok(d.into_any().unbind())
}

fn prot_list_to_pydict(py: Python<'_>, prot: &ProtList) -> PyResult<PyObject> {
    let d = PyDict::new_bound(py);
    d.set_item("comments", &prot.comments)?;
    let entries = PyList::empty_bound(py);
    for e in &prot.entries {
        let ed = PyDict::new_bound(py);
        ed.set_item("atom_id", e.atom_id)?;
        ed.set_item("shift_ppm", e.shift_ppm)?;
        ed.set_item("shift_err", e.shift_err)?;
        ed.set_item("atom_name", &e.atom_name)?;
        ed.set_item("res_seq", e.res_seq)?;
        ed.set_item("chain_code", &e.chain_code)?;
        ed.set_item("res_name", &e.res_name)?;
        ed.set_item("one_letter", &e.one_letter)?;
        ed.set_item("comment", &e.comment)?;
        ed.set_item("comment_space", e.comment_space)?;
        entries.append(ed)?;
    }
    d.set_item("entries", entries)?;
    Ok(d.into_any().unbind())
}

fn xeasy_peak_list_to_pydict(py: Python<'_>, list: &XeasyPeakList) -> PyResult<PyObject> {
    let d = PyDict::new_bound(py);
    d.set_item("ndim", list.ndim)?;
    d.set_item("axis_names", &list.axis_names)?;
    d.set_item("axis_format_code", &list.axis_format_code)?;
    d.set_item("direct_proton_dim", list.direct_proton_dim)?;
    d.set_item("spectrum", &list.spectrum)?;
    d.set_item("header_comments", &list.header_comments)?;
    let peaks = PyList::empty_bound(py);
    for p in &list.peaks {
        let pd = PyDict::new_bound(py);
        pd.set_item("id", p.id)?;
        pd.set_item("coords", &p.coords)?;
        pd.set_item("color_code", p.color_code)?;
        pd.set_item("spec_code", &p.spec_code)?;
        pd.set_item("volume", p.volume)?;
        pd.set_item("vol_err", p.vol_err)?;
        pd.set_item("int_method", &p.int_method)?;
        pd.set_item("unused_int", p.unused_int)?;
        pd.set_item("assignments", &p.assignments)?;
        pd.set_item("text_assignments", &p.text_assignments)?;
        pd.set_item("comment", &p.comment)?;
        peaks.append(pd)?;
    }
    d.set_item("peaks", peaks)?;
    Ok(d.into_any().unbind())
}

fn looks_like_text(s: &str, markers: &[&str]) -> bool {
    if s.contains('\n') || s.contains('\r') {
        return true;
    }
    let trimmed = s.trim_start();
    markers.iter().any(|m| trimmed.starts_with(m))
}

// ============================================================================
// Exported Python functions
// ============================================================================

/// Return the canonical FERRIC version string (`nmr_core::VERSION`).
#[pyfunction]
fn version() -> &'static str {
    VERSION
}

/// Predict small-molecule 1H and 13C chemical shifts from a SMILES string.
///
/// Args:
///     smiles: Input molecular SMILES string.
///     solvent: NMR solvent name (default ``"CDCl3"``). Pass ``""`` for unreported.
///     mode: Predictor mode: ``"ensemble"`` (default), ``"gnn"``, ``"hose"``, or ``"additivity"``.
///
/// Returns:
///     Dictionary with ``smiles``, ``solvent``, ``mode``, ``h1``, and ``c13`` signal lists.
#[pyfunction]
#[pyo3(signature = (smiles, solvent="CDCl3", mode="ensemble"))]
fn predict_small_molecule_shifts(
    py: Python<'_>,
    smiles: &str,
    solvent: &str,
    mode: &str,
) -> PyResult<PyObject> {
    let trimmed = smiles.trim().to_string();
    if trimmed.is_empty() {
        return Err(PyValueError::new_err("SMILES string must not be empty"));
    }
    let pred_mode = nmr_predict::parse_predictor_mode(mode).map_err(PyValueError::new_err)?;
    let sol_owned = solvent.trim().to_string();
    let (h1, c13) = run_released(py, move || {
        let mol = AnalytMol::from_smiles(&trimmed)
            .map_err(|e| PyValueError::new_err(format!("invalid SMILES '{trimmed}': {e}")))?;
        let sol_opt = (!sol_owned.is_empty()).then_some(sol_owned.as_str());
        let opts = NmrPredictOptions {
            mode: pred_mode,
            custom_hose: None,
            custom_gnn: None,
        };
        nmr_predict::try_predict_nmr_both_with_options_and_scaffolds(&mol, sol_opt, &opts, None)
            .map_err(PyValueError::new_err)
    })?;

    let out = PyDict::new_bound(py);
    out.set_item("smiles", smiles.trim())?;
    out.set_item("solvent", &h1.solvent)?;
    out.set_item("mode", pred_mode.as_str())?;
    let has_fam_data = h1.signals.iter().any(|s| s.familiarity.is_some())
        || c13.signals.iter().any(|s| s.familiarity.is_some());
    let mut warnings: Vec<String> = Vec::new();
    if let Some(ref w) = h1.uncertainty_warning {
        warnings.push(w.clone());
    }
    if let Some(ref w) = c13.uncertainty_warning {
        warnings.push(w.clone());
    }
    let has_unfamiliar = !warnings.is_empty();
    let combined_warning = (!warnings.is_empty()).then(|| warnings.join(" | "));
    let (uncertainty_calibrated, uncertainty_label) = if has_unfamiliar {
        (
            false,
            "unfamiliar chemistry warning (uncertainty widened, not calibrated)",
        )
    } else if !has_fam_data {
        (false, "no familiarity check for 1H/13C (disabled)")
    } else {
        (true, "within training environment support")
    };
    out.set_item("h1_warning", h1.uncertainty_warning.as_deref())?;
    out.set_item("c13_warning", c13.uncertainty_warning.as_deref())?;
    out.set_item("warning", combined_warning.as_deref())?;
    out.set_item("has_unfamiliar_atoms", has_unfamiliar)?;
    out.set_item("uncertainty_calibrated", uncertainty_calibrated)?;
    out.set_item("uncertainty_label", uncertainty_label)?;
    out.set_item("h1", prediction_list(py, &h1)?)?;
    out.set_item("c13", prediction_list(py, &c13)?)?;
    Ok(out.into_any().unbind())
}

/// Generate a deterministic, deduplicated, UFF-minimized 3D conformer ensemble from SMILES.
///
/// Args:
///     smiles: Input molecular SMILES string.
///     n_conformers: Target number of deduplicated conformers (1..=64, default ``8``).
///     seed: Deterministic PRNG seed (default ``42``).
///     temperature_k: Temperature in Kelvin for Boltzmann weighting (default ``298.15``).
///     include_sdf: Include concatenated V2000 SDF string under ``"sdf"`` (default ``True``).
///     include_xyz: Include concatenated XYZ string under ``"xyz"`` (default ``False``).
///
/// Returns:
///     Dictionary with ``smiles``, ``canonical_smiles``, ``seed``, ``temperature_k``,
///     ``n_conformers``, ``converged_count``, ``pruned_duplicates``, ``n_eff``,
///     ``elements``, ``bonds``, ``coords``, ``energies_kcal_mol``, ``rel_energies_kcal_mol``,
///     ``boltzmann_weights``, ``heavy_to_3d``, ``heavy_attached_h``, ``conformers``,
///     ``sdf``, and ``xyz``.
#[pyfunction]
#[pyo3(signature = (smiles, n_conformers=8, seed=42, temperature_k=298.15, include_sdf=true, include_xyz=false))]
fn generate_conformers(
    py: Python<'_>,
    smiles: &str,
    n_conformers: usize,
    seed: u64,
    temperature_k: f64,
    include_sdf: bool,
    include_xyz: bool,
) -> PyResult<PyObject> {
    let trimmed = smiles.trim().to_string();
    if trimmed.is_empty() {
        return Err(PyValueError::new_err("SMILES string must not be empty"));
    }
    if n_conformers == 0 || n_conformers > conformer_gen::MAX_CONFORMER_GEN_COUNT {
        return Err(PyValueError::new_err(format!(
            "n_conformers must be in 1..={}, got {n_conformers}",
            conformer_gen::MAX_CONFORMER_GEN_COUNT
        )));
    }
    if !temperature_k.is_finite() || temperature_k <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "temperature_k must be finite and > 0 K, got {temperature_k}"
        )));
    }

    let (canonical_smiles, gen, weights, rel_energies, n_eff) = run_released(py, move || {
        let cfg = ConformerGenConfig {
            n_conformers,
            max_attempts: 24usize.max(n_conformers),
            seed,
            temperature_k,
            ..ConformerGenConfig::default()
        };
        let (mol, gen) = conformer_gen::generate_conformers_from_smiles(&trimmed, &cfg)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let energies: Vec<f64> = gen
            .ensemble
            .conformers
            .iter()
            .map(|c| c.energy_kcal_mol)
            .collect();
        let e_min = energies.iter().copied().fold(f64::INFINITY, f64::min);
        let rel_energies: Vec<f64> = energies.iter().map(|&e| (e - e_min).max(0.0)).collect();
        let weights = compute_boltzmann_weights(&energies, temperature_k)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let sum_sq: f64 = weights.iter().map(|w| w * w).sum();
        let n_eff = if sum_sq > 0.0 && sum_sq.is_finite() {
            1.0 / sum_sq
        } else {
            0.0
        };
        Ok((mol.to_smiles(), gen, weights, rel_energies, n_eff))
    })?;

    let first = &gen.ensemble.conformers[0];
    let elements: Vec<&str> = first.atoms.iter().map(|a| a.element.as_str()).collect();
    let bonds_py = PyList::empty_bound(py);
    for b in &first.bonds {
        let bd = PyDict::new_bound(py);
        bd.set_item("atom_a", b.atom_a)?;
        bd.set_item("atom_b", b.atom_b)?;
        bd.set_item("order", b.order)?;
        bd.set_item("aromatic", b.aromatic)?;
        bonds_py.append(bd)?;
    }

    let energies: Vec<f64> = gen
        .ensemble
        .conformers
        .iter()
        .map(|c| c.energy_kcal_mol)
        .collect();
    let coords_list = PyList::empty_bound(py);
    let confs_py = PyList::empty_bound(py);
    let mut sdf_all = include_sdf.then(String::new);
    let mut xyz_all = include_xyz.then(String::new);

    for ((conf, &rel_e), &w) in gen
        .ensemble
        .conformers
        .iter()
        .zip(rel_energies.iter())
        .zip(weights.iter())
    {
        let rows: Vec<Vec<f64>> = conf
            .atoms
            .iter()
            .map(|a| a.coords_angstrom.to_vec())
            .collect();
        let arr = PyArray2::from_vec2_bound(py, &rows)
            .map_err(|e| PyRuntimeError::new_err(format!("coord array error: {e}")))?;
        coords_list.append(&arr)?;

        let cd = PyDict::new_bound(py);
        cd.set_item("id", &conf.id)?;
        cd.set_item("energy_kcal_mol", conf.energy_kcal_mol)?;
        cd.set_item("rel_energy_kcal_mol", rel_e)?;
        cd.set_item("boltzmann_weight", w)?;
        cd.set_item("coords", &arr)?;
        let conf_sdf = include_sdf.then(|| conformer_to_sdf_block(&conf.id, conf));
        if let (Some(all), Some(ref blk)) = (&mut sdf_all, &conf_sdf) {
            all.push_str(blk);
        }
        cd.set_item("sdf", conf_sdf)?;
        let conf_xyz = include_xyz.then(|| conformer_to_xyz(conf));
        if let (Some(all), Some(ref blk)) = (&mut xyz_all, &conf_xyz) {
            all.push_str(blk);
        }
        cd.set_item("xyz", conf_xyz)?;
        confs_py.append(cd)?;
    }

    let out = PyDict::new_bound(py);
    out.set_item("smiles", smiles.trim())?;
    out.set_item("canonical_smiles", canonical_smiles)?;
    out.set_item("seed", seed)?;
    out.set_item("temperature_k", temperature_k)?;
    out.set_item("n_conformers", gen.ensemble.conformers.len())?;
    out.set_item("converged_count", gen.converged_count)?;
    out.set_item("pruned_duplicates", gen.pruned_duplicates)?;
    out.set_item("n_eff", n_eff)?;
    out.set_item("elements", elements)?;
    out.set_item("bonds", bonds_py)?;
    out.set_item("coords", coords_list)?;
    out.set_item("energies_kcal_mol", energies)?;
    out.set_item("rel_energies_kcal_mol", rel_energies)?;
    out.set_item("boltzmann_weights", weights)?;
    out.set_item("heavy_to_3d", &gen.heavy_to_3d)?;
    out.set_item("heavy_attached_h", &gen.heavy_attached_h)?;
    out.set_item("warnings", &gen.warnings)?;
    out.set_item("conformers", confs_py)?;
    out.set_item("sdf", sdf_all)?;
    out.set_item("xyz", xyz_all)?;
    for w in &gen.warnings {
        PyErr::warn_bound(
            py,
            &py.get_type_bound::<pyo3::exceptions::PyUserWarning>(),
            w,
            1,
        )?;
    }
    Ok(out.into_any().unbind())
}

/// Predict heteronuclear chemical shifts (``"19F"``, ``"31P"``, ``"11B"``, ``"29Si"``) from SMILES.
///
/// Args:
///     smiles: Input molecular SMILES string.
///     nucleus: Target heteronucleus (``"19F"``, ``"31P"``, ``"11B"``, or ``"29Si"``).
///     solvent: NMR solvent name (default ``"CDCl3"``).
///     mode: Predictor mode: ``"gnn"`` (default, embedded NMRexp GNN ensemble) or ``"rule"``.
///
/// Returns:
///     List of per-site prediction dicts containing shift, sigma, multiplicity, and J-couplings.
#[pyfunction]
#[pyo3(signature = (smiles, nucleus, solvent="CDCl3", mode="gnn"))]
fn predict_heteronucleus_shifts(
    py: Python<'_>,
    smiles: &str,
    nucleus: &str,
    solvent: &str,
    mode: &str,
) -> PyResult<PyObject> {
    let trimmed = smiles.trim().to_string();
    if trimmed.is_empty() {
        return Err(PyValueError::new_err("SMILES string must not be empty"));
    }
    let nuc = HeteroNucleus::parse(nucleus).map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
    let hetero_mode = match mode.trim().to_ascii_lowercase().as_str() {
        "gnn" | "auto" | "neural" => HeteroPredictorMode::Gnn,
        "rule" | "rules" | "literature" => HeteroPredictorMode::Rule,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown heteronucleus mode '{other}' (expected 'gnn' or 'rule')"
            )));
        }
    };
    let sol_owned = solvent.trim().to_string();
    let preds = run_released(py, move || {
        let mol = AnalytMol::from_smiles(&trimmed)
            .map_err(|e| PyValueError::new_err(format!("invalid SMILES '{trimmed}': {e}")))?;
        let sol_opt = (!sol_owned.is_empty()).then_some(sol_owned.as_str());
        heteronuclei_nmrexp::predict_heteronucleus_shifts_with_mode(&mol, nuc, sol_opt, hetero_mode)
            .map_err(|e| PyValueError::new_err(format!("{e:?}")))
    })?;
    let list = PyList::empty_bound(py);
    for p in &preds {
        list.append(hetero_to_pydict(py, p)?)?;
    }
    Ok(list.into_any().unbind())
}

/// Predict pH-, temperature-, and ionic-strength-corrected random-coil protein backbone shifts.
///
/// Uses FERRIC's clean-room ``POTENCI``-grade model (``nmr_core::potenci``).
///
/// Args:
///     sequence: Single-letter amino acid sequence string (20 standard amino acids).
///     ph: Solution pH in ``[0.0, 14.0]`` (default ``7.0``).
///     temp_k: Temperature in Kelvin (default ``298.0``).
///     ionic_strength: Ionic strength in Molar (default ``0.1``).
///
/// Returns:
///     List of per-residue dicts with keys ``res_index``, ``aa``, ``hn``, ``n15``,
///     ``ca``, ``cb``, ``c_prime``, and ``ha``.
#[pyfunction]
#[pyo3(signature = (sequence, ph=7.0, temp_k=298.0, ionic_strength=0.1))]
fn predict_protein_coil_shifts(
    py: Python<'_>,
    sequence: &str,
    ph: f64,
    temp_k: f64,
    ionic_strength: f64,
) -> PyResult<PyObject> {
    let seq_owned = sequence.to_string();
    let cond = PotenciConditions {
        ph,
        temperature_k: temp_k,
        ionic_strength_m: ionic_strength,
    };
    let shifts = run_released(py, move || {
        potenci::predict_potenci_coil_shifts(&seq_owned, &cond).map_err(PyValueError::new_err)
    })?;
    let list = PyList::empty_bound(py);
    for r in &shifts {
        list.append(potenci_to_pydict(py, r)?)?;
    }
    Ok(list.into_any().unbind())
}

/// Pick 2D ``15N-HSQC`` peaks from a NumPy matrix and chemical-shift axes.
///
/// Args:
///     matrix: 2D NumPy ``float64`` or ``float32`` array with shape ``(len(axis_n), len(axis_h))``.
///     axis_h: 1D NumPy array or sequence of ``1H`` chemical shifts (ppm, direct axis).
///     axis_n: 1D NumPy array or sequence of ``15N`` chemical shifts (ppm, indirect axis).
///     snr: Signal-to-noise threshold multiplier (default ``5.0``).
///     method: ``"classical"`` (default) or ``"neural"``.
///     allow_negative: Whether to retain negative peaks (default ``False``).
///     obs_mhz_h: ``1H`` Larmor frequency in MHz (default ``600.0``).
///     obs_mhz_n: ``15N`` Larmor frequency in MHz (default ``60.8``).
///     amide_window: Optional ``(min_ppm, max_ppm)`` ``1H`` window filter.
///
/// Returns:
///     List of peak dicts with keys ``exp``, ``h``, ``n``, ``c``, ``sign``, ``height``, ``volume``, ``h2``.
#[pyfunction]
#[pyo3(signature = (
    matrix,
    axis_h,
    axis_n,
    snr=5.0,
    method="classical",
    allow_negative=false,
    obs_mhz_h=600.0,
    obs_mhz_n=60.8,
    amide_window=None
))]
#[allow(clippy::too_many_arguments)]
fn pick_peaks_2d(
    py: Python<'_>,
    matrix: &Bound<'_, PyAny>,
    axis_h: &Bound<'_, PyAny>,
    axis_n: &Bound<'_, PyAny>,
    snr: f32,
    method: &str,
    allow_negative: bool,
    obs_mhz_h: f64,
    obs_mhz_n: f64,
    amide_window: Option<(f64, f64)>,
) -> PyResult<PyObject> {
    if !snr.is_finite() || snr <= 0.0 {
        return Err(PyValueError::new_err("snr must be finite and positive"));
    }
    if let Some((lo, hi)) = amide_window {
        if !lo.is_finite() || !hi.is_finite() || lo >= hi {
            return Err(PyValueError::new_err(format!(
                "amide_window must be finite with min < max, got ({lo}, {hi})"
            )));
        }
    }
    let (data, ny, nx) = extract_f32_2d(matrix, "matrix")?;
    let h_coords = extract_f64_1d(axis_h, "axis_h")?;
    let n_coords = extract_f64_1d(axis_n, "axis_n")?;
    if h_coords.len() != nx || n_coords.len() != ny {
        return Err(PyValueError::new_err(format!(
            "shape mismatch: matrix is ({ny}, {nx}), axis_n has length {}, axis_h has length {}",
            n_coords.len(),
            h_coords.len()
        )));
    }
    let ax_h = build_axis_from_coords("1H", &h_coords, obs_mhz_h)?;
    let ax_n = build_axis_from_coords("15N", &n_coords, obs_mhz_n)?;
    let method_norm = method.trim().to_ascii_lowercase();
    if !matches!(method_norm.as_str(), "classical" | "mad" | "neural" | "cnn") {
        return Err(PyValueError::new_err(format!(
            "unknown 2D peak picking method '{method}' (expected 'classical' or 'neural')"
        )));
    }
    let h_min_ppm = ax_h.min_ppm();
    let spec = Spectrum2D {
        name: "hsqc".to_string(),
        axis_x: ax_h,
        axis_y: ax_n,
        data,
    };

    let peaks = run_released(py, move || {
        let picked = match method_norm.as_str() {
            "classical" | "mad" => {
                let cfg = PickerConfig {
                    snr_threshold: snr,
                    allow_negative,
                    amide_h_window: amide_window.or(PickerConfig::default().amide_h_window),
                    ..PickerConfig::default()
                };
                picker::pick_hsqc_2d(&spec, &cfg)
            }
            "neural" | "cnn" => {
                // Neural picker normalizes intensity as (v - med) / (10 * sigma), so snr / 10.0
                // enforces the same sigma threshold consistently with classical picking.
                let cfg = NeuralPickerConfig {
                    min_snr_norm: snr / 10.0,
                    allow_negative,
                    ..NeuralPickerConfig::default()
                };
                let mut out = neural_picker::pick_hsqc_2d_neural(&spec, &cfg);
                let active_win = amide_window.or_else(|| (h_min_ppm < 4.5).then_some((5.5, 11.5)));
                if let Some((lo, hi)) = active_win {
                    out.retain(|p| p.h >= lo && p.h <= hi);
                }
                out
            }
            _ => unreachable!("method_norm validated above"),
        };
        Ok(picked)
    })?;

    let list = PyList::empty_bound(py);
    for p in &peaks {
        list.append(peak_to_pydict(py, p)?)?;
    }
    Ok(list.into_any().unbind())
}

/// Run automated protein backbone resonance assignment from a sequence and picked peaks.
///
/// When multiple HSQC/TROSY root labels appear, selects a single canonical root list
/// using 3D-support-first matching: when non-root (3D) peaks exist, prefers the list with
/// the most 3D-supported roots within tolerance, breaking ties by priority tier
/// (``HSQC > 15N-HSQC/N15-HSQC > TROSY/15N-TROSY/N15-TROSY/HSQC-TROSY``), then fewer total
/// (unsupported) peaks, then exact ``HSQC``, then alphabetical order. When no 3D peaks exist
/// (or zero roots match), ignores tiny fragments (``< 25%`` of largest list) and breaks ties
/// by priority tier, then highest count, then exact ``HSQC``, then alphabetical order. Emits
/// a ``UserWarning`` when any duplicate/secondary root list is dropped (or when 0 kept roots
/// match any 3D peak), and reports the messages in ``result["warnings"]``. The chosen root
/// label is reported under ``"root_experiment_used"``.
///
/// Args:
///     sequence: Protein sequence (FASTA, 1-letter, 3-letter, or numbered ``.seq`` text).
///     peaks: Sequence of peak dicts with keys ``exp``, ``h``, ``n``, and optional
///         ``c``, ``sign``, ``height``, ``volume``, ``h2`` (plus ``c_prev``, ``ca``,
///         ``n_prev``, ``n_partner`` for ``solver="idp-joint"``).
///     solver: ``"evo-graph"`` (default), ``"standard"``, or ``"idp-joint"``.
///     seeds: Number of independent random seeds (default ``3``; best-scoring seed returned).
///     seq_ids: Optional strictly increasing residue numbers (length must match sequence).
///     temp_k: Sample temperature in Kelvin (``"idp-joint"`` only; default ``298.15``).
///     ph: Sample pH in ``[1.0, 12.0]`` (``"idp-joint"`` only; default ``6.5``).
///     proton_mhz: Spectrometer 1H frequency in MHz (``"idp-joint"`` only; default ``800.0``).
///     auto_reference: Automatic global reference-offset estimation (``"idp-joint"`` only; default ``True``).
///     runs: Optional replica count for ``"idp-joint"`` (minimum ``4`` enforced by solver).
///     steps: Optional SA step count for ``"idp-joint"`` (minimum ``200`` enforced by solver).
///     cas_spectra: Optional list of amino-acid-selective 2D CAS subspectra dicts (``"idp-joint"`` only;
///         ``residues`` accepts 1-letter or 3-letter amino acid codes).
///
/// Returns:
///     Dict with ``solver``, ``root_experiment_used``, ``score``, ``seed_scores``,
///     ``sequence``, ``seq_ids``, ``position``, ``confidence``, ``unassigned_count``,
///     and ``assignments`` (plus ``qc_verdict``, ``qc_reasons``, ``fitted_offsets``,
///     ``proline_bridge_recovery``, ``route_support``, and ``residue_assignments`` for
///     ``"idp-joint"``).
#[pyfunction]
#[pyo3(signature = (
    sequence,
    peaks,
    solver="evo-graph",
    seeds=3,
    *,
    seq_ids=None,
    temp_k=None,
    ph=None,
    proton_mhz=None,
    auto_reference=None,
    runs=None,
    steps=None,
    cas_spectra=None
))]
#[allow(clippy::too_many_arguments)]
fn assign_backbone(
    py: Python<'_>,
    sequence: &str,
    peaks: Vec<PyObject>,
    solver: &str,
    seeds: usize,
    seq_ids: Option<Vec<i32>>,
    temp_k: Option<f64>,
    ph: Option<f64>,
    proton_mhz: Option<f64>,
    auto_reference: Option<bool>,
    runs: Option<usize>,
    steps: Option<usize>,
    cas_spectra: Option<&Bound<'_, PyList>>,
) -> PyResult<PyObject> {
    let (seq_three, default_ids) =
        sequence::parse_sequence_text(sequence, 1).map_err(PyValueError::new_err)?;
    let seq_ids = if let Some(custom_ids) = seq_ids {
        if custom_ids.len() != seq_three.len() {
            return Err(PyValueError::new_err(format!(
                "seq_ids length ({}) must match sequence length ({})",
                custom_ids.len(),
                seq_three.len()
            )));
        }
        for i in 1..custom_ids.len() {
            if custom_ids[i] <= custom_ids[i - 1] {
                return Err(PyValueError::new_err(format!(
                    "seq_ids must be strictly increasing (index {i}: {} <= {})",
                    custom_ids[i],
                    custom_ids[i - 1]
                )));
            }
        }
        custom_ids
    } else {
        default_ids
    };
    if peaks.is_empty() {
        return Err(PyValueError::new_err("peaks list must not be empty"));
    }
    if seeds == 0 {
        return Err(PyValueError::new_err("seeds must be >= 1"));
    }

    let norm_solver = solver.trim().to_ascii_lowercase();
    if matches!(norm_solver.as_str(), "idp-joint" | "idp_joint" | "idp") {
        return idp_joint_py::run_assign_idp_joint(
            py,
            seq_three,
            seq_ids,
            peaks,
            cas_spectra,
            seeds,
            temp_k.unwrap_or(298.15),
            ph.unwrap_or(6.5),
            proton_mhz.unwrap_or(800.0),
            auto_reference.unwrap_or(true),
            runs,
            steps,
        );
    }

    for (name, present) in [
        ("temp_k", temp_k.is_some()),
        ("ph", ph.is_some()),
        ("proton_mhz", proton_mhz.is_some()),
        ("auto_reference", auto_reference.is_some()),
        ("runs", runs.is_some()),
        ("steps", steps.is_some()),
        ("cas_spectra", cas_spectra.is_some()),
    ] {
        if present {
            return Err(PyValueError::new_err(format!(
                "parameter '{name}' is only supported with solver='idp-joint' (got solver='{solver}')"
            )));
        }
    }

    let mut parsed_peaks = Vec::with_capacity(peaks.len());
    for item in &peaks {
        parsed_peaks.push(pydict_to_peak(item.bind(py))?);
    }
    let (parsed_peaks, root_used, mut root_warnings) = select_single_hsqc_root_list(parsed_peaks)?;
    let n_seeds = seeds;
    if !matches!(
        norm_solver.as_str(),
        "evo-graph" | "evo_graph" | "evograph" | "standard" | "sa"
    ) {
        return Err(PyValueError::new_err(format!(
            "unknown solver '{solver}' (expected 'evo-graph' or 'standard')"
        )));
    }

    let solver_key = norm_solver.clone();
    let seq_for_solve = seq_three.clone();
    let ids_for_solve = seq_ids.clone();
    let (best_systems, best_res, seed_scores, solver_warnings) = run_released(py, move || {
        let priors = Priors::bmrb();
        match solver_key.as_str() {
            "evo-graph" | "evo_graph" | "evograph" => {
                let mut best: Option<(
                    Vec<spinsystems::SpinSystem>,
                    solver::AssignResult,
                    Vec<String>,
                )> = None;
                let mut scores = Vec::with_capacity(n_seeds);
                for s in 0..n_seeds {
                    let mut cfg = EvoGraphConfig::default();
                    cfg.score_cfg.seq_ids = Some(ids_for_solve.clone());
                    cfg.seed = s as u64;
                    let (systems, res, report) = evo_graph::assign_evo_graph_from_peaks(
                        &parsed_peaks,
                        &seq_for_solve,
                        &priors,
                        &cfg,
                    );
                    scores.push(res.score);
                    if best
                        .as_ref()
                        .is_none_or(|(_, prev, _)| res.score > prev.score)
                    {
                        best = Some((systems, res, report.warnings));
                    }
                }
                let (sys, res, warns) = best.expect("n_seeds >= 1");
                Ok((sys, res, scores, warns))
            }
            "standard" | "sa" => {
                let rep = spinsystems::build_spin_systems_with_options(
                    &parsed_peaks,
                    &Tolerances::default(),
                    3,
                    false,
                    spinsystems::SpinSystemBuildOptions::default(),
                )
                .map_err(PyValueError::new_err)?;
                let systems = rep.systems;
                let score_cfg = ScoreConfig {
                    seq_ids: Some(ids_for_solve),
                    ..ScoreConfig::default()
                };
                let mut best: Option<solver::AssignResult> = None;
                let mut scores = Vec::with_capacity(n_seeds);
                for s in 0..n_seeds {
                    let anneal_cfg = AnnealConfig {
                        seed: s as u64,
                        ..AnnealConfig::default()
                    };
                    let res =
                        solver::assign(&systems, &seq_for_solve, &priors, &score_cfg, &anneal_cfg);
                    scores.push(res.score);
                    if best.as_ref().is_none_or(|prev| res.score > prev.score) {
                        best = Some(res);
                    }
                }
                let res = best.expect("n_seeds >= 1");
                Ok((systems, res, scores, rep.warnings))
            }
            _ => unreachable!("solver_key validated above"),
        }
    })?;
    for w in solver_warnings {
        if !root_warnings.contains(&w) {
            root_warnings.push(w);
        }
    }
    emit_python_warnings(py, &root_warnings)?;

    let assignments = PyList::empty_bound(py);
    let mut unassigned_count = 0usize;
    for (sys_idx, (&pos, &conf)) in best_res
        .position
        .iter()
        .zip(best_res.confidence.iter())
        .enumerate()
    {
        let sys = &best_systems[sys_idx];
        let entry = PyDict::new_bound(py);
        entry.set_item("system_index", sys_idx)?;
        entry.set_item("h", sys.h)?;
        entry.set_item("n", sys.n)?;
        if pos >= 0 && (pos as usize) < seq_three.len() {
            let k = pos as usize;
            entry.set_item("res_index", k)?;
            entry.set_item("seq_id", seq_ids[k])?;
            entry.set_item("residue", &seq_three[k])?;
        } else {
            unassigned_count += 1;
            entry.set_item("res_index", py.None())?;
            entry.set_item("seq_id", py.None())?;
            entry.set_item("residue", py.None())?;
        }
        entry.set_item("confidence", conf)?;
        assignments.append(entry)?;
    }

    let out = PyDict::new_bound(py);
    out.set_item("solver", norm_solver)?;
    out.set_item("root_experiment_used", root_used)?;
    out.set_item("score", best_res.score)?;
    out.set_item("seed_scores", seed_scores)?;
    out.set_item("sequence", &seq_three)?;
    out.set_item("seq_ids", &seq_ids)?;
    out.set_item("position", &best_res.position)?;
    out.set_item("confidence", &best_res.confidence)?;
    out.set_item("unassigned_count", unassigned_count)?;
    out.set_item("assignments", assignments)?;
    out.set_item("warnings", root_warnings)?;
    Ok(out.into_any().unbind())
}

/// Fit mono-, bi-, or tri-exponential Stejskal-Tanner DOSY decay curves with BIC/AIC selection.
///
/// Args:
///     b_values: 1D NumPy array or sequence of gradient ``b`` factors (``s / m^2``).
///     intensities: 1D NumPy array or sequence of signal intensities.
///     max_components: Maximum exponential components ``K`` in ``1..=3`` (default ``3``).
///     criterion: Model selection criterion, ``"bic"`` (default) or ``"aic"``.
///     bootstrap_samples: Number of bootstrap replicates for 95% CIs (default ``200``).
///     d_min: Minimum allowed diffusivity in ``m^2 / s`` (default ``1e-12``).
///     d_max: Maximum allowed diffusivity in ``m^2 / s`` (default ``1e-8``).
///     seed: Optional deterministic RNG seed for bootstrap resampling.
///
/// Returns:
///     Dict with ``selected_k``, ``criterion``, ``best_fit`` (NumPy ``fitted_curve`` and
///     ``residuals`` arrays), and ``candidate_fits``.
#[pyfunction]
#[pyo3(signature = (
    b_values,
    intensities,
    max_components=3,
    criterion="bic",
    bootstrap_samples=200,
    d_min=1.0e-12,
    d_max=1.0e-8,
    seed=None
))]
#[allow(clippy::too_many_arguments)]
fn fit_dosy_1d(
    py: Python<'_>,
    b_values: &Bound<'_, PyAny>,
    intensities: &Bound<'_, PyAny>,
    max_components: usize,
    criterion: &str,
    bootstrap_samples: usize,
    d_min: f64,
    d_max: f64,
    seed: Option<u64>,
) -> PyResult<PyObject> {
    if !(1..=3).contains(&max_components) {
        return Err(PyValueError::new_err(format!(
            "max_components must be 1, 2, or 3, got {max_components}"
        )));
    }
    if !d_min.is_finite() || !d_max.is_finite() || d_min <= 0.0 || d_max <= d_min {
        return Err(PyValueError::new_err(format!(
            "invalid diffusivity bounds: require finite 0 < d_min < d_max, got d_min={d_min}, d_max={d_max}"
        )));
    }
    let b = extract_f64_1d(b_values, "b_values")?;
    let y = extract_f64_1d(intensities, "intensities")?;
    let crit = match criterion.trim().to_ascii_lowercase().as_str() {
        "bic" => ModelSelectionCriterion::Bic,
        "aic" => ModelSelectionCriterion::Aic,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown DOSY criterion '{other}' (expected 'bic' or 'aic')"
            )));
        }
    };
    let mut cfg = DosyFitConfig {
        d_min_m2_s: d_min,
        d_max_m2_s: d_max,
        max_components,
        criterion: crit,
        bootstrap_samples,
        ..DosyFitConfig::default()
    };
    if let Some(s) = seed {
        cfg.rng_seed = s;
    }
    let res = run_released(py, move || {
        dosy::fit_stejskal_tanner_multi(&b, &y, &cfg)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    })?;

    let out = PyDict::new_bound(py);
    out.set_item("selected_k", res.selected_k)?;
    out.set_item(
        "criterion",
        match res.criterion {
            ModelSelectionCriterion::Bic => "bic",
            ModelSelectionCriterion::Aic => "aic",
        },
    )?;
    out.set_item("best_fit", dosy_fit_to_pydict(py, &res.best_fit)?)?;
    let cands = PyList::empty_bound(py);
    for fit in &res.candidate_fits {
        cands.append(dosy_fit_to_pydict(py, fit)?)?;
    }
    out.set_item("candidate_fits", cands)?;
    Ok(out.into_any().unbind())
}

/// Analyze a 1D NMR multiplet region ``[ppm_a, ppm_b]`` and extract scalar *J*-couplings.
///
/// Args:
///     ppm: 1D NumPy array or sequence of chemical-shift axis values (ppm).
///     intensity: 1D NumPy array or sequence of spectral intensities.
///     ppm_a: One boundary of the multiplet region (ppm).
///     ppm_b: Other boundary of the multiplet region (ppm).
///     spectrometer_mhz: Observe Larmor frequency in MHz (default ``500.0``).
///     broad_singlet_fwhm_hz: FWHM threshold distinguishing ``br s`` from ``s`` (default ``5.0``).
///     freq_tol_hz: Maximum RMS frequency error in Hz (default ``0.35``).
///     subpeak_snr_threshold: Sub-peak SNR detection threshold (default ``3.5``).
///
/// Returns:
///     Structured multiplet analysis dict including ``label``, ``center_ppm``,
///     ``couplings``, ``peaks``, ``tree_levels``, and ``leaning``.
#[pyfunction]
#[pyo3(signature = (
    ppm,
    intensity,
    ppm_a,
    ppm_b,
    spectrometer_mhz=500.0,
    broad_singlet_fwhm_hz=5.0,
    freq_tol_hz=0.35,
    subpeak_snr_threshold=3.5
))]
#[allow(clippy::too_many_arguments)]
fn fit_1d_multiplets(
    py: Python<'_>,
    ppm: &Bound<'_, PyAny>,
    intensity: &Bound<'_, PyAny>,
    ppm_a: f64,
    ppm_b: f64,
    spectrometer_mhz: f64,
    broad_singlet_fwhm_hz: f64,
    freq_tol_hz: f64,
    subpeak_snr_threshold: f64,
) -> PyResult<PyObject> {
    let x = extract_f64_1d(ppm, "ppm")?;
    let y = extract_f64_1d(intensity, "intensity")?;
    let cfg = MultipletConfig {
        broad_singlet_fwhm_hz,
        freq_tol_hz,
        subpeak_snr_threshold,
        ..MultipletConfig::default()
    };
    let val = run_released(py, move || {
        let analysis =
            multiplet::analyze_multiplet_region(&x, &y, ppm_a, ppm_b, spectrometer_mhz, &cfg)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
        serde_json::to_value(&analysis)
            .map_err(|e| PyValueError::new_err(format!("serialization error: {e}")))
    })?;
    json_to_py(py, &val)
}

/// Read an NMR-STAR v3 chemical-shift file (`str` or `os.PathLike`) or raw text into a dict.
#[pyfunction]
#[pyo3(signature = (path_or_text, entity=None, all_atoms=false))]
fn read_nmrstar(
    py: Python<'_>,
    path_or_text: &Bound<'_, PyAny>,
    entity: Option<&str>,
    all_atoms: bool,
) -> PyResult<PyObject> {
    let (input, from_pathlike) = extract_path_or_text(py, path_or_text, "path_or_text")?;
    let entity_owned = entity.map(str::to_string);
    let reference = run_released(py, move || {
        let p = Path::new(&input);
        let ent = entity_owned.as_deref();
        if from_pathlike || (!looks_like_text(&input, &["data_", "save_", "loop_"]) && p.is_file())
        {
            if all_atoms {
                nmrstar::read_star_all_atoms(p, ent)
            } else {
                nmrstar::read_star(p, ent)
            }
            .map_err(PyIOError::new_err)
        } else if looks_like_text(&input, &["data_", "save_", "loop_"]) {
            if all_atoms {
                nmrstar::read_star_str_all_atoms(&input, ent)
            } else {
                nmrstar::read_star_str(&input, ent)
            }
            .map_err(PyValueError::new_err)
        } else {
            Err(PyIOError::new_err(format!(
                "NMR-STAR file not found: {input}"
            )))
        }
    })?;
    reference_to_pydict(py, &reference)
}

/// Write an NMR-STAR v3 chemical-shift dict to ``path`` (``str`` or ``os.PathLike``).
///
/// Expected dict keys: ``sequence`` (list[str]), ``seq_ids`` (list[int]), ``shifts``
/// (list of dicts with ``res_index``, ``atom``, ``shift_ppm``, optional ``ambiguity_code``),
/// and optional ``confidence`` (dict[int, float]).
#[pyfunction]
#[pyo3(signature = (path, data, header_comment=None))]
fn write_nmrstar(
    py: Python<'_>,
    path: &Bound<'_, PyAny>,
    data: &Bound<'_, PyDict>,
    header_comment: Option<&str>,
) -> PyResult<()> {
    let path_str = extract_path(py, path, "path")?;
    let seq: Vec<String> = data
        .get_item("sequence")?
        .ok_or_else(|| PyValueError::new_err("NMR-STAR dict missing 'sequence'"))?
        .extract()?;
    let seq_ids: Vec<i32> = data
        .get_item("seq_ids")?
        .ok_or_else(|| PyValueError::new_err("NMR-STAR dict missing 'seq_ids'"))?
        .extract()?;
    if seq.is_empty() {
        return Err(PyValueError::new_err("sequence must not be empty"));
    }
    if seq.len() != seq_ids.len() {
        return Err(PyValueError::new_err(
            "sequence and seq_ids must have equal length",
        ));
    }
    for (idx, res) in seq.iter().enumerate() {
        validate_star_token(res, &format!("residue name at index {idx}"))?;
    }
    let mut seen_ids = HashSet::with_capacity(seq_ids.len());
    for &sid in &seq_ids {
        if !seen_ids.insert(sid) {
            return Err(PyValueError::new_err(format!(
                "duplicate seq_id {sid} in NMR-STAR sequence"
            )));
        }
    }
    let n_res = seq.len();
    let mut reference = Reference::new(seq, seq_ids);
    if let Some(shifts_obj) = data.get_item("shifts")? {
        let shifts_list = shifts_obj
            .downcast::<PyList>()
            .map_err(|_| PyTypeError::new_err("'shifts' must be a list of dicts"))?;
        for row_obj in shifts_list.iter() {
            let row = row_obj
                .downcast::<PyDict>()
                .map_err(|_| PyTypeError::new_err("each shift entry must be a dict"))?;
            let raw_idx: i64 = row
                .get_item("res_index")?
                .ok_or_else(|| PyValueError::new_err("shift dict missing 'res_index'"))?
                .extract()?;
            if raw_idx < 0 || raw_idx >= n_res as i64 {
                return Err(PyValueError::new_err(format!(
                    "shift res_index {raw_idx} is out of range for sequence of length {n_res}"
                )));
            }
            let res_index = raw_idx as usize;
            let atom: String = row
                .get_item("atom")?
                .ok_or_else(|| PyValueError::new_err("shift dict missing 'atom'"))?
                .extract()?;
            validate_star_token(&atom, "shift 'atom'")?;
            let val = require_finite(
                row.get_item("shift_ppm")?
                    .ok_or_else(|| PyValueError::new_err("shift dict missing 'shift_ppm'"))?
                    .extract()?,
                "shift_ppm",
            )?;
            let key = (res_index, atom.clone());
            if reference.shifts.contains_key(&key) {
                return Err(PyValueError::new_err(format!(
                    "duplicate shift entry for res_index={res_index}, atom={atom:?}"
                )));
            }
            reference.shifts.insert(key, val);
            if let Some(amb_obj) = row.get_item("ambiguity_code")? {
                if !amb_obj.is_none() {
                    let amb: u8 = amb_obj.extract()?;
                    reference.ambiguity_codes.insert((res_index, atom), amb);
                }
            }
        }
    }
    let conf_map: Option<BTreeMap<usize, f64>> = match data.get_item("confidence")? {
        Some(obj) if !obj.is_none() => {
            let raw: BTreeMap<usize, f64> = obj.extract()?;
            for (&idx, &c) in &raw {
                if idx >= n_res {
                    return Err(PyValueError::new_err(format!(
                        "confidence index {idx} is out of range for sequence of length {n_res}"
                    )));
                }
                require_finite(c, "confidence value")?;
            }
            Some(raw)
        }
        _ => None,
    };
    let hdr_owned = header_comment.map(str::to_string);
    run_released(py, move || {
        nmrstar::write_star_with_header(
            &path_str,
            &reference,
            conf_map.as_ref(),
            hdr_owned.as_deref(),
        )
        .map_err(PyIOError::new_err)
    })
}

/// Read an XEASY/CARA ``.prot`` chemical-shift file (`str` or `os.PathLike`) or raw text into a dict.
#[pyfunction]
fn read_xeasy_prot(py: Python<'_>, path_or_text: &Bound<'_, PyAny>) -> PyResult<PyObject> {
    let (input, from_pathlike) = extract_path_or_text(py, path_or_text, "path_or_text")?;
    let prot = run_released(py, move || {
        let p = Path::new(&input);
        if from_pathlike || (!input.contains('\n') && !input.contains('\r') && p.is_file()) {
            xeasy_io::read_prot(p).map_err(PyIOError::new_err)
        } else if input.contains('\n') || input.contains('\r') {
            xeasy_io::parse_prot_str(&input).map_err(PyValueError::new_err)
        } else {
            Err(PyIOError::new_err(format!(
                "XEASY .prot file not found: {input}"
            )))
        }
    })?;
    prot_list_to_pydict(py, &prot)
}

/// Write an XEASY/CARA ``.prot`` chemical-shift dict to ``path`` (``str`` or ``os.PathLike``).
#[pyfunction]
fn write_xeasy_prot(
    py: Python<'_>,
    path: &Bound<'_, PyAny>,
    data: &Bound<'_, PyDict>,
) -> PyResult<()> {
    let path_str = extract_path(py, path, "path")?;
    let comments: Vec<String> = match data.get_item("comments")? {
        Some(obj) if !obj.is_none() => obj.extract()?,
        _ => Vec::new(),
    };
    let entries_obj = data
        .get_item("entries")?
        .ok_or_else(|| PyValueError::new_err("XEASY prot dict missing 'entries'"))?;
    let entries_list = entries_obj
        .downcast::<PyList>()
        .map_err(|_| PyTypeError::new_err("'entries' must be a list of dicts"))?;
    let mut entries = Vec::with_capacity(entries_list.len());
    for item in entries_list.iter() {
        let ed = item
            .downcast::<PyDict>()
            .map_err(|_| PyTypeError::new_err("each prot entry must be a dict"))?;
        let atom_id: u32 = ed
            .get_item("atom_id")?
            .ok_or_else(|| PyValueError::new_err("prot entry missing 'atom_id'"))?
            .extract()?;
        let shift_ppm: Option<f64> = match ed.get_item("shift_ppm")? {
            Some(v) if !v.is_none() => Some(require_finite(v.extract()?, "prot 'shift_ppm'")?),
            _ => None,
        };
        let shift_err: f64 = match ed.get_item("shift_err")? {
            Some(v) if !v.is_none() => require_finite(v.extract()?, "prot 'shift_err'")?,
            _ => 0.0,
        };
        let atom_name: String = ed
            .get_item("atom_name")?
            .ok_or_else(|| PyValueError::new_err("prot entry missing 'atom_name'"))?
            .extract()?;
        let res_seq: i32 = ed
            .get_item("res_seq")?
            .ok_or_else(|| PyValueError::new_err("prot entry missing 'res_seq'"))?
            .extract()?;
        let chain_code: Option<String> = match ed.get_item("chain_code")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let res_name: Option<String> = match ed.get_item("res_name")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let one_letter: Option<String> = match ed.get_item("one_letter")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let comment: Option<String> = match ed.get_item("comment")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let comment_space: bool = match ed.get_item("comment_space")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => true,
        };
        entries.push(ProtEntry {
            atom_id,
            shift_ppm,
            shift_err,
            atom_name,
            res_seq,
            chain_code,
            res_name,
            one_letter,
            comment,
            comment_space,
        });
    }
    let prot = ProtList { entries, comments };
    run_released(py, move || {
        xeasy_io::write_prot(&path_str, &prot).map_err(PyIOError::new_err)
    })
}

/// Read an XEASY/CARA ``.peaks`` file (`str` or `os.PathLike`) or raw text into a dict.
#[pyfunction]
fn read_xeasy_peaks(py: Python<'_>, path_or_text: &Bound<'_, PyAny>) -> PyResult<PyObject> {
    let (input, from_pathlike) = extract_path_or_text(py, path_or_text, "path_or_text")?;
    let list = run_released(py, move || {
        let p = Path::new(&input);
        if from_pathlike
            || (!looks_like_text(&input, &["# Number", "#FORMAT", "#INAME"]) && p.is_file())
        {
            xeasy_io::read_xeasy_peaks(p).map_err(PyIOError::new_err)
        } else if looks_like_text(&input, &["# Number", "#FORMAT", "#INAME"]) {
            xeasy_io::parse_peaks_str(&input).map_err(PyValueError::new_err)
        } else {
            Err(PyIOError::new_err(format!(
                "XEASY .peaks file not found: {input}"
            )))
        }
    })?;
    xeasy_peak_list_to_pydict(py, &list)
}

/// Read a NEF v1.1 document from a file path (`str` or `os.PathLike`) or raw NEF text into a dict.
#[pyfunction]
fn read_nef(py: Python<'_>, path_or_text: &Bound<'_, PyAny>) -> PyResult<PyObject> {
    let (input, from_pathlike) = extract_path_or_text(py, path_or_text, "path_or_text")?;
    let val = run_released(py, move || {
        let p = Path::new(&input);
        let doc = if from_pathlike
            || (!looks_like_text(&input, &["data_", "save_", "loop_"]) && p.is_file())
        {
            nef::read_nef_file(p).map_err(PyIOError::new_err)?
        } else if looks_like_text(&input, &["data_", "save_", "loop_"]) {
            nef::read_nef_str(&input).map_err(PyValueError::new_err)?
        } else {
            return Err(PyIOError::new_err(format!("NEF file not found: {input}")));
        };
        serde_json::to_value(&doc)
            .map_err(|e| PyValueError::new_err(format!("serialization error: {e}")))
    })?;
    json_to_py(py, &val)
}

// Keep unused imports clean if needed.
#[allow(dead_code)]
fn _assert_xeasy_peak_type(_: &XeasyPeak) {}

/// Run the closed-loop small-molecule CASE elucidation engine with optional rich `1H`
/// (`integral`, `multiplicity`, `j_hz`), DEPT/HSQC `carbon_type`, regioisomer expansion,
/// and Murcko scaffold residual critique.
#[pyfunction]
#[pyo3(signature = (
    candidates,
    observed,
    formula=None,
    solvent="CDCl3",
    require_neutral=false,
    beta=None,
    expand_isomers=false,
    max_expanded=64,
    max_steps=1,
    allow_ring_shifts=true,
    allow_linker_reversals=true,
    allow_fg_swaps=true,
))]
#[allow(clippy::too_many_arguments)]
fn elucidate_structure(
    py: Python<'_>,
    candidates: Vec<String>,
    observed: &Bound<'_, PyDict>,
    formula: Option<String>,
    solvent: &str,
    require_neutral: bool,
    beta: Option<f64>,
    expand_isomers: bool,
    max_expanded: usize,
    max_steps: usize,
    allow_ring_shifts: bool,
    allow_linker_reversals: bool,
    allow_fg_swaps: bool,
) -> PyResult<PyObject> {
    if expand_isomers && (max_expanded == 0 || max_expanded > 256) {
        return Err(PyValueError::new_err("max_expanded must be in 1..=256"));
    }
    if expand_isomers && !(1..=2).contains(&max_steps) {
        return Err(PyValueError::new_err("max_steps must be in 1..=2"));
    }
    let json_mod = py.import_bound("json")?;
    let obs_json_str: String = json_mod.call_method1("dumps", (observed,))?.extract()?;
    let obs_val: Value = serde_json::from_str(&obs_json_str)
        .map_err(|e| PyValueError::new_err(format!("invalid observed spectra: {e}")))?;
    let mut warnings: Vec<String> = Vec::new();
    if let Some(obs_obj) = obs_val.as_object() {
        for k in obs_obj.keys() {
            if !matches!(
                k.as_str(),
                "h1_ppm"
                    | "c13_ppm"
                    | "h1_peaks"
                    | "c13_peaks"
                    | "hsqc"
                    | "hmbc"
                    | "cosy"
                    | "noesy"
                    | "roesy"
            ) {
                warnings.push(format!("unknown field 'observed.{k}' ignored"));
            }
        }
        for spec in ["hsqc", "hmbc", "cosy", "noesy", "roesy"] {
            if let Some(arr) = obs_obj.get(spec).and_then(Value::as_array) {
                for (idx, item) in arr.iter().enumerate() {
                    if let Some(pk) = item.as_object() {
                        for k in pk.keys() {
                            if !matches!(k.as_str(), "f2_ppm" | "f1_ppm" | "carbon_type") {
                                warnings.push(format!(
                                    "unknown field 'observed.{spec}[{idx}].{k}' ignored"
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
    let obs: ObservedSpectra = serde_json::from_value(obs_val)
        .map_err(|e| PyValueError::new_err(format!("invalid observed spectra: {e}")))?;
    let sol_owned = solvent.trim().to_string();
    let val = run_released(py, move || {
        let sim_cfg = ForwardSimulationConfig {
            solvent: (!sol_owned.is_empty()).then_some(sol_owned),
            ..ForwardSimulationConfig::default()
        };
        let mut score_cfg = ScoringConfig::default();
        if let Some(b) = beta {
            score_cfg.beta = b;
        }
        let sugg_cfg = SuggestionConfig::default();
        let spec = if formula.is_some() || require_neutral {
            Some(CandidateValidationSpec {
                expected_formula: formula,
                expected_exact_mass_da: None,
                exact_mass_tol_da: None,
                require_neutral,
            })
        } else {
            None
        };
        let (session, expansion_opt) = if expand_isomers {
            let exp_cfg = IsomerExpansionConfig {
                max_candidates: max_expanded,
                max_depth: max_steps,
                enable_ring_position_shift: allow_ring_shifts,
                enable_cross_ring_swap: true,
                enable_linker_reversal: allow_linker_reversals,
                enable_functional_group_swap: allow_fg_swaps,
                require_neutral,
            };
            let (exp_res, sess) = isomer_search::expand_and_rank_regioisomers(
                &candidates,
                &obs,
                spec.as_ref(),
                &exp_cfg,
                &sim_cfg,
                &score_cfg,
                &sugg_cfg,
                None,
            )
            .map_err(|e| PyValueError::new_err(format!("{e}")))?;
            let mut prov = serde_json::Map::new();
            for c in &exp_res.candidates {
                prov.insert(
                    c.canonical_smiles.clone(),
                    serde_json::json!({
                        "move_kind": c.move_kind.as_str(),
                        "parent_smiles": c.parent_smiles,
                        "step": c.depth,
                    }),
                );
            }
            (
                sess,
                Some(serde_json::json!({
                    "generated_count": exp_res.candidates.len(),
                    "rejected_seed_count": exp_res.rejected_seed_count,
                    "truncated": exp_res.truncated,
                    "provenance": prov,
                })),
            )
        } else {
            let sess = elucidation::run_elucidation_loop(
                &candidates,
                &obs,
                spec.as_ref(),
                &sim_cfg,
                &score_cfg,
                &sugg_cfg,
                None,
            )
            .map_err(|e| PyValueError::new_err(format!("{e}")))?;
            (sess, None)
        };
        let critique = isomer_search::diagnose_elucidation_residuals(&session);
        let mut out_val = serde_json::to_value(&session)
            .map_err(|e| PyValueError::new_err(format!("serialization error: {e}")))?;
        if let Value::Object(ref mut obj) = out_val {
            obj.insert(
                "warnings".to_string(),
                serde_json::to_value(&warnings)
                    .map_err(|e| PyValueError::new_err(format!("serialization error: {e}")))?,
            );
            obj.insert(
                "critique".to_string(),
                serde_json::to_value(&critique)
                    .map_err(|e| PyValueError::new_err(format!("serialization error: {e}")))?,
            );
            if let Some(exp_v) = expansion_opt {
                obj.insert("expansion".to_string(), exp_v);
            }
        }
        Ok(out_val)
    })?;
    json_to_py(py, &val)
}

/// Expand seed SMILES into exact-formula, valence-valid constitutional isomers.
#[pyfunction]
#[pyo3(signature = (
    seeds,
    max_candidates=64,
    max_steps=1,
    allow_ring_shifts=true,
    allow_linker_reversals=true,
    allow_fg_swaps=true,
    formula=None,
    require_neutral=true,
))]
#[allow(clippy::too_many_arguments)]
fn enumerate_regioisomers(
    py: Python<'_>,
    seeds: Vec<String>,
    max_candidates: usize,
    max_steps: usize,
    allow_ring_shifts: bool,
    allow_linker_reversals: bool,
    allow_fg_swaps: bool,
    formula: Option<String>,
    require_neutral: bool,
) -> PyResult<PyObject> {
    if seeds.is_empty() {
        return Err(PyValueError::new_err("seeds must not be empty"));
    }
    if max_candidates == 0 || max_candidates > 256 {
        return Err(PyValueError::new_err("max_candidates must be in 1..=256"));
    }
    if !(1..=2).contains(&max_steps) {
        return Err(PyValueError::new_err("max_steps must be in 1..=2"));
    }
    let val = run_released(py, move || {
        let cfg = IsomerExpansionConfig {
            max_candidates,
            max_depth: max_steps,
            enable_ring_position_shift: allow_ring_shifts,
            enable_cross_ring_swap: true,
            enable_linker_reversal: allow_linker_reversals,
            enable_functional_group_swap: allow_fg_swaps,
            require_neutral,
        };
        let spec = if formula.is_some() || require_neutral {
            Some(CandidateValidationSpec {
                expected_formula: formula,
                expected_exact_mass_da: None,
                exact_mass_tol_da: None,
                require_neutral,
            })
        } else {
            None
        };
        let res = isomer_search::enumerate_regioisomers(&seeds, spec.as_ref(), &cfg);
        serde_json::to_value(&res)
            .map_err(|e| PyValueError::new_err(format!("serialization error: {e}")))
    })?;
    json_to_py(py, &val)
}

/// Generate constitutional isomers from a molecular formula and optional NMR constraints
/// (clean-room Stage 1 exhaustive, Stage 2 constraint propagation, Stage 3 Faulon 1996 guided SA).
#[pyfunction]
#[pyo3(signature = (formula, constraints_json=None, mode="auto", seed=42, max_candidates=500, max_nodes=None, max_time_ms=None, max_hmbc_violations=1, max_cosy_violations=0, exclude_strained_cages=false, restarts=None, steps=None))]
#[allow(clippy::too_many_arguments)]
fn generate_structures(
    py: Python<'_>,
    formula: &str,
    constraints_json: Option<&str>,
    mode: &str,
    seed: u64,
    max_candidates: usize,
    max_nodes: Option<u64>,
    max_time_ms: Option<u64>,
    max_hmbc_violations: usize,
    max_cosy_violations: usize,
    exclude_strained_cages: bool,
    restarts: Option<usize>,
    steps: Option<usize>,
) -> PyResult<PyObject> {
    let formula_owned = formula.trim().to_string();
    let constraints_owned = constraints_json.map(|s| s.to_string());
    let mode_owned = mode.trim().to_ascii_lowercase();
    let json_str = run_released(py, move || {
        use nmr_core::chem_analyt::structure_gen::{
            generate_structures as gen_exact, parse_molecular_formula, SearchStatus,
            StructureGenConfig, StructureGenConstraints,
        };
        use nmr_core::chem_analyt::structure_gen_guided::{
            generate_structures_auto, generate_structures_guided, GuidedSearchConfig,
        };

        if max_candidates == 0 || max_candidates > 5_000 {
            return Err(PyValueError::new_err(
                "max_candidates must be in 1..=5000",
            ));
        }

        let parsed_formula = parse_molecular_formula(&formula_owned)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let constraints = if let Some(ref raw) = constraints_owned {
            serde_json::from_str::<StructureGenConstraints>(raw)
                .map_err(|e| PyValueError::new_err(format!("invalid constraints_json: {e}")))?
        } else {
            StructureGenConstraints::default()
        };
        let cfg = StructureGenConfig {
            seed,
            max_candidates,
            max_nodes,
            max_time_ms,
            max_hmbc_violations,
            max_cosy_violations,
            exclude_strained_cages,
            ..Default::default()
        };
        let mut gcfg = GuidedSearchConfig::default();
        if let Some(r) = restarts {
            gcfg.num_restarts = r;
        }
        if let Some(s) = steps {
            gcfg.steps_per_restart = s;
        }
        let (result, used_guided_search) = match mode_owned.as_str() {
            "auto" => generate_structures_auto(&parsed_formula, &constraints, &cfg, &gcfg)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            "exhaustive" => {
                let r = gen_exact(&parsed_formula, &constraints, &cfg)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                (r, false)
            }
            "guided" => {
                let r = generate_structures_guided(&parsed_formula, &constraints, &cfg, &gcfg)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                (r, true)
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "invalid mode '{other}' (expected auto|exhaustive|guided)"
                )));
            }
        };
        let truncation_warning: Option<String> = match result.status {
            SearchStatus::StoppedAtCandidateLimit => Some(format!(
                "generation stopped at max_candidates ({} returned); additional valid isomers may exist",
                result.structures.len()
            )),
            SearchStatus::StoppedAtNodeLimit => Some(format!(
                "generation stopped at max_nodes ({} explored); results may be incomplete",
                result.nodes_explored
            )),
            SearchStatus::StoppedAtTimeLimit => Some(format!(
                "generation stopped at max_time_ms ({:.0} ms); results may be incomplete",
                result.elapsed_ms
            )),
            _ => None,
        };
        let payload = serde_json::json!({
            "formula": result.formula,
            "mode": mode_owned,
            "used_guided_search": used_guided_search,
            "status": result.status,
            "truncation_warning": truncation_warning,
            "violations_are_upper_bounds": result.violations_are_upper_bounds,
            "nodes_explored": result.nodes_explored,
            "nodes_pruned": result.nodes_pruned,
            "duplicates_rejected": result.duplicates_rejected,
            "elapsed_ms": result.elapsed_ms,
            "warnings": result.warnings,
            "structures": result.structures.iter().map(|s| serde_json::json!({
                "smiles": s.smiles,
                "canonical_key": s.canonical_key,
                "hmbc_violations": s.hmbc_violations,
                "cosy_violations": s.cosy_violations,
                "warnings": s.warnings,
            })).collect::<Vec<_>>(),
        });
        serde_json::to_string(&payload).map_err(|e| PyValueError::new_err(e.to_string()))
    })?;
    let json_mod = py.import_bound("json")?;
    let obj = json_mod.call_method1("loads", (json_str,))?;
    Ok(obj.unbind())
}

/// Extract the Bemis-Murcko scaffold canonical SMILES (`"ACYCLIC"` when ringless).
#[pyfunction]
fn extract_murcko_scaffold(py: Python<'_>, smiles: &str) -> PyResult<String> {
    let trimmed = smiles.trim().to_string();
    if trimmed.is_empty() {
        return Err(PyValueError::new_err("SMILES string must not be empty"));
    }
    run_released(py, move || {
        let mol = AnalytMol::from_smiles(&trimmed)
            .map_err(|e| PyValueError::new_err(format!("invalid SMILES '{trimmed}': {e}")))?;
        Ok(isomer_search::extract_murcko_scaffold_smiles(&mol))
    })
}

/// Pure-Rust Python bindings for FERRIC (`nmr-core`).
#[pymodule]
fn ferric_nmr(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", VERSION)?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(predict_small_molecule_shifts, m)?)?;
    m.add_function(wrap_pyfunction!(predict_heteronucleus_shifts, m)?)?;
    m.add_function(wrap_pyfunction!(elucidate_structure, m)?)?;
    m.add_function(wrap_pyfunction!(generate_structures, m)?)?;
    m.add_function(wrap_pyfunction!(enumerate_regioisomers, m)?)?;
    m.add_function(wrap_pyfunction!(extract_murcko_scaffold, m)?)?;
    m.add_function(wrap_pyfunction!(generate_conformers, m)?)?;
    m.add_function(wrap_pyfunction!(predict_protein_coil_shifts, m)?)?;
    m.add_function(wrap_pyfunction!(pick_peaks_2d, m)?)?;
    m.add_function(wrap_pyfunction!(assign_backbone, m)?)?;
    m.add_function(wrap_pyfunction!(fit_dosy_1d, m)?)?;
    m.add_function(wrap_pyfunction!(fit_1d_multiplets, m)?)?;
    m.add_function(wrap_pyfunction!(read_nmrstar, m)?)?;
    m.add_function(wrap_pyfunction!(write_nmrstar, m)?)?;
    m.add_function(wrap_pyfunction!(read_xeasy_prot, m)?)?;
    m.add_function(wrap_pyfunction!(write_xeasy_prot, m)?)?;
    m.add_function(wrap_pyfunction!(read_xeasy_peaks, m)?)?;
    m.add_function(wrap_pyfunction!(read_nef, m)?)?;
    m.add_function(wrap_pyfunction!(fid_py::read_fid, m)?)?;
    m.add_function(wrap_pyfunction!(fid_py::process_fid_1d, m)?)?;
    m.add_function(wrap_pyfunction!(fid_py::process_fid_2d, m)?)?;
    m.add_function(wrap_pyfunction!(fid_py::process_fid_3d, m)?)?;
    m.add_function(wrap_pyfunction!(fid_py::read_spectrum_2d, m)?)?;
    m.add_function(wrap_pyfunction!(fid_py::read_spectrum_3d, m)?)?;
    m.add_function(wrap_pyfunction!(zz_exchange_py::parse_zz_exchange_table, m)?)?;
    m.add_function(wrap_pyfunction!(zz_exchange_py::fit_zz_exchange, m)?)?;
    m.add_function(wrap_pyfunction!(zz_exchange_py::fit_zz_exchange_global, m)?)?;
    m.add_function(wrap_pyfunction!(zz_exchange_py::fit_zz_exchange_temperature, m)?)?;
    m.add_function(wrap_pyfunction!(zz_exchange_py::convert_zz_exchange_kon, m)?)?;
    Ok(())
}
