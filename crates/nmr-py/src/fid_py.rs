//! Pure-Rust `PyO3` bindings for 1D/2D/3D FID reading, spectrum processing, and
//! processed 2D/3D spectrum I/O (`nmr-core::fid`, `nmr-core::process`, `nmr-core::spectrum`).
//!
//! Provenance: Original clean-room thin wrapper around `nmr-core` public APIs, matching
//! `ferric process` CLI defaults (`crates/nmr-cli/src/main.rs`).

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
    nus_schedule: Option<PyObject>,
) -> PyResult<PyObject> {
    let d = PyDict::new_bound(py);
    let carrier_ppm = if ax.obs_mhz.is_finite() && ax.obs_mhz > 0.0 {
        (ax.carrier_mhz - ax.obs_mhz) / ax.obs_mhz * 1.0e6
    } else {
        ax.first_ppm - 0.5 * (ax.sw_hz / ax.obs_mhz.max(1.0))
    };
    d.set_item("label", &ax.label)?;
    d.set_item("nucleus", infer_nucleus_from_meta(ax))?;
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

fn build_axis_meta(
    label: &str,
    complex_points: usize,
    sw_hz: f64,
    obs_mhz: f64,
    carrier_ppm: f64,
    quad_mode: QuadMode,
    group_delay: f64,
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
        conjugate_for_fft: true,
        stored_proc: default_stored_proc(),
    })
}

fn axis_meta_from_dict(
    obj: &Bound<'_, PyDict>,
    idx: usize,
    complex_points: usize,
    default_label: &str,
    default_quad: QuadMode,
) -> PyResult<FidAxisMeta> {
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
    let mut meta = build_axis_meta(
        &label,
        complex_points,
        sw_hz,
        obs_mhz,
        carrier_ppm,
        quad_mode,
        group_delay,
    )?;
    if let Some(v) = obj.get_item("conjugate_for_fft")? {
        if !v.is_none() {
            meta.conjugate_for_fft = v.extract()?;
        }
    }
    Ok(meta)
}

fn c64_to_numpy_c128(data: &[Complex64]) -> Vec<numpy::Complex64> {
    data.iter()
        .map(|&[re, im]| numpy::Complex64::new(re, im))
        .collect()
}

fn extract_complex_vec_1d(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<Complex64>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, numpy::Complex64>>() {
        return Ok(arr.as_array().iter().map(|c| [c.re, c.im]).collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, numpy::Complex32>>() {
        return Ok(arr
            .as_array()
            .iter()
            .map(|c| [c.re as f64, c.im as f64])
            .collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        return Ok(arr.as_array().iter().map(|&r| [r, 0.0]).collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
        return Ok(arr.as_array().iter().map(|&r| [r as f64, 0.0]).collect());
    }
    if obj.hasattr("astype")? {
        if let Ok(casted) = obj.call_method1("astype", ("complex128",)) {
            if let Ok(arr) = casted.extract::<PyReadonlyArray1<'_, numpy::Complex64>>() {
                return Ok(arr.as_array().iter().map(|c| [c.re, c.im]).collect());
            }
        }
    }
    Err(PyTypeError::new_err(format!(
        "{name} must be a 1D complex or real NumPy array"
    )))
}

fn extract_complex_arr_2d(
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<(Vec<Complex64>, usize, usize)> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, numpy::Complex64>>() {
        let shape = arr.shape();
        return Ok((
            arr.as_array().iter().map(|c| [c.re, c.im]).collect(),
            shape[0],
            shape[1],
        ));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, numpy::Complex32>>() {
        let shape = arr.shape();
        return Ok((
            arr.as_array()
                .iter()
                .map(|c| [c.re as f64, c.im as f64])
                .collect(),
            shape[0],
            shape[1],
        ));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let shape = arr.shape();
        return Ok((
            arr.as_array().iter().map(|&r| [r, 0.0]).collect(),
            shape[0],
            shape[1],
        ));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f32>>() {
        let shape = arr.shape();
        return Ok((
            arr.as_array().iter().map(|&r| [r as f64, 0.0]).collect(),
            shape[0],
            shape[1],
        ));
    }
    if obj.hasattr("astype")? {
        if let Ok(casted) = obj.call_method1("astype", ("complex128",)) {
            if let Ok(arr) = casted.extract::<PyReadonlyArray2<'_, numpy::Complex64>>() {
                let shape = arr.shape();
                return Ok((
                    arr.as_array().iter().map(|c| [c.re, c.im]).collect(),
                    shape[0],
                    shape[1],
                ));
            }
        }
    }
    Err(PyTypeError::new_err(format!(
        "{name} must be a 2D complex or real NumPy array"
    )))
}

fn extract_complex_arr_3d(
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<(Vec<Complex64>, usize, usize, usize)> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray3<'_, numpy::Complex64>>() {
        let shape = arr.shape();
        return Ok((
            arr.as_array().iter().map(|c| [c.re, c.im]).collect(),
            shape[0],
            shape[1],
            shape[2],
        ));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray3<'_, numpy::Complex32>>() {
        let shape = arr.shape();
        return Ok((
            arr.as_array()
                .iter()
                .map(|c| [c.re as f64, c.im as f64])
                .collect(),
            shape[0],
            shape[1],
            shape[2],
        ));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray3<'_, f64>>() {
        let shape = arr.shape();
        return Ok((
            arr.as_array().iter().map(|&r| [r, 0.0]).collect(),
            shape[0],
            shape[1],
            shape[2],
        ));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray3<'_, f32>>() {
        let shape = arr.shape();
        return Ok((
            arr.as_array().iter().map(|&r| [r as f64, 0.0]).collect(),
            shape[0],
            shape[1],
            shape[2],
        ));
    }
    if obj.hasattr("astype")? {
        if let Ok(casted) = obj.call_method1("astype", ("complex128",)) {
            if let Ok(arr) = casted.extract::<PyReadonlyArray3<'_, numpy::Complex64>>() {
                let shape = arr.shape();
                return Ok((
                    arr.as_array().iter().map(|c| [c.re, c.im]).collect(),
                    shape[0],
                    shape[1],
                    shape[2],
                ));
            }
        }
    }
    Err(PyTypeError::new_err(format!(
        "{name} must be a 3D complex or real NumPy array"
    )))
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
        use std::io::Read;
        let mut magic = [0u8; 8];
        if f.read_exact(&mut magic).is_ok() {
            return &magic == b"UCSF NMR";
        }
    }
    false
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

fn validate_zerofill_arg(zf: Option<usize>, dim_name: &str) -> PyResult<Option<usize>> {
    if let Some(n) = zf {
        if n < 2 {
            return Err(PyValueError::new_err(format!(
                "zerofill for {dim_name} must be >= 2, got {n}"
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
/// Args:
///     path: Path (`str` or `os.PathLike`) to the FID directory.
///     allow_truncated: If `True`, zero-fill missing indirect traces instead of failing.
///
/// Returns:
///     Dict with `ndim`, `vendor`, `name`, `pulprog`, `title`, `data` (`complex128`
///     NumPy array), `axes`, `nus_schedule`, and `truncated_traces`.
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
            axes.append(fid_axis_to_pydict(py, &f.axis_x, None)?)?;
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
            axes.append(fid_axis_to_pydict(py, &f.axis_x, None)?)?;
            axes.append(fid_axis_to_pydict(
                py,
                &f.axis_y,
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
            axes.append(fid_axis_to_pydict(py, &f.axis_x, None)?)?;
            axes.append(fid_axis_to_pydict(py, &f.axis_y, None)?)?;
            axes.append(fid_axis_to_pydict(py, &f.axis_z, None)?)?;
            out.set_item("axes", axes)?;
            out.set_item("nus_schedule", nus_obj.unwrap_or_else(|| py.None()))?;
            out.set_item("truncated_traces", f.truncated_traces)?;
        }
    }
    Ok(out.into_any().unbind())
}

/// Process a 1D FID directory or 1D NumPy array into `(ppm, intensity)`.
#[pyfunction]
#[pyo3(signature = (
    fid_or_path,
    *,
    sw_hz=None,
    obs_mhz=None,
    carrier_ppm=None,
    zerofill=None,
    auto_phase=true,
    baseline=true,
    ph0_deg=None,
    ph1_deg=None,
    recipe=None,
    allow_truncated=false
))]
#[allow(clippy::too_many_arguments)]
pub fn process_fid_1d(
    py: Python<'_>,
    fid_or_path: &Bound<'_, PyAny>,
    sw_hz: Option<f64>,
    obs_mhz: Option<f64>,
    carrier_ppm: Option<f64>,
    zerofill: Option<usize>,
    auto_phase: bool,
    baseline: bool,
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
    let zf = validate_zerofill_arg(zerofill, "1D FID")?;
    let recipe_override = load_recipe_override(py, recipe)?;

    let fid1: Fid1D = if is_path_like(py, fid_or_path) {
        let path_str = extract_path(py, fid_or_path, "fid_or_path")?;
        run_released(py, move || {
            match fid::read_fid_auto_opts(&path_str, allow_truncated).map_err(PyIOError::new_err)? {
                RawFid::Dim1(f) => Ok(f),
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
        let sw = sw_hz.ok_or_else(|| {
            PyValueError::new_err("sw_hz is required when passing a raw 1D NumPy FID array")
        })?;
        let obs = obs_mhz.ok_or_else(|| {
            PyValueError::new_err("obs_mhz is required when passing a raw 1D NumPy FID array")
        })?;
        let car = carrier_ppm.ok_or_else(|| {
            PyValueError::new_err("carrier_ppm is required when passing a raw 1D NumPy FID array")
        })?;
        let ax = build_axis_meta("1H", data.len(), sw, obs, car, QuadMode::Dqd, 0.0)?;
        Fid1D {
            name: "array_1d".to_string(),
            vendor: FidVendor::Bruker,
            pulse_program: String::new(),
            axis_x: ax,
            data,
        }
    };

    let vendor = vendor_str(fid1.vendor).to_string();
    let pulprog = fid1.pulse_program.clone();
    let (ax_out, vals, rec_out) = run_released(py, move || {
        let has_recipe = recipe_override.is_some();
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
        match (ph0_deg, ph1_deg) {
            (Some(p0), Some(p1)) => rec.dims[0].set_explicit_phase(p0, p1),
            (Some(p0), None) => rec.dims[0].set_explicit_phase(p0, 0.0),
            (None, Some(p1)) => rec.dims[0].set_explicit_phase(0.0, p1),
            (None, None) => {
                if auto_phase {
                    rec.dims[0].set_auto_phase();
                }
            }
        }
        rec.dims[0].baseline = if baseline {
            Some(BaselineConfig::default())
        } else {
            None
        };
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
/// pass `auto_phase=True` to force blind automatic phasing).
#[pyfunction]
#[pyo3(signature = (
    fid_or_path,
    *,
    axes=None,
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
    nus_method: &str,
    zerofill: Option<(usize, usize)>,
    auto_phase: Option<bool>,
    recipe: Option<&Bound<'_, PyAny>>,
    allow_truncated: bool,
) -> PyResult<PyObject> {
    let zf_x = validate_zerofill_arg(zerofill.map(|z| z.0), "2D axis_x")?;
    let zf_y = validate_zerofill_arg(zerofill.map(|z| z.1), "2D axis_y")?;
    let nus_owned = nus_method.to_string();
    let recipe_override = load_recipe_override(py, recipe)?;

    let fid2: Fid2D = if is_path_like(py, fid_or_path) {
        let path_str = extract_path(py, fid_or_path, "fid_or_path")?;
        run_released(py, move || {
            match fid::read_fid_auto_opts(&path_str, allow_truncated).map_err(PyIOError::new_err)? {
                RawFid::Dim2(f) => Ok(f),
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
        let axis_x = axis_meta_from_dict(&ax0, 0, n0, "1H", QuadMode::Dqd)?;
        let axis_y = axis_meta_from_dict(&ax1, 1, n1_cplx, "15N", QuadMode::States)?;
        Fid2D {
            name: "array_2d".to_string(),
            vendor: FidVendor::Bruker,
            pulse_program: String::new(),
            axis_x,
            axis_y,
            data,
            nus_mask: None,
            truncated_traces: None,
        }
    };

    let vendor = vendor_str(fid2.vendor).to_string();
    let pulprog = fid2.pulse_program.clone();
    let is_nus = fid2.nus_mask.is_some();
    let truncated = fid2.truncated_traces;
    let (spec, rec_out) = run_released(py, move || {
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
/// pass `auto_phase=True` to force blind automatic phasing).
#[pyfunction]
#[pyo3(signature = (
    fid_or_path,
    *,
    axes=None,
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
    exp_hint: Option<&str>,
    nus_method: &str,
    zerofill: Option<(usize, usize, usize)>,
    auto_phase: Option<bool>,
    recipe: Option<&Bound<'_, PyAny>>,
    allow_truncated: bool,
) -> PyResult<PyObject> {
    let zf_x = validate_zerofill_arg(zerofill.map(|z| z.0), "3D axis_x")?;
    let zf_y = validate_zerofill_arg(zerofill.map(|z| z.1), "3D axis_y")?;
    let zf_z = validate_zerofill_arg(zerofill.map(|z| z.2), "3D axis_z")?;
    let nus_owned = nus_method.to_string();
    let exp_hint_owned = exp_hint.map(str::to_string);
    let recipe_override = load_recipe_override(py, recipe)?;

    let fid3: Fid3D = if is_path_like(py, fid_or_path) {
        let path_str = extract_path(py, fid_or_path, "fid_or_path")?;
        run_released(py, move || {
            match fid::read_fid_auto_opts(&path_str, allow_truncated).map_err(PyIOError::new_err)? {
                RawFid::Dim3(f) => Ok(f),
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
        let axis_x = axis_meta_from_dict(&ax0, 0, n0, "1H", QuadMode::Dqd)?;
        let axis_y = axis_meta_from_dict(&ax1, 1, n1_rows / 2, "15N", QuadMode::States)?;
        let axis_z = axis_meta_from_dict(&ax2, 2, n2_rows / 2, "13C", QuadMode::States)?;
        Fid3D {
            name: "array_3d".to_string(),
            vendor: FidVendor::Bruker,
            pulse_program: String::new(),
            axis_x,
            axis_y,
            axis_z,
            data,
            nus_mask: None,
            truncated_traces: None,
        }
    };

    let vendor = vendor_str(fid3.vendor).to_string();
    let pulprog = fid3.pulse_program.clone();
    let is_nus = fid3.nus_mask.is_some();
    let truncated = fid3.truncated_traces;
    let (spec, rec_out) = run_released(py, move || {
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
    let exp_owned = exp.unwrap_or("HNCO").trim().to_ascii_uppercase();
    let spec = run_released(py, move || {
        let p = Path::new(&path_str);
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
