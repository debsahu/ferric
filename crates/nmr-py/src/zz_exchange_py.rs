//! Pure-Rust `PyO3` wrappers for `nmr_core::zz_exchange` (`Spec 32` / `REQUEST_06`).
//!
//! Enforces:
//! - `X2`: Always calls `parse_zz_intensity_table_with_warnings`, returns `"parser_warnings"` in
//!   the result dict, AND emits Python `UserWarning`s via `emit_python_warnings`.
//! - `X3`: Exposes `"eta_assumption"` directly alongside fitted rate estimates.

use std::fs;
use std::path::Path;

use nmr_core::zz_exchange::{
    convert_bimolecular_kon, fit_four_curve, fit_global_shared_rates,
    fit_miloushev_composite_ratio, fit_trosy_four_operator, fit_zz_temperature_series,
    parse_zz_intensity_table_with_warnings, EtaParameterization, TempRateDatum, ZzFitConfig,
    ZzPulseSequence,
};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use serde_json::json;

use crate::{emit_python_warnings, extract_path_or_text, json_to_py, run_released};

fn parse_eta_mode_py(
    eta_mode: &str,
    eta_ratio: Option<f64>,
    eta_ratio_sd: f64,
) -> PyResult<EtaParameterization> {
    match eta_mode.trim().to_ascii_lowercase().as_str() {
        "ratio" | "free-ratio" | "product-only" => Ok(EtaParameterization::Ratio),
        "shared-r1" | "shared_r1" => Ok(EtaParameterization::RatioSharedR1),
        "unit" | "equal" => Ok(EtaParameterization::Unit),
        "fixed-ratio" | "fixed_ratio" => {
            let r = eta_ratio.ok_or_else(|| {
                PyValueError::new_err("eta_mode='fixed-ratio' requires eta_ratio > 0")
            })?;
            if !r.is_finite() || r <= 0.0 {
                return Err(PyValueError::new_err("eta_ratio must be finite and > 0"));
            }
            if !eta_ratio_sd.is_finite() || eta_ratio_sd < 0.0 {
                return Err(PyValueError::new_err(
                    "eta_ratio_sd must be finite and >= 0",
                ));
            }
            Ok(EtaParameterization::FixedRatio {
                eta_ratio: r,
                eta_ratio_sd,
            })
        }
        other => Err(PyValueError::new_err(format!(
            "unsupported eta_mode '{other}' (expected ratio|fixed-ratio|shared-r1|unit)"
        ))),
    }
}

fn read_table_input(
    py: Python<'_>,
    path_or_text: &Bound<'_, PyAny>,
) -> PyResult<String> {
    let (input, from_pathlike) = extract_path_or_text(py, path_or_text, "path_or_text")?;
    if from_pathlike || (!input.contains('\n') && Path::new(&input).is_file()) {
        fs::read_to_string(&input).map_err(|e| PyIOError::new_err(format!("read failed: {e}")))
    } else {
        Ok(input)
    }
}

/// Parse a CSV/TSV ZZ-exchange intensity table, returning `{datasets, parser_warnings}` and
/// emitting Python `UserWarning`s for any parser warnings (`X2`).
#[pyfunction]
#[pyo3(signature = (path_or_text, default_residue="RES1", pulse_sequence="conventional"))]
pub fn parse_zz_exchange_table(
    py: Python<'_>,
    path_or_text: &Bound<'_, PyAny>,
    default_residue: &str,
    pulse_sequence: &str,
) -> PyResult<PyObject> {
    let text = read_table_input(py, path_or_text)?;
    let seq = ZzPulseSequence::parse_label(pulse_sequence).map_err(PyValueError::new_err)?;
    let default_res = default_residue.to_string();
    let (datasets, parser_warnings) = run_released(py, move || {
        parse_zz_intensity_table_with_warnings(&text, &default_res, seq)
            .map_err(PyValueError::new_err)
    })?;
    emit_python_warnings(py, &parser_warnings)?;
    let val = json!({
        "datasets": datasets,
        "parser_warnings": parser_warnings,
    });
    json_to_py(py, &val)
}

/// Fit a ZZ-exchange intensity table (`two-state`, `trosy-4op`, or `miloushev`), preserving
/// parser warnings (`X2`) and exposing `eta_assumption` alongside every rate (`X3`).
#[pyfunction]
#[pyo3(signature = (
    path_or_text,
    *,
    default_residue="RES1",
    pulse_sequence="conventional",
    model="two-state",
    eta_mode="ratio",
    eta_ratio=None,
    eta_ratio_sd=0.0,
    per_state=false,
    known_pb_over_pa=None,
    mc_replicates=200,
    seed=20260032
))]
#[allow(clippy::too_many_arguments)]
pub fn fit_zz_exchange(
    py: Python<'_>,
    path_or_text: &Bound<'_, PyAny>,
    default_residue: &str,
    pulse_sequence: &str,
    model: &str,
    eta_mode: &str,
    eta_ratio: Option<f64>,
    eta_ratio_sd: f64,
    per_state: bool,
    known_pb_over_pa: Option<f64>,
    mc_replicates: usize,
    seed: u64,
) -> PyResult<PyObject> {
    let text = read_table_input(py, path_or_text)?;
    let seq = ZzPulseSequence::parse_label(pulse_sequence).map_err(PyValueError::new_err)?;
    let emode = parse_eta_mode_py(eta_mode, eta_ratio, eta_ratio_sd)?;
    let model_norm = model.trim().to_ascii_lowercase();
    let default_res = default_residue.to_string();
    let cfg = ZzFitConfig {
        eta_mode: emode,
        mc_replicates,
        seed,
        known_population_ratio_pb_over_pa: known_pb_over_pa,
        ..Default::default()
    };

    let (val, parser_warnings) = run_released(py, move || {
        let (datasets, parser_warnings) =
            parse_zz_intensity_table_with_warnings(&text, &default_res, seq)
                .map_err(PyValueError::new_err)?;
        let mut results = Vec::with_capacity(datasets.len());
        for ds in &datasets {
            match model_norm.as_str() {
                "two-state" | "2state" | "farrow" => {
                    let r = fit_four_curve(ds, &cfg).map_err(PyValueError::new_err)?;
                    results.push(serde_json::to_value(&r).map_err(|e| PyValueError::new_err(e.to_string()))?);
                }
                "trosy-4op" | "trosy" | "4op" => {
                    let r = fit_trosy_four_operator(ds, &cfg, per_state)
                        .map_err(PyValueError::new_err)?;
                    results.push(serde_json::to_value(&r).map_err(|e| PyValueError::new_err(e.to_string()))?);
                }
                "miloushev" | "x" => {
                    let r = fit_miloushev_composite_ratio(ds, known_pb_over_pa, cfg.max_iters)
                        .map_err(PyValueError::new_err)?;
                    results.push(serde_json::to_value(&r).map_err(|e| PyValueError::new_err(e.to_string()))?);
                }
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unsupported model '{other}' (expected two-state|trosy-4op|miloushev)"
                    )));
                }
            }
        }
        Ok((
            json!({
                "eta_assumption": cfg.eta_mode.assumption_label(),
                "parser_warnings": parser_warnings,
                "results": results,
            }),
            parser_warnings,
        ))
    })?;
    emit_python_warnings(py, &parser_warnings)?;
    json_to_py(py, &val)
}

/// Global multi-residue ZZ-exchange fit (shared product with `R-1` df in `ratio` mode; shared
/// `(k_AB, k_BA)` in `fixed-ratio`/`shared-r1`/`unit`), preserving parser warnings (`X2`) and
/// exposing `eta_assumption` alongside rates (`X3`).
#[pyfunction]
#[pyo3(signature = (
    path_or_text,
    *,
    pulse_sequence="conventional",
    eta_mode="ratio",
    eta_ratio=None,
    eta_ratio_sd=0.0,
    alpha=0.05
))]
#[allow(clippy::too_many_arguments)]
pub fn fit_zz_exchange_global(
    py: Python<'_>,
    path_or_text: &Bound<'_, PyAny>,
    pulse_sequence: &str,
    eta_mode: &str,
    eta_ratio: Option<f64>,
    eta_ratio_sd: f64,
    alpha: f64,
) -> PyResult<PyObject> {
    let text = read_table_input(py, path_or_text)?;
    let seq = ZzPulseSequence::parse_label(pulse_sequence).map_err(PyValueError::new_err)?;
    let emode = parse_eta_mode_py(eta_mode, eta_ratio, eta_ratio_sd)?;
    let cfg = ZzFitConfig {
        eta_mode: emode,
        mc_replicates: 0,
        homogeneity_alpha: alpha,
        ..Default::default()
    };
    let (val, parser_warnings) = run_released(py, move || {
        let (datasets, parser_warnings) =
            parse_zz_intensity_table_with_warnings(&text, "RES1", seq)
                .map_err(PyValueError::new_err)?;
        let g = fit_global_shared_rates(&datasets, &cfg).map_err(PyValueError::new_err)?;
        Ok((
            json!({
                "eta_assumption": g.eta_assumption,
                "parser_warnings": parser_warnings,
                "result": g,
            }),
            parser_warnings,
        ))
    })?;
    emit_python_warnings(py, &parser_warnings)?;
    json_to_py(py, &val)
}

/// Fit weighted Arrhenius and Eyring transition-state models from `(T_K, k_s_inv[, err])` tuples.
#[pyfunction]
pub fn fit_zz_exchange_temperature(
    py: Python<'_>,
    points: Vec<(f64, f64, Option<f64>)>,
) -> PyResult<PyObject> {
    let data: Vec<TempRateDatum> = points
        .into_iter()
        .map(|(temperature_k, rate_s_inv, rate_err_s_inv)| TempRateDatum {
            temperature_k,
            rate_s_inv,
            rate_err_s_inv,
        })
        .collect();
    let val = run_released(py, move || {
        let (ey, ar) = fit_zz_temperature_series(&data).map_err(PyValueError::new_err)?;
        Ok(json!({ "eyring": ey, "arrhenius": ar }))
    })?;
    json_to_py(py, &val)
}

/// Convert apparent pseudo-first-order rate `k_app` to bimolecular `k_on = k_app / [L]`.
#[pyfunction]
#[pyo3(signature = (k_app_s_inv, k_app_err_s_inv, ligand_conc_m, ligand_conc_err_m=0.0))]
pub fn convert_zz_exchange_kon(
    py: Python<'_>,
    k_app_s_inv: f64,
    k_app_err_s_inv: f64,
    ligand_conc_m: f64,
    ligand_conc_err_m: f64,
) -> PyResult<PyObject> {
    let val = run_released(py, move || {
        let est = convert_bimolecular_kon(
            k_app_s_inv,
            k_app_err_s_inv,
            ligand_conc_m,
            ligand_conc_err_m,
        )
        .map_err(PyValueError::new_err)?;
        serde_json::to_value(&est).map_err(|e| PyValueError::new_err(e.to_string()))
    })?;
    json_to_py(py, &val)
}
