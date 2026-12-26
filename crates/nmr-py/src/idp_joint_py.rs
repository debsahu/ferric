//! Pure-Rust `PyO3` helper for `assign_backbone(..., solver="idp-joint")` wrapping
//! `nmr_core::joint_idp_solver` (`assign_joint_idp_cpu`), mirroring `execute_idp_joint_workflow`
//! in `crates/nmr-cli/src/main.rs`.

use nmr_core::c13_detected::{
    C13DetectedExp, C13PickedDataset, C13Strip3DPeak, Caco2DPeak, CacoPeakKind, CasMode, CasPeak,
    CasSpectrum, Con2DPeak,
};
use nmr_core::joint_idp_solver::{
    assign_joint_idp_cpu, DirectionalNnPeak, HncaconhPeak, JointIdpAssignResult, JointIdpConfig,
    JointIdpDataset,
};
use nmr_core::peaks::{self, Peak};
use nmr_core::sequence;
use nmr_core::spinsystems::HncacbPolarity;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::{
    emit_python_warnings, json_to_py, require_finite, root_label_priority, run_released,
    select_single_hsqc_root_list,
};

const ALLOWED_IDP_PEAK_KEYS: &[&str] = &[
    "exp",
    "h",
    "n",
    "c",
    "c_prev",
    "ca",
    "n_prev",
    "n_partner",
    "h2",
    "sign",
    "height",
    "volume",
];

fn opt_finite(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<f64>> {
    match d.get_item(key)? {
        Some(v) if !v.is_none() => Ok(Some(require_finite(
            v.extract()?,
            &format!("peak '{key}'"),
        )?)),
        _ => Ok(None),
    }
}

fn caco_kind_from_shift(ca_ppm: f64, sign: i32) -> CacoPeakKind {
    if sign < 0 {
        CacoPeakKind::GlyOppositePhase
    } else if ca_ppm <= 47.8 {
        CacoPeakKind::GlyRegion
    } else if ca_ppm >= 58.0 {
        CacoPeakKind::SerThrProDownfield
    } else {
        CacoPeakKind::GeneralAliphatic
    }
}

fn normalize_idp_exp(raw: &str) -> String {
    raw.trim()
        .to_ascii_uppercase()
        .replace(['(', ')', '-', '_'], "")
}

fn parse_cas_spectra(obj_opt: Option<&Bound<'_, PyList>>) -> PyResult<Vec<CasSpectrum>> {
    let Some(list) = obj_opt else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(list.len());
    for (idx, item) in list.iter().enumerate() {
        let d = item
            .downcast::<PyDict>()
            .map_err(|_| PyTypeError::new_err(format!("cas_spectra[{idx}] must be a dict")))?;
        let name: String = match d.get_item("name")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => format!("cas_{idx}"),
        };
        let mode_str: String = d
            .get_item("mode")?
            .ok_or_else(|| PyValueError::new_err(format!("cas_spectra[{idx}] missing 'mode'")))?
            .extract()?;
        let mode = match mode_str.trim().to_ascii_lowercase().as_str() {
            "cacon" => CasMode::Cacon,
            "canco" => CasMode::Canco,
            other => {
                return Err(PyValueError::new_err(format!(
                    "cas_spectra[{idx}] invalid mode '{other}' (expected 'cacon' or 'canco')"
                )));
            }
        };
        let raw_residues: Vec<String> = d
            .get_item("residues")?
            .ok_or_else(|| PyValueError::new_err(format!("cas_spectra[{idx}] missing 'residues'")))?
            .extract()?;
        let mut residues = Vec::with_capacity(raw_residues.len());
        for r in &raw_residues {
            let trimmed = r.trim();
            let norm = if trimmed.len() == 1 {
                let ch = trimmed.chars().next().unwrap().to_ascii_uppercase();
                let three = nmr_core::priors::one_to_three(ch);
                if three == "UNK" || three == "XAA" {
                    None
                } else {
                    Some(three)
                }
            } else {
                sequence::normalize_three_letter_residue(trimmed)
            }
            .ok_or_else(|| {
                PyValueError::new_err(format!(
                    "cas_spectra[{idx}] contains unknown residue name {r:?}"
                ))
            })?;
            residues.push(norm.to_string());
        }
        let peaks_obj = d
            .get_item("peaks")?
            .ok_or_else(|| PyValueError::new_err(format!("cas_spectra[{idx}] missing 'peaks'")))?;
        let peaks_list = peaks_obj.downcast::<PyList>().map_err(|_| {
            PyTypeError::new_err(format!("cas_spectra[{idx}]['peaks'] must be a list"))
        })?;
        let mut peaks = Vec::with_capacity(peaks_list.len());
        for p_item in peaks_list.iter() {
            let pd = p_item
                .downcast::<PyDict>()
                .map_err(|_| PyTypeError::new_err("each CAS peak must be a dict"))?;
            let c_prime_ppm = opt_finite(pd, "c_prev")?
                .or(opt_finite(pd, "c")?)
                .ok_or_else(|| PyValueError::new_err("CAS peak missing 'c_prev' or 'c'"))?;
            let n_ppm = opt_finite(pd, "n")?
                .ok_or_else(|| PyValueError::new_err("CAS peak missing 'n'"))?;
            let height = opt_finite(pd, "height")?.unwrap_or(1.0);
            let volume = opt_finite(pd, "volume")?.unwrap_or(height);
            peaks.push(CasPeak {
                c_prime_ppm,
                n_ppm,
                height,
                volume,
            });
        }
        out.push(CasSpectrum {
            name,
            mode,
            residues,
            peaks,
        });
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn run_assign_idp_joint(
    py: Python<'_>,
    seq_three: Vec<String>,
    seq_ids: Vec<i32>,
    raw_peaks: Vec<PyObject>,
    cas_spectra_py: Option<&Bound<'_, PyList>>,
    seeds: usize,
    temp_k: f64,
    ph: f64,
    proton_mhz: f64,
    auto_reference: bool,
    runs: Option<usize>,
    steps: Option<usize>,
) -> PyResult<PyObject> {
    if !temp_k.is_finite() || !(250.0..=360.0).contains(&temp_k) {
        return Err(PyValueError::new_err(format!(
            "invalid temp_k {temp_k}: expected finite temperature in [250.0, 360.0] K"
        )));
    }
    if !ph.is_finite() || !(1.0..=12.0).contains(&ph) {
        return Err(PyValueError::new_err(format!(
            "invalid ph {ph}: expected finite pH in [1.0, 12.0]"
        )));
    }
    if !proton_mhz.is_finite() || proton_mhz <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "invalid proton_mhz {proton_mhz}: must be finite and positive"
        )));
    }
    if seeds == 0 {
        return Err(PyValueError::new_err("seeds must be >= 1"));
    }

    let mut hn_peaks_raw: Vec<Peak> = Vec::new();
    let mut c13_ds = C13PickedDataset::default();
    let mut hncacon_nn_edges: Vec<DirectionalNnPeak> = Vec::new();
    let mut hncaconh_peaks: Vec<HncaconhPeak> = Vec::new();

    for item in &raw_peaks {
        let d = item
            .bind(py)
            .downcast::<PyDict>()
            .map_err(|_| PyTypeError::new_err("each peak must be a dict"))?;
        let mut unknown = Vec::new();
        for k_obj in d.keys().iter() {
            let k: String = k_obj
                .extract()
                .map_err(|_| PyTypeError::new_err("peak dict keys must be strings"))?;
            if !ALLOWED_IDP_PEAK_KEYS.contains(&k.as_str()) {
                unknown.push(k);
            }
        }
        if !unknown.is_empty() {
            unknown.sort();
            return Err(PyValueError::new_err(format!(
                "unknown peak dict key(s): {}; allowed keys for idp-joint are {:?}",
                unknown.join(", "),
                ALLOWED_IDP_PEAK_KEYS
            )));
        }

        let raw_exp: String = d
            .get_item("exp")?
            .ok_or_else(|| PyValueError::new_err("peak dict missing required key 'exp'"))?
            .extract()?;
        let norm = normalize_idp_exp(&raw_exp);
        let h_opt = opt_finite(d, "h")?;
        let n_opt = opt_finite(d, "n")?;
        let c_opt = opt_finite(d, "c")?;
        let c_prev_opt = opt_finite(d, "c_prev")?;
        let ca_opt = opt_finite(d, "ca")?;
        let n_prev_opt = opt_finite(d, "n_prev")?;
        let n_partner_opt = opt_finite(d, "n_partner")?;
        let h2_opt = opt_finite(d, "h2")?;
        let sign: i32 = match d.get_item("sign")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => 1,
        };
        let height_opt = opt_finite(d, "height")?;
        let volume_opt = opt_finite(d, "volume")?;
        let ht = height_opt.unwrap_or(1.0);
        let vol = volume_opt.unwrap_or(ht);

        if let Some(c13_exp) = C13DetectedExp::from_name(&raw_exp) {
            match c13_exp {
                C13DetectedExp::Con2D => {
                    let c_prev = c_prev_opt.or(c_opt).ok_or_else(|| {
                        PyValueError::new_err("CON peak requires 'c' or 'c_prev' (13C' ppm)")
                    })?;
                    let n_curr = n_opt
                        .ok_or_else(|| PyValueError::new_err("CON peak requires 'n' (15N ppm)"))?;
                    c13_ds.con_roots.push(Con2DPeak {
                        c_prev_ppm: c_prev,
                        n_curr_ppm: n_curr,
                        height: ht,
                        volume: vol,
                        is_proline_imino_region: n_curr >= 131.5,
                        deconvolved_from_cluster: false,
                    });
                }
                C13DetectedExp::Caco2D => {
                    let c_curr = c_opt.or(c_prev_opt).ok_or_else(|| {
                        PyValueError::new_err("CACO peak requires 'c' (carbonyl 13C' ppm)")
                    })?;
                    let ca_curr = ca_opt.ok_or_else(|| {
                        PyValueError::new_err("CACO peak requires 'ca' (13CA ppm)")
                    })?;
                    c13_ds.caco_peaks.push(Caco2DPeak {
                        c_curr_ppm: c_curr,
                        ca_curr_ppm: ca_curr,
                        sign,
                        height: ht,
                        volume: vol,
                        kind: caco_kind_from_shift(ca_curr, sign),
                    });
                }
                exp_kind => {
                    let c_prime = c_prev_opt.or(c_opt).ok_or_else(|| {
                        PyValueError::new_err(format!("{raw_exp} peak requires 'c_prev' or 'c'"))
                    })?;
                    let n_ppm = n_opt.ok_or_else(|| {
                        PyValueError::new_err(format!("{raw_exp} peak requires 'n'"))
                    })?;
                    let c_ind = if exp_kind == C13DetectedExp::Canco3D {
                        ca_opt
                            .or(if c_prev_opt.is_some() { c_opt } else { None })
                            .ok_or_else(|| {
                                PyValueError::new_err(format!(
                                    "{raw_exp} peak requires two carbon shifts: 'c_prev' (or 'c') and 'ca' (indirect 13C ppm)"
                                ))
                            })?
                    } else {
                        ca_opt.or(c_opt).ok_or_else(|| {
                            PyValueError::new_err(format!(
                                "{raw_exp} peak requires 'ca' (indirect 13C ppm) or 'c'"
                            ))
                        })?
                    };
                    c13_ds.strip_peaks.push(C13Strip3DPeak {
                        exp: exp_kind,
                        c_prime_ppm: c_prime,
                        n_ppm,
                        c_indirect_ppm: c_ind,
                        sign,
                        height: ht,
                        volume: vol,
                        anchor_root_idx: None,
                    });
                }
            }
            continue;
        }

        match norm.as_str() {
            "HNCACON" | "NCACON" | "HACANCACON" => {
                let c_prev = c_prev_opt.or(c_opt).ok_or_else(|| {
                    PyValueError::new_err("HNCACON peak requires 'c_prev' or 'c'")
                })?;
                let n_curr =
                    n_opt.ok_or_else(|| PyValueError::new_err("HNCACON peak requires 'n'"))?;
                let n_prev = n_prev_opt.or(n_partner_opt).ok_or_else(|| {
                    PyValueError::new_err("HNCACON peak requires 'n_prev' or 'n_partner'")
                })?;
                // Match CLI default SNR (8.0) when height is omitted.
                hncacon_nn_edges.push(DirectionalNnPeak {
                    c_prev_ppm: c_prev,
                    n_curr_ppm: n_curr,
                    n_prev_ppm: n_prev,
                    snr: height_opt.unwrap_or(8.0),
                });
            }
            "BTHNCACONH" | "HNCACONH" => {
                let h =
                    h_opt.ok_or_else(|| PyValueError::new_err("BT_HNCACONH peak requires 'h'"))?;
                let n_curr =
                    n_opt.ok_or_else(|| PyValueError::new_err("BT_HNCACONH peak requires 'n'"))?;
                let n_partner = n_partner_opt.or(n_prev_opt).ok_or_else(|| {
                    PyValueError::new_err("BT_HNCACONH peak requires 'n_partner' or 'n_prev'")
                })?;
                hncaconh_peaks.push(HncaconhPeak {
                    h_ppm: h,
                    n_curr_ppm: n_curr,
                    n_partner_ppm: n_partner,
                    height: ht,
                });
            }
            _ => {
                if root_label_priority(&norm).is_none() && !peaks::is_known_experiment(&norm) {
                    return Err(PyValueError::new_err(format!(
                        "unknown idp-joint experiment '{raw_exp}'"
                    )));
                }
                let h = h_opt
                    .ok_or_else(|| PyValueError::new_err(format!("{raw_exp} peak requires 'h'")))?;
                let n = n_opt
                    .ok_or_else(|| PyValueError::new_err(format!("{raw_exp} peak requires 'n'")))?;
                hn_peaks_raw.push(Peak {
                    exp: norm,
                    h,
                    n,
                    c: c_opt,
                    sign,
                    height: height_opt,
                    volume: volume_opt,
                    h2: h2_opt,
                });
            }
        }
    }

    let cas_spectra = parse_cas_spectra(cas_spectra_py)?;

    let (hn_peaks, root_used, root_warnings) = if hn_peaks_raw
        .iter()
        .any(|p| root_label_priority(&p.exp).is_some())
    {
        let (filtered, winner, warns) = select_single_hsqc_root_list(hn_peaks_raw)?;
        (filtered, Some(winner), warns)
    } else {
        (hn_peaks_raw, None, Vec::new())
    };
    emit_python_warnings(py, &root_warnings)?;

    if hn_peaks.is_empty()
        && c13_ds.con_roots.is_empty()
        && c13_ds.caco_peaks.is_empty()
        && c13_ds.strip_peaks.is_empty()
        && hncacon_nn_edges.is_empty()
        && hncaconh_peaks.is_empty()
        && cas_spectra.is_empty()
    {
        return Err(PyValueError::new_err(
            "idp-joint requires at least one HN or 13C-detected peak",
        ));
    }

    let dataset = JointIdpDataset {
        hn_peaks,
        c13_dataset: c13_ds,
        cas_spectra,
        hncacon_nn_edges,
        hncaconh_peaks,
        reciprocal_nn_pairs: Vec::new(),
        proton_mhz,
        user_locks: Vec::new(),
    };

    let seq_for_solve = seq_three.clone();
    let ids_for_solve = seq_ids.clone();
    let (best_res, seed_scores) = run_released(py, move || {
        let mut best: Option<JointIdpAssignResult> = None;
        let mut scores = Vec::with_capacity(seeds);
        for s in 0..seeds {
            let mut cfg = JointIdpConfig {
                temperature_k: temp_k,
                ph,
                proton_mhz: dataset.proton_mhz,
                hncacb_polarity: HncacbPolarity::Auto,
                auto_reference_offset: auto_reference,
                seed: s as u64,
                seq_ids: Some(ids_for_solve.clone()),
                ..JointIdpConfig::default()
            };
            if let Some(r) = runs {
                cfg.replicas = r.max(4);
            }
            if let Some(st) = steps {
                cfg.steps_per_system = st.max(200);
            }
            let res = assign_joint_idp_cpu(&dataset, &seq_for_solve, &cfg)
                .map_err(PyValueError::new_err)?;
            scores.push(res.score);
            if best.as_ref().is_none_or(|prev| res.score > prev.score) {
                best = Some(res);
            }
        }
        Ok((best.expect("seeds >= 1"), scores))
    })?;

    let assignments = PyList::empty_bound(py);
    let mut unassigned_count = 0usize;
    for (node_idx, (&pos, &conf)) in best_res
        .position
        .iter()
        .zip(best_res.confidence.iter())
        .enumerate()
    {
        let node = &best_res.nodes[node_idx];
        let entry = PyDict::new_bound(py);
        entry.set_item("system_index", node_idx)?;
        entry.set_item("h", node.h_curr)?;
        entry.set_item("n", node.n_curr)?;
        entry.set_item("c_prev", node.c_prev)?;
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

    let offsets_json = serde_json::to_value(best_res.fitted_offsets)
        .map_err(|e| PyValueError::new_err(format!("serialization error: {e}")))?;
    let res_assign_json = serde_json::to_value(&best_res.residue_assignments)
        .map_err(|e| PyValueError::new_err(format!("serialization error: {e}")))?;

    let route_support = PyDict::new_bound(py);
    route_support.set_item(
        "cross_validated_hn_and_con",
        best_res.n_cross_validated_hn_con,
    )?;
    route_support.set_item("hn_route_only", best_res.n_hn_route_only)?;
    route_support.set_item("con_pro_bridges", best_res.n_con_pro_bridges)?;
    route_support.set_item("con_route_only", best_res.n_con_route_only)?;

    let out = PyDict::new_bound(py);
    out.set_item("solver", "idp-joint")?;
    out.set_item("root_experiment_used", root_used)?;
    out.set_item("score", best_res.score)?;
    out.set_item("seed_scores", seed_scores)?;
    out.set_item("sequence", &seq_three)?;
    out.set_item("seq_ids", &seq_ids)?;
    out.set_item("position", &best_res.position)?;
    out.set_item("confidence", &best_res.confidence)?;
    out.set_item("unassigned_count", unassigned_count)?;
    out.set_item("assignments", assignments)?;
    out.set_item("qc_verdict", best_res.qc_verdict.as_str())?;
    out.set_item("qc_reasons", &best_res.qc_reasons)?;
    out.set_item("fitted_offsets", json_to_py(py, &offsets_json)?)?;
    out.set_item("proline_bridge_recovery", best_res.proline_bridge_recovery)?;
    out.set_item("route_support", route_support)?;
    out.set_item("residue_assignments", json_to_py(py, &res_assign_json)?)?;
    out.set_item("warnings", root_warnings)?;
    Ok(out.into_any().unbind())
}
