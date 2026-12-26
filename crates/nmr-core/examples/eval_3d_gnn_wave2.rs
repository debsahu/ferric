//! Honest single-shot Phase 37 evaluator (`FNMR3D01` + `DP4+` + Haasnoot-Altona `3J`).
//!
//! Takes purely CLI arguments (zero hardcoded private paths):
//! ```text
//! eval_3d_gnn_wave2 --bundle <nmr_gnn_3d_v1.bin> \
//!   [--holdout <holdout_c_aligned.jsonl>] \
//!   [--set-a <set_a_diastereomers.jsonl>] \
//!   [--google20 <benchmark_20_experimental.json>] \
//!   [--out <rust_per_mol_dump.json>]
//! ```

use std::collections::BTreeMap;
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::time::Instant;

use nmr_core::chem_analyt::conformer_gen::{generate_conformers_from_smiles, ConformerGenConfig};
use nmr_core::chem_analyt::conformer_gnn_3d::{
    decode_3d_gnn_bundle, predict_ensemble_3d_residuals, ConformerGnn3dBundle,
};
use nmr_core::chem_analyt::conformer_shifts::{
    compute_boltzmann_weights, haasnoot_altona_3j_hh_hz, Conformer3D, VicinalSubstituent,
};
use nmr_core::chem_analyt::elucidation::{
    run_elucidation_loop, ForwardSimulationConfig, ObservedSpectra, ScoringConfig, SuggestionConfig,
};
use nmr_core::chem_analyt::nmr_predict::{
    embedded_gnn_ensemble, predict_nmr_with_options, NmrNucleus, NmrPredictOptions,
    NmrPredictorMode,
};
use nmr_core::chem_analyt::AnalytMol;
use nmr_core::csp::hungarian_min_cost_assignment;
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Debug)]
struct Args {
    bundle: String,
    holdout: Option<String>,
    set_a: Option<String>,
    google20: Option<String>,
    out: Option<String>,
    alpha_c: Option<f64>,
    alpha_h: Option<f64>,
    sigma_scale_c: Option<f64>,
    sigma_scale_h: Option<f64>,
    dump_atoms: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut bundle = None;
    let mut holdout = None;
    let mut set_a = None;
    let mut google20 = None;
    let mut out = None;
    let mut alpha_c = None;
    let mut alpha_h = None;
    let mut sigma_scale_c = None;
    let mut sigma_scale_h = None;
    let mut dump_atoms = false;
    let mut it = env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut next = |f: &str| it.next().ok_or_else(|| format!("missing value for {f}"));
        match flag.as_str() {
            "--bundle" => bundle = Some(next("--bundle")?),
            "--holdout" => holdout = Some(next("--holdout")?),
            "--set-a" => set_a = Some(next("--set-a")?),
            "--google20" => google20 = Some(next("--google20")?),
            "--out" => out = Some(next("--out")?),
            "--alpha-c" => {
                alpha_c = Some(
                    next("--alpha-c")?
                        .parse::<f64>()
                        .map_err(|_| "invalid --alpha-c")?,
                );
            }
            "--alpha-h" => {
                alpha_h = Some(
                    next("--alpha-h")?
                        .parse::<f64>()
                        .map_err(|_| "invalid --alpha-h")?,
                );
            }
            "--sigma-scale-c" => {
                sigma_scale_c = Some(
                    next("--sigma-scale-c")?
                        .parse::<f64>()
                        .map_err(|_| "invalid --sigma-scale-c")?,
                );
            }
            "--sigma-scale-h" => {
                sigma_scale_h = Some(
                    next("--sigma-scale-h")?
                        .parse::<f64>()
                        .map_err(|_| "invalid --sigma-scale-h")?,
                );
            }
            "--dump-atoms" => dump_atoms = true,
            other => return Err(format!("unknown flag: {other}")),
        }
    }
    Ok(Args {
        bundle: bundle.ok_or("missing --bundle")?,
        holdout,
        set_a,
        google20,
        out,
        alpha_c,
        alpha_h,
        sigma_scale_c,
        sigma_scale_h,
        dump_atoms,
    })
}

#[derive(Debug, Deserialize)]
struct HoldoutRow {
    source_id: String,
    inchikey14: String,
    solvent: String,
    smiles: String,
    elements: Vec<String>,
    in_r2_dev_seen_scaffold: bool,
    has_stereo: bool,
    c13_by_heavy: BTreeMap<String, f64>,
    h1_by_heavy: BTreeMap<String, Vec<f64>>,
}

#[derive(Debug, Deserialize)]
struct RichPeak1H {
    #[serde(default)]
    shift_ppm: f64,
    #[serde(default)]
    j_hz: Vec<f64>,
}

#[derive(Debug, Deserialize)]
struct SetAPair {
    pair_id: String,
    inchikey14: String,
    stereo_kind: String,
    in_v0241_2d_train: bool,
    same_solvent: bool,
    smiles_a: String,
    smiles_b: String,
    solvent_a: String,
    solvent_b: String,
    peaks_13c_a: Vec<f64>,
    peaks_13c_b: Vec<f64>,
    peaks_1h_a: Vec<f64>,
    peaks_1h_b: Vec<f64>,
    #[serde(default)]
    peaks_1h_rich_a: Vec<RichPeak1H>,
    #[serde(default)]
    peaks_1h_rich_b: Vec<RichPeak1H>,
}

fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        0.0
    } else {
        xs.iter().sum::<f64>() / xs.len() as f64
    }
}

fn percentile(xs: &mut [f64], q: f64) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.sort_by(|a, b| a.total_cmp(b));
    let pos = q.clamp(0.0, 1.0) * (xs.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let f = pos - lo as f64;
    xs[lo] * (1.0 - f) + xs[hi] * f
}

/// Exact Hungarian optimal matching MAE between predicted and observed peak lists.
fn hungarian_mae(pred: &[f64], obs: &[f64], mean_center: bool) -> f64 {
    if pred.is_empty() || obs.is_empty() {
        return 0.0;
    }
    let pm = if mean_center { mean(pred) } else { 0.0 };
    let om = if mean_center { mean(obs) } else { 0.0 };
    let nr = pred.len();
    let nc = obs.len();
    let mut cost = vec![vec![0.0f64; nc]; nr];
    for (i, &p) in pred.iter().enumerate() {
        for (j, &o) in obs.iter().enumerate() {
            cost[i][j] = ((p - pm) - (o - om)).abs();
        }
    }
    let (assign, _) = if nr <= nc {
        match hungarian_min_cost_assignment(&cost) {
            Ok(v) => v,
            Err(_) => return 0.0,
        }
    } else {
        let mut t = vec![vec![0.0f64; nr]; nc];
        for (i, row) in cost.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                t[j][i] = v;
            }
        }
        let (a_t, _) = match hungarian_min_cost_assignment(&t) {
            Ok(v) => v,
            Err(_) => return 0.0,
        };
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for (j, &i) in a_t.iter().enumerate() {
            if i < nr {
                sum += t[j][i];
                cnt += 1;
            }
        }
        return if cnt > 0 { sum / cnt as f64 } else { 0.0 };
    };
    let mut sum = 0.0;
    let mut cnt = 0usize;
    for (i, &j) in assign.iter().enumerate() {
        if j < nc {
            sum += cost[i][j];
            cnt += 1;
        }
    }
    if cnt > 0 {
        sum / cnt as f64
    } else {
        0.0
    }
}

fn huggins_delta_chi(el: &str) -> f64 {
    // Pauling-Huggins electronegativity difference relative to H (2.20)
    match el {
        "F" => 1.78,
        "O" => 1.24,
        "Cl" => 0.96,
        "N" => 0.84,
        "Br" => 0.76,
        "I" => 0.46,
        "S" => 0.38,
        "C" => 0.35,
        "P" => -0.01,
        "B" => -0.16,
        "Si" => -0.30,
        _ => 0.0,
    }
}

fn dihedral_deg(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], p3: [f64; 3]) -> f64 {
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let norm = |a: [f64; 3]| dot(a, a).sqrt();
    let b0 = sub(p0, p1);
    let b1 = sub(p2, p1);
    let b2 = sub(p3, p2);
    let nb1 = norm(b1);
    if nb1 < 1e-9 {
        return 0.0;
    }
    let b1u = [b1[0] / nb1, b1[1] / nb1, b1[2] / nb1];
    let v = sub(
        b0,
        [
            dot(b0, b1u) * b1u[0],
            dot(b0, b1u) * b1u[1],
            dot(b0, b1u) * b1u[2],
        ],
    );
    let w = sub(
        b2,
        [
            dot(b2, b1u) * b1u[0],
            dot(b2, b1u) * b1u[1],
            dot(b2, b1u) * b1u[2],
        ],
    );
    let x = dot(v, w);
    let y = dot(cross(b1u, v), w);
    y.atan2(x).to_degrees()
}

/// Compute Boltzmann-averaged vicinal aliphatic 3J(H,H) paired with parent proton shift proxy.
fn predict_boltzmann_3j_hh(
    confs: &[Conformer3D],
    weights: &[f64],
    heavy_h_shifts: &BTreeMap<usize, Vec<(f64, f64)>>,
    heavy_to_3d: &[usize],
    heavy_attached_h: &[Vec<usize>],
) -> Vec<(f64, f64)> {
    if confs.is_empty() {
        return Vec::new();
    }
    let c0 = &confs[0];
    let n = c0.atoms.len();
    let mut adj = vec![Vec::<(usize, u8)>::new(); n];
    for b in &c0.bonds {
        adj[b.atom_a].push((b.atom_b, b.order));
        adj[b.atom_b].push((b.atom_a, b.order));
    }
    // Map 3D H index -> predicted proton chemical shift (ppm)
    let mut h_shift_map = BTreeMap::<usize, f64>::new();
    for (hi, hs3d) in heavy_attached_h.iter().enumerate() {
        if let Some(preds) = heavy_h_shifts.get(&hi) {
            for (&h3, &(mu, _)) in hs3d.iter().zip(preds.iter()) {
                h_shift_map.insert(h3, mu);
            }
        }
    }
    let _ = heavy_to_3d;
    let mut out = Vec::new();
    for b in &c0.bonds {
        if b.order != 1 || b.aromatic {
            continue;
        }
        let ca = b.atom_a;
        let cb = b.atom_b;
        if c0.atoms[ca].element != "C" || c0.atoms[cb].element != "C" {
            continue;
        }
        if adj[ca].len() != 4 || adj[cb].len() != 4 {
            continue;
        }
        let hs_a: Vec<usize> = adj[ca]
            .iter()
            .filter(|&&(nb, _)| c0.atoms[nb].element == "H")
            .map(|&(nb, _)| nb)
            .collect();
        let hs_b: Vec<usize> = adj[cb]
            .iter()
            .filter(|&&(nb, _)| c0.atoms[nb].element == "H")
            .map(|&(nb, _)| nb)
            .collect();
        if hs_a.is_empty() || hs_b.is_empty() {
            continue;
        }
        let mut subs = Vec::new();
        for &(nb, _) in &adj[ca] {
            if nb != cb && c0.atoms[nb].element != "H" {
                subs.push(VicinalSubstituent {
                    delta_chi: huggins_delta_chi(&c0.atoms[nb].element),
                    orientation_xi: 1.0,
                });
            }
        }
        for &(nb, _) in &adj[cb] {
            if nb != ca && c0.atoms[nb].element != "H" {
                subs.push(VicinalSubstituent {
                    delta_chi: huggins_delta_chi(&c0.atoms[nb].element),
                    orientation_xi: -1.0,
                });
            }
        }
        for &ha in &hs_a {
            let sa = h_shift_map.get(&ha).copied().unwrap_or(1.5);
            for &hb in &hs_b {
                let mut j_avg = 0.0;
                for (conf, &w) in confs.iter().zip(weights) {
                    let phi = dihedral_deg(
                        conf.atoms[ha].coords_angstrom,
                        conf.atoms[ca].coords_angstrom,
                        conf.atoms[cb].coords_angstrom,
                        conf.atoms[hb].coords_angstrom,
                    );
                    if let Ok(j) = haasnoot_altona_3j_hh_hz(phi, &subs) {
                        j_avg += w * j;
                    }
                }
                if j_avg.is_finite() {
                    out.push((sa, j_avg));
                }
            }
        }
    }
    out
}

/// Hungarian MAE on shift-paired aliphatic (delta_H, 3J) tuples.
fn hungarian_j_pair_mae(pred: &[(f64, f64)], obs: &[(f64, f64)]) -> f64 {
    if pred.is_empty() || obs.is_empty() {
        return 0.0;
    }
    let nr = pred.len();
    let nc = obs.len();
    let mut cost = vec![vec![0.0f64; nc]; nr];
    for (i, &(sp, jp)) in pred.iter().enumerate() {
        for (j, &(so, jo)) in obs.iter().enumerate() {
            // Joint shift + J matching (0.35 ppm ~ 2.0 Hz scale)
            cost[i][j] = ((sp - so) / 0.35).hypot((jp - jo) / 2.0);
        }
    }
    let (assign, _) = if nr <= nc {
        match hungarian_min_cost_assignment(&cost) {
            Ok(v) => v,
            Err(_) => return 0.0,
        }
    } else {
        let mut t = vec![vec![0.0f64; nr]; nc];
        for (i, row) in cost.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                t[j][i] = v;
            }
        }
        let (a_t, _) = match hungarian_min_cost_assignment(&t) {
            Ok(v) => v,
            Err(_) => return 0.0,
        };
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for (j, &i) in a_t.iter().enumerate() {
            if i < nr {
                sum += t[j][i];
                cnt += 1;
            }
        }
        return if cnt > 0 { sum / cnt as f64 } else { 0.0 };
    };
    let mut sum = 0.0;
    let mut cnt = 0usize;
    for (i, &j) in assign.iter().enumerate() {
        if j < nc {
            sum += cost[i][j];
            cnt += 1;
        }
    }
    if cnt > 0 {
        sum / cnt as f64
    } else {
        0.0
    }
}

#[allow(clippy::type_complexity)]
fn predict_2d_plus_3d(
    bundle: &ConformerGnn3dBundle,
    smiles: &str,
    solvent: &str,
    n_conf: usize,
    alpha_c_override: Option<f64>,
    alpha_h_override: Option<f64>,
) -> Result<
    (
        AnalytMol,
        BTreeMap<usize, (f64, f64)>,
        BTreeMap<usize, (f64, f64)>,
        BTreeMap<usize, (f64, f64)>,
        BTreeMap<usize, (f64, f64)>,
        BTreeMap<usize, Vec<(f64, f64)>>,
        BTreeMap<usize, Vec<(f64, f64)>>,
        Vec<(f64, f64)>,
        f64,
    ),
    String,
> {
    let t0 = Instant::now();
    let mol = AnalytMol::from_smiles(smiles)?;
    let ens2d = embedded_gnn_ensemble().map_err(|e| e.to_string())?;
    let (c13_2d, h1_2d, _) = ens2d
        .predict_both_with_scaffold_hash(&mol, Some(solvent), false)
        .map_err(|e| e.to_string())?;

    let cfg = ConformerGenConfig {
        n_conformers: n_conf,
        max_attempts: n_conf * 4,
        seed: 42,
        ..Default::default()
    };
    let (mol_gen, gen_res) =
        generate_conformers_from_smiles(smiles, &cfg).map_err(|e| e.to_string())?;
    let res3d = predict_ensemble_3d_residuals(
        bundle,
        &mol_gen,
        Some(solvent),
        &gen_res.ensemble,
        &gen_res.heavy_to_3d,
        &gen_res.heavy_attached_h,
        298.15,
    )
    .map_err(|e| e.to_string())?;
    let energies: Vec<f64> = gen_res
        .ensemble
        .conformers
        .iter()
        .map(|c| c.energy_kcal_mol)
        .collect();
    let weights = compute_boltzmann_weights(&energies, 298.15).unwrap_or_default();

    let is_direct = bundle
        .metadata
        .prediction_mode
        .as_deref()
        .is_some_and(|m| m == "direct");
    let alpha_c =
        alpha_c_override.unwrap_or_else(|| bundle.metadata.blend_alpha_c13.unwrap_or(1.0) as f64);
    let alpha_h =
        alpha_h_override.unwrap_or_else(|| bundle.metadata.blend_alpha_h1.unwrap_or(1.0) as f64);

    let mut c_map_2d = BTreeMap::new();
    let mut c_map_3d_pure = BTreeMap::new();
    let mut c_map_3d = BTreeMap::new();
    for p in c13_2d {
        let hi = p.mol_atom_idx;
        let (dm, ds) = res3d.c13_delta[hi];
        c_map_2d.insert(hi, (p.mu_ppm, p.sd_ppm));
        if is_direct {
            c_map_3d_pure.insert(hi, (dm, ds));
            let mu = (1.0 - alpha_c) * p.mu_ppm + alpha_c * dm;
            let sd = ((1.0 - alpha_c) * p.sd_ppm).hypot(alpha_c * ds);
            c_map_3d.insert(hi, (mu, sd));
        } else {
            c_map_3d_pure.insert(hi, (p.mu_ppm + dm, p.sd_ppm.hypot(ds)));
            c_map_3d.insert(hi, (p.mu_ppm + dm, p.sd_ppm.hypot(ds)));
        }
    }
    let mut h_map_2d = BTreeMap::new();
    let mut h_map_3d = BTreeMap::new();
    let mut h_map_3d_pure = BTreeMap::new();
    for p in h1_2d {
        let hi = p.mol_atom_idx;
        h_map_2d.insert(hi, (p.mu_ppm, p.sd_ppm));
        let hs_pure: Vec<(f64, f64)> = res3d.h1_delta_by_heavy[hi]
            .iter()
            .map(|&(dm, ds)| {
                if is_direct {
                    (dm, ds)
                } else {
                    (p.mu_ppm + dm, p.sd_ppm.hypot(ds))
                }
            })
            .collect();
        let hs: Vec<(f64, f64)> = res3d.h1_delta_by_heavy[hi]
            .iter()
            .map(|&(dm, ds)| {
                if is_direct {
                    (
                        (1.0 - alpha_h) * p.mu_ppm + alpha_h * dm,
                        ((1.0 - alpha_h) * p.sd_ppm).hypot(alpha_h * ds),
                    )
                } else {
                    (p.mu_ppm + dm, p.sd_ppm.hypot(ds))
                }
            })
            .collect();
        h_map_3d_pure.insert(hi, hs_pure);
        h_map_3d.insert(hi, hs);
    }
    let j3_pred = predict_boltzmann_3j_hh(
        &gen_res.ensemble.conformers,
        &weights,
        &h_map_3d_pure,
        &gen_res.heavy_to_3d,
        &gen_res.heavy_attached_h,
    );
    Ok((
        mol,
        c_map_2d,
        c_map_3d_pure,
        c_map_3d,
        h_map_2d,
        h_map_3d_pure,
        h_map_3d,
        j3_pred,
        t0.elapsed().as_secs_f64() * 1000.0,
    ))
}

fn eval_holdout_c(
    bundle: &ConformerGnn3dBundle,
    path: &str,
    alpha_c_override: Option<f64>,
    alpha_h_override: Option<f64>,
    dump_atoms: bool,
) -> (Value, Value, Value, Value) {
    let lines: Vec<String> = BufReader::new(File::open(path).expect("open holdout"))
        .lines()
        .map_while(Result::ok)
        .filter(|l| !l.trim().is_empty())
        .collect();

    let mut per_mol = Vec::new();
    let mut skipped_details = Vec::new();
    let mut c_atoms_raw = Vec::new();
    let mut h_atoms_raw = Vec::new();
    let mut diast_raw = Vec::new();
    let mut c_abs_2d = Vec::new();
    let mut c_abs_3d_pure = Vec::new();
    let mut c_abs_3d = Vec::new();
    let mut c_abs_2d_nov = Vec::new();
    let mut c_abs_3d_nov = Vec::new();
    let mut c_abs_2d_st = Vec::new();
    let mut c_abs_3d_st = Vec::new();
    let mut c_cov68_3d = 0usize;
    let mut c_cov95_3d = 0usize;
    let mut h_abs_2d = Vec::new();
    let mut h_abs_3d_pure = Vec::new();
    let mut h_abs_3d = Vec::new();
    let mut h_abs_2d_nov = Vec::new();
    let mut h_abs_3d_nov = Vec::new();
    let mut h_abs_2d_st = Vec::new();
    let mut h_abs_3d_st = Vec::new();
    let mut h_cov68_3d = 0usize;
    let mut h_cov95_3d = 0usize;
    let mut diast_split_err_2d = Vec::new();
    let mut diast_split_err_3d_pure = Vec::new();
    let mut diast_split_err_3d = Vec::new();
    let mut latencies_ms = Vec::new();
    let mut skipped = 0usize;

    for line in &lines {
        let row: HoldoutRow = serde_json::from_str(line).expect("parse holdout row");
        let (mol, c2, c3p, c3, h2, h3p, h3, _, ms) = match predict_2d_plus_3d(
            bundle,
            &row.smiles,
            &row.solvent,
            4,
            alpha_c_override,
            alpha_h_override,
        ) {
            Ok(v) if v.0.atoms.len() == row.elements.len() => v,
            Ok(v) => {
                skipped += 1;
                skipped_details.push(json!({
                        "source_id": row.source_id,
                        "inchikey14": row.inchikey14,
                        "reason": format!("heavy_atom_count_mismatch: got {} expected {}", v.0.atoms.len(), row.elements.len()),
                    }));
                continue;
            }
            Err(e) => {
                skipped += 1;
                skipped_details.push(json!({
                    "source_id": row.source_id,
                    "inchikey14": row.inchikey14,
                    "reason": e,
                }));
                continue;
            }
        };
        if mol
            .atoms
            .iter()
            .zip(&row.elements)
            .any(|(a, e)| a.element != *e)
        {
            skipped += 1;
            skipped_details.push(json!({
                "source_id": row.source_id,
                "inchikey14": row.inchikey14,
                "reason": "element_order_mismatch",
            }));
            continue;
        }
        latencies_ms.push(ms);
        let novel = !row.in_r2_dev_seen_scaffold;

        let auto_opts = NmrPredictOptions::default();
        let auto_c =
            predict_nmr_with_options(&mol, NmrNucleus::C13, Some(&row.solvent), &auto_opts);
        let auto_h = predict_nmr_with_options(&mol, NmrNucleus::H1, Some(&row.solvent), &auto_opts);
        let _ = NmrPredictorMode::Ensemble;
        let mut auto_c_map = BTreeMap::new();
        for s in &auto_c.signals {
            for &ai in &s.atoms {
                auto_c_map.insert(ai, s.shift_ppm);
            }
        }
        let mut auto_h_map = BTreeMap::new();
        for s in &auto_h.signals {
            for &ai in &s.atoms {
                auto_h_map.insert(ai, s.shift_ppm);
            }
        }

        let mut mc2 = Vec::new();
        let mut mc3p = Vec::new();
        let mut mc3 = Vec::new();
        let mut mac2 = Vec::new();
        let mut mac3 = Vec::new();
        for (k, &y_exp) in &row.c13_by_heavy {
            if let Ok(hi) = k.parse::<usize>() {
                if let (Some(&(m2, s2)), Some(&(m3p, s3p)), Some(&(m3, s3))) =
                    (c2.get(&hi), c3p.get(&hi), c3.get(&hi))
                {
                    let e2 = (m2 - y_exp).abs();
                    let e3p = (m3p - y_exp).abs();
                    let e3 = (m3 - y_exp).abs();
                    mc2.push(e2);
                    mc3p.push(e3p);
                    mc3.push(e3);
                    c_abs_2d.push(e2);
                    c_abs_3d_pure.push(e3p);
                    c_abs_3d.push(e3);
                    if dump_atoms {
                        c_atoms_raw.push(json!([y_exp, m2, s2, m3p, s3p]));
                    }
                    if novel {
                        c_abs_2d_nov.push(e2);
                        c_abs_3d_nov.push(e3);
                    }
                    if row.has_stereo {
                        c_abs_2d_st.push(e2);
                        c_abs_3d_st.push(e3);
                    }
                    if s3 > 0.0 {
                        let z = e3 / s3;
                        if z <= 1.0 {
                            c_cov68_3d += 1;
                        }
                        if z <= 1.96 {
                            c_cov95_3d += 1;
                        }
                    }
                    if let Some(&am) = auto_c_map.get(&hi) {
                        mac2.push((am - y_exp).abs());
                        mac3.push((am + (m3 - m2) - y_exp).abs());
                    }
                }
            }
        }

        let mut mh2 = Vec::new();
        let mut mh3p = Vec::new();
        let mut mh3 = Vec::new();
        let mut mah2 = Vec::new();
        let mut mah3 = Vec::new();
        for (k, ys) in &row.h1_by_heavy {
            if ys.is_empty() {
                continue;
            }
            if let Ok(hi) = k.parse::<usize>() {
                if let (Some(&(m2, s2)), Some(hs3p), Some(hs3)) =
                    (h2.get(&hi), h3p.get(&hi), h3.get(&hi))
                {
                    let y_mean = mean(ys);
                    let m3p_mean = if hs3p.is_empty() {
                        m2
                    } else {
                        hs3p.iter().map(|x| x.0).sum::<f64>() / hs3p.len() as f64
                    };
                    let s3p_mean = if hs3p.is_empty() {
                        0.25
                    } else {
                        hs3p.iter().map(|x| x.1).sum::<f64>() / hs3p.len() as f64
                    };
                    let m3_mean = if hs3.is_empty() {
                        m2
                    } else {
                        hs3.iter().map(|x| x.0).sum::<f64>() / hs3.len() as f64
                    };
                    let s3_mean = if hs3.is_empty() {
                        0.25
                    } else {
                        hs3.iter().map(|x| x.1).sum::<f64>() / hs3.len() as f64
                    };
                    let e2 = (m2 - y_mean).abs();
                    let e3p = (m3p_mean - y_mean).abs();
                    let e3 = (m3_mean - y_mean).abs();
                    mh2.push(e2);
                    mh3p.push(e3p);
                    mh3.push(e3);
                    h_abs_2d.push(e2);
                    h_abs_3d_pure.push(e3p);
                    h_abs_3d.push(e3);
                    if dump_atoms {
                        h_atoms_raw.push(json!([y_mean, m2, s2, m3p_mean, s3p_mean]));
                    }
                    if novel {
                        h_abs_2d_nov.push(e2);
                        h_abs_3d_nov.push(e3);
                    }
                    if row.has_stereo {
                        h_abs_2d_st.push(e2);
                        h_abs_3d_st.push(e3);
                    }
                    if s3_mean > 0.0 {
                        let z = e3 / s3_mean;
                        if z <= 1.0 {
                            h_cov68_3d += 1;
                        }
                        if z <= 1.96 {
                            h_cov95_3d += 1;
                        }
                    }
                    if let Some(&am) = auto_h_map.get(&hi) {
                        mah2.push((am - y_mean).abs());
                        mah3.push((am + (m3_mean - m2) - y_mean).abs());
                    }
                    if mol.atoms[hi].element == "C"
                        && ys.len() == 2
                        && hs3.len() == 2
                        && (ys[1] - ys[0]).abs() >= 0.05
                    {
                        let true_split = (ys[1] - ys[0]).abs();
                        let pred_split_pure = (hs3p[1].0 - hs3p[0].0).abs();
                        let pred_split = (hs3[1].0 - hs3[0].0).abs();
                        diast_split_err_2d.push(true_split);
                        diast_split_err_3d_pure.push((pred_split_pure - true_split).abs());
                        diast_split_err_3d.push((pred_split - true_split).abs());
                        diast_raw.push(json!({
                            "inchikey14": row.inchikey14,
                            "heavy_idx": hi,
                            "true_split": true_split,
                            "pred_split_pure": pred_split_pure,
                            "pred_split_blend": pred_split,
                        }));
                    }
                }
            }
        }

        per_mol.push(json!({
            "source_id": row.source_id,
            "inchikey14": row.inchikey14,
            "novel_scaffold": novel,
            "has_stereo": row.has_stereo,
            "c13_n": mc3.len(),
            "c13_mae_2d": mean(&mc2),
            "c13_mae_3d_pure": mean(&mc3p),
            "c13_mae_3d": mean(&mc3),
            "auto_c13_mae_2d": mean(&mac2),
            "auto_c13_mae_3d": mean(&mac3),
            "h1_n": mh3.len(),
            "h1_mae_2d": mean(&mh2),
            "h1_mae_3d_pure": mean(&mh3p),
            "h1_mae_3d": mean(&mh3),
            "auto_h1_mae_2d": mean(&mah2),
            "auto_h1_mae_3d": mean(&mah3),
        }));
    }

    let c_n = c_abs_3d.len().max(1);
    let h_n = h_abs_3d.len().max(1);
    let summary = json!({
        "eval_mols": per_mol.len(),
        "skipped_mols": skipped,
        "total_input_mols": lines.len(),
        "c13_atoms": c_abs_3d.len(),
        "c13_gnn_2d_mae": mean(&c_abs_2d),
        "c13_gnn_3d_pure_mae": mean(&c_abs_3d_pure),
        "c13_gnn_2d_plus_3d_mae": mean(&c_abs_3d),
        "c13_novel_scaffold_2d_mae": mean(&c_abs_2d_nov),
        "c13_novel_scaffold_3d_mae": mean(&c_abs_3d_nov),
        "c13_stereo_2d_mae": mean(&c_abs_2d_st),
        "c13_stereo_3d_mae": mean(&c_abs_3d_st),
        "c13_cov68_3d": c_cov68_3d as f64 / c_n as f64,
        "c13_cov95_3d": c_cov95_3d as f64 / c_n as f64,
        "h1_atoms": h_abs_3d.len(),
        "h1_gnn_2d_mae": mean(&h_abs_2d),
        "h1_gnn_3d_pure_mae": mean(&h_abs_3d_pure),
        "h1_gnn_2d_plus_3d_mae": mean(&h_abs_3d),
        "h1_novel_scaffold_2d_mae": mean(&h_abs_2d_nov),
        "h1_novel_scaffold_3d_mae": mean(&h_abs_3d_nov),
        "h1_stereo_2d_mae": mean(&h_abs_2d_st),
        "h1_stereo_3d_mae": mean(&h_abs_3d_st),
        "h1_cov68_3d": h_cov68_3d as f64 / h_n as f64,
        "h1_cov95_3d": h_cov95_3d as f64 / h_n as f64,
        "diastereotopic_pairs": diast_split_err_3d.len(),
        "diastereotopic_split_mae_2d": mean(&diast_split_err_2d),
        "diastereotopic_split_mae_3d_pure": mean(&diast_split_err_3d_pure),
        "diastereotopic_split_mae_3d": mean(&diast_split_err_3d),
        "latency_median_ms": percentile(&mut latencies_ms, 0.5),
        "latency_p95_ms": percentile(&mut latencies_ms, 0.95),
    });
    let raw_atoms = json!({
        "c13": c_atoms_raw,
        "h1": h_atoms_raw,
        "diast_ch2": diast_raw,
    });
    (
        summary,
        Value::Array(per_mol),
        Value::Array(skipped_details),
        raw_atoms,
    )
}

fn eval_set_a(
    bundle: &ConformerGnn3dBundle,
    path: &str,
    alpha_c_override: Option<f64>,
    alpha_h_override: Option<f64>,
) -> (Value, Value) {
    let lines: Vec<String> = BufReader::new(File::open(path).expect("open set_a"))
        .lines()
        .map_while(Result::ok)
        .filter(|l| !l.trim().is_empty())
        .collect();
    let mut out = Vec::new();
    let mut failed = Vec::new();
    for line in &lines {
        let p: SetAPair = serde_json::from_str(line).expect("parse set_a pair");
        let (_, _, _, ca, _, _, ha, ja, _) = match predict_2d_plus_3d(
            bundle,
            &p.smiles_a,
            &p.solvent_a,
            4,
            alpha_c_override,
            alpha_h_override,
        ) {
            Ok(v) => v,
            Err(e) => {
                failed.push(json!({"pair_id": p.pair_id, "inchikey14": p.inchikey14, "side": "A", "reason": e}));
                continue;
            }
        };
        let (_, _, _, cb, _, _, hb, jb, _) = match predict_2d_plus_3d(
            bundle,
            &p.smiles_b,
            &p.solvent_b,
            4,
            alpha_c_override,
            alpha_h_override,
        ) {
            Ok(v) => v,
            Err(e) => {
                failed.push(json!({"pair_id": p.pair_id, "inchikey14": p.inchikey14, "side": "B", "reason": e}));
                continue;
            }
        };
        let pred_ca: Vec<f64> = ca.values().map(|v| v.0).collect();
        let pred_cb: Vec<f64> = cb.values().map(|v| v.0).collect();
        let pred_ha: Vec<f64> = ha
            .values()
            .map(|vs| vs.iter().map(|x| x.0).sum::<f64>() / vs.len().max(1) as f64)
            .collect();
        let pred_hb: Vec<f64> = hb
            .values()
            .map(|vs| vs.iter().map(|x| x.0).sum::<f64>() / vs.len().max(1) as f64)
            .collect();

        // Raw & mean-centered (DP4+-style referencing-offset-corrected) Hungarian costs
        let raw_true = hungarian_mae(&pred_ca, &p.peaks_13c_a, false) / 1.8
            + hungarian_mae(&pred_cb, &p.peaks_13c_b, false) / 1.8
            + hungarian_mae(&pred_ha, &p.peaks_1h_a, false) / 0.2
            + hungarian_mae(&pred_hb, &p.peaks_1h_b, false) / 0.2;
        let raw_swap = hungarian_mae(&pred_ca, &p.peaks_13c_b, false) / 1.8
            + hungarian_mae(&pred_cb, &p.peaks_13c_a, false) / 1.8
            + hungarian_mae(&pred_ha, &p.peaks_1h_b, false) / 0.2
            + hungarian_mae(&pred_hb, &p.peaks_1h_a, false) / 0.2;

        let mc_c_true = hungarian_mae(&pred_ca, &p.peaks_13c_a, true)
            + hungarian_mae(&pred_cb, &p.peaks_13c_b, true);
        let mc_c_swap = hungarian_mae(&pred_ca, &p.peaks_13c_b, true)
            + hungarian_mae(&pred_cb, &p.peaks_13c_a, true);
        let mc_h_true = hungarian_mae(&pred_ha, &p.peaks_1h_a, true)
            + hungarian_mae(&pred_hb, &p.peaks_1h_b, true);
        let mc_h_swap = hungarian_mae(&pred_ha, &p.peaks_1h_b, true)
            + hungarian_mae(&pred_hb, &p.peaks_1h_a, true);
        let mc_true = mc_c_true / 1.8 + mc_h_true / 0.2;
        let mc_swap = mc_c_swap / 1.8 + mc_h_swap / 0.2;

        let obs_ja: Vec<(f64, f64)> = p
            .peaks_1h_rich_a
            .iter()
            .filter(|pk| pk.shift_ppm < 5.5)
            .flat_map(|pk| {
                pk.j_hz
                    .iter()
                    .copied()
                    .filter(|&j| (1.0..=14.0).contains(&j))
                    .map(move |j| (pk.shift_ppm, j))
            })
            .collect();
        let obs_jb: Vec<(f64, f64)> = p
            .peaks_1h_rich_b
            .iter()
            .filter(|pk| pk.shift_ppm < 5.5)
            .flat_map(|pk| {
                pk.j_hz
                    .iter()
                    .copied()
                    .filter(|&j| (1.0..=14.0).contains(&j))
                    .map(move |j| (pk.shift_ppm, j))
            })
            .collect();
        let has_j = !ja.is_empty() && !jb.is_empty() && !obs_ja.is_empty() && !obs_jb.is_empty();
        let (j_true, j_swap) = if has_j {
            (
                hungarian_j_pair_mae(&ja, &obs_ja) + hungarian_j_pair_mae(&jb, &obs_jb),
                hungarian_j_pair_mae(&ja, &obs_jb) + hungarian_j_pair_mae(&jb, &obs_ja),
            )
        } else {
            (0.0, 0.0)
        };

        let win_val = |t: f64, s: f64| {
            if (t - s).abs() < 1e-9 {
                0.5
            } else if t < s {
                1.0
            } else {
                0.0
            }
        };

        out.push(json!({
            "pair_id": p.pair_id,
            "inchikey14": p.inchikey14,
            "stereo_kind": p.stereo_kind,
            "in_v0241_2d_train": p.in_v0241_2d_train,
            "same_solvent": p.same_solvent,
            "raw_true": raw_true,
            "raw_swap": raw_swap,
            "win_raw_combined": win_val(raw_true, raw_swap),
            "win_mc_c13": win_val(mc_c_true, mc_c_swap),
            "win_mc_h1": win_val(mc_h_true, mc_h_swap),
            "win_mc_combined": win_val(mc_true, mc_swap),
            "has_karplus_j": has_j,
            "win_j_only": if has_j { win_val(j_true, j_swap) } else { 0.5 },
            "win_mc_plus_j": win_val(mc_true + j_true / 2.0, mc_swap + j_swap / 2.0),
        }));
    }
    (Value::Array(out), Value::Array(failed))
}

fn eval_google20(
    bundle: &ConformerGnn3dBundle,
    path: &str,
    alpha_c_override: Option<f64>,
    alpha_h_override: Option<f64>,
) -> Value {
    let raw: Value =
        serde_json::from_str(&fs::read_to_string(path).expect("read g20")).expect("json");
    let targets = raw["targets"].as_array().expect("targets array");
    let mut t_reports = Vec::new();
    let mut decoy_2d_wins = 0usize;
    let mut decoy_3d_wins = 0usize;
    let mut decoy_total = 0usize;

    for t in targets {
        let tid = t["target_id"].as_str().unwrap_or("?");
        let solv = t["solvent"].as_str().unwrap_or("CDCl3");
        let gt_smi = t["ground_truth_level2_smiles"].as_str().unwrap_or("");
        let dec_smi = t["competitor_decoy_level2_smiles"].as_str().unwrap_or("");
        let obs_c13: Vec<f64> = t["experimental_13c_peaks_unique_ppm"]
            .as_array()
            .map(|a| a.iter().filter_map(Value::as_f64).collect())
            .unwrap_or_default();
        let obs_h1: Vec<f64> = t["experimental_1h_peaks_parsed"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.get("shift_ppm").and_then(Value::as_f64))
                    .collect()
            })
            .unwrap_or_default();
        let obs = ObservedSpectra {
            c13_ppm: (!obs_c13.is_empty()).then_some(obs_c13.clone()),
            h1_ppm: (!obs_h1.is_empty()).then_some(obs_h1.clone()),
            ..Default::default()
        };

        let (gt_c_2d_mae, gt_c_3d_mae, gt_h_2d_mae, gt_h_3d_mae) =
            if let Ok((_, c2, _, c3, h2, _, h3, _, _)) =
                predict_2d_plus_3d(bundle, gt_smi, solv, 4, alpha_c_override, alpha_h_override)
            {
                let c2v: Vec<f64> = c2.values().map(|v| v.0).collect();
                let c3v: Vec<f64> = c3.values().map(|v| v.0).collect();
                let h2v: Vec<f64> = h2.values().map(|v| v.0).collect();
                let h3v: Vec<f64> = h3
                    .values()
                    .map(|vs| vs.iter().map(|x| x.0).sum::<f64>() / vs.len().max(1) as f64)
                    .collect();
                (
                    hungarian_mae(&c2v, &obs_c13, false),
                    hungarian_mae(&c3v, &obs_c13, false),
                    hungarian_mae(&h2v, &obs_h1, false),
                    hungarian_mae(&h3v, &obs_h1, false),
                )
            } else {
                (0.0, 0.0, 0.0, 0.0)
            };

        let mut decoy_info = Value::Null;
        if !dec_smi.is_empty() && dec_smi != gt_smi {
            decoy_total += 1;
            let res_2d = run_elucidation_loop(
                &[gt_smi.to_string(), dec_smi.to_string()],
                &obs,
                None,
                &ForwardSimulationConfig {
                    solvent: Some(solv.to_string()),
                    ..Default::default()
                },
                &ScoringConfig::default(),
                &SuggestionConfig::default(),
                None,
            );
            let win_2d = res_2d
                .as_ref()
                .ok()
                .and_then(|r| r.ranked_candidates.first())
                .map(|c| c.smiles == gt_smi)
                .unwrap_or(false);
            if win_2d {
                decoy_2d_wins += 1;
            }
            let cost_3d = |smi: &str| -> f64 {
                let Ok((_, _, _, c3, _, _, h3, _, _)) =
                    predict_2d_plus_3d(bundle, smi, solv, 4, alpha_c_override, alpha_h_override)
                else {
                    return f64::INFINITY;
                };
                let c3v: Vec<f64> = c3.values().map(|v| v.0).collect();
                let h3v: Vec<f64> = h3
                    .values()
                    .map(|vs| vs.iter().map(|x| x.0).sum::<f64>() / vs.len().max(1) as f64)
                    .collect();
                hungarian_mae(&c3v, &obs_c13, false) / 1.8
                    + hungarian_mae(&h3v, &obs_h1, false) / 0.2
            };
            let gt_c = cost_3d(gt_smi);
            let dec_c = cost_3d(dec_smi);
            let win_3d = gt_c < dec_c;
            if win_3d {
                decoy_3d_wins += 1;
            }
            decoy_info = json!({
                "win_2d_elucidate": win_2d,
                "gt_cost_3d": gt_c,
                "decoy_cost_3d": dec_c,
                "win_3d_gnn": win_3d,
            });
        }
        t_reports.push(json!({
            "target_id": tid,
            "solvent": solv,
            "c13_hung_2d_mae": gt_c_2d_mae,
            "c13_hung_3d_mae": gt_c_3d_mae,
            "h1_hung_2d_mae": gt_h_2d_mae,
            "h1_hung_3d_mae": gt_h_3d_mae,
            "decoy": decoy_info,
        }));
    }
    json!({
        "n_targets": targets.len(),
        "decoy_total": decoy_total,
        "decoy_2d_elucidate_wins": decoy_2d_wins,
        "decoy_3d_gnn_wins": decoy_3d_wins,
        "targets": t_reports,
    })
}

fn main() {
    let args = parse_args().unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1);
    });
    let bytes = fs::read(&args.bundle).expect("read bundle");
    let mut bundle = decode_3d_gnn_bundle(&bytes, true).expect("decode FNMR3D01");
    if let Some(sc) = args.sigma_scale_c {
        bundle.metadata.sigma_scale_c13 = sc as f32;
    }
    if let Some(sh) = args.sigma_scale_h {
        bundle.metadata.sigma_scale_h1 = sh as f32;
    }
    eprintln!(
        "loaded FNMR3D01: {} bytes, K={}, L={}, H={}, mode={:?}, zero_3d={:?}, alpha=({:?}, {:?}), sigma_scale=({:.3}, {:.3})",
        bytes.len(),
        bundle.members.len(),
        bundle.n_layers,
        bundle.hidden_dim,
        bundle.metadata.prediction_mode,
        bundle.metadata.zero_3d_inputs,
        args.alpha_c.or_else(|| bundle.metadata.blend_alpha_c13.map(f64::from)),
        args.alpha_h.or_else(|| bundle.metadata.blend_alpha_h1.map(f64::from)),
        bundle.metadata.sigma_scale_c13,
        bundle.metadata.sigma_scale_h1
    );

    let mut report = serde_json::Map::new();
    report.insert("bundle_bytes".to_string(), json!(bytes.len()));
    report.insert(
        "architecture".to_string(),
        json!({
            "k_members": bundle.members.len(),
            "n_layers": bundle.n_layers,
            "hidden_dim": bundle.hidden_dim,
            "prediction_mode": bundle.metadata.prediction_mode,
            "zero_3d_inputs": bundle.metadata.zero_3d_inputs,
            "alpha_c": args.alpha_c.or_else(|| bundle.metadata.blend_alpha_c13.map(f64::from)),
            "alpha_h": args.alpha_h.or_else(|| bundle.metadata.blend_alpha_h1.map(f64::from)),
            "sigma_scale_c13": bundle.metadata.sigma_scale_c13,
            "sigma_scale_h1": bundle.metadata.sigma_scale_h1,
        }),
    );

    if let Some(ref hc) = args.holdout {
        eprintln!("evaluating Holdout: {hc}");
        let (summary, per_mol, skipped_details, raw_atoms) =
            eval_holdout_c(&bundle, hc, args.alpha_c, args.alpha_h, args.dump_atoms);
        report.insert("holdout_c_atom_summary".to_string(), summary);
        report.insert("holdout_c_per_mol".to_string(), per_mol);
        report.insert("holdout_skipped_details".to_string(), skipped_details);
        if args.dump_atoms {
            report.insert("holdout_raw_atoms".to_string(), raw_atoms);
        } else if let Some(d) = raw_atoms.get("diast_ch2") {
            report.insert("holdout_diast_ch2_raw".to_string(), d.clone());
        }
    }
    if let Some(ref sa) = args.set_a {
        eprintln!("evaluating Set A: {sa}");
        let (per_pair, failed_pairs) = eval_set_a(&bundle, sa, args.alpha_c, args.alpha_h);
        report.insert(
            "set_a_failed_count".to_string(),
            json!(failed_pairs.as_array().map(|a| a.len()).unwrap_or(0)),
        );
        report.insert("set_a_failed_pairs".to_string(), failed_pairs);
        report.insert("set_a_per_pair".to_string(), per_pair);
    }
    if let Some(ref g20) = args.google20 {
        eprintln!("evaluating Google 20 (sanity check only): {g20}");
        report.insert(
            "google20".to_string(),
            eval_google20(&bundle, g20, args.alpha_c, args.alpha_h),
        );
    }

    let val = Value::Object(report);
    let pretty = serde_json::to_string_pretty(&val).unwrap();
    if let Some(ref out) = args.out {
        fs::write(out, &pretty).expect("write report");
        eprintln!("wrote {out}");
    }
}
