//! Project backbone resonance assignments back onto every input 2D/3D peak, and export
//! assigned peak tables (TSV and per-experiment Sparky `.list` files).
//!
//! Provenance: Clean-room original implementation aligned with `docs/specs/01-data-io.md` and
//! `docs/specs/03-assignment.md`, using canonical triple-resonance correlation rules
//! (Kay, Ikura, Tschudin & Bax, *J. Magn. Reson.* 1990, 89, 496–514 for `HNCA`/`HNCO`;
//! Grzesiek & Bax, *J. Magn. Reson.* 1992, 99, 201–207 for `CBCA(CO)NH`;
//! Wittekind & Mueller, *J. Magn. Reson. B* 1993, 101, 201–205 for `HNCACB`;
//! Clubb, Thanabal & Wagner, *J. Biomol. NMR* 1992, 2, 203–210 for `HN(CA)HA`;
//! Grzesiek & Bax, *J. Biomol. NMR* 1993, 3, 185–204 for `HBHA(CO)NH`),
//! and public UCSF Sparky `.list` peak-list & axis ordering conventions matching
//! [`crate::spectrum::write_ucsf_2d_tiled`] / [`crate::spectrum::write_ucsf_3d_tiled`]
//! (Goddard & Kneller, *SPARKY 3 Manual*, UCSF: `w1 = 15N, w2 = 1H` for 2D `HSQC`;
//! `w1 = F1 (13C/1H_indirect), w2 = 15N, w3 = 1H` for 3D amide-detected experiments).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::nmrstar::Reference;
use crate::peaks::{experiment_rules, is_i_minus_1_only, Peak};
use crate::priors::three_to_one;
use crate::solver::AssignResult;
use crate::spinsystems::{
    normalize_hncacb_and_cbcaconh_polarity, DetectedPolarity, HncacbPolarity, SpinSystem,
    Tolerances,
};

/// An input 2D or 3D NMR cross-peak annotated with its projected backbone assignment.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AssignedPeak {
    pub experiment: String,
    pub h: f64,
    pub n: f64,
    pub c: Option<f64>,
    pub sign: i32,
    pub height: Option<f64>,
    pub volume: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub h2: Option<f64>,
    pub root_seq_id: Option<i32>,
    pub root_res: Option<String>,
    pub assign_h: Option<String>,
    pub assign_n: Option<String>,
    pub assign_f3: Option<String>,
    pub atom_f3: Option<String>,
    pub target_seq_id: Option<i32>,
    pub target_res: Option<String>,
    pub offset: Option<i32>,
    pub confidence: f64,
    pub status: String,
}

impl AssignedPeak {
    /// True when this peak belongs to a 2D experiment without an indirect `F3` dimension.
    #[inline]
    pub fn is_2d(&self) -> bool {
        let norm = normalize_exp_key(&self.experiment);
        matches!(
            norm.as_str(),
            "HSQC" | "C13HSQC" | "AROM_C13HSQC" | "HIS_LR_N15HMQC" | "TRP_IND_N15HSQC"
        ) || (self.c.is_none() && self.h2.is_none())
    }

    /// Format the Sparky `Assignment` string (`w1-w2` for 2D or `w1-w2-w3` for 3D) matching the
    /// UCSF Sparky axis convention (`w1 = 15N, w2 = 1H` for 2D HSQC; `w1 = F1, w2 = 15N, w3 = 1H`
    /// for 3D triple-resonance).
    pub fn sparky_assignment_label(&self) -> String {
        let root_group = match (self.root_seq_id, self.root_res.as_deref()) {
            (Some(sid), Some(res)) => Some((sid, format!("{}{}", three_to_one(res), sid))),
            _ => None,
        };

        if self.experiment.eq_ignore_ascii_case("HSQC") || self.is_2d() {
            return match root_group {
                Some((_, grp)) => format!("{grp}N-H"),
                None => "?-?".to_string(),
            };
        }

        let target_atom_part = match (
            self.target_seq_id,
            self.target_res.as_deref(),
            self.atom_f3.as_deref(),
        ) {
            (Some(tsid), Some(tres), Some(atom)) => {
                Some((tsid, tres, format!("{}{tsid}{atom}", three_to_one(tres))))
            }
            _ => None,
        };

        match (target_atom_part, root_group) {
            (Some((tsid, _, f1_full)), Some((rsid, rgrp))) => {
                if tsid == rsid {
                    format!("{f1_full}-N-H")
                } else {
                    format!("{f1_full}-{rgrp}N-H")
                }
            }
            (None, Some((_, rgrp))) => format!("?-{rgrp}N-H"),
            (Some((_, _, f1_full)), None) => format!("{f1_full}-?-?"),
            (None, None) => "?-?-?".to_string(),
        }
    }
}

#[inline]
fn normalize_exp_key(exp: &str) -> String {
    exp.trim().to_ascii_uppercase().replace(['(', ')', '-'], "")
}

fn effective_experiment_rules(exp: &str) -> Option<&'static [(&'static str, i32, i32)]> {
    if let Some(rules) = experiment_rules(exp) {
        return Some(rules);
    }
    let norm = normalize_exp_key(exp);
    if let Some(rules) = experiment_rules(&norm) {
        return Some(rules);
    }
    match norm.as_str() {
        "HNCAHA" => Some(&[("HA", 0, 1), ("HA", -1, 1)]),
        "HBHACONH" => Some(&[("HA", -1, 1), ("HB", -1, 1)]),
        "HNCOCACB" => Some(&[("CA", -1, 1), ("CB", -1, 1)]),
        _ => None,
    }
}

#[inline]
fn effective_is_i_minus_1_only(exp: &str) -> bool {
    let norm = normalize_exp_key(exp);
    is_i_minus_1_only(exp)
        || is_i_minus_1_only(&norm)
        || matches!(norm.as_str(), "HBHACONH" | "HNCOCACB")
}

#[inline]
fn indirect_tol(tol: &Tolerances, atom: &str) -> f64 {
    if atom.starts_with('H') {
        (tol.h * 2.0).clamp(0.04, 0.08)
    } else {
        tol.carbon_tol(atom)
    }
}

#[inline]
fn sequential_prev_idx(k: usize, seq_ids: &[i32]) -> Option<usize> {
    if k == 0 {
        return None;
    }
    let cur = *seq_ids.get(k)?;
    let prev = *seq_ids.get(k - 1)?;
    (cur == prev + 1).then_some(k - 1)
}

#[inline]
fn sequential_next_idx(k: usize, seq_ids: &[i32]) -> Option<usize> {
    let cur = *seq_ids.get(k)?;
    let next = *seq_ids.get(k + 1)?;
    (next == cur + 1).then_some(k + 1)
}

fn collect_ref_shifts(pred_shifts: Option<&Reference>, k: usize, atom: &str) -> Vec<f64> {
    let Some(ref_data) = pred_shifts else {
        return Vec::new();
    };
    let mut vals = Vec::new();
    if let Some(&v) = ref_data.shifts.get(&(k, atom.to_string())) {
        if v.is_finite() {
            vals.push(v);
        }
    }
    if vals.is_empty() && (atom == "HA" || atom == "HB") {
        let mut pair = Vec::new();
        for suffix in ["2", "3", "1"] {
            let sub = format!("{atom}{suffix}");
            if let Some(&v) = ref_data.shifts.get(&(k, sub)) {
                if v.is_finite() {
                    pair.push(v);
                }
            }
        }
        if !pair.is_empty() {
            let mean = pair.iter().sum::<f64>() / (pair.len() as f64);
            vals.extend(pair);
            if vals.len() >= 2 {
                vals.push(mean);
            }
        }
    }
    vals
}

fn best_cand_match(
    cands: Option<&Vec<(f64, usize)>>,
    f3: f64,
    tol: f64,
) -> Option<(f64, usize, usize)> {
    let list = cands?;
    let mut best: Option<(f64, usize, usize)> = None;
    for (idx, &(ppm, sup)) in list.iter().enumerate() {
        let d = (f3 - ppm).abs();
        if d <= tol && best.is_none_or(|(bd, _, _)| d < bd) {
            best = Some((d, idx, sup));
        }
    }
    best
}

fn best_val_match(vals: &[f64], f3: f64, tol: f64) -> Option<f64> {
    let mut best: Option<f64> = None;
    for &v in vals {
        let d = (f3 - v).abs();
        if d <= tol && best.is_none_or(|bd| d < bd) {
            best = Some(d);
        }
    }
    best
}

fn make_unassigned_peak(p: &Peak) -> AssignedPeak {
    AssignedPeak {
        experiment: p.exp.clone(),
        h: p.h,
        n: p.n,
        c: p.c,
        sign: p.sign,
        height: p.height,
        volume: p.volume,
        h2: p.h2,
        root_seq_id: None,
        root_res: None,
        assign_h: None,
        assign_n: None,
        assign_f3: None,
        atom_f3: None,
        target_seq_id: None,
        target_res: None,
        offset: None,
        confidence: 0.0,
        status: "unassigned".to_string(),
    }
}

#[derive(Clone, Debug)]
struct Match3DCandidate {
    res_idx: usize,
    atom: &'static str,
    offset: i32,
    target_k: Option<usize>,
    score: f64,
    norm_dist_sq: f64,
    confidence: f64,
}

/// Project a backbone resonance assignment onto every input `Peak`.
///
/// Respects `seq_ids` numbering gaps (`seq_ids[k] != seq_ids[k - 1] + 1`): sequential `(i - 1)`
/// neighbor consistency and `(i - 1)` target residue labels are never linked across a gap.
/// Unmatched peaks and peaks attached to unassigned spin systems remain explicitly unassigned
/// (`status = "unassigned"`).
#[allow(clippy::too_many_arguments)]
pub fn assign_peaks_from_solution(
    peaks: &[Peak],
    systems: &[SpinSystem],
    position: &[Option<usize>],
    confidence: &[f64],
    sequence: &[String],
    seq_ids: &[i32],
    pred_shifts: Option<&Reference>,
    tol: &Tolerances,
) -> Vec<AssignedPeak> {
    if peaks.is_empty() {
        return Vec::new();
    }

    let eff_seq_ids: Vec<i32> = if seq_ids.len() == sequence.len() {
        seq_ids.to_vec()
    } else {
        (0..sequence.len())
            .map(|k| seq_ids.get(k).copied().unwrap_or((k + 1) as i32))
            .collect()
    };

    let (pol_peaks, polarity) = normalize_hncacb_and_cbcaconh_polarity(peaks, HncacbPolarity::Auto);
    let cbcaconh_opposite_signs = polarity
        .cbcaconh
        .as_ref()
        .is_some_and(|r| r.detected != DetectedPolarity::SingleSign);

    let mut assigned_pos: Vec<Option<usize>> = vec![None; systems.len()];
    let mut conf_vec: Vec<f64> = vec![0.0; systems.len()];
    let mut residue_to_ss: BTreeMap<usize, usize> = BTreeMap::new();
    for s in 0..systems.len() {
        let c = confidence.get(s).copied().unwrap_or(0.0);
        conf_vec[s] = c;
        if let Some(k) = position.get(s).copied().flatten() {
            if k < sequence.len() {
                assigned_pos[s] = Some(k);
                let replace = residue_to_ss
                    .get(&k)
                    .is_none_or(|&prev_s| c > conf_vec[prev_s]);
                if replace {
                    residue_to_ss.insert(k, s);
                }
            }
        }
    }

    // 1-to-1 HSQC peak -> SpinSystem greedy nearest match within tolerance ellipse.
    let mut hsqc_pairs: Vec<(f64, usize, usize)> = Vec::new();
    for (pi, p) in peaks.iter().enumerate() {
        if !normalize_exp_key(&p.exp).eq("HSQC") {
            continue;
        }
        for (si, ss) in systems.iter().enumerate() {
            let d = ((p.h - ss.h) / tol.h).hypot((p.n - ss.n) / tol.n);
            if d <= 1.0 {
                hsqc_pairs.push((d, pi, si));
            }
        }
    }
    hsqc_pairs.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    let mut hsqc_to_ss: BTreeMap<usize, usize> = BTreeMap::new();
    let mut used_ss_for_hsqc = vec![false; systems.len()];
    for (_, pi, si) in hsqc_pairs {
        if !hsqc_to_ss.contains_key(&pi) && !used_ss_for_hsqc[si] {
            hsqc_to_ss.insert(pi, si);
            used_ss_for_hsqc[si] = true;
        }
    }

    let mut out = Vec::with_capacity(peaks.len());
    for (pi, p) in peaks.iter().enumerate() {
        let norm_exp = normalize_exp_key(&p.exp);
        if norm_exp == "HSQC" {
            let mut ap = make_unassigned_peak(p);
            if let Some(&si) = hsqc_to_ss.get(&pi) {
                if let Some(k) = assigned_pos[si] {
                    let sid = eff_seq_ids[k];
                    let res = sequence[k].clone();
                    let one = three_to_one(&res);
                    ap.root_seq_id = Some(sid);
                    ap.root_res = Some(res);
                    ap.assign_h = Some(format!("{one}{sid}H"));
                    ap.assign_n = Some(format!("{one}{sid}N"));
                    ap.confidence = conf_vec[si];
                    ap.status = "assigned".to_string();
                }
            }
            out.push(ap);
            continue;
        }

        // Only backbone triple-resonance experiments defined by `experiment_rules` participate in
        // backbone F3 projection; non-backbone experiments remain unassigned.
        let rules = effective_experiment_rules(&p.exp);
        if rules.is_none() {
            out.push(make_unassigned_peak(p));
            continue;
        }

        let mut cand_roots: Vec<(f64, usize)> = systems
            .iter()
            .enumerate()
            .filter_map(|(si, ss)| {
                let d = ((p.h - ss.h) / tol.h).hypot((p.n - ss.n) / tol.n);
                (d <= 1.0).then_some((d, si))
            })
            .collect();
        cand_roots.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        if cand_roots.is_empty() {
            out.push(make_unassigned_peak(p));
            continue;
        }

        let pol_sign = pol_peaks[pi].sign;
        let f3_opt = p.c.or(p.h2);

        let mut best_match: Option<Match3DCandidate> = None;
        if let (Some(rules), Some(f3)) = (rules, f3_opt) {
            let im1_only = effective_is_i_minus_1_only(&p.exp);
            for &(hn_dist, si) in &cand_roots {
                let Some(k) = assigned_pos[si] else {
                    continue;
                };
                for &(atom, offset, rule_sign) in rules {
                    if im1_only && offset != -1 {
                        continue;
                    }
                    if norm_exp == "HNCACB" && ((pol_sign >= 0) != (rule_sign > 0)) {
                        continue;
                    }
                    if (norm_exp == "CBCACONH" || norm_exp == "HNCOCACB")
                        && cbcaconh_opposite_signs
                        && ((pol_sign >= 0) != (rule_sign > 0))
                    {
                        continue;
                    }

                    let target_k = if offset == 0 {
                        Some(k)
                    } else {
                        sequential_prev_idx(k, &eff_seq_ids)
                    };
                    if let Some(tk) = target_k {
                        if sequence[tk].eq_ignore_ascii_case("GLY") && atom == "CB" {
                            continue;
                        }
                    }

                    let f3_tol = indirect_tol(tol, atom);
                    let own_match = best_cand_match(
                        systems[si].cands.get(&(atom.to_string(), offset)),
                        f3,
                        f3_tol,
                    );

                    let ref_vals = target_k
                        .map(|tk| collect_ref_shifts(pred_shifts, tk, atom))
                        .unwrap_or_default();
                    let ref_match = best_val_match(&ref_vals, f3, f3_tol);
                    let ref_contra = !ref_vals.is_empty() && ref_match.is_none();

                    let nbr_cands = if offset == 0 {
                        sequential_next_idx(k, &eff_seq_ids)
                            .and_then(|nk| residue_to_ss.get(&nk).copied())
                            .and_then(|ns| systems[ns].cands.get(&(atom.to_string(), -1)))
                    } else {
                        sequential_prev_idx(k, &eff_seq_ids)
                            .and_then(|pk| residue_to_ss.get(&pk).copied())
                            .and_then(|ps| systems[ps].cands.get(&(atom.to_string(), 0)))
                    };
                    let nbr_match = best_cand_match(nbr_cands, f3, f3_tol);
                    let nbr_contra = nbr_cands.is_some_and(|v| v.iter().any(|&(_, sup)| sup > 0))
                        && nbr_match.is_none();

                    if own_match.is_none() && ref_match.is_none() && nbr_match.is_none() {
                        continue;
                    }

                    let best_f3_diff = [
                        ref_match,
                        nbr_match.map(|(d, _, _)| d),
                        own_match.map(|(d, _, _)| d),
                    ]
                    .into_iter()
                    .flatten()
                    .fold(f64::INFINITY, f64::min);
                    let d_f3 = best_f3_diff / f3_tol.max(1e-6);

                    let mut tier = 0.0_f64;
                    if ref_match.is_some() {
                        tier += 4.0;
                    }
                    if nbr_match.is_some() {
                        tier += 3.0;
                    }
                    match own_match {
                        Some((_, idx, sup)) if sup > 0 => {
                            tier += 2.0;
                            if idx == 0 {
                                tier += 0.5;
                            }
                        }
                        Some(_) => tier += 0.5,
                        None => {}
                    }
                    if ref_contra {
                        tier -= 3.0;
                    }
                    if nbr_contra {
                        tier -= 1.5;
                    }
                    if offset == 0 {
                        tier += 0.02;
                    }

                    let norm_dist_sq = hn_dist * hn_dist + d_f3 * d_f3;
                    let score = tier - 0.20 * norm_dist_sq;
                    let cand = Match3DCandidate {
                        res_idx: k,
                        atom,
                        offset,
                        target_k,
                        score,
                        norm_dist_sq,
                        confidence: conf_vec[si],
                    };
                    let replace = best_match.as_ref().is_none_or(|cur| {
                        cand.score > cur.score + 1e-12
                            || ((cand.score - cur.score).abs() <= 1e-12
                                && (cand.norm_dist_sq < cur.norm_dist_sq - 1e-12
                                    || ((cand.norm_dist_sq - cur.norm_dist_sq).abs() <= 1e-12
                                        && cand.confidence > cur.confidence)))
                    });
                    if replace {
                        best_match = Some(cand);
                    }
                }
            }
        }

        let mut ap = make_unassigned_peak(p);
        if let Some(m) = best_match {
            let r_sid = eff_seq_ids[m.res_idx];
            let r_res = sequence[m.res_idx].clone();
            let r_one = three_to_one(&r_res);
            ap.root_seq_id = Some(r_sid);
            ap.root_res = Some(r_res);
            ap.assign_h = Some(format!("{r_one}{r_sid}H"));
            ap.assign_n = Some(format!("{r_one}{r_sid}N"));
            ap.atom_f3 = Some(m.atom.to_string());
            ap.offset = Some(m.offset);
            ap.confidence = m.confidence;
            if let Some(tk) = m.target_k {
                let t_sid = eff_seq_ids[tk];
                let t_res = sequence[tk].clone();
                let t_one = three_to_one(&t_res);
                ap.target_seq_id = Some(t_sid);
                ap.target_res = Some(t_res);
                ap.assign_f3 = Some(format!("{t_one}{t_sid}{}", m.atom));
                ap.status = "assigned".to_string();
            } else {
                // E.g. i-1 peak across a seq_ids gap or at k == 0 where predecessor is absent.
                ap.status = "partial".to_string();
            }
        } else {
            // No F3 match: tie to closest (H, N) root only if that root itself is assigned.
            let (_, closest_si) = cand_roots[0];
            if let Some(k) = assigned_pos[closest_si] {
                let r_sid = eff_seq_ids[k];
                let r_res = sequence[k].clone();
                let r_one = three_to_one(&r_res);
                ap.root_seq_id = Some(r_sid);
                ap.root_res = Some(r_res);
                ap.assign_h = Some(format!("{r_one}{r_sid}H"));
                ap.assign_n = Some(format!("{r_one}{r_sid}N"));
                ap.confidence = conf_vec[closest_si];
                ap.status = "partial".to_string();
            }
        }
        out.push(ap);
    }

    out
}

/// Convenience wrapper converting an [`AssignResult`] (`-1` = unassigned) into [`assign_peaks_from_solution`].
pub fn assign_peaks_from_result(
    peaks: &[Peak],
    systems: &[SpinSystem],
    result: &AssignResult,
    sequence: &[String],
    seq_ids: &[i32],
    pred_shifts: Option<&Reference>,
    tol: &Tolerances,
) -> Vec<AssignedPeak> {
    let pos: Vec<Option<usize>> = result
        .position
        .iter()
        .map(|&k| (k >= 0).then_some(k as usize))
        .collect();
    assign_peaks_from_solution(
        peaks,
        systems,
        &pos,
        &result.confidence,
        sequence,
        seq_ids,
        pred_shifts,
        tol,
    )
}

/// Project an assigned [`Reference`] chemical-shift table onto input `peaks` without needing
/// pre-built [`SpinSystem`]s (respecting `seq_ids` numbering gaps).
pub fn assign_peaks_from_reference(
    peaks: &[Peak],
    ref_data: &Reference,
    confidence: Option<&BTreeMap<usize, f64>>,
    tol: &Tolerances,
) -> Vec<AssignedPeak> {
    if peaks.is_empty() || ref_data.shifts.is_empty() || ref_data.sequence.is_empty() {
        return peaks.iter().map(make_unassigned_peak).collect();
    }

    let eff_seq_ids: Vec<i32> = if ref_data.seq_ids.len() == ref_data.sequence.len() {
        ref_data.seq_ids.clone()
    } else {
        (0..ref_data.sequence.len())
            .map(|k| ref_data.seq_ids.get(k).copied().unwrap_or((k + 1) as i32))
            .collect()
    };

    let mut systems = Vec::new();
    let mut position = Vec::new();
    let mut conf_vec = Vec::new();

    for k in 0..ref_data.sequence.len() {
        let (Some(&h), Some(&n)) = (
            ref_data.shifts.get(&(k, "H".to_string())),
            ref_data.shifts.get(&(k, "N".to_string())),
        ) else {
            continue;
        };
        if !h.is_finite() || !n.is_finite() {
            continue;
        }
        let mut ss = SpinSystem::new(h, n);
        for atom in ["CA", "CB", "C", "HA", "HB"] {
            for v in collect_ref_shifts(Some(ref_data), k, atom) {
                ss.cands
                    .entry((atom.to_string(), 0))
                    .or_default()
                    .push((v, 1));
            }
            if let Some(pk) = sequential_prev_idx(k, &eff_seq_ids) {
                for v in collect_ref_shifts(Some(ref_data), pk, atom) {
                    ss.cands
                        .entry((atom.to_string(), -1))
                        .or_default()
                        .push((v, 1));
                }
            }
        }
        systems.push(ss);
        position.push(Some(k));
        conf_vec.push(confidence.and_then(|m| m.get(&k).copied()).unwrap_or(1.0));
    }

    assign_peaks_from_solution(
        peaks,
        &systems,
        &position,
        &conf_vec,
        &ref_data.sequence,
        &eff_seq_ids,
        Some(ref_data),
        tol,
    )
}

/// Format assigned peaks as a tab-separated table with the canonical 18 columns:
/// `experiment, H, N, C, sign, height, volume, root_seq_id, root_res, assign_H, assign_N,
///  assign_F3, atom_F3, target_seq_id, target_res, offset, confidence, status`.
pub fn format_assigned_peaks_tsv(assigned: &[AssignedPeak]) -> String {
    let mut out = String::from(
        "experiment\tH\tN\tC\tsign\theight\tvolume\troot_seq_id\troot_res\tassign_H\tassign_N\tassign_F3\tatom_F3\ttarget_seq_id\ttarget_res\toffset\tconfidence\tstatus\n",
    );
    for p in assigned {
        let is_proton_f3 = p.atom_f3.as_deref().is_some_and(|a| a.starts_with('H'))
            || matches!(
                normalize_exp_key(&p.experiment).as_str(),
                "HNCAHA" | "HBHACONH"
            );
        let f3_val = if is_proton_f3 { p.c.or(p.h2) } else { p.c };
        let c_str = match f3_val {
            Some(v) if is_proton_f3 => format!("{v:.4}"),
            Some(v) => format!("{v:.3}"),
            None => String::new(),
        };
        let h_str = p.height.map(|v| format!("{v:.2}")).unwrap_or_default();
        let v_str = p.volume.map(|v| format!("{v:.2}")).unwrap_or_default();
        let r_sid = p
            .root_seq_id
            .map(|v| v.to_string())
            .unwrap_or_else(|| "?".to_string());
        let r_res = p.root_res.as_deref().unwrap_or("?");
        let a_h = p.assign_h.as_deref().unwrap_or("?");
        let a_n = p.assign_n.as_deref().unwrap_or("?");
        let a_f3 = p.assign_f3.as_deref().unwrap_or("?");
        let at_f3 = p.atom_f3.as_deref().unwrap_or("?");
        let t_sid = p
            .target_seq_id
            .map(|v| v.to_string())
            .unwrap_or_else(|| "?".to_string());
        let t_res = p.target_res.as_deref().unwrap_or("?");
        let off_str = p
            .offset
            .map(|v| v.to_string())
            .unwrap_or_else(|| "?".to_string());

        out.push_str(&format!(
            "{}\t{:.4}\t{:.3}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{}\n",
            p.experiment,
            p.h,
            p.n,
            c_str,
            p.sign,
            h_str,
            v_str,
            r_sid,
            r_res,
            a_h,
            a_n,
            a_f3,
            at_f3,
            t_sid,
            t_res,
            off_str,
            p.confidence,
            p.status,
        ));
    }
    out
}

/// Write assigned peaks to a TSV file on disk.
pub fn write_assigned_peaks_tsv(
    path: impl AsRef<Path>,
    assigned: &[AssignedPeak],
) -> Result<(), String> {
    let p = path.as_ref();
    if let Some(parent) = p.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create directory {}: {e}", parent.display()))?;
        }
    }
    let text = format_assigned_peaks_tsv(assigned);
    fs::write(p, text).map_err(|e| format!("failed to write assigned peaks {}: {e}", p.display()))
}

fn sanitize_exp_filename(exp: &str) -> String {
    let clean: String = exp
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if clean.is_empty() {
        "SPECTRUM".to_string()
    } else {
        clean
    }
}

fn sparky_data_height(p: &AssignedPeak) -> f64 {
    let sign_f = if p.sign < 0 { -1.0 } else { 1.0 };
    p.height
        .or(p.volume)
        .filter(|v| v.is_finite())
        .map(|v| v.abs() * sign_f)
        .unwrap_or(sign_f)
}

/// Render one standard Sparky `.list` file per experiment (`<EXP>_assigned.list`), aligning
/// axes with [`crate::spectrum::write_ucsf_2d_tiled`] (`w1 = 15N, w2 = 1H`) and
/// [`crate::spectrum::write_ucsf_3d_tiled`] (`w1 = F1 [13C/1H_indir], w2 = 15N, w3 = 1H`).
pub fn format_assigned_peaks_sparky(assigned: &[AssignedPeak]) -> BTreeMap<String, String> {
    let mut grouped: BTreeMap<String, Vec<&AssignedPeak>> = BTreeMap::new();
    for p in assigned {
        grouped.entry(p.experiment.clone()).or_default().push(p);
    }

    let mut files = BTreeMap::new();
    for (exp, plist) in grouped {
        let norm_exp = normalize_exp_key(&exp);
        let is_2d = norm_exp == "HSQC"
            || norm_exp == "C13HSQC"
            || plist.iter().all(|p| p.c.is_none() && p.h2.is_none());
        let is_13c_3d = matches!(norm_exp.as_str(), "NOESY13C" | "HCCHTOCSY");
        let is_proton_w1 = matches!(
            norm_exp.as_str(),
            "HNCAHA" | "HBHACONH" | "NOESY15N" | "NOESY13C" | "HCCHTOCSY" | "HCCCONH"
        );
        let mut out = String::new();
        if is_2d {
            out.push_str("      Assignment         w1         w2   DataHeight\n\n");
            for p in plist {
                let w1 = if norm_exp == "C13HSQC" {
                    p.c.unwrap_or(0.0)
                } else {
                    p.n
                };
                let w2 = p.h;
                let dh = sparky_data_height(p);
                out.push_str(&format!(
                    "  {:>14} {:10.3} {:10.4} {:>12.2}\n",
                    p.sparky_assignment_label(),
                    w1,
                    w2,
                    dh
                ));
            }
        } else {
            out.push_str("      Assignment         w1         w2         w3   DataHeight\n\n");
            for p in plist {
                let (w1, w2) = if is_13c_3d {
                    (p.h2.or(p.c).unwrap_or(0.0), p.c.unwrap_or(p.n))
                } else if matches!(norm_exp.as_str(), "NOESY15N" | "HCCCONH") {
                    (p.h2.or(p.c).unwrap_or(0.0), p.n)
                } else {
                    (p.c.or(p.h2).unwrap_or(0.0), p.n)
                };
                let w3 = p.h;
                let dh = sparky_data_height(p);
                let w1_str = if is_proton_w1 {
                    format!("{w1:10.4}")
                } else {
                    format!("{w1:10.3}")
                };
                out.push_str(&format!(
                    "  {:>18} {} {:10.3} {:10.4} {:>12.2}\n",
                    p.sparky_assignment_label(),
                    w1_str,
                    w2,
                    w3,
                    dh
                ));
            }
        }
        let fname = format!("{}_assigned.list", sanitize_exp_filename(&exp));
        files.insert(fname, out);
    }
    files
}

/// Write one `<EXP>_assigned.list` Sparky peak list file per experiment into `dir`.
pub fn write_assigned_peaks_sparky_dir(
    dir: impl AsRef<Path>,
    assigned: &[AssignedPeak],
) -> Result<Vec<PathBuf>, String> {
    let dir_p = dir.as_ref();
    fs::create_dir_all(dir_p)
        .map_err(|e| format!("failed to create Sparky peaks dir {}: {e}", dir_p.display()))?;
    let files = format_assigned_peaks_sparky(assigned);
    let mut written = Vec::with_capacity(files.len());
    for (fname, content) in files {
        let out_path = dir_p.join(&fname);
        fs::write(&out_path, content).map_err(|e| {
            format!(
                "failed to write Sparky peak list {}: {e}",
                out_path.display()
            )
        })?;
        written.push(out_path);
    }
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nef::{read_nef_str, write_nef_str, NefDocument};
    use crate::spinsystems::build_spin_systems;

    fn mk_peak(exp: &str, h: f64, n: f64, c: Option<f64>, sign: i32, height: Option<f64>) -> Peak {
        Peak {
            exp: exp.to_string(),
            h,
            n,
            c,
            sign,
            height,
            volume: height.map(|v| v * 10.0),
            h2: None,
        }
    }

    fn toy_reference() -> (Vec<String>, Vec<i32>, Reference) {
        let sequence = vec![
            "ALA".to_string(),
            "GLY".to_string(),
            "LYS".to_string(),
            "SER".to_string(),
        ];
        let seq_ids = vec![10, 11, 12, 13];
        let mut shifts = BTreeMap::new();
        // 10 ALA
        shifts.insert((0, "H".to_string()), 8.05);
        shifts.insert((0, "N".to_string()), 121.0);
        shifts.insert((0, "CA".to_string()), 52.4);
        shifts.insert((0, "CB".to_string()), 19.1);
        shifts.insert((0, "C".to_string()), 177.2);
        shifts.insert((0, "HA".to_string()), 4.25);
        // 11 GLY (no CB)
        shifts.insert((1, "H".to_string()), 8.32);
        shifts.insert((1, "N".to_string()), 108.6);
        shifts.insert((1, "CA".to_string()), 45.1);
        shifts.insert((1, "C".to_string()), 174.0);
        shifts.insert((1, "HA".to_string()), 3.98);
        // 12 LYS
        shifts.insert((2, "H".to_string()), 7.88);
        shifts.insert((2, "N".to_string()), 119.4);
        shifts.insert((2, "CA".to_string()), 56.2);
        shifts.insert((2, "CB".to_string()), 33.0);
        shifts.insert((2, "C".to_string()), 176.4);
        shifts.insert((2, "HA".to_string()), 4.35);
        // 13 SER
        shifts.insert((3, "H".to_string()), 8.44);
        shifts.insert((3, "N".to_string()), 116.8);
        shifts.insert((3, "CA".to_string()), 58.0);
        shifts.insert((3, "CB".to_string()), 63.7);
        shifts.insert((3, "C".to_string()), 174.9);
        shifts.insert((3, "HA".to_string()), 4.50);
        let ref_data = Reference {
            sequence: sequence.clone(),
            seq_ids: seq_ids.clone(),
            shifts,
            ambiguity_codes: BTreeMap::new(),
        };
        (sequence, seq_ids, ref_data)
    }

    #[test]
    fn test_assign_peaks_2d_and_3d_experiments_tsv() {
        let (sequence, seq_ids, ref_data) = toy_reference();
        let peaks = vec![
            // 2D HSQC roots
            mk_peak("HSQC", 8.05, 121.0, None, 1, Some(1.0e6)),
            mk_peak("HSQC", 8.32, 108.6, None, 1, Some(9.5e5)),
            mk_peak("HSQC", 7.88, 119.4, None, 1, Some(1.2e6)),
            mk_peak("HSQC", 8.44, 116.8, None, 1, Some(1.1e6)),
            // HNCA on K12: intra CA(12)=56.2 and i-1 CA(11)=45.1
            mk_peak("HNCA", 7.88, 119.4, Some(56.2), 1, Some(5.0e5)),
            mk_peak("HNCA", 7.88, 119.4, Some(45.1), 1, Some(3.0e5)),
            // HNCOCA on K12: i-1 only CA(11)=45.1
            mk_peak("HNCOCA", 7.88, 119.4, Some(45.1), 1, Some(4.0e5)),
            // HNCACB on K12: CA(12) +, CB(12) -, CA(11) +, CB(13 SER root): CB(12) -
            mk_peak("HNCACB", 7.88, 119.4, Some(56.2), 1, Some(4.2e5)),
            mk_peak("HNCACB", 7.88, 119.4, Some(33.0), -1, Some(-3.8e5)),
            mk_peak("HNCACB", 7.88, 119.4, Some(45.1), 1, Some(2.6e5)),
            // CBCACONH on S13: CA(12)=56.2 (+), CB(12)=33.0 (-)
            mk_peak("CBCACONH", 8.44, 116.8, Some(56.2), 1, Some(3.5e5)),
            mk_peak("CBCACONH", 8.44, 116.8, Some(33.0), -1, Some(-3.1e5)),
            // HNCO on K12: C(11)=174.0
            mk_peak("HNCO", 7.88, 119.4, Some(174.0), 1, Some(8.0e5)),
            // HNCACO on K12: C(12)=176.4
            mk_peak("HNCACO", 7.88, 119.4, Some(176.4), 1, Some(4.5e5)),
            // HNCAHA on K12: HA(12)=4.35; HBHACONH on K12: HA(11)=3.98
            mk_peak("HNCAHA", 7.88, 119.4, Some(4.35), 1, Some(3.1e5)),
            mk_peak("HBHACONH", 7.88, 119.4, Some(3.98), 1, Some(2.9e5)),
        ];
        let tol = Tolerances::default();
        let systems = build_spin_systems(&peaks, &tol, 2, false).expect("build spin systems");
        assert_eq!(systems.len(), 4);
        // Match each spin system to its exact residue index in toy_reference
        let mut position = vec![None; systems.len()];
        let mut confidence = vec![0.0; systems.len()];
        for (s_idx, sys) in systems.iter().enumerate() {
            for k in 0..4 {
                let h = ref_data.shifts[&(k, "H".to_string())];
                let n = ref_data.shifts[&(k, "N".to_string())];
                if (sys.h - h).abs() < 0.05 && (sys.n - n).abs() < 0.2 {
                    position[s_idx] = Some(k);
                    confidence[s_idx] = 0.90 + 0.01 * k as f64;
                }
            }
        }
        assert!(position.iter().all(|p| p.is_some()));

        let assigned = assign_peaks_from_solution(
            &peaks,
            &systems,
            &position,
            &confidence,
            &sequence,
            &seq_ids,
            Some(&ref_data),
            &tol,
        );
        assert_eq!(assigned.len(), peaks.len());

        // 2D HSQC (G11)
        assert_eq!(assigned[1].root_seq_id, Some(11));
        assert_eq!(assigned[1].root_res.as_deref(), Some("GLY"));
        assert_eq!(assigned[1].assign_h.as_deref(), Some("G11H"));
        assert_eq!(assigned[1].assign_n.as_deref(), Some("G11N"));
        assert_eq!(assigned[1].assign_f3, None);
        assert_eq!(assigned[1].status, "assigned");

        // HNCA intra & i-1 on K12
        assert_eq!(assigned[4].atom_f3.as_deref(), Some("CA"));
        assert_eq!(assigned[4].target_seq_id, Some(12));
        assert_eq!(assigned[4].offset, Some(0));
        assert_eq!(assigned[4].assign_f3.as_deref(), Some("K12CA"));

        assert_eq!(assigned[5].atom_f3.as_deref(), Some("CA"));
        assert_eq!(assigned[5].target_seq_id, Some(11));
        assert_eq!(assigned[5].target_res.as_deref(), Some("GLY"));
        assert_eq!(assigned[5].offset, Some(-1));

        // HNCOCA i-1 only
        assert_eq!(assigned[6].atom_f3.as_deref(), Some("CA"));
        assert_eq!(assigned[6].target_seq_id, Some(11));
        assert_eq!(assigned[6].offset, Some(-1));

        // HNCACB CA/CB
        assert_eq!(assigned[7].atom_f3.as_deref(), Some("CA"));
        assert_eq!(assigned[7].target_seq_id, Some(12));
        assert_eq!(assigned[7].offset, Some(0));
        assert_eq!(assigned[8].atom_f3.as_deref(), Some("CB"));
        assert_eq!(assigned[8].target_seq_id, Some(12));
        assert_eq!(assigned[8].offset, Some(0));
        assert_eq!(assigned[8].sign, -1);
        assert_eq!(assigned[9].atom_f3.as_deref(), Some("CA"));
        assert_eq!(assigned[9].target_seq_id, Some(11));
        assert_eq!(assigned[9].offset, Some(-1));

        // CBCACONH on S13 -> K12 CA/CB
        assert_eq!(assigned[10].root_seq_id, Some(13));
        assert_eq!(assigned[10].atom_f3.as_deref(), Some("CA"));
        assert_eq!(assigned[10].target_seq_id, Some(12));
        assert_eq!(assigned[10].offset, Some(-1));
        assert_eq!(assigned[11].root_seq_id, Some(13));
        assert_eq!(assigned[11].atom_f3.as_deref(), Some("CB"));
        assert_eq!(assigned[11].target_seq_id, Some(12));
        assert_eq!(assigned[11].offset, Some(-1));

        // HNCO / HNCACO
        assert_eq!(assigned[12].atom_f3.as_deref(), Some("C"));
        assert_eq!(assigned[12].target_seq_id, Some(11));
        assert_eq!(assigned[12].offset, Some(-1));
        assert_eq!(assigned[13].atom_f3.as_deref(), Some("C"));
        assert_eq!(assigned[13].target_seq_id, Some(12));
        assert_eq!(assigned[13].offset, Some(0));

        // HNCAHA / HBHACONH
        assert_eq!(assigned[14].atom_f3.as_deref(), Some("HA"));
        assert_eq!(assigned[14].target_seq_id, Some(12));
        assert_eq!(assigned[14].offset, Some(0));
        assert_eq!(assigned[15].atom_f3.as_deref(), Some("HA"));
        assert_eq!(assigned[15].target_seq_id, Some(11));
        assert_eq!(assigned[15].offset, Some(-1));

        // Verify 18-column TSV format
        let tsv = format_assigned_peaks_tsv(&assigned);
        let lines: Vec<&str> = tsv.lines().collect();
        assert_eq!(lines.len(), peaks.len() + 1);
        let header_cols: Vec<&str> = lines[0].split('\t').collect();
        assert_eq!(
            header_cols,
            vec![
                "experiment",
                "H",
                "N",
                "C",
                "sign",
                "height",
                "volume",
                "root_seq_id",
                "root_res",
                "assign_H",
                "assign_N",
                "assign_F3",
                "atom_F3",
                "target_seq_id",
                "target_res",
                "offset",
                "confidence",
                "status",
            ]
        );
        for row in &lines[1..] {
            assert_eq!(
                row.split('\t').count(),
                18,
                "TSV row must have 18 cols: {row}"
            );
        }
    }

    #[test]
    fn test_hncacb_inverted_polarity_and_unassigned_partial() {
        let (sequence, seq_ids, mut ref_data) = toy_reference();
        // Make residue 13 THR-like (CB=69.0 in Thr CB band 65.5..=72.5) and include Ala10 CB i-1 on Gly11
        // so inverted HNCACB auto-polarity has >= 3 Ala/Thr positive CB-band peaks (173.pol:P1-6).
        ref_data.shifts.insert((3, "CB".to_string()), 69.0);
        let all_peaks = vec![
            mk_peak("HSQC", 8.05, 121.0, None, 1, Some(1.0e6)),
            mk_peak("HSQC", 7.88, 119.4, None, 1, Some(1.0e6)),
            // Unassigned root HSQC far from known assigned roots
            mk_peak("HSQC", 9.65, 131.5, None, 1, Some(4.0e5)),
            // Inverted HNCACB polarity (CA negative, CB positive; >= 3 Ala/Thr CB positive peaks)
            mk_peak("HNCACB", 7.88, 119.4, Some(56.2), -1, Some(-4.0e5)),
            mk_peak("HNCACB", 7.88, 119.4, Some(33.0), 1, Some(3.5e5)),
            // Partial 3D peak: root matches K12, C=92.0 matches nothing
            mk_peak("HNCA", 7.88, 119.4, Some(92.0), 1, Some(1.2e5)),
            mk_peak("HNCACB", 8.05, 121.0, Some(52.4), -1, Some(-3.8e5)),
            mk_peak("HNCACB", 8.05, 121.0, Some(19.1), 1, Some(3.2e5)),
            mk_peak("HNCACB", 8.32, 108.6, Some(19.1), 1, Some(2.6e5)),
            mk_peak("HNCACB", 8.44, 116.8, Some(58.0), -1, Some(-3.7e5)),
            mk_peak("HNCACB", 8.44, 116.8, Some(69.0), 1, Some(3.1e5)),
        ];

        let tol = Tolerances::default();
        let mut sys_a10 = SpinSystem::new(8.05, 121.0);
        sys_a10.cands.insert(("CA".to_string(), 0), vec![(52.4, 1)]);
        sys_a10.cands.insert(("CB".to_string(), 0), vec![(19.1, 1)]);
        let mut sys_g11 = SpinSystem::new(8.32, 108.6);
        sys_g11.cands.insert(("CA".to_string(), 0), vec![(45.1, 1)]);
        sys_g11
            .cands
            .insert(("CB".to_string(), -1), vec![(19.1, 1)]);
        let mut sys_k12 = SpinSystem::new(7.88, 119.4);
        sys_k12.cands.insert(("CA".to_string(), 0), vec![(56.2, 1)]);
        sys_k12.cands.insert(("CB".to_string(), 0), vec![(33.0, 1)]);
        let mut sys_s13 = SpinSystem::new(8.44, 116.8);
        sys_s13.cands.insert(("CA".to_string(), 0), vec![(58.0, 1)]);
        sys_s13.cands.insert(("CB".to_string(), 0), vec![(69.0, 1)]);
        let sys_unassigned = SpinSystem::new(9.65, 131.5);
        let systems = vec![sys_a10, sys_g11, sys_k12, sys_s13, sys_unassigned];
        let position = vec![Some(0), Some(1), Some(2), Some(3), None];
        let confidence = vec![0.93, 0.90, 0.91, 0.88, 0.0];

        let assigned = assign_peaks_from_solution(
            &all_peaks,
            &systems,
            &position,
            &confidence,
            &sequence,
            &seq_ids,
            Some(&ref_data),
            &tol,
        );

        // Unassigned HSQC remains unassigned
        assert_eq!(assigned[2].status, "unassigned");
        assert_eq!(assigned[2].root_seq_id, None);
        assert_eq!(assigned[2].assign_h, None);

        // Inverted HNCACB preserves raw sign while matching CA vs CB properly
        assert_eq!(assigned[3].atom_f3.as_deref(), Some("CA"));
        assert_eq!(assigned[3].sign, -1);
        assert_eq!(assigned[3].status, "assigned");
        assert_eq!(assigned[4].atom_f3.as_deref(), Some("CB"));
        assert_eq!(assigned[4].sign, 1);
        assert_eq!(assigned[4].status, "assigned");
        assert_eq!(assigned[7].atom_f3.as_deref(), Some("CB"));
        assert_eq!(assigned[7].target_res.as_deref(), Some("ALA"));
        assert_eq!(assigned[7].sign, 1);
        // Gly11 i-1 -> Ala10 CB
        assert_eq!(assigned[8].root_seq_id, Some(11));
        assert_eq!(assigned[8].target_seq_id, Some(10));
        assert_eq!(assigned[8].atom_f3.as_deref(), Some("CB"));
        assert_eq!(assigned[8].offset, Some(-1));

        // Partial 3D HNCA
        assert_eq!(assigned[5].status, "partial");
        assert_eq!(assigned[5].root_seq_id, Some(12));
        assert_eq!(assigned[5].root_res.as_deref(), Some("LYS"));
        assert_eq!(assigned[5].assign_f3, None);
        assert_eq!(assigned[5].target_seq_id, None);
    }

    #[test]
    fn test_seq_id_gap_blocks_i_minus_1_and_supports_negative_ids() {
        let sequence = vec![
            "ALA".to_string(),
            "LYS".to_string(),
            "VAL".to_string(),
            "SER".to_string(),
        ];
        // Gap between -1 (idx 1) and 5 (idx 2); consecutive between -2 and -1, and between 5 and 6.
        let seq_ids = vec![-2, -1, 5, 6];
        let mut shifts = BTreeMap::new();
        shifts.insert((0, "H".to_string()), 8.00);
        shifts.insert((0, "N".to_string()), 120.0);
        shifts.insert((0, "CA".to_string()), 52.0);
        shifts.insert((1, "H".to_string()), 8.20);
        shifts.insert((1, "N".to_string()), 122.0);
        shifts.insert((1, "CA".to_string()), 56.0);
        shifts.insert((2, "H".to_string()), 8.40);
        shifts.insert((2, "N".to_string()), 118.0);
        shifts.insert((2, "CA".to_string()), 62.0);
        shifts.insert((3, "H".to_string()), 8.60);
        shifts.insert((3, "N".to_string()), 116.0);
        shifts.insert((3, "CA".to_string()), 58.5);
        let ref_data = Reference {
            sequence: sequence.clone(),
            seq_ids: seq_ids.clone(),
            shifts,
            ambiguity_codes: BTreeMap::new(),
        };

        let peaks = vec![
            // Consecutive negative i-1: root K(-1) HNCOCA sees A(-2) CA=52.0 -> OK
            mk_peak("HNCOCA", 8.20, 122.0, Some(52.0), 1, Some(2.0e5)),
            // Across gap: root V5 HNCOCA at CA=56.0 (which is K(-1)'s CA) -> MUST NOT link across gap!
            mk_peak("HNCOCA", 8.40, 118.0, Some(56.0), 1, Some(2.0e5)),
        ];
        let tol = Tolerances::default();
        let assigned = assign_peaks_from_reference(&peaks, &ref_data, None, &tol);
        assert_eq!(assigned[0].status, "assigned");
        assert_eq!(assigned[0].root_seq_id, Some(-1));
        assert_eq!(assigned[0].target_seq_id, Some(-2));
        assert_eq!(assigned[0].offset, Some(-1));

        assert_eq!(assigned[1].status, "partial");
        assert_eq!(assigned[1].root_seq_id, Some(5));
        assert_eq!(assigned[1].target_seq_id, None);
        assert_eq!(assigned[1].offset, None);

        let sparky = format_assigned_peaks_sparky(&assigned);
        let hncoca = sparky.get("HNCOCA_assigned.list").expect("HNCOCA list");
        assert!(hncoca.contains("A-2CA-K-1N-H"));
        assert!(hncoca.contains("?-V5N-H"));
    }

    #[test]
    fn test_overlapped_roots_and_neighbor_consistency_without_pred() {
        let sequence = vec!["ALA".to_string(), "LYS".to_string(), "VAL".to_string()];
        let seq_ids = vec![1, 2, 3];
        let mut s_ala = SpinSystem::new(8.100, 120.00);
        s_ala.cands.insert(("CA".to_string(), 0), vec![(52.0, 1)]);
        let mut s_lys = SpinSystem::new(8.105, 120.02);
        s_lys.cands.insert(("CA".to_string(), 0), vec![(57.0, 1)]);
        s_lys.cands.insert(("CA".to_string(), -1), vec![(52.0, 1)]);
        let mut s_val = SpinSystem::new(8.500, 117.50);
        s_val.cands.insert(("CA".to_string(), 0), vec![(62.5, 1)]);
        s_val.cands.insert(("CA".to_string(), -1), vec![(57.0, 1)]);
        let systems = vec![s_ala, s_lys, s_val];
        let position = vec![Some(0), Some(1), Some(2)];
        let confidence = vec![0.92, 0.91, 0.90];

        let peaks = vec![
            // Near overlapped HSQC root (8.100, 120.00): matches A1 in H/N, but CA=57.0 belongs to K2!
            mk_peak("HNCA", 8.100, 120.00, Some(57.0), 1, Some(3.0e5)),
            // Peak on V3 at 57.0 should infer i-1=K2 CA=57.0 from K2 spin system even when pred_shifts=None
            mk_peak("HNCOCA", 8.500, 117.50, Some(57.0), 1, Some(2.5e5)),
        ];
        let tol = Tolerances::default();
        let assigned = assign_peaks_from_solution(
            &peaks,
            &systems,
            &position,
            &confidence,
            &sequence,
            &seq_ids,
            None,
            &tol,
        );
        assert_eq!(assigned[0].root_seq_id, Some(2));
        assert_eq!(assigned[0].target_seq_id, Some(2));
        assert_eq!(assigned[0].offset, Some(0));

        assert_eq!(assigned[1].root_seq_id, Some(3));
        assert_eq!(assigned[1].target_seq_id, Some(2));
        assert_eq!(assigned[1].target_res.as_deref(), Some("LYS"));
        assert_eq!(assigned[1].offset, Some(-1));
    }

    #[test]
    fn test_sparky_list_dir_format_and_nef_roundtrip() {
        let (sequence, seq_ids, ref_data) = toy_reference();
        let mut conf = BTreeMap::new();
        conf.insert(1usize, 0.92);
        conf.insert(2usize, 0.95);
        conf.insert(3usize, 0.89);

        let peaks = vec![
            mk_peak("HSQC", 7.88, 119.4, None, 1, Some(123456.0)),
            mk_peak("HSQC", 9.80, 130.0, None, 1, Some(40000.0)),
            mk_peak("HNCACB", 7.88, 119.4, Some(56.2), 1, Some(65000.0)),
            mk_peak("HNCACB", 7.88, 119.4, Some(33.0), -1, Some(-51000.0)),
            mk_peak("CBCACONH", 8.44, 116.8, Some(33.0), -1, Some(-48000.0)),
            mk_peak("HNCA", 7.88, 119.4, Some(45.1), 1, Some(32000.0)),
            mk_peak("HNCO", 7.88, 119.4, Some(174.0), 1, Some(81000.0)),
            mk_peak("HNCO", 9.80, 130.0, Some(175.0), 1, Some(12000.0)),
        ];
        let tol = Tolerances::default();
        let assigned = assign_peaks_from_reference(&peaks, &ref_data, Some(&conf), &tol);

        let unique = format!(
            "ferric_assigned_peaks_unit_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        let tmp_dir = std::env::temp_dir().join(unique);
        fs::create_dir_all(&tmp_dir).expect("create temp dir");
        let files = write_assigned_peaks_sparky_dir(&tmp_dir, &assigned).expect("write sparky");
        assert_eq!(files.len(), 5);
        for fname in [
            "HSQC_assigned.list",
            "HNCACB_assigned.list",
            "CBCACONH_assigned.list",
            "HNCA_assigned.list",
            "HNCO_assigned.list",
        ] {
            assert!(tmp_dir.join(fname).is_file(), "missing {fname}");
        }

        let hsqc_txt = fs::read_to_string(tmp_dir.join("HSQC_assigned.list")).expect("read hsqc");
        assert!(hsqc_txt.contains("Assignment         w1         w2   DataHeight"));
        assert!(hsqc_txt.contains("K12N-H"));
        assert!(hsqc_txt.contains("119.400"));
        assert!(hsqc_txt.contains("7.880"));
        assert!(hsqc_txt.contains("?-?"));

        let hncacb_txt =
            fs::read_to_string(tmp_dir.join("HNCACB_assigned.list")).expect("read hncacb");
        assert!(hncacb_txt.contains("Assignment         w1         w2         w3   DataHeight"));
        assert!(hncacb_txt.contains("K12CA-N-H"));
        assert!(hncacb_txt.contains("K12CB-N-H"));
        assert!(hncacb_txt.contains("-51000"));

        let cbcaconh_txt =
            fs::read_to_string(tmp_dir.join("CBCACONH_assigned.list")).expect("read cbcaconh");
        assert!(cbcaconh_txt.contains("K12CB-S13N-H"));

        let hnca_txt = fs::read_to_string(tmp_dir.join("HNCA_assigned.list")).expect("read hnca");
        assert!(hnca_txt.contains("G11CA-K12N-H"));

        let hnco_txt = fs::read_to_string(tmp_dir.join("HNCO_assigned.list")).expect("read hnco");
        assert!(hnco_txt.contains("G11C-K12N-H"));
        assert!(hnco_txt.contains("?-?-?"));
        let _ = fs::remove_dir_all(&tmp_dir);

        // NEF peak assignment round-trip check (dim1=H, dim2=N, dim3=F3)
        let nef_doc = NefDocument::from_reference_and_assigned_peaks(
            "assigned_peaks_rt",
            &ref_data,
            Some(&conf),
            &assigned,
            "A",
        );
        let nef_str = write_nef_str(&nef_doc);
        let parsed = read_nef_str(&nef_str).expect("parse NEF roundtrip");

        let hsqc_list = parsed
            .peak_lists
            .iter()
            .find(|pl| pl.spectrum_name == "HSQC")
            .expect("HSQC NEF peak list");
        let k12_hsqc = &hsqc_list.peaks[0];
        assert_eq!(k12_hsqc.chain_codes[0].as_deref(), Some("A"));
        assert_eq!(k12_hsqc.chain_codes[1].as_deref(), Some("A"));
        assert_eq!(k12_hsqc.sequence_codes[0], Some(12));
        assert_eq!(k12_hsqc.sequence_codes[1], Some(12));
        assert_eq!(k12_hsqc.residue_names[0].as_deref(), Some("LYS"));
        assert_eq!(k12_hsqc.atom_names[0].as_deref(), Some("H"));
        assert_eq!(k12_hsqc.atom_names[1].as_deref(), Some("N"));
        assert_eq!(hsqc_list.peaks[1].sequence_codes, vec![None, None]);

        let hnco_list = parsed
            .peak_lists
            .iter()
            .find(|pl| pl.spectrum_name == "HNCO")
            .expect("HNCO NEF peak list");
        let hnco_k12 = &hnco_list.peaks[0];
        assert_eq!(hnco_k12.chain_codes[2].as_deref(), Some("A"));
        assert_eq!(hnco_k12.sequence_codes[0], Some(12));
        assert_eq!(hnco_k12.sequence_codes[1], Some(12));
        assert_eq!(hnco_k12.sequence_codes[2], Some(11));
        assert_eq!(hnco_k12.residue_names[0].as_deref(), Some("LYS"));
        assert_eq!(hnco_k12.residue_names[2].as_deref(), Some("GLY"));
        assert_eq!(hnco_k12.atom_names[0].as_deref(), Some("H"));
        assert_eq!(hnco_k12.atom_names[1].as_deref(), Some("N"));
        assert_eq!(hnco_k12.atom_names[2].as_deref(), Some("C"));
        assert_eq!(hnco_list.peaks[1].sequence_codes, vec![None, None, None]);
        let _ = (sequence, seq_ids);
    }

    #[test]
    fn test_p2_sparky_3d_axes_noesy13c_and_hcchtocsy_use_13c_w2_and_h2_w1() {
        let peaks = [
            Peak {
                exp: "NOESY13C".into(),
                h: 0.880,
                n: 0.0,
                c: Some(21.450),
                sign: 1,
                height: Some(2.4e5),
                volume: None,
                h2: Some(4.125),
            },
            Peak {
                exp: "HCCHTOCSY".into(),
                h: 1.950,
                n: 0.0,
                c: Some(32.710),
                sign: 1,
                height: Some(1.8e5),
                volume: None,
                h2: Some(3.840),
            },
        ];
        let assigned: Vec<AssignedPeak> = peaks.iter().map(make_unassigned_peak).collect();
        let files = format_assigned_peaks_sparky(&assigned);
        let noesy = files.get("NOESY13C_assigned.list").expect("NOESY13C file");
        let hcch = files
            .get("HCCHTOCSY_assigned.list")
            .expect("HCCHTOCSY file");
        assert!(
            noesy.contains("    4.1250     21.450     0.8800"),
            "{noesy}"
        );
        assert!(hcch.contains("    3.8400     32.710     1.9500"), "{hcch}");
    }
}
