//! Diagnostic audit tests for `T21.4` Item 7 (`TODO.md:210`):
//! reproduce and root-cause why `13–19 / ~70` ground-truth `(s, k)` cells are already
//! `FORBID (-1e9)` in a plain sequence-only sparse `CB`-stripped `HSQC + HNCA` unary matrix.
//!
//! Strictly diagnostic: reads repo fixtures only and asserts deterministic invariants without
//! modifying or weakening any solver logic.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use nmr_core::af_assign_priors::{AfAssignConfig, AfAssignPriors};
use nmr_core::af_concordance::parse_pae_json_file;
use nmr_core::evo_graph::{
    assign_evo_graph_from_peaks, build_stoichiometric_spin_systems, EvoGraphConfig,
};
use nmr_core::nmrstar::{read_star, Reference};
use nmr_core::peaks::{experiment_rules, Peak};
use nmr_core::priors::Priors;
use nmr_core::simulate::{simulate, SimConfig};
use nmr_core::solver::{unary_matrix, unary_matrix_with_af_priors, ScoreConfig, FORBID};
use nmr_core::spinsystems::{build_spin_systems, SpinSystem, Tolerances};
use nmr_core::struct_shifts::StructureModel;
use nmr_core::torsion_db::HomologFirewallQuery;

const NEG_THRESHOLD: f64 = -1e8;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn sparse_hnca_sim_cfg(seed: u64) -> SimConfig {
    // Matches `af_assign_priors_tests::test_sparse_cb_stripped_hnca_plus_15n_noesy_ablations_and_cli`
    // (`crates/nmr-core/tests/af_assign_priors_tests.rs:959-967`).
    SimConfig {
        experiments: vec!["HSQC".to_string(), "HNCA".to_string()],
        p_missing_peak: 0.14,
        spurious_rate: 0.06,
        noise_h: 0.015,
        noise_n: 0.15,
        noise_c: 0.12,
        seed,
        ..SimConfig::default()
    }
}

fn ubiquitin_firewall() -> HomologFirewallQuery {
    HomologFirewallQuery {
        query_pdb_ids: vec![
            "1D3Z".to_string(),
            "1UBQ".to_string(),
            "1G6J".to_string(),
            "2NR2".to_string(),
        ],
        query_bmrb_ids: vec![
            "6457".to_string(),
            "17769".to_string(),
            "5387".to_string(),
            "4769".to_string(),
        ],
        query_uniprot_id: Some("P0CG48".to_string()),
        query_family_id: Some("2.60.98.10".to_string()),
        query_topology_id: Some("2.60.98".to_string()),
        query_ca_coords: None,
    }
}

#[derive(Clone, Debug, Default)]
struct RootPeakAudit {
    true_expected_any_i: bool,
    true_expected_any_im1: bool,
    emitted_near_true_i: bool,
    emitted_near_true_im1: bool,
    attached_3d_count: usize,
    min_d_3d_to_root: Option<f64>,
    cleared_after_attach: bool,
    nh2_pair_match: bool,
    has_obs_carbons: bool,
    has_obs_ca: bool,
    obs_slots: usize,
    max_sup: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum RootCauseBucket {
    MissingInReferenceAndDropped,
    AllTruePeaksDroppedByMissingRate,
    TruePeaksEmittedButMissedToleranceEllipse,
    MixedMissingAndMissedToleranceEllipse,
    AttachedThenClearedByNh2OrPruning,
    Other,
}

#[derive(Clone, Debug)]
struct ForbiddenTrueCell {
    s: usize,
    k: usize,
    res: String,
    prev_res: String,
    u_val: f64,
    is_exact_forbid: bool,
    rule_zero_carbons: bool,
    rule_ca_less_excess: bool,
    rule_k_zero: bool,
    rule_pro: bool,
    cause: RootCauseBucket,
    audit: RootPeakAudit,
}

#[derive(Clone, Debug, Default)]
struct EvoAudit {
    kept_roots: usize,
    true_roots_kept: usize,
    true_roots_dropped_by_filter: usize,
    dropped_with_raw_attach: usize,
    surplus_roots: bool,
    zero_carbon_kept_true: usize,
    surplus_no_ca_no_cb_kept_true: usize,
    surplus_no_intra_hn_box_kept_true: usize,
    assigned_any_zero_carbon_true: usize,
}

#[derive(Clone, Debug, Default)]
struct SeedSummary {
    seed: u64,
    s_len: usize,
    assignable: usize,
    true_roots: usize,
    has_excess_roots: bool,
    forbidden_count: usize,
    forbid_zero_carbons_count: usize,
    forbid_ca_less_only_count: usize,
    forbid_both_count: usize,
    forbid_neither_cf_count: usize,
    forbid_no_zero_cf_count: usize,
    forbid_no_caless_cf_count: usize,
    non_exact_le_neg_1e8: usize,
    cause_counts: BTreeMap<RootCauseBucket, usize>,
    cells: Vec<ForbiddenTrueCell>,
    // Raw peak attachment statistics across all true roots (all configured 3D experiments)
    total_emitted_true_like_3d: usize,
    total_attached_true_like_3d: usize,
    // Evo-graph statistics at its own default `(0.035, 0.35)` tolerances (matching ablation test)
    evo_default_tol: EvoAudit,
    // Evo-graph statistics at `Tolerances::default()` `(0.03, 0.30)` for apples-to-apples comparison
    evo_std_tol: EvoAudit,
    // Bayes-SA predicate counts on standard `systems`
    bayes_zero_carbon_true: usize,
    bayes_water_h_window_true: usize,
    bayes_ca_less_excess_true: usize,
}

fn has_pos_cand(ss: &SpinSystem, atom: &str, off: i32) -> bool {
    ss.cands
        .get(&(atom.to_string(), off))
        .is_some_and(|l| l.iter().any(|&(_, sup)| sup > 0))
}

fn obs_slots_and_max_sup(ss: &SpinSystem) -> (usize, usize) {
    let mut n_slots = 0usize;
    let mut m_sup = 0usize;
    for raw in ss.cands.values() {
        let mut slot_pos = false;
        for &(_, sup) in raw {
            if sup > 0 {
                slot_pos = true;
                m_sup = m_sup.max(sup);
            }
        }
        if slot_pos {
            n_slots += 1;
        }
    }
    (n_slots, m_sup)
}

fn audit_root_peaks(
    ref_data: &Reference,
    sim_cfg: &SimConfig,
    peaks: &[Peak],
    systems: &[SpinSystem],
    s: usize,
    k: usize,
    tol: &Tolerances,
) -> (RootPeakAudit, usize, usize) {
    let ss = &systems[s];
    let h_raw = ref_data.shifts.get(&(k, "H".to_string())).copied().unwrap() + sim_cfg.ref_offset_h;
    let n_raw = ref_data.shifts.get(&(k, "N".to_string())).copied().unwrap() + sim_cfg.ref_offset_n;
    let ref_off_for = |atom: &str| -> f64 {
        match atom {
            "CA" => sim_cfg.ref_offset_ca,
            "CB" => sim_cfg.ref_offset_cb,
            "C" => sim_cfg.ref_offset_c,
            "HA" | "HB" => sim_cfg.ref_offset_h,
            _ => 0.0,
        }
    };

    // Detect emitted peaks from this root across every configured triple-resonance experiment.
    // Match within a wide (0.12, 1.20) ppm HN box around the shifted reference amide coordinates
    // and max(5*noise_c, 0.50) ppm around the expected shifted carbon coordinate.
    let c_match_tol = (5.0 * sim_cfg.noise_c).max(0.50);
    let h_wide = 0.12;
    let n_wide = 1.20;
    let mut true_expected_any_i = false;
    let mut true_expected_any_im1 = false;
    let mut emitted_i = false;
    let mut emitted_im1 = false;
    let mut attached_count = 0usize;
    let mut min_d: Option<f64> = None;
    let mut n_emitted_true_like = 0usize;
    let mut n_attached_true_like = 0usize;

    for p in peaks {
        if p.exp == "HSQC" || experiment_rules(&p.exp).is_none() || p.c.is_none() {
            continue;
        }
        let d_root = ((ss.h - p.h) / tol.h).hypot((ss.n - p.n) / tol.n);
        let in_wide = (p.h - h_raw).abs() <= h_wide && (p.n - n_raw).abs() <= n_wide;
        if in_wide {
            min_d = Some(min_d.map_or(d_root, |m| m.min(d_root)));
        }
        if d_root <= 1.0 {
            attached_count += 1;
        }
    }

    for exp in &sim_cfg.experiments {
        let Some(rules) = experiment_rules(exp) else {
            continue;
        };
        for &(atom, off, sign) in rules {
            if off == -1 && k == 0 {
                continue;
            }
            let tgt = ((k as isize) + (off as isize)) as usize;
            let Some(&raw_c) = ref_data.shifts.get(&(tgt, atom.to_string())) else {
                continue;
            };
            let exp_c = raw_c + ref_off_for(atom);
            if off == 0 {
                true_expected_any_i = true;
            } else {
                true_expected_any_im1 = true;
            }
            let mut this_emitted = false;
            let mut this_attached = false;
            for p in peaks {
                if p.exp != *exp || p.sign != sign {
                    continue;
                }
                let Some(c) = p.c else { continue };
                let in_wide = (p.h - h_raw).abs() <= h_wide && (p.n - n_raw).abs() <= n_wide;
                if in_wide && (c - exp_c).abs() <= c_match_tol {
                    this_emitted = true;
                    let d_root = ((ss.h - p.h) / tol.h).hypot((ss.n - p.n) / tol.n);
                    if d_root <= 1.0 {
                        this_attached = true;
                    }
                }
            }
            if this_emitted {
                n_emitted_true_like += 1;
                if off == 0 {
                    emitted_i = true;
                } else {
                    emitted_im1 = true;
                }
                if this_attached {
                    n_attached_true_like += 1;
                }
            }
        }
    }

    let nh2_pair_match = systems.iter().enumerate().any(|(j, other)| {
        if j == s {
            return false;
        }
        let other_lacks_ca = !other
            .cands
            .iter()
            .any(|((a, off), l)| a == "CA" && *off == 0 && l.iter().any(|&(_, sup)| sup > 0));
        let dn = (ss.n - other.n).abs();
        let dh = (ss.h - other.h).abs();
        other_lacks_ca && dn <= 0.12 && (0.30..=1.20).contains(&dh)
    });

    let has_obs_carbons = ss.has_observed_carbons();
    let has_obs_ca = has_pos_cand(ss, "CA", 0) || has_pos_cand(ss, "CA", -1);
    let (obs_slots, max_sup) = obs_slots_and_max_sup(ss);
    let cleared_after_attach = attached_count > 0 && !has_obs_carbons;

    let audit = RootPeakAudit {
        true_expected_any_i,
        true_expected_any_im1,
        emitted_near_true_i: emitted_i,
        emitted_near_true_im1: emitted_im1,
        attached_3d_count: attached_count,
        min_d_3d_to_root: min_d,
        cleared_after_attach,
        nh2_pair_match,
        has_obs_carbons,
        has_obs_ca,
        obs_slots,
        max_sup,
    };

    (audit, n_emitted_true_like, n_attached_true_like)
}

fn classify_bucket(a: &RootPeakAudit) -> RootCauseBucket {
    if a.cleared_after_attach {
        return RootCauseBucket::AttachedThenClearedByNh2OrPruning;
    }
    if !a.true_expected_any_i && !a.true_expected_any_im1 {
        return RootCauseBucket::MissingInReferenceAndDropped;
    }
    let any_emitted = a.emitted_near_true_i || a.emitted_near_true_im1;
    if !any_emitted {
        return RootCauseBucket::AllTruePeaksDroppedByMissingRate;
    }
    let both_expected = a.true_expected_any_i && a.true_expected_any_im1;
    let both_emitted = a.emitted_near_true_i && a.emitted_near_true_im1;
    if both_expected && !both_emitted {
        RootCauseBucket::MixedMissingAndMissedToleranceEllipse
    } else {
        RootCauseBucket::TruePeaksEmittedButMissedToleranceEllipse
    }
}

fn audit_evo_graph_run(
    ref_data: &Reference,
    priors: &Priors,
    peaks: &[Peak],
    truth: &[i32],
    assignable: usize,
    tol: &Tolerances,
    seed: u64,
) -> EvoAudit {
    let evo_cfg = EvoGraphConfig {
        tolerances: tol.clone(),
        population_size: 32,
        generations: 5,
        steps_per_system_per_gen: 300,
        seed,
        af_priors: None,
        ..EvoGraphConfig::default()
    };
    let (evo_systems, evo_res, evo_rep) =
        assign_evo_graph_from_peaks(peaks, &ref_data.sequence, priors, &evo_cfg);
    let hsqc_roots: Vec<&Peak> = peaks.iter().filter(|p| p.exp == "HSQC").collect();
    let mut out = EvoAudit {
        kept_roots: evo_systems.len(),
        surplus_roots: evo_systems.len() > assignable,
        ..EvoAudit::default()
    };
    let has_global_aliphatic = evo_systems
        .iter()
        .any(|ss| has_pos_cand(ss, "CA", 0) || has_pos_cand(ss, "CA", -1));
    let kept_set: BTreeSet<usize> = evo_rep.kept_hsqc_indices.iter().copied().collect();
    for (raw_s, &t) in truth.iter().enumerate() {
        if t >= 0 && !kept_set.contains(&raw_s) {
            out.true_roots_dropped_by_filter += 1;
            let r = hsqc_roots[raw_s];
            let has_raw_attach = peaks.iter().any(|p| {
                p.exp != "HSQC"
                    && p.c.is_some()
                    && ((r.h - p.h) / tol.h).hypot((r.n - p.n) / tol.n) <= 1.0
            });
            if has_raw_attach {
                out.dropped_with_raw_attach += 1;
            }
        }
    }
    for (filt_s, &orig_s) in evo_rep.kept_hsqc_indices.iter().enumerate() {
        let t = truth[orig_s];
        if t < 0 {
            continue;
        }
        out.true_roots_kept += 1;
        let ss = &evo_systems[filt_s];
        let has_ca_any = has_pos_cand(ss, "CA", 0) || has_pos_cand(ss, "CA", -1);
        let has_cb_any = has_pos_cand(ss, "CB", 0) || has_pos_cand(ss, "CB", -1);
        let has_intra_any =
            has_pos_cand(ss, "CA", 0) || has_pos_cand(ss, "CB", 0) || has_pos_cand(ss, "C", 0);
        if !ss.has_observed_carbons() {
            out.zero_carbon_kept_true += 1;
            if evo_res.position[filt_s] >= 0 {
                out.assigned_any_zero_carbon_true += 1;
            }
        } else if has_global_aliphatic && out.surplus_roots && !has_ca_any && !has_cb_any {
            out.surplus_no_ca_no_cb_kept_true += 1;
        } else if has_global_aliphatic
            && out.surplus_roots
            && !has_ca_any
            && !has_intra_any
            && ss.h < 7.65
            && ss.n < 115.5
        {
            out.surplus_no_intra_hn_box_kept_true += 1;
        }
    }
    let _direct_stoich = build_stoichiometric_spin_systems(peaks, tol, evo_cfg.max_cands);
    out
}

fn audit_single_seed(
    ref_data: &Reference,
    priors: &Priors,
    sim_cfg: &SimConfig,
    tol: &Tolerances,
    run_evo: bool,
) -> SeedSummary {
    let (peaks, truth) = simulate(ref_data, sim_cfg);
    let systems = build_spin_systems(&peaks, tol, 3, false).expect("build_spin_systems");
    let assignable = ref_data
        .sequence
        .iter()
        .enumerate()
        .filter(|&(k, r)| k > 0 && r != "PRO")
        .count();
    let cfg_def = ScoreConfig::default();
    let cfg_no_zc = ScoreConfig {
        forbid_zero_carbons: false,
        ..ScoreConfig::default()
    };
    let cfg_no_cl = ScoreConfig {
        forbid_ca_less_excess_roots: false,
        ..ScoreConfig::default()
    };
    let cfg_none = ScoreConfig {
        forbid_zero_carbons: false,
        forbid_ca_less_excess_roots: false,
        ..ScoreConfig::default()
    };
    let u_def = unary_matrix(&systems, &ref_data.sequence, priors, &cfg_def);
    let u_no_zc = unary_matrix(&systems, &ref_data.sequence, priors, &cfg_no_zc);
    let u_no_cl = unary_matrix(&systems, &ref_data.sequence, priors, &cfg_no_cl);
    let u_none = unary_matrix(&systems, &ref_data.sequence, priors, &cfg_none);
    let has_excess_roots = cfg_def.forbid_ca_less_excess_roots && systems.len() > assignable;

    let mut summary = SeedSummary {
        seed: sim_cfg.seed,
        s_len: systems.len(),
        assignable,
        has_excess_roots,
        ..SeedSummary::default()
    };

    for (s, &t) in truth.iter().enumerate() {
        if t < 0 {
            continue;
        }
        summary.true_roots += 1;
        let k = t as usize;
        let res = &ref_data.sequence[k];
        let prev_res = if k > 0 {
            ref_data.sequence[k - 1].as_str()
        } else {
            "UNK"
        };
        let ud = u_def.get(s, k);
        let unzc = u_no_zc.get(s, k);
        let uncl = u_no_cl.get(s, k);
        let unone = u_none.get(s, k);
        if unzc <= NEG_THRESHOLD {
            summary.forbid_no_zero_cf_count += 1;
        }
        if uncl <= NEG_THRESHOLD {
            summary.forbid_no_caless_cf_count += 1;
        }
        if unone <= NEG_THRESHOLD {
            summary.forbid_neither_cf_count += 1;
        }

        let (audit, n_emit, n_att) =
            audit_root_peaks(ref_data, sim_cfg, &peaks, &systems, s, k, tol);
        summary.total_emitted_true_like_3d += n_emit;
        summary.total_attached_true_like_3d += n_att;

        // Bayes-SA unary forbid predicate replica (`crates/nmr-core/src/bayes_sa.rs:719-743`)
        let any_heights = systems.iter().any(|x| x.root_height.is_some());
        if !audit.has_obs_carbons {
            summary.bayes_zero_carbon_true += 1;
        } else if any_heights && !(5.35..=12.25).contains(&systems[s].h) {
            summary.bayes_water_h_window_true += 1;
        } else if has_excess_roots
            && !audit.has_obs_ca
            && audit.obs_slots <= 1
            && audit.max_sup <= 1
        {
            summary.bayes_ca_less_excess_true += 1;
        }

        if ud <= NEG_THRESHOLD {
            summary.forbidden_count += 1;
            let is_exact_forbid = ud == FORBID;
            if !is_exact_forbid {
                summary.non_exact_le_neg_1e8 += 1;
            }
            let rule_k_zero = k == 0;
            let rule_pro = res == "PRO";
            let rule_zero_carbons = cfg_def.forbid_zero_carbons && !audit.has_obs_carbons;
            let rule_ca_less_excess =
                has_excess_roots && !audit.has_obs_ca && res != "GLY" && prev_res != "PRO";
            match (rule_zero_carbons, rule_ca_less_excess) {
                (true, true) => summary.forbid_both_count += 1,
                (true, false) => summary.forbid_zero_carbons_count += 1,
                (false, true) => summary.forbid_ca_less_only_count += 1,
                (false, false) => {}
            }
            let cause = if !rule_zero_carbons && !rule_ca_less_excess {
                RootCauseBucket::Other
            } else {
                classify_bucket(&audit)
            };
            *summary.cause_counts.entry(cause.clone()).or_insert(0) += 1;
            summary.cells.push(ForbiddenTrueCell {
                s,
                k,
                res: res.clone(),
                prev_res: prev_res.to_string(),
                u_val: ud,
                is_exact_forbid,
                rule_zero_carbons,
                rule_ca_less_excess,
                rule_k_zero,
                rule_pro,
                cause,
                audit,
            });
        }
    }

    if run_evo {
        let evo_def_tol = EvoGraphConfig::default().tolerances;
        summary.evo_default_tol = audit_evo_graph_run(
            ref_data,
            priors,
            &peaks,
            &truth,
            assignable,
            &evo_def_tol,
            sim_cfg.seed,
        );
        summary.evo_std_tol = audit_evo_graph_run(
            ref_data,
            priors,
            &peaks,
            &truth,
            assignable,
            tol,
            sim_cfg.seed,
        );
    }

    summary
}

fn print_evo_line(tag: &str, e: &EvoAudit, true_roots: usize) {
    let unavail = e.true_roots_dropped_by_filter
        + e.zero_carbon_kept_true
        + e.surplus_no_ca_no_cb_kept_true
        + e.surplus_no_intra_hn_box_kept_true;
    println!(
        "  [{tag}] kept_roots={} (surplus={}) true_kept={} dropped_by_filter={} (dropped_with_raw_attach={}) kept_zero_c={} surplus_no_ca_cb={} surplus_no_intra_hn_box={} total_unavailable={unavail}/{true_roots} ({:.2}%) assigned_zero_c={}",
        e.kept_roots,
        e.surplus_roots,
        e.true_roots_kept,
        e.true_roots_dropped_by_filter,
        e.dropped_with_raw_attach,
        e.zero_carbon_kept_true,
        e.surplus_no_ca_no_cb_kept_true,
        e.surplus_no_intra_hn_box_kept_true,
        100.0 * (unavail as f64) / (true_roots.max(1) as f64),
        e.assigned_any_zero_carbon_true,
    );
}

fn print_seed_report(label: &str, s: &SeedSummary) {
    let pct = 100.0 * (s.forbidden_count as f64) / (s.true_roots.max(1) as f64);
    let att_pct = 100.0 * (s.total_attached_true_like_3d as f64)
        / (s.total_emitted_true_like_3d.max(1) as f64);
    println!(
        "[{label} seed={}] S={} assignable={} true_roots={} excess={} | FORBID={}/{} ({:.2}%) [zero_c_only={}, ca_less_only={}, both={}, non_exact={}] | cf(no_zc={}, no_cl={}, neither={}) | true_3d_attached={}/{} ({:.2}%) | causes={:?}",
        s.seed,
        s.s_len,
        s.assignable,
        s.true_roots,
        s.has_excess_roots,
        s.forbidden_count,
        s.true_roots,
        pct,
        s.forbid_zero_carbons_count,
        s.forbid_ca_less_only_count,
        s.forbid_both_count,
        s.non_exact_le_neg_1e8,
        s.forbid_no_zero_cf_count,
        s.forbid_no_caless_cf_count,
        s.forbid_neither_cf_count,
        s.total_attached_true_like_3d,
        s.total_emitted_true_like_3d,
        att_pct,
        s.cause_counts,
    );
    if s.evo_default_tol.kept_roots > 0 || s.evo_default_tol.true_roots_dropped_by_filter > 0 {
        print_evo_line("evo-graph tol=0.035/0.35", &s.evo_default_tol, s.true_roots);
        print_evo_line("evo-graph tol=0.030/0.30", &s.evo_std_tol, s.true_roots);
    }
    println!(
        "  [bayes-sa predicates] zero_c={} water_h_window={} ca_less_excess={}",
        s.bayes_zero_carbon_true, s.bayes_water_h_window_true, s.bayes_ca_less_excess_true
    );
    for c in &s.cells {
        let d_str = c
            .audit
            .min_d_3d_to_root
            .map(|d| format!("{d:.3}"))
            .unwrap_or_else(|| "none".to_string());
        println!(
            "    s={:2} k={:2} ({}->{}) u={:.1} exact={} rules(zc={},cl={},k0={},pro={}) cause={:?} emitted(i={},i-1={}) att_3d={} min_d={} nh2_pair={}",
            c.s,
            c.k,
            c.prev_res,
            c.res,
            c.u_val,
            c.is_exact_forbid,
            c.rule_zero_carbons,
            c.rule_ca_less_excess,
            c.rule_k_zero,
            c.rule_pro,
            c.cause,
            c.audit.emitted_near_true_i,
            c.audit.emitted_near_true_im1,
            c.audit.attached_3d_count,
            d_str,
            c.audit.nh2_pair_match,
        );
    }
}

#[test]
fn test_sparse_cb_stripped_hnca_forbid_audit_bmr17769_and_synthetic_ubiquitin() {
    let root = workspace_root();
    let priors = Priors::default();
    let tol_def = Tolerances::default();
    let bmr17769 = read_star(root.join("data/benchmark/bmr17769.str"), None).unwrap();
    let synth_ubq = read_star(root.join("data/fixtures/synthetic_ubiquitin.str"), None).unwrap();

    // 1. Primary reproduction on `bmr17769.str` (1D3Z / BMRB 17769 Ubiquitin), seeds 0..5.
    let mut bmr_summaries = Vec::new();
    for seed in 0..5u64 {
        let s = audit_single_seed(
            &bmr17769,
            &priors,
            &sparse_hnca_sim_cfg(seed),
            &tol_def,
            true,
        );
        print_seed_report("bmr17769_sparse_hnca", &s);
        bmr_summaries.push(s);
    }

    // 2. Reproduction on `data/fixtures/synthetic_ubiquitin.str`, seeds 0..5.
    let mut syn_summaries = Vec::new();
    for seed in 0..5u64 {
        let s = audit_single_seed(
            &synth_ubq,
            &priors,
            &sparse_hnca_sim_cfg(seed),
            &tol_def,
            true,
        );
        print_seed_report("synthetic_ubq_sparse_hnca", &s);
        syn_summaries.push(s);
    }

    // 3. Verify `af_assign_priors` never creates or removes `FORBID` cells on `bmr17769` seeds 0..3.
    let cif_path = root.join("data/afdb/AF-P0CG48-F1-model_v6.cif");
    let pae_path = root.join("data/afdb/AF-P0CG48-F1-predicted_aligned_error_v6.json");
    let model = StructureModel::parse_file(&cif_path, false).expect("parse AF-P0CG48-F1 v6");
    let pae = parse_pae_json_file(&pae_path, Some("A"), Some(model.residues.len()))
        .expect("parse AF-P0CG48-F1 v6 PAE");
    let fw = ubiquitin_firewall();
    let af_cfg = AfAssignConfig::default();
    let af_priors = AfAssignPriors::from_structure_model(
        &model,
        &bmr17769.sequence,
        Some(&bmr17769.seq_ids),
        Some(&pae),
        Vec::new(),
        &fw,
        &af_cfg,
    )
    .expect("build AfAssignPriors");
    for seed in 0..3u64 {
        let (peaks, truth) = simulate(&bmr17769, &sparse_hnca_sim_cfg(seed));
        let systems = build_spin_systems(&peaks, &tol_def, 3, false).unwrap();
        let scfg = ScoreConfig::default();
        let u_plain = unary_matrix(&systems, &bmr17769.sequence, &priors, &scfg);
        let u_af = unary_matrix_with_af_priors(
            &systems,
            &bmr17769.sequence,
            &priors,
            &scfg,
            Some(&af_priors),
        );
        let mut added = 0usize;
        let mut removed = 0usize;
        let mut true_forbid_plain = 0usize;
        let mut true_forbid_af = 0usize;
        for (s, &t) in truth.iter().enumerate().take(u_plain.rows) {
            for k in 0..u_plain.cols {
                let fp = u_plain.get(s, k) <= NEG_THRESHOLD;
                let fa = u_af.get(s, k) <= NEG_THRESHOLD;
                if !fp && fa {
                    added += 1;
                }
                if fp && !fa {
                    removed += 1;
                }
            }
            if t >= 0 {
                let k = t as usize;
                if u_plain.get(s, k) <= NEG_THRESHOLD {
                    true_forbid_plain += 1;
                }
                if u_af.get(s, k) <= NEG_THRESHOLD {
                    true_forbid_af += 1;
                }
            }
        }
        println!(
            "[af_assign_priors mask check seed={seed}] added={added} removed={removed} true_forbid_plain={true_forbid_plain} true_forbid_af={true_forbid_af}"
        );
        assert_eq!(added, 0, "af_assign_priors must not add FORBID cells");
        assert_eq!(removed, 0, "af_assign_priors must not remove FORBID cells");
        assert_eq!(true_forbid_plain, true_forbid_af);
    }

    // 4. Deterministic root-cause assertions on baseline runs.
    for s in bmr_summaries.iter().chain(syn_summaries.iter()) {
        assert_eq!(
            s.non_exact_le_neg_1e8, 0,
            "every <= -1e8 true cell must be exact FORBID (-1e9)"
        );
        assert_eq!(
            s.forbid_neither_cf_count, 0,
            "disabling forbid_zero_carbons and forbid_ca_less_excess_roots must eliminate all true-cell FORBIDs"
        );
        assert_eq!(
            s.evo_default_tol.assigned_any_zero_carbon_true, 0,
            "evo-graph (default tol) must not assign any zero-carbon true root"
        );
        assert_eq!(
            s.evo_std_tol.assigned_any_zero_carbon_true, 0,
            "evo-graph (std tol) must not assign any zero-carbon true root"
        );
        assert_eq!(
            s.forbid_no_caless_cf_count, s.forbidden_count,
            "forbid_zero_carbons alone must already cover every FORBID true cell in HNCA-only"
        );
        for c in &s.cells {
            assert!(!c.rule_k_zero && !c.rule_pro);
            assert!(
                c.rule_zero_carbons,
                "in HNCA-only, every FORBID true cell must trigger forbid_zero_carbons (got s={}, k={}, cause={:?})",
                c.s, c.k, c.cause
            );
        }
    }

    // Aggregate summary for ablation seeds 0..3 on `bmr17769`
    let bmr_012_forbid: usize = bmr_summaries[..3].iter().map(|s| s.forbidden_count).sum();
    let bmr_012_true: usize = bmr_summaries[..3].iter().map(|s| s.true_roots).sum();
    let bmr_012_evo_def_kept: usize = bmr_summaries[..3]
        .iter()
        .map(|s| s.evo_default_tol.true_roots_kept)
        .sum();
    let bmr_012_evo_def_drop: usize = bmr_summaries[..3]
        .iter()
        .map(|s| s.evo_default_tol.true_roots_dropped_by_filter)
        .sum();
    let bmr_all_forbid: usize = bmr_summaries.iter().map(|s| s.forbidden_count).sum();
    let bmr_all_true: usize = bmr_summaries.iter().map(|s| s.true_roots).sum();
    let syn_all_forbid: usize = syn_summaries.iter().map(|s| s.forbidden_count).sum();
    let syn_all_true: usize = syn_summaries.iter().map(|s| s.true_roots).sum();
    println!(
        "[SUMMARY bmr17769 seeds 0..3] std FORBID={bmr_012_forbid}/{bmr_012_true} ({:.2}%) | evo(0.035/0.35) true_kept={bmr_012_evo_def_kept} dropped={bmr_012_evo_def_drop}/{bmr_012_true} ({:.2}%)",
        100.0 * (bmr_012_forbid as f64) / (bmr_012_true as f64),
        100.0 * (bmr_012_evo_def_drop as f64) / (bmr_012_true as f64),
    );
    println!(
        "[SUMMARY bmr17769 seeds 0..5] std FORBID={bmr_all_forbid}/{bmr_all_true} ({:.2}%)",
        100.0 * (bmr_all_forbid as f64) / (bmr_all_true as f64)
    );
    println!(
        "[SUMMARY synthetic_ubiquitin seeds 0..5] std FORBID={syn_all_forbid}/{syn_all_true} ({:.2}%)",
        100.0 * (syn_all_forbid as f64) / (syn_all_true as f64)
    );

    // Every seed 0..5 on `bmr17769` hits a substantial non-zero fraction (>= 10 true cells).
    for s in &bmr_summaries {
        assert!(
            s.forbidden_count >= 10,
            "expected substantial sparse HNCA FORBID count on bmr17769 seed={}, got {}",
            s.seed,
            s.forbidden_count
        );
    }
}

#[test]
fn test_sparse_hnca_forbid_mechanism_isolation_sweeps() {
    let root = workspace_root();
    let priors = Priors::default();
    let bmr17769 = read_star(root.join("data/benchmark/bmr17769.str"), None).unwrap();
    let synth_ubq = read_star(root.join("data/fixtures/synthetic_ubiquitin.str"), None).unwrap();
    let tol_def = Tolerances::default();
    let tol_matched = Tolerances {
        h: 0.064,
        n: 0.64,
        ..Tolerances::default()
    };

    let run_sweep = |label: &str,
                     ref_data: &Reference,
                     tol: &Tolerances,
                     cfg_fn: &dyn Fn(u64) -> SimConfig|
     -> (usize, usize, usize, usize) {
        let mut tot_f = 0usize;
        let mut tot_t = 0usize;
        let mut tot_att = 0usize;
        let mut tot_emit = 0usize;
        let mut tot_cl_only = 0usize;
        let mut tot_cleared = 0usize;
        let mut tot_all_miss = 0usize;
        let mut tot_ellipse = 0usize;
        let mut tot_mixed = 0usize;
        for seed in 0..5u64 {
            let s = audit_single_seed(ref_data, &priors, &cfg_fn(seed), tol, false);
            tot_f += s.forbidden_count;
            tot_t += s.true_roots;
            tot_att += s.total_attached_true_like_3d;
            tot_emit += s.total_emitted_true_like_3d;
            tot_cl_only += s.forbid_ca_less_only_count;
            tot_cleared += s
                .cause_counts
                .get(&RootCauseBucket::AttachedThenClearedByNh2OrPruning)
                .copied()
                .unwrap_or(0);
            tot_all_miss += s
                .cause_counts
                .get(&RootCauseBucket::AllTruePeaksDroppedByMissingRate)
                .copied()
                .unwrap_or(0);
            tot_ellipse += s
                .cause_counts
                .get(&RootCauseBucket::TruePeaksEmittedButMissedToleranceEllipse)
                .copied()
                .unwrap_or(0);
            tot_mixed += s
                .cause_counts
                .get(&RootCauseBucket::MixedMissingAndMissedToleranceEllipse)
                .copied()
                .unwrap_or(0);
        }
        println!(
            "[SWEEP {label}] FORBID={tot_f}/{tot_t} ({:.2}%) | ca_less_only={tot_cl_only} | all_miss={tot_all_miss} ellipse_only={tot_ellipse} mixed={tot_mixed} cleared_nh2_or_prune={tot_cleared} | att_true_3d={tot_att}/{tot_emit} ({:.2}%)",
            100.0 * (tot_f as f64) / (tot_t.max(1) as f64),
            100.0 * (tot_att as f64) / (tot_emit.max(1) as f64),
        );
        (tot_f, tot_t, tot_att, tot_emit)
    };

    let (base_f, base_t, _ba, _be) = run_sweep(
        "bmr17769_sparse_default_tol",
        &bmr17769,
        &tol_def,
        &sparse_hnca_sim_cfg,
    );
    let (match_f, _mt, match_a, match_e) = run_sweep(
        "bmr17769_sparse_matched_tol_0.064_0.64",
        &bmr17769,
        &tol_matched,
        &sparse_hnca_sim_cfg,
    );
    let (p0_f, _p0t, _p0a, _p0e) = run_sweep(
        "bmr17769_sparse_p_missing_0_default_tol",
        &bmr17769,
        &tol_def,
        &|seed| SimConfig {
            p_missing_peak: 0.0,
            ..sparse_hnca_sim_cfg(seed)
        },
    );
    let (n0_f, _n0t, _n0a, _n0e) = run_sweep(
        "bmr17769_sparse_zero_hn_noise_default_tol",
        &bmr17769,
        &tol_def,
        &|seed| SimConfig {
            noise_h: 0.0,
            noise_n: 0.0,
            ..sparse_hnca_sim_cfg(seed)
        },
    );
    let (def_noise_f, _dnt, _dna, _dne) = run_sweep(
        "bmr17769_sparse_sim_default_noise_0.008_0.06",
        &bmr17769,
        &tol_def,
        &|seed| SimConfig {
            noise_h: 0.008,
            noise_n: 0.06,
            noise_c: 0.04,
            ..sparse_hnca_sim_cfg(seed)
        },
    );
    let (no_spur_f, _nst, _nsa, _nse) =
        run_sweep("bmr17769_sparse_spurious_0", &bmr17769, &tol_def, &|seed| {
            SimConfig {
                spurious_rate: 0.0,
                ..sparse_hnca_sim_cfg(seed)
            }
        });
    let (real_f, _rt, _ra, _re) = run_sweep(
        "bmr17769_realistic_bruker_5spec",
        &bmr17769,
        &tol_def,
        &|seed| SimConfig {
            seed,
            ..SimConfig::realistic_bruker()
        },
    );
    let (syn_base_f, syn_base_t, _, _) = run_sweep(
        "synthetic_ubq_sparse_default_tol",
        &synth_ubq,
        &tol_def,
        &sparse_hnca_sim_cfg,
    );
    let (syn_match_f, _, _, _) = run_sweep(
        "synthetic_ubq_sparse_matched_tol_0.064_0.64",
        &synth_ubq,
        &tol_matched,
        &sparse_hnca_sim_cfg,
    );
    let (syn_real_f, _, _, _) = run_sweep(
        "synthetic_ubq_realistic_bruker_5spec",
        &synth_ubq,
        &tol_def,
        &|seed| SimConfig {
            seed,
            ..SimConfig::realistic_bruker()
        },
    );

    // Confirm attachment-ellipse mismatch is the dominant driver of sparse HNCA `FORBID` cells:
    // widening `(tol.h, tol.n)` from `(0.03, 0.30)` to `(0.064, 0.64)` drops true-cell FORBIDs
    // by > 5x on both fixtures and restores > 95% true-like HNCA peak attachment.
    // Note: `spurious_rate = 0.0` shares the single `rng` stream in `simulate.rs` with true peak
    // draws, so its count shifts slightly (90 vs 86) even though `has_excess_roots = false` and
    // `forbid_ca_less_only = 0` in both.
    assert!(base_f * 5 > base_t);
    assert!(match_f * 5 < base_f);
    assert!(syn_match_f * 5 < syn_base_f);
    assert!(match_a * 100 >= match_e * 95);
    assert!(
        p0_f > n0_f,
        "attachment miss alone should exceed missing-peak-only loss"
    );
    assert!(def_noise_f < base_f);
    assert!(
        no_spur_f * 5 > base_t,
        "zero spurious roots still leave >20% FORBID via zero_carbons"
    );
    assert!(
        real_f < 20 && syn_real_f < 20,
        "5-spectrum realistic_bruker should stay well below sparse HNCA"
    );
    assert!(real_f * 3 < base_f && syn_real_f * 3 < syn_base_f);
    assert!(syn_base_f * 5 > syn_base_t);
}
