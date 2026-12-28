//! Integration tests for Phase 39 `W1`, `W2`, Stage 3 guided search (Faulon 1996),
//! Stage 4 Phase 38 elucidation loop integration, and realistic-noise survival.

use std::collections::{BTreeSet, VecDeque};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use nmr_core::chem_analyt::elucidation::{
    run_elucidation_loop, simulate_candidate_spectra, validate_candidate_smiles,
    ElucidationLoopSession, ForwardSimulationConfig, ObservedSpectra, ScoringConfig,
    SuggestionConfig,
};
use nmr_core::chem_analyt::structure_gen::{
    generate_structures, parse_molecular_formula, AtomConstraint, CarbonMultiplicityConstraint,
    CorrelationKind, CorrelationLink, Formula, GeneratedStructure, SearchStatus,
    StructureGenConfig, StructureGenConstraints, DEFAULT_INTERACTIVE_MAX_CANDIDATES,
    DEFAULT_INTERACTIVE_MAX_NODES,
};
use nmr_core::chem_analyt::structure_gen_guided::{
    generate_structures_auto, generate_structures_guided, result_contains_smiles,
    run_de_novo_elucidation, select_top_candidates_by_nmr, DeNovoElucidationConfig,
    GuidedSearchConfig,
};
use nmr_core::chem_analyt::AnalytMol;

/// Independently derives constraints from explicit-H BFS on `smiles`.
/// When `open_hetero_h == true`, heteroatom (`O`/`N`/`S`) H counts are left completely open
/// (`0..=valence`) to mirror real-world NMR data where exchangeable protons are unobserved.
fn constraints_from_smiles_ex(
    smiles: &str,
    open_hetero_h: bool,
) -> (Formula, StructureGenConstraints) {
    let mol = AnalytMol::from_smiles(smiles).unwrap();
    let n = mol.atoms.len();
    let mut h_owners = Vec::new();
    let mut atom_constraints = Vec::with_capacity(n);
    let mut counts: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    let mut h_total = 0usize;

    for (i, a) in mol.atoms.iter().enumerate() {
        *counts.entry(a.element.clone()).or_insert(0) += 1;
        let val: u8 = match a.element.as_str() {
            "C" | "Si" => 4,
            "N" | "P" | "B" => 3,
            "O" | "S" => 2,
            "F" | "Cl" | "Br" | "I" => 1,
            other => panic!("unsupported element {other}"),
        };
        let h = val - mol.bond_order_sum(i);
        h_total += h as usize;
        for _ in 0..h {
            h_owners.push(i);
        }
        let is_exch = matches!(a.element.as_str(), "O" | "N" | "S") && h >= 1;
        let mut ac = if a.element == "C" {
            let mult = match h {
                0 => CarbonMultiplicityConstraint::C,
                1 => CarbonMultiplicityConstraint::CH,
                2 => CarbonMultiplicityConstraint::CH2,
                _ => CarbonMultiplicityConstraint::CH3,
            };
            AtomConstraint::carbon(i, mult)
        } else if open_hetero_h {
            AtomConstraint::hetero(i, &a.element)
        } else {
            AtomConstraint::hetero(i, &a.element).with_exact_h(h)
        };
        ac.exchangeable = if open_hetero_h {
            matches!(a.element.as_str(), "O" | "N" | "S")
        } else {
            is_exch
        };
        atom_constraints.push(ac);
    }

    let mut f_str = String::new();
    if let Some(&c) = counts.get("C") {
        f_str.push('C');
        if c > 1 {
            f_str.push_str(&c.to_string());
        }
        if h_total > 0 {
            f_str.push('H');
            if h_total > 1 {
                f_str.push_str(&h_total.to_string());
            }
        }
        for (el, &cnt) in &counts {
            if el != "C" {
                f_str.push_str(el);
                if cnt > 1 {
                    f_str.push_str(&cnt.to_string());
                }
            }
        }
    }
    let formula = parse_molecular_formula(&f_str).unwrap();

    let total_v = n + h_owners.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); total_v];
    for b in &mol.bonds {
        adj[b.a].push(b.b);
        adj[b.b].push(b.a);
    }
    for (hi, &parent) in h_owners.iter().enumerate() {
        let h_node = n + hi;
        adj[parent].push(h_node);
        adj[h_node].push(parent);
    }
    let bfs = |src: usize| {
        let mut d = vec![usize::MAX; total_v];
        let mut q = VecDeque::new();
        d[src] = 0;
        q.push_back(src);
        while let Some(u) = q.pop_front() {
            for &v in &adj[u] {
                if d[v] == usize::MAX {
                    d[v] = d[u] + 1;
                    q.push_back(v);
                }
            }
        }
        d
    };

    let mut correlations = Vec::new();
    let mut seen_hsqc = BTreeSet::new();
    let mut seen_cosy = BTreeSet::new();
    let mut seen_hmbc = BTreeSet::new();

    for (hi, &owner) in h_owners.iter().enumerate() {
        if matches!(mol.atoms[owner].element.as_str(), "O" | "N" | "S") {
            continue;
        }
        let d = bfs(n + hi);
        for (c, &dc) in d.iter().enumerate().take(n) {
            if dc == 1 && mol.atoms[c].element == "C" && seen_hsqc.insert(c) {
                correlations.push(CorrelationLink::new(
                    CorrelationKind::Hsqc,
                    vec![c],
                    vec![c],
                ));
            }
            if (dc == 2 || dc == 3) && mol.atoms[c].element == "C" && seen_hmbc.insert((owner, c)) {
                correlations.push(CorrelationLink::new(
                    CorrelationKind::Hmbc,
                    vec![owner],
                    vec![c],
                ));
            }
        }
        for (hj, &other) in h_owners.iter().enumerate() {
            if hj == hi || owner == other {
                continue;
            }
            if matches!(mol.atoms[other].element.as_str(), "O" | "N" | "S") {
                continue;
            }
            if d[n + hj] == 3 {
                let pair = (owner.min(other), owner.max(other));
                if seen_cosy.insert(pair) {
                    correlations.push(CorrelationLink::new(
                        CorrelationKind::Cosy,
                        vec![pair.0],
                        vec![pair.1],
                    ));
                }
            }
        }
    }

    (
        formula,
        StructureGenConstraints {
            atom_constraints,
            correlations,
            required_fragments: Vec::new(),
            forbidden_fragments: Vec::new(),
        },
    )
}

#[test]
fn w1_truncated_violation_counts_flagged_upper_bounds() {
    let (formula, constraints) = constraints_from_smiles_ex("CC(O)C1CC1", true);

    // Exhaustive run: violations are exact global minima.
    let ex_res = generate_structures(
        &formula,
        &constraints,
        &StructureGenConfig {
            max_candidates: 5_000,
            max_hmbc_violations: 1,
            max_cosy_violations: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(ex_res.status, SearchStatus::Exhaustive);
    assert!(!ex_res.violations_are_upper_bounds);

    // Truncated run: must flag upper bounds and emit an explicit warning.
    let tr_res = generate_structures(
        &formula,
        &constraints,
        &StructureGenConfig {
            max_candidates: 3,
            max_hmbc_violations: 1,
            max_cosy_violations: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(tr_res.status, SearchStatus::StoppedAtCandidateLimit);
    assert!(tr_res.violations_are_upper_bounds);
    assert!(tr_res.warnings.iter().any(|w| w.contains("upper bounds")));
}

#[test]
fn stage3_determinism_and_cancel_honest_status() {
    let (f, c) = constraints_from_smiles_ex("CC(=O)Oc1ccccc1C(=O)O", true);
    let cfg = StructureGenConfig {
        seed: 42,
        max_candidates: 20,
        max_exhaustive_heavy_atoms: None,
        ..Default::default()
    };
    let gcfg = GuidedSearchConfig {
        num_restarts: 4,
        steps_per_restart: 800,
        ..Default::default()
    };
    let r1 = generate_structures_guided(&f, &c, &cfg, &gcfg).unwrap();
    let r2 = generate_structures_guided(&f, &c, &cfg, &gcfg).unwrap();
    assert_ne!(r1.status, SearchStatus::Exhaustive);
    assert!(r1.violations_are_upper_bounds);
    let k1: Vec<&str> = r1
        .structures
        .iter()
        .map(|s| s.canonical_key.as_str())
        .collect();
    let k2: Vec<&str> = r2
        .structures
        .iter()
        .map(|s| s.canonical_key.as_str())
        .collect();
    assert_eq!(k1, k2);

    let flag = Arc::new(AtomicBool::new(true));
    let r_cancel = generate_structures_guided(
        &f,
        &c,
        &StructureGenConfig {
            cancel: Some(flag),
            ..cfg
        },
        &gcfg,
    )
    .unwrap();
    assert_eq!(r_cancel.status, SearchStatus::Cancelled);
}

#[test]
fn stage4_de_novo_elucidation_loop_integration() {
    // 2-butanone (Stage 2 path)
    let smi = "CC(=O)CC";
    let (formula, constraints) = constraints_from_smiles_ex(smi, true);
    let val_cand = validate_candidate_smiles(smi, None).unwrap();
    let sim =
        simulate_candidate_spectra(&val_cand, &ForwardSimulationConfig::default(), None).unwrap();
    let obs = ObservedSpectra {
        h1_ppm: Some(sim.h1_peaks.iter().map(|s| s.shift_ppm).collect()),
        c13_ppm: Some(sim.c13_peaks.iter().map(|s| s.shift_ppm).collect()),
        h1_peaks: None,
        c13_peaks: None,
        hsqc: None,
        hmbc: None,
        cosy: None,
        noesy: None,
        roesy: None,
    };
    let res = run_de_novo_elucidation(
        &formula,
        &constraints,
        &StructureGenConfig::default(),
        &obs,
        Some("CDCl3"),
        &DeNovoElucidationConfig {
            max_rank_candidates: 16,
            run_regioisomer_expansion: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!res.used_guided_search);
    assert!(result_contains_smiles(&res.generation, smi));
    assert!(!res.elucidation.ranked_candidates.is_empty());
}

#[test]
fn v2_absurd_large_formula_rejected_cleanly() {
    for bad in ["C99999999H4", "C300H602", "C1000000000000000H2"] {
        assert!(
            parse_molecular_formula(bad).is_err(),
            "expected clean error for {bad}"
        );
    }
}

#[test]
fn v4_default_regioisomer_expansion_keeps_true_structure() {
    // Default DeNovoElucidationConfig has run_regioisomer_expansion = true.
    let smi = "CC(=O)CC";
    let (formula, constraints) = constraints_from_smiles_ex(smi, true);
    let val_cand = validate_candidate_smiles(smi, None).unwrap();
    let sim =
        simulate_candidate_spectra(&val_cand, &ForwardSimulationConfig::default(), None).unwrap();
    let obs = ObservedSpectra {
        h1_ppm: Some(sim.h1_peaks.iter().map(|s| s.shift_ppm).collect()),
        c13_ppm: Some(sim.c13_peaks.iter().map(|s| s.shift_ppm).collect()),
        h1_peaks: None,
        c13_peaks: None,
        hsqc: None,
        hmbc: None,
        cosy: None,
        noesy: None,
        roesy: None,
    };
    let default_cfg = DeNovoElucidationConfig::default();
    assert!(default_cfg.run_regioisomer_expansion);
    let res = run_de_novo_elucidation(
        &formula,
        &constraints,
        &StructureGenConfig::default(),
        &obs,
        Some("CDCl3"),
        &default_cfg,
    )
    .unwrap();
    assert!(res.expansion.is_some());
    let top = &res.elucidation.ranked_candidates[0];
    let top_mol = AnalytMol::from_smiles(&top.smiles).unwrap();
    let true_mol = AnalytMol::from_smiles(smi).unwrap();
    assert_eq!(
        top_mol.to_smiles(),
        true_mol.to_smiles(),
        "default expansion lost true rank-1 structure (got {})",
        top.smiles
    );
}

#[test]
fn v8_guided_search_reports_search_budget_completed() {
    let (formula, constraints) = constraints_from_smiles_ex("CCCC", true);
    let cfg = StructureGenConfig {
        seed: 42,
        max_candidates: 500,
        max_nodes: None,
        max_time_ms: None,
        max_exhaustive_heavy_atoms: None,
        ..Default::default()
    };
    let gcfg = GuidedSearchConfig {
        num_restarts: 2,
        steps_per_restart: 50,
        ..Default::default()
    };
    let res = generate_structures_guided(&formula, &constraints, &cfg, &gcfg).unwrap();
    assert_eq!(res.status, SearchStatus::SearchBudgetCompleted);
}

#[test]
fn u1_select_top_candidates_by_nmr_never_drops_truth_above_cap() {
    // Construct a 600-candidate pool where 599 decoys have lexicographically earlier
    // canonical keys than the true structure (`CCOC(=O)C`), reproducing the R5 U1 bug.
    let truth_smi = "CCOC(=O)C";
    let truth_val = validate_candidate_smiles(truth_smi, None).unwrap();
    let sim_cfg = ForwardSimulationConfig::default();
    let truth_sim = simulate_candidate_spectra(&truth_val, &sim_cfg, None).unwrap();
    let observed = ObservedSpectra {
        h1_ppm: Some(truth_sim.h1_peaks.iter().map(|p| p.shift_ppm).collect()),
        c13_ppm: Some(truth_sim.c13_peaks.iter().map(|p| p.shift_ppm).collect()),
        ..Default::default()
    };

    let decoy_mol = AnalytMol::from_smiles("CCCC(=O)O").unwrap();
    let truth_mol = AnalytMol::from_smiles(truth_smi).unwrap();
    let mut pool = Vec::with_capacity(600);
    for i in 0..599usize {
        pool.push(GeneratedStructure {
            mol: decoy_mol.clone(),
            smiles: "CCCC(=O)O".to_string(),
            canonical_key: format!("0000{i:04}"),
            hmbc_violations: 0,
            cosy_violations: 0,
            warnings: Vec::new(),
        });
    }
    pool.push(GeneratedStructure {
        mol: truth_mol,
        smiles: truth_smi.to_string(),
        canonical_key: "zzzz9999".to_string(),
        hmbc_violations: 0,
        cosy_violations: 0,
        warnings: Vec::new(),
    });

    let selected = select_top_candidates_by_nmr(
        &pool,
        500,
        &observed,
        None,
        &sim_cfg,
        &ScoringConfig::default(),
    );
    assert_eq!(selected.len(), 500);
    assert_eq!(
        selected[0], truth_smi,
        "U1: data-driven selection must retain and rank truth #1 above 599 earlier-key decoys"
    );
}

#[test]
fn u2_intra_restart_step_slicing_and_large_formula_warning() {
    use nmr_core::chem_analyt::structure_gen_guided::GuidedSearchSession;

    // Verify intra-restart step slicing pauses cleanly mid-restart on C20H30O2.
    let f20 = parse_molecular_formula("C20H30O2").unwrap();
    let cfg = StructureGenConfig {
        seed: 42,
        max_candidates: 20,
        max_nodes: Some(500),
        ..Default::default()
    };
    let gcfg = GuidedSearchConfig {
        num_restarts: 4,
        steps_per_restart: 200,
        ..Default::default()
    };
    let mut sess =
        GuidedSearchSession::new(&f20, &StructureGenConstraints::default(), &cfg, &gcfg).unwrap();
    let done1 = sess.step_steps(25);
    assert!(!done1, "expected mid-restart pause after 25 steps");
    let (restarts_done, _, _, nodes) = sess.progress();
    assert_eq!(restarts_done, 1, "should still be inside restart 1");
    assert_eq!(nodes, 25, "must execute at most 25 steps in the slice");
    while !sess.step_steps(100) {}
    let res = sess.finish();
    assert!(matches!(
        res.status,
        SearchStatus::SearchBudgetCompleted | SearchStatus::StoppedAtNodeLimit
    ));

    // Verify >40 heavy atoms emits an explicit runtime-expectation warning.
    let f45 = parse_molecular_formula("C45H92").unwrap();
    let warn_sess =
        GuidedSearchSession::new(&f45, &StructureGenConstraints::default(), &cfg, &gcfg).unwrap();
    let warn_res = warn_sess.finish();
    assert!(
        warn_res
            .warnings
            .iter()
            .any(|w| w.contains("large formula")),
        "expected large-formula warning for C45H92, got {:?}",
        warn_res.warnings
    );
}

#[test]
fn u2_elucidation_loop_session_incremental_and_partial_snapshot() {
    let candidates = vec![
        "CCOC(=O)C".to_string(),
        "CCC(=O)OC".to_string(),
        "CCCC(=O)O".to_string(),
    ];
    let truth_val = validate_candidate_smiles("CCOC(=O)C", None).unwrap();
    let sim_cfg = ForwardSimulationConfig::default();
    let truth_sim = simulate_candidate_spectra(&truth_val, &sim_cfg, None).unwrap();
    let observed = ObservedSpectra {
        h1_ppm: Some(truth_sim.h1_peaks.iter().map(|p| p.shift_ppm).collect()),
        c13_ppm: Some(truth_sim.c13_peaks.iter().map(|p| p.shift_ppm).collect()),
        ..Default::default()
    };
    let score_cfg = ScoringConfig::default();
    let sug_cfg = SuggestionConfig::default();

    let mut sess = ElucidationLoopSession::new(
        &candidates,
        &observed,
        None,
        &sim_cfg,
        &score_cfg,
        &sug_cfg,
        None,
    )
    .unwrap();
    assert!(!sess.step(1).unwrap());
    assert_eq!(sess.progress(), (1, 3, 1));
    let partial = sess.finalize_snapshot().unwrap();
    assert_eq!(partial.ranked_candidates.len(), 1);
    assert!((partial.ranked_candidates[0].posterior_prob - 1.0).abs() < 1e-6);

    while !sess.step(1).unwrap() {}
    let inc = sess.finish().unwrap();
    let sync = run_elucidation_loop(
        &candidates,
        &observed,
        None,
        &sim_cfg,
        &score_cfg,
        &sug_cfg,
        None,
    )
    .unwrap();
    assert_eq!(inc.ranked_candidates.len(), sync.ranked_candidates.len());
    assert_eq!(
        inc.ranked_candidates[0].canonical_smiles,
        sync.ranked_candidates[0].canonical_smiles
    );
    assert!((inc.top_candidate_posterior - sync.top_candidate_posterior).abs() < 1e-12);
}

#[test]
fn u3_shared_interactive_defaults_and_exhaustive_refusal_message() {
    assert_eq!(DEFAULT_INTERACTIVE_MAX_CANDIDATES, 500);
    assert_eq!(DEFAULT_INTERACTIVE_MAX_NODES, 500_000);
    let f = parse_molecular_formula("C13H18O2").unwrap();
    let err = generate_structures(
        &f,
        &StructureGenConstraints::default(),
        &StructureGenConfig::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("--mode guided"),
        "expected refusal mentioning --mode guided, got: {err}"
    );
}

#[test]
#[ignore = "slow Stage 3 recovery & W2 panel sweep; run with -- --ignored --nocapture"]
fn stage3_w2_panel_and_open_hetero_h_recovery() {
    let panel = [
        ("vanillin", "COc1cc(C=O)ccc1O"),
        ("caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
        ("aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
        ("paracetamol", "CC(=O)Nc1ccc(O)cc1"),
        ("benzocaine", "CCOC(=O)c1ccc(N)cc1"),
        ("quinoline", "c1ccc2ncccc2c1"),
        ("azulene", "c1ccc2cccc2cc1"),
        ("ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"),
        ("menthol", "CC(C)C1CCC(C)CC1O"),
        ("camphor", "CC1(C)C2CCC1(C)C(=O)C2"),
        ("limonene", "CC1=CCC(C(=C)C)CC1"),
    ];
    let guided_cfg = GuidedSearchConfig {
        num_restarts: 64,
        steps_per_restart: 8_000,
        ..Default::default()
    };
    let cfg = StructureGenConfig {
        seed: 42,
        max_candidates: 5_000,
        max_time_ms: Some(30_000),
        max_hmbc_violations: 1,
        max_cosy_violations: 0,
        max_exhaustive_heavy_atoms: Some(8),
        exclude_strained_cages: false,
        cancel: None,
        ..Default::default()
    };

    for open_h in [false, true] {
        let assumption = if open_h {
            "open_hetero_h"
        } else {
            "exact_hetero_h"
        };
        let mut found_cnt = 0usize;
        for &(name, smi) in &panel {
            let (formula, constraints) = constraints_from_smiles_ex(smi, open_h);
            let (res, used_guided) =
                generate_structures_auto(&formula, &constraints, &cfg, &guided_cfg).unwrap();
            let found = result_contains_smiles(&res, smi);
            if found {
                found_cnt += 1;
            }
            println!(
                "STAGE3_W2 assumption={assumption} {name} guided={used_guided} found={found} count={} status={:?} upper_bounds={} nodes={} ms={:.1}",
                res.structures.len(),
                res.status,
                res.violations_are_upper_bounds,
                res.nodes_explored,
                res.elapsed_ms
            );
        }
        println!(
            "STAGE3_W2_SUMMARY assumption={assumption} found={found_cnt}/{}",
            panel.len()
        );
    }
}

#[test]
#[ignore = "slow realistic noise survival sweep; run with -- --ignored --nocapture"]
fn stage3_realistic_noise_survival_rate() {
    let molecules = [
        ("butane", "CCCC"),
        ("isobutane", "CC(C)C"),
        ("2-butanone", "CC(=O)CC"),
        ("1-propanol", "CCCO"),
        ("methyl_acetate", "CC(=O)OC"),
        ("propionic_acid", "CCC(=O)O"),
        ("toluene", "Cc1ccccc1"),
        ("2-chlorobutane", "CC(Cl)CC"),
        ("menthol", "CC(C)C1CCC(C)CC1O"),
        ("limonene", "CC1=CCC(C(=C)C)CC1"),
    ];
    let guided_cfg = GuidedSearchConfig {
        num_restarts: 24,
        steps_per_restart: 4_000,
        ..Default::default()
    };
    let mut survived = 0usize;
    let total = molecules.len();
    for (idx, &(name, smi)) in molecules.iter().enumerate() {
        let (formula, mut constraints) = constraints_from_smiles_ex(smi, true);
        // Drop 25% of correlations deterministically (missing cross-peaks).
        let mut kept = Vec::new();
        for (ci, link) in constraints.correlations.into_iter().enumerate() {
            if ci % 4 != 0 {
                kept.push(link);
            }
        }
        constraints.correlations = kept;
        // Inject one spurious 4J HMBC link if molecule has >= 4 atoms at heavy dist == 3.
        let mol = AnalytMol::from_smiles(smi).unwrap();
        let n = mol.atoms.len();
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for b in &mol.bonds {
            adj[b.a].push(b.b);
            adj[b.b].push(b.a);
        }
        let mut injected = false;
        'find4j: for src in 0..n {
            if mol.atoms[src].element != "C" {
                continue;
            }
            let mut d = vec![usize::MAX; n];
            let mut q = VecDeque::new();
            d[src] = 0;
            q.push_back(src);
            while let Some(u) = q.pop_front() {
                for &v in &adj[u] {
                    if d[v] == usize::MAX {
                        d[v] = d[u] + 1;
                        q.push_back(v);
                    }
                }
            }
            for (dst, &dd) in d.iter().enumerate() {
                if dd == 3 && mol.atoms[dst].element == "C" {
                    constraints.correlations.push(
                        CorrelationLink::new(CorrelationKind::Hmbc, vec![src], vec![dst])
                            .with_label("noise_4J"),
                    );
                    injected = true;
                    break 'find4j;
                }
            }
        }
        let cfg = StructureGenConfig {
            seed: 42 + idx as u64,
            max_candidates: 5_000,
            max_time_ms: Some(15_000),
            max_hmbc_violations: 1,
            max_cosy_violations: 0,
            max_exhaustive_heavy_atoms: Some(8),
            ..Default::default()
        };
        let (res, used_guided) =
            generate_structures_auto(&formula, &constraints, &cfg, &guided_cfg).unwrap();
        let ok = result_contains_smiles(&res, smi);
        if ok {
            survived += 1;
        }
        println!(
            "NOISE_SURVIVAL {name} open_hetero_h=true injected_4j={injected} guided={used_guided} survived={ok} count={} status={:?}",
            res.structures.len(),
            res.status
        );
    }
    println!(
        "NOISE_SURVIVAL_SUMMARY survived={survived}/{total} ({:.1}%)",
        100.0 * survived as f64 / total as f64
    );
    assert!(survived >= 8, "expected >= 8/10 noise survival");
}

#[test]
#[ignore = "runs frozen unseen measured-data benchmark from data/private/p39_eval/ (git-ignored)"]
fn p39_frozen_unseen_12_measured_benchmark() {
    let path = std::path::Path::new("../../data/private/p39_eval/frozen_unseen_12.jsonl");
    let raw = std::fs::read_to_string(path)
        .expect("missing data/private/p39_eval/frozen_unseen_12.jsonl");
    let mut by_ha: std::collections::BTreeMap<usize, (usize, usize, usize, usize, f64)> =
        std::collections::BTreeMap::new();
    let cfg = StructureGenConfig {
        seed: 42,
        max_candidates: 500,
        max_time_ms: Some(15_000),
        max_hmbc_violations: 1,
        max_cosy_violations: 0,
        max_exhaustive_heavy_atoms: Some(8),
        exclude_strained_cages: false,
        ..Default::default()
    };
    let de_novo_cfg = DeNovoElucidationConfig {
        max_rank_candidates: 500,
        run_regioisomer_expansion: false,
        guided_config: GuidedSearchConfig {
            num_restarts: 48,
            steps_per_restart: 5_000,
            ..Default::default()
        },
        ..Default::default()
    };
    println!("FROZEN_UNSEEN_12 real_1d_data=true real_2d_data=false simulated_2d_peaks=true assumption=open_hetero_h");
    for line in raw.lines().filter(|l| !l.trim().is_empty()) {
        let row: serde_json::Value = serde_json::from_str(line).unwrap();
        let smi = row["smiles"].as_str().unwrap();
        let ha = row["heavy_atoms"].as_u64().unwrap() as usize;
        let solv = row["solvent"].as_str().unwrap_or("CDCl3");
        let c13_ppm: Vec<f64> = row["c13_ppm"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_f64())
            .collect();
        let h1_ppm: Vec<f64> = row["h1_ppm"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_f64())
            .collect();

        let (formula, constraints) = constraints_from_smiles_ex(smi, true);
        let obs = ObservedSpectra {
            h1_ppm: Some(h1_ppm),
            c13_ppm: Some(c13_ppm),
            h1_peaks: None,
            c13_peaks: None,
            hsqc: None,
            hmbc: None,
            cosy: None,
            noesy: None,
            roesy: None,
        };
        let t0 = std::time::Instant::now();
        let res =
            run_de_novo_elucidation(&formula, &constraints, &cfg, &obs, Some(solv), &de_novo_cfg)
                .unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let gen_ok = result_contains_smiles(&res.generation, smi);

        let rank_pos = res
            .elucidation
            .ranked_candidates
            .iter()
            .position(|c| {
                let single = nmr_core::chem_analyt::structure_gen::StructureGenResult {
                    formula: String::new(),
                    status: SearchStatus::Exhaustive,
                    structures: res
                        .generation
                        .structures
                        .iter()
                        .filter(|s| s.smiles == c.smiles)
                        .take(1)
                        .cloned()
                        .collect(),
                    nodes_explored: 0,
                    nodes_pruned: 0,
                    duplicates_rejected: 0,
                    elapsed_ms: 0.0,
                    violations_are_upper_bounds: false,
                    warnings: Vec::new(),
                };
                if !single.structures.is_empty() {
                    result_contains_smiles(&single, smi)
                } else {
                    c.smiles == smi
                }
            })
            .map(|i| i + 1);
        let top1 = rank_pos == Some(1);
        let top5 = rank_pos.is_some_and(|r| r <= 5);
        let entry = by_ha.entry(ha).or_insert((0, 0, 0, 0, 0.0));
        entry.0 += 1;
        if gen_ok {
            entry.1 += 1;
        }
        if top1 {
            entry.2 += 1;
        }
        if top5 {
            entry.3 += 1;
        }
        entry.4 += ms;
        println!(
            "FROZEN ha={ha} smi={smi} gen={gen_ok} rank={:?} top1={top1} top5={top5} n_gen={} n_ranked={} status={:?} ms={ms:.1}",
            rank_pos,
            res.generation.structures.len(),
            res.elucidation.ranked_candidates.len(),
            res.generation.status
        );
    }
    for (ha, (n, gen, t1, t5, tot_ms)) in by_ha {
        println!(
            "FROZEN_BUCKET ha={ha} n={n} generated={gen}/{n} top1={t1}/{n} top5={t5}/{n} mean_ms={:.1}",
            tot_ms / n.max(1) as f64
        );
    }
}
