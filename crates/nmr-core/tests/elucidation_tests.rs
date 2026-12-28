//! Integration tests for `nmr_core::chem_analyt::elucidation` and additive
//! `EvidenceGraph` wiring (`T35.2`, `docs/specs/29-agentic-structure-elucidation.md`).

use std::collections::BTreeMap;

use nmr_core::chem_analyt::elucidation::{
    hungarian_optimal_match, normalize_candidate_posteriors, run_elucidation_loop,
    score_candidate_against_experiment, simulate_candidate_spectra, suggest_next_2d_experiments,
    validate_candidate_smiles, CandidateValidationSpec, ElucidationError,
    ElucidationExperimentKind, ForwardSimulationConfig, ObservedCrossPeak2D, ObservedSpectra,
    ScoringConfig, SuggestionConfig, ThroughSpaceContact,
};
use nmr_core::evidence_graph::{
    EvidenceGraph, EvidenceNucleus, ExperimentKind, ResonanceEntity, SpectralAnchor,
    SpectralObservation,
};

fn build_observed_from_sim(
    smiles: &str,
    sim_cfg: &ForwardSimulationConfig,
    h1_offset: f64,
    c13_offset: f64,
    include_2d: bool,
) -> ObservedSpectra {
    let val = validate_candidate_smiles(smiles, None).expect("fixture SMILES must be valid");
    let sim = simulate_candidate_spectra(&val, sim_cfg, None).expect("simulation must succeed");
    let mut obs = ObservedSpectra {
        h1_ppm: Some(
            sim.h1_peaks
                .iter()
                .enumerate()
                .map(|(i, p)| p.shift_ppm + if i % 2 == 0 { h1_offset } else { -h1_offset })
                .collect(),
        ),
        c13_ppm: Some(
            sim.c13_peaks
                .iter()
                .enumerate()
                .map(|(i, p)| p.shift_ppm + if i % 2 == 0 { c13_offset } else { -c13_offset })
                .collect(),
        ),
        ..Default::default()
    };
    if include_2d {
        obs.hsqc = Some(
            sim.hsqc_peaks
                .iter()
                .map(|p| ObservedCrossPeak2D {
                    f2_ppm: p.f2_ppm + h1_offset,
                    f1_ppm: p.f1_ppm + c13_offset,
                    carbon_type: None,
                })
                .collect(),
        );
        obs.hmbc = Some(
            sim.hmbc_peaks
                .iter()
                .map(|p| ObservedCrossPeak2D {
                    f2_ppm: p.f2_ppm + h1_offset,
                    f1_ppm: p.f1_ppm + c13_offset,
                    carbon_type: None,
                })
                .collect(),
        );
        obs.cosy = Some(
            sim.cosy_peaks
                .iter()
                .map(|p| ObservedCrossPeak2D {
                    f2_ppm: p.f2_ppm + h1_offset,
                    f1_ppm: p.f1_ppm - h1_offset,
                    carbon_type: None,
                })
                .collect(),
        );
    }
    obs
}

#[test]
fn valence_validation_rejects_hypervalent_neutral_atoms_and_bad_smiles() {
    for bad in [
        "CC(C)(C)(C)C", // neutral C valence 5
        "CN(C)(C)C",    // neutral N valence 4
        "CO(C)(C)",     // neutral O valence 3
        "O=O=O",        // neutral O valence 4
        "C(=O)(=O)=O",  // neutral C valence 6
    ] {
        let err = match validate_candidate_smiles(bad, None) {
            Err(e) => e,
            Ok(_) => panic!("{bad} must be rejected as hypervalent"),
        };
        assert!(
            matches!(err, ElucidationError::ValenceViolation { .. }),
            "expected ValenceViolation for {bad}, got {err:?}"
        );
    }

    assert!(matches!(
        validate_candidate_smiles("", None),
        Err(ElucidationError::EmptySmiles)
    ));
    assert!(matches!(
        validate_candidate_smiles("   ", None),
        Err(ElucidationError::EmptySmiles)
    ));
    assert!(matches!(
        validate_candidate_smiles("C(C(C", None),
        Err(ElucidationError::ParseError { .. })
    ));

    // Valid closed-shell neutral, aromatic, and formally charged species pass cleanly.
    for good in [
        "CCO",
        "COC",
        "Cc1ccccc1",
        "c1ccncc1",
        "c1cc[nH]c1",
        "c1ccoc1",
        "C[N+](=O)[O-]",
        "C[N+](C)(C)C",
        "CS(=O)(=O)C",
        "C(O)(O)(O)(O)",
    ] {
        let ok = validate_candidate_smiles(good, None)
            .unwrap_or_else(|e| panic!("valid molecule {good} must pass validation: {e}"));
        assert!(ok.exact_mass_da > 0.0 && ok.rdbe >= 0.0);
    }
}

#[test]
fn formula_and_exact_mass_validation() {
    let spec = CandidateValidationSpec {
        expected_formula: Some("C2H6O".to_string()),
        expected_exact_mass_da: Some(46.041_865),
        exact_mass_tol_da: Some(0.002),
        require_neutral: true,
    };

    let eth = validate_candidate_smiles("CCO", Some(&spec)).expect("ethanol matches C2H6O");
    assert_eq!(eth.formula, "C2H6O");
    assert!((eth.rdbe - 0.0).abs() < 1e-9);

    let mismatch = validate_candidate_smiles("CCCO", Some(&spec)).unwrap_err();
    assert!(matches!(mismatch, ElucidationError::FormulaMismatch { .. }));

    let mass_spec = CandidateValidationSpec {
        expected_formula: None,
        expected_exact_mass_da: Some(46.000),
        exact_mass_tol_da: Some(0.005),
        require_neutral: false,
    };
    let mass_err = validate_candidate_smiles("CCO", Some(&mass_spec)).unwrap_err();
    assert!(matches!(
        mass_err,
        ElucidationError::ExactMassMismatch { .. }
    ));

    let charge_err = validate_candidate_smiles("C[N+](C)(C)C", Some(&spec)).unwrap_err();
    assert!(matches!(charge_err, ElucidationError::InvalidInput { .. }));
}

#[test]
fn hungarian_optimal_match_beats_greedy_trap_and_matches_brute_force() {
    // Classic greedy trap: greedy picks (0,0)=0.1 then forced (1,1)=10.0 (sum 10.1),
    // while optimal Hungarian picks (0,1)=1.0 and (1,0)=1.1 (sum 2.1).
    let cost = vec![vec![0.1, 1.0], vec![1.1, 10.0]];
    let res = hungarian_optimal_match(&cost, 2, 50.0, 50.0).expect("Hungarian must succeed");
    assert_eq!(res.matched_pairs.len(), 2);
    assert!(res.missing_pred_indices.is_empty());
    assert!(res.spurious_obs_indices.is_empty());
    assert!((res.total_cost - 2.1).abs() < 1e-12);

    // When match cost exceeds missing + spurious penalty, leaving both unmatched wins.
    let bad_cost = vec![vec![12.0]];
    let unmatched =
        hungarian_optimal_match(&bad_cost, 1, 4.0, 4.0).expect("Hungarian must succeed");
    assert!(unmatched.matched_pairs.is_empty());
    assert_eq!(unmatched.missing_pred_indices, vec![0]);
    assert_eq!(unmatched.spurious_obs_indices, vec![0]);
    assert!((unmatched.total_cost - 8.0).abs() < 1e-12);

    // Verify exact optimality against brute-force enumeration on a 3x4 rectangular matrix.
    let rect = vec![
        vec![0.4, 2.8, 1.5, 9.0],
        vec![0.5, 0.9, 6.2, 2.1],
        vec![3.7, 0.8, 1.2, 0.6],
    ];
    let miss_p = 3.0;
    let spur_p = 2.5;
    let h = hungarian_optimal_match(&rect, 4, miss_p, spur_p).expect("Hungarian must succeed");

    let mut best_bf = f64::INFINITY;
    // Enumerate partial injections from 3 rows -> {0,1,2,3, None}
    let choices: [Option<usize>; 5] = [Some(0), Some(1), Some(2), Some(3), None];
    for c0 in choices {
        for c1 in choices {
            if c0.is_some() && c0 == c1 {
                continue;
            }
            for c2 in choices {
                if c2.is_some() && (c2 == c0 || c2 == c1) {
                    continue;
                }
                let assign = [c0, c1, c2];
                let mut total = 0.0;
                let mut matched_obs = 0usize;
                for (r, mc) in assign.iter().enumerate() {
                    match mc {
                        Some(col) => {
                            total += rect[r][*col];
                            matched_obs += 1;
                        }
                        None => total += miss_p,
                    }
                }
                total += (4 - matched_obs) as f64 * spur_p;
                if total < best_bf {
                    best_bf = total;
                }
            }
        }
    }
    assert!(
        (h.total_cost - best_bf).abs() < 1e-12,
        "Hungarian {} != brute-force {}",
        h.total_cost,
        best_bf
    );
}

#[test]
fn top1_accuracy_and_posterior_calibration_on_three_constitutional_isomer_panels() {
    let sim_cfg = ForwardSimulationConfig::default();
    let score_cfg = ScoringConfig::default();
    let sug_cfg = SuggestionConfig::default();

    let panels: Vec<(&str, &str, Vec<&str>)> = vec![
        ("ethanol_vs_dme", "CCO", vec!["CCO", "COC"]),
        ("propanol_isomers", "CCCO", vec!["CCCO", "CC(O)C"]),
        (
            "xylene_regioisomers",
            "Cc1ccc(C)cc1",
            vec!["Cc1ccccc1C", "Cc1cccc(C)c1", "Cc1ccc(C)cc1"],
        ),
        (
            "ester_regioisomers",
            "CC(=O)OCC",
            vec!["CC(=O)OCC", "CCC(=O)OC", "CCCC(=O)O"],
        ),
    ];

    for (name, truth, candidates) in panels {
        let truth_val = validate_candidate_smiles(truth, None).expect("truth valid");
        let obs = build_observed_from_sim(truth, &sim_cfg, 0.02, 0.35, true);
        let cand_strings: Vec<String> = candidates.iter().map(|s| (*s).to_string()).collect();
        let val_spec = CandidateValidationSpec {
            expected_formula: Some(truth_val.formula.clone()),
            ..Default::default()
        };
        let session = run_elucidation_loop(
            &cand_strings,
            &obs,
            Some(&val_spec),
            &sim_cfg,
            &score_cfg,
            &sug_cfg,
            None,
        )
        .expect("elucidation loop must succeed");

        assert!(
            session.rejected_candidates.is_empty(),
            "panel {name} had unexpected rejections: {:?}",
            session.rejected_candidates
        );
        let sum_p: f64 = session
            .ranked_candidates
            .iter()
            .map(|c| c.posterior_prob)
            .sum();
        assert!(
            (sum_p - 1.0).abs() < 1e-12,
            "panel {name} posteriors sum to {sum_p}, expected 1.0"
        );
        assert_eq!(
            session.ranked_candidates[0].canonical_smiles,
            truth_val.canonical_smiles,
            "panel {name} failed Top-1: ranked {:?}",
            session
                .ranked_candidates
                .iter()
                .map(|c| (&c.canonical_smiles, c.posterior_prob, c.total_cost))
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn shannon_information_gain_selects_discriminating_2d_and_zeros_acquired_or_identical() {
    let sim_cfg = ForwardSimulationConfig::default();
    let sug_cfg = SuggestionConfig::default();

    let eth = validate_candidate_smiles("CCO", None).unwrap();
    let dme = validate_candidate_smiles("COC", None).unwrap();
    let sim_eth = simulate_candidate_spectra(&eth, &sim_cfg, None).unwrap();
    let sim_dme = simulate_candidate_spectra(&dme, &sim_cfg, None).unwrap();

    // Ethanol has vicinal 3J COSY cross-peaks; dimethyl ether has zero across oxygen.
    assert!(!sim_eth.cosy_peaks.is_empty());
    assert!(sim_dme.cosy_peaks.is_empty());

    // Equal prior (degenerate) candidates with no 2D data acquired yet.
    let empty_obs = ObservedSpectra::default();
    let score_cfg = ScoringConfig::default();
    let mut cands = vec![
        score_candidate_against_experiment(&eth, &sim_eth, &empty_obs, &score_cfg).unwrap(),
        score_candidate_against_experiment(&dme, &sim_dme, &empty_obs, &score_cfg).unwrap(),
    ];
    normalize_candidate_posteriors(&mut cands, 1.0).unwrap();
    assert!((cands[0].posterior_prob - 0.5).abs() < 1e-12);

    let sugs = suggest_next_2d_experiments(&cands, &[], &sug_cfg).unwrap();
    let cosy = sugs
        .iter()
        .find(|s| s.experiment == ElucidationExperimentKind::Cosy)
        .unwrap();
    let hmbc = sugs
        .iter()
        .find(|s| s.experiment == ElucidationExperimentKind::Hmbc)
        .unwrap();
    assert!(
        cosy.information_gain_bits > 0.5 && cosy.information_gain_bits <= 1.0 + 1e-12,
        "expected strong COSY IG in (0.5, 1.0], got {}",
        cosy.information_gain_bits
    );
    assert!(
        hmbc.information_gain_bits > 0.5 && hmbc.information_gain_bits <= 1.0 + 1e-12,
        "expected strong HMBC IG in (0.5, 1.0], got {}",
        hmbc.information_gain_bits
    );
    assert!(!cosy.distinguishing_peak_pairs.is_empty());

    // Marking COSY as already acquired forces its IG to strictly 0.0.
    let sugs_after =
        suggest_next_2d_experiments(&cands, &[ElucidationExperimentKind::Cosy], &sug_cfg).unwrap();
    let cosy_after = sugs_after
        .iter()
        .find(|s| s.experiment == ElucidationExperimentKind::Cosy)
        .unwrap();
    assert!(cosy_after.already_acquired);
    assert_eq!(cosy_after.information_gain_bits, 0.0);

    // Identical molecules (including 3-way tie that previously hit 2.22e-16 dust)
    // yield strictly +0.0 bits across all 2D experiments.
    let eth_dup = validate_candidate_smiles("OCC", None).unwrap();
    let eth_dup2 = validate_candidate_smiles("C(O)C", None).unwrap();
    let sim_dup = simulate_candidate_spectra(&eth_dup, &sim_cfg, None).unwrap();
    let sim_dup2 = simulate_candidate_spectra(&eth_dup2, &sim_cfg, None).unwrap();
    let mut dup_cands = vec![
        score_candidate_against_experiment(&eth, &sim_eth, &empty_obs, &score_cfg).unwrap(),
        score_candidate_against_experiment(&eth_dup, &sim_dup, &empty_obs, &score_cfg).unwrap(),
        score_candidate_against_experiment(&eth_dup2, &sim_dup2, &empty_obs, &score_cfg).unwrap(),
    ];
    normalize_candidate_posteriors(&mut dup_cands, 1.0).unwrap();
    let dup_sugs = suggest_next_2d_experiments(&dup_cands, &[], &sug_cfg).unwrap();
    for s in dup_sugs {
        assert_eq!(
            s.information_gain_bits, 0.0,
            "identical predictions must yield strictly 0.0 bits for {}",
            s.experiment
        );
        assert_eq!(
            s.information_gain_bits.to_bits(),
            0.0_f64.to_bits(),
            "information_gain_bits must be positive 0.0 (not -0.0) for {}",
            s.experiment
        );
        assert!(
            s.rationale.contains("indistinguishable"),
            "expected indistinguishable rationale for {}, got '{}'",
            s.experiment,
            s.rationale
        );
    }
}

#[test]
fn three_d_contacts_drive_noesy_roesy_discrimination_for_identical_2d_graphs() {
    let sim_cfg = ForwardSimulationConfig::default();
    let score_cfg = ScoringConfig::default();
    let sug_cfg = SuggestionConfig::default();

    // 4-methylcyclohexanol has distinct CH3 (atom 0) and CH-OH (atom 4) 1H signals.
    let cis = validate_candidate_smiles("CC1CCC(O)CC1", None).unwrap();
    let trans = validate_candidate_smiles("CC1CCC(O)CC1", None).unwrap();

    // Only cis carries a short cross-ring 3D H···H contact (2.3 Å) between CH3 and CH-OH.
    let cis_contacts = vec![ThroughSpaceContact {
        atom_a: 0,
        atom_b: 4,
        distance_angstrom: 2.3,
    }];
    let trans_contacts: Vec<ThroughSpaceContact> = Vec::new();

    let sim_cis = simulate_candidate_spectra(&cis, &sim_cfg, Some(&cis_contacts)).unwrap();
    let sim_trans = simulate_candidate_spectra(&trans, &sim_cfg, Some(&trans_contacts)).unwrap();
    assert!(sim_cis.used_3d_contacts && sim_trans.used_3d_contacts);
    assert!(!sim_cis.noesy_peaks.is_empty());
    assert!(sim_trans.noesy_peaks.is_empty());

    let empty_obs = ObservedSpectra::default();
    let mut cands = vec![
        score_candidate_against_experiment(&cis, &sim_cis, &empty_obs, &score_cfg).unwrap(),
        score_candidate_against_experiment(&trans, &sim_trans, &empty_obs, &score_cfg).unwrap(),
    ];
    normalize_candidate_posteriors(&mut cands, 1.0).unwrap();

    let sugs = suggest_next_2d_experiments(&cands, &[], &sug_cfg).unwrap();
    let noesy = sugs
        .iter()
        .find(|s| s.experiment == ElucidationExperimentKind::Noesy)
        .unwrap();
    let hsqc = sugs
        .iter()
        .find(|s| s.experiment == ElucidationExperimentKind::Hsqc)
        .unwrap();
    let hmbc = sugs
        .iter()
        .find(|s| s.experiment == ElucidationExperimentKind::Hmbc)
        .unwrap();
    let cosy = sugs
        .iter()
        .find(|s| s.experiment == ElucidationExperimentKind::Cosy)
        .unwrap();
    assert!(noesy.information_gain_bits > 0.5);
    assert_eq!(hsqc.information_gain_bits, 0.0);
    assert_eq!(hmbc.information_gain_bits, 0.0);
    assert_eq!(cosy.information_gain_bits, 0.0);

    // Out-of-bounds or non-positive contact fails closed.
    let bad_dist = [ThroughSpaceContact {
        atom_a: 0,
        atom_b: 1,
        distance_angstrom: f64::NAN,
    }];
    assert!(matches!(
        simulate_candidate_spectra(&cis, &sim_cfg, Some(&bad_dist)),
        Err(ElucidationError::InvalidInput { .. })
    ));
}

#[test]
fn closed_loop_rejects_bad_candidates_and_attaches_idempotently_to_evidence_graph() {
    let sim_cfg = ForwardSimulationConfig::default();
    let score_cfg = ScoringConfig::default();
    let sug_cfg = SuggestionConfig::default();
    let obs = build_observed_from_sim("CCO", &sim_cfg, 0.01, 0.2, false);

    let candidates = vec![
        "CCO".to_string(),
        "COC".to_string(),
        "CC(C)(C)(C)C".to_string(),
        "CN(C)(C)C".to_string(),
    ];
    let session = run_elucidation_loop(
        &candidates,
        &obs,
        None,
        &sim_cfg,
        &score_cfg,
        &sug_cfg,
        Some(&BTreeMap::new()),
    )
    .expect("session must succeed despite rejected candidates");

    assert_eq!(session.ranked_candidates.len(), 2);
    assert_eq!(session.rejected_candidates.len(), 2);
    assert!(session
        .rejected_candidates
        .iter()
        .all(|r| r.error_code == "VALENCE_VIOLATION"));

    // Build an EvidenceGraph using new B11 and Si29 nuclei variants too.
    let mut g = EvidenceGraph::new(Some("Unknown C2H6O".to_string()), None);
    g.add_observation(SpectralObservation {
        id: "obs_b11_1".to_string(),
        experiment: ExperimentKind::Other("11B".to_string()),
        experiment_label: "11B CDCl3".to_string(),
        anchor: SpectralAnchor::Point1D {
            ppm: 18.2,
            lo_ppm: 17.5,
            hi_ppm: 18.9,
        },
        referencing: None,
        fit_summary: None,
        assigned_resonance_ids: vec![],
        notes: "BF3·OEt2 ref".to_string(),
    })
    .unwrap();
    g.add_resonance(ResonanceEntity {
        id: "res_b11_1".to_string(),
        label: "B-1".to_string(),
        nucleus: EvidenceNucleus::B11,
        shift_ppm: 18.2,
        sd_ppm: Some(0.5),
        observation_ids: vec!["obs_b11_1".to_string()],
    })
    .unwrap();
    g.add_resonance(ResonanceEntity {
        id: "res_si29_1".to_string(),
        label: "Si-1".to_string(),
        nucleus: EvidenceNucleus::Si29,
        shift_ppm: 0.0,
        sd_ppm: Some(0.2),
        observation_ids: vec![],
    })
    .unwrap();

    // Empty summary ID fails closed.
    assert!(g.attach_elucidation_summary("   ", &session).is_err());

    // Idempotent attachment: calling twice yields 1 summary and identical JSON.
    g.attach_elucidation_summary("case_round_1", &session)
        .expect("attach must succeed");
    let json1 = g.to_json_pretty().unwrap();
    g.attach_elucidation_summary("case_round_1", &session)
        .expect("re-attach must succeed");
    let json2 = g.to_json_pretty().unwrap();

    assert_eq!(g.elucidation_summaries.len(), 1);
    assert_eq!(json1, json2);

    let parsed = EvidenceGraph::from_json_str(&json2).expect("round-trip JSON must validate");
    assert_eq!(parsed.schema_version, g.schema_version);
    assert_eq!(parsed.observations.len(), g.observations.len());
    assert_eq!(parsed.elucidation_summaries.len(), 1);
    assert_eq!(parsed.elucidation_summaries[0].id, "case_round_1");
    assert_eq!(parsed.elucidation_summaries[0].rejected_count, 2);
    assert_eq!(parsed.elucidation_summaries[0].hypotheses.len(), 2);
    assert_eq!(
        parsed.elucidation_summaries[0].hypotheses[0].canonical_smiles,
        g.elucidation_summaries[0].hypotheses[0].canonical_smiles
    );
    assert!(
        (parsed.elucidation_summaries[0].hypotheses[0].exact_mass_da
            - g.elucidation_summaries[0].hypotheses[0].exact_mass_da)
            .abs()
            < 1e-12
    );
    assert!(
        (parsed.elucidation_summaries[0].hypotheses[0].posterior_prob
            - g.elucidation_summaries[0].hypotheses[0].posterior_prob)
            .abs()
            < 1e-12
    );
    assert!(
        (parsed.elucidation_summaries[0].suggestions[0].information_gain_bits
            - g.elucidation_summaries[0].suggestions[0].information_gain_bits)
            .abs()
            < 1e-12
    );
    assert_eq!(parsed.resonances.len(), g.resonances.len());
    assert!(parsed
        .resonances
        .iter()
        .any(|r| r.nucleus == EvidenceNucleus::B11));
    assert!(parsed
        .resonances
        .iter()
        .any(|r| r.nucleus == EvidenceNucleus::Si29));

    // Backward-compatible deserialization when `elucidation_summaries` field is absent.
    let mut val: serde_json::Value = serde_json::from_str(&json2).unwrap();
    val.as_object_mut().unwrap().remove("elucidation_summaries");
    let legacy_json = serde_json::to_string(&val).unwrap();
    let legacy_parsed = EvidenceGraph::from_json_str(&legacy_json)
        .expect("legacy JSON without elucidation_summaries must deserialize");
    assert!(legacy_parsed.elucidation_summaries.is_empty());
}

#[test]
fn pentavalent_nitro_normalizes_identically_to_charge_separated_and_hypervalent_non_nitro_stays_rejected(
) {
    let sim_cfg = ForwardSimulationConfig::default();

    let pairs = [
        ("CN(=O)=O", "C[N+](=O)[O-]"),
        ("c1ccc(cc1)N(=O)=O", "c1ccc(cc1)[N+](=O)[O-]"),
        (
            "Cc1c(N(=O)=O)cc(N(=O)=O)cc1N(=O)=O",
            "Cc1c([N+](=O)[O-])cc([N+](=O)[O-])cc1[N+](=O)[O-]",
        ),
    ];

    for (pent, zwit) in pairs {
        let v_pent = validate_candidate_smiles(pent, None)
            .unwrap_or_else(|e| panic!("pentavalent nitro {pent} must be accepted: {e}"));
        let v_zwit = validate_candidate_smiles(zwit, None)
            .unwrap_or_else(|e| panic!("charge-separated nitro {zwit} must be accepted: {e}"));

        assert_eq!(v_pent.canonical_smiles, v_zwit.canonical_smiles, "{pent}");
        assert_eq!(v_pent.formula, v_zwit.formula, "{pent}");
        assert_eq!(v_pent.net_charge, 0, "{pent}");
        assert_eq!(v_pent.net_charge, v_zwit.net_charge, "{pent}");
        assert!(
            (v_pent.exact_mass_da - v_zwit.exact_mass_da).abs() < 1e-12,
            "{pent}"
        );
        assert!((v_pent.rdbe - v_zwit.rdbe).abs() < 1e-12, "{pent}");

        let s_pent = simulate_candidate_spectra(&v_pent, &sim_cfg, None).unwrap();
        let s_zwit = simulate_candidate_spectra(&v_zwit, &sim_cfg, None).unwrap();

        let h1_pent: Vec<f64> = s_pent.h1_peaks.iter().map(|p| p.shift_ppm).collect();
        let h1_zwit: Vec<f64> = s_zwit.h1_peaks.iter().map(|p| p.shift_ppm).collect();
        assert_eq!(h1_pent, h1_zwit, "1H shifts must match for {pent}");

        let c13_pent: Vec<f64> = s_pent.c13_peaks.iter().map(|p| p.shift_ppm).collect();
        let c13_zwit: Vec<f64> = s_zwit.c13_peaks.iter().map(|p| p.shift_ppm).collect();
        assert_eq!(c13_pent, c13_zwit, "13C shifts must match for {pent}");

        assert_eq!(s_pent.hsqc_peaks.len(), s_zwit.hsqc_peaks.len(), "{pent}");
        assert_eq!(s_pent.hmbc_peaks.len(), s_zwit.hmbc_peaks.len(), "{pent}");
        assert_eq!(s_pent.cosy_peaks.len(), s_zwit.cosy_peaks.len(), "{pent}");
        for (a, b) in s_pent.hsqc_peaks.iter().zip(s_zwit.hsqc_peaks.iter()) {
            assert_eq!((a.f2_ppm, a.f1_ppm), (b.f2_ppm, b.f1_ppm), "HSQC {pent}");
        }
        for (a, b) in s_pent.hmbc_peaks.iter().zip(s_zwit.hmbc_peaks.iter()) {
            assert_eq!((a.f2_ppm, a.f1_ppm), (b.f2_ppm, b.f1_ppm), "HMBC {pent}");
        }
    }

    // Confirm genuine hypervalent non-nitro species remain strictly rejected.
    for bad in [
        "O=O=O",
        "CC(C)(C)(C)C",
        "CN(=O)(=O)=O", // hexavalent N
        "CN(=O)(=O)C",  // pentavalent N with 2 carbons (not nitro)
        "CO(C)(C)",     // trivalent neutral O
        "CN(=OC)=O",    // non-terminal oxygen
    ] {
        let err = match validate_candidate_smiles(bad, None) {
            Err(e) => e,
            Ok(_) => panic!("{bad} must remain rejected"),
        };
        assert!(
            matches!(err, ElucidationError::ValenceViolation { .. }),
            "expected ValenceViolation for {bad}, got {err:?}"
        );
    }
}

#[test]
fn elucidation_loop_ranks_pentavalent_nitro_top1_and_surfaces_rejections_in_summary_note() {
    let sim_cfg = ForwardSimulationConfig::default();
    let score_cfg = ScoringConfig::default();
    let sug_cfg = SuggestionConfig::default();

    let truth_pent = "Cc1ccc(N(=O)=O)cc1";
    let truth_val = validate_candidate_smiles(truth_pent, None).unwrap();
    let obs = build_observed_from_sim(truth_pent, &sim_cfg, 0.01, 0.25, true);

    let candidates = vec![
        truth_pent.to_string(),
        "Nc1ccc(C(=O)O)cc1".to_string(),
        "COC(=O)c1cccnc1".to_string(),
    ];
    let session = run_elucidation_loop(
        &candidates,
        &obs,
        None,
        &sim_cfg,
        &score_cfg,
        &sug_cfg,
        None,
    )
    .expect("elucidation loop must succeed for pentavalent nitro truth");

    assert!(session.rejected_candidates.is_empty());
    assert_eq!(
        session.ranked_candidates[0].canonical_smiles,
        truth_val.canonical_smiles
    );
    assert!(
        session.ranked_candidates[0].posterior_prob > 0.99,
        "expected strong Top-1 posterior for pentavalent nitro truth, got {}",
        session.ranked_candidates[0].posterior_prob
    );

    // Separate run with an invalid decoy verifies summary_note visibly reports rejections.
    let with_invalid = vec![
        truth_pent.to_string(),
        "Nc1ccc(C(=O)O)cc1".to_string(),
        "CC(C)(C)(C)C".to_string(),
        "O=O=O".to_string(),
    ];
    let session_rej = run_elucidation_loop(
        &with_invalid,
        &obs,
        None,
        &sim_cfg,
        &score_cfg,
        &sug_cfg,
        None,
    )
    .expect("elucidation loop must succeed with invalid decoys");

    assert_eq!(session_rej.rejected_candidates.len(), 2);
    assert!(
        session_rej.summary_note.contains("rejected"),
        "summary_note must mention rejected candidates, got: {}",
        session_rej.summary_note
    );
    assert!(
        session_rej.summary_note.contains("2 candidate(s) rejected"),
        "summary_note must include rejected count, got: {}",
        session_rej.summary_note
    );
}

#[test]
fn unfamiliar_high_sigma_wrong_candidate_never_beats_accurate_familiar_candidate() {
    let sim_cfg = ForwardSimulationConfig::default();
    let score_cfg = ScoringConfig::default();

    let cand_fam = validate_candidate_smiles("CCO", None).expect("valid ethanol");
    let cand_unfam = validate_candidate_smiles("COC", None).expect("valid dme");

    let mut sim_fam = simulate_candidate_spectra(&cand_fam, &sim_cfg, None).expect("sim fam");
    let mut sim_unfam = simulate_candidate_spectra(&cand_unfam, &sim_cfg, None).expect("sim unfam");

    // Observed peaks sit very close to the familiar candidate.
    let obs_c13: Vec<f64> = sim_fam
        .c13_peaks
        .iter()
        .map(|p| p.shift_ppm + 0.30)
        .collect();
    let obs_h1: Vec<f64> = sim_fam
        .h1_peaks
        .iter()
        .map(|p| p.shift_ppm + 0.05)
        .collect();
    let obs_hsqc: Vec<ObservedCrossPeak2D> = sim_fam
        .hsqc_peaks
        .iter()
        .map(|p| ObservedCrossPeak2D {
            f2_ppm: p.f2_ppm + 0.05,
            f1_ppm: p.f1_ppm + 0.30,
            carbon_type: None,
        })
        .collect();
    let obs = ObservedSpectra {
        h1_ppm: Some(obs_h1.clone()),
        c13_ppm: Some(obs_c13.clone()),
        hsqc: Some(obs_hsqc.clone()),
        ..Default::default()
    };

    // Familiar candidate: sharp calibrated uncertainties.
    for p in &mut sim_fam.c13_peaks {
        p.sd_ppm = 0.5;
    }
    for p in &mut sim_fam.h1_peaks {
        p.sd_ppm = 0.1;
    }
    for p in &mut sim_fam.hsqc_peaks {
        p.f2_sd_ppm = 0.1;
        p.f1_sd_ppm = 0.5;
    }

    // Adversarial unfamiliar candidate: wrong shifts (+4.0 ppm 13C / +0.5 ppm 1H)
    // masked by huge widened uncertainties so its unnormalized z-scores are TINY (< 0.25).
    for (i, p) in sim_unfam.c13_peaks.iter_mut().enumerate() {
        p.shift_ppm = obs_c13[i.min(obs_c13.len() - 1)] + 4.0;
        p.sd_ppm = 20.0;
    }
    for (i, p) in sim_unfam.h1_peaks.iter_mut().enumerate() {
        p.shift_ppm = obs_h1[i.min(obs_h1.len() - 1)] + 0.5;
        p.sd_ppm = 3.0;
    }
    for (i, p) in sim_unfam.hsqc_peaks.iter_mut().enumerate() {
        let o = &obs_hsqc[i.min(obs_hsqc.len() - 1)];
        p.f2_ppm = o.f2_ppm + 0.5;
        p.f1_ppm = o.f1_ppm + 4.0;
        p.f2_sd_ppm = 3.0;
        p.f1_sd_ppm = 20.0;
    }

    let mut ranked = vec![
        score_candidate_against_experiment(&cand_fam, &sim_fam, &obs, &score_cfg).unwrap(),
        score_candidate_against_experiment(&cand_unfam, &sim_unfam, &obs, &score_cfg).unwrap(),
    ];
    normalize_candidate_posteriors(&mut ranked, score_cfg.beta).unwrap();

    assert_eq!(
        ranked[0].canonical_smiles, cand_fam.canonical_smiles,
        "accurate familiar candidate must beat high-sigma wrong candidate (fam ll={}, unfam ll={})",
        ranked[0].log_likelihood, ranked[1].log_likelihood
    );
    assert!(
        ranked[0].log_likelihood > ranked[1].log_likelihood + 1.0,
        "expected clear log-likelihood margin from normalized Gaussian penalty"
    );
    assert!(
        ranked[0].posterior_prob > 0.70,
        "expected familiar candidate to dominate posterior, got {}",
        ranked[0].posterior_prob
    );

    // Even at zero residual (z == 0), pure sigma inflation MUST penalize the vague candidate.
    let mut sim_vague_exact = sim_fam.clone();
    for p in &mut sim_vague_exact.c13_peaks {
        p.shift_ppm = obs_c13[0]; // zero residual for single peak check
        p.sd_ppm = 20.0;
    }
    for p in &mut sim_vague_exact.h1_peaks {
        p.sd_ppm = 3.0;
    }
    for p in &mut sim_vague_exact.hsqc_peaks {
        p.f2_sd_ppm = 3.0;
        p.f1_sd_ppm = 20.0;
    }
    let sc_sharp =
        score_candidate_against_experiment(&cand_fam, &sim_fam, &obs, &score_cfg).unwrap();
    let sc_vague =
        score_candidate_against_experiment(&cand_unfam, &sim_vague_exact, &obs, &score_cfg)
            .unwrap();
    assert!(
        sc_sharp.log_likelihood > sc_vague.log_likelihood,
        "sharp accurate candidate ({}) must outrank vague inflated-sigma candidate ({})",
        sc_sharp.log_likelihood,
        sc_vague.log_likelihood
    );
}

#[test]
fn phase38_s2_backward_compat_and_missing_optional_fields() {
    use nmr_core::chem_analyt::elucidation::{ObservedC13Peak, ObservedH1Peak};

    let cands = vec!["CCOC(=O)C".to_string(), "CCC(=O)OC".to_string()];
    let sim_cfg = ForwardSimulationConfig::default();
    let truth = validate_candidate_smiles(&cands[0], None).unwrap();
    let sim = simulate_candidate_spectra(&truth, &sim_cfg, None).unwrap();
    let score_cfg = ScoringConfig::default();
    let sugg_cfg = SuggestionConfig::default();

    let obs_legacy = ObservedSpectra {
        h1_ppm: Some(sim.h1_peaks.iter().map(|p| p.shift_ppm).collect()),
        c13_ppm: Some(sim.c13_peaks.iter().map(|p| p.shift_ppm).collect()),
        ..Default::default()
    };
    let obs_bare_rich = ObservedSpectra {
        h1_peaks: Some(
            sim.h1_peaks
                .iter()
                .map(|p| ObservedH1Peak {
                    shift_ppm: p.shift_ppm,
                    integral: None,
                    multiplicity: None,
                    j_hz: None,
                })
                .collect(),
        ),
        c13_peaks: Some(
            sim.c13_peaks
                .iter()
                .map(|p| ObservedC13Peak {
                    shift_ppm: p.shift_ppm,
                    carbon_type: None,
                })
                .collect(),
        ),
        ..Default::default()
    };

    let r_leg = run_elucidation_loop(
        &cands,
        &obs_legacy,
        None,
        &sim_cfg,
        &score_cfg,
        &sugg_cfg,
        None,
    )
    .unwrap();
    let r_rich = run_elucidation_loop(
        &cands,
        &obs_bare_rich,
        None,
        &sim_cfg,
        &score_cfg,
        &sugg_cfg,
        None,
    )
    .unwrap();

    for (a, b) in r_leg
        .ranked_candidates
        .iter()
        .zip(r_rich.ranked_candidates.iter())
    {
        assert_eq!(a.canonical_smiles, b.canonical_smiles);
        assert!((a.total_cost - b.total_cost).abs() < 1e-12);
        assert!((a.log_likelihood - b.log_likelihood).abs() < 1e-12);
        assert!((a.posterior_prob - b.posterior_prob).abs() < 1e-12);
        assert!(
            b.evidence_breakdown
                .iter()
                .all(|e| matches!(e.evidence_type.as_str(), "h1_shift" | "c13_shift")),
            "bare rich peaks must not add extra evidence terms: {:?}",
            b.evidence_breakdown
        );
    }
}

#[test]
fn phase38_s2_rich_integration_multiplicity_j_and_robustness() {
    use nmr_core::chem_analyt::elucidation::{ObservedC13Peak, ObservedH1Peak};

    let cands = vec!["CCOC(=O)C".to_string(), "CCC(=O)OC".to_string()];
    let sim_cfg = ForwardSimulationConfig::default();
    let truth = validate_candidate_smiles(&cands[0], None).unwrap();
    let sim = simulate_candidate_spectra(&truth, &sim_cfg, None).unwrap();
    let score_cfg = ScoringConfig::default();
    let sugg_cfg = SuggestionConfig::default();

    // Scale-invariant unnormalized integral ratios (10x) produce identical costs.
    let make_obs = |scale: f64, noise_mult: Option<&str>| ObservedSpectra {
        h1_peaks: Some(
            sim.h1_peaks
                .iter()
                .enumerate()
                .map(|(i, p)| ObservedH1Peak {
                    shift_ppm: p.shift_ppm,
                    integral: Some(p.nuclei_count as f64 * scale),
                    multiplicity: if i == 0 && noise_mult.is_some() {
                        noise_mult.map(str::to_string)
                    } else {
                        Some(p.multiplicity.clone())
                    },
                    j_hz: (!p.j_hz.is_empty()).then(|| p.j_hz.clone()),
                })
                .collect(),
        ),
        c13_peaks: Some(
            sim.c13_peaks
                .iter()
                .map(|p| ObservedC13Peak {
                    shift_ppm: p.shift_ppm,
                    carbon_type: p.carbon_type,
                })
                .collect(),
        ),
        ..Default::default()
    };

    let r1 = run_elucidation_loop(
        &cands,
        &make_obs(1.0, None),
        None,
        &sim_cfg,
        &score_cfg,
        &sugg_cfg,
        None,
    )
    .unwrap();
    let r10 = run_elucidation_loop(
        &cands,
        &make_obs(10.0, None),
        None,
        &sim_cfg,
        &score_cfg,
        &sugg_cfg,
        None,
    )
    .unwrap();
    assert_eq!(r1.ranked_candidates[0].canonical_smiles, "CCOC(C)=O");
    assert!(
        (r1.ranked_candidates[0].total_cost - r10.ranked_candidates[0].total_cost).abs() < 1e-12
    );
    let top_int = r1.ranked_candidates[0]
        .evidence_breakdown
        .iter()
        .find(|e| e.evidence_type == "h1_integration")
        .unwrap();
    assert!(top_int.raw_cost.abs() < 1e-12);

    // "m" multiplet gives 0.0 multiplicity cost; single odd peak cannot eliminate true isomer.
    let rm = run_elucidation_loop(
        &cands,
        &make_obs(1.0, Some("m")),
        None,
        &sim_cfg,
        &score_cfg,
        &sugg_cfg,
        None,
    )
    .unwrap();
    let m_ev = rm.ranked_candidates[0]
        .evidence_breakdown
        .iter()
        .find(|e| e.evidence_type == "h1_multiplicity")
        .unwrap();
    assert!(m_ev.raw_cost.abs() < 1e-12);
    assert!(m_ev.note.as_deref().unwrap_or("").contains("'m'"));

    let mut noisy_obs = make_obs(1.0, Some("q"));
    if let Some(ref mut ps) = noisy_obs.h1_peaks {
        ps[0].integral = Some(100.0); // extreme outlier -> capped at 2.0
    }
    let rn = run_elucidation_loop(
        &cands, &noisy_obs, None, &sim_cfg, &score_cfg, &sugg_cfg, None,
    )
    .unwrap();
    assert_eq!(rn.ranked_candidates[0].canonical_smiles, "CCOC(C)=O");
    let n_int = rn.ranked_candidates[0]
        .evidence_breakdown
        .iter()
        .find(|e| e.evidence_type == "h1_integration")
        .unwrap();
    assert!(
        n_int.raw_cost <= 2.0 + 1e-9,
        "outlier must be capped <= 2.0, got {}",
        n_int.raw_cost
    );

    // Exchangeable broad OH/NH compatible with "br s" and skipped from integration scaling.
    let eth = validate_candidate_smiles("CCO", None).unwrap();
    let eth_sim = simulate_candidate_spectra(&eth, &sim_cfg, None).unwrap();
    let eth_obs = ObservedSpectra {
        h1_peaks: Some(
            eth_sim
                .h1_peaks
                .iter()
                .map(|p| ObservedH1Peak {
                    shift_ppm: p.shift_ppm,
                    integral: Some(if p.broad { 0.2 } else { p.nuclei_count as f64 }),
                    multiplicity: Some(if p.broad {
                        "br s".to_string()
                    } else {
                        p.multiplicity.clone()
                    }),
                    j_hz: None,
                })
                .collect(),
        ),
        ..Default::default()
    };
    let eth_sc = score_candidate_against_experiment(&eth, &eth_sim, &eth_obs, &score_cfg).unwrap();
    let eth_int = eth_sc
        .evidence_breakdown
        .iter()
        .find(|e| e.evidence_type == "h1_integration")
        .unwrap();
    assert!(eth_int.raw_cost.abs() < 1e-12);
    assert!(eth_int.note.as_deref().unwrap_or("").contains("broad"));
    let eth_mult = eth_sc
        .evidence_breakdown
        .iter()
        .find(|e| e.evidence_type == "h1_multiplicity")
        .unwrap();
    assert!(eth_mult.raw_cost.abs() < 1e-12);
}

#[test]
fn phase38_s2_dept_hsqc_anti_double_counting_and_validation() {
    use nmr_core::chem_analyt::elucidation::{
        parse_h1_multiplicity, CarbonType, ObservedC13Peak, ObservedH1Peak,
    };

    let cand = validate_candidate_smiles("CCOC(=O)C", None).unwrap();
    let sim_cfg = ForwardSimulationConfig::default();
    let sim = simulate_candidate_spectra(&cand, &sim_cfg, None).unwrap();
    let score_cfg = ScoringConfig::default();

    let obs_both = ObservedSpectra {
        c13_peaks: Some(
            sim.c13_peaks
                .iter()
                .map(|p| ObservedC13Peak {
                    shift_ppm: p.shift_ppm,
                    carbon_type: p.carbon_type,
                })
                .collect(),
        ),
        hsqc: Some(
            sim.hsqc_peaks
                .iter()
                .map(|p| ObservedCrossPeak2D {
                    f2_ppm: p.f2_ppm,
                    f1_ppm: p.f1_ppm,
                    carbon_type: Some(CarbonType::CH), // deliberately wrong on HSQC; must be skipped!
                })
                .collect(),
        ),
        ..Default::default()
    };
    let sc_both = score_candidate_against_experiment(&cand, &sim, &obs_both, &score_cfg).unwrap();
    let ctype_entries: Vec<_> = sc_both
        .evidence_breakdown
        .iter()
        .filter(|e| e.evidence_type == "carbon_type")
        .collect();
    assert_eq!(ctype_entries.len(), 1, "carbon_type must be counted once");
    assert!(ctype_entries[0].raw_cost.abs() < 1e-12);
    assert!(ctype_entries[0]
        .note
        .as_deref()
        .unwrap_or("")
        .contains("double-counting"));

    // When only HSQC carries carbon_type, score from HSQC.
    let obs_hsqc_only = ObservedSpectra {
        hsqc: obs_both.hsqc.clone(),
        ..Default::default()
    };
    let sc_hsqc =
        score_candidate_against_experiment(&cand, &sim, &obs_hsqc_only, &score_cfg).unwrap();
    let ct_hsqc = sc_hsqc
        .evidence_breakdown
        .iter()
        .find(|e| e.evidence_type == "carbon_type")
        .unwrap();
    assert!(ct_hsqc.raw_cost > 0.0);

    // Multiplicity parser sanity
    assert!(parse_h1_multiplicity("ddt").is_ok());
    assert!(parse_h1_multiplicity("br s").unwrap().is_broad);
    assert!(parse_h1_multiplicity("m").unwrap().is_multiplet);
    assert!(parse_h1_multiplicity("quin").unwrap().orders == vec![5]);
    assert!(parse_h1_multiplicity("foo").is_err());
    assert!(CarbonType::parse("ch2").unwrap() == CarbonType::CH2);
    assert!(CarbonType::parse("CH4").is_err());

    // Strict input rejections
    let bad_cases = [
        ObservedSpectra {
            h1_ppm: Some(vec![1.0]),
            h1_peaks: Some(vec![ObservedH1Peak {
                shift_ppm: 1.0,
                integral: None,
                multiplicity: None,
                j_hz: None,
            }]),
            ..Default::default()
        },
        ObservedSpectra {
            c13_ppm: Some(vec![20.0]),
            c13_peaks: Some(vec![ObservedC13Peak {
                shift_ppm: 20.0,
                carbon_type: None,
            }]),
            ..Default::default()
        },
        ObservedSpectra {
            h1_peaks: Some(vec![ObservedH1Peak {
                shift_ppm: 1.0,
                integral: Some(0.0),
                multiplicity: None,
                j_hz: None,
            }]),
            ..Default::default()
        },
        ObservedSpectra {
            h1_peaks: Some(vec![ObservedH1Peak {
                shift_ppm: 1.0,
                integral: Some(f64::NAN),
                multiplicity: None,
                j_hz: None,
            }]),
            ..Default::default()
        },
        ObservedSpectra {
            h1_peaks: Some(vec![ObservedH1Peak {
                shift_ppm: 1.0,
                integral: None,
                multiplicity: None,
                j_hz: Some(vec![-1.0]),
            }]),
            ..Default::default()
        },
        ObservedSpectra {
            h1_peaks: Some(vec![ObservedH1Peak {
                shift_ppm: 1.0,
                integral: None,
                multiplicity: Some("bogus".to_string()),
                j_hz: None,
            }]),
            ..Default::default()
        },
        ObservedSpectra {
            hsqc: Some(vec![ObservedCrossPeak2D {
                f2_ppm: 4.1,
                f1_ppm: 60.0,
                carbon_type: Some(CarbonType::C),
            }]),
            ..Default::default()
        },
    ];
    for (i, bad) in bad_cases.iter().enumerate() {
        assert!(
            matches!(
                score_candidate_against_experiment(&cand, &sim, bad, &score_cfg),
                Err(ElucidationError::InvalidInput { .. })
            ),
            "bad case {i} must fail closed with InvalidInput"
        );
    }
}

#[test]
fn phase38_s3_calibration_metrics_none_of_these_fit_and_beta_override() {
    use nmr_core::chem_analyt::elucidation::{
        brier_score, expected_calibration_error, reliability_bins, ElucidationVerdict,
        DEFAULT_CALIBRATED_BETA,
    };

    // Calibration metric helpers
    let probs = [0.9, 0.8, 0.2, 0.1];
    let labels = [true, true, false, false];
    let bs = brier_score(&probs, &labels);
    assert!((bs - ((0.01 + 0.04 + 0.04 + 0.01) / 4.0)).abs() < 1e-12);
    let bins = reliability_bins(&probs, &labels, 5);
    assert_eq!(bins.len(), 5);
    let ece = expected_calibration_error(&probs, &labels, 5);
    assert!((0.0..=1.0).contains(&ece));
    assert!((brier_score(&[], &[]) - 0.0).abs() < 1e-12);
    assert!((expected_calibration_error(&[], &[], 10) - 0.0).abs() < 1e-12);

    // Good pool -> none_of_these_fit == false, Converged, relative scope note present
    let sim_cfg = ForwardSimulationConfig::default();
    let score_cfg = ScoringConfig::default();
    assert!((score_cfg.beta - DEFAULT_CALIBRATED_BETA).abs() < 1e-12);
    let sugg_cfg = SuggestionConfig::default();
    let good_obs = build_observed_from_sim("CCOC(=O)C", &sim_cfg, 0.03, 0.4, false);
    let good_res = run_elucidation_loop(
        &["CCOC(=O)C".to_string(), "CCC(=O)OC".to_string()],
        &good_obs,
        None,
        &sim_cfg,
        &score_cfg,
        &sugg_cfg,
        None,
    )
    .unwrap();
    assert!(!good_res.none_of_these_fit);
    assert!(good_res.none_of_these_fit_prob < 0.5);
    assert_eq!(good_res.verdict, ElucidationVerdict::Converged);
    assert!(good_res
        .probability_scope_note
        .contains("relative to the supplied candidate pool"));

    // Mismatched pool (aromatic spectra vs aliphatic decoys) -> ScaffoldRestartRequired
    let bad_obs = ObservedSpectra {
        h1_ppm: Some(vec![7.85, 7.62, 7.48, 7.41, 10.02]),
        c13_ppm: Some(vec![192.4, 136.2, 134.5, 129.8, 129.1]),
        ..Default::default()
    };
    let bad_small = run_elucidation_loop(
        &["CCCC".to_string(), "CC(C)C".to_string()],
        &bad_obs,
        None,
        &sim_cfg,
        &score_cfg,
        &sugg_cfg,
        None,
    )
    .unwrap();
    assert!(bad_small.none_of_these_fit);
    assert!(bad_small.none_of_these_fit_prob >= 0.5);
    assert!(bad_small.none_of_these_fit_reason.is_some());
    assert_eq!(
        bad_small.verdict,
        ElucidationVerdict::ScaffoldRestartRequired
    );

    // Pool-size independence: adding worse decoys must NOT change none_of_these_fit_prob
    let bad_large = run_elucidation_loop(
        &[
            "CCCC".to_string(),
            "CC(C)C".to_string(),
            "CCCCCC".to_string(),
            "CCCCC(C)C".to_string(),
        ],
        &bad_obs,
        None,
        &sim_cfg,
        &score_cfg,
        &sugg_cfg,
        None,
    )
    .unwrap();
    assert!((bad_small.none_of_these_fit_prob - bad_large.none_of_these_fit_prob).abs() < 1e-12);

    // Explicit beta override honored
    let sharp_cfg = ScoringConfig {
        beta: 2.0,
        ..ScoringConfig::default()
    };
    let soft_cfg = ScoringConfig {
        beta: 0.1,
        ..ScoringConfig::default()
    };
    let r_sharp = run_elucidation_loop(
        &["CCOC(=O)C".to_string(), "CCC(=O)OC".to_string()],
        &good_obs,
        None,
        &sim_cfg,
        &sharp_cfg,
        &sugg_cfg,
        None,
    )
    .unwrap();
    let r_soft = run_elucidation_loop(
        &["CCOC(=O)C".to_string(), "CCC(=O)OC".to_string()],
        &good_obs,
        None,
        &sim_cfg,
        &soft_cfg,
        &sugg_cfg,
        None,
    )
    .unwrap();
    assert!(r_sharp.top_candidate_posterior > r_soft.top_candidate_posterior);
}

#[test]
fn commit_a_acs_multiplicity_aliases_and_outlier_nll_bound() {
    use nmr_core::chem_analyt::elucidation::parse_h1_multiplicity;

    for (raw, exp_broad, exp_mult, exp_orders) in [
        ("brs", true, false, vec![]),
        ("br.s", true, false, vec![]),
        ("br. s", true, false, vec![]),
        ("br s", true, false, vec![]),
        ("br", true, false, vec![]),
        ("brd", true, false, vec![2]),
        ("brt", true, false, vec![3]),
        ("brq", true, false, vec![4]),
        ("brm", true, true, vec![]),
        ("app t", false, false, vec![3]),
        ("app d", false, false, vec![2]),
        ("ap dd", false, false, vec![2, 2]),
        ("hex", false, false, vec![6]),
        ("hext", false, false, vec![6]),
        ("sext", false, false, vec![6]),
        ("hept", false, false, vec![7]),
        ("sept", false, false, vec![7]),
        ("oct", false, false, vec![8]),
        ("non", false, false, vec![9]),
    ] {
        let parsed = parse_h1_multiplicity(raw)
            .unwrap_or_else(|e| panic!("expected '{raw}' to parse cleanly, got {e}"));
        assert_eq!(parsed.is_broad, exp_broad, "{raw} is_broad");
        assert_eq!(parsed.is_multiplet, exp_mult, "{raw} is_multiplet");
        assert_eq!(parsed.orders, exp_orders, "{raw} orders");
    }

    for bad in ["", "xyz", "foo", "br foo", "app xyz", "s2", "dx"] {
        assert!(
            parse_h1_multiplicity(bad).is_err(),
            "expected '{bad}' to be rejected"
        );
    }

    // Exchangeable/outlier peak with z ~ 7.5 must stay unmatched at miss+spur (8.0),
    // NOT forced to match and explode to 0.5 * 7.5^2 = 28.125.
    let cand = validate_candidate_smiles("CCO", None).unwrap();
    let sim_cfg = ForwardSimulationConfig::default();
    let sim = simulate_candidate_spectra(&cand, &sim_cfg, None).unwrap();
    let mut obs_shifts: Vec<f64> = sim.h1_peaks.iter().map(|p| p.shift_ppm).collect();
    // Push the exchangeable OH proton ~7.5 sigma away from its predicted shift.
    let oh_idx = sim.h1_peaks.iter().position(|p| p.broad).expect("OH peak");
    let oh_sigma = sim.h1_peaks[oh_idx].sd_ppm.max(0.25);
    obs_shifts[oh_idx] += 7.5 * oh_sigma;

    let score_cfg = ScoringConfig::default();
    let obs = ObservedSpectra {
        h1_ppm: Some(obs_shifts),
        ..Default::default()
    };
    let sc = score_candidate_against_experiment(&cand, &sim, &obs, &score_cfg).unwrap();
    let h1_es = sc
        .experiment_scores
        .iter()
        .find(|e| e.experiment == ElucidationExperimentKind::H1)
        .unwrap();
    assert_eq!(
        h1_es.missing_count, 1,
        "z~7.5 outlier must be left unmatched (missing)"
    );
    assert_eq!(
        h1_es.spurious_count, 1,
        "z~7.5 outlier must be left unmatched (spurious)"
    );
    let nll = -h1_es.log_likelihood / score_cfg.weight_h1;
    assert!(
        nll <= 8.0 + 2.0,
        "outlier NLL must stay bounded near miss+spur=8.0, got {nll}"
    );
}

#[test]
fn phase38_r2_a3_a4_a5_b4_canonical_dedup_verdict_2d_outlier_and_strict_fields() {
    use nmr_core::chem_analyt::elucidation::{ElucidationVerdict, ObservedH1Peak};

    // A3: permutation- and ring-direction-invariant canonicalization + deduplication in loop.
    for group in [
        vec!["Cc1cccnc1", "Cc1cnccc1", "c1cc(C)cnc1"],
        vec!["CCOC(C)=O", "CC(=O)OCC", "O=C(C)OCC"],
        vec!["NC(c1cccnc1)c1ccccc1O", "Oc1ccccc1C(N)c1cnccc1"],
    ] {
        let keys: Vec<String> = group
            .iter()
            .map(|s| validate_candidate_smiles(s, None).unwrap().canonical_smiles)
            .collect();
        for k in &keys[1..] {
            assert_eq!(k, &keys[0], "respellings diverged: {group:?} -> {keys:?}");
        }
    }

    let sim_cfg = ForwardSimulationConfig::default();
    let score_cfg = ScoringConfig::default();
    let sugg_cfg = SuggestionConfig::default();
    let obs_ea = build_observed_from_sim("CCOC(=O)C", &sim_cfg, 0.02, 0.3, false);
    let dup_res = run_elucidation_loop(
        &[
            "CCOC(C)=O".to_string(),
            "CC(=O)OCC".to_string(),
            "O=C(C)OCC".to_string(),
        ],
        &obs_ea,
        None,
        &sim_cfg,
        &score_cfg,
        &sugg_cfg,
        None,
    )
    .unwrap();
    assert_eq!(
        dup_res.ranked_candidates.len(),
        1,
        "duplicate respellings must collapse to 1 candidate"
    );
    assert!((dup_res.ranked_candidates[0].posterior_prob - 1.0).abs() < 1e-12);

    // A4: Empty observed spectra or single uncompared candidate must NEVER emit Converged.
    let empty_obs = ObservedSpectra::default();
    let empty_res = run_elucidation_loop(
        &["CCOC(=O)C".to_string()],
        &empty_obs,
        None,
        &sim_cfg,
        &score_cfg,
        &sugg_cfg,
        None,
    )
    .unwrap();
    assert_ne!(empty_res.verdict, ElucidationVerdict::Converged);
    assert!(empty_res.summary_note.contains("No usable observed peaks"));

    let empty_lists_obs = ObservedSpectra {
        h1_ppm: Some(vec![]),
        c13_ppm: Some(vec![]),
        ..Default::default()
    };
    let empty_lists_res = run_elucidation_loop(
        &["CCOC(=O)C".to_string(), "CCC(=O)OC".to_string()],
        &empty_lists_obs,
        None,
        &sim_cfg,
        &score_cfg,
        &sugg_cfg,
        None,
    )
    .unwrap();
    assert_ne!(empty_lists_res.verdict, ElucidationVerdict::Converged);

    let single_res = run_elucidation_loop(
        &["CCOC(=O)C".to_string()],
        &obs_ea,
        None,
        &sim_cfg,
        &score_cfg,
        &sugg_cfg,
        None,
    )
    .unwrap();
    assert_ne!(single_res.verdict, ElucidationVerdict::Converged);
    assert!(single_res.summary_note.contains("--expand-isomers"));

    // A5: One 8-sigma outlier in HSQC must stay unmatched at bounded miss+spur cost (~9),
    // never paying 0.5 * 8^2 = 32.
    let ea = validate_candidate_smiles("CCOC(=O)C", None).unwrap();
    let sim = simulate_candidate_spectra(&ea, &sim_cfg, None).unwrap();
    assert!(!sim.hsqc_peaks.is_empty());
    let mut hsqc_obs: Vec<ObservedCrossPeak2D> = sim
        .hsqc_peaks
        .iter()
        .map(|p| ObservedCrossPeak2D {
            f2_ppm: p.f2_ppm,
            f1_ppm: p.f1_ppm,
            carbon_type: None,
        })
        .collect();
    let sd_f1 = sim.hsqc_peaks[0].f1_sd_ppm.max(1.5);
    hsqc_obs[0].f1_ppm += 8.0 * sd_f1;

    let obs_2d = ObservedSpectra {
        hsqc: Some(hsqc_obs),
        ..Default::default()
    };
    let sc_2d = score_candidate_against_experiment(&ea, &sim, &obs_2d, &score_cfg).unwrap();
    let hsqc_es = sc_2d
        .experiment_scores
        .iter()
        .find(|e| e.experiment == ElucidationExperimentKind::Hsqc)
        .unwrap();
    assert_eq!(
        hsqc_es.missing_count, 1,
        "8-sigma 2D outlier must be left unmatched (missing)"
    );
    assert_eq!(
        hsqc_es.spurious_count, 1,
        "8-sigma 2D outlier must be left unmatched (spurious)"
    );
    let nll_2d = -hsqc_es.log_likelihood / score_cfg.weight_hsqc;
    assert!(
        nll_2d <= 12.0,
        "8-sigma 2D outlier NLL must stay bounded near miss+spur, got {nll_2d}"
    );

    // B4 / R3 C2: new peak structs (h1_peaks, c13_peaks) strictly reject unknown fields,
    // while legacy ObservedSpectra and ObservedCrossPeak2D remain backward-compatible.
    let bad_h1 = serde_json::from_str::<ObservedH1Peak>(r#"{"shift_ppm": 4.12, "integration": 2}"#);
    assert!(
        bad_h1.is_err(),
        "expected unknown field 'integration' error on ObservedH1Peak"
    );
    let bad_c13 = serde_json::from_str::<nmr_core::chem_analyt::elucidation::ObservedC13Peak>(
        r#"{"shift_ppm": 60.4, "dept": "CH2"}"#,
    );
    assert!(
        bad_c13.is_err(),
        "expected unknown field 'dept' error on ObservedC13Peak"
    );
    let legacy_obs = serde_json::from_str::<ObservedSpectra>(r#"{"unknown_spectrum": []}"#);
    assert!(
        legacy_obs.is_ok(),
        "legacy unknown fields on ObservedSpectra must deserialize (warned at API boundary)"
    );
    let legacy_2d = serde_json::from_str::<ObservedCrossPeak2D>(
        r#"{"f2_ppm": 4.12, "f1_ppm": 60.4, "intensity": 100.0}"#,
    );
    assert!(
        legacy_2d.is_ok(),
        "legacy unknown fields on ObservedCrossPeak2D must deserialize (warned at API boundary)"
    );
}

#[test]
fn p38_1d_physics_diastereotopic_ch2_detection_and_scoring() {
    use nmr_core::chem_analyt::elucidation::{parse_h1_multiplicity, ObservedH1Peak};

    // 1. ACS quintet/pent/pentet/p aliases
    for raw in ["p", "pent", "pentet", "quint", "quintet", "quin"] {
        assert_eq!(parse_h1_multiplicity(raw).unwrap().orders, vec![5], "{raw}");
    }

    let sim_cfg = ForwardSimulationConfig::default();
    let score_cfg = ScoringConfig::default();

    // 2. Achiral / symmetric controls must NOT flag CH2 as diastereotopic.
    for (name, smi) in [
        ("ethanol", "CCO"),
        ("ethyl acetate", "CCOC(=O)C"),
        ("cyclohexane", "C1CCCCC1"),
    ] {
        let cand = validate_candidate_smiles(smi, None).unwrap();
        let sim = simulate_candidate_spectra(&cand, &sim_cfg, None).unwrap();
        assert!(
            sim.h1_peaks
                .iter()
                .filter(|p| p.group_label == "CH2")
                .all(|p| !p.diastereotopic),
            "{name} must have equivalent CH2 protons: {:?}",
            sim.h1_peaks
        );
    }

    // 3. Chiral / ring-face-nonequivalent controls MUST flag diastereotopic CH2.
    for (name, smi) in [
        ("2-butanol", "CCC(C)O"),
        ("methylcyclohexane", "CC1CCCCC1"),
        ("L-phenylalanine", "N[C@@H](Cc1ccccc1)C(=O)O"),
    ] {
        let cand = validate_candidate_smiles(smi, None).unwrap();
        let sim = simulate_candidate_spectra(&cand, &sim_cfg, None).unwrap();
        assert!(
            sim.h1_peaks
                .iter()
                .any(|p| p.group_label == "CH2" && p.diastereotopic),
            "{name} must flag at least one diastereotopic CH2: {:?}",
            sim.h1_peaks
        );
    }

    // Norbornane: C7 bridge (single bridgehead pair) is equivalent, while C2/C3/C5/C6 are diastereotopic.
    let norb = validate_candidate_smiles("C1CC2CCC1C2", None).unwrap();
    let norb_sim = simulate_candidate_spectra(&norb, &sim_cfg, None).unwrap();
    assert!(
        norb_sim
            .h1_peaks
            .iter()
            .any(|p| p.group_label == "CH2" && p.diastereotopic),
        "norbornane ring CH2s must be diastereotopic"
    );
    assert!(
        norb_sim
            .h1_peaks
            .iter()
            .any(|p| p.group_label == "CH2" && !p.diastereotopic),
        "norbornane C7 bridge CH2 must remain equivalent"
    );

    // 4. Resolved vs unresolved diastereotopic CH2 on 2-butanol.
    let but_cand = validate_candidate_smiles("CCC(C)O", None).unwrap();
    let but_sim = simulate_candidate_spectra(&but_cand, &sim_cfg, None).unwrap();
    let ch2_idx = but_sim
        .h1_peaks
        .iter()
        .position(|p| p.group_label == "CH2" && p.diastereotopic)
        .unwrap();
    let ch2_ppm = but_sim.h1_peaks[ch2_idx].shift_ppm;

    // 4a. Unresolved single 2H peak -> 0 missing, 0 spurious, 0.0 integration cost.
    let mut obs_merged = Vec::new();
    for (i, p) in but_sim.h1_peaks.iter().enumerate() {
        if i == ch2_idx {
            obs_merged.push(ObservedH1Peak {
                shift_ppm: p.shift_ppm,
                integral: Some(2.0),
                multiplicity: None,
                j_hz: None,
            });
        } else {
            obs_merged.push(ObservedH1Peak {
                shift_ppm: p.shift_ppm,
                integral: Some(p.nuclei_count as f64),
                multiplicity: None,
                j_hz: None,
            });
        }
    }
    let sc_merged = score_candidate_against_experiment(
        &but_cand,
        &but_sim,
        &ObservedSpectra {
            h1_peaks: Some(obs_merged),
            ..Default::default()
        },
        &score_cfg,
    )
    .unwrap();
    let h1_merged = sc_merged
        .experiment_scores
        .iter()
        .find(|e| e.experiment == ElucidationExperimentKind::H1)
        .unwrap();
    assert_eq!(h1_merged.missing_count, 0);
    assert_eq!(h1_merged.spurious_count, 0);
    let int_merged = sc_merged
        .evidence_breakdown
        .iter()
        .find(|e| e.evidence_type == "h1_integration")
        .unwrap();
    assert!(
        int_merged.raw_cost.abs() < 1e-12,
        "got {}",
        int_merged.raw_cost
    );

    // 4b. Resolved pair of 1H doublets separated by 0.4 ppm with 2J_gem = 13.0 Hz
    //     -> 0 spurious peaks, exact 0.0 integration cost, and 2J_gem included in J scoring.
    let mut obs_split = Vec::new();
    for (i, p) in but_sim.h1_peaks.iter().enumerate() {
        if i == ch2_idx {
            obs_split.push(ObservedH1Peak {
                shift_ppm: ch2_ppm + 0.20,
                integral: Some(1.0),
                multiplicity: None,
                j_hz: Some(vec![13.0]),
            });
            obs_split.push(ObservedH1Peak {
                shift_ppm: ch2_ppm - 0.20,
                integral: Some(1.0),
                multiplicity: None,
                j_hz: Some(vec![13.0]),
            });
        } else {
            obs_split.push(ObservedH1Peak {
                shift_ppm: p.shift_ppm,
                integral: Some(p.nuclei_count as f64),
                multiplicity: None,
                j_hz: None,
            });
        }
    }
    let sc_split = score_candidate_against_experiment(
        &but_cand,
        &but_sim,
        &ObservedSpectra {
            h1_peaks: Some(obs_split),
            ..Default::default()
        },
        &score_cfg,
    )
    .unwrap();
    let h1_split = sc_split
        .experiment_scores
        .iter()
        .find(|e| e.experiment == ElucidationExperimentKind::H1)
        .unwrap();
    assert_eq!(h1_split.missing_count, 0);
    assert_eq!(
        h1_split.spurious_count, 0,
        "resolved diastereotopic CH2 pair must not incur spurious penalty"
    );
    let int_split = sc_split
        .evidence_breakdown
        .iter()
        .find(|e| e.evidence_type == "h1_integration")
        .unwrap();
    assert!(
        int_split.raw_cost.abs() < 1e-12,
        "resolved 1H+1H diastereotopic CH2 must give 0.0 integration cost, got {}",
        int_split.raw_cost
    );

    // 5. Achiral symmetric CH2 control (ethanol): extra peak near CH2 STILL pays full 4.0 spurious.
    let eth = validate_candidate_smiles("CCO", None).unwrap();
    let eth_sim = simulate_candidate_spectra(&eth, &sim_cfg, None).unwrap();
    let eth_ch2 = eth_sim
        .h1_peaks
        .iter()
        .find(|p| p.group_label == "CH2")
        .unwrap();
    let mut eth_obs: Vec<f64> = eth_sim.h1_peaks.iter().map(|p| p.shift_ppm).collect();
    eth_obs.push(eth_ch2.shift_ppm + 0.30);
    let sc_eth = score_candidate_against_experiment(
        &eth,
        &eth_sim,
        &ObservedSpectra {
            h1_ppm: Some(eth_obs),
            ..Default::default()
        },
        &score_cfg,
    )
    .unwrap();
    let eth_h1 = sc_eth
        .experiment_scores
        .iter()
        .find(|e| e.experiment == ElucidationExperimentKind::H1)
        .unwrap();
    assert_eq!(
        eth_h1.spurious_count, 1,
        "achiral ethanol CH2 must NOT absorb an extra peak"
    );
    assert!(
        eth_h1.total_cost >= 3.9,
        "achiral ethanol spurious peak must pay full ~4.0 penalty, got {}",
        eth_h1.total_cost
    );
}

#[test]
fn p38_1d_physics_overlap_aware_13c_and_1h_matching() {
    let sim_cfg = ForwardSimulationConfig::default();
    let score_cfg = ScoringConfig::default();

    // 1. Coincident 13C pair vs missing carbonyl:
    // Use toluene (4 distinct aromatic signals + CH3; C-ortho/C-meta are nuclei_count=2).
    let tol = validate_candidate_smiles("Cc1ccccc1", None).unwrap();
    let tol_sim = simulate_candidate_spectra(&tol, &sim_cfg, None).unwrap();
    let mut tol_c13: Vec<f64> = tol_sim.c13_peaks.iter().map(|p| p.shift_ppm).collect();

    // 1a. Drop one of two close aromatic peaks (~0.1-1.0 ppm apart): overlap cost << 4.0.
    let mut tol_overlap = tol_c13.clone();
    tol_overlap.sort_by(f64::total_cmp);
    // Merge the two closest aromatic carbons (at high ppm > 120).
    let aro: Vec<usize> = (0..tol_overlap.len())
        .filter(|&i| tol_overlap[i] > 120.0)
        .collect();
    assert!(aro.len() >= 2);
    let mut best_pair = (aro[0], aro[1]);
    let mut best_gap = f64::INFINITY;
    for w in aro.windows(2) {
        let gap = (tol_overlap[w[1]] - tol_overlap[w[0]]).abs();
        if gap < best_gap {
            best_gap = gap;
            best_pair = (w[0], w[1]);
        }
    }
    let merged_ppm = 0.5 * (tol_overlap[best_pair.0] + tol_overlap[best_pair.1]);
    tol_overlap[best_pair.0] = merged_ppm;
    tol_overlap.remove(best_pair.1);
    let sc_ov = score_candidate_against_experiment(
        &tol,
        &tol_sim,
        &ObservedSpectra {
            c13_ppm: Some(tol_overlap),
            ..Default::default()
        },
        &score_cfg,
    )
    .unwrap();
    let c13_ov = sc_ov
        .experiment_scores
        .iter()
        .find(|e| e.experiment == ElucidationExperimentKind::C13)
        .unwrap();
    assert_eq!(c13_ov.missing_count, 1);
    assert!(
        c13_ov.total_cost < 3.0,
        "coincident 13C pair (gap={best_gap:.2}) should pay overlap cost < 3.0, got {}",
        c13_ov.total_cost
    );

    // 1b. Exact 1-to-1 line count still beats the overlapped spectrum (overlap_prior > 0).
    let sc_exact = score_candidate_against_experiment(
        &tol,
        &tol_sim,
        &ObservedSpectra {
            c13_ppm: Some(tol_c13.clone()),
            ..Default::default()
        },
        &score_cfg,
    )
    .unwrap();
    let c13_exact = sc_exact
        .experiment_scores
        .iter()
        .find(|e| e.experiment == ElucidationExperimentKind::C13)
        .unwrap();
    assert!(c13_exact.total_cost < c13_ov.total_cost);

    // 1c. Symmetry-split 2C peak (nuclei_count == 2) pays bounded ~1.0 cost,
    //     while splitting a 1C peak (CH3, nuclei_count == 1) STILL pays full 4.0 spurious penalty.
    let two_c = tol_sim
        .c13_peaks
        .iter()
        .find(|p| p.nuclei_count >= 2)
        .expect("toluene has 2C aromatic peaks");
    let mut tol_split_2c = tol_c13.clone();
    tol_split_2c.push(two_c.shift_ppm + 0.25);
    let sc_split2 = score_candidate_against_experiment(
        &tol,
        &tol_sim,
        &ObservedSpectra {
            c13_ppm: Some(tol_split_2c),
            ..Default::default()
        },
        &score_cfg,
    )
    .unwrap();
    let c13_split2 = sc_split2
        .experiment_scores
        .iter()
        .find(|e| e.experiment == ElucidationExperimentKind::C13)
        .unwrap();
    assert!(
        c13_split2.total_cost < 2.5,
        "splitting a 2C symmetry peak should pay overlap cost < 2.5, got {}",
        c13_split2.total_cost
    );

    let one_c = tol_sim
        .c13_peaks
        .iter()
        .find(|p| p.nuclei_count == 1 && p.shift_ppm < 50.0)
        .expect("toluene has 1C methyl peak");
    tol_c13.push(one_c.shift_ppm + 0.25);
    let sc_split1 = score_candidate_against_experiment(
        &tol,
        &tol_sim,
        &ObservedSpectra {
            c13_ppm: Some(tol_c13),
            ..Default::default()
        },
        &score_cfg,
    )
    .unwrap();
    let c13_split1 = sc_split1
        .experiment_scores
        .iter()
        .find(|e| e.experiment == ElucidationExperimentKind::C13)
        .unwrap();
    assert!(
        c13_split1.total_cost >= 3.9,
        "splitting a 1C peak must still pay full ~4.0 spurious penalty, got {}",
        c13_split1.total_cost
    );

    // 1d. Distant missing carbonyl (ethyl acetate C=O at ~171 ppm dropped) STILL pays full 4.0.
    let ea = validate_candidate_smiles("CCOC(=O)C", None).unwrap();
    let ea_sim = simulate_candidate_spectra(&ea, &sim_cfg, None).unwrap();
    let ea_no_co: Vec<f64> = ea_sim
        .c13_peaks
        .iter()
        .filter(|p| p.shift_ppm < 150.0)
        .map(|p| p.shift_ppm)
        .collect();
    let sc_no_co = score_candidate_against_experiment(
        &ea,
        &ea_sim,
        &ObservedSpectra {
            c13_ppm: Some(ea_no_co),
            ..Default::default()
        },
        &score_cfg,
    )
    .unwrap();
    let c13_no_co = sc_no_co
        .experiment_scores
        .iter()
        .find(|e| e.experiment == ElucidationExperimentKind::C13)
        .unwrap();
    assert!(
        c13_no_co.total_cost >= 3.9,
        "missing isolated carbonyl must still pay full ~4.0 penalty, got {}",
        c13_no_co.total_cost
    );

    // N2: 13C overlap/extra-peak scoring MUST be strictly independent of input list order.
    let pxy = validate_candidate_smiles("Cc1ccc(C)cc1", None).unwrap();
    let pxy_sim = simulate_candidate_spectra(&pxy, &sim_cfg, None).unwrap();
    let mut base_list: Vec<f64> = pxy_sim.c13_peaks.iter().map(|p| p.shift_ppm).collect();
    let aro_2c = pxy_sim
        .c13_peaks
        .iter()
        .find(|p| p.nuclei_count >= 2 && p.shift_ppm > 100.0)
        .expect("p-xylene has 2C/4C aromatic peaks");
    // Append three competing extra peaks at asymmetric distances around the multi-carbon peak.
    base_list.push(aro_2c.shift_ppm - 0.15);
    base_list.push(aro_2c.shift_ppm + 0.85);
    base_list.push(aro_2c.shift_ppm - 1.90);

    let mut asc = base_list.clone();
    asc.sort_by(f64::total_cmp);
    let mut desc = asc.clone();
    desc.reverse();
    let mut shuf = vec![asc[asc.len() - 1], asc[1], asc[asc.len() - 2], asc[0]];
    for &v in &asc[2..asc.len() - 2] {
        shuf.push(v);
    }

    let score_order = |list: Vec<f64>| {
        let sc = score_candidate_against_experiment(
            &pxy,
            &pxy_sim,
            &ObservedSpectra {
                c13_ppm: Some(list),
                ..Default::default()
            },
            &score_cfg,
        )
        .unwrap();
        (sc.total_cost, sc.log_likelihood)
    };
    let (c_asc, ll_asc) = score_order(asc);
    let (c_desc, ll_desc) = score_order(desc);
    let (c_shuf, ll_shuf) = score_order(shuf);
    assert!(
        (c_asc - c_desc).abs() < 1e-12 && (ll_asc - ll_desc).abs() < 1e-12,
        "asc vs desc differed: ({c_asc}, {ll_asc}) vs ({c_desc}, {ll_desc})"
    );
    assert!(
        (c_asc - c_shuf).abs() < 1e-12 && (ll_asc - ll_shuf).abs() < 1e-12,
        "asc vs shuf differed: ({c_asc}, {ll_asc}) vs ({c_shuf}, {ll_shuf})"
    );
}
