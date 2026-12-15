//! Integration tests for `nmr_core::evidence_graph` (`T30.5`).
//!
//! Verifies 3-layer separation (`Observations -> Resonances -> MolecularTargets`),
//! cross-spectrum (`1H`, `13C`, `HSQC`, `HMBC`, `COSY`) queries, ambiguous swap sets for
//! unresolved diastereotopic CH2 protons / competing regioisomers, referential-integrity
//! validation, non-cascade deletion refusal, `AutoAssign1DResult` bridging, and JSON round-trip.

use nmr_core::evidence_graph::{
    AlternativePairing, AssignmentAlternativeCandidate, AssignmentAlternativeSet, AssignmentLink,
    AssignmentMode, EvidenceGraph, EvidenceNucleus, ExperimentKind, MolecularTarget,
    MultipletFitSummary, ReferencingAudit, ResonanceEntity, SpectralAnchor, SpectralObservation,
};
use nmr_core::octet_analyt::nmr_predict::{
    predict_nmr_with_options, NmrNucleus, NmrPredictOptions, NmrPredictorMode,
};
use nmr_core::octet_analyt::AnalytMol;
use nmr_core::octet_assign::{auto_assign_1d_to_structure, ExperimentalPeak1D, PredictedGroup1D};

fn sample_cross_spectrum_graph() -> EvidenceGraph {
    let mut g = EvidenceGraph::new(
        Some("Ethyl (S)-3-hydroxybutanoate".to_string()),
        Some("O=C(OCC)C[C@@H](O)C".to_string()),
    );

    g.observations.push(SpectralObservation {
        id: "obs_h1_4a".to_string(),
        experiment: ExperimentKind::H1,
        experiment_label: "1H CDCl3 500 MHz".to_string(),
        anchor: SpectralAnchor::Point1D {
            ppm: 2.48,
            lo_ppm: 2.43,
            hi_ppm: 2.53,
        },
        referencing: Some(ReferencingAudit {
            reference_compound: "TMS".to_string(),
            f2_offset_ppm: 0.0,
            f1_offset_ppm: None,
            notes: "Internal TMS 0.00 ppm".to_string(),
        }),
        fit_summary: Some(MultipletFitSummary {
            multiplicity: "dd".to_string(),
            couplings_hz: vec![-16.2, 3.8],
            fwhm_hz: Some(0.95),
            rms_residual: Some(0.002),
            r_squared: Some(0.9994),
            integral: Some(1.0),
        }),
        assigned_resonance_ids: vec!["res_h4a".to_string()],
        notes: "Downfield CH2 diastereotopic proton".to_string(),
    });

    g.observations.push(SpectralObservation {
        id: "obs_h1_4b".to_string(),
        experiment: ExperimentKind::H1,
        experiment_label: "1H CDCl3 500 MHz".to_string(),
        anchor: SpectralAnchor::Point1D {
            ppm: 2.39,
            lo_ppm: 2.34,
            hi_ppm: 2.44,
        },
        referencing: None,
        fit_summary: Some(MultipletFitSummary {
            multiplicity: "dd".to_string(),
            couplings_hz: vec![-16.2, 8.9],
            fwhm_hz: Some(0.95),
            rms_residual: Some(0.002),
            r_squared: Some(0.9993),
            integral: Some(1.0),
        }),
        assigned_resonance_ids: vec!["res_h4b".to_string()],
        notes: "Upfield CH2 diastereotopic proton".to_string(),
    });

    g.observations.push(SpectralObservation {
        id: "obs_hsqc_c4_ha".to_string(),
        experiment: ExperimentKind::Hsqc,
        experiment_label: "1H-13C HSQC ED".to_string(),
        anchor: SpectralAnchor::CrossPeak2D {
            f2_ppm: 2.48,
            f1_ppm: 42.9,
            f2_tol_ppm: 0.02,
            f1_tol_ppm: 0.3,
        },
        referencing: None,
        fit_summary: None,
        assigned_resonance_ids: vec!["res_h4a".to_string(), "res_c4".to_string()],
        notes: "Negative CH2 phase in multiplicity-edited HSQC".to_string(),
    });

    g.observations.push(SpectralObservation {
        id: "obs_hmbc_h4a_c1".to_string(),
        experiment: ExperimentKind::Hmbc,
        experiment_label: "1H-13C HMBC".to_string(),
        anchor: SpectralAnchor::CrossPeak2D {
            f2_ppm: 2.48,
            f1_ppm: 172.8,
            f2_tol_ppm: 0.02,
            f1_tol_ppm: 0.4,
        },
        referencing: None,
        fit_summary: None,
        assigned_resonance_ids: vec!["res_h4a".to_string(), "res_c1".to_string()],
        notes: "2J(C,H) correlation to ester carbonyl".to_string(),
    });

    g.observations.push(SpectralObservation {
        id: "obs_unassigned_solvent".to_string(),
        experiment: ExperimentKind::H1,
        experiment_label: "1H CDCl3 500 MHz".to_string(),
        anchor: SpectralAnchor::Point1D {
            ppm: 7.26,
            lo_ppm: 7.24,
            hi_ppm: 7.28,
        },
        referencing: None,
        fit_summary: None,
        assigned_resonance_ids: vec![],
        notes: "Residual CHCl3".to_string(),
    });

    g.resonances = vec![
        ResonanceEntity {
            id: "res_h4a".to_string(),
            label: "H-4a (2.48)".to_string(),
            nucleus: EvidenceNucleus::H1,
            shift_ppm: 2.48,
            sd_ppm: Some(0.02),
            observation_ids: vec![
                "obs_h1_4a".to_string(),
                "obs_hsqc_c4_ha".to_string(),
                "obs_hmbc_h4a_c1".to_string(),
            ],
        },
        ResonanceEntity {
            id: "res_h4b".to_string(),
            label: "H-4b (2.39)".to_string(),
            nucleus: EvidenceNucleus::H1,
            shift_ppm: 2.39,
            sd_ppm: Some(0.02),
            observation_ids: vec!["obs_h1_4b".to_string()],
        },
        ResonanceEntity {
            id: "res_c4".to_string(),
            label: "C-4 (42.9)".to_string(),
            nucleus: EvidenceNucleus::C13,
            shift_ppm: 42.9,
            sd_ppm: Some(0.3),
            observation_ids: vec!["obs_hsqc_c4_ha".to_string()],
        },
        ResonanceEntity {
            id: "res_c1".to_string(),
            label: "C-1 (172.8)".to_string(),
            nucleus: EvidenceNucleus::C13,
            shift_ppm: 172.8,
            sd_ppm: Some(0.3),
            observation_ids: vec!["obs_hmbc_h4a_c1".to_string()],
        },
    ];

    g.targets = vec![
        MolecularTarget {
            id: "tgt_c4".to_string(),
            label: "C4 (CH2)".to_string(),
            atom_indices: vec![3],
            sdf_atom_numbers: vec![4],
            component_label: None,
        },
        MolecularTarget {
            id: "tgt_c1".to_string(),
            label: "C1 (C=O)".to_string(),
            atom_indices: vec![0],
            sdf_atom_numbers: vec![1],
            component_label: None,
        },
        MolecularTarget {
            id: "tgt_h4_pro_r".to_string(),
            label: "H-4 pro-R".to_string(),
            atom_indices: vec![3],
            sdf_atom_numbers: vec![4],
            component_label: None,
        },
        MolecularTarget {
            id: "tgt_h4_pro_s".to_string(),
            label: "H-4 pro-S".to_string(),
            atom_indices: vec![3],
            sdf_atom_numbers: vec![4],
            component_label: None,
        },
    ];

    g.links = vec![
        AssignmentLink {
            id: "lnk_c4".to_string(),
            resonance_id: "res_c4".to_string(),
            target_id: "tgt_c4".to_string(),
            mode: AssignmentMode::Exact,
            confidence: 0.98,
            locked: true,
            rationale: "Edited HSQC + HMBC establish C-4".to_string(),
        },
        AssignmentLink {
            id: "lnk_c1".to_string(),
            resonance_id: "res_c1".to_string(),
            target_id: "tgt_c1".to_string(),
            mode: AssignmentMode::Exact,
            confidence: 0.99,
            locked: true,
            rationale: "172.8 ppm carbonyl + 2J HMBC from H-4".to_string(),
        },
    ];

    // Unresolved diastereotopic pro-R / pro-S swap set for H4a/H4b
    g.alternative_sets.push(AssignmentAlternativeSet {
        id: "alt_ch2_c4".to_string(),
        label: "C-4 diastereotopic CH2 stereospecific swap set".to_string(),
        candidates: vec![
            AssignmentAlternativeCandidate {
                candidate_id: "cand_1".to_string(),
                pairings: vec![
                    AlternativePairing {
                        resonance_id: "res_h4a".to_string(),
                        target_id: "tgt_h4_pro_r".to_string(),
                    },
                    AlternativePairing {
                        resonance_id: "res_h4b".to_string(),
                        target_id: "tgt_h4_pro_s".to_string(),
                    },
                ],
                posterior_prob: Some(0.55),
                note: "Option 1: 2.48=pro-R, 2.39=pro-S".to_string(),
            },
            AssignmentAlternativeCandidate {
                candidate_id: "cand_2".to_string(),
                pairings: vec![
                    AlternativePairing {
                        resonance_id: "res_h4a".to_string(),
                        target_id: "tgt_h4_pro_s".to_string(),
                    },
                    AlternativePairing {
                        resonance_id: "res_h4b".to_string(),
                        target_id: "tgt_h4_pro_r".to_string(),
                    },
                ],
                posterior_prob: Some(0.45),
                note: "Option 2: 2.48=pro-S, 2.39=pro-R".to_string(),
            },
        ],
    });

    g
}

#[test]
fn test_cross_spectrum_validation_queries_and_json_roundtrip() {
    let g = sample_cross_spectrum_graph();
    g.validate().expect("valid cross-spectrum evidence graph");

    // Cross-spectrum lookup from target C-1 must find HMBC via H-4a even across 2 spectra
    let obs_c1 = g.observations_for_target("tgt_c1");
    assert_eq!(obs_c1.len(), 1);
    assert_eq!(obs_c1[0].id, "obs_hmbc_h4a_c1");

    // Observations supporting pro-R CH2 target span 1H, HSQC, and HMBC via both swap candidates
    let obs_pr = g.observations_for_target("tgt_h4_pro_r");
    assert_eq!(obs_pr.len(), 4);

    // Reverse lookup from HSQC peak finds C-4 (Exact) + pro-R/pro-S (Ambiguous)
    let hsqc_tgts = g.targets_for_observation("obs_hsqc_c4_ha");
    assert_eq!(hsqc_tgts.len(), 3);
    assert!(hsqc_tgts
        .iter()
        .any(|(t, m)| t.id == "tgt_c4" && *m == AssignmentMode::Exact));
    assert!(hsqc_tgts
        .iter()
        .any(|(t, m)| t.id == "tgt_h4_pro_r" && *m == AssignmentMode::Ambiguous));

    // Window query
    let h_win = g.resonances_in_ppm_window(&EvidenceNucleus::H1, 2.35, 2.50);
    assert_eq!(h_win.len(), 2);

    // Residual CHCl3 has no target
    let unassigned = g.unassigned_observations();
    assert_eq!(unassigned.len(), 1);
    assert_eq!(unassigned[0].id, "obs_unassigned_solvent");

    // Lossless JSON round-trip
    let json = g.to_json_pretty().expect("serialize");
    let parsed = EvidenceGraph::from_json_str(&json).expect("round-trip parse + validate");
    assert_eq!(parsed, g);
}

#[test]
fn test_referential_integrity_dangling_conflict_and_delete_guards() {
    let mut g = sample_cross_spectrum_graph();

    // 1. Dangling link target rejected atomically
    let bad_link = AssignmentLink {
        id: "lnk_bad".to_string(),
        resonance_id: "res_c1".to_string(),
        target_id: "tgt_nonexistent".to_string(),
        mode: AssignmentMode::Exact,
        confidence: 0.9,
        locked: false,
        rationale: "missing".to_string(),
    };
    assert!(g.add_link(bad_link).is_err());
    assert!(g.validate().is_ok(), "failed add must leave graph clean");

    // 2. Conflict: cannot add an Exact link to a resonance already in an active swap set
    let conflict_link = AssignmentLink {
        id: "lnk_conflict".to_string(),
        resonance_id: "res_h4a".to_string(),
        target_id: "tgt_h4_pro_r".to_string(),
        mode: AssignmentMode::Exact,
        confidence: 0.95,
        locked: true,
        rationale: "illegal exact overclaim".to_string(),
    };
    let err_conflict = g.add_link(conflict_link).unwrap_err();
    assert_eq!(err_conflict.code, "EXACT_VS_ALTERNATIVE_CONFLICT");

    // 3. Duplicate mapping candidate inside swap set rejected
    let dup_alt = AssignmentAlternativeSet {
        id: "alt_dup".to_string(),
        label: "dup test".to_string(),
        candidates: vec![
            AssignmentAlternativeCandidate {
                candidate_id: "a".to_string(),
                pairings: vec![AlternativePairing {
                    resonance_id: "res_c4".to_string(),
                    target_id: "tgt_c4".to_string(),
                }],
                posterior_prob: None,
                note: String::new(),
            },
            AssignmentAlternativeCandidate {
                candidate_id: "b".to_string(),
                pairings: vec![AlternativePairing {
                    resonance_id: "res_c4".to_string(),
                    target_id: "tgt_c4".to_string(),
                }],
                posterior_prob: None,
                note: String::new(),
            },
        ],
    };
    assert!(g.add_alternative_set(dup_alt).is_err());

    // 4. Non-cascade delete of referenced target/resonance/observation refused
    assert!(g.remove_observation("obs_h1_4a", false).is_err());
    assert!(g.remove_resonance("res_c1", false).is_err());
    assert!(g.remove_target("tgt_c4", false).is_err());

    // 5. Cascade delete cleanly removes target + prunes swap sets without dangling IDs
    g.remove_target("tgt_h4_pro_r", true)
        .expect("cascade delete target");
    g.validate()
        .expect("graph remains valid after partial cascade");
    assert_eq!(g.alternative_sets.len(), 1);
    assert!(g.alternative_sets[0]
        .candidates
        .iter()
        .all(|c| c.pairings.iter().all(|p| p.target_id != "tgt_h4_pro_r")));
    g.remove_target("tgt_h4_pro_s", true)
        .expect("cascade delete second swapped target");
    assert!(g.alternative_sets.is_empty());
    g.validate().expect("graph remains valid after cascade");
}

#[test]
fn test_bridge_from_auto_assign_1d_result() {
    let mol = AnalytMol::from_smiles("CC(=O)OCC").expect("ethyl acetate");
    let opts = NmrPredictOptions {
        mode: NmrPredictorMode::Ensemble,
        ..Default::default()
    };
    let pred = predict_nmr_with_options(&mol, NmrNucleus::H1, Some("CDCl3"), &opts);
    let groups = PredictedGroup1D::from_nmr_prediction(&pred);
    let peaks = vec![
        ExperimentalPeak1D {
            peak_idx: 0,
            ppm: 4.12,
            integral: Some(2.0),
            multiplicity: Some("q".to_string()),
            couplings_hz: vec![7.1],
            intensity: 1.0,
        },
        ExperimentalPeak1D {
            peak_idx: 1,
            ppm: 2.05,
            integral: Some(3.0),
            multiplicity: Some("s".to_string()),
            couplings_hz: vec![],
            intensity: 1.5,
        },
        ExperimentalPeak1D {
            peak_idx: 2,
            ppm: 1.26,
            integral: Some(3.0),
            multiplicity: Some("t".to_string()),
            couplings_hz: vec![7.1],
            intensity: 1.0,
        },
    ];
    let assign = auto_assign_1d_to_structure(&groups, &peaks, "1H", 400.0, "CDCl3");
    let graph = EvidenceGraph::from_octet_assignments(&assign, "Ethyl acetate 1H")
        .expect("bridge to evidence graph");
    graph.validate().expect("valid bridged graph");
    assert_eq!(graph.observations.len(), 3);
    assert_eq!(graph.resonances.len(), 3);
    assert_eq!(graph.targets.len(), groups.len());
    assert!(!graph.links.is_empty());
}
