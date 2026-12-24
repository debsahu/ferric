//! Integration tests for `nmr_core::evidence_graph` (`T30.5`).
//!
//! Verifies 3-layer separation (`Observations -> Resonances -> MolecularTargets`),
//! cross-spectrum (`1H`, `13C`, `HSQC`, `HMBC`, `COSY`) queries, ambiguous swap sets for
//! unresolved diastereotopic CH2 protons / competing regioisomers, referential-integrity
//! validation, non-cascade deletion refusal, `AutoAssign1DResult` bridging, and JSON round-trip.

use nmr_core::chem_analyt::nmr_predict::{
    predict_nmr_with_options, NmrNucleus, NmrPredictOptions, NmrPredictorMode,
};
use nmr_core::chem_analyt::AnalytMol;
use nmr_core::chem_assign::{auto_assign_1d_to_structure, ExperimentalPeak1D, PredictedGroup1D};
use nmr_core::evidence_graph::{
    AlternativePairing, AssignmentAlternativeCandidate, AssignmentAlternativeSet, AssignmentLink,
    AssignmentMode, EvidenceGraph, EvidenceNucleus, ExperimentKind, MolecularTarget,
    MultipletFitSummary, ReferencingAudit, ResonanceEntity, SpectralAnchor, SpectralObservation,
};
use nmr_core::reaction_monitor::{
    detect_reacting_mixture_drift, synthesize_five_component_reaction, DriftDetectionConfig,
    MultiModalityKind, MultiModalitySlot, ReactionAnalysisSummary, SyntheticReactionConfig,
};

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
    let graph = EvidenceGraph::from_chem_assignments(&assign, "Ethyl acetate 1H")
        .expect("bridge to evidence graph");
    graph.validate().expect("valid bridged graph");
    assert_eq!(graph.observations.len(), 3);
    assert_eq!(graph.resonances.len(), 3);
    assert_eq!(graph.targets.len(), groups.len());
    assert!(!graph.links.is_empty());
}

#[test]
fn test_legacy_json_without_multi_modality_deserializes() {
    let g = sample_cross_spectrum_graph();
    let mut val: serde_json::Value = serde_json::to_value(&g).expect("to_value");
    val.as_object_mut()
        .expect("object")
        .remove("multi_modality");
    let legacy_json = serde_json::to_string_pretty(&val).expect("legacy json");
    let parsed = EvidenceGraph::from_json_str(&legacy_json).expect("legacy parse + validate");
    assert!(parsed.multi_modality.is_empty());
    assert_eq!(parsed.observations.len(), g.observations.len());
}

#[test]
fn test_multi_modality_slot_validation_and_duplicate_id() {
    let mut g = EvidenceGraph::new(Some("reaction_test".to_string()), None);

    let ms_slot = MultiModalitySlot {
        id: "mm_ms_1".to_string(),
        species_label: "P".to_string(),
        evidence: MultiModalityKind::MsHrms {
            mz: 284.1289,
            adduct: "[M+H]+".to_string(),
            mass_error_ppm: Some(-0.8),
            isotope_pattern_score: Some(0.96),
        },
        source_note: "Orbitrap HRMS".to_string(),
    };
    g.add_multi_modality_slot(ms_slot.clone())
        .expect("valid HRMS slot");

    let ir_slot = MultiModalitySlot {
        id: "mm_ir_1".to_string(),
        species_label: "I".to_string(),
        evidence: MultiModalityKind::IrBand {
            wavenumber_cm1: 1715.0,
            assignment: "C=O stretch".to_string(),
            relative_intensity: Some(0.85),
        },
        source_note: "ReactIR".to_string(),
    };
    g.add_multi_modality_slot(ir_slot).expect("valid IR slot");

    let lc_slot = MultiModalitySlot {
        id: "mm_lc_1".to_string(),
        species_label: "P".to_string(),
        evidence: MultiModalityKind::LcUvPeak {
            retention_time_min: 4.32,
            wavelength_nm: Some(254.0),
            area_pct: Some(72.5),
        },
        source_note: "LC-UV 254 nm".to_string(),
    };
    g.add_multi_modality_slot(lc_slot)
        .expect("valid LC-UV slot");

    // Duplicate ID rejected atomically
    let dup_err = g.add_multi_modality_slot(ms_slot).unwrap_err();
    assert_eq!(dup_err.code, "DUPLICATE_ID");
    assert_eq!(g.multi_modality.len(), 3);

    // Non-finite numeric fields rejected across all three variants
    let bad_slots = vec![
        MultiModalitySlot {
            id: "bad_ms_nan".to_string(),
            species_label: "P".to_string(),
            evidence: MultiModalityKind::MsHrms {
                mz: f64::NAN,
                adduct: "[M+H]+".to_string(),
                mass_error_ppm: None,
                isotope_pattern_score: None,
            },
            source_note: String::new(),
        },
        MultiModalitySlot {
            id: "bad_ms_err_inf".to_string(),
            species_label: "P".to_string(),
            evidence: MultiModalityKind::MsHrms {
                mz: 200.0,
                adduct: "[M+H]+".to_string(),
                mass_error_ppm: Some(f64::INFINITY),
                isotope_pattern_score: None,
            },
            source_note: String::new(),
        },
        MultiModalitySlot {
            id: "bad_ms_iso_nan".to_string(),
            species_label: "P".to_string(),
            evidence: MultiModalityKind::MsHrms {
                mz: 200.0,
                adduct: "[M+H]+".to_string(),
                mass_error_ppm: None,
                isotope_pattern_score: Some(f64::NAN),
            },
            source_note: String::new(),
        },
        MultiModalitySlot {
            id: "bad_ir_nan".to_string(),
            species_label: "I".to_string(),
            evidence: MultiModalityKind::IrBand {
                wavenumber_cm1: f64::NAN,
                assignment: "C=O".to_string(),
                relative_intensity: None,
            },
            source_note: String::new(),
        },
        MultiModalitySlot {
            id: "bad_ir_rel_inf".to_string(),
            species_label: "I".to_string(),
            evidence: MultiModalityKind::IrBand {
                wavenumber_cm1: 1700.0,
                assignment: "C=O".to_string(),
                relative_intensity: Some(f64::NEG_INFINITY),
            },
            source_note: String::new(),
        },
        MultiModalitySlot {
            id: "bad_lc_rt_nan".to_string(),
            species_label: "P".to_string(),
            evidence: MultiModalityKind::LcUvPeak {
                retention_time_min: f64::NAN,
                wavelength_nm: Some(254.0),
                area_pct: Some(50.0),
            },
            source_note: String::new(),
        },
        MultiModalitySlot {
            id: "bad_lc_wl_inf".to_string(),
            species_label: "P".to_string(),
            evidence: MultiModalityKind::LcUvPeak {
                retention_time_min: 1.5,
                wavelength_nm: Some(f64::INFINITY),
                area_pct: Some(50.0),
            },
            source_note: String::new(),
        },
        MultiModalitySlot {
            id: "bad_lc_area_oob".to_string(),
            species_label: "P".to_string(),
            evidence: MultiModalityKind::LcUvPeak {
                retention_time_min: 1.5,
                wavelength_nm: Some(254.0),
                area_pct: Some(150.0),
            },
            source_note: String::new(),
        },
    ];
    for bad in bad_slots {
        let e = g.add_multi_modality_slot(bad).unwrap_err();
        assert_eq!(e.code, "INVALID_MULTI_MODALITY");
    }
    assert_eq!(g.multi_modality.len(), 3);
    g.validate().expect("graph remains valid after rejections");
}

#[test]
fn test_attach_reaction_summary_idempotent_and_atomic() {
    let cfg = SyntheticReactionConfig::default();
    let (series, truth) = synthesize_five_component_reaction(&cfg, 2.5e-3, 1.2e-3);
    let drift_cfg = DriftDetectionConfig {
        excluded_windows_ppm: vec![(truth.internal_std_ppm - 0.15, truth.internal_std_ppm + 0.15)],
        ..DriftDetectionConfig::default()
    };
    let drift = detect_reacting_mixture_drift(&series, &drift_cfg).expect("drift report");
    assert!(drift.is_reacting);

    let summary = ReactionAnalysisSummary {
        series_label: series.label.clone(),
        drift,
        trajectories: None,
        best_kinetic_fit: None,
        model_comparison: Vec::new(),
        mcr_als: None,
        multi_modality: vec![
            MultiModalitySlot {
                id: "mm_rxn_ms".to_string(),
                species_label: "P".to_string(),
                evidence: MultiModalityKind::MsHrms {
                    mz: 312.159,
                    adduct: "[M+Na]+".to_string(),
                    mass_error_ppm: Some(0.5),
                    isotope_pattern_score: Some(0.94),
                },
                source_note: "HRMS confirmation".to_string(),
            },
            MultiModalitySlot {
                id: "mm_rxn_ir".to_string(),
                species_label: "I".to_string(),
                evidence: MultiModalityKind::IrBand {
                    wavenumber_cm1: 2210.0,
                    assignment: "C#N stretch".to_string(),
                    relative_intensity: Some(0.6),
                },
                source_note: "in-situ IR".to_string(),
            },
        ],
    };

    let mut g = EvidenceGraph::new(Some("rxn".to_string()), None);
    g.attach_reaction_summary(&summary)
        .expect("first attach succeeds");
    let obs_count = g.observations.len();
    let mm_count = g.multi_modality.len();
    assert!(obs_count > 0);
    assert_eq!(mm_count, 2);

    // Repeating the call is completely idempotent
    g.attach_reaction_summary(&summary)
        .expect("second attach idempotent");
    assert_eq!(g.observations.len(), obs_count);
    assert_eq!(g.multi_modality.len(), mm_count);

    // Internal duplicate ID inside a single summary rolls back atomically
    let mut bad_summary = summary.clone();
    bad_summary.multi_modality.push(MultiModalitySlot {
        id: "mm_dup".to_string(),
        species_label: "A".to_string(),
        evidence: MultiModalityKind::IrBand {
            wavenumber_cm1: 1650.0,
            assignment: "alkene".to_string(),
            relative_intensity: None,
        },
        source_note: String::new(),
    });
    bad_summary.multi_modality.push(MultiModalitySlot {
        id: "mm_dup".to_string(),
        species_label: "B".to_string(),
        evidence: MultiModalityKind::IrBand {
            wavenumber_cm1: 1660.0,
            assignment: "alkene".to_string(),
            relative_intensity: None,
        },
        source_note: String::new(),
    });
    let mut g2 = EvidenceGraph::new(Some("rollback".to_string()), None);
    let errs = g2.attach_reaction_summary(&bad_summary).unwrap_err();
    assert!(errs.iter().any(|e| e.code == "DUPLICATE_ID"));
    assert!(g2.observations.is_empty());
    assert!(g2.multi_modality.is_empty());

    // Round-trip serialization preserves multi_modality
    let json = g.to_json_pretty().expect("serialize");
    let roundtrip = EvidenceGraph::from_json_str(&json).expect("roundtrip");
    assert_eq!(roundtrip, g);
}
