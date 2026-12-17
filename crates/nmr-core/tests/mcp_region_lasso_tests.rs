//! Integration tests for Phase 30 T30.6 interactive region-lasso MCP tools and
//! `EvidenceGraph` annotation bridge (`get_active_selection`, `annotate_evidence_region`,
//! `propose_assignment_alternatives`).

use serde_json::{json, Value};

use nmr_core::evidence_graph::{
    AlternativePairing, AssignmentAlternativeCandidate, AssignmentAlternativeSet, AssignmentLink,
    AssignmentMode, EvidenceGraph, EvidenceNucleus, ExperimentKind, MolecularTarget,
    MultipletFitSummary, ReferencingAudit, ResonanceEntity, SpectralAnchor, SpectralObservation,
};
use nmr_core::mcp::{
    format_selection_context_prompt, handle_mcp_json_request, ActiveRegionSelection, McpAccessMode,
    McpSecurityPolicy, McpServer, McpUiSnapshot, RegionMultipletSummary, RegionPeakSummary,
    ERR_READ_ONLY_DENIED, MCP_PROTOCOL_VERSION,
};
use nmr_core::qm_multiplet::{
    evaluate_qm_spectrum, fit_qm_multiplet, simulate_qm_transitions, QmCoupling, QmFitConfig,
    QmLineshapeConfig, QmSpin, QmSpinSystem,
};

fn call_tool(server: &mut McpServer, id: u64, name: &str, args: Value) -> Value {
    let raw = handle_mcp_json_request(
        server,
        &serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "name": name,
                "arguments": args
            }
        }))
        .expect("serialize tool call"),
    )
    .expect("JSON-RPC response");
    serde_json::from_str(&raw).expect("parse JSON-RPC response")
}

fn sample_evidence_graph_with_swap_targets() -> EvidenceGraph {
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
            lo_ppm: 2.44,
            hi_ppm: 2.52,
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
        id: "obs_hsqc_c4_ha".to_string(),
        experiment: ExperimentKind::Hsqc,
        experiment_label: "1H-13C HSQC ED".to_string(),
        anchor: SpectralAnchor::CrossPeak2D {
            f2_ppm: 2.48,
            f1_ppm: 42.9,
            f2_tol_ppm: 0.03,
            f1_tol_ppm: 0.4,
        },
        referencing: None,
        fit_summary: None,
        assigned_resonance_ids: vec!["res_h4a".to_string(), "res_c4".to_string()],
        notes: "Negative CH2 phase".to_string(),
    });

    g.observations.push(SpectralObservation {
        id: "obs_h1_chcl3".to_string(),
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
        notes: "Residual solvent".to_string(),
    });

    g.observations.push(SpectralObservation {
        id: "obs_h1_unlinked_in_win".to_string(),
        experiment: ExperimentKind::H1,
        experiment_label: "1H CDCl3 500 MHz".to_string(),
        anchor: SpectralAnchor::Region1D {
            lo_ppm: 2.40,
            hi_ppm: 2.42,
        },
        referencing: None,
        fit_summary: None,
        assigned_resonance_ids: vec![],
        notes: "Minor impurity shoulder".to_string(),
    });

    g.resonances = vec![
        ResonanceEntity {
            id: "res_h4a".to_string(),
            label: "H-4a (2.48)".to_string(),
            nucleus: EvidenceNucleus::H1,
            shift_ppm: 2.48,
            sd_ppm: Some(0.02),
            observation_ids: vec!["obs_h1_4a".to_string(), "obs_hsqc_c4_ha".to_string()],
        },
        ResonanceEntity {
            id: "res_h4b".to_string(),
            label: "H-4b (2.39)".to_string(),
            nucleus: EvidenceNucleus::H1,
            shift_ppm: 2.39,
            sd_ppm: Some(0.02),
            observation_ids: vec![],
        },
        ResonanceEntity {
            id: "res_c4".to_string(),
            label: "C-4 (42.9)".to_string(),
            nucleus: EvidenceNucleus::C13,
            shift_ppm: 42.9,
            sd_ppm: Some(0.3),
            observation_ids: vec!["obs_hsqc_c4_ha".to_string()],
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
        MolecularTarget {
            id: "tgt_c2_methyl".to_string(),
            label: "C2 (CH3)".to_string(),
            atom_indices: vec![1],
            sdf_atom_numbers: vec![2],
            component_label: None,
        },
    ];

    g.links = vec![AssignmentLink {
        id: "lnk_c4".to_string(),
        resonance_id: "res_c4".to_string(),
        target_id: "tgt_c4".to_string(),
        mode: AssignmentMode::Exact,
        confidence: 0.98,
        locked: true,
        rationale: "Edited HSQC confirms C4 CH2".to_string(),
    }];

    g.validate().expect("sample graph must be valid");
    g
}

fn sample_selection_1d() -> ActiveRegionSelection {
    let mut sel = ActiveRegionSelection::new(ExperimentKind::H1, "1H CDCl3 500 MHz", 2.53, 2.36);
    sel.point_count = 256;
    sel.rms_residual = Some(0.0018);
    sel.max_abs_residual = Some(0.0054);
    sel.nearby_peaks = vec![
        RegionPeakSummary {
            ppm: 2.39,
            f1_ppm: None,
            intensity: 0.92,
            snr: Some(85.0),
            fwhm_hz: Some(0.95),
            label: "H4b".to_string(),
        },
        RegionPeakSummary {
            ppm: 2.48,
            f1_ppm: None,
            intensity: 1.0,
            snr: Some(92.0),
            fwhm_hz: Some(0.95),
            label: "H4a".to_string(),
        },
    ];
    sel.fitted_multiplets = vec![RegionMultipletSummary {
        label: "H4a".to_string(),
        center_ppm: 2.48,
        multiplicity: "dd".to_string(),
        fit_model: None,
        couplings_hz: vec![-16.2, 3.8],
        fwhm_hz: Some(0.95),
        rms_residual: Some(0.0018),
        r_squared: Some(0.9994),
        integral: Some(1.0),
    }];
    sel.linked_observation_ids = vec!["obs_h1_4a".to_string()];
    sel.linked_resonance_ids = vec!["res_h4a".to_string(), "res_h4b".to_string()];
    sel.linked_target_ids = vec!["tgt_h4_pro_r".to_string(), "tgt_h4_pro_s".to_string()];
    sel
}

#[test]
fn test_active_region_selection_serde_validation_and_deterministic_prompt() {
    // 1. Validate canonicalized ordering & invalid state rejection
    let sel = sample_selection_1d();
    assert!((sel.lo_ppm - 2.36).abs() < 1e-12);
    assert!((sel.hi_ppm - 2.53).abs() < 1e-12);
    sel.validate().expect("valid 1D selection");

    let mut bad_half_2d = sel.clone();
    bad_half_2d.f1_lo_ppm = Some(40.0);
    assert!(bad_half_2d.validate().is_err());

    let mut bad_order = sel.clone();
    bad_order.lo_ppm = 3.0;
    bad_order.hi_ppm = 2.0;
    assert!(bad_order.validate().is_err());

    let mut bad_rms = sel.clone();
    bad_rms.rms_residual = Some(-0.1);
    assert!(bad_rms.validate().is_err());

    // 2. Serde JSON round-trip with 2D window and signed-J QM multiplet conversion (3-spin ABC sign recovery)
    let true_sys = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ha", 4.18),
            QmSpin::new("Hb", 4.11),
            QmSpin::new("Hc", 4.03),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, -13.2),
            QmCoupling::new(0, 2, 6.4),
            QmCoupling::new(1, 2, 10.8),
        ],
        field_mhz: 400.0,
    };
    let n_pts = 320usize;
    let grid: Vec<f64> = (0..n_pts)
        .map(|i| 3.92 + (0.37 * (i as f64)) / ((n_pts - 1) as f64))
        .collect();
    let cfg = QmLineshapeConfig::default();
    let true_tx = simulate_qm_transitions(&true_sys, 1e-6).expect("simulate ABC");
    let spec = evaluate_qm_spectrum(&grid, &true_tx, true_sys.field_mhz, &cfg);
    let mut init_sys = true_sys.clone();
    init_sys.couplings[0].j_hz = 11.5; // intentionally wrong positive geminal sign
    let fit = fit_qm_multiplet(&grid, &spec, &init_sys, &cfg, &QmFitConfig::default())
        .expect("fit ABC spectrum");
    let qm_summary = RegionMultipletSummary::from_qm_fit_result("ABC", "m", &fit);
    assert!(
        (qm_summary.couplings_hz[0] + 13.2).abs() < 0.05,
        "QM fit summary should recover negative geminal 2J sign (-13.2 Hz), got {:?}",
        qm_summary.couplings_hz
    );

    let mut sel_2d = sel.clone();
    sel_2d.experiment = ExperimentKind::Hsqc;
    sel_2d.experiment_label = "1H-13C HSQC ED".to_string();
    sel_2d.f1_lo_ppm = Some(41.5);
    sel_2d.f1_hi_ppm = Some(44.5);
    let json_val = sel_2d.to_json_value();
    let parsed = ActiveRegionSelection::from_json_value(&json_val).expect("round-trip JSON");
    assert_eq!(parsed, sel_2d);

    // 3. Deterministic prompt formatting regardless of input peak ordering
    let mut g = sample_evidence_graph_with_swap_targets();
    g.alternative_sets.push(AssignmentAlternativeSet {
        id: "alt_ch2_c4".to_string(),
        label: "C-4 CH2 diastereotopic swap set".to_string(),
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
                note: "Opt 1".to_string(),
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
                note: "Opt 2".to_string(),
            },
        ],
    });

    let mut sel_rev = sel.clone();
    sel_rev.nearby_peaks.reverse();
    let p1 = format_selection_context_prompt(&sel, Some(&g));
    let p2 = format_selection_context_prompt(&sel_rev, Some(&g));
    assert_eq!(
        p1, p2,
        "format_selection_context_prompt must be deterministic across peak orderings"
    );
    assert!(p1.contains("### Active NMR Region Selection"));
    assert!(p1.contains("-16.20 Hz"));
    assert!(p1.contains("+3.80 Hz"));
    assert!(p1.contains("alt_ch2_c4"));
    assert!(p1.contains("obs_hsqc_c4_ha"));
    assert!(!p1.contains("obs_h1_chcl3"));

    let p_no_graph = format_selection_context_prompt(&sel, None);
    assert!(p_no_graph.contains("Linked Evidence IDs"));
    assert!(p_no_graph.contains("res_h4a"));
}

#[test]
fn test_get_active_selection_overlap_filtering_and_empty_state() {
    let mut srv = McpServer::new(McpSecurityPolicy::empty_read_only());

    // 1. Empty state returns has_selection = false cleanly
    let empty_resp = call_tool(&mut srv, 1, "get_active_selection", json!({}));
    assert_eq!(empty_resp["result"]["isError"], false);
    assert_eq!(
        empty_resp["result"]["structuredContent"]["has_selection"],
        false
    );

    // 2. Populated 1D selection + EvidenceGraph returns overlapping entries & excludes far peaks
    srv.set_ui_snapshot(
        McpUiSnapshot::new()
            .with_active_selection(Some(sample_selection_1d()))
            .with_evidence_graph(Some(sample_evidence_graph_with_swap_targets())),
    );
    let resp = call_tool(&mut srv, 2, "get_active_selection", json!({}));
    assert_eq!(resp["result"]["isError"], false);
    let sc = &resp["result"]["structuredContent"];
    assert_eq!(sc["has_selection"], true);
    assert_eq!(sc["evidence_graph_present"], true);
    let obs_ids: Vec<&str> = sc["overlapping_observations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| o["id"].as_str().unwrap())
        .collect();
    assert!(obs_ids.contains(&"obs_h1_4a"));
    assert!(obs_ids.contains(&"obs_hsqc_c4_ha"));
    assert!(obs_ids.contains(&"obs_h1_unlinked_in_win"));
    assert!(!obs_ids.contains(&"obs_h1_chcl3"));
    assert!(sc["prompt_markdown"]
        .as_str()
        .unwrap()
        .contains("Ethyl (S)-3-hydroxybutanoate"));

    // 3. include_unlinked_observations = false filters out unlinked region observation
    let filtered = call_tool(
        &mut srv,
        3,
        "get_active_selection",
        json!({ "include_unlinked_observations": false }),
    );
    assert_eq!(filtered["result"]["isError"], false);
    let filtered_obs_ids: Vec<&str> = filtered["result"]["structuredContent"]
        ["overlapping_observations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| o["id"].as_str().unwrap())
        .collect();
    assert!(!filtered_obs_ids.contains(&"obs_h1_unlinked_in_win"));
    assert!(filtered_obs_ids.contains(&"obs_h1_4a"));
}

#[test]
fn test_readonly_refusal_vs_readwrite_acceptance_for_evidence_tools() {
    let mut ro_srv = McpServer::new(McpSecurityPolicy::empty_read_only());
    ro_srv.set_active_selection(Some(sample_selection_1d()));
    ro_srv.set_evidence_graph(Some(sample_evidence_graph_with_swap_targets()));
    let before_graph = ro_srv.evidence_graph().cloned().unwrap();

    // 1. ReadOnly mode MUST refuse both mutating tools with ERR_READ_ONLY_DENIED (-32002)
    let ro_ann = call_tool(
        &mut ro_srv,
        1,
        "annotate_evidence_region",
        json!({
            "observation_id": "obs_new_ro",
            "notes": "must fail in ReadOnly"
        }),
    );
    assert_eq!(ro_ann["result"]["isError"], true);
    assert_eq!(
        ro_ann["result"]["structuredContent"]["error"]["code"],
        ERR_READ_ONLY_DENIED
    );

    let ro_swap = call_tool(
        &mut ro_srv,
        2,
        "propose_assignment_alternatives",
        json!({
            "id": "alt_ro",
            "label": "Blocked swap",
            "candidates": [
                {
                    "candidate_id": "c1",
                    "pairings": [
                        { "resonance_id": "res_h4a", "target_id": "tgt_h4_pro_r" },
                        { "resonance_id": "res_h4b", "target_id": "tgt_h4_pro_s" }
                    ]
                },
                {
                    "candidate_id": "c2",
                    "pairings": [
                        { "resonance_id": "res_h4a", "target_id": "tgt_h4_pro_s" },
                        { "resonance_id": "res_h4b", "target_id": "tgt_h4_pro_r" }
                    ]
                }
            ]
        }),
    );
    assert_eq!(ro_swap["result"]["isError"], true);
    assert_eq!(
        ro_swap["result"]["structuredContent"]["error"]["code"],
        ERR_READ_ONLY_DENIED
    );
    assert_eq!(ro_srv.evidence_graph(), Some(&before_graph));

    // 2. ReadWrite mode accepts annotate_evidence_region (inheriting active selection window)
    let mut rw_srv = McpServer::new(McpSecurityPolicy::for_access_mode(McpAccessMode::ReadWrite));
    rw_srv.set_active_selection(Some(sample_selection_1d()));
    rw_srv.set_evidence_graph(Some(sample_evidence_graph_with_swap_targets()));

    // 2a. S1: Attempting to upsert an already-existing resonance ('res_h4b') without overwrite=true returns already_exists
    let rw_res_conflict = call_tool(
        &mut rw_srv,
        30,
        "annotate_evidence_region",
        json!({
            "observation_id": "obs_h1_4b_conflict_probe",
            "ppm": 2.39,
            "lo_ppm": 2.35,
            "hi_ppm": 2.43,
            "resonance": {
                "id": "res_h4b",
                "label": "H-4b (2.39)",
                "nucleus": "1H",
                "shift_ppm": 2.39,
                "sd_ppm": 0.02
            }
        }),
    );
    assert_eq!(rw_res_conflict["result"]["isError"], true);
    assert_eq!(
        rw_res_conflict["result"]["structuredContent"]["error"]["kind"],
        "already_exists"
    );

    // 2b. Attach obs_h1_4b to existing res_h4b via assigned_resonance_ids and explicit link resonance_id
    let rw_ann = call_tool(
        &mut rw_srv,
        3,
        "annotate_evidence_region",
        json!({
            "observation_id": "obs_h1_4b",
            "ppm": 2.39,
            "lo_ppm": 2.35,
            "hi_ppm": 2.43,
            "notes": "Upfield CH2 proton H-4b",
            "fit_summary": {
                "multiplicity": "dd",
                "couplings_hz": [-16.2, 8.9],
                "fwhm_hz": 0.95,
                "rms_residual": 0.002,
                "r_squared": 0.9993,
                "integral": 1.0
            },
            "resonance_ids": ["res_h4b"],
            "assignment_link": {
                "id": "lnk_h4b_amb",
                "resonance_id": "res_h4b",
                "target_id": "tgt_h4_pro_s",
                "mode": "ambiguous",
                "confidence": 0.50,
                "locked": false,
                "rationale": "Provisional CH2 assignment pending swap set"
            }
        }),
    );
    assert_eq!(rw_ann["result"]["isError"], false, "rw_ann={rw_ann}");
    assert_eq!(rw_ann["result"]["structuredContent"]["status"], "added");
    let g_after_ann = rw_srv.evidence_graph().unwrap();
    g_after_ann.validate().expect("valid after annotate");
    assert!(g_after_ann
        .observations
        .iter()
        .any(|o| o.id == "obs_h1_4b" && o.notes == "Upfield CH2 proton H-4b"));
    assert!(g_after_ann
        .resonances
        .iter()
        .find(|r| r.id == "res_h4b")
        .unwrap()
        .observation_ids
        .contains(&"obs_h1_4b".to_string()));

    // S1: Create-only default refuses duplicate observation_id without overwrite=true
    let rw_dup_refused = call_tool(
        &mut rw_srv,
        40,
        "annotate_evidence_region",
        json!({
            "observation_id": "obs_h1_4b",
            "notes": "Silent overwrite attempt"
        }),
    );
    assert_eq!(rw_dup_refused["result"]["isError"], true);
    assert_eq!(
        rw_dup_refused["result"]["structuredContent"]["error"]["kind"],
        "already_exists"
    );
    assert_eq!(
        rw_srv
            .evidence_graph()
            .unwrap()
            .observations
            .iter()
            .find(|o| o.id == "obs_h1_4b")
            .unwrap()
            .notes,
        "Upfield CH2 proton H-4b"
    );

    // Updating the same observation_id succeeds only with explicit overwrite=true
    let rw_upd = call_tool(
        &mut rw_srv,
        4,
        "annotate_evidence_region",
        json!({
            "observation_id": "obs_h1_4b",
            "overwrite": true,
            "notes": "Updated CH2 H-4b note"
        }),
    );
    assert_eq!(rw_upd["result"]["isError"], false);
    assert_eq!(rw_upd["result"]["structuredContent"]["status"], "updated");

    // 3. ReadWrite mode accepts valid swap set and propagates to get_active_selection
    let rw_swap = call_tool(
        &mut rw_srv,
        5,
        "propose_assignment_alternatives",
        json!({
            "id": "alt_ch2_c4",
            "label": "C-4 CH2 diastereotopic swap set",
            "candidates": [
                {
                    "candidate_id": "cand_1",
                    "pairings": [
                        { "resonance_id": "res_h4a", "target_id": "tgt_h4_pro_r" },
                        { "resonance_id": "res_h4b", "target_id": "tgt_h4_pro_s" }
                    ],
                    "posterior_prob": 0.55,
                    "note": "2.48=pro-R, 2.39=pro-S"
                },
                {
                    "candidate_id": "cand_2",
                    "pairings": [
                        { "resonance_id": "res_h4a", "target_id": "tgt_h4_pro_s" },
                        { "resonance_id": "res_h4b", "target_id": "tgt_h4_pro_r" }
                    ],
                    "posterior_prob": 0.45,
                    "note": "2.48=pro-S, 2.39=pro-R"
                }
            ]
        }),
    );
    assert_eq!(rw_swap["result"]["isError"], false, "rw_swap={rw_swap}");
    assert_eq!(rw_swap["result"]["structuredContent"]["status"], "added");
    rw_srv.evidence_graph().unwrap().validate().unwrap();

    // S1: Create-only default refuses duplicate alternative_set id unless overwrite=true
    let rw_swap_dup = call_tool(
        &mut rw_srv,
        50,
        "propose_assignment_alternatives",
        json!({
            "id": "alt_ch2_c4",
            "label": "Accidental overwrite",
            "candidates": [
                {
                    "candidate_id": "cand_1",
                    "pairings": [{ "resonance_id": "res_h4a", "target_id": "tgt_h4_pro_r" }]
                },
                {
                    "candidate_id": "cand_2",
                    "pairings": [{ "resonance_id": "res_h4b", "target_id": "tgt_h4_pro_r" }]
                }
            ]
        }),
    );
    assert_eq!(rw_swap_dup["result"]["isError"], true);
    assert_eq!(
        rw_swap_dup["result"]["structuredContent"]["error"]["kind"],
        "already_exists"
    );
    assert_eq!(
        rw_srv.evidence_graph().unwrap().alternative_sets[0].label,
        "C-4 CH2 diastereotopic swap set"
    );

    let rw_swap_upd = call_tool(
        &mut rw_srv,
        51,
        "propose_assignment_alternatives",
        json!({
            "id": "alt_ch2_c4",
            "overwrite": true,
            "label": "Updated CH2 swap set",
            "candidates": [
                {
                    "candidate_id": "cand_1",
                    "pairings": [
                        { "resonance_id": "res_h4a", "target_id": "tgt_h4_pro_r" },
                        { "resonance_id": "res_h4b", "target_id": "tgt_h4_pro_s" }
                    ]
                },
                {
                    "candidate_id": "cand_2",
                    "pairings": [
                        { "resonance_id": "res_h4a", "target_id": "tgt_h4_pro_s" },
                        { "resonance_id": "res_h4b", "target_id": "tgt_h4_pro_r" }
                    ]
                }
            ]
        }),
    );
    assert_eq!(rw_swap_upd["result"]["isError"], false);
    assert_eq!(
        rw_swap_upd["result"]["structuredContent"]["status"],
        "updated"
    );

    let sel_after = call_tool(&mut rw_srv, 6, "get_active_selection", json!({}));
    assert_eq!(
        sel_after["result"]["structuredContent"]["overlapping_alternative_sets"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert!(sel_after["result"]["structuredContent"]["prompt_markdown"]
        .as_str()
        .unwrap()
        .contains("alt_ch2_c4"));
}

#[test]
fn test_evidence_graph_referential_integrity_dangling_and_conflict_refusals() {
    let mut srv = McpServer::new(McpSecurityPolicy::for_access_mode(McpAccessMode::ReadWrite));
    srv.set_active_selection(Some(sample_selection_1d()));
    srv.set_evidence_graph(Some(sample_evidence_graph_with_swap_targets()));

    // 1. Dangling target_id in annotate_evidence_region fails closed atomically
    let before = srv.evidence_graph().cloned().unwrap();
    let dangling_tgt = call_tool(
        &mut srv,
        1,
        "annotate_evidence_region",
        json!({
            "observation_id": "obs_bad_link",
            "resonance_ids": ["res_h4a"],
            "assignment_link": {
                "id": "lnk_dangling",
                "resonance_id": "res_h4a",
                "target_id": "tgt_missing",
                "mode": "ambiguous",
                "confidence": 0.6
            }
        }),
    );
    assert_eq!(dangling_tgt["result"]["isError"], true);
    assert_eq!(
        dangling_tgt["result"]["structuredContent"]["error"]["kind"],
        "dangling_reference"
    );
    assert_eq!(srv.evidence_graph(), Some(&before));

    // 2. Dangling resonance_id in propose_assignment_alternatives fails closed
    let dangling_swap = call_tool(
        &mut srv,
        2,
        "propose_assignment_alternatives",
        json!({
            "id": "alt_bad_res",
            "label": "Missing resonance",
            "candidates": [
                {
                    "candidate_id": "c1",
                    "pairings": [{ "resonance_id": "res_ghost", "target_id": "tgt_h4_pro_r" }]
                },
                {
                    "candidate_id": "c2",
                    "pairings": [{ "resonance_id": "res_ghost", "target_id": "tgt_h4_pro_s" }]
                }
            ]
        }),
    );
    assert_eq!(dangling_swap["result"]["isError"], true);
    assert_eq!(
        dangling_swap["result"]["structuredContent"]["error"]["kind"],
        "dangling_reference"
    );
    assert_eq!(srv.evidence_graph(), Some(&before));

    // 3. Exact-vs-alternative conflict: res_c4 / tgt_c4 already hold an Exact AssignmentLink
    let exact_conflict_swap = call_tool(
        &mut srv,
        3,
        "propose_assignment_alternatives",
        json!({
            "id": "alt_illegal_exact",
            "label": "Conflicts with Exact lnk_c4",
            "candidates": [
                {
                    "candidate_id": "c1",
                    "pairings": [
                        { "resonance_id": "res_c4", "target_id": "tgt_c4" },
                        { "resonance_id": "res_h4a", "target_id": "tgt_c2_methyl" }
                    ]
                },
                {
                    "candidate_id": "c2",
                    "pairings": [
                        { "resonance_id": "res_c4", "target_id": "tgt_c2_methyl" },
                        { "resonance_id": "res_h4a", "target_id": "tgt_c4" }
                    ]
                }
            ]
        }),
    );
    assert_eq!(exact_conflict_swap["result"]["isError"], true);
    assert_eq!(
        exact_conflict_swap["result"]["structuredContent"]["error"]["kind"],
        "evidence_graph_conflict"
    );
    assert!(
        exact_conflict_swap["result"]["structuredContent"]["error"]["message"]
            .as_str()
            .unwrap()
            .contains("EXACT_VS_ALTERNATIVE_CONFLICT")
    );
    assert_eq!(srv.evidence_graph(), Some(&before));

    // 4. Duplicate candidate permutation or <2 candidates fails closed
    let dup_cand = call_tool(
        &mut srv,
        4,
        "propose_assignment_alternatives",
        json!({
            "id": "alt_dup",
            "label": "Duplicate mapping",
            "candidates": [
                {
                    "candidate_id": "c1",
                    "pairings": [{ "resonance_id": "res_h4a", "target_id": "tgt_h4_pro_r" }]
                },
                {
                    "candidate_id": "c2",
                    "pairings": [{ "resonance_id": "res_h4a", "target_id": "tgt_h4_pro_r" }]
                }
            ]
        }),
    );
    assert_eq!(dup_cand["result"]["isError"], true);
    assert_eq!(srv.evidence_graph(), Some(&before));

    // 5. Register valid swap set, then verify Exact AssignmentLink on swap resonance is ALSO refused
    let valid_swap = call_tool(
        &mut srv,
        5,
        "propose_assignment_alternatives",
        json!({
            "id": "alt_ch2_c4",
            "label": "CH2 swap",
            "candidates": [
                {
                    "candidate_id": "c1",
                    "pairings": [
                        { "resonance_id": "res_h4a", "target_id": "tgt_h4_pro_r" },
                        { "resonance_id": "res_h4b", "target_id": "tgt_h4_pro_s" }
                    ]
                },
                {
                    "candidate_id": "c2",
                    "pairings": [
                        { "resonance_id": "res_h4a", "target_id": "tgt_h4_pro_s" },
                        { "resonance_id": "res_h4b", "target_id": "tgt_h4_pro_r" }
                    ]
                }
            ]
        }),
    );
    assert_eq!(valid_swap["result"]["isError"], false);

    let after_swap = srv.evidence_graph().cloned().unwrap();
    let illegal_exact_link = call_tool(
        &mut srv,
        6,
        "annotate_evidence_region",
        json!({
            "observation_id": "obs_h1_4a",
            "overwrite": true,
            "assignment_link": {
                "id": "lnk_overclaim",
                "resonance_id": "res_h4a",
                "target_id": "tgt_h4_pro_r",
                "mode": "exact",
                "confidence": 0.99
            }
        }),
    );
    assert_eq!(illegal_exact_link["result"]["isError"], true);
    assert_eq!(
        illegal_exact_link["result"]["structuredContent"]["error"]["kind"],
        "evidence_graph_conflict"
    );
    assert_eq!(srv.evidence_graph(), Some(&after_swap));
}

#[test]
fn test_tools_list_descriptors_and_hide_write_tools_behavior() {
    let mut ro_hidden = McpServer::new(
        McpSecurityPolicy::empty_read_only().with_hide_write_tools_in_read_only(true),
    );
    let init = handle_mcp_json_request(
        &mut ro_hidden,
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": MCP_PROTOCOL_VERSION }
        })
        .to_string(),
    )
    .unwrap();
    assert!(init.contains(MCP_PROTOCOL_VERSION));

    let list_raw = handle_mcp_json_request(
        &mut ro_hidden,
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#,
    )
    .unwrap();
    let list_val: Value = serde_json::from_str(&list_raw).unwrap();
    let visible: Vec<&str> = list_val["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert!(visible.contains(&"get_active_selection"));
    assert!(!visible.contains(&"annotate_evidence_region"));
    assert!(!visible.contains(&"propose_assignment_alternatives"));
}
