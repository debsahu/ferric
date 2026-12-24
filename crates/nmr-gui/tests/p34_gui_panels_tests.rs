//! Headless `egui` integration, validation, typography (`>= 11.0 px`), and provenance tests
//! for Phase 34 Wave 2 GUI studios (`protein_planner_panel`, `ensemble_bme_panel`, and
//! `p22_tools_panel` `FID-Net` lazy-weight backend card).

use eframe::egui;
use nmr_core::ensemble_bme::BmeObservableKind;
use nmr_core::lazy_model_loader::LazyModelState;
use nmr_core::starting_point_planner::PlannerRegime;
use nmr_gui::command_palette::CommandPalette;
use nmr_gui::ensemble_bme_panel::{render_ensemble_bme_panel, EnsembleBmePanelState};
use nmr_gui::p22_tools_panel::{NusReconstructionBackend, P22ToolTab, P22ToolsPanel};
use nmr_gui::protein_planner_panel::{
    render_protein_planner_panel, PlannerPreset, ProteinPlannerPanelState, VirtualPlaneKind,
    PRESET_PROLINE_RICH_IDP_SEQ,
};
use nmr_gui::workbench_mode::{apply_type_scale, audit_text_layout, MIN_FONT_PX};
use nmr_gui::workflow_bar::WorkbenchAction;

const VIEWPORT: egui::Rect =
    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1280.0, 900.0));

fn run_frame<F: FnMut(&mut egui::Ui)>(ctx: &egui::Context, mut f: F) -> egui::FullOutput {
    apply_type_scale(ctx);
    let raw = egui::RawInput {
        screen_rect: Some(VIEWPORT),
        ..Default::default()
    };
    let mut out = ctx.run_ui(raw, |ui| {
        egui::CentralPanel::default().show(ui, |ui| f(ui));
    });
    out.textures_delta.clear();
    out
}

#[test]
fn protein_planner_all_presets_regimes_plddt_and_rendering() {
    let ctx = egui::Context::default();
    let mut st = ProteinPlannerPanelState::new();

    // Ubiquitin 76 aa (sequence-only -> assumed folded globular)
    st.load_preset(PlannerPreset::Ubiquitin76)
        .expect("ubiquitin preset");
    let plan = st.plan.as_ref().expect("ubiquitin plan");
    assert_eq!(plan.residue_count, 76);
    assert_eq!(plan.regime, PlannerRegime::GlobularTripleRes);
    assert!((5..=15).contains(&plan.anchor_seed_indices.len()));
    assert!(!st.potenci_preview.is_empty());

    // beta-synuclein (sequence-only Uversky disordered)
    st.load_preset(PlannerPreset::BetaSynuclein)
        .expect("beta-synuclein preset");
    let plan = st.plan.as_ref().expect("beta-synuclein plan");
    assert_eq!(plan.residue_count, 134);
    assert_eq!(plan.regime, PlannerRegime::IntrinsicallyDisorderedHn);
    assert!(plan
        .diagnostics
        .iter()
        .any(|d| d.contains("<R>=") && d.contains("<H>=") && d.contains("<H>_b=")));

    // alpha-synuclein 1-140 (known Uversky borderline case; flips to IDP with low pLDDT)
    st.load_preset(PlannerPreset::AlphaSynuclein140)
        .expect("alpha-synuclein preset");
    let plan_seq_only = st.plan.as_ref().expect("alpha-synuclein plan");
    assert_eq!(plan_seq_only.residue_count, 140);
    assert_eq!(plan_seq_only.regime, PlannerRegime::GlobularTripleRes);
    assert!(plan_seq_only
        .diagnostics
        .iter()
        .any(|d| d.to_ascii_lowercase().contains("borderline")));

    st.use_uniform_plddt = true;
    st.uniform_plddt = 45.0;
    st.recompute().expect("alpha-synuclein low pLDDT");
    assert_eq!(
        st.plan.as_ref().expect("plan").regime,
        PlannerRegime::IntrinsicallyDisorderedHn
    );

    // Proline-rich IDP (flips to GlobularTripleRes when high pLDDT is supplied — S1)
    st.load_preset(PlannerPreset::ProlineRichIdp)
        .expect("pro-rich preset");
    assert_eq!(
        st.plan.as_ref().expect("plan").regime,
        PlannerRegime::HighProlineIdp13C
    );
    st.sequence_text = PRESET_PROLINE_RICH_IDP_SEQ.to_string();
    st.labeling = nmr_core::starting_point_planner::PlannerLabeling::Uniform15N13C;
    st.use_uniform_plddt = true;
    st.uniform_plddt = 92.0;
    st.recompute().expect("folded high-proline");
    assert_eq!(
        st.plan.as_ref().expect("plan").regime,
        PlannerRegime::GlobularTripleRes
    );

    // 45 kDa Methyl-TROSY model
    st.load_preset(PlannerPreset::MethylTrosy45kDa)
        .expect("methyl preset");
    assert_eq!(
        st.plan.as_ref().expect("plan").regime,
        PlannerRegime::LargeSupramolecularMethyl
    );

    // Render all 3 virtual planes + POTENCI + JSON preview and verify min font size >= 11 px
    st.show_potenci_preview = true;
    st.show_json_preview = true;
    for plane in VirtualPlaneKind::ALL {
        st.active_plane = plane;
        let out = run_frame(&ctx, |ui| {
            let _ = render_protein_planner_panel(ui, &mut st);
        });
        let audit = audit_text_layout(&out.shapes, VIEWPORT);
        assert!(
            audit.min_font_px >= MIN_FONT_PX - 1e-3,
            "ProteinPlanner ({plane:?}) min font {} < {MIN_FONT_PX}",
            audit.min_font_px
        );
    }
}

#[test]
fn protein_planner_invalid_sequence_error_banner_and_fasta_header() {
    let ctx = egui::Context::default();
    let mut st = ProteinPlannerPanelState::new();

    for bad in ["MKTVXAA", "MKTVUAA", "MKTV*AA"] {
        st.sequence_text = format!(">bad_entry\n{bad}");
        assert!(st.recompute().is_err(), "expected error for {bad}");
        assert!(st.plan.is_none());
        assert!(st.last_error.is_some());
        let out = run_frame(&ctx, |ui| {
            let _ = render_protein_planner_panel(ui, &mut st);
        });
        let audit = audit_text_layout(&out.shapes, VIEWPORT);
        assert!(audit.min_font_px >= MIN_FONT_PX - 1e-3);
    }

    // Valid FASTA header stripping and no host path leakage in exported JSON
    st.protein_name = "/Users/example/secret/Ubiquitin.fasta".to_string();
    st.sequence_text = ">sp|P0CG48|UBC_HUMAN\nMQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG".to_string();
    st.recompute().expect("valid FASTA with header");
    let json = st.exported_json.as_deref().expect("exported json");
    assert!(!json.contains("/Users/"));
    assert!(json.contains("ferric-starting-point-v1"));
}

#[test]
fn ensemble_bme_demo_lcurve_cv_and_rendering() {
    let ctx = egui::Context::default();
    let mut st = EnsembleBmePanelState::new();

    // Built-in demo covers all 5 observable kinds
    let kinds: std::collections::BTreeSet<BmeObservableKind> =
        st.observables.iter().map(|o| o.kind).collect();
    assert!(kinds.contains(&BmeObservableKind::ChemicalShift));
    assert!(kinds.contains(&BmeObservableKind::Pre));
    assert!(kinds.contains(&BmeObservableKind::Rdc));
    assert!(kinds.contains(&BmeObservableKind::JCoupling3));
    assert!(kinds.contains(&BmeObservableKind::HydrodynamicRadius));

    let res = st.result.as_ref().expect("demo result");
    assert!(res.converged);
    let w_sum: f64 = res.weights.iter().sum();
    assert!((w_sum - 1.0).abs() < 1e-10);
    assert!(res.phi_eff > 0.0 && res.phi_eff <= 1.0);
    assert!(st.lcurve.is_some());
    assert!(st.cv_result.is_some());

    let elbow = st.apply_lcurve_elbow().expect("lcurve elbow");
    assert!(elbow.is_finite() && elbow > 0.0);

    st.show_json_editor = true;
    let out = run_frame(&ctx, |ui| {
        let _ = render_ensemble_bme_panel(ui, &mut st);
    });
    let audit = audit_text_layout(&out.shapes, VIEWPORT);
    assert!(
        audit.min_font_px >= MIN_FONT_PX - 1e-3,
        "EnsembleBme min font {} < {MIN_FONT_PX}",
        audit.min_font_px
    );
}

#[test]
fn ensemble_bme_json_error_banner_rejects_invalid_nan_and_nonpositive_sigma() {
    let ctx = egui::Context::default();
    let mut st = EnsembleBmePanelState::new();

    let bad_inputs = [
        "",
        "{ not valid json",
        r#"[{"id":"CS1","kind":"ChemicalShift","exp_value":NaN,"exp_sigma":0.2,"conformer_preds":[55.0,52.0]}]"#,
        r#"[{"id":"CS1","kind":"ChemicalShift","exp_value":54.0,"exp_sigma":0.0,"conformer_preds":[55.0,52.0]}]"#,
        r#"[{"id":"CS1","kind":"ChemicalShift","exp_value":54.0,"exp_sigma":-0.5,"conformer_preds":[55.0,52.0]}]"#,
        r#"{"observables":[{"id":"CS1","kind":"ChemicalShift","exp_value":54.0,"exp_sigma":0.2,"conformer_preds":[55.0,52.0]}],"theta":-1.0}"#,
    ];

    for raw in bad_inputs {
        st.json_text = raw.to_string();
        assert!(
            st.load_from_json_text().is_err(),
            "expected fail-closed rejection for: {raw}"
        );
        assert!(st.last_error.is_some());
        assert!(st.result.is_none());
        let out = run_frame(&ctx, |ui| {
            let _ = render_ensemble_bme_panel(ui, &mut st);
        });
        let audit = audit_text_layout(&out.shapes, VIEWPORT);
        assert!(audit.min_font_px >= MIN_FONT_PX - 1e-3);
    }
}

#[test]
fn p22_nus_fidnet_lazy_weight_card_honest_fail_closed() {
    let ctx = egui::Context::default();
    let mut panel = P22ToolsPanel::new();
    panel.open_tab(P22ToolTab::MaxEntNus);
    panel.maxent.nus_backend = NusReconstructionBackend::FidNetLazyWeights;

    // Empty digest fails closed
    assert!(panel.maxent.check_fidnet_backend_status().is_err());
    assert_eq!(
        panel.maxent.fidnet_registry_state().0,
        LazyModelState::Unavailable
    );

    // Invalid digest fails closed
    panel.maxent.fidnet_expected_sha256 = "abcd1234".to_string();
    assert!(panel.maxent.check_fidnet_backend_status().is_err());
    assert_eq!(
        panel.maxent.fidnet_registry_state().0,
        LazyModelState::Unavailable
    );

    // Valid 64-hex digest registers as NotLoaded (zero bundled weights)
    panel.maxent.fidnet_expected_sha256 = "0".repeat(64);
    assert!(panel.maxent.check_fidnet_backend_status().is_ok());
    assert_eq!(
        panel.maxent.fidnet_registry_state().0,
        LazyModelState::NotLoaded
    );

    let out = run_frame(&ctx, |ui| {
        panel.show_contents(ui, None, false);
    });
    let audit = audit_text_layout(&out.shapes, VIEWPORT);
    assert!(
        audit.min_font_px >= MIN_FONT_PX - 1e-3,
        "P22 MaxEnt/FID-Net tab min font {} < {MIN_FONT_PX}",
        audit.min_font_px
    );
}

#[test]
fn command_palette_registers_p34_studios() {
    assert!(WorkbenchAction::ALL.contains(&WorkbenchAction::OpenProteinPlannerStudio));
    assert!(WorkbenchAction::ALL.contains(&WorkbenchAction::OpenEnsembleBmeStudio));

    let pal = CommandPalette::new();
    let planner_hits = pal.search("Protein Starting-Point Planner Studio");
    assert!(planner_hits
        .iter()
        .any(|m| m.command.action == WorkbenchAction::OpenProteinPlannerStudio));

    let bme_hits = pal.search("BME / MaxEnt Ensemble Reweighting Studio");
    assert!(bme_hits
        .iter()
        .any(|m| m.command.action == WorkbenchAction::OpenEnsembleBmeStudio));
}

#[test]
fn p34_gui_sources_have_no_emojis_and_clean_provenance() {
    let planner_src = include_str!("../src/protein_planner_panel.rs");
    let bme_src = include_str!("../src/ensemble_bme_panel.rs");

    for (name, src) in [
        ("protein_planner_panel.rs", planner_src),
        ("ensemble_bme_panel.rs", bme_src),
    ] {
        assert!(
            src.contains("Clean-Room Provenance"),
            "{name} missing clean-room provenance docstring"
        );
        assert!(
            !src.chars().any(|c| {
                let cp = c as u32;
                (0x1F300..=0x1FAFF).contains(&cp) || (0x2600..=0x27BF).contains(&cp)
            }),
            "{name} must not contain emoji characters"
        );
    }
}
