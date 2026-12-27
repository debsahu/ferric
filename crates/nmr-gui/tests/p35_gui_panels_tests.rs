//! Headless `egui` integration, interaction, error-banner, typography (`>= 11.0 px`), and
//! provenance tests for Phase 35 Wave 2 GUI deliverables:
//! - Exotic-nucleus `AtomStamp` drawing palette (`F`, `P`, `B`, `Si`) and functional-group
//!   expansions (`CF3`, `B(OH)2`, `SiMe3`, `PO(OEt)2`) + live heteronuclear readout in `chem_canvas`
//! - 3-tab `Elucidation` Workbench Studio (`elucidation_panel`)

use eframe::egui;
use nmr_core::chem_analyt::heteronuclei_nmrexp::HeteroNucleus;
use nmr_core::chem_render::{RenderScene, SceneAtom};
use nmr_gui::chem_canvas::{
    ChemDrawPanel, DrawTool, EXOTIC_NUCLEUS_STAMPS, HETERO_GNN_NOTE, HETERO_RULE_NOTE,
};
use nmr_gui::command_palette::CommandPalette;
use nmr_gui::elucidation_panel::{
    render_elucidation_panel, ElucidationPanelState, ElucidationPreset, ElucidationTab,
    StereoisomerDemoTarget, HETERO_PRESETS,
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

fn collect_texts(shapes: &[egui::epaint::ClippedShape]) -> Vec<String> {
    let mut out = Vec::new();
    for cs in shapes {
        if let egui::epaint::Shape::Text(ts) = &cs.shape {
            out.push(ts.galley.text().to_string());
        }
    }
    out
}

fn run_events<F: FnMut(&mut egui::Ui)>(
    ctx: &egui::Context,
    events: Vec<egui::Event>,
    mut f: F,
) -> egui::FullOutput {
    apply_type_scale(ctx);
    let raw = egui::RawInput {
        screen_rect: Some(VIEWPORT),
        events,
        ..Default::default()
    };
    let mut out = ctx.run_ui(raw, |ui| {
        egui::CentralPanel::default().show(ui, |ui| f(ui));
    });
    out.textures_delta.clear();
    out
}

fn click_at(ctx: &egui::Context, panel: &mut ChemDrawPanel, pos: egui::Pos2) {
    let move_ev = vec![egui::Event::PointerMoved(pos)];
    let _ = run_events(ctx, move_ev, |ui| {
        panel.show(ui);
    });
    let press_ev = vec![egui::Event::PointerButton {
        pos,
        button: egui::PointerButton::Primary,
        pressed: true,
        modifiers: egui::Modifiers::NONE,
    }];
    let _ = run_events(ctx, press_ev, |ui| {
        panel.show(ui);
    });
    let release_ev = vec![egui::Event::PointerButton {
        pos,
        button: egui::PointerButton::Primary,
        pressed: false,
        modifiers: egui::Modifiers::NONE,
    }];
    let _ = run_events(ctx, release_ev, |ui| {
        panel.show(ui);
    });
}

fn drag_from_to(ctx: &egui::Context, panel: &mut ChemDrawPanel, from: egui::Pos2, to: egui::Pos2) {
    let mid = egui::pos2(0.5 * (from.x + to.x), 0.5 * (from.y + to.y));
    let _ = run_events(ctx, vec![egui::Event::PointerMoved(from)], |ui| {
        panel.show(ui);
    });
    let _ = run_events(
        ctx,
        vec![egui::Event::PointerButton {
            pos: from,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        }],
        |ui| {
            panel.show(ui);
        },
    );
    let _ = run_events(ctx, vec![egui::Event::PointerMoved(mid)], |ui| {
        panel.show(ui);
    });
    let _ = run_events(ctx, vec![egui::Event::PointerMoved(to)], |ui| {
        panel.show(ui);
    });
    let _ = run_events(
        ctx,
        vec![egui::Event::PointerButton {
            pos: to,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }],
        |ui| {
            panel.show(ui);
        },
    );
}

#[test]
fn atom_stamp_click_place_replace_and_bond_all_exotic_nuclei() {
    let ctx = egui::Context::default();
    for &sym in EXOTIC_NUCLEUS_STAMPS {
        let mut panel = ChemDrawPanel::new();
        panel.set_scene(RenderScene::new());
        panel.cam_center_mol = [0.0, 0.0];
        panel.pixels_per_bond = 40.0;
        panel.active_tool = DrawTool::AtomStamp {
            symbol: sym.to_string(),
        };

        // Warm up frame to populate canvas & tool rail rects.
        let _ = run_frame(&ctx, |ui| {
            panel.show(ui);
        });
        assert!(
            panel.last_tool_slot_rects.iter().any(|(t, _)| *t
                == DrawTool::AtomStamp {
                    symbol: sym.to_string()
                }),
            "missing Nuc tool rail slot for {sym}"
        );
        let canvas_rect = panel.last_canvas_rect.expect("canvas rect");
        let center = canvas_rect.center();

        // 1. Click blank canvas -> places new atom of element `sym`.
        click_at(&ctx, &mut panel, center);
        assert_eq!(
            panel.scene.atoms.len(),
            1,
            "expected 1 placed atom for {sym}"
        );
        assert_eq!(panel.scene.atoms[0].label, sym);

        // 2. Replace an existing carbon atom by clicking it with AtomStamp.
        let mut single_c = RenderScene::new();
        single_c.add_atom(SceneAtom::carbon(0.0, 0.0));
        panel.set_scene(single_c);
        panel.cam_center_mol = [0.0, 0.0];
        panel.active_tool = DrawTool::AtomStamp {
            symbol: sym.to_string(),
        };
        let _ = run_frame(&ctx, |ui| {
            panel.show(ui);
        });
        let canvas_rect = panel.last_canvas_rect.expect("canvas rect");
        let center = canvas_rect.center();
        click_at(&ctx, &mut panel, center);
        assert_eq!(panel.scene.atoms.len(), 1);
        assert_eq!(panel.scene.atoms[0].label, sym);

        // 3. Drag from an existing carbon atom -> bonds a new atom of element `sym`.
        let mut anchor_c = RenderScene::new();
        anchor_c.add_atom(SceneAtom::carbon(0.0, 0.0));
        panel.set_scene(anchor_c);
        panel.cam_center_mol = [0.0, 0.0];
        panel.active_tool = DrawTool::AtomStamp {
            symbol: sym.to_string(),
        };
        let _ = run_frame(&ctx, |ui| {
            panel.show(ui);
        });
        let canvas_rect = panel.last_canvas_rect.expect("canvas rect");
        let start = canvas_rect.center();
        let end = start + egui::vec2(52.0, 0.0);
        drag_from_to(&ctx, &mut panel, start, end);
        assert_eq!(
            panel.scene.atoms.len(),
            2,
            "expected bonded {sym} atom after drag"
        );
        assert_eq!(panel.scene.atoms[0].label, "C");
        assert_eq!(panel.scene.atoms[1].label, sym);
        assert_eq!(panel.scene.bonds.len(), 1);
        assert!(
            !panel.cached_hetero_shifts.is_empty(),
            "expected live hetero shifts after bonding {sym}"
        );
    }
}

#[test]
fn nmr_functional_group_expansions_and_live_hetero_readout() {
    let ctx = egui::Context::default();

    // Empty canvas -> no SMILES, no hetero readout.
    let mut empty_panel = ChemDrawPanel::new();
    empty_panel.set_scene(RenderScene::new());
    let _ = run_frame(&ctx, |ui| {
        empty_panel.show(ui);
    });
    assert!(empty_panel.active_molecule_smiles().is_none());
    assert!(empty_panel.cached_hetero_shifts.is_empty());
    assert!(empty_panel.last_hetero_readout_rect.is_none());

    let cases = [
        ("CF3", "F", HeteroNucleus::F19),
        ("B(OH)2", "B", HeteroNucleus::B11),
        ("SiMe3", "Si", HeteroNucleus::Si29),
        ("PO(OEt)2", "P", HeteroNucleus::P31),
    ];

    for (group, element, expected_nuc) in cases {
        // Test sprout_functional_group.
        let mut panel = ChemDrawPanel::new();
        let mut base = RenderScene::new();
        base.add_atom(SceneAtom::carbon(0.0, 0.0));
        panel.set_scene(base);
        panel.selected_atoms.insert(0);
        assert!(
            panel.sprout_functional_group(group),
            "sprout_functional_group({group}) failed"
        );
        assert!(
            panel.scene.atoms.iter().any(|a| a.label == element),
            "sprouting {group} did not add element {element}"
        );
        assert!(
            panel
                .cached_hetero_shifts
                .iter()
                .any(|p| p.nucleus == expected_nuc),
            "expected {expected_nuc:?} prediction after sprouting {group}"
        );
        let smi = panel
            .active_molecule_smiles()
            .expect("non-empty SMILES after sprout");
        assert!(!smi.is_empty());

        // Render and verify live readout strip appears with honest pre-training note & >= 11px fonts.
        let out = run_frame(&ctx, |ui| {
            panel.show(ui);
        });
        assert!(
            panel.last_hetero_readout_rect.is_some(),
            "expected live heteronuclear readout rect for {group}"
        );
        let audit = audit_text_layout(&out.shapes, VIEWPORT);
        assert!(
            audit.min_font_px >= MIN_FONT_PX - 1e-3,
            "min font {} < {MIN_FONT_PX} for {group}",
            audit.min_font_px
        );
        let texts = collect_texts(&out.shapes);
        let any_unfam_or_insuff = panel.cached_hetero_shifts.iter().any(|p| {
            p.familiarity
                .as_ref()
                .is_some_and(|f| !f.is_familiar || f.insufficient_data)
        });
        if panel.cached_hetero_is_calibrated && !any_unfam_or_insuff {
            assert!(
                texts.iter().any(|t| t.contains(HETERO_GNN_NOTE)),
                "missing honest single-env GNN note in canvas readout for {group}"
            );
        } else {
            assert!(
                texts
                    .iter()
                    .any(|t| t.contains("unfamiliar chemistry warning")
                        || t.contains("too small for reliable calibration")),
                "missing unfamiliar/insufficient-data warning in canvas readout for {group}: {texts:?}"
            );
            assert!(
                !texts.iter().any(|t| t.contains(HETERO_GNN_NOTE)),
                "unfamiliar/insufficient-data readout must never claim calibrated for {group}"
            );
        }

        // Test expand_atom_abbreviation directly on atom #0.
        let mut exp_panel = ChemDrawPanel::new();
        let mut s = RenderScene::new();
        s.add_atom(SceneAtom::carbon(0.0, 0.0));
        exp_panel.set_scene(s);
        assert!(
            exp_panel.expand_atom_abbreviation(0, group),
            "expand_atom_abbreviation({group}) failed"
        );
        assert!(
            exp_panel.scene.atoms.iter().any(|a| a.label == element),
            "expanding {group} did not create element {element}"
        );
        assert!(exp_panel
            .cached_hetero_shifts
            .iter()
            .any(|p| p.nucleus == expected_nuc));
    }
}

#[test]
fn elucidation_tab1_presets_rejection_banner_and_stale_clear() {
    let ctx = egui::Context::default();
    let mut st = ElucidationPanelState::new();
    st.active_tab = ElucidationTab::Loop;

    // Default ConstitutionalIsomers preset.
    let res = st
        .session_result
        .as_ref()
        .expect("default elucidation result");
    assert_eq!(res.ranked_candidates.len(), 2);
    let p_sum: f64 = res.ranked_candidates.iter().map(|c| c.posterior_prob).sum();
    assert!((p_sum - 1.0).abs() < 1e-6);
    assert!(!res.suggestions.is_empty());
    let parsed_json: serde_json::Value =
        serde_json::from_str(&st.evidence_json).expect("valid EvidenceGraph JSON");
    assert!(parsed_json.is_object());

    let out1 = run_frame(&ctx, |ui| {
        let _ = render_elucidation_panel(ui, &mut st);
    });
    let audit1 = audit_text_layout(&out1.shapes, VIEWPORT);
    assert!(
        audit1.min_font_px >= MIN_FONT_PX - 1e-3,
        "min font {} < {MIN_FONT_PX} in Tab 1",
        audit1.min_font_px
    );

    // Pentavalent nitro rejection preset.
    st.load_elucidation_preset(ElucidationPreset::PentavalentNitroRejection);
    let res2 = st.session_result.as_ref().expect("nitro preset result");
    assert!(
        !res2.rejected_candidates.is_empty(),
        "expected pentavalent nitro candidate to be rejected"
    );
    let out2 = run_frame(&ctx, |ui| {
        let _ = render_elucidation_panel(ui, &mut st);
    });
    let texts2 = collect_texts(&out2.shapes);
    assert!(texts2.iter().any(|t| t.contains("Rejected candidate")));

    // Custom edit clears "(Synthetic Demo)" from EvidenceGraph structure_label (Minor 2).
    st.candidates_text = "CCO".to_string();
    st.run_loop();
    let custom_json: serde_json::Value =
        serde_json::from_str(&st.evidence_json).expect("valid custom EvidenceGraph JSON");
    assert_eq!(custom_json["structure_label"], "CASE Session (Custom)");
    assert!(
        !st.evidence_json.contains("Synthetic Demo"),
        "custom session must not retain Synthetic Demo provenance"
    );

    // Zero-gain suggestion cards show "(no gain)" and never "(recommended)" (S3).
    let out_single = run_frame(&ctx, |ui| {
        let _ = render_elucidation_panel(ui, &mut st);
    });
    let texts_single = collect_texts(&out_single.shapes);
    assert!(
        texts_single.iter().any(|t| t.contains("(no gain)")),
        "expected zero-MI suggestion card labeled '(no gain)'"
    );
    assert!(
        !texts_single.iter().any(|t| t.contains("(recommended)")),
        "zero-MI suggestion cards must not be labeled '(recommended)'"
    );

    // Invalid shift input -> must clear stale output and render error banner.
    st.h1_shifts_text = "not_a_number".to_string();
    st.run_loop();
    assert!(st.session_result.is_none(), "stale result must be cleared");
    assert!(st.evidence_json.is_empty(), "stale JSON must be cleared");
    assert!(st.loop_error.is_some());

    let out3 = run_frame(&ctx, |ui| {
        let _ = render_elucidation_panel(ui, &mut st);
    });
    let texts3 = collect_texts(&out3.shapes);
    assert!(texts3.iter().any(|t| t.contains("stale output cleared")));
}

#[test]
fn elucidation_tab2_heteronuclei_presets_stick_plot_nmrexp_and_stale_clear() {
    let ctx = egui::Context::default();
    let mut st = ElucidationPanelState::new();
    st.active_tab = ElucidationTab::Heteronuclei;

    for &(label, smi) in HETERO_PRESETS {
        st.set_hetero_smiles(smi.to_string());
        assert!(st.hetero_error.is_none(), "preset {label} errored");
        assert!(
            !st.hetero_predictions.is_empty(),
            "preset {label} produced no predictions"
        );
        let out = run_frame(&ctx, |ui| {
            let _ = render_elucidation_panel(ui, &mut st);
        });
        let audit = audit_text_layout(&out.shapes, VIEWPORT);
        assert!(
            audit.min_font_px >= MIN_FONT_PX - 1e-3,
            "min font {} < {MIN_FONT_PX} in Tab 2 ({label})",
            audit.min_font_px
        );
        let texts = collect_texts(&out.shapes);
        let any_unfam_or_insuff = st.hetero_predictions.iter().any(|p| {
            p.familiarity
                .as_ref()
                .is_some_and(|f| !f.is_familiar || f.insufficient_data)
        });
        if any_unfam_or_insuff {
            assert!(
                texts
                    .iter()
                    .any(|t| t.contains("unfamiliar chemistry warning")
                        || t.contains("too small for reliable calibration")
                        || t.contains("insufficient calibration data")),
                "missing unfamiliar/insufficient-data warning in Tab 2 ({label}): {texts:?}"
            );
            assert!(
                !texts.iter().any(|t| t.contains(HETERO_GNN_NOTE)),
                "Tab 2 ({label}) must never claim calibrated when unfamiliar or insufficient_data"
            );
        } else {
            assert!(texts.iter().any(|t| t.contains(HETERO_GNN_NOTE)));
        }
        assert!(texts.iter().any(|t| t.contains("Embedded NMRexp GNN v1")));
        assert!(texts.iter().any(|t| t.contains("SHA-256 verified")));
    }

    // R2 B2/B3/S2: Exact-identity PF6- stays on literature-rule-v1 and reports uncalibrated note;
    // solvent selector state defaults to CDCl3 and accepts DMSO-d6 cleanly.
    st.hetero_solvent = "DMSO-d6".to_string();
    st.set_hetero_smiles("F[P-](F)(F)(F)(F)F".to_string());
    assert!(st.hetero_error.is_none());
    assert!(!st.hetero_predictions.is_empty());
    let out_pf6 = run_frame(&ctx, |ui| {
        let _ = render_elucidation_panel(ui, &mut st);
    });
    let texts_pf6 = collect_texts(&out_pf6.shapes);
    assert!(
        texts_pf6.iter().any(|t| t.contains(HETERO_RULE_NOTE)),
        "PF6- must render uncalibrated rule note"
    );

    // R3 S2a: Editing SMILES without pressing Predict must NOT relabel stale multi-env predictions.
    st.set_hetero_smiles("FC(F)(F)c1ccc(F)cc1".to_string());
    assert!(!st.hetero_uncertainty_calibrated);
    st.hetero_smiles = "FC(F)(F)C".to_string(); // edited, NOT predicted yet
    let out_stale = run_frame(&ctx, |ui| {
        let _ = render_elucidation_panel(ui, &mut st);
    });
    let texts_stale = collect_texts(&out_stale.shapes);
    assert!(
        !texts_stale.iter().any(|t| t.contains(HETERO_GNN_NOTE)),
        "edited SMILES without Predict must not switch stale multi-env card to calibrated note"
    );

    // Invalid SMILES clears stale predictions and shows banner.
    st.set_hetero_smiles("INVALID(((".to_string());
    assert!(
        st.hetero_predictions.is_empty(),
        "stale heteronuclear predictions must be cleared"
    );
    assert!(st.hetero_error.is_some());
    let out_err = run_frame(&ctx, |ui| {
        let _ = render_elucidation_panel(ui, &mut st);
    });
    let texts_err = collect_texts(&out_err.shapes);
    assert!(texts_err.iter().any(|t| t.contains("stale output cleared")));
}

#[test]
fn elucidation_tab3_dp4_dp4_plus_boltzmann_and_noe_contacts() {
    let ctx = egui::Context::default();
    let mut st = ElucidationPanelState::new();
    st.active_tab = ElucidationTab::ConformerDp4;

    // trans-like target -> index 1 wins.
    let snap_t = st.dp4_snapshot.as_ref().expect("default DP4 snapshot");
    let cw_sum: f64 = snap_t.cis_weights.iter().sum();
    let tw_sum: f64 = snap_t.trans_weights.iter().sum();
    assert!((cw_sum - 1.0).abs() < 1e-6);
    assert!((tw_sum - 1.0).abs() < 1e-6);
    assert_eq!(snap_t.dp4_result.best_candidate_index, 1);
    assert_eq!(snap_t.dp4_plus_result.best_candidate_index, 1);
    assert!(!snap_t.trans_noe_contacts.is_empty());
    assert!(!snap_t.cis_noe_contacts.is_empty());

    let out = run_frame(&ctx, |ui| {
        let _ = render_elucidation_panel(ui, &mut st);
    });
    let audit = audit_text_layout(&out.shapes, VIEWPORT);
    assert!(
        audit.min_font_px >= MIN_FONT_PX - 1e-3,
        "min font {} < {MIN_FONT_PX} in Tab 3",
        audit.min_font_px
    );

    // cis-like target -> index 0 wins.
    st.dp4_target = StereoisomerDemoTarget::Cis4MeCyclohexanol;
    st.recompute_dp4_demo();
    let snap_c = st.dp4_snapshot.as_ref().expect("cis DP4 snapshot");
    assert_eq!(snap_c.dp4_result.best_candidate_index, 0);
    assert_eq!(snap_c.dp4_plus_result.best_candidate_index, 0);

    // Invalid temperature clears stale snapshot.
    st.dp4_temp_k = 0.0;
    st.recompute_dp4_demo();
    assert!(st.dp4_snapshot.is_none());
    assert!(st.dp4_error.is_some());
}

#[test]
fn workbench_action_registered_and_searchable() {
    assert!(WorkbenchAction::ALL.contains(&WorkbenchAction::OpenElucidationStudio));
    let palette = CommandPalette::new();
    let matches = palette.search("Elucidation");
    assert!(
        matches
            .iter()
            .any(|m| m.command.action == WorkbenchAction::OpenElucidationStudio),
        "OpenElucidationStudio should be discoverable in CommandPalette"
    );
}

#[test]
fn elucidation_source_has_no_emojis_and_clean_provenance() {
    let src = include_str!("../src/elucidation_panel.rs");
    assert!(
        src.contains("Clean-Room Provenance"),
        "elucidation_panel.rs missing clean-room provenance docstring"
    );
    assert!(
        !src.chars().any(|c| {
            let cp = c as u32;
            (0x1F300..=0x1FAFF).contains(&cp) || (0x2600..=0x27BF).contains(&cp)
        }),
        "elucidation_panel.rs must not contain emoji characters"
    );
}

#[test]
fn t38_3_gui_expand_regioisomers_and_critique_banner() {
    let ctx = egui::Context::default();
    let mut st = ElucidationPanelState::new();
    st.active_tab = ElucidationTab::Loop;
    st.candidates_text = "Cc1ccc(O)cc1".to_string();
    st.h1_shifts_text = "7.01, 6.72, 2.26".to_string();
    st.c13_shifts_text = "153.4, 130.1, 130.0, 115.2, 20.5".to_string();
    st.expand_isomers = true;
    st.expand_max_candidates = 16;
    st.run_loop();
    assert!(st.loop_error.is_none(), "{:?}", st.loop_error);
    assert!(st.expansion_result.as_ref().unwrap().candidates.len() >= 3);

    let out = run_frame(&ctx, |ui| {
        let _ = render_elucidation_panel(ui, &mut st);
    });
    let txt = collect_texts(&out.shapes).join("\n");
    assert!(txt.contains("Expand Regioisomers"), "{txt}");
    assert!(txt.contains("Ring Shift"), "{txt}");

    // Mismatched spectrum surfaces ScaffoldRestartRequired + banned Murcko scaffold
    st.expand_isomers = false;
    st.candidates_text = "CCCC".to_string();
    st.h1_shifts_text = "7.85, 7.62, 7.48, 10.02".to_string();
    st.c13_shifts_text = "192.4, 136.2, 134.5, 129.8".to_string();
    st.run_loop();
    let out_bad = run_frame(&ctx, |ui| {
        let _ = render_elucidation_panel(ui, &mut st);
    });
    let bad_txt = collect_texts(&out_bad.shapes).join("\n");
    assert!(
        bad_txt.contains("Suggested excluded Murcko scaffold (expand regioisomers first): ACYCLIC"),
        "{bad_txt}"
    );
    assert!(bad_txt.contains("Scaffold restart required"), "{bad_txt}");
}
