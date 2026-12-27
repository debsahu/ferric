//! Unit and headless `egui` integration tests for `nmr_gui::chem_canvas` (Spec 26 §3.4).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use eframe::egui;
use nmr_core::chem_render::{
    ArrowKind, DocumentStyle, OrbitalShading, OrbitalType, PushingArrowKind, RenderScene,
    SceneAtom, SceneBond, SceneCurvedArrow, SceneOrbital, SceneReactionArrow, SceneSpectrum1D,
    SceneText, SceneTlcPlate, SpectrumSignal1D, TemplateLibrary,
};
use nmr_gui::chem_canvas::{
    build_ethyl_2_acetoxybenzoate_scene, extract_active_molecule_subgraph, ChemBackendAdapter,
    ChemDrawPanel, DrawTool, HoverTarget, IoFormat, MolecularPropertiesSummary, NmrViewTab,
    SignalPredictionMeta,
};

struct MockAdapter {
    calls: Arc<Mutex<Vec<String>>>,
    export_override: Option<Result<String, String>>,
    import_override: Option<Result<RenderScene, String>>,
    jcamp_import_override: Option<Result<RenderScene, String>>,
}

impl MockAdapter {
    fn new(calls: Arc<Mutex<Vec<String>>>) -> Self {
        Self {
            calls,
            export_override: None,
            import_override: None,
            jcamp_import_override: None,
        }
    }
}

impl ChemBackendAdapter for MockAdapter {
    fn clean_2d(&self, scene: &RenderScene) -> Option<RenderScene> {
        self.calls.lock().unwrap().push("clean_2d".to_string());
        let mut s = scene.clone();
        s.translate(1.0, 0.5);
        Some(s)
    }

    fn name_or_smiles_to_scene(&self, query: &str) -> Option<Result<RenderScene, String>> {
        self.calls
            .lock()
            .unwrap()
            .push(format!("name_to_scene:{query}"));
        if query == "mock_ethanol" {
            let mut s = RenderScene::new();
            let c1 = s.add_atom(SceneAtom::carbon(0.0, 0.0));
            let c2 = s.add_atom(SceneAtom::carbon(1.0, 0.0));
            let o = s.add_atom(SceneAtom::new("O", 2.0, 0.0));
            s.add_bond(SceneBond::single(c1, c2));
            s.add_bond(SceneBond::single(c2, o));
            return Some(Ok(s));
        }
        None
    }

    fn scene_to_name_and_smiles(&self, _scene: &RenderScene) -> Option<(String, String)> {
        self.calls.lock().unwrap().push("scene_to_name".to_string());
        Some(("mock_compound".to_string(), "CCO".to_string()))
    }

    fn compute_properties(&self, _scene: &RenderScene) -> Option<MolecularPropertiesSummary> {
        self.calls
            .lock()
            .unwrap()
            .push("compute_properties".to_string());
        Some(MolecularPropertiesSummary {
            formula_hill: "C2H6O".to_string(),
            molecular_weight: 46.07,
            exact_mass: 46.0419,
            elemental_analysis: "C, 52.14; H, 13.13; O, 34.73".to_string(),
            heavy_atoms: 3,
            rings: 0,
            h_bond_donors: 1,
            h_bond_acceptors: 1,
        })
    }

    fn predict_nmr_1h_13c(
        &self,
        _scene: &RenderScene,
        freq_mhz: f64,
    ) -> Option<(Vec<SpectrumSignal1D>, Vec<SpectrumSignal1D>)> {
        self.calls
            .lock()
            .unwrap()
            .push(format!("predict:{freq_mhz:.2}"));
        let h1 = vec![
            SpectrumSignal1D {
                ppm: 3.68,
                multiplicity: "q".to_string(),
                couplings_hz: vec![7.0],
                integral: 2.0,
                atom_indices: vec![1],
                assignment_label: Some("CH2".to_string()),
            },
            SpectrumSignal1D {
                ppm: 1.24,
                multiplicity: "t".to_string(),
                couplings_hz: vec![7.0],
                integral: 3.0,
                atom_indices: vec![0],
                assignment_label: Some("CH3".to_string()),
            },
        ];
        let c13 = vec![
            SpectrumSignal1D {
                ppm: 58.2,
                multiplicity: "s".to_string(),
                couplings_hz: vec![],
                integral: 1.0,
                atom_indices: vec![1],
                assignment_label: Some("CH2".to_string()),
            },
            SpectrumSignal1D {
                ppm: 18.4,
                multiplicity: "s".to_string(),
                couplings_hz: vec![],
                integral: 1.0,
                atom_indices: vec![0],
                assignment_label: Some("CH3".to_string()),
            },
        ];
        Some((h1, c13))
    }

    fn predict_nmr_1h_13c_with_meta(
        &self,
        scene: &RenderScene,
        freq_mhz: f64,
        solvent: Option<&str>,
    ) -> Option<(
        Vec<(SpectrumSignal1D, SignalPredictionMeta)>,
        Vec<(SpectrumSignal1D, SignalPredictionMeta)>,
    )> {
        self.calls.lock().unwrap().push(format!(
            "predict_meta:{freq_mhz:.2}:{}",
            solvent.unwrap_or("none")
        ));
        let (h1, c13) = self.predict_nmr_1h_13c(scene, freq_mhz)?;
        let h1m = h1
            .into_iter()
            .map(|s| {
                (
                    s,
                    SignalPredictionMeta {
                        sd_ppm: 0.08,
                        source: "ensemble".to_string(),
                        sphere_level: 5,
                        quality: "good".to_string(),
                        familiarity: None,
                    },
                )
            })
            .collect();
        let c13m = c13
            .into_iter()
            .map(|s| {
                (
                    s,
                    SignalPredictionMeta {
                        sd_ppm: 0.9,
                        source: "gnn".to_string(),
                        sphere_level: 4,
                        quality: "good".to_string(),
                        familiarity: None,
                    },
                )
            })
            .collect();
        Some((h1m, c13m))
    }

    fn export_custom_with_solvent(
        &self,
        _scene: &RenderScene,
        _style: &DocumentStyle,
        format: IoFormat,
        solvent: Option<&str>,
    ) -> Option<Result<String, String>> {
        self.calls
            .lock()
            .unwrap()
            .push(format!("export:{format:?}:{}", solvent.unwrap_or("none")));
        self.export_override.clone()
    }

    fn import_custom(&self, format: IoFormat, _input: &str) -> Option<Result<RenderScene, String>> {
        self.calls
            .lock()
            .unwrap()
            .push(format!("import:{format:?}"));
        if format == IoFormat::JcampDx {
            return self.jcamp_import_override.clone();
        }
        self.import_override.clone()
    }
}

fn run_frame(
    ctx: &egui::Context,
    panel: &mut ChemDrawPanel,
    time_s: f64,
    events: Vec<egui::Event>,
    _modifiers: egui::Modifiers,
) -> egui::FullOutput {
    let raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1280.0, 800.0),
        )),
        time: Some(time_s),
        events,
        ..Default::default()
    };
    let mut out = ctx.run_ui(raw, |ui| {
        panel.show(ui);
    });
    out.textures_delta.clear();
    out
}

fn sample_jcamp_scene() -> RenderScene {
    let mut s = RenderScene::new();
    s.spectra_1d.push(SceneSpectrum1D {
        origin: [0.0, 0.0],
        width_mol: 8.0,
        height_mol: 3.0,
        nucleus: "1H".to_string(),
        spectrometer_mhz: 500.0,
        ppm_min: 0.0,
        ppm_max: 10.0,
        linewidth_hz: 1.0,
        show_integrals: false,
        show_peak_labels: true,
        title: Some("Mock JCAMP".to_string()),
        signals: Vec::new(),
        custom_trace: vec![[10.0, 0.0], [5.0, 1.0], [0.0, 0.0]],
    });
    s
}

#[test]
fn default_aspirin_hydrolysis_scene_and_demo_defaults() {
    let panel = ChemDrawPanel::new();
    assert_eq!(panel.prediction_solvent, "CDCl3");
    assert!((panel.spectrometer_mhz - 500.0).abs() < 1e-6);
    assert!((panel.ref_scale_mmol - 1.0).abs() < 1e-6);
    assert!(panel.snap_angles);
    assert!(panel.show_grid);
    assert!(panel.show_right_drawer);
    assert!(!panel.show_bottom_nmr_panel);
    assert!(panel.live_auto_predict_1d);
    assert!((panel.prediction_debounce_secs - 0.08).abs() < 1e-9);
    assert_eq!(panel.total_molecules, 2);
    assert_eq!(panel.scene.reaction_arrows.len(), 1);
    assert_eq!(
        panel.scene.reaction_arrows[0].above_text.as_deref(),
        Some("NaOH, H₂O")
    );
    assert_eq!(
        panel.scene.reaction_arrows[0].below_text.as_deref(),
        Some("25 °C, 95%")
    );
    assert_eq!(panel.scene.curved_arrows.len(), 1);
    // Reaction scheme scopes properties to the active species (aspirin, not summed with product).
    assert_eq!(panel.cached_props.formula_hill, "C9H8O4");
    assert_eq!(panel.cached_props.heavy_atoms, 13);
    assert_eq!(panel.cached_props.rings, 1);
    assert!(
        (panel.cached_props.molecular_weight - 180.16).abs() < 0.1,
        "got mw={}",
        panel.cached_props.molecular_weight
    );
    assert_eq!(panel.cached_stoich.len(), 2);
    assert_eq!(panel.cached_stoich[0].role, "Reactant");
    assert_eq!(panel.cached_stoich[0].formula, "C9H8O4");
    assert!(
        (panel.cached_stoich[0].mw - 180.16).abs() < 0.1,
        "got reactant mw={}",
        panel.cached_stoich[0].mw
    );
    assert_eq!(panel.cached_stoich[1].role, "Product");
    assert_eq!(panel.cached_stoich[1].formula, "C7H6O3");
    assert!(
        (panel.cached_stoich[1].mw - 138.12).abs() < 0.1,
        "got product mw={}",
        panel.cached_stoich[1].mw
    );
}

#[test]
fn ethyl_2_acetoxybenzoate_demo_properties() {
    let lib = TemplateLibrary::default();
    let s = build_ethyl_2_acetoxybenzoate_scene(&lib);
    assert_eq!(s.atoms.len(), 15);

    let panel = ChemDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
    assert_eq!(panel.cached_props.formula_hill, "C11H12O4");
    assert_eq!(panel.cached_props.heavy_atoms, 15);
    assert_eq!(panel.cached_props.rings, 1);
    assert!((panel.spectrometer_mhz - 600.13).abs() < 1e-6);
    assert_eq!(panel.prediction_solvent, "CDCl3");
    assert_eq!(panel.name_or_smiles_input, "ethyl 2-acetoxybenzoate");
    assert!(panel.selected_atoms.is_empty());
    assert!(panel.hover_target.is_none());
}

#[test]
fn undo_redo_bounded_128_cap_and_redo_reset() {
    let mut panel = ChemDrawPanel::new();
    let initial_atoms = panel.scene.atoms.len();
    for i in 0..140 {
        panel.push_undo();
        panel.scene.add_atom(SceneAtom::carbon(i as f64 * 0.1, 0.0));
    }
    assert_eq!(panel.undo_len(), 128);
    assert_eq!(panel.redo_len(), 0);
    assert_eq!(panel.scene.atoms.len(), initial_atoms + 140);

    panel.undo();
    assert_eq!(panel.undo_len(), 127);
    assert_eq!(panel.redo_len(), 1);
    assert_eq!(panel.scene.atoms.len(), initial_atoms + 139);

    panel.redo();
    assert_eq!(panel.undo_len(), 128);
    assert_eq!(panel.redo_len(), 0);
    assert_eq!(panel.scene.atoms.len(), initial_atoms + 140);

    // Undo then new push clears redo.
    panel.undo();
    assert_eq!(panel.redo_len(), 1);
    panel.push_undo();
    assert_eq!(panel.redo_len(), 0);
}

#[test]
fn next_sprout_direction_standard_angles() {
    let mut panel = ChemDrawPanel::new();
    panel.set_scene(RenderScene::new());
    let a0 = panel.scene.add_atom(SceneAtom::carbon(0.0, 0.0));
    let d0 = panel.next_sprout_direction(a0);
    let ang0 = d0[1].atan2(d0[0]).to_degrees();
    assert!((ang0 - 30.0).abs() < 1.0, "expected ~30 deg, got {ang0}");

    let a1 = panel.scene.add_atom(SceneAtom::carbon(-1.0, 0.0));
    panel.scene.add_bond(SceneBond::single(a0, a1));
    let d1 = panel.next_sprout_direction(a0);
    let len = d1[0].hypot(d1[1]);
    assert!((len - 1.0).abs() < 1e-6);
    // Dot with neighbor vector (-1, 0) should be cos(120°) = -0.5.
    assert!((-d1[0] - (-0.5)).abs() < 0.05);

    let a2 = panel.scene.add_atom(SceneAtom::carbon(0.5, 0.866));
    panel.scene.add_bond(SceneBond::single(a0, a2));
    let d2 = panel.next_sprout_direction(a0);
    assert!(d2[1] < -0.5, "expected downward open direction, got {d2:?}");
}

#[test]
fn stamp_quick_ring_empty_selected_and_fused_bond() {
    let mut panel = ChemDrawPanel::new();
    panel.set_scene(RenderScene::new());
    panel.stamp_quick_ring("benzene");
    assert_eq!(panel.scene.atoms.len(), 6);
    assert_eq!(panel.scene.bonds.len(), 6);

    // Fuse pyridine on bond 0.
    panel.hover_target = Some(HoverTarget::Bond(0));
    panel.stamp_quick_ring("pyridine");
    assert_eq!(panel.scene.atoms.len(), 10);
    assert!(panel.scene.atoms.iter().any(|a| a.label == "N"));

    // Attach cyclohexane to selected atom 2.
    panel.hover_target = None;
    panel.selected_atoms.clear();
    panel.selected_atoms.insert(2);
    let before = panel.scene.atoms.len();
    panel.stamp_quick_ring("cyclohexane");
    assert_eq!(panel.scene.atoms.len(), before + 6);
}

#[test]
fn sprout_functional_groups_and_zero_h_refusal_toast() {
    let mut panel = ChemDrawPanel::new();
    panel.set_scene(RenderScene::new());

    // Empty canvas creates carbon anchor + OH.
    assert!(panel.sprout_functional_group("OH"));
    assert_eq!(panel.scene.atoms.len(), 2);
    assert_eq!(panel.scene.atoms[1].label, "O");
    assert!(panel.sprout_toast.is_none());

    // Reset and build neopentane-like quaternary carbon (0 implicit H).
    let mut quat = RenderScene::new();
    let c0 = quat.add_atom(SceneAtom::carbon(0.0, 0.0));
    for (x, y) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
        let ci = quat.add_atom(SceneAtom::carbon(x, y));
        quat.add_bond(SceneBond::single(c0, ci));
    }
    panel.set_scene(quat);
    assert_eq!(panel.implicit_h_count(0), 0);
    panel.selected_atoms.insert(0);
    let atoms_before = panel.scene.atoms.len();
    assert!(!panel.sprout_functional_group("OMe"));
    assert_eq!(panel.scene.atoms.len(), atoms_before);
    let (msg, is_err, _) = panel.sprout_toast.clone().expect("expected toast");
    assert!(is_err);
    assert!(msg.contains("0 implicit H"));

    // Sprout all supported groups on a fresh methyl carbon with implicit H.
    for grp in ["OH", "OMe", "NH2", "CO2H", "COOH", "CF3", "CN"] {
        let mut eth = RenderScene::new();
        let c0 = eth.add_atom(SceneAtom::carbon(0.0, 0.0));
        let c1 = eth.add_atom(SceneAtom::carbon(1.0, 0.0));
        eth.add_bond(SceneBond::single(c0, c1));
        panel.set_scene(eth);
        panel.selected_atoms.clear();
        panel.selected_atoms.insert(1);
        assert!(panel.sprout_functional_group(grp), "failed for {grp}");
        assert!(panel.sprout_toast.is_none());
    }
    // Unsupported group rejected with toast.
    assert!(!panel.sprout_functional_group("INVALID_FG"));
    assert!(panel.sprout_toast.is_some());
}

#[test]
fn paste_structure_auto_format_detection_and_jcamp_adapter() {
    let mut panel = ChemDrawPanel::new();
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut mock = MockAdapter::new(calls.clone());
    mock.jcamp_import_override = Some(Ok(sample_jcamp_scene()));
    panel.set_backend_adapter(Box::new(mock));

    assert!(panel.paste_structure_auto("   ").is_err());

    // SMILES (real chem_mol parser).
    let msg = panel.paste_structure_auto("CCO").expect("smiles paste");
    assert!(msg.contains("SMILES"));
    assert_eq!(panel.scene.atoms.len(), 3);

    // Export MOL V2000 via real chem_mol, then paste back.
    panel.selected_io_format = IoFormat::MolV2000;
    panel.refresh_export_buffer();
    let mol_txt = panel.io_text_buffer.clone();
    assert!(mol_txt.contains("V2000"));
    let msg = panel.paste_structure_auto(&mol_txt).expect("mol paste");
    assert!(msg.contains("V2000"));

    // Export SDF via real chem_mol, then paste back.
    panel.selected_io_format = IoFormat::Sdf;
    panel.refresh_export_buffer();
    let sdf_txt = panel.io_text_buffer.clone();
    assert!(sdf_txt.contains("$$$$"));
    let msg = panel.paste_structure_auto(&sdf_txt).expect("sdf paste");
    assert!(msg.to_ascii_lowercase().contains("sdf"), "got {msg}");

    // JCAMP-DX routes to adapter and opens bottom NMR panel.
    let msg = panel
        .paste_structure_auto("##TITLE=Demo\n##JCAMP-DX=5.0\n##END=")
        .expect("jcamp paste");
    assert!(msg.contains("JCAMP-DX"));
    assert!(panel.show_bottom_nmr_panel);
    assert_eq!(panel.experimental_spectra.len(), 1);
    assert!(panel.auto_assign_result.is_none());
}

#[test]
fn io_formats_export_svg_pdf_png_and_adapter_delegation() {
    assert_eq!(IoFormat::ALL.len(), 8);
    assert!(IoFormat::MolV2000.can_import());
    assert!(IoFormat::Sdf.can_import());
    assert!(IoFormat::Smiles.can_import());
    assert!(IoFormat::InChI.can_import());
    assert_eq!(
        IoFormat::InChI.label(),
        "InChI (import) / Structure ID (FERRIC-STRUCT export)"
    );
    assert!(IoFormat::JcampDx.can_import());
    assert!(!IoFormat::Svg.can_import());
    assert!(!IoFormat::Pdf.can_import());
    assert!(!IoFormat::Png.can_import());

    let mut panel = ChemDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
    panel.selected_io_format = IoFormat::Svg;
    panel.refresh_export_buffer();
    assert!(panel.io_text_buffer.starts_with("<svg"));

    panel.selected_io_format = IoFormat::Pdf;
    panel.refresh_export_buffer();
    assert!(panel.last_pdf_bytes_len > 100);

    panel.selected_io_format = IoFormat::Png;
    panel.refresh_export_buffer();
    assert!(panel.last_png_bytes_len > 100);

    panel.selected_io_format = IoFormat::Smiles;
    panel.refresh_export_buffer();
    assert!(panel.io_text_buffer.contains('O'));

    // Mock adapter overrides export and properties/prediction/clean/name.
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut mock = MockAdapter::new(calls.clone());
    mock.export_override = Some(Ok("CUSTOM_EXPORT".to_string()));
    panel.set_backend_adapter(Box::new(mock));
    panel.refresh_export_buffer();
    assert_eq!(panel.io_text_buffer, "CUSTOM_EXPORT");
    assert_eq!(panel.cached_1h.len(), 2);
    assert_eq!(panel.cached_13c.len(), 2);
    assert_eq!(panel.cached_1h_meta[0].source, "ensemble");
    assert_eq!(panel.cached_13c_meta[0].source, "gnn");

    panel.clean_2d_structure();
    panel.name_or_smiles_input = "mock_ethanol".to_string();
    panel.convert_name_or_smiles_to_structure();
    assert_eq!(panel.scene.atoms.len(), 3);
    panel.convert_structure_to_name_or_smiles();
    assert_eq!(panel.name_or_smiles_input, "mock_compound");

    let (spec, label) = panel
        .predict_1d_from_current_scene_with_solvent(false, 500.0, Some("DMSO-d6"))
        .expect("predict via adapter");
    assert!(label.contains("DMSO-d6"));
    assert!(!spec.real.is_empty());

    let seen = calls.lock().unwrap();
    assert!(seen.iter().any(|c| c == "clean_2d"));
    assert!(seen.iter().any(|c| c == "name_to_scene:mock_ethanol"));
    assert!(seen.iter().any(|c| c == "scene_to_name"));
    assert!(seen.iter().any(|c| c.starts_with("export:Smiles:CDCl3")));
}

#[test]
fn debounced_live_analytics_and_fresh_readonly_snapshot() {
    let mut panel = ChemDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
    let rev0 = panel.prediction_revision;
    assert!(!panel.is_prediction_debounce_pending());
    assert!(!panel.is_prediction_stale());

    panel.set_prediction_solvent_debounced("DMSO-d6", 1.00);
    assert!(panel.is_prediction_debounce_pending());
    assert!(panel.is_prediction_stale());
    assert!(!panel.tick_debounced_prediction(1.04));
    assert!(panel.tick_debounced_prediction(1.09));
    assert!(!panel.is_prediction_debounce_pending());
    assert!(!panel.is_prediction_stale());
    assert_eq!(panel.prediction_revision, rev0 + 1);
    assert_eq!(panel.last_prediction_time_s, Some(1.09));
}

#[test]
fn extract_active_molecule_subgraph_and_solvent_sync() {
    let mut panel = ChemDrawPanel::new();
    let mut sel = BTreeSet::new();
    sel.insert((panel.scene.atoms.len() - 1) as u32);
    let (sub, idx, total) = extract_active_molecule_subgraph(&panel.scene, &sel, 0);
    assert_eq!(total, 2);
    assert_eq!(idx, 1);
    assert_eq!(sub.atoms.len(), 10);

    let sp = panel.build_active_scene_spectrum_1d();
    panel.sync_experimental_spectra_with_solvents(
        vec![sp.clone(), sp],
        vec![Some("CDCl3".to_string()), Some("D2O".to_string())],
        1,
    );
    assert_eq!(panel.selected_experimental_idx, Some(1));
    assert_eq!(panel.experimental_solvent.as_deref(), Some("D2O"));

    panel.nmr_tab = NmrViewTab::Carbon13C;
    panel.embed_1d_spectrum_on_canvas();
    assert_eq!(panel.scene.spectra_1d.len(), 1);
    panel.send_active_1d_to_suite();
    assert!(panel.pending_send_to_1d.is_some());
}

#[test]
fn headless_egui_hit_testing_shortcuts_pan_and_legend() {
    let ctx = egui::Context::default();
    let mut panel = ChemDrawPanel::new();
    panel.set_scene(RenderScene::new());
    panel.show_right_drawer = false;
    panel.show_bottom_nmr_panel = true;
    panel.cam_center_mol = [0.0, 0.0];
    panel.pixels_per_bond = 40.0;
    panel.scene.add_atom(SceneAtom::carbon(0.0, 0.0));
    panel.scene.add_atom(SceneAtom::carbon(2.0, 0.0));
    panel.scene.add_bond(SceneBond::single(0, 1));
    panel.scene.reaction_arrows.push(SceneReactionArrow {
        from: [3.0, 0.0],
        to: [5.0, 0.0],
        kind: ArrowKind::Solid,
        above_text: None,
        below_text: None,
        color: None,
    });
    panel.scene.curved_arrows.push(SceneCurvedArrow::from_chord(
        [0.0, 2.0],
        [2.0, 2.0],
        0.0,
        PushingArrowKind::FullTwoElectron,
    ));
    panel.scene.orbitals.push(SceneOrbital {
        center: [-3.0, 0.0],
        size_mol: 1.0,
        angle_deg: 0.0,
        orbital_type: OrbitalType::P,
        shading: OrbitalShading::ShadedAndOpen,
        color: None,
    });
    panel.scene.tlc_plates.push(SceneTlcPlate {
        origin: [-5.0, -2.0],
        width_mol: 1.5,
        height_mol: 2.0,
        lane_labels: vec![],
        baseline_frac: 0.1,
        solvent_front_frac: 0.9,
        show_rf_scale: false,
        spots: vec![],
    });
    panel.scene.texts.push(SceneText {
        pos: [0.0, -3.0],
        text: "Note".to_string(),
        font_size_pt: None,
        bold: false,
        italic: false,
        centered: true,
        color: None,
    });

    // Warm up frame to populate `last_canvas_rect` and `last_tool_slot_rects`.
    let _ = run_frame(&ctx, &mut panel, 0.0, vec![], egui::Modifiers::NONE);
    let crect = panel.last_canvas_rect.expect("canvas rect");
    assert!(panel.last_tool_rail_rect.is_some());
    assert!(!panel.last_tool_slot_rects.is_empty());

    let cam0 = panel.cam_center_mol;
    let ppb0 = panel.pixels_per_bond as f64;
    let to_screen = |mx: f64, my: f64| {
        egui::pos2(
            (crect.center().x as f64 + (mx - cam0[0]) * ppb0) as f32,
            (crect.center().y as f64 - (my - cam0[1]) * ppb0) as f32,
        )
    };

    // Hover atom 0.
    let _ = run_frame(
        &ctx,
        &mut panel,
        0.1,
        vec![egui::Event::PointerMoved(to_screen(0.0, 0.0))],
        egui::Modifiers::NONE,
    );
    assert_eq!(panel.hover_target, Some(HoverTarget::Atom(0)));

    // Hover bond 0 midpoint.
    let _ = run_frame(
        &ctx,
        &mut panel,
        0.2,
        vec![egui::Event::PointerMoved(to_screen(1.0, 0.0))],
        egui::Modifiers::NONE,
    );
    assert_eq!(panel.hover_target, Some(HoverTarget::Bond(0)));

    // Hover reaction arrow.
    let _ = run_frame(
        &ctx,
        &mut panel,
        0.25,
        vec![egui::Event::PointerMoved(to_screen(4.0, 0.0))],
        egui::Modifiers::NONE,
    );
    assert_eq!(panel.hover_target, Some(HoverTarget::ReactionArrow(0)));

    // Hover orbital.
    let _ = run_frame(
        &ctx,
        &mut panel,
        0.3,
        vec![egui::Event::PointerMoved(to_screen(-3.0, 0.0))],
        egui::Modifiers::NONE,
    );
    assert_eq!(panel.hover_target, Some(HoverTarget::Orbital(0)));

    // Hover text label.
    let _ = run_frame(
        &ctx,
        &mut panel,
        0.35,
        vec![egui::Event::PointerMoved(to_screen(0.0, -3.0))],
        egui::Modifiers::NONE,
    );
    assert_eq!(panel.hover_target, Some(HoverTarget::Text(0)));

    // Hover empty space, press `?` and `F1` to toggle hotkey legend window.
    let _ = run_frame(
        &ctx,
        &mut panel,
        0.4,
        vec![
            egui::Event::PointerMoved(to_screen(6.0, 4.0)),
            egui::Event::Text("?".to_string()),
        ],
        egui::Modifiers::NONE,
    );
    assert!(panel.show_hotkey_legend);
    panel.draw_hotkey_legend_window(&ctx);
    let _ = run_frame(
        &ctx,
        &mut panel,
        0.45,
        vec![egui::Event::Key {
            key: egui::Key::F1,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }],
        egui::Modifiers::NONE,
    );
    assert!(!panel.show_hotkey_legend);

    // Atom-targeted shortcuts: O element, + charge, R CIP badge, then Undo/Redo.
    panel.selected_atoms.clear();
    panel.selected_atoms.insert(0);
    let _ = run_frame(
        &ctx,
        &mut panel,
        0.5,
        vec![
            egui::Event::PointerMoved(to_screen(0.0, 0.0)),
            egui::Event::Text("o".to_string()),
            egui::Event::Text("+".to_string()),
            egui::Event::Text("r".to_string()),
        ],
        egui::Modifiers::NONE,
    );
    assert_eq!(panel.scene.atoms[0].label, "O");
    assert_eq!(panel.scene.atoms[0].charge, 1);
    assert!(panel.scene.atoms[0].cip_label.is_some());

    // Undo and Redo via Cmd/Ctrl+Z and Cmd/Ctrl+Y.
    let _ = run_frame(
        &ctx,
        &mut panel,
        0.55,
        vec![egui::Event::Key {
            key: egui::Key::Z,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::COMMAND,
        }],
        egui::Modifiers::COMMAND,
    );
    assert!(panel.scene.atoms[0].cip_label.is_none());

    let _ = run_frame(
        &ctx,
        &mut panel,
        0.6,
        vec![egui::Event::Key {
            key: egui::Key::Y,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::COMMAND,
        }],
        egui::Modifiers::COMMAND,
    );
    assert!(panel.scene.atoms[0].cip_label.is_some());

    // Spacebar pan while dragging shifts camera center.
    let cam_before = panel.cam_center_mol;
    let p_start = to_screen(6.0, 4.0);
    let p_mid = egui::pos2(p_start.x + 20.0, p_start.y + 10.0);
    let p_end = egui::pos2(p_start.x + 100.0, p_start.y + 50.0);
    let _ = run_frame(
        &ctx,
        &mut panel,
        0.68,
        vec![
            egui::Event::Key {
                key: egui::Key::Space,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            },
            egui::Event::PointerMoved(p_start),
        ],
        egui::Modifiers::NONE,
    );
    let _ = run_frame(
        &ctx,
        &mut panel,
        0.70,
        vec![egui::Event::PointerButton {
            pos: p_start,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        }],
        egui::Modifiers::NONE,
    );
    let _ = run_frame(
        &ctx,
        &mut panel,
        0.72,
        vec![egui::Event::PointerMoved(p_mid)],
        egui::Modifiers::NONE,
    );
    let _ = run_frame(
        &ctx,
        &mut panel,
        0.74,
        vec![egui::Event::PointerMoved(p_end)],
        egui::Modifiers::NONE,
    );
    let _ = run_frame(
        &ctx,
        &mut panel,
        0.76,
        vec![
            egui::Event::PointerButton {
                pos: p_end,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            },
            egui::Event::Key {
                key: egui::Key::Space,
                physical_key: None,
                pressed: false,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            },
        ],
        egui::Modifiers::NONE,
    );
    assert!(
        (panel.cam_center_mol[0] - cam_before[0]).abs() > 0.1,
        "cam_before={cam_before:?} cam_after={:?}",
        panel.cam_center_mol
    );

    // Select All via Cmd/Ctrl+A when canvas hovered.
    panel.selected_atoms.clear();
    let _ = run_frame(
        &ctx,
        &mut panel,
        0.8,
        vec![
            egui::Event::PointerMoved(to_screen(6.0, 4.0)),
            egui::Event::Key {
                key: egui::Key::A,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::COMMAND,
            },
        ],
        egui::Modifiers::COMMAND,
    );
    assert_eq!(panel.selected_atoms.len(), panel.scene.atoms.len());

    // Toast expiry via frame time.
    let _ = panel.sprout_functional_group("UNKNOWN_GROUP");
    assert!(panel.sprout_toast.is_some());
    let _ = run_frame(&ctx, &mut panel, 10.0, vec![], egui::Modifiers::NONE);
    assert!(panel.sprout_toast.is_none());

    // Ensure `draw_hotkey_legend_window_in_rect` works cleanly.
    panel.show_hotkey_legend = true;
    panel.draw_hotkey_legend_window_in_rect(&ctx, crect);
    assert!(panel.show_hotkey_legend);
    // Keep unused import warning clean.
    let _ = DrawTool::SelectBox;
    let _ = BTreeMap::<String, String>::new();
}

#[test]
fn inchi_honest_export_and_clean_room_import() {
    let mut panel = ChemDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
    assert!(IoFormat::InChI.can_import());
    assert_eq!(
        IoFormat::InChI.label(),
        "InChI (import) / Structure ID (FERRIC-STRUCT export)"
    );

    // Export still emits neutral FERRIC-STRUCT ID with honest status message.
    panel.selected_io_format = IoFormat::InChI;
    panel.refresh_export_buffer();
    assert!(panel.status_msg.contains("FERRIC-STRUCT"));
    assert!(panel.status_msg.contains("not InChI"));
    assert!(!panel.io_text_buffer.starts_with("InChI=1S/"));

    // Import via buffer parses standard IUPAC InChI into scene.
    panel.io_text_buffer = "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3".to_string();
    panel.import_from_buffer();
    assert_eq!(
        panel.scene.atoms.len(),
        3,
        "ethanol should import 3 heavy atoms"
    );

    // Paste auto accepts InChI=1S/... cleanly.
    let paste_msg = panel
        .paste_structure_auto("InChI=1S/CH4/h1H4")
        .expect("methane InChI should paste");
    assert_eq!(paste_msg, "InChI pasted (1 atoms).");
    assert_eq!(
        panel.scene.atoms.len(),
        1,
        "methane should import 1 heavy atom"
    );

    // Convert input accepts InChI=1S/... cleanly.
    panel.name_or_smiles_input = "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3".to_string();
    panel.convert_name_or_smiles_to_structure();
    assert_eq!(panel.scene.atoms.len(), 3);

    // Fail-closed refusal of one-way FERRIC-STRUCT / FERRIC-HASH IDs and unsupported InChI.
    let atoms_before = panel.scene.atoms.len();
    panel.io_text_buffer = "FERRIC-STRUCT:CH4:abcd".to_string();
    panel.import_from_buffer();
    assert_eq!(panel.scene.atoms.len(), atoms_before);
    assert!(panel.status_msg.contains("FERRIC-STRUCT"));

    assert!(panel
        .paste_structure_auto("FERRIC-STRUCT:CH4:abcd")
        .is_err());
    assert!(panel
        .paste_structure_auto("FERRIC-HASH-0123456789ABCDEF")
        .is_err());
    // Atomic hydrogen radical and unknown layers fail closed with actionable guidance.
    assert!(panel.paste_structure_auto("InChI=1S/H").is_err());
    assert!(panel.paste_structure_auto("InChI=1S/CH4/h1H4/z1").is_err());
    assert_eq!(panel.scene.atoms.len(), atoms_before);

    // Isotopic InChI `/i` layer imports cleanly in R2.
    let iso_msg = panel
        .paste_structure_auto("InChI=1S/CH4/h1H4/i1+1")
        .expect("13C-methane InChI should paste");
    assert_eq!(iso_msg, "InChI pasted (1 atoms).");
    assert_eq!(panel.scene.atoms.len(), 1);
    assert_eq!(panel.scene.atoms[0].isotope, Some(13));
}

#[test]
fn multi_component_salt_properties_and_exports_retain_all_ions() {
    let mut salt = RenderScene::new();
    let mut na = SceneAtom::new("Na", 0.0, 0.0);
    na.charge = 1;
    let mut cl = SceneAtom::new("Cl", 2.0, 0.0);
    cl.charge = -1;
    salt.add_atom(na);
    salt.add_atom(cl);

    let mut panel = ChemDrawPanel::new();
    panel.set_scene(salt);
    assert_eq!(panel.total_molecules, 2);
    assert_eq!(panel.cached_props.formula_hill, "ClNa");
    assert_eq!(panel.cached_props.heavy_atoms, 2);
    assert!(
        (panel.cached_props.molecular_weight - 58.44).abs() < 0.1,
        "got mw={}",
        panel.cached_props.molecular_weight
    );

    panel.selected_io_format = IoFormat::Smiles;
    panel.refresh_export_buffer();
    assert!(
        panel.io_text_buffer.contains("Na") && panel.io_text_buffer.contains("Cl"),
        "SMILES dropped an ion: {}",
        panel.io_text_buffer
    );

    panel.selected_io_format = IoFormat::MolV2000;
    panel.refresh_export_buffer();
    assert!(
        panel.io_text_buffer.contains("Na") && panel.io_text_buffer.contains("Cl"),
        "MOL dropped an ion: {}",
        panel.io_text_buffer
    );

    panel.selected_io_format = IoFormat::Sdf;
    panel.refresh_export_buffer();
    assert!(
        panel.io_text_buffer.contains("Na") && panel.io_text_buffer.contains("Cl"),
        "SDF dropped an ion: {}",
        panel.io_text_buffer
    );

    // Active-molecule-only status disclosure on multi-component scenes.
    panel.convert_structure_to_name_or_smiles();
    assert!(
        panel.status_msg.contains("(active molecule only)"),
        "expected active-molecule disclosure, got: {}",
        panel.status_msg
    );

    // On a reaction scheme, same-side single-atom counterions are included while
    // species on the opposite side of the reaction arrow are excluded.
    let mut rxn = RenderScene::new();
    let mut na_ion = SceneAtom::new("Na", -4.0, 0.0);
    na_ion.charge = 1;
    let mut cl_ion = SceneAtom::new("Cl", -3.0, 0.0);
    cl_ion.charge = -1;
    let mut o_prod = SceneAtom::new("O", 4.0, 0.0);
    o_prod.charge = 0;
    let mut o_prod2 = SceneAtom::new("O", 5.0, 0.0);
    o_prod2.charge = 0;
    rxn.add_atom(na_ion);
    rxn.add_atom(cl_ion);
    let p0 = rxn.add_atom(o_prod);
    let p1 = rxn.add_atom(o_prod2);
    rxn.add_bond(SceneBond::double(p0, p1));
    rxn.reaction_arrows.push(SceneReactionArrow {
        from: [-1.0, 0.0],
        to: [1.0, 0.0],
        kind: ArrowKind::Solid,
        above_text: None,
        below_text: None,
        color: None,
    });
    panel.set_scene(rxn);
    assert_eq!(panel.cached_props.formula_hill, "ClNa");
    assert!((panel.cached_props.molecular_weight - 58.44).abs() < 0.1);
}

#[test]
fn bond_drag_from_edge_uses_press_origin_and_attaches_to_atom() {
    let ctx = egui::Context::default();
    let mut panel = ChemDrawPanel::new();
    let mut s = RenderScene::new();
    s.add_atom(SceneAtom::carbon(0.0, 0.0));
    panel.set_scene(s);
    panel.show_right_drawer = false;
    panel.show_bottom_nmr_panel = false;
    panel.cam_center_mol = [0.0, 0.0];
    panel.pixels_per_bond = 50.0;
    panel.active_tool = DrawTool::Bond {
        order: nmr_core::chem_render::BondOrder::Single,
        stereo: nmr_core::chem_render::BondStereo::None,
    };

    // Warm up frame to populate `last_canvas_rect`.
    let _ = run_frame(&ctx, &mut panel, 0.0, vec![], egui::Modifiers::NONE);
    let crect = panel.last_canvas_rect.expect("canvas rect");
    let to_screen = |mx: f64, my: f64| {
        egui::pos2(
            (crect.center().x as f64 + mx * 50.0) as f32,
            (crect.center().y as f64 - my * 50.0) as f32,
        )
    };

    // Press at (0.24, 0.0) — strictly inside the 0.30 hit radius of atom 0,
    // then drag past egui's drag threshold to (1.5, 0.0) so post-threshold
    // interact_pointer_pos would be outside 0.30!
    let p_press = to_screen(0.24, 0.0);
    let p_thresh = to_screen(0.45, 0.0);
    let p_end = to_screen(1.5, 0.0);
    let _ = run_frame(
        &ctx,
        &mut panel,
        0.02,
        vec![egui::Event::PointerMoved(p_press)],
        egui::Modifiers::NONE,
    );
    let _ = run_frame(
        &ctx,
        &mut panel,
        0.04,
        vec![egui::Event::PointerButton {
            pos: p_press,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        }],
        egui::Modifiers::NONE,
    );
    let _ = run_frame(
        &ctx,
        &mut panel,
        0.06,
        vec![egui::Event::PointerMoved(p_thresh)],
        egui::Modifiers::NONE,
    );
    let _ = run_frame(
        &ctx,
        &mut panel,
        0.08,
        vec![egui::Event::PointerMoved(p_end)],
        egui::Modifiers::NONE,
    );
    let _ = run_frame(
        &ctx,
        &mut panel,
        0.10,
        vec![egui::Event::PointerButton {
            pos: p_end,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }],
        egui::Modifiers::NONE,
    );

    assert_eq!(
        panel.scene.atoms.len(),
        2,
        "expected bond to attach to atom 0 instead of spawning a disconnected atom"
    );
    assert_eq!(panel.scene.bonds.len(), 1);
    assert_eq!(panel.scene.bonds[0].a, 0);
    assert_eq!(panel.scene.bonds[0].b, 1);
}

#[test]
fn element_keys_via_event_text_and_kekule_scene_forwarded_to_adapter() {
    let ctx = egui::Context::default();
    let mut panel = ChemDrawPanel::new();
    let mut s = RenderScene::new();
    s.add_atom(SceneAtom::carbon(0.0, 0.0));
    panel.set_scene(s);
    panel.show_right_drawer = false;
    panel.show_bottom_nmr_panel = false;
    panel.cam_center_mol = [0.0, 0.0];
    panel.pixels_per_bond = 40.0;
    panel.selected_atoms.insert(0);

    let _ = run_frame(&ctx, &mut panel, 0.0, vec![], egui::Modifiers::NONE);
    for (txt, expected) in [
        ("n", "N"),
        ("s", "S"),
        ("f", "F"),
        ("l", "Cl"),
        ("b", "Br"),
        ("B", "B"),
    ] {
        let _ = run_frame(
            &ctx,
            &mut panel,
            0.1,
            vec![egui::Event::Text(txt.to_string())],
            egui::Modifiers::NONE,
        );
        assert_eq!(panel.scene.atoms[0].label, expected, "key={txt}");
    }

    // Build Kekulé benzene (alternating single/double bonds) and verify forwarding to adapter.
    let kekule = nmr_core::chem_render::regular_polygon_scene(
        6,
        0.0,
        0.0,
        std::f64::consts::FRAC_PI_2,
        true,
    );
    let captured: Arc<Mutex<Option<(usize, usize)>>> = Arc::new(Mutex::new(None));
    struct CapturingAdapter {
        captured: Arc<Mutex<Option<(usize, usize)>>>,
    }
    impl ChemBackendAdapter for CapturingAdapter {
        fn scene_to_name_and_smiles(&self, scene: &RenderScene) -> Option<(String, String)> {
            *self.captured.lock().unwrap() = Some((scene.atoms.len(), scene.bonds.len()));
            Some(("benzene".to_string(), "c1ccccc1".to_string()))
        }
    }
    panel.set_scene(kekule);
    panel.set_backend_adapter(Box::new(CapturingAdapter {
        captured: captured.clone(),
    }));
    panel.convert_structure_to_name_or_smiles();
    assert_eq!(*captured.lock().unwrap(), Some((6, 6)));
    assert_eq!(panel.name_or_smiles_input, "benzene");
}

#[test]
fn cursor_anchored_zoom_preserves_mol_point_under_pointer() {
    let ctx = egui::Context::default();
    let mut panel = ChemDrawPanel::new();
    panel.show_right_drawer = false;
    panel.show_bottom_nmr_panel = false;
    panel.cam_center_mol = [0.0, 0.0];
    panel.pixels_per_bond = 40.0;

    let _ = run_frame(&ctx, &mut panel, 0.0, vec![], egui::Modifiers::NONE);
    let crect = panel.last_canvas_rect.expect("canvas rect");
    let pointer = egui::pos2(crect.center().x + 140.0, crect.center().y - 90.0);
    let to_mol = |p: &ChemDrawPanel, sp: egui::Pos2| {
        [
            p.cam_center_mol[0] + (sp.x - crect.center().x) as f64 / p.pixels_per_bond as f64,
            p.cam_center_mol[1] - (sp.y - crect.center().y) as f64 / p.pixels_per_bond as f64,
        ]
    };
    let anchor_before = to_mol(&panel, pointer);
    let ppb_before = panel.pixels_per_bond;

    let _ = run_frame(
        &ctx,
        &mut panel,
        0.05,
        vec![
            egui::Event::PointerMoved(pointer),
            egui::Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: egui::vec2(0.0, 80.0),
                modifiers: egui::Modifiers::NONE,
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Unknown,
            },
        ],
        egui::Modifiers::NONE,
    );
    assert!(panel.pixels_per_bond > ppb_before);
    let anchor_after = to_mol(&panel, pointer);
    assert!(
        (anchor_after[0] - anchor_before[0]).abs() < 1e-3,
        "x drifted: {anchor_before:?} -> {anchor_after:?}"
    );
    assert!(
        (anchor_after[1] - anchor_before[1]).abs() < 1e-3,
        "y drifted: {anchor_before:?} -> {anchor_after:?}"
    );
}

#[test]
fn end_to_end_live_nmr_standalone_predictor_and_jcamp_export() {
    let mut panel = ChemDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
    panel.prediction_solvent = "CDCl3".to_string();
    panel.spectrometer_mhz = 500.0;
    panel.recompute_live_analytics();
    assert_eq!(panel.cached_props.formula_hill, "C11H12O4");
    assert!(
        !panel.cached_1h.is_empty(),
        "live 1H NMR prediction must be non-empty"
    );
    assert!(
        !panel.cached_13c.is_empty(),
        "live 13C NMR prediction must be non-empty"
    );
    assert!(
        panel.cached_1h.iter().any(|s| s.ppm > 6.5 && s.ppm < 8.5),
        "cached_1h={:?}",
        panel.cached_1h
    );
    assert!(panel.cached_13c.iter().any(|s| s.ppm > 160.0));

    let (spec_h1, report_h1) = ChemDrawPanel::predict_1d_from_smiles_standalone_with_solvent(
        "CC(=O)OCC",
        false,
        400.0,
        Some("CDCl3"),
    )
    .expect("standalone 1H prediction");
    assert!(!spec_h1.real.is_empty());
    assert!(report_h1.contains("400"));

    let (spec_c13, report_c13) = ChemDrawPanel::predict_1d_from_smiles_standalone_with_solvent(
        "CC(=O)OCC",
        true,
        400.0,
        Some("CDCl3"),
    )
    .expect("standalone 13C prediction");
    assert!(!spec_c13.real.is_empty());
    assert!(report_c13.contains("13C") || report_c13.contains("¹³C"));

    panel.nmr_tab = NmrViewTab::Proton1H;
    panel.selected_io_format = IoFormat::JcampDx;
    panel.refresh_export_buffer();
    assert!(
        panel.io_text_buffer.contains("##JCAMP-DX="),
        "JCAMP-DX export must emit real spectrum: {}",
        panel.io_text_buffer.chars().take(120).collect::<String>()
    );
    assert!(panel.io_text_buffer.contains("##XYDATA="));
}

#[test]
fn properties_target_scene_handles_vertical_and_diagonal_reaction_arrows() {
    // Vertical reaction scheme: reactant below (y = -4), product above (y = +4), arrow pointing UP.
    let mut panel = ChemDrawPanel::new();
    let mut scene = RenderScene::new();
    // Ethanol (reactant, below)
    let c0 = scene.add_atom(SceneAtom::carbon(0.0, -4.0));
    let c1 = scene.add_atom(SceneAtom::carbon(1.0, -4.0));
    let o0 = scene.add_atom(SceneAtom::new("O", 2.0, -4.0));
    scene.add_bond(SceneBond::single(c0, c1));
    scene.add_bond(SceneBond::single(c1, o0));
    // Same-side Na+ counterion (below)
    let mut na = SceneAtom::new("Na", 3.2, -4.0);
    na.charge = 1;
    scene.add_atom(na);
    // Acetone (product, above)
    let p0 = scene.add_atom(SceneAtom::carbon(0.0, 4.0));
    let p1 = scene.add_atom(SceneAtom::carbon(1.0, 4.0));
    let p2 = scene.add_atom(SceneAtom::carbon(2.0, 4.0));
    let po = scene.add_atom(SceneAtom::new("O", 1.0, 5.0));
    scene.add_bond(SceneBond::single(p0, p1));
    scene.add_bond(SceneBond::single(p1, p2));
    scene.add_bond(SceneBond::double(p1, po));
    scene.reaction_arrows.push(SceneReactionArrow {
        from: [1.0, -1.5],
        to: [1.0, 1.5],
        kind: ArrowKind::Solid,
        above_text: None,
        below_text: None,
        color: None,
    });
    panel.set_scene(scene);
    panel.active_molecule_index = 0;
    panel.recompute_live_analytics();
    assert_eq!(
        panel.cached_props.formula_hill, "C2H6NaO",
        "vertical arrow must keep same-side counterion Na+ and exclude product above"
    );
    assert_eq!(panel.cached_stoich.len(), 3);
    assert_eq!(panel.cached_stoich[0].role, "Reactant");
    assert_eq!(panel.cached_stoich[2].role, "Product");
}

#[test]
fn p2_13_predict_1d_from_current_scene_refreshes_dirty_cache() {
    let mut panel = ChemDrawPanel::new();
    let c0 = panel.scene.add_atom(SceneAtom::carbon(0.0, 0.0));
    let c1 = panel.scene.add_atom(SceneAtom::carbon(1.0, 0.0));
    panel.scene.add_bond(SceneBond::single(c0, c1));
    panel.recompute_live_analytics();
    let rev_before = panel.prediction_revision;
    assert!(!panel.is_prediction_stale());

    // Mutate scene and mark dirty without manually recomputing live analytics.
    let o0 = panel.scene.add_atom(SceneAtom::new("O", 2.0, 0.0));
    panel.scene.add_bond(SceneBond::single(c1, o0));
    panel.mark_structure_or_solvent_edited(1.0);
    assert!(panel.is_prediction_stale());

    let (_spec, _lbl) = panel
        .predict_1d_from_current_scene(false, 500.0)
        .expect("predict_1d_from_current_scene should succeed");
    assert!(
        !panel.is_prediction_stale(),
        "predict_1d_from_current_scene must refresh stale cached analytics"
    );
    assert!(
        panel.prediction_revision > rev_before,
        "prediction_revision must advance after refreshing dirty scene"
    );
}
