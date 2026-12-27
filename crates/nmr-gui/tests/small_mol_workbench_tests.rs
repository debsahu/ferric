//! Integration tests for Phase 30 small-molecule workbench features (`Spec 24`):
//! - T30.2: Single-keystroke heteroatoms, quick rings, functional sprouts, bond cycling, hotkey legend,
//!   one-step SMILES/MOL/SDF paste, and monotonic `egui` time debounced `nmr_predict`.
//! - T30.3: Unified 3-zone workbench (Zone 1 Measured/Fitted/Residual overlays, Zone 2 interactive
//!   structure <-> 1D peak <-> 2D cross-peak highlight rings + diagnostics + Signal Detail QM Refine,
//!   Zone 3 coordinated 6 tabs + residual sparklines + 1-click zoom-to-signal).
//! - T30.6: 1D ppm-window & 2D box region lasso (`UiRegionSelection`) + Copy Selection Context.
//!
//! Provenance: Original verification suite over `nmr-gui` + `nmr-core` (`wasm32`-clean, zero
//! `std::time::Instant`, zero emojis).

use eframe::egui;
use nmr_core::chem_analyt::nmr_predict::{predict_nmr_with_options, NmrNucleus, NmrPredictOptions};
use nmr_core::chem_analyt::AnalytMol;
use nmr_core::chem_mol::{clean_2d, parse_smiles};
use nmr_core::chem_render::{BondOrder, RenderScene, SceneAtom, SceneBond, SpectrumSignal1D};
use nmr_core::evidence_graph::{
    AssignmentLink, AssignmentMode, EvidenceGraph, EvidenceNucleus, ExperimentKind,
    MolecularTarget, ResonanceEntity, SpectralAnchor, SpectralObservation,
};
use nmr_core::nmr1d::{Experiment1DKind, Spectrum1D};
use nmr_core::qm_multiplet::{
    evaluate_qm_spectrum, simulate_qm_transitions, QmCoupling, QmFitConfig, QmLineshapeConfig,
    QmSpin, QmSpinSystem,
};
use nmr_core::spectrum::AxisPpm;
use nmr_gui::chem_canvas::{ChemBackendAdapter, ChemDrawPanel, SignalPredictionMeta};
use nmr_gui::mcp_bridge::{McpBridgeController, McpBridgePermission};
use nmr_gui::stack1d_panel::{
    build_clean_1h_showcase_trace, render_small_molecule_3zone_workbench, CrossPeak2dLink,
    InspectorTab1d, Stack1dState, ToolMode1d, Trace1d, UiRegionSelection,
};
use nmr_gui::workbench_mode::{audit_text_layout, SmallMoleculeView};
use nmr_gui::workbook::build_showcase_small_molecule_1h_trace;

struct TestOctetAnalytBackend;

/// Execute a headless `egui` test pass and clear `textures_delta` immediately so debug builds do
/// not trip `epaint`'s unapplied `TexturesDelta::drop` assertion (`B4`).
fn run_ui_clean(
    ctx: &egui::Context,
    raw: egui::RawInput,
    run_ui: impl FnMut(&mut egui::Ui),
) -> egui::FullOutput {
    let mut out = ctx.run_ui(raw, run_ui);
    out.textures_delta.clear();
    out
}

impl ChemBackendAdapter for TestOctetAnalytBackend {
    fn predict_nmr_1h_13c_with_meta(
        &self,
        scene: &RenderScene,
        _mhz: f64,
        solvent: Option<&str>,
    ) -> Option<(
        Vec<(SpectrumSignal1D, SignalPredictionMeta)>,
        Vec<(SpectrumSignal1D, SignalPredictionMeta)>,
    )> {
        if scene.atoms.is_empty() {
            return Some((Vec::new(), Vec::new()));
        }
        let mut mol = nmr_core::chem_mol::Molecule::new();
        for a in &scene.atoms {
            let mut ma = nmr_core::chem_mol::Atom::new(&a.label);
            ma.x = a.x * 1.54;
            ma.y = a.y * 1.54;
            ma.formal_charge = a.charge;
            mol.add_atom(ma);
        }
        for b in &scene.bonds {
            let kind = match b.order {
                BondOrder::Double => nmr_core::chem_mol::BondKind::Double,
                BondOrder::Triple => nmr_core::chem_mol::BondKind::Triple,
                BondOrder::Aromatic => nmr_core::chem_mol::BondKind::Aromatic,
                _ => nmr_core::chem_mol::BondKind::Single,
            };
            mol.add_bond(b.a, b.b, kind);
        }
        let am = AnalytMol::from(&mol);
        let opts = NmrPredictOptions::default();
        let h1_pred = predict_nmr_with_options(&am, NmrNucleus::H1, solvent, &opts);
        let c13_pred = predict_nmr_with_options(&am, NmrNucleus::C13, solvent, &opts);
        let to_gui = |pred: nmr_core::chem_analyt::nmr_predict::NmrPrediction, nuc: NmrNucleus| {
            pred.signals
                .into_iter()
                .map(|s| {
                    let mult = s.multiplicity();
                    let quality = format!("{:?}", s.quality(nuc)).to_ascii_lowercase();
                    let couplings: Vec<f64> = s.couplings.iter().map(|c| c.j_hz).collect();
                    let sig = SpectrumSignal1D {
                        ppm: s.shift_ppm,
                        multiplicity: mult,
                        couplings_hz: couplings,
                        integral: s.nuclei.max(1) as f64,
                        atom_indices: s.atoms.clone(),
                        assignment_label: (!s.group_label.is_empty()).then_some(s.group_label),
                    };
                    let meta = SignalPredictionMeta {
                        sd_ppm: s.sd_ppm,
                        source: format!("{:?}", s.source),
                        sphere_level: s.sphere_level,
                        quality,
                        familiarity: s.familiarity,
                    };
                    (sig, meta)
                })
                .collect::<Vec<_>>()
        };
        Some((
            to_gui(h1_pred, NmrNucleus::H1),
            to_gui(c13_pred, NmrNucleus::C13),
        ))
    }
}

fn synthetic_qm_3spin_trace(field_mhz: f64, negative_2j: f64) -> (Stack1dState, QmSpinSystem) {
    let sys = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ha", 3.62),
            QmSpin::new("Hb", 3.55),
            QmSpin::new("Hx", 4.18),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, negative_2j), // negative geminal 2J
            QmCoupling::new(0, 2, 7.2),
            QmCoupling::new(1, 2, 3.8),
        ],
        field_mhz,
    };
    let n = 601usize;
    let lo = 3.20_f64;
    let hi = 4.45_f64;
    let ppm_asc: Vec<f64> = (0..n)
        .map(|i| lo + (hi - lo) * (i as f64 / (n - 1) as f64))
        .collect();
    let ls = QmLineshapeConfig {
        fwhm_hz: 1.6,
        gaussian_fraction: 0.1,
        scale: 120.0,
        baseline_offset: 0.0,
        baseline_slope: 0.0,
    };
    let tr = simulate_qm_transitions(&sys, 1e-6).expect("transitions");
    let obs_asc = evaluate_qm_spectrum(&ppm_asc, &tr, field_mhz, &ls);
    let mut obs_desc = obs_asc;
    obs_desc.reverse();
    let step = -(hi - lo) / ((n - 1) as f64);
    let axis = AxisPpm {
        label: "1H".to_string(),
        size: n,
        first_ppm: hi,
        step_ppm: step,
        obs_mhz: field_mhz,
    };
    let spec = Spectrum1D::new(
        "ABX Test 1H",
        Experiment1DKind::Proton1D,
        axis,
        obs_desc,
        None,
    );
    let mut stack = Stack1dState::with_traces(vec![Trace1d::from_spectrum1d("abx_1h", 0.0, spec)]);
    stack.refresh_active_trace_peaks_and_multiplets();
    stack.analyze_active_trace_multiplets();
    (stack, sys)
}

#[test]
fn test_t30_2_single_keystroke_heteroatoms_rings_sprouts_paste_and_legend() {
    let mut panel = ChemDrawPanel::new();
    let mut two_atoms = RenderScene::new();
    let a0 = two_atoms.add_atom(SceneAtom::carbon(0.0, 0.0));
    let a1 = two_atoms.add_atom(SceneAtom::carbon(1.0, 0.0));
    two_atoms.add_bond(SceneBond::single(a0, a1));
    panel.set_scene(two_atoms);

    // 1. Single-keystroke heteroatom assignment (`C, N, O, S, P, F, L -> Cl, B -> Br, I`) via egui keys
    let ctx = egui::Context::default();
    let vp = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1280.0, 800.0));
    let _ = run_ui_clean(
        &ctx,
        egui::RawInput {
            screen_rect: Some(vp),
            time: Some(1.0),
            ..Default::default()
        },
        |ui| panel.ui(ui),
    );
    let canvas_center = panel.last_canvas_rect.expect("canvas rect").center();

    let key_cases = [
        (egui::Key::N, false, "N"),
        (egui::Key::O, false, "O"),
        (egui::Key::S, false, "S"),
        (egui::Key::P, false, "P"),
        (egui::Key::F, false, "F"),
        (egui::Key::L, false, "Cl"),
        (egui::Key::B, false, "Br"),
        (egui::Key::B, true, "B"),
        (egui::Key::I, false, "I"),
        (egui::Key::C, false, "C"),
    ];
    for (idx, &(key, shift, expected)) in key_cases.iter().enumerate() {
        panel.selected_atoms.clear();
        panel.selected_atoms.insert(a1);
        let mods = egui::Modifiers {
            shift,
            ..Default::default()
        };
        let events = vec![
            egui::Event::PointerMoved(canvas_center),
            egui::Event::Key {
                key,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: mods,
            },
        ];
        let _ = run_ui_clean(
            &ctx,
            egui::RawInput {
                screen_rect: Some(vp),
                time: Some(1.2 + (idx as f64) * 0.2),
                events,
                ..Default::default()
            },
            |ui| panel.ui(ui),
        );
        assert_eq!(
            panel.scene.atoms[a1].label, expected,
            "keystroke {:?} (shift={}) should assign `{expected}`",
            key, shift
        );
    }

    // 2. Toggle hotkey legend via F1 and verify zero overlap & >= 11px font
    let legend_out = run_ui_clean(
        &ctx,
        egui::RawInput {
            screen_rect: Some(vp),
            time: Some(4.0),
            events: vec![
                egui::Event::PointerMoved(canvas_center),
                egui::Event::Key {
                    key: egui::Key::F1,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: egui::Modifiers::default(),
                },
            ],
            ..Default::default()
        },
        |ui| panel.ui(ui),
    );
    assert!(panel.show_hotkey_legend);
    let audit = audit_text_layout(&legend_out.shapes, vp);
    assert!(audit.min_font_px >= 11.0);
    assert!(audit.clipped.is_empty(), "clipped: {:?}", audit.clipped);
    panel.show_hotkey_legend = false;

    // 3. Quick rings (`benzene`, `cyclohexane`, `cyclopentane`, `pyridine`)
    for tid in ["benzene", "cyclohexane", "cyclopentane", "pyridine"] {
        panel.set_scene(RenderScene::new());
        panel.stamp_quick_ring(tid);
        assert!(
            panel.scene.atoms.len() >= 5,
            "quick ring `{tid}` should create >= 5 atoms"
        );
    }

    // 4. Functional-group sprouts (`OH`, `OMe`, `NH2`, `CO2H`, `CF3`, `CN`)
    for grp in ["OH", "OMe", "NH2", "CO2H", "CF3", "CN"] {
        panel.set_scene(RenderScene::new());
        panel.stamp_quick_ring("benzene");
        let n_before = panel.scene.atoms.len();
        panel.selected_atoms.clear();
        panel.selected_atoms.insert(0);
        assert!(panel.sprout_functional_group(grp));
        assert!(
            panel.scene.atoms.len() > n_before,
            "sprouting {grp} should add explicit connected atoms"
        );
    }

    // 5. One-step paste of SMILES, V2000 MOL, and SDF (plus egui::Event::Paste)
    assert!(panel
        .paste_structure_auto("CC(=O)Oc1ccccc1C(=O)O")
        .expect("SMILES paste")
        .starts_with("SMILES"));
    assert_eq!(panel.scene.atoms.len(), 13);

    panel.selected_io_format = nmr_gui::chem_canvas::IoFormat::MolV2000;
    panel.refresh_export_buffer();
    let mol_txt = panel.io_text_buffer.clone();
    panel.set_scene(RenderScene::new());
    assert!(panel
        .paste_structure_auto(&mol_txt)
        .expect("MOL paste")
        .starts_with("MOL"));
    assert_eq!(panel.scene.atoms.len(), 13);

    panel.selected_io_format = nmr_gui::chem_canvas::IoFormat::Sdf;
    panel.refresh_export_buffer();
    let sdf_txt = panel.io_text_buffer.clone();
    panel.set_scene(RenderScene::new());
    assert!(panel
        .paste_structure_auto(&sdf_txt)
        .expect("SDF paste")
        .starts_with("SDF"));
    assert_eq!(panel.scene.atoms.len(), 13);

    // Canvas Event::Paste directly populates scene
    panel.set_scene(RenderScene::new());
    let _ = run_ui_clean(
        &ctx,
        egui::RawInput {
            screen_rect: Some(vp),
            time: Some(5.0),
            events: vec![egui::Event::Paste("CCO".to_string())],
            ..Default::default()
        },
        |ui| panel.ui(ui),
    );
    assert_eq!(panel.scene.atoms.len(), 3);
}

#[test]
fn test_t30_2_debounced_live_prediction_via_egui_monotonic_time() {
    let mut panel = ChemDrawPanel::new();
    panel.set_backend_adapter(Box::new(TestOctetAnalytBackend));
    panel.paste_structure_auto("CCO").expect("ethanol SMILES");

    let rev0 = panel.prediction_revision;
    let shifts_cdcl3 = panel.cached_1h.clone();
    assert!(!shifts_cdcl3.is_empty());

    // Schedule solvent change at monotonic time t = 1.00 s (debounce = 0.08 s)
    panel.set_prediction_solvent_debounced("DMSO-d6", 1.00);
    assert!(panel.is_prediction_debounce_pending());

    let ctx = egui::Context::default();
    let vp = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1280.0, 800.0));
    // Frame at t = 1.04 s (< 0.08 s): still debouncing
    let _ = run_ui_clean(
        &ctx,
        egui::RawInput {
            screen_rect: Some(vp),
            time: Some(1.04),
            ..Default::default()
        },
        |ui| panel.ui(ui),
    );
    assert!(panel.is_prediction_debounce_pending());
    assert_eq!(panel.prediction_revision, rev0);

    // Frame at t = 1.12 s (>= 0.08 s): debounce expires cleanly and fires live nmr_predict
    let _ = run_ui_clean(
        &ctx,
        egui::RawInput {
            screen_rect: Some(vp),
            time: Some(1.12),
            ..Default::default()
        },
        |ui| panel.ui(ui),
    );
    assert!(!panel.is_prediction_debounce_pending());
    assert!(panel.prediction_revision > rev0);
    assert_eq!(panel.prediction_solvent_opt(), Some("DMSO-d6"));
}

#[test]
fn test_t30_3_3zone_workbench_overlays_bidirectional_links_and_qm_refine_signed_j() {
    let (mut stack, true_sys) = synthetic_qm_3spin_trace(400.0, -13.5);
    let mut octet = ChemDrawPanel::new();
    octet.set_backend_adapter(Box::new(TestOctetAnalytBackend));
    let mut mol = parse_smiles("CCC=O").expect("propanal");
    clean_2d(&mut mol);
    octet.paste_structure_auto("CCC=O").expect("propanal");
    octet.show_unified_workbench = true;

    // Seed EvidenceGraph + 2D HSQC cross-peak + target proton expectation
    let mut graph = EvidenceGraph::new(None, None);
    graph.observations.push(SpectralObservation {
        id: "obs_ha".to_string(),
        experiment: ExperimentKind::H1,
        experiment_label: "1H 400 MHz".to_string(),
        anchor: SpectralAnchor::Region1D {
            lo_ppm: 3.45,
            hi_ppm: 3.72,
        },
        referencing: None,
        fit_summary: None,
        assigned_resonance_ids: vec!["res_ha".to_string()],
        notes: "ABX methylene proton".to_string(),
    });
    graph.observations.push(SpectralObservation {
        id: "obs_unassigned".to_string(),
        experiment: ExperimentKind::H1,
        experiment_label: "1H 400 MHz".to_string(),
        anchor: SpectralAnchor::Point1D {
            ppm: 4.18,
            lo_ppm: 4.10,
            hi_ppm: 4.26,
        },
        referencing: None,
        fit_summary: None,
        assigned_resonance_ids: Vec::new(),
        notes: "Unassigned partner".to_string(),
    });
    graph.resonances.push(ResonanceEntity {
        id: "res_ha".to_string(),
        label: "H2a/H2b".to_string(),
        nucleus: EvidenceNucleus::H1,
        shift_ppm: 3.60,
        sd_ppm: Some(0.02),
        observation_ids: vec!["obs_ha".to_string()],
    });
    graph.targets.push(MolecularTarget {
        id: "tgt_c2".to_string(),
        label: "C2-CH2".to_string(),
        atom_indices: vec![1],
        sdf_atom_numbers: vec![2],
        component_label: None,
    });
    graph.links.push(AssignmentLink {
        id: "lnk_1".to_string(),
        resonance_id: "res_ha".to_string(),
        target_id: "tgt_c2".to_string(),
        mode: AssignmentMode::Exact,
        confidence: 0.91,
        locked: false,
        rationale: "ABX fit".to_string(),
    });
    stack.set_evidence_graph(graph);

    stack.cross_peaks_2d = vec![CrossPeak2dLink {
        id: "hsqc_c2".to_string(),
        experiment: ExperimentKind::Hsqc,
        f2_ppm: 3.60,
        f1_ppm: 44.5,
        intensity: 2.0,
        atom_indices: vec![1],
        observation_id: Some("obs_ha".to_string()),
        target_id: Some("tgt_c2".to_string()),
        label: "C2H2".to_string(),
    }];

    // Install explicit signal record spanning the 3-spin ABX system and run exact QM Refine!
    stack.fitted_signals = vec![nmr_gui::stack1d_panel::FittedSignalRecord {
        signal_id: "sig_abx".to_string(),
        multiplet_idx: None,
        observation_id: Some("obs_ha".to_string()),
        target_id: Some("tgt_c2".to_string()),
        atom_indices: vec![1],
        atom_label: "C2-CH2".to_string(),
        center_ppm: 3.62,
        lo_ppm: 3.40,
        hi_ppm: 4.30,
        multiplicity: "ddd".to_string(),
        signed_couplings_hz: vec![-12.5, 7.0, 4.0],
        fwhm_hz: 1.8,
        rms_residual: 1.0,
        r_squared: 0.0,
        integral: 3.0,
        ..Default::default()
    }];
    stack.active_structure_molecule = Stack1dState::current_octet_active_molecule(&octet);
    stack.fit_structure_smiles = Stack1dState::current_octet_canonical_smiles(&octet);
    stack.fit_structure_sig = Stack1dState::current_octet_structure_sig(&octet);

    let fit_res = stack
        .fit_qm_spin_system_in_window(
            0,
            QmSpinSystem {
                spins: vec![
                    QmSpin::new("Ha", 3.615),
                    QmSpin::new("Hb", 3.555),
                    QmSpin::new("Hx", 4.175),
                ],
                couplings: vec![
                    QmCoupling::new(0, 1, -13.0),
                    QmCoupling::new(0, 2, 7.0),
                    QmCoupling::new(1, 2, 4.0),
                ],
                field_mhz: true_sys.field_mhz,
            },
            QmLineshapeConfig {
                fwhm_hz: 1.6,
                gaussian_fraction: 0.1,
                scale: 120.0,
                baseline_offset: 0.0,
                baseline_slope: 0.0,
            },
            QmFitConfig {
                try_sign_flips: true,
                fit_gaussian_fraction: true,
                ..QmFitConfig::default()
            },
        )
        .expect("QM fit must converge");
    assert!(fit_res.r_squared > 0.99);
    assert!(stack.fitted_signals[0].qm_refined);
    assert!(
        stack.fitted_signals[0].signed_couplings_hz[0] < -10.0,
        "QM fit must preserve negative geminal 2J coupling, got {:?}",
        stack.fitted_signals[0].signed_couplings_hz
    );
    assert!(!stack.fitted_signals[0].residual_sparkline.is_empty());
    assert!(!stack.fitted_trace_intensities.is_empty());
    assert_eq!(
        stack.residual_trace_intensities.len(),
        stack.fitted_trace_intensities.len()
    );

    // Bidirectional cross-highlights: 2D cross-peak -> atom -> 1D signal
    stack.highlight_from_cross_peak(0, &mut octet);
    assert_eq!(octet.hovered_atom_idx, Some(1));
    assert_eq!(stack.selected_signal_idx, Some(0));

    // Diagnostics: RMS residual, unassigned observation count, H-count discrepancy
    let (rms, _meas_h, h_disc, unass) = stack.provisional_fit_diagnostics();
    assert!(rms.is_some());
    assert_eq!(unass, 1);
    let _ = h_disc;

    // 1-click zoom-to-signal narrows viewport window
    stack.fit_full_ppm_bounds();
    let full_span = (stack.view_ppm_max - stack.view_ppm_min).abs();
    stack.zoom_to_signal(0);
    let zoomed_span = (stack.view_ppm_max - stack.view_ppm_min).abs();
    assert!(zoomed_span < full_span);

    // Render all 6 Zone 3 tabs inside the 3-zone workbench at 1280x800 and 1440x900
    for (w, h) in [(1280.0_f32, 800.0_f32), (1440.0, 900.0)] {
        let vp = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(w, h));
        for &tab in &InspectorTab1d::SMALL_MOL_TABS {
            let ctx = egui::Context::default();
            stack.selected_inspector_tab = tab;
            let out = run_ui_clean(
                &ctx,
                egui::RawInput {
                    screen_rect: Some(vp),
                    time: Some(2.0),
                    ..Default::default()
                },
                |ui| {
                    render_small_molecule_3zone_workbench(ui, &mut stack, &mut octet);
                },
            );
            let audit = audit_text_layout(&out.shapes, vp);
            assert!(
                audit.min_font_px >= 11.0,
                "3-zone tab {:?} @ {w}x{h} below 11px floor: {}",
                tab,
                audit.min_font_px
            );
            assert!(
                audit.clipped.is_empty(),
                "3-zone tab {:?} @ {w}x{h} clipped text: {:?}",
                tab,
                audit.clipped
            );
            assert!(
                audit.overlapping.is_empty(),
                "3-zone tab {:?} @ {w}x{h} overlapping text: {:?}",
                tab,
                audit.overlapping
            );
        }
    }

    // Toggle Zone 1 overlays cleanly
    stack.show_measured_trace = false;
    stack.show_fitted_trace = true;
    stack.show_residual_trace = true;

    // T30.6 Region Lasso: 1D window and 2D box selection + Copy Selection Context
    let sel_1d = stack.select_region_window(3.45, 3.72).clone();
    assert_eq!(sel_1d.experiment, ExperimentKind::H1);
    assert!(sel_1d.point_count > 10);
    assert!(sel_1d.rms_residual.is_some());
    assert!(sel_1d.max_abs_residual.is_some());
    assert!(!sel_1d.fitted_multiplets.is_empty());
    assert!(sel_1d
        .linked_observation_ids
        .contains(&"obs_ha".to_string()));
    assert!(sel_1d.linked_resonance_ids.contains(&"res_ha".to_string()));
    assert!(sel_1d.linked_target_ids.contains(&"tgt_c2".to_string()));
    assert!(sel_1d.summary_markdown.is_some());

    let md = stack
        .copy_selection_context_markdown()
        .expect("copy selection markdown");
    assert!(md.contains("3.4500..3.7200 ppm"));
    assert_eq!(
        stack.last_copied_selection_context.as_deref(),
        Some(md.as_str())
    );

    let sel_2d = stack
        .select_region_window_2d(3.45, 3.75, 40.0, 50.0, Some(ExperimentKind::Hsqc))
        .clone();
    assert_eq!(sel_2d.experiment, ExperimentKind::Hsqc);
    assert_eq!(sel_2d.f1_lo_ppm, Some(40.0));
    assert_eq!(sel_2d.f1_hi_ppm, Some(50.0));
    assert!(!sel_2d.nearby_peaks.is_empty());

    // Rail Lasso tool activation works via select_tool_mode and 'l' single key
    assert!(stack.apply_single_key_tool('l'));
    assert_eq!(stack.tool_mode, ToolMode1d::RegionLasso);
}

#[test]
fn test_t30_2_bond_drag_toggle_and_t30_6_interactive_canvas_lasso_drag() {
    let mut panel = ChemDrawPanel::new();
    panel.set_scene(RenderScene::new());
    let ctx = egui::Context::default();
    let vp = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1280.0, 800.0));
    let _ = run_ui_clean(
        &ctx,
        egui::RawInput {
            screen_rect: Some(vp),
            time: Some(1.0),
            ..Default::default()
        },
        |ui| panel.ui(ui),
    );
    let c = panel.last_canvas_rect.expect("canvas rect").center();
    let p_a = egui::pos2(c.x - 20.0, c.y);
    let p_b = egui::pos2(c.x + 18.0, c.y);

    let drag_between = |panel: &mut ChemDrawPanel, t_base: f64| {
        for (dt, evs) in [
            (
                0.0,
                vec![
                    egui::Event::PointerMoved(p_a),
                    egui::Event::PointerButton {
                        pos: p_a,
                        button: egui::PointerButton::Primary,
                        pressed: true,
                        modifiers: egui::Modifiers::default(),
                    },
                ],
            ),
            (0.02, vec![egui::Event::PointerMoved(p_b)]),
            (
                0.04,
                vec![egui::Event::PointerButton {
                    pos: p_b,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::default(),
                }],
            ),
        ] {
            let _ = run_ui_clean(
                &ctx,
                egui::RawInput {
                    screen_rect: Some(vp),
                    time: Some(t_base + dt),
                    events: evs,
                    ..Default::default()
                },
                |ui| panel.ui(ui),
            );
        }
    };

    // Drag 1 creates a Single bond between two atoms; subsequent drags cycle Double -> Triple -> Single
    drag_between(&mut panel, 2.0);
    assert_eq!(panel.scene.bonds.len(), 1);
    assert_eq!(panel.scene.bonds[0].order, BondOrder::Single);

    drag_between(&mut panel, 3.0);
    assert_eq!(panel.scene.bonds[0].order, BondOrder::Double);

    drag_between(&mut panel, 4.0);
    assert_eq!(panel.scene.bonds[0].order, BondOrder::Triple);

    drag_between(&mut panel, 5.0);
    assert_eq!(panel.scene.bonds[0].order, BondOrder::Single);

    // Interactive 1D RegionLasso mouse drag in 3-zone workbench creates UiRegionSelection
    let (mut stack, _) = synthetic_qm_3spin_trace(400.0, -12.0);
    let mut octet = ChemDrawPanel::new();
    octet.show_unified_workbench = true;
    stack.select_tool_mode(ToolMode1d::RegionLasso);
    let wb_ctx = egui::Context::default();
    let _ = run_ui_clean(
        &wb_ctx,
        egui::RawInput {
            screen_rect: Some(vp),
            time: Some(1.0),
            ..Default::default()
        },
        |ui| render_small_molecule_3zone_workbench(ui, &mut stack, &mut octet),
    );
    let plot_r = stack.last_plot_rect.expect("1D plot rect");
    let x0 = egui::pos2(plot_r.center().x - 50.0, plot_r.center().y);
    let x1 = egui::pos2(plot_r.center().x + 50.0, plot_r.center().y);
    for (dt, evs) in [
        (
            0.0,
            vec![
                egui::Event::PointerMoved(x0),
                egui::Event::PointerButton {
                    pos: x0,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::default(),
                },
            ],
        ),
        (0.02, vec![egui::Event::PointerMoved(x1)]),
        (
            0.04,
            vec![egui::Event::PointerButton {
                pos: x1,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::default(),
            }],
        ),
    ] {
        let _ = run_ui_clean(
            &wb_ctx,
            egui::RawInput {
                screen_rect: Some(vp),
                time: Some(2.0 + dt),
                events: evs,
                ..Default::default()
            },
            |ui| render_small_molecule_3zone_workbench(ui, &mut stack, &mut octet),
        );
    }
    let dragged_sel = stack
        .active_region_selection()
        .expect("mouse drag in RegionLasso must populate UiRegionSelection");
    assert!(dragged_sel.point_count > 0);
    assert!(dragged_sel.hi_ppm > dragged_sel.lo_ppm);

    // 1-click Refine (QM) on fitted signal converges cleanly
    if !stack.fitted_signals.is_empty() {
        let qm_res = stack
            .refine_signal_with_qm(0)
            .expect("1-click refine_signal_with_qm");
        assert!(qm_res.r_squared > 0.5);
        assert!(stack.fitted_signals[0].qm_refined);
    }
}

#[test]
fn test_t30_6_and_t30_7_mcp_lasso_evidence_roundtrip_and_gui_dossier_html_pdf() {
    let (mut stack, true_sys) = synthetic_qm_3spin_trace(400.0, -13.5);
    let mut octet = ChemDrawPanel::new();
    octet.set_backend_adapter(Box::new(TestOctetAnalytBackend));
    octet
        .paste_structure_auto("CC(CCl)C(=O)O")
        .expect("3-chloro-2-methylpropanoic acid SMILES");
    octet.show_unified_workbench = true;

    let ctx = egui::Context::default();
    let vp = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1440.0, 900.0));
    let _ = run_ui_clean(
        &ctx,
        egui::RawInput {
            screen_rect: Some(vp),
            time: Some(1.0),
            ..Default::default()
        },
        |ui| render_small_molecule_3zone_workbench(ui, &mut stack, &mut octet),
    );

    let mut graph = EvidenceGraph::new(
        Some("3-chloro-2-methylpropanoic acid".to_string()),
        Some("CC(CCl)C(=O)O".to_string()),
    );
    graph.resonances.push(ResonanceEntity {
        id: "res_ha".to_string(),
        label: "H3a".to_string(),
        nucleus: EvidenceNucleus::H1,
        shift_ppm: 3.62,
        sd_ppm: Some(0.02),
        observation_ids: Vec::new(),
    });
    graph.resonances.push(ResonanceEntity {
        id: "res_hb".to_string(),
        label: "H3b".to_string(),
        nucleus: EvidenceNucleus::H1,
        shift_ppm: 3.55,
        sd_ppm: Some(0.02),
        observation_ids: Vec::new(),
    });
    graph.targets.push(MolecularTarget {
        id: "tgt_pro_r".to_string(),
        label: "C3-H(pro-R)".to_string(),
        atom_indices: vec![2],
        sdf_atom_numbers: vec![3],
        component_label: None,
    });
    graph.targets.push(MolecularTarget {
        id: "tgt_pro_s".to_string(),
        label: "C3-H(pro-S)".to_string(),
        atom_indices: vec![2],
        sdf_atom_numbers: vec![3],
        component_label: None,
    });
    stack.set_evidence_graph(graph);

    stack.fitted_signals = vec![nmr_gui::stack1d_panel::FittedSignalRecord {
        signal_id: "sig_abx".to_string(),
        multiplet_idx: None,
        observation_id: None,
        target_id: None,
        atom_indices: vec![2],
        atom_label: "C3-CH2".to_string(),
        center_ppm: 3.62,
        lo_ppm: 3.40,
        hi_ppm: 4.30,
        multiplicity: "ABX".to_string(),
        signed_couplings_hz: vec![-12.5, 7.0, 4.0],
        fwhm_hz: 1.6,
        rms_residual: 0.0,
        r_squared: 0.0,
        integral: 3.0,
        ..Default::default()
    }];
    stack.active_structure_molecule = Stack1dState::current_octet_active_molecule(&octet);
    stack.fit_structure_smiles = Stack1dState::current_octet_canonical_smiles(&octet);
    stack.fit_structure_sig = Stack1dState::current_octet_structure_sig(&octet);
    let fit_res = stack
        .fit_qm_spin_system_in_window(
            0,
            QmSpinSystem {
                spins: vec![
                    QmSpin::new("Ha", 3.615),
                    QmSpin::new("Hb", 3.555),
                    QmSpin::new("Hx", 4.175),
                ],
                couplings: vec![
                    QmCoupling::new(0, 1, -13.0),
                    QmCoupling::new(0, 2, 7.2),
                    QmCoupling::new(1, 2, 3.8),
                ],
                field_mhz: true_sys.field_mhz,
            },
            QmLineshapeConfig {
                fwhm_hz: 1.6,
                gaussian_fraction: 0.1,
                scale: 120.0,
                baseline_offset: 0.0,
                baseline_slope: 0.0,
            },
            QmFitConfig {
                try_sign_flips: true,
                fit_gaussian_fraction: true,
                ..QmFitConfig::default()
            },
        )
        .expect("QM fit converges");
    assert!(fit_res.r_squared > 0.99);
    assert!(stack.fitted_signals[0].signed_couplings_hz[0] < -10.0);

    // 1. Stack1dState -> UiRegionSelection -> McpBridgeController::sync_region_lasso_json
    stack.select_region_window(3.40, 4.30);
    let sel_json = stack
        .active_region_selection()
        .map(UiRegionSelection::to_json_value)
        .expect("active UiRegionSelection");
    let ctrl = McpBridgeController::default();
    ctrl.sync_region_lasso_json(Some(&sel_json), stack.active_evidence_graph().cloned())
        .expect("sync_region_lasso_json succeeds");

    // 2. get_active_selection works in ReadOnly, mutating tools refuse in ReadOnly
    let get_resp = ctrl
        .handle_jsonrpc_bytes(
            br#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"get_active_selection","arguments":{}}}"#,
        )
        .expect("get_active_selection response");
    assert_eq!(get_resp["result"]["isError"], false);
    assert_eq!(
        get_resp["result"]["structuredContent"]["has_selection"],
        true
    );
    let prompt = get_resp["result"]["structuredContent"]["prompt_markdown"]
        .as_str()
        .expect("prompt_markdown string");
    assert!(
        prompt.contains("-13."),
        "selection prompt must preserve negative 2J coupling: {prompt}"
    );

    let ro_denied = ctrl
        .handle_jsonrpc_bytes(
            br#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"annotate_evidence_region","arguments":{"observation_id":"obs_denied","notes":"blocked"}}}"#,
        )
        .expect("ReadOnly refusal");
    assert_eq!(ro_denied["result"]["isError"], true);
    assert!(ctrl.take_pending_evidence_graph().is_none());

    // 3. ReadWrite: annotate_evidence_region + propose_assignment_alternatives -> take_pending_evidence_graph
    ctrl.set_permission(McpBridgePermission::ReadWrite);
    let rw_ann = ctrl
        .handle_jsonrpc_bytes(
            br#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"annotate_evidence_region","arguments":{"observation_id":"obs_abx_region","notes":"Strongly coupled ABX CH2","resonance_ids":["res_ha","res_hb"]}}}"#,
        )
        .expect("annotate_evidence_region response");
    assert_eq!(rw_ann["result"]["isError"], false);

    let rw_alt = ctrl
        .handle_jsonrpc_bytes(
            &serde_json::to_vec(&serde_json::json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "propose_assignment_alternatives",
                    "arguments": {
                        "id": "alt_abx_diastereotopic",
                        "label": "Diastereotopic C3-CH2 swap set",
                        "candidates": [
                            {
                                "candidate_id": "cand_1",
                                "pairings": [
                                    {"resonance_id": "res_ha", "target_id": "tgt_pro_r"},
                                    {"resonance_id": "res_hb", "target_id": "tgt_pro_s"}
                                ],
                                "posterior_prob": 0.55
                            },
                            {
                                "candidate_id": "cand_2",
                                "pairings": [
                                    {"resonance_id": "res_ha", "target_id": "tgt_pro_s"},
                                    {"resonance_id": "res_hb", "target_id": "tgt_pro_r"}
                                ],
                                "posterior_prob": 0.45
                            }
                        ]
                    }
                }
            }))
            .unwrap(),
        )
        .expect("propose_assignment_alternatives response");
    assert_eq!(rw_alt["result"]["isError"], false);

    let updated_graph = ctrl
        .take_pending_evidence_graph()
        .expect("take_pending_evidence_graph must yield updated EvidenceGraph");
    assert!(ctrl.take_pending_evidence_graph().is_none());
    assert_eq!(updated_graph.observations.len(), 1);
    assert_eq!(updated_graph.observations[0].id, "obs_abx_region");
    assert_eq!(updated_graph.alternative_sets.len(), 1);

    stack.set_evidence_graph(updated_graph);
    stack.fitted_signals[0].observation_id = Some("obs_abx_region".to_string());

    // Render 3-zone workbench frame & verify updated EvidenceGraph and QM-refined signal stay intact
    let out = run_ui_clean(
        &ctx,
        egui::RawInput {
            screen_rect: Some(vp),
            time: Some(3.0),
            ..Default::default()
        },
        |ui| render_small_molecule_3zone_workbench(ui, &mut stack, &mut octet),
    );
    let audit = audit_text_layout(&out.shapes, vp);
    assert!(audit.clipped.is_empty(), "clipped: {:?}", audit.clipped);
    assert!(
        audit.overlapping.is_empty(),
        "overlapping: {:?}",
        audit.overlapping
    );
    assert!(
        audit.texts.iter().any(|t| t.text == "Export"),
        "3-zone toolbar must render compact Export menu button"
    );
    assert_eq!(
        stack
            .active_evidence_graph()
            .map(|g| g.alternative_sets.len()),
        Some(1)
    );

    // 4. GUI dossier builder produces valid zero-CDN <!DOCTYPE html> and %PDF-1.4 bytes
    let dossier_input =
        stack.build_assignment_dossier_input(&octet, Some("Live ABX Small-Molecule Dossier"));
    assert!(
        dossier_input.validate().is_ok(),
        "validation errors: {:?}",
        dossier_input.validate().err()
    );
    assert!(dossier_input.molecule.is_some());
    assert!(dossier_input.structure_scene.is_some());
    assert!(!dossier_input.spectra_1d.is_empty());
    assert!(!dossier_input.multiplets.is_empty());
    assert_eq!(dossier_input.evidence.alternative_sets.len(), 1);

    let html = stack
        .export_assignment_dossier_html(&octet, Some("Live ABX Small-Molecule Dossier"))
        .expect("render assignment dossier HTML");
    assert!(html.starts_with("<!DOCTYPE html>"));
    assert!(html.contains("</html>"));
    let lower_html = html.to_ascii_lowercase();
    for forbidden in [
        "https://",
        "<script src",
        "<link ",
        "@import",
        "cdn.",
        "unpkg.com",
        "jsdelivr",
        "cdnjs",
        "fonts.googleapis",
        "fetch(",
    ] {
        assert!(
            !lower_html.contains(forbidden),
            "dossier HTML must be zero-CDN (found `{forbidden}`)"
        );
    }
    for (idx, _) in lower_html.match_indices("http://") {
        assert!(
            lower_html[idx..].starts_with("http://www.w3.org/2000/svg"),
            "unexpected external http:// URL in dossier HTML"
        );
    }
    assert!(html.contains("Live ABX Small-Molecule Dossier"));
    assert!(html.contains("SWAP SET"));
    assert!(html.contains("-13."));
    assert_eq!(
        stack.last_exported_dossier_html.as_deref(),
        Some(html.as_str())
    );

    let pdf = stack
        .export_assignment_dossier_pdf(&octet, Some("Live ABX Small-Molecule Dossier"))
        .expect("render assignment dossier PDF");
    assert!(pdf.starts_with(b"%PDF-1.4\n"));
    assert!(pdf.ends_with(b"%%EOF\n"));
    let pdf_text = String::from_utf8_lossy(&pdf);
    assert!(pdf_text.contains("startxref\n"));
    assert!(pdf_text.contains("xref\n"));
    assert_eq!(stack.last_exported_dossier_pdf_bytes, pdf.len());
}

#[test]
fn test_b5_gui_refine_t_q_td_active_spin_counts_and_demo_r2() {
    let mut octet = ChemDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
    octet.set_backend_adapter(Box::new(TestOctetAnalytBackend));
    let (tr, rois) = build_showcase_small_molecule_1h_trace();
    let mut stack = Stack1dState::with_traces(vec![tr]);
    stack.ref_trace_idx = 0;
    stack.roi_regions = rois;
    stack.target_total_protons = 12.0;
    stack.fit_full_ppm_bounds();
    stack.refresh_active_trace_peaks_and_multiplets();
    stack.analyze_active_trace_multiplets();
    stack.sync_from_octet_workbench(&octet, &[]);

    assert_eq!(
        octet.cached_props.formula_hill, "C11H12O4",
        "U6 demo structure must be Ethyl 2-acetoxybenzoate (C11H12O4)"
    );
    assert_eq!(stack.expected_formula_protons, Some(12));
    assert!(
        stack.structure_h_topology.is_some(),
        "structure H-H topology must be populated when Ethyl 2-acetoxybenzoate is active"
    );

    let mut seen_t = false;
    let mut seen_q = false;
    let mut seen_h4_ddd = false;
    let mut seen_h5_ddd = false;
    let mut seen_h6_dd = false;
    let mut seen_h3_dd = false;

    for idx in 0..stack.fitted_signals.len() {
        let pre_mult = stack.fitted_signals[idx].multiplicity.clone();
        let center = stack.fitted_signals[idx].center_ppm;
        let res = stack.refine_signal_with_qm(idx).unwrap_or_else(|e| {
            panic!("refine signal {idx} ({pre_mult} @ {center:.2}) failed: {e}")
        });

        // Zero passive placeholders allowed for homonuclear 1H refinement (B5 d)
        assert!(
            res.fitted_system.spins.iter().all(|s| s.active),
            "homonuclear 1H refinement must use active spins only, got {:?}",
            res.fitted_system.spins
        );
        // Zero partner-to-partner fabricated 1.5 Hz couplings (B5 d)
        let n_target = res
            .fitted_system
            .spins
            .iter()
            .filter(|s| s.active && !s.fixed_shift)
            .count()
            .max(1);
        assert!(
            res.fitted_system
                .couplings
                .iter()
                .filter(|c| !c.fixed)
                .all(|c| c.spin_i < n_target && c.spin_j >= n_target),
            "no bogus partner-partner or target-target fitted couplings allowed: {:?}",
            res.fitted_system.couplings
        );
        assert!(
            res.fitted_system
                .couplings
                .iter()
                .filter(|c| c.fixed)
                .all(|c| c.spin_i >= n_target && c.spin_j >= n_target && c.spin_i != c.spin_j),
            "fixed background couplings must only connect distinct partner spins: {:?}",
            res.fitted_system.couplings
        );

        let grouped = res.grouped_couplings();
        let unfixed_group_count = {
            let mut gids = std::collections::BTreeSet::new();
            let mut singles = 0usize;
            for c in res.fitted_system.couplings.iter().filter(|c| !c.fixed) {
                if let Some(g) = c.coupling_group {
                    gids.insert(g);
                } else {
                    singles += 1;
                }
            }
            gids.len() + singles
        };
        assert_eq!(
            grouped.len(),
            unfixed_group_count,
            "fixed background couplings must be excluded from grouped_couplings()"
        );
        let fitted_mult = stack.fitted_signals[idx].multiplicity.clone();
        let is_non_singlet = (center - 2.35).abs() > 0.10;
        if (center - 1.37).abs() < 0.08 {
            seen_t = true;
            assert_eq!(fitted_mult, "t");
            assert_eq!(
                res.fitted_system.spins.len(),
                5,
                "F15: triplet (CH3 coupled to CH2) must have 3 target + 2 partner = 5 active spins"
            );
            assert_eq!(grouped.len(), 1, "triplet must report 1 grouped coupling");
            assert_eq!(grouped[0].n_equivalent, 2);
        } else if (center - 4.34).abs() < 0.08 {
            seen_q = true;
            assert_eq!(fitted_mult, "q");
            assert_eq!(
                res.fitted_system.spins.len(),
                5,
                "F15: quartet (OCH2 coupled to CH3) must have 2 target + 3 partner = 5 active spins"
            );
            assert_eq!(grouped.len(), 1, "quartet must report 1 grouped coupling");
            assert_eq!(grouped[0].n_equivalent, 3);
        } else if (center - 7.54).abs() < 0.08 {
            seen_h4_ddd = true;
            assert_eq!(fitted_mult, "ddd", "H-4 (7.54) must fit as 3-coupling ddd");
            assert_eq!(
                res.fitted_system.spins.len(),
                4,
                "H-4 aromatic proton must have 1 + 3 = 4 active spins"
            );
            assert_eq!(
                grouped.len(),
                3,
                "B6: H-4 non-equivalent vicinal partners must fit ungrouped as 3 couplings (ddd)"
            );
            // F12: matching detected_multiplets entry updated with fitted ddd tree levels
            let dm = stack
                .detected_multiplets
                .iter()
                .find(|m| (m.center_ppm - center).abs() <= 0.12)
                .expect("matching H-4 multiplet entry");
            assert_eq!(dm.label, "ddd");
            assert_eq!(dm.couplings.len(), 3);
            assert_eq!(dm.tree_levels.len(), 4);
        } else if (center - 7.10).abs() < 0.08 {
            seen_h5_ddd = true;
            assert_eq!(
                res.fitted_system.spins.len(),
                4,
                "H-5 aromatic proton must have 4 active spins"
            );
            assert!(
                grouped.len() >= 2,
                "H-5 must retain ortho/meta couplings: {:?}",
                grouped
            );
        } else if (center - 7.98).abs() < 0.08 {
            seen_h6_dd = true;
            assert_eq!(res.fitted_system.spins.len(), 3);
            assert_eq!(grouped.len(), 2);
        } else if (center - 6.94).abs() < 0.08 {
            seen_h3_dd = true;
            assert_eq!(res.fitted_system.spins.len(), 3);
            assert_eq!(grouped.len(), 2);
        }

        // B6: every non-singlet in shipped QM demo must achieve R^2 >= 0.995
        if is_non_singlet {
            assert!(
                res.r_squared >= 0.995,
                "signal {idx} ({pre_mult} -> {fitted_mult} @ {center:.3} ppm) expected R^2 >= 0.995, got {:.4} (iters={}, conv={}, fwhm={:.3}, eta={:.3}, spins={:?}, couplings={:?})",
                res.r_squared,
                res.iterations,
                res.converged,
                res.lineshape.fwhm_hz,
                res.lineshape.gaussian_fraction,
                res.fitted_system.spins,
                res.fitted_system.couplings
            );
        }
    }
    assert!(
        seen_t && seen_q && seen_h4_ddd && seen_h5_ddd && seen_h6_dd && seen_h3_dd,
        "expected all 6 non-singlet signals in Ethyl 2-acetoxybenzoate QM demo: t={seen_t}, q={seen_q}, h4={seen_h4_ddd}, h5={seen_h5_ddd}, h6={seen_h6_dd}, h3={seen_h3_dd}"
    );

    // F2 + U4: Fitted & Residual overlays automatically enabled after Refine
    assert!(stack.show_fitted_trace);
    assert!(stack.show_residual_trace);

    // F8 + F9 + F11: Inspect rendered Signal Detail / Signals text + partitioned dossier residuals
    let ctx = egui::Context::default();
    let vp = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1600.0, 757.0));
    if let Some(h4_i) = stack
        .fitted_signals
        .iter()
        .position(|s| (s.center_ppm - 7.54).abs() < 0.08)
    {
        stack.selected_signal_idx = Some(h4_i);
    }
    let out = run_ui_clean(
        &ctx,
        egui::RawInput {
            screen_rect: Some(vp),
            time: Some(1.0),
            ..Default::default()
        },
        |ui| render_small_molecule_3zone_workbench(ui, &mut stack, &mut octet),
    );
    let audit = audit_text_layout(&out.shapes, vp);
    let joined_text = audit
        .texts
        .iter()
        .map(|t| t.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    assert!(
        joined_text.contains("[rel]") && joined_text.contains("Δχ²="),
        "H-4 cyclic aromatic spin system with fixed partner-partner J must identify relative coupling signs `[rel]`: {joined_text}"
    );
    assert!(
        !joined_text.contains("± 0.00 ")
            && !joined_text.contains("± 0.00 Hz")
            && !joined_text.contains("± 0.00 ppm"),
        "F9: SE readout must use significant-figure formatting, never rounded `± 0.00`: {joined_text}"
    );
    assert!(
        joined_text.contains("Hz (SE < 0.01)")
            && joined_text.contains("ppm (SE < 0.0005)")
            && !joined_text.contains("± <"),
        "N6: sub-0.01 Hz / sub-0.0005 ppm statistical SEs must display cleanly as `(SE < ...)`: {joined_text}"
    );
    assert!(
        !joined_text.contains("Reciprocity:"),
        "B8: all reciprocal aromatic couplings must agree with zero reciprocity warnings: {joined_text}"
    );

    // F8: bipartite A3B2 H-11 (1.370 ppm) has no coupling loops, so sign stays Undetermined (`|J| only`)
    let h11_i = stack
        .fitted_signals
        .iter()
        .position(|s| (s.center_ppm - 1.37).abs() < 0.08)
        .expect("H-11 CH3 triplet signal at 1.370 ppm");
    stack.selected_signal_idx = Some(h11_i);
    let out_h11 = run_ui_clean(
        &ctx,
        egui::RawInput {
            screen_rect: Some(vp),
            time: Some(2.0),
            ..Default::default()
        },
        |ui| render_small_molecule_3zone_workbench(ui, &mut stack, &mut octet),
    );
    let audit_h11 = audit_text_layout(&out_h11.shapes, vp);
    let joined_h11 = audit_h11
        .texts
        .iter()
        .map(|t| t.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    assert!(
        joined_h11.contains("|J| =") && joined_h11.contains("|J| only"),
        "F8: undetermined-sign signal H-11 must label unsigned |J| = and `|J| only`: {joined_h11}"
    );
    assert!(
        audit_h11
            .texts
            .iter()
            .any(|t| t.text.contains("[|J| only]") && t.text.contains("Δχ²=")),
        "N12: `[|J| only]` and `Δχ²=` must render in one non-wrapping label at 1600x757: {:?}",
        audit_h11.texts
    );
    assert!(
        audit_h11.clipped.is_empty(),
        "N12: Signal Detail at 1600x757 must not clip: {:?}",
        audit_h11.clipped
    );
    assert!(
        !joined_h11.contains("|J| = +") && !joined_h11.contains("|J| = -"),
        "F8: undetermined-sign signal H-11 must never show +/- sign: {joined_h11}"
    );

    // Dossier must never contain (passive) placeholders or double-escaped &amp;mdash;
    let dossier_in =
        stack.build_assignment_dossier_input(&octet, Some("Ethyl 2-acetoxybenzoate R3"));
    for r in &dossier_in.unassigned_residuals {
        let r_mid = 0.5 * (r.lo_ppm + r.hi_ppm);
        let inside_fitted = stack
            .fitted_signals
            .iter()
            .filter(|s| s.qm_refined)
            .any(|s| r_mid >= s.lo_ppm - 0.035 && r_mid <= s.hi_ppm + 0.035);
        assert!(
            !inside_fitted,
            "F11: fit residual [{:.3}..{:.3}] ppm must not appear in unassigned_residuals",
            r.lo_ppm, r.hi_ppm
        );
    }
    let html = stack
        .export_assignment_dossier_html(&octet, Some("Ethyl 2-acetoxybenzoate R3"))
        .expect("export dossier HTML");
    assert!(
        !html.contains("(passive)"),
        "B5 forbids placeholder passive spins in dossier"
    );
    assert!(
        !html.contains("&amp;mdash;"),
        "F4 forbids double-escaped mdash"
    );
}

#[test]
fn test_b5_no_structure_first_order_fallback_in_card_dossier_and_mcp() {
    let mut octet = ChemDrawPanel::new();
    // Clear 2D structure completely (no active structure)
    octet.set_scene(RenderScene::new());

    let tr = build_clean_1h_showcase_trace();
    let mut stack = Stack1dState::with_traces(vec![tr]);
    stack.ref_trace_idx = 0;
    stack.fit_full_ppm_bounds();
    stack.refresh_active_trace_peaks_and_multiplets();
    stack.analyze_active_trace_multiplets();
    stack.sync_from_octet_workbench(&octet, &[]);

    assert!(
        stack.structure_h_topology.is_none(),
        "empty scene must have no structure topology"
    );

    let q_idx = stack
        .fitted_signals
        .iter()
        .position(|s| (s.center_ppm - 4.36).abs() < 0.08)
        .expect("quartet signal at 4.36 ppm");
    let res = stack.refine_signal_with_qm(q_idx).expect("first-order fit");
    assert_eq!(
        res.fit_model,
        nmr_core::qm_multiplet::MultipletFitModel::FirstOrder,
        "structure-free refine must report FirstOrder"
    );
    assert!(
        res.r_squared >= 0.995,
        "first-order quartet R^2 = {}",
        res.r_squared
    );

    // 1. Signal card displays "First-order" & never "[QM Refined]"
    stack.selected_signal_idx = Some(q_idx);
    let ctx = egui::Context::default();
    let raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1440.0, 900.0),
        )),
        ..Default::default()
    };
    let mut card_texts = Vec::new();
    for _ in 0..2 {
        let mut out = ctx.run_ui(raw.clone(), |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                render_small_molecule_3zone_workbench(ui, &mut stack, &mut octet);
            });
        });
        out.textures_delta.clear();
        card_texts = audit_text_layout(&out.shapes, raw.screen_rect.unwrap())
            .texts
            .into_iter()
            .map(|t| t.text)
            .collect();
    }
    let joined = card_texts.join("\n");
    assert!(
        joined.contains("First-order"),
        "Signal card must label structure-free fit as First-order: {joined}"
    );
    assert!(
        !joined.contains("[QM Refined]"),
        "Structure-free fit must never show [QM Refined]"
    );

    // 2. Dossier HTML labels First-order
    let html = stack
        .export_assignment_dossier_html(&octet, Some("No-Structure First-order Dossier"))
        .expect("export dossier");
    assert!(
        html.contains("First-order"),
        "Dossier must label First-order"
    );

    // 3. MCP region selection summary labels First-order
    let sel = stack.select_region_window(4.25, 4.47);
    let md = sel.summary_markdown.as_deref().unwrap_or("");
    assert!(
        md.contains("First-order"),
        "MCP markdown must say First-order: {md}"
    );
}

#[test]
fn test_quick_sketch_smiles_paste_ethyl_benzoate_c9h10o2_and_u6_default_demo() {
    // 1. Quick Sketch SMILES paste test: CCOC(=O)c1ccccc1 -> C9H10O2 created, visible & active
    let mut panel = ChemDrawPanel::new();
    let fmt_res = panel.paste_structure_auto("CCOC(=O)c1ccccc1");
    assert!(fmt_res.is_ok(), "SMILES paste must succeed: {:?}", fmt_res);
    assert_eq!(
        panel.cached_props.formula_hill, "C9H10O2",
        "ethyl benzoate SMILES paste must create C9H10O2"
    );
    assert_eq!(panel.total_molecules, 1);
    assert_eq!(panel.active_molecule_index, 0);
    assert!(!panel.scene.atoms.is_empty());

    // Render frame to ensure molecule is visible in canvas viewport without clipping
    let ctx = egui::Context::default();
    let raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1280.0, 800.0),
        )),
        ..Default::default()
    };
    for _ in 0..2 {
        let mut out = ctx.run_ui(raw.clone(), |ui| {
            panel.ui(ui);
        });
        out.textures_delta.clear();
    }
    let crect = panel.last_canvas_rect.expect("canvas rect recorded");
    assert!(crect.width() > 300.0 && crect.height() > 200.0);

    // 2. U6 + U1 default SmallMoleculeView check
    assert_eq!(SmallMoleculeView::default(), SmallMoleculeView::Workbench);
    let demo_panel = ChemDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
    assert_eq!(demo_panel.cached_props.formula_hill, "C11H12O4");
}

#[test]
fn test_r3_b7_quick_sketch_enter_and_f7_cn_sprout_workbench_ui() {
    use egui_kittest::kittest::Queryable;

    // 1. B7 end-to-end Sketcher Quick Sketch UI interaction
    let mut sketch_panel = ChemDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
    sketch_panel.set_backend_adapter(Box::new(TestOctetAnalytBackend));
    let mut sketch_harness = egui_kittest::Harness::builder()
        .with_size(egui::vec2(1400.0, 820.0))
        .allow_missing_glyphs()
        .with_accessibility_check(false)
        .build_ui_state(
            |ui, panel: &mut ChemDrawPanel| {
                panel.ui(ui);
            },
            sketch_panel,
        );
    sketch_harness.get_by_label("Quick Sketch").click();
    sketch_harness.run();
    {
        let input = sketch_harness.get_by_label("Paste SMILES / MOL / SDF");
        input.click();
    }
    sketch_harness.run();
    assert!(
        sketch_harness
            .query_by_label("Paste SMILES / MOL / SDF")
            .is_some(),
        "B7: clicking SMILES/MOL/SDF field must keep Quick Sketch popup open"
    );
    {
        let input = sketch_harness.get_by_label("Paste SMILES / MOL / SDF");
        input.type_text("CCOC(=O)c1ccccc1");
    }
    sketch_harness.run();
    sketch_harness.key_press(egui::Key::Enter);
    sketch_harness.run();
    assert_eq!(
        sketch_harness.state().cached_props.formula_hill,
        "C9H10O2",
        "B7: Enter in Quick Sketch must replace scene with ethyl benzoate (C9H10O2)"
    );

    // 2. F7 end-to-end Zone 2 `+CN` sprout (valid empty-selection vs quaternary-carbon refusal)
    let mut octet = ChemDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
    octet.set_backend_adapter(Box::new(TestOctetAnalytBackend));
    let (tr, rois) = build_showcase_small_molecule_1h_trace();
    let mut stack = Stack1dState::with_traces(vec![tr]);
    stack.ref_trace_idx = 0;
    stack.roi_regions = rois;
    stack.target_total_protons = 12.0;
    stack.fit_full_ppm_bounds();
    stack.refresh_active_trace_peaks_and_multiplets();
    stack.analyze_active_trace_multiplets();
    stack.sync_from_octet_workbench(&octet, &[]);

    struct WbState {
        stack: Stack1dState,
        octet: ChemDrawPanel,
    }
    let mut wb_harness = egui_kittest::Harness::builder()
        .with_size(egui::vec2(1600.0, 757.0))
        .allow_missing_glyphs()
        .with_accessibility_check(false)
        .build_ui_state(
            |ui, st: &mut WbState| {
                render_small_molecule_3zone_workbench(ui, &mut st.stack, &mut st.octet);
            },
            WbState { stack, octet },
        );
    wb_harness.run();
    wb_harness.get_by_label("+CN").click();
    wb_harness.run();
    assert_eq!(
        wb_harness.state().octet.cached_props.formula_hill,
        "C12H11NO4",
        "F7: +CN with empty selection must attach cleanly onto H-bearing site"
    );

    // Find a quaternary atom (Carbon with >= 4 bond orders / 0 implicit H) and verify refusal
    let mut quat_idx: Option<usize> = None;
    {
        let sc = &wb_harness.state().octet.scene;
        for (idx, a) in sc.atoms.iter().enumerate() {
            if a.label == "C" {
                let order_sum: usize = sc
                    .bonds
                    .iter()
                    .filter(|b| b.a == idx || b.b == idx)
                    .map(|b| match b.order {
                        BondOrder::Single => 1,
                        BondOrder::Double => 2,
                        BondOrder::Triple => 3,
                        BondOrder::Quadruple => 4,
                        BondOrder::Aromatic | BondOrder::HydrogenBond => 1,
                    })
                    .sum();
                let arom_cnt = sc
                    .bonds
                    .iter()
                    .filter(|b| (b.a == idx || b.b == idx) && b.order == BondOrder::Aromatic)
                    .count();
                if order_sum >= 4 || arom_cnt >= 3 {
                    quat_idx = Some(idx);
                    break;
                }
            }
        }
    }
    let q_idx = quat_idx.expect("demo molecule must have a quaternary/zero-H carbon");
    let count_before = wb_harness.state().octet.scene.atoms.len();
    wb_harness.state_mut().octet.selected_atoms.clear();
    wb_harness.state_mut().octet.selected_atoms.insert(q_idx);
    wb_harness.run();
    wb_harness.get_by_label("+CN").click();
    wb_harness.run();
    assert_eq!(
        wb_harness.state().octet.scene.atoms.len(),
        count_before,
        "F7: +CN on selected quaternary carbon must refuse without creating 5-valent carbon"
    );
    assert!(
        !wb_harness.state().octet.status_msg.is_empty()
            && wb_harness.state().stack.export_toast.is_some(),
        "F7: quaternary refusal must surface visible status/toast"
    );
}

#[test]
fn test_r3_u4r_u10r_u14_workbench_layout_obstacles_and_step_strip() {
    use egui_kittest::kittest::Queryable;

    struct WbState {
        stack: Stack1dState,
        octet: ChemDrawPanel,
    }
    let mut octet = ChemDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
    octet.set_backend_adapter(Box::new(TestOctetAnalytBackend));
    let (tr, rois) = build_showcase_small_molecule_1h_trace();
    let mut stack = Stack1dState::with_traces(vec![tr]);
    stack.ref_trace_idx = 0;
    stack.roi_regions = rois;
    stack.target_total_protons = 12.0;
    stack.fit_full_ppm_bounds();
    stack.refresh_active_trace_peaks_and_multiplets();
    stack.analyze_active_trace_multiplets();
    stack.sync_from_octet_workbench(&octet, &[]);
    if let Some(h4_i) = stack
        .fitted_signals
        .iter()
        .position(|s| (s.center_ppm - 7.54).abs() < 0.08)
    {
        let _ = stack.refine_signal_with_qm(h4_i);
        stack.selected_signal_idx = Some(h4_i);
    }

    let mut harness = egui_kittest::Harness::builder()
        .with_size(egui::vec2(1600.0, 757.0))
        .allow_missing_glyphs()
        .with_accessibility_check(false)
        .build_ui_state(
            |ui, st: &mut WbState| {
                render_small_molecule_3zone_workbench(ui, &mut st.stack, &mut st.octet);
            },
            WbState { stack, octet },
        );
    harness.run();

    let zoom_base = harness.get_by_label("Zoom").rect();
    let refine_base = harness
        .query_by_label("Refine (QM)")
        .or_else(|| harness.query_by_label("Refine (First-order)"))
        .expect("Refine button in Signal Detail")
        .rect();
    assert!(
        zoom_base.bottom() <= 757.0 && refine_base.bottom() <= 757.0,
        "U4r/U9r: Signal Detail buttons must not clip at 1600x757: refine={refine_base:?}, zoom={zoom_base:?}"
    );
    let plot_top_base = harness
        .state()
        .stack
        .last_plot_rect
        .expect("plot rect")
        .top();

    // Active Lasso chip inline + U10r integral/lasso obstacle separation
    let _ = harness.state_mut().stack.select_region_window(4.10, 4.60);
    harness.run();
    harness.run();
    let plot_top_lasso = harness
        .state()
        .stack
        .last_plot_rect
        .expect("plot rect after lasso")
        .top();
    let zoom_lasso = harness.get_by_label("Zoom").rect();
    assert!(
        (plot_top_lasso - plot_top_base).abs() <= 1.0 && (zoom_lasso.top() - zoom_base.top()).abs() <= 1.0,
        "U4r: Lasso summary chip must stay inline with zero vertical layout shift: base={plot_top_base}, lasso={plot_top_lasso}, zoom_base={}, zoom_lasso={}",
        zoom_base.top(),
        zoom_lasso.top()
    );
    let st = &harness.state().stack;
    assert!(!st.last_integral_curve_rects.is_empty());
    assert!(st.last_lasso_caption_rect.is_some());
    for (i, a) in st.last_label_rects.iter().enumerate() {
        for (j, b) in st.last_label_rects.iter().enumerate().skip(i + 1) {
            assert!(
                !a.intersects(*b),
                "label {i} {a:?} collides with label {j} {b:?}"
            );
        }
        for (k, ir) in st.last_integral_curve_rects.iter().enumerate() {
            assert!(
                !a.intersects(*ir),
                "U10r: label {i} {a:?} collides with integral curve segment {k} {ir:?}"
            );
        }
        if let Some(lcr) = st.last_lasso_caption_rect {
            assert!(
                !a.intersects(lcr),
                "U10r: label {i} {a:?} collides with lasso caption {lcr:?}"
            );
        }
    }

    // Active floating Export Toast must also produce zero vertical layout shift
    harness.state_mut().stack.export_toast = Some((
        "Saved ferric_assignment_dossier.html (145.0 KB) at /tmp/ferric_assignment_dossier.html"
            .to_string(),
        false,
        1e9,
    ));
    harness.run();
    let plot_top_toast = harness
        .state()
        .stack
        .last_plot_rect
        .expect("plot rect with toast")
        .top();
    let zoom_toast = harness.get_by_label("Zoom").rect();
    assert!(
        (plot_top_toast - plot_top_base).abs() <= 1.0
            && (zoom_toast.top() - zoom_base.top()).abs() <= 1.0,
        "U4r: Export toast must float over top-right without vertical shift"
    );

    // U14 interactive step strip: Fit opens collapsed drawer + Predict builds overlay + Export + Draw
    harness.state_mut().stack.bottom_drawer_open = false;
    harness.state_mut().stack.selected_inspector_tab = InspectorTab1d::Residuals;
    harness.run();
    harness.get_by_label("3. Fit").click();
    harness.run();
    assert!(
        harness.state().stack.bottom_drawer_open,
        "U14: clicking `3. Fit` must open collapsed bottom drawer"
    );
    assert_eq!(
        harness.state().stack.selected_inspector_tab,
        InspectorTab1d::Signals
    );

    harness.state_mut().stack.predicted_overlay_spectrum = None;
    harness.state_mut().stack.show_predicted_overlay = false;
    harness.get_by_label("2. Predict").click();
    harness.run();
    assert!(harness.state().stack.show_predicted_overlay);
    assert!(harness.state().stack.predicted_overlay_spectrum.is_some());

    harness.state_mut().stack.pending_export_dossier_html = false;
    harness.get_by_label("4. Export").click();
    harness.run();
    assert!(harness.state().stack.pending_export_dossier_html);

    harness.state_mut().stack.pending_switch_to_sketcher = false;
    harness.get_by_label("1. Draw").click();
    harness.run();
    assert!(harness.state().stack.pending_switch_to_sketcher);
    assert!(!harness.state().octet.show_unified_workbench);
}

#[test]
fn test_r5_b8_shipped_demo_h4_reciprocity_and_noise_level_rms() {
    let mut octet = ChemDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
    octet.set_backend_adapter(Box::new(TestOctetAnalytBackend));
    let (tr, rois) = build_showcase_small_molecule_1h_trace();
    let mut stack = Stack1dState::with_traces(vec![tr]);
    stack.ref_trace_idx = 0;
    stack.roi_regions = rois;
    stack.target_total_protons = 12.0;
    stack.fit_full_ppm_bounds();
    stack.refresh_active_trace_peaks_and_multiplets();
    stack.analyze_active_trace_multiplets();
    stack.sync_from_octet_workbench(&octet, &[]);

    let refined_n = stack.refine_all_signals_with_qm();
    assert_eq!(
        refined_n, 7,
        "all 7 shipped demo signals must refine cleanly"
    );

    let lookup_j_to = |src_ppm: f64, dst_ppm: f64| -> f64 {
        let src = stack
            .fitted_signals
            .iter()
            .min_by(|a, b| {
                (a.center_ppm - src_ppm)
                    .abs()
                    .total_cmp(&(b.center_ppm - src_ppm).abs())
            })
            .expect("source signal");
        let dst = stack
            .fitted_signals
            .iter()
            .min_by(|a, b| {
                (a.center_ppm - dst_ppm)
                    .abs()
                    .total_cmp(&(b.center_ppm - dst_ppm).abs())
            })
            .expect("dest signal");
        let k = src
            .coupling_partner_atoms
            .iter()
            .position(|pa| pa.iter().any(|a| dst.atom_indices.contains(a)))
            .expect("partner edge in H-H topology");
        src.signed_couplings_hz[k].abs()
    };

    // B8: H-4 (~7.54) MUST attribute 7.50 to H-5 (~7.10), 8.20 to H-3 (~6.94), 1.70 to H-6 (~7.98)
    let j_45 = lookup_j_to(7.54, 7.10);
    let j_54 = lookup_j_to(7.10, 7.54);
    let j_43 = lookup_j_to(7.54, 6.94);
    let j_34 = lookup_j_to(6.94, 7.54);
    let j_65 = lookup_j_to(7.98, 7.10);
    let j_56 = lookup_j_to(7.10, 7.98);
    let j_64 = lookup_j_to(7.98, 7.54);
    let j_46 = lookup_j_to(7.54, 7.98);
    let j_53 = lookup_j_to(7.10, 6.94);
    let j_35 = lookup_j_to(6.94, 7.10);

    assert!(
        (j_45 - 7.50).abs() <= 0.05 && (j_43 - 8.20).abs() <= 0.05 && (j_46 - 1.70).abs() <= 0.05,
        "B8: H-4 couplings misattributed: J(4,5)={j_45:.3}, J(4,3)={j_43:.3}, J(4,6)={j_46:.3}"
    );
    for (pair, a, b) in [
        ("H4-H5", j_45, j_54),
        ("H4-H3", j_43, j_34),
        ("H6-H5", j_65, j_56),
        ("H6-H4", j_64, j_46),
        ("H5-H3", j_53, j_35),
    ] {
        assert!(
            (a - b).abs() < 0.05,
            "B8: reciprocity mismatch for {pair}: {a:.3} vs {b:.3} Hz"
        );
    }

    for sig in &stack.fitted_signals {
        assert!(
            sig.reciprocity_warnings.is_empty(),
            "unexpected reciprocity warnings on {}: {:?}",
            sig.atom_label,
            sig.reciprocity_warnings
        );
        assert!(
            sig.r_squared >= 0.9995,
            "B8: {} ({:.3} ppm) R^2={:.6} < 0.9995",
            sig.atom_label,
            sig.center_ppm,
            sig.r_squared
        );
        let fit = sig
            .last_qm_fit
            .as_ref()
            .expect("last_qm_fit must be populated after refine");
        assert!(
            fit.normalized_rms <= 0.001,
            "B8: {} ({:.3} ppm) normalized_rms={:.6} > 0.001",
            sig.atom_label,
            sig.center_ppm,
            fit.normalized_rms
        );
        let ratio = sig
            .rms_over_sigma
            .expect("rms_over_sigma must be populated after refine");
        if (sig.center_ppm - 7.54).abs() < 0.08 {
            assert!(
                ratio <= 1.5,
                "B8: H-4 ({:.3} ppm) RMS/sigma={ratio:.2} > 1.5 (RMS={:.4})",
                sig.center_ppm,
                sig.rms_residual
            );
        }
        if sig.center_ppm > 6.5 && sig.center_ppm < 8.5 {
            assert!(
                ratio <= 2.0,
                "B8: aromatic {} ({:.3} ppm) RMS/sigma={ratio:.2} > 2.0 (RMS={:.4})",
                sig.atom_label,
                sig.center_ppm,
                sig.rms_residual
            );
        }
        // F15: every multiplet (including 5-spin A3B2 CH3 & OCH2 and aromatic H-5) fits to noise floor
        assert!(
            ratio <= 1.5,
            "F15: {} ({:.3} ppm) RMS/sigma={ratio:.2} > 1.5 (RMS={:.4})",
            sig.atom_label,
            sig.center_ppm,
            sig.rms_residual
        );
    }
    // Full-spectrum RMS (~1.008) includes intentional unmodeled CDCl3 (7.26) + TMS (0.00)
    // singlets, whereas active-partner double-counting previously inflated it to 28.65.
    assert!(
        stack.global_fit_rms_residual.is_some_and(|r| r < 1.25),
        "global residual RMS should exclude active-partner double-counting (< 1.25 vs old 28.65), got {:?}",
        stack.global_fit_rms_residual
    );
    let mut non_solv_sse = 0.0_f64;
    let mut non_solv_n = 0usize;
    for (&p, &r) in stack
        .fitted_trace_ppm
        .iter()
        .zip(stack.residual_trace_intensities.iter())
    {
        if (p - 7.26).abs() > 0.06 && p.abs() > 0.06 {
            non_solv_sse += r * r;
            non_solv_n += 1;
        }
    }
    let non_solv_rms = (non_solv_sse / (non_solv_n.max(1) as f64)).sqrt();
    assert!(
        non_solv_rms < 0.03,
        "global residual RMS outside CDCl3/TMS solvent peaks must be at noise floor (< 0.03), got {non_solv_rms:.5}"
    );
}

#[test]
fn test_r5_f11_f14_shipped_demo_zero_unassigned_and_provisional_badges() {
    let mut octet = ChemDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
    octet.set_backend_adapter(Box::new(TestOctetAnalytBackend));
    let (tr, rois) = build_showcase_small_molecule_1h_trace();
    let mut stack = Stack1dState::with_traces(vec![tr]);
    stack.ref_trace_idx = 0;
    stack.roi_regions = rois;
    stack.target_total_protons = 12.0;
    stack.fit_full_ppm_bounds();
    stack.refresh_active_trace_peaks_and_multiplets();
    stack.analyze_active_trace_multiplets();
    stack.sync_from_octet_workbench(&octet, &[]);
    let _ = stack.refine_all_signals_with_qm();

    let (_rms, _meas_h, _h_disc, unass_cnt) = stack.provisional_fit_diagnostics();
    assert_eq!(
        unass_cnt, 0,
        "F11: workbench diagnostics must show 0 unassigned"
    );

    let dossier = stack.build_assignment_dossier_input(&octet, Some("Ethyl 2-acetoxybenzoate R5"));
    dossier
        .validate()
        .expect("shipped demo dossier must validate");
    assert_eq!(
        dossier.unassigned_residuals.len(),
        0,
        "F11: dossier unassigned_residuals must match workbench (0), got: {:?}",
        dossier.unassigned_residuals
    );
    assert_eq!(
        dossier.solvent_reference_windows.len(),
        2,
        "F11: expected CDCl3 (7.26) and TMS (0.00) classified as solvent/reference, got: {:?}",
        dossier.solvent_reference_windows
    );

    let html = nmr_core::dossier_export::render_assignment_dossier_html(&dossier);
    assert!(
        !html.contains("UNASSIGNED AUDIT"),
        "F11: UNASSIGNED AUDIT banner must not appear when unassigned_residuals is empty"
    );
    let expected_solv_sec = if dossier.fit_residual_windows.is_empty() {
        "6c. Solvent &amp; Reference Peaks"
    } else {
        "6d. Solvent &amp; Reference Peaks"
    };
    assert!(
        html.contains(expected_solv_sec),
        "N10: dossier must include sequential Section {expected_solv_sec}"
    );
    assert!(
        html.contains("LINKED · PROVISIONAL") && html.contains("provisional links (unconfirmed)"),
        "F14: linked multiplets before user confirmation must display LINKED · PROVISIONAL"
    );

    let audit = stack
        .last_residual_audit
        .as_ref()
        .expect("residual audit must be populated after refine_all");
    let residual_limit = 6.0 * audit.noise_sigma;
    assert!(
        audit
            .fit_residual_windows
            .iter()
            .all(|w| w.max_abs_residual <= residual_limit),
        "F15: zero fit_residual_windows may exceed 6*sigma ({:.5}): {:?}",
        residual_limit,
        audit.fit_residual_windows
    );
}

#[test]
fn test_r8_b1_refused_sprout_preserves_all_refined_qm_fits() {
    use egui_kittest::kittest::Queryable;

    let mut octet = ChemDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
    octet.set_backend_adapter(Box::new(TestOctetAnalytBackend));
    let (tr, rois) = build_showcase_small_molecule_1h_trace();
    let mut stack = Stack1dState::with_traces(vec![tr]);
    stack.ref_trace_idx = 0;
    stack.roi_regions = rois;
    stack.target_total_protons = 12.0;
    stack.fit_full_ppm_bounds();
    stack.refresh_active_trace_peaks_and_multiplets();
    stack.analyze_active_trace_multiplets();
    stack.sync_from_octet_workbench(&octet, &[]);
    let _ = stack.refine_all_signals_with_qm();

    assert_eq!(stack.fitted_signals.len(), 7);
    assert!(
        stack
            .fitted_signals
            .iter()
            .all(|s| s.qm_refined && s.last_qm_fit.is_some()),
        "precondition: all 7 demo signals must start QM-refined"
    );
    let js_before: Vec<Vec<f64>> = stack
        .fitted_signals
        .iter()
        .map(|s| s.signed_couplings_hz.clone())
        .collect();
    let rms_before: Vec<f64> = stack
        .fitted_signals
        .iter()
        .map(|s| s.rms_residual)
        .collect();
    let atoms_before = octet.scene.atoms.len();
    let undo_before = octet.undo_len();

    let quat_idx = octet
        .scene
        .atoms
        .iter()
        .enumerate()
        .find_map(|(idx, a)| (a.label == "C" && octet.implicit_h_count(idx) == 0).then_some(idx))
        .expect("demo molecule must have a quaternary/carbonyl carbon with 0 implicit H");
    octet.selected_atoms.clear();
    octet.selected_atoms.insert(quat_idx);

    struct WbState {
        stack: Stack1dState,
        octet: ChemDrawPanel,
    }
    let mut wb = egui_kittest::Harness::builder()
        .with_size(egui::vec2(1600.0, 900.0))
        .allow_missing_glyphs()
        .with_accessibility_check(false)
        .build_ui_state(
            |ui, st: &mut WbState| {
                render_small_molecule_3zone_workbench(ui, &mut st.stack, &mut st.octet);
            },
            WbState { stack, octet },
        );
    wb.run();
    wb.get_by_label("+CN").click();
    // Run multiple frames so any accidental last_synced_octet_revision=0 resync would trigger.
    for _ in 0..3 {
        wb.run();
    }

    let st = wb.state();
    assert_eq!(st.octet.scene.atoms.len(), atoms_before);
    assert_eq!(st.octet.undo_len(), undo_before);
    assert!(
        st.octet.status_msg.contains("Cannot attach +CN")
            && st
                .stack
                .export_toast
                .as_ref()
                .is_some_and(|(m, is_err, _)| *is_err && m.contains("Cannot attach +CN")),
        "R7-B1: refused +CN must surface refusal status and error toast; status={:?}, toast={:?}",
        st.octet.status_msg,
        st.stack.export_toast
    );
    assert_eq!(st.stack.fitted_signals.len(), 7);
    for (idx, ((sig, &prev_rms), prev_js)) in st
        .stack
        .fitted_signals
        .iter()
        .zip(rms_before.iter())
        .zip(js_before.iter())
        .enumerate()
    {
        assert!(
            sig.qm_refined && sig.last_qm_fit.is_some(),
            "R7-B1: refused +CN wiped refined QM fit on signal {idx} ({})",
            sig.atom_label
        );
        assert!(
            (sig.rms_residual - prev_rms).abs() < 1e-12,
            "R7-B1: signal {idx} RMS changed from {prev_rms} to {}",
            sig.rms_residual
        );
        assert_eq!(
            &sig.signed_couplings_hz, prev_js,
            "R7-B1: signal {idx} fitted couplings changed after refused +CN"
        );
    }
    let (_, _, _, unass_cnt) = st.stack.provisional_fit_diagnostics();
    assert_eq!(unass_cnt, 0, "R7-B1: unassigned count must stay 0");
}

#[test]
fn test_whole_mol_qm_button_refines_12spin_demo_and_updates_overlays() {
    use egui_kittest::kittest::Queryable;

    let mut octet = ChemDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
    octet.set_backend_adapter(Box::new(TestOctetAnalytBackend));
    let (tr, rois) = build_showcase_small_molecule_1h_trace();
    let mut stack = Stack1dState::with_traces(vec![tr]);
    stack.ref_trace_idx = 0;
    stack.roi_regions = rois;
    stack.target_total_protons = 12.0;
    stack.fit_full_ppm_bounds();
    stack.refresh_active_trace_peaks_and_multiplets();
    stack.analyze_active_trace_multiplets();
    stack.sync_from_octet_workbench(&octet, &[]);
    stack.bottom_drawer_open = true;
    stack.selected_inspector_tab = InspectorTab1d::Signals;

    struct WbState {
        stack: Stack1dState,
        octet: ChemDrawPanel,
    }
    let mut wb = egui_kittest::Harness::builder()
        .with_size(egui::vec2(1600.0, 900.0))
        .allow_missing_glyphs()
        .with_accessibility_check(false)
        .build_ui_state(
            |ui, st: &mut WbState| {
                render_small_molecule_3zone_workbench(ui, &mut st.stack, &mut st.octet);
            },
            WbState { stack, octet },
        );
    wb.run();
    wb.get_by_label("Whole-Mol QM").click();
    wb.run();

    let st = &wb.state().stack;
    assert_eq!(st.fitted_signals.len(), 7);
    assert!(
        st.status_message.contains("Whole-Mol QM")
            && st.status_message.contains("12 spins")
            && st.status_message.contains("clusters")
            && st.status_message.contains("R²")
            && st.status_message.contains("RMS/σ"),
        "unexpected Whole-Mol QM status_message: {:?}",
        st.status_message
    );
    let expected_r2_str = format!(
        "R² {:.4}",
        st.global_fit_r_squared.expect("global_fit_r_squared")
    );
    assert!(
        st.export_toast.as_ref().is_some_and(|(m, is_err, _)| {
            !*is_err
                && m.contains("Whole-Mol QM")
                && m.contains("clusters")
                && m.contains(&expected_r2_str)
                && m.contains("RMS/σ")
        }),
        "Whole-Mol QM must surface cluster count, global R² ({expected_r2_str}) & RMS/σ in toast: {:?}",
        st.export_toast
    );
    assert!(
        !st.fitted_trace_intensities.is_empty()
            && st.residual_trace_intensities.len() == st.fitted_trace_intensities.len()
            && st.fitted_trace_ppm.len() == st.fitted_trace_intensities.len(),
        "fitted and residual traces must be populated and aligned"
    );
    assert!(
        st.global_fit_r_squared.is_some_and(|r2| r2 >= 0.995),
        "expected strong global R², got {:?}",
        st.global_fit_r_squared
    );
    assert!(
        st.global_fit_rms_residual.is_some_and(|r| r.is_finite()),
        "expected finite global RMS, got {:?}",
        st.global_fit_rms_residual
    );
    let sig_near = |ppm: f64| {
        st.fitted_signals
            .iter()
            .min_by(|a, b| {
                (a.center_ppm - ppm)
                    .abs()
                    .total_cmp(&(b.center_ppm - ppm).abs())
            })
            .expect("signal near ppm")
    };
    for sig in &st.fitted_signals {
        assert!(
            sig.qm_refined && sig.last_qm_fit.is_some(),
            "signal {} must be marked QM-refined after Whole-Mol QM",
            sig.atom_label
        );
        assert!(
            sig.r_squared >= 0.995
                && sig.rms_residual.is_finite()
                && sig.rms_over_sigma.is_some_and(|r| r <= 2.0),
            "signal {} ({:.3} ppm) fit quality regression: R2={} RMS={} RMS/σ={:?}",
            sig.atom_label,
            sig.center_ppm,
            sig.r_squared,
            sig.rms_residual,
            sig.rms_over_sigma
        );
    }

    let max_rms_over_sigma = st
        .fitted_signals
        .iter()
        .filter_map(|s| s.rms_over_sigma)
        .filter(|v| v.is_finite())
        .fold(0.0_f64, f64::max);
    assert!(
        max_rms_over_sigma <= 0.77,
        "expected ethyl 2-acetoxybenzoate max RMS/σ <= 0.77 after Stage B 1.005 guard, got {max_rms_over_sigma:.4} (toast: {:?})",
        st.export_toast
    );
    let check_js = |ppm: f64, expected: &[f64], label: &str| {
        let s = sig_near(ppm);
        let mut got: Vec<f64> = s.signed_couplings_hz.iter().map(|j| j.abs()).collect();
        got.sort_by(|a, b| b.total_cmp(a));
        let mut exp = expected.to_vec();
        exp.sort_by(|a, b| b.total_cmp(a));
        assert_eq!(
            got.len(),
            exp.len(),
            "{label} coupling count mismatch: got {got:?}, expected {exp:?}"
        );
        for (g, e) in got.iter().zip(exp.iter()) {
            assert!(
                (g - e).abs() <= 0.05,
                "{label} |J| = {g:.3} Hz vs expected {e:.3} Hz (all={got:?})"
            );
        }
    };
    check_js(7.98, &[7.90, 1.70], "H-6");
    check_js(7.54, &[8.20, 7.50, 1.70], "H-4");
    check_js(7.10, &[7.90, 7.50, 1.10], "H-5");
    check_js(6.94, &[8.20, 1.10], "H-3");
    check_js(4.34, &[7.10], "H-10");
    check_js(1.37, &[7.10], "H-11");

    // Distinct per-signal linewidths recovered within 0.05 Hz of truth (1.15 / 1.10 / 1.05 Hz).
    for ppm in [7.98, 7.54, 7.10, 6.94] {
        let fw = sig_near(ppm).fwhm_hz;
        assert!(
            (fw - 1.15).abs() <= 0.05,
            "aromatic {ppm:.2} FWHM={fw:.3} vs expected 1.15 Hz"
        );
    }
    for ppm in [4.34, 1.37] {
        let fw = sig_near(ppm).fwhm_hz;
        assert!(
            (fw - 1.10).abs() <= 0.05,
            "ethyl {ppm:.2} FWHM={fw:.3} vs expected 1.10 Hz"
        );
    }
    let fw_ac = sig_near(2.35).fwhm_hz;
    assert!(
        (fw_ac - 1.05).abs() <= 0.05,
        "acetyl 2.35 FWHM={fw_ac:.3} vs expected 1.05 Hz"
    );

    // Relative signs preserved on H-4, H-5, H-3 and reconciled on H-6 card.
    for (ppm, name) in [(7.54, "H-4"), (7.10, "H-5"), (6.94, "H-3")] {
        let s = sig_near(ppm);
        assert!(
            s.coupling_sign_status
                .iter()
                .all(|st| *st == nmr_core::qm_multiplet::CouplingSignStatus::GaugeRelative),
            "{name} must preserve GaugeRelative ([rel]) sign status, got {:?}",
            s.coupling_sign_status
        );
    }
    let h6_idx = st
        .fitted_signals
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            (a.center_ppm - 7.98)
                .abs()
                .total_cmp(&(b.center_ppm - 7.98).abs())
        })
        .map(|(i, _)| i)
        .expect("H-6 idx");
    wb.state_mut().stack.selected_signal_idx = Some(h6_idx);
    let ctx = wb.ctx.clone();
    let vp = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1600.0, 900.0));
    let next_time = ctx.input(|i| i.time) + 0.05;
    let out = run_ui_clean(
        &ctx,
        egui::RawInput {
            screen_rect: Some(vp),
            time: Some(next_time),
            ..Default::default()
        },
        |ui| {
            let s = wb.state_mut();
            render_small_molecule_3zone_workbench(ui, &mut s.stack, &mut s.octet);
        },
    );
    let joined = audit_text_layout(&out.shapes, vp)
        .texts
        .iter()
        .map(|t| t.text.as_str())
        .collect::<Vec<_>>()
        .join(" | ");
    assert!(
        joined.contains("[rel · "),
        "H-6 Signal Detail card must reconcile [rel · partner], got: {joined}"
    );
}

#[test]
fn test_signal_detail_card_reconciles_rel_partner_sign_on_h6() {
    struct LabeledAromaticBackend;
    impl ChemBackendAdapter for LabeledAromaticBackend {
        fn predict_nmr_1h_13c_with_meta(
            &self,
            scene: &RenderScene,
            mhz: f64,
            solvent: Option<&str>,
        ) -> Option<(
            Vec<(SpectrumSignal1D, SignalPredictionMeta)>,
            Vec<(SpectrumSignal1D, SignalPredictionMeta)>,
        )> {
            let (mut h1, c13) =
                TestOctetAnalytBackend.predict_nmr_1h_13c_with_meta(scene, mhz, solvent)?;
            let mut aro_indices: Vec<usize> = h1
                .iter()
                .enumerate()
                .filter(|(_, (s, _))| s.ppm >= 6.5 && s.ppm <= 8.5)
                .map(|(i, _)| i)
                .collect();
            aro_indices.sort_by(|&a, &b| h1[b].0.ppm.total_cmp(&h1[a].0.ppm));
            for (rank, idx) in aro_indices.into_iter().enumerate() {
                let lbl = match rank {
                    0 => "H-6",
                    1 => "H-4",
                    2 => "H-5",
                    3 => "H-3",
                    _ => "H-ar",
                };
                h1[idx].0.assignment_label = Some(lbl.to_string());
            }
            Some((h1, c13))
        }
    }

    let mut octet = ChemDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
    octet.set_backend_adapter(Box::new(LabeledAromaticBackend));
    let (tr, rois) = build_showcase_small_molecule_1h_trace();
    let mut stack = Stack1dState::with_traces(vec![tr]);
    stack.ref_trace_idx = 0;
    stack.roi_regions = rois;
    stack.target_total_protons = 12.0;
    stack.fit_full_ppm_bounds();
    stack.refresh_active_trace_peaks_and_multiplets();
    stack.analyze_active_trace_multiplets();
    stack.sync_from_octet_workbench(&octet, &[]);
    let refined_n = stack.refine_all_signals_with_qm();
    assert_eq!(refined_n, 7);

    let h6_idx = stack
        .fitted_signals
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            (a.center_ppm - 7.98)
                .abs()
                .total_cmp(&(b.center_ppm - 7.98).abs())
        })
        .map(|(i, _)| i)
        .expect("H-6 signal");
    let h6_fit = stack.fitted_signals[h6_idx]
        .last_qm_fit
        .as_ref()
        .expect("H-6 fit");
    let h6_eps = h6_fit.grouped_coupling_endpoints();
    let h6_gcs = h6_fit.grouped_couplings();
    let k_h6_h5 = h6_eps
        .iter()
        .position(|ep| {
            ep.as_ref()
                .is_some_and(|(a, b)| (a == "H-6" && b == "H-5") || (a == "H-5" && b == "H-6"))
        })
        .unwrap_or_else(|| {
            panic!(
                "H-6/H-5 coupling endpoint not found; atom_label={}, eps={:?}, gcs={:?}",
                stack.fitted_signals[h6_idx].atom_label, h6_eps, h6_gcs
            )
        });
    assert_eq!(
        h6_gcs[k_h6_h5].sign_status,
        nmr_core::qm_multiplet::CouplingSignStatus::Undetermined,
        "precondition: H-6 local fit should have Undetermined sign on J(H-6,H-5)"
    );

    stack.selected_signal_idx = Some(h6_idx);
    let dossier = stack.build_assignment_dossier_input(&octet, Some("Reconcile Check"));
    let html = nmr_core::dossier_export::render_assignment_dossier_html(&dossier);
    assert!(
        html.contains("rel · from H-5"),
        "precondition: HTML dossier must reconcile J(H-6,H-5) from H-5"
    );

    struct WbState {
        stack: Stack1dState,
        octet: ChemDrawPanel,
    }
    let mut wb = egui_kittest::Harness::builder()
        .with_size(egui::vec2(1600.0, 900.0))
        .allow_missing_glyphs()
        .with_accessibility_check(false)
        .build_ui_state(
            |ui, st: &mut WbState| {
                render_small_molecule_3zone_workbench(ui, &mut st.stack, &mut st.octet);
            },
            WbState { stack, octet },
        );
    wb.run();

    let ctx = wb.ctx.clone();
    let vp = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1600.0, 900.0));
    let next_time = ctx.input(|i| i.time) + 0.05;
    let out = run_ui_clean(
        &ctx,
        egui::RawInput {
            screen_rect: Some(vp),
            time: Some(next_time),
            ..Default::default()
        },
        |ui| {
            let st = wb.state_mut();
            render_small_molecule_3zone_workbench(ui, &mut st.stack, &mut st.octet);
        },
    );
    let audit = audit_text_layout(&out.shapes, vp);
    assert!(audit.min_font_px >= 11.0, "min font {}", audit.min_font_px);
    assert!(audit.clipped.is_empty(), "clipped: {:?}", audit.clipped);
    assert!(
        audit.overlapping.is_empty(),
        "overlapping: {:?}",
        audit.overlapping
    );
    let joined: String = audit
        .texts
        .iter()
        .map(|t| t.text.as_str())
        .collect::<Vec<_>>()
        .join(" | ");
    assert!(
        joined.contains("J(H-6,H-5) = +7.90") && joined.contains("[rel · H-5]"),
        "Signal detail card must display signed J(H-6,H-5) = +7.90 ... [rel · H-5], got: {joined}"
    );
    assert!(
        !joined.contains("|J| = 7.90") && !joined.contains("[|J| only]"),
        "H-6 Signal detail card must not fall back to unsigned |J| = 7.90 / [|J| only] after reconciliation: {joined}"
    );
}

#[test]
fn test_peak_label_drag_in_zoom_mode_moves_peak_without_zooming() {
    let (tr, rois) = build_showcase_small_molecule_1h_trace();
    let mut stack = Stack1dState::with_traces(vec![tr]);
    stack.ref_trace_idx = 0;
    stack.roi_regions = rois;
    stack.target_total_protons = 12.0;
    stack.view_ppm_min = 2.0;
    stack.view_ppm_max = 2.7;
    stack.refresh_active_trace_peaks_and_multiplets();
    stack.select_tool_mode(ToolMode1d::Zoom);
    stack.show_peak_labels = true;

    let init_lo = stack.view_ppm_min;
    let init_hi = stack.view_ppm_max;
    let pk_idx = stack
        .picked_peaks
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (a.ppm - 2.35).abs().total_cmp(&(b.ppm - 2.35).abs()))
        .map(|(i, _)| i)
        .expect("Ac-CH3 peak near 2.35 ppm");
    let init_ppm = stack.picked_peaks[pk_idx].ppm;

    let mut octet = ChemDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
    octet.set_backend_adapter(Box::new(TestOctetAnalytBackend));
    octet.show_unified_workbench = true;

    let ctx = egui::Context::default();
    let vp = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1600.0, 900.0));
    // Warm up two frames so `last_peak_flag_hits` matches rendered `last_label_rects`.
    for i in 0..2 {
        let _ = run_ui_clean(
            &ctx,
            egui::RawInput {
                screen_rect: Some(vp),
                time: Some(1.0 + i as f64 * 0.05),
                ..Default::default()
            },
            |ui| render_small_molecule_3zone_workbench(ui, &mut stack, &mut octet),
        );
    }

    let plot_r = stack.last_plot_rect.expect("plot rect");
    let span = (init_hi - init_lo).abs();
    let pk_screen_x = plot_r.left() + (((init_hi - init_ppm) / span) as f32) * plot_r.width();
    let label_rect = stack
        .last_label_rects
        .iter()
        .copied()
        .filter(|r| r.center().y < plot_r.bottom() - 30.0)
        .min_by(|a, b| {
            (a.center().x - pk_screen_x)
                .abs()
                .total_cmp(&(b.center().x - pk_screen_x).abs())
        })
        .expect("rendered peak label rect");
    let start_pos = label_rect.center();
    let end_pos = egui::pos2((start_pos.x + 60.0).min(plot_r.right() - 10.0), start_pos.y);

    for (dt, evs) in [
        (
            0.0,
            vec![
                egui::Event::PointerMoved(start_pos),
                egui::Event::PointerButton {
                    pos: start_pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::default(),
                },
            ],
        ),
        (
            0.02,
            vec![egui::Event::PointerMoved(egui::pos2(
                start_pos.x + 15.0,
                start_pos.y,
            ))],
        ),
        (0.04, vec![egui::Event::PointerMoved(end_pos)]),
        (
            0.06,
            vec![egui::Event::PointerButton {
                pos: end_pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::default(),
            }],
        ),
    ] {
        let _ = run_ui_clean(
            &ctx,
            egui::RawInput {
                screen_rect: Some(vp),
                time: Some(2.0 + dt),
                events: evs,
                ..Default::default()
            },
            |ui| render_small_molecule_3zone_workbench(ui, &mut stack, &mut octet),
        );
    }

    assert_eq!(stack.tool_mode, ToolMode1d::Zoom);
    assert!(
        (stack.view_ppm_min - init_lo).abs() < 1e-9 && (stack.view_ppm_max - init_hi).abs() < 1e-9,
        "dragging peak label in Zoom mode must NOT change X-zoom range: ({}, {}) vs ({init_lo}, {init_hi})",
        stack.view_ppm_min,
        stack.view_ppm_max
    );
    assert!(
        stack.zoom_anchor_ppm.is_none() && stack.active_zoom_drag_start_ppm.is_none(),
        "dragging peak label must not leave zoom anchor/drag state active"
    );
    let moved_ppm = stack
        .selected_peak_idx
        .and_then(|idx| stack.picked_peaks.get(idx))
        .map(|p| p.ppm)
        .expect("dragged peak must stay selected");
    assert!(
        moved_ppm < init_ppm - 0.02,
        "dragging peak label right (+60 px on inverted NMR axis) should move peak to lower ppm: init={init_ppm:.4}, moved={moved_ppm:.4}"
    );
}

#[test]
fn test_whole_mol_qm_preserves_refine_all_and_refuses_to_overwrite_better_fit() {
    let mut octet = ChemDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
    octet.set_backend_adapter(Box::new(TestOctetAnalytBackend));
    let (tr, rois) = build_showcase_small_molecule_1h_trace();
    let mut stack = Stack1dState::with_traces(vec![tr]);
    stack.ref_trace_idx = 0;
    stack.roi_regions = rois;
    stack.target_total_protons = 12.0;
    stack.fit_full_ppm_bounds();
    stack.refresh_active_trace_peaks_and_multiplets();
    stack.analyze_active_trace_multiplets();
    stack.sync_from_octet_workbench(&octet, &[]);

    assert_eq!(stack.refine_all_signals_with_qm(), 7);
    type CouplingSnapMap =
        std::collections::BTreeMap<Vec<usize>, (f64, nmr_core::qm_multiplet::CouplingSignStatus)>;
    let snap_before: Vec<(f64, CouplingSnapMap)> = stack
        .fitted_signals
        .iter()
        .map(|s| {
            let mut m = std::collections::BTreeMap::new();
            for (k, &j) in s.signed_couplings_hz.iter().enumerate() {
                let mut key = s
                    .coupling_partner_atoms
                    .get(k)
                    .cloned()
                    .unwrap_or_else(|| vec![k]);
                key.sort_unstable();
                let st = s
                    .coupling_sign_status
                    .get(k)
                    .copied()
                    .unwrap_or(nmr_core::qm_multiplet::CouplingSignStatus::Undetermined);
                m.insert(key, (j, st));
            }
            (s.rms_over_sigma.unwrap_or(f64::INFINITY), m)
        })
        .collect();

    let _ = stack
        .refine_whole_molecule_with_qm()
        .expect("Whole-Mol QM after Refine All");
    for (i, (rms_b, map_b)) in snap_before.iter().enumerate() {
        let s = &stack.fitted_signals[i];
        let rms_a = s.rms_over_sigma.unwrap_or(f64::INFINITY);
        assert!(
            rms_a <= rms_b * 1.06,
            "Whole-Mol QM degraded signal {} RMS/σ: {rms_b:.3} -> {rms_a:.3}",
            s.atom_label
        );
        assert_eq!(s.signed_couplings_hz.len(), map_b.len());
        for (k, &ja) in s.signed_couplings_hz.iter().enumerate() {
            let mut key = s
                .coupling_partner_atoms
                .get(k)
                .cloned()
                .unwrap_or_else(|| vec![k]);
            key.sort_unstable();
            let &(jb, stb) = map_b
                .get(&key)
                .unwrap_or_else(|| panic!("partner {key:?} missing on {}", s.atom_label));
            assert!(
                (ja - jb).abs() <= 0.05,
                "signal {} partner {key:?} J shifted: {jb:.3} -> {ja:.3}",
                s.atom_label
            );
            let sta = s
                .coupling_sign_status
                .get(k)
                .copied()
                .unwrap_or(nmr_core::qm_multiplet::CouplingSignStatus::Undetermined);
            assert_eq!(
                sta, stb,
                "signal {} partner {key:?} sign status changed",
                s.atom_label
            );
        }
    }

    // Synthetic ultra-low RMS existing fit MUST be preserved untouched.
    stack.fitted_signals[0].rms_residual = 1e-5;
    let orig_fwhm = stack.fitted_signals[0].fwhm_hz;
    let _ = stack
        .refine_whole_molecule_with_qm()
        .expect("Whole-Mol QM guard check");
    assert!(
        stack.status_message.contains("1 kept better"),
        "expected no-overwrite guard message, got: {}",
        stack.status_message
    );
    assert_eq!(stack.fitted_signals[0].rms_residual, 1e-5);
    assert_eq!(stack.fitted_signals[0].fwhm_hz, orig_fwhm);
}

#[test]
fn test_signal_detail_card_shows_nt_when_delta_chi2_untested() {
    let mut octet = ChemDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
    octet.set_backend_adapter(Box::new(TestOctetAnalytBackend));
    let (tr, rois) = build_showcase_small_molecule_1h_trace();
    let mut stack = Stack1dState::with_traces(vec![tr]);
    stack.ref_trace_idx = 0;
    stack.roi_regions = rois;
    stack.target_total_protons = 12.0;
    stack.fit_full_ppm_bounds();
    stack.refresh_active_trace_peaks_and_multiplets();
    stack.analyze_active_trace_multiplets();
    stack.sync_from_octet_workbench(&octet, &[]);
    let mhz = stack
        .active_measured_obs_mhz()
        .unwrap_or_else(|| octet.spectrometer_mhz.max(60.0));
    let solv = octet.prediction_solvent_opt().map(str::to_string);
    let (pred_spec, pred_lbl) = octet
        .predict_1d_from_current_scene_with_solvent(false, mhz, solv.as_deref())
        .expect("predicted 1H overlay for mirror workbench mode");
    stack.set_predicted_overlay(pred_spec, pred_lbl);
    stack.show_predicted_overlay = true;
    stack.predicted_overlay_mirror = true;
    assert!(
        stack.predicted_overlay_spectrum.is_some()
            && stack.show_predicted_overlay
            && stack.predicted_overlay_mirror
    );
    assert_eq!(stack.refine_all_signals_with_qm(), 7);

    let h4_idx = stack
        .fitted_signals
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            (a.center_ppm - 7.54)
                .abs()
                .total_cmp(&(b.center_ppm - 7.54).abs())
        })
        .map(|(i, _)| i)
        .expect("H-4 signal");
    // Simulate an untested Δχ² fit (empty delta_chi2 vector + disabled/not tested note).
    if let Some(ref mut fit) = stack.fitted_signals[h4_idx].last_qm_fit {
        fit.coupling_sign_delta_chi2.clear();
        fit.sign_convention_note = "sign identifiability assessment disabled".to_string();
    }
    stack.fitted_signals[h4_idx].coupling_sign_status =
        vec![nmr_core::qm_multiplet::CouplingSignStatus::Undetermined; 3];
    stack.selected_signal_idx = Some(h4_idx);

    let ctx = egui::Context::default();
    let vp = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1600.0, 900.0));
    let out = run_ui_clean(
        &ctx,
        egui::RawInput {
            screen_rect: Some(vp),
            time: Some(1.0),
            ..Default::default()
        },
        |ui| render_small_molecule_3zone_workbench(ui, &mut stack, &mut octet),
    );
    let joined = audit_text_layout(&out.shapes, vp)
        .texts
        .iter()
        .map(|t| t.text.as_str())
        .collect::<Vec<_>>()
        .join(" | ");
    assert!(
        joined.contains("Δχ²=n/t"),
        "untested sign-flip fit must display Δχ²=n/t, got: {joined}"
    );
    assert!(
        !joined.contains("Δχ²=0.0"),
        "untested sign-flip fit must NEVER display Δχ²=0.0, got: {joined}"
    );
}

#[test]
fn test_wide_sweep_multiplet_label_4340_drag_in_zoom_mode_moves_without_zooming() {
    let mut octet = ChemDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
    octet.set_backend_adapter(Box::new(TestOctetAnalytBackend));
    let (tr, rois) = build_showcase_small_molecule_1h_trace();
    let mut stack = Stack1dState::with_traces(vec![tr]);
    stack.ref_trace_idx = 0;
    stack.roi_regions = rois;
    stack.target_total_protons = 12.0;
    stack.fit_full_ppm_bounds();
    stack.refresh_active_trace_peaks_and_multiplets();
    stack.analyze_active_trace_multiplets();
    stack.sync_from_octet_workbench(&octet, &[]);
    let mhz = stack
        .active_measured_obs_mhz()
        .unwrap_or_else(|| octet.spectrometer_mhz.max(60.0));
    let solv = octet.prediction_solvent_opt().map(str::to_string);
    let (pred_spec, pred_lbl) = octet
        .predict_1d_from_current_scene_with_solvent(false, mhz, solv.as_deref())
        .expect("predicted 1H overlay for mirror workbench mode");
    stack.set_predicted_overlay(pred_spec, pred_lbl);
    stack.show_predicted_overlay = true;
    stack.predicted_overlay_mirror = true;
    assert!(
        stack.predicted_overlay_spectrum.is_some()
            && stack.show_predicted_overlay
            && stack.predicted_overlay_mirror
    );
    assert_eq!(stack.refine_all_signals_with_qm(), 7);
    stack.select_tool_mode(ToolMode1d::Zoom);
    stack.show_peak_labels = true;

    let init_lo = stack.view_ppm_min;
    let init_hi = stack.view_ppm_max;
    let init_peak_ppms: Vec<f64> = stack.picked_peaks.iter().map(|p| p.ppm).collect();
    let ctx = egui::Context::default();
    let vp = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1600.0, 900.0));
    let mut label_rect = None;
    for i in 0..3 {
        let out = run_ui_clean(
            &ctx,
            egui::RawInput {
                screen_rect: Some(vp),
                time: Some(1.0 + i as f64 * 0.05),
                ..Default::default()
            },
            |ui| render_small_molecule_3zone_workbench(ui, &mut stack, &mut octet),
        );
        if i == 2 {
            let audit = audit_text_layout(&out.shapes, vp);
            label_rect = audit
                .texts
                .iter()
                .find(|t| t.text.trim() == "4.340")
                .map(|t| t.rect);
        }
    }
    let before_rect = label_rect.expect("rendered 4.340 multiplet label");
    let start_pos = before_rect.center();
    let plot_r = stack.last_plot_rect.expect("plot rect");
    let end_pos = egui::pos2((start_pos.x + 50.0).min(plot_r.right() - 10.0), start_pos.y);
    let expected_dx = end_pos.x - start_pos.x;

    for (dt, evs) in [
        (
            0.0,
            vec![
                egui::Event::PointerMoved(start_pos),
                egui::Event::PointerButton {
                    pos: start_pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::default(),
                },
            ],
        ),
        (
            0.02,
            vec![egui::Event::PointerMoved(egui::pos2(
                start_pos.x + 15.0,
                start_pos.y,
            ))],
        ),
        (0.04, vec![egui::Event::PointerMoved(end_pos)]),
        (
            0.06,
            vec![egui::Event::PointerButton {
                pos: end_pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::default(),
            }],
        ),
    ] {
        let _ = run_ui_clean(
            &ctx,
            egui::RawInput {
                screen_rect: Some(vp),
                time: Some(2.0 + dt),
                events: evs,
                ..Default::default()
            },
            |ui| render_small_molecule_3zone_workbench(ui, &mut stack, &mut octet),
        );
    }

    let mut after_rect = None;
    for i in 0..2 {
        let out = run_ui_clean(
            &ctx,
            egui::RawInput {
                screen_rect: Some(vp),
                time: Some(2.2 + i as f64 * 0.05),
                ..Default::default()
            },
            |ui| render_small_molecule_3zone_workbench(ui, &mut stack, &mut octet),
        );
        if i == 1 {
            let audit = audit_text_layout(&out.shapes, vp);
            after_rect = audit
                .texts
                .iter()
                .find(|t| t.text.trim() == "4.340")
                .map(|t| t.rect);
        }
    }
    let after_rect = after_rect.expect("rendered 4.340 multiplet label after drag");

    assert_eq!(stack.tool_mode, ToolMode1d::Zoom);
    assert!(
        (stack.view_ppm_min - init_lo).abs() < 1e-9 && (stack.view_ppm_max - init_hi).abs() < 1e-9,
        "dragging 4.340 label in Zoom mode must NOT zoom: ({}, {}) vs ({init_lo}, {init_hi})",
        stack.view_ppm_min,
        stack.view_ppm_max
    );
    let actual_dx = after_rect.center().x - before_rect.center().x;
    let actual_dy = after_rect.center().y - before_rect.center().y;
    assert!(
        (actual_dx - expected_dx).abs() <= 2.0 && actual_dy.abs() <= 2.0,
        "4.340 label should move by ({expected_dx:.1}, 0.0), got ({actual_dx:.1}, {actual_dy:.1})"
    );
    assert!(
        !stack.multiplet_label_offsets.is_empty(),
        "dragging 4.340 label must record a per-multiplet label offset"
    );
    let after_peak_ppms: Vec<f64> = stack.picked_peaks.iter().map(|p| p.ppm).collect();
    assert_eq!(
        after_peak_ppms, init_peak_ppms,
        "dragging a wide-sweep multiplet center label must NOT move any picked peak"
    );
    assert!(
        stack.pending_undo.is_empty(),
        "dragging a multiplet label offset must NOT push a peak-mutation undo snapshot"
    );

    // Double-clicking the moved 4.340 label clears only its offset without resetting view zoom.
    let dbl_pos = after_rect.center();
    for (dt, evs) in [
        (
            0.0,
            vec![
                egui::Event::PointerMoved(dbl_pos),
                egui::Event::PointerButton {
                    pos: dbl_pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::default(),
                },
            ],
        ),
        (
            0.02,
            vec![egui::Event::PointerButton {
                pos: dbl_pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::default(),
            }],
        ),
        (
            0.06,
            vec![egui::Event::PointerButton {
                pos: dbl_pos,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::default(),
            }],
        ),
        (
            0.08,
            vec![egui::Event::PointerButton {
                pos: dbl_pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::default(),
            }],
        ),
    ] {
        let _ = run_ui_clean(
            &ctx,
            egui::RawInput {
                screen_rect: Some(vp),
                time: Some(3.0 + dt),
                events: evs,
                ..Default::default()
            },
            |ui| render_small_molecule_3zone_workbench(ui, &mut stack, &mut octet),
        );
    }
    assert!(
        stack.multiplet_label_offsets.is_empty(),
        "double-clicking moved 4.340 label must clear its offset"
    );
    assert!(
        (stack.view_ppm_min - init_lo).abs() < 1e-9 && (stack.view_ppm_max - init_hi).abs() < 1e-9,
        "double-clicking moved multiplet label must NOT reset view bounds"
    );
}

#[test]
fn test_individual_peak_flag_drag_and_undo_button_and_cmd_z() {
    use egui_kittest::kittest::{NodeT, Queryable};

    let mut octet = ChemDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
    octet.set_backend_adapter(Box::new(TestOctetAnalytBackend));
    let (tr, rois) = build_showcase_small_molecule_1h_trace();
    let mut stack = Stack1dState::with_traces(vec![tr]);
    stack.ref_trace_idx = 0;
    stack.roi_regions = rois;
    stack.target_total_protons = 12.0;
    stack.fit_full_ppm_bounds();
    stack.refresh_active_trace_peaks_and_multiplets();
    stack.analyze_active_trace_multiplets();
    stack.sync_from_octet_workbench(&octet, &[]);
    // Zoom into narrow window (<= 2.0 ppm) so individual peak flags are draggable non-multiplet peaks.
    stack.push_zoom_window(4.15, 4.55);
    stack.select_tool_mode(ToolMode1d::Zoom);
    stack.show_peak_labels = true;

    struct WbState {
        stack: Stack1dState,
        octet: ChemDrawPanel,
    }
    let mut wb = egui_kittest::Harness::builder()
        .with_size(egui::vec2(1600.0, 900.0))
        .allow_missing_glyphs()
        .with_accessibility_check(false)
        .build_ui_state(
            |ui, st: &mut WbState| {
                render_small_molecule_3zone_workbench(ui, &mut st.stack, &mut st.octet);
            },
            WbState { stack, octet },
        );
    for _ in 0..3 {
        wb.run();
    }

    // Undo button starts disabled with clean history.
    assert!(
        wb.get_by_label("Undo").accesskit_node().is_disabled(),
        "Undo toolbar button must start disabled before any edit"
    );

    let init_peak_ppms: Vec<f64> = wb
        .state()
        .stack
        .picked_peaks
        .iter()
        .map(|p| p.ppm)
        .collect();
    // Locate a rendered 4-decimal peak flag inside the zoomed quartet window (4.15..4.55 ppm).
    let ctx = wb.ctx.clone();
    let vp = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1600.0, 900.0));
    let target_label_rect = {
        let mut found = None;
        let out = run_ui_clean(
            &ctx,
            egui::RawInput {
                screen_rect: Some(vp),
                time: Some(0.5),
                ..Default::default()
            },
            |ui| {
                let st = wb.state_mut();
                render_small_molecule_3zone_workbench(ui, &mut st.stack, &mut st.octet);
            },
        );
        let audit = audit_text_layout(&out.shapes, vp);
        for t in &audit.texts {
            let s = t.text.trim();
            if s.starts_with("4.") && s.len() == 6 {
                found = Some((s.to_string(), t.rect));
                break;
            }
        }
        found.expect("rendered individual 4-decimal peak flag in zoomed 4.15..4.55 window")
    };
    let (target_lbl, start_rect) = target_label_rect;
    let start_pos = start_rect.center();
    let drag_end = egui::pos2(start_pos.x + 60.0, start_pos.y);

    let drag_peak = |wb: &mut egui_kittest::Harness<'_, WbState>| {
        wb.event(egui::Event::PointerMoved(start_pos));
        wb.event(egui::Event::PointerButton {
            pos: start_pos,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::default(),
        });
        wb.run();
        wb.event(egui::Event::PointerMoved(egui::pos2(
            start_pos.x + 20.0,
            start_pos.y,
        )));
        wb.run();
        wb.event(egui::Event::PointerMoved(drag_end));
        wb.run();
        wb.event(egui::Event::PointerButton {
            pos: drag_end,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::default(),
        });
        wb.run();
    };

    // 1. Drag individual peak flag -> peak ppm changes and Undo button becomes enabled.
    drag_peak(&mut wb);
    let moved_ppms: Vec<f64> = wb
        .state()
        .stack
        .picked_peaks
        .iter()
        .map(|p| p.ppm)
        .collect();
    assert_ne!(
        moved_ppms, init_peak_ppms,
        "dragging individual peak flag {target_lbl} must move the peak"
    );
    assert!(
        !wb.get_by_label("Undo").accesskit_node().is_disabled(),
        "Undo toolbar button must be enabled after moving a picked peak"
    );

    // 2. Clicking toolbar Undo restores original peak ppm and disables Undo again.
    wb.get_by_label("Undo").click();
    wb.run();
    let after_btn_undo: Vec<f64> = wb
        .state()
        .stack
        .picked_peaks
        .iter()
        .map(|p| p.ppm)
        .collect();
    assert_eq!(
        after_btn_undo, init_peak_ppms,
        "clicking Undo button must restore moved peak to its original ppm"
    );
    assert!(wb.get_by_label("Undo").accesskit_node().is_disabled());

    // 3. Re-locate same peak label, drag again, and press Cmd+Z to restore.
    let re_start_pos = start_pos;
    wb.event(egui::Event::PointerMoved(re_start_pos));
    wb.event(egui::Event::PointerButton {
        pos: re_start_pos,
        button: egui::PointerButton::Primary,
        pressed: true,
        modifiers: egui::Modifiers::default(),
    });
    wb.run();
    wb.event(egui::Event::PointerMoved(egui::pos2(
        re_start_pos.x + 20.0,
        re_start_pos.y,
    )));
    wb.run();
    wb.event(egui::Event::PointerMoved(drag_end));
    wb.run();
    wb.event(egui::Event::PointerButton {
        pos: drag_end,
        button: egui::PointerButton::Primary,
        pressed: false,
        modifiers: egui::Modifiers::default(),
    });
    wb.run();
    assert_ne!(
        wb.state()
            .stack
            .picked_peaks
            .iter()
            .map(|p| p.ppm)
            .collect::<Vec<_>>(),
        init_peak_ppms
    );

    wb.key_press_modifiers(
        egui::Modifiers {
            command: true,
            ..Default::default()
        },
        egui::Key::Z,
    );
    wb.run();
    let after_cmd_z: Vec<f64> = wb
        .state()
        .stack
        .picked_peaks
        .iter()
        .map(|p| p.ppm)
        .collect();
    assert_eq!(
        after_cmd_z, init_peak_ppms,
        "Cmd/Ctrl+Z must restore moved peak to its original ppm"
    );
    if let Some(sel) = wb.state().stack.selected_peak_idx {
        let sel_ppm = wb.state().stack.picked_peaks[sel].ppm;
        assert!(
            (wb.state().stack.custom_ref_target_ppm - sel_ppm).abs() < 1e-6,
            "Target δ must refresh after undoing peak move (got {}, expected {})",
            wb.state().stack.custom_ref_target_ppm,
            sel_ppm
        );
    }
}

#[test]
fn test_blank_small_molecule_starter_renders_3_frames_without_panic() {
    use nmr_core::session::WorkbenchSessionState;
    use nmr_gui::project_bridge::{apply_project_to_workbench, hydrate_builtin_starting_point};

    let proj = hydrate_builtin_starting_point("blank-small-molecule")
        .expect("hydrate blank-small-molecule starter");
    let mut session = WorkbenchSessionState::default();
    let mut stack = Stack1dState::default();
    let mut octet = ChemDrawPanel::new();
    let summary = apply_project_to_workbench(&proj, &mut session, &mut stack, &mut octet)
        .expect("apply blank-small-molecule starter");
    assert!(summary.restored_small_molecule);
    assert!(stack.traces.is_empty());

    struct BlankState {
        stack: Stack1dState,
        octet: ChemDrawPanel,
    }
    let mut harness = egui_kittest::Harness::builder()
        .with_size(egui::vec2(1280.0, 760.0))
        .allow_missing_glyphs()
        .with_accessibility_check(false)
        .build_ui_state(
            |ui, st: &mut BlankState| {
                render_small_molecule_3zone_workbench(ui, &mut st.stack, &mut st.octet);
            },
            BlankState { stack, octet },
        );
    for _ in 0..3 {
        harness.run();
    }
    assert!(harness.state().stack.traces.is_empty());
}

#[test]
fn m1_m3_workbench_1h_13c_switcher_and_predicted_13c_label() {
    use egui_kittest::kittest::Queryable;
    use nmr_core::session::WorkbenchSessionState;
    use nmr_gui::project_bridge::{apply_project_to_workbench, hydrate_builtin_starting_point};

    let proj = hydrate_builtin_starting_point("small-mol-ethyl-2-acetoxybenzoate")
        .expect("hydrate ethyl starter");
    let mut session = WorkbenchSessionState::default();
    let mut stack = Stack1dState::default();
    let mut octet = ChemDrawPanel::new();
    apply_project_to_workbench(&proj, &mut session, &mut stack, &mut octet)
        .expect("apply ethyl starter");

    assert!(
        stack.traces.len() >= 2,
        "ethyl starter must have both 1H and 13C traces"
    );

    struct WbState {
        stack: Stack1dState,
        octet: ChemDrawPanel,
    }
    let mut harness = egui_kittest::Harness::builder()
        .with_size(egui::vec2(1280.0, 760.0))
        .allow_missing_glyphs()
        .with_accessibility_check(false)
        .build_ui_state(
            |ui, st: &mut WbState| {
                render_small_molecule_3zone_workbench(ui, &mut st.stack, &mut st.octet);
            },
            WbState { stack, octet },
        );
    harness.run();

    // Both [1H] and [13C] pills must be present in the Workbench toolbar.
    harness.get_by_label("1H");
    let btn_13c = harness.get_by_label("13C");
    btn_13c.click();
    harness.run();

    assert!(
        harness.state().stack.active_trace_is_13c(),
        "clicking [13C] must activate the 13C trace"
    );
    assert!(
        harness.state().stack.active_trace_is_predicted(),
        "ethyl starter 13C trace must be marked predicted"
    );
    harness.get_by_label("Predicted 13C");
    assert!(
        harness.query_by_label("Fitted").is_none(),
        "1H 'Fitted' checkbox must be hidden on 13C"
    );
    assert!(
        harness.query_by_label("Residual").is_none(),
        "1H 'Residual' checkbox must be hidden on 13C"
    );
}

#[test]
fn c2_workbench_1h_13c_roundtrip_preserves_peaks_visibility_and_diagnostics() {
    use egui_kittest::kittest::Queryable;
    use nmr_core::session::WorkbenchSessionState;
    use nmr_gui::project_bridge::{apply_project_to_workbench, hydrate_builtin_starting_point};

    let proj = hydrate_builtin_starting_point("small-mol-ethyl-2-acetoxybenzoate")
        .expect("hydrate ethyl starter");
    let mut session = WorkbenchSessionState::default();
    let mut stack = Stack1dState::default();
    let mut octet = ChemDrawPanel::new();
    apply_project_to_workbench(&proj, &mut session, &mut stack, &mut octet)
        .expect("apply ethyl starter");

    let idx_1h = stack
        .traces
        .iter()
        .position(|t| nmr_gui::workbook::trace_1d_nucleus(t) == "1H")
        .expect("1H trace");
    let idx_13c = stack
        .traces
        .iter()
        .position(|t| nmr_gui::workbook::trace_1d_nucleus(t) == "13C")
        .expect("13C trace");

    let initial_1h_peaks: Vec<f64> = stack.picked_peaks.iter().map(|p| p.ppm).collect();
    assert!(!initial_1h_peaks.is_empty(), "initial 1H peaks must exist");

    struct WbState {
        stack: Stack1dState,
        octet: ChemDrawPanel,
    }
    let mut harness = egui_kittest::Harness::builder()
        .with_size(egui::vec2(1280.0, 760.0))
        .allow_missing_glyphs()
        .with_accessibility_check(false)
        .build_ui_state(
            |ui, st: &mut WbState| {
                render_small_molecule_3zone_workbench(ui, &mut st.stack, &mut st.octet);
            },
            WbState { stack, octet },
        );
    harness.run();

    // 1H -> 13C
    harness.get_by_label("13C").click();
    harness.run();
    let c13_peaks_first: Vec<f64> = harness
        .state()
        .stack
        .picked_peaks
        .iter()
        .map(|p| p.ppm)
        .collect();
    assert!(
        harness.state().stack.traces[idx_13c].visible,
        "13C trace must be visible on 13C page"
    );
    assert!(
        !harness.state().stack.traces[idx_1h].visible,
        "1H trace must be hidden on 13C page"
    );
    assert!(
        !c13_peaks_first.is_empty(),
        "13C page must have its own picked peaks"
    );
    let c13_max = c13_peaks_first.iter().copied().fold(f64::MIN, f64::max);
    assert!(
        c13_max > 12.0,
        "13C peaks must span > 12 ppm, got max={c13_max}"
    );
    assert_ne!(
        c13_peaks_first.len(),
        initial_1h_peaks.len(),
        "13C peaks must not reuse 1H peak list"
    );
    assert!(
        harness.query_by_label("H Count (Exp/Meas):").is_none(),
        "proton-count Fit Diagnostics row must be hidden on 13C"
    );

    // 13C -> 1H
    harness.get_by_label("1H").click();
    harness.run();
    let h1_peaks_back: Vec<f64> = harness
        .state()
        .stack
        .picked_peaks
        .iter()
        .map(|p| p.ppm)
        .collect();
    assert!(
        harness.state().stack.traces[idx_1h].visible,
        "1H trace must be visible back on 1H page"
    );
    assert!(
        !harness.state().stack.traces[idx_13c].visible,
        "13C trace must be hidden back on 1H page"
    );
    assert_eq!(
        h1_peaks_back, initial_1h_peaks,
        "1H peaks must survive round-trip untouched"
    );

    // 1H -> 13C again
    harness.get_by_label("13C").click();
    harness.run();
    let c13_peaks_second: Vec<f64> = harness
        .state()
        .stack
        .picked_peaks
        .iter()
        .map(|p| p.ppm)
        .collect();
    assert_eq!(
        c13_peaks_second, c13_peaks_first,
        "13C peaks must remain intact after 1H -> 13C -> 1H -> 13C round-trip"
    );
}

#[test]
fn c3_nucleus_matched_predicted_overlay_canvas_and_svg() {
    use nmr_core::nmr1d::{Experiment1DKind, Spectrum1D};
    use nmr_core::spectrum::AxisPpm;

    let make_spec = |exp: Experiment1DKind,
                     label: &str,
                     first_ppm: f64,
                     step_ppm: f64,
                     apex: f64,
                     mhz: f64|
     -> Spectrum1D {
        let n = 512usize;
        let real = (0..n)
            .map(|i| {
                let p = first_ppm + (i as f64) * step_ppm;
                (-0.5 * ((p - apex) / 1.0).powi(2)).exp()
            })
            .collect();
        Spectrum1D {
            name: label.to_string(),
            experiment: exp,
            axis: AxisPpm {
                label: label.to_string(),
                size: n,
                first_ppm,
                step_ppm,
                obs_mhz: mhz,
            },
            real,
            imag: None,
            solvent: Some("CDCl3".to_string()),
            temperature_k: None,
            phase_applied: (0.0, 0.0, 0.5),
            applied_reference_shift_ppm: None,
            processing_warnings: Vec::new(),
        }
    };

    let meas_13c = make_spec(
        Experiment1DKind::Carbon13Decoupled,
        "13C",
        220.0,
        -220.0 / 511.0,
        129.0,
        125.7,
    );
    let pred_13c = make_spec(
        Experiment1DKind::Carbon13Decoupled,
        "13C",
        220.0,
        -220.0 / 511.0,
        130.0,
        125.7,
    );
    let pred_1h = make_spec(
        Experiment1DKind::Proton1D,
        "1H",
        12.0,
        -12.0 / 511.0,
        7.2,
        500.0,
    );

    let mut stack = Stack1dState::default();
    stack.load_user_spectra(vec![meas_13c]);
    assert!(stack.active_trace_is_13c());

    // Matching 13C predicted overlay -> rendered in SVG export.
    stack.set_predicted_overlay(pred_13c, "Predicted 13C");
    assert!(stack.predicted_overlay_matches_active_nucleus());
    let svg_13c = stack.export_current_svg(900, 480);
    assert!(
        svg_13c.contains("stroke=\"#0d9488\""),
        "SVG export must include nucleus-matched predicted 13C overlay path"
    );

    // Mismatched 1H predicted overlay on 13C trace -> suppressed in SVG export.
    stack.set_predicted_overlay(pred_1h, "Predicted 1H");
    assert!(!stack.predicted_overlay_matches_active_nucleus());
    let svg_mismatch = stack.export_current_svg(900, 480);
    assert!(
        !svg_mismatch.contains("stroke=\"#0d9488\""),
        "SVG export must NOT draw mismatched 1H predicted overlay on 13C trace"
    );
}

#[test]
fn e1_r7_13c_guards_qm_refine_preserves_1h_fits_and_survives_save_reopen() {
    use egui_kittest::kittest::Queryable;
    use nmr_core::project::{load_project_bytes, save_project_bytes};
    use nmr_core::session::WorkbenchSessionState;
    use nmr_gui::project_bridge::{
        apply_project_to_workbench, capture_project_from_workbench, hydrate_builtin_starting_point,
        WorkbenchCaptureOptions,
    };

    let proj = hydrate_builtin_starting_point("small-mol-ethyl-2-acetoxybenzoate")
        .expect("hydrate ethyl starter");
    let mut session = WorkbenchSessionState::default();
    let mut stack = Stack1dState::default();
    let mut octet = ChemDrawPanel::new();
    apply_project_to_workbench(&proj, &mut session, &mut stack, &mut octet)
        .expect("apply ethyl starter");

    // 1H -> Refine All (QM)
    assert!(!stack.active_trace_is_13c());
    let refined_count = stack.refine_all_signals_with_qm();
    assert!(
        refined_count > 0,
        "1H Refine All (QM) must refine at least one signal"
    );

    let capture_sig_snapshot = |st: &Stack1dState| {
        st.fitted_signals
            .iter()
            .map(|s| {
                (
                    s.rms_residual,
                    s.r_squared,
                    s.signed_couplings_hz.clone(),
                    s.coupling_sign_status.clone(),
                )
            })
            .collect::<Vec<_>>()
    };

    let h1_sigs_before = capture_sig_snapshot(&stack);
    let h1_fitted_before = stack.fitted_trace_intensities.clone();
    let h1_residual_before = stack.residual_trace_intensities.clone();
    let h1_audit_before = stack.last_residual_audit.clone();
    let h1_windows_len = stack.residual_windows.len();
    assert!(!h1_fitted_before.is_empty());
    assert!(!h1_residual_before.is_empty());
    assert!(h1_audit_before.is_some());

    struct WbState {
        session: WorkbenchSessionState,
        stack: Stack1dState,
        octet: ChemDrawPanel,
    }
    let mut harness = egui_kittest::Harness::builder()
        .with_size(egui::vec2(1280.0, 760.0))
        .allow_missing_glyphs()
        .with_accessibility_check(false)
        .build_ui_state(
            |ui, st: &mut WbState| {
                render_small_molecule_3zone_workbench(ui, &mut st.stack, &mut st.octet);
            },
            WbState {
                session,
                stack,
                octet,
            },
        );
    harness.run();

    // Switch to 13C -> verify UI hides 1H Fit Diagnostics & Signal Detail and shows neutral note.
    harness.get_by_label("13C").click();
    harness.run();
    assert!(harness.state().stack.active_trace_is_13c());
    assert!(
        harness.query_by_label("Fit Diagnostics").is_none(),
        "1H Fit Diagnostics card must be hidden on 13C"
    );
    assert!(
        harness.query_by_label("H Count (Exp/Meas):").is_none(),
        "1H H Count row must be hidden on 13C"
    );
    assert!(
        harness.query_by_label("Signal Detail").is_none(),
        "1H Signal Detail card must be hidden on 13C"
    );

    // Programmatic QM refinement guards on 13C must fail closed without mutating 1H state.
    let st = &mut harness.state_mut().stack;
    assert_eq!(st.refine_all_signals_with_qm(), 0);
    assert!(st.refine_signal_with_qm(0).is_err());
    assert!(st.refine_whole_molecule_with_qm().is_err());
    st.rebuild_global_fitted_and_residual_traces();
    st.rebuild_residual_windows();
    assert_eq!(st.residual_windows.len(), h1_windows_len);

    // Verify 1H state unchanged when switching back to 1H.
    harness.get_by_label("1H").click();
    harness.run();
    assert!(!harness.state().stack.active_trace_is_13c());
    assert_eq!(capture_sig_snapshot(&harness.state().stack), h1_sigs_before);
    assert_eq!(
        harness.state().stack.fitted_trace_intensities,
        h1_fitted_before
    );
    assert_eq!(
        harness.state().stack.residual_trace_intensities,
        h1_residual_before
    );
    assert_eq!(harness.state().stack.last_residual_audit, h1_audit_before);

    // Save + reopen project and verify 1H fitted signals/traces/audit survive intact.
    let wb = harness.state();
    let captured = capture_project_from_workbench(
        &wb.session,
        &wb.stack,
        &wb.octet,
        &WorkbenchCaptureOptions::default(),
    )
    .expect("capture project after 13C roundtrip");
    let bytes = save_project_bytes(&captured).expect("save project bytes");
    let reloaded = load_project_bytes(&bytes).expect("load project bytes");
    let mut session2 = WorkbenchSessionState::default();
    let mut stack2 = Stack1dState::default();
    let mut octet2 = ChemDrawPanel::new();
    apply_project_to_workbench(&reloaded, &mut session2, &mut stack2, &mut octet2)
        .expect("reapply reloaded project");

    let h1_sigs_after = capture_sig_snapshot(&stack2);
    assert_eq!(h1_sigs_after.len(), h1_sigs_before.len());
    for (idx, (a, b)) in h1_sigs_after.iter().zip(h1_sigs_before.iter()).enumerate() {
        assert!(
            (a.0 - b.0).abs() <= 1e-12,
            "sig {idx} rms_residual changed across save/reopen: {} vs {}",
            a.0,
            b.0
        );
        assert!(
            (a.1 - b.1).abs() <= 1e-12,
            "sig {idx} r_squared changed across save/reopen: {} vs {}",
            a.1,
            b.1
        );
        assert_eq!(a.2.len(), b.2.len(), "sig {idx} couplings len mismatch");
        for (j, (ja, jb)) in a.2.iter().zip(b.2.iter()).enumerate() {
            assert!(
                (ja - jb).abs() <= 1e-12,
                "sig {idx} coupling {j} changed across save/reopen: {ja} vs {jb}"
            );
        }
        assert_eq!(a.3, b.3, "sig {idx} sign_status changed across save/reopen");
    }
    let max_fit = h1_fitted_before
        .iter()
        .copied()
        .map(f64::abs)
        .fold(1.0_f64, f64::max);
    let assert_slice_close = |got: &[f64], want: &[f64], label: &str| {
        assert_eq!(got.len(), want.len(), "{label} length mismatch");
        let tol = 1e-12 * max_fit;
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                (g - w).abs() <= tol,
                "{label}[{i}] changed across save/reopen: {g} vs {w} (tol={tol})"
            );
        }
    };
    assert_slice_close(
        &stack2.fitted_trace_intensities,
        &h1_fitted_before,
        "fitted_trace_intensities",
    );
    assert_slice_close(
        &stack2.residual_trace_intensities,
        &h1_residual_before,
        "residual_trace_intensities",
    );
    let audit_after = stack2
        .last_residual_audit
        .as_ref()
        .expect("last_residual_audit preserved across save/reopen");
    let audit_before = h1_audit_before.as_ref().expect("h1 audit");
    assert_eq!(
        audit_after.unassigned_windows.len(),
        audit_before.unassigned_windows.len()
    );
    assert_eq!(
        audit_after.fit_residual_windows.len(),
        audit_before.fit_residual_windows.len()
    );
    assert_eq!(
        audit_after.solvent_reference_windows.len(),
        audit_before.solvent_reference_windows.len()
    );
    assert!(
        (audit_after.noise_sigma - audit_before.noise_sigma).abs() <= 1e-12,
        "noise_sigma changed across save/reopen: {} vs {}",
        audit_after.noise_sigma,
        audit_before.noise_sigma
    );
}

#[test]
fn f1_r7_mismatched_overlay_pred_button_requests_active_nucleus() {
    use egui_kittest::kittest::Queryable;
    use nmr_core::nmr1d::{Experiment1DKind, Spectrum1D};
    use nmr_core::spectrum::AxisPpm;
    use nmr_gui::stack1d_panel::render_stack1d_panel;

    let make_spec = |exp: Experiment1DKind,
                     label: &str,
                     first_ppm: f64,
                     step_ppm: f64,
                     apex: f64,
                     mhz: f64|
     -> Spectrum1D {
        let n = 256usize;
        let real = (0..n)
            .map(|i| {
                let p = first_ppm + (i as f64) * step_ppm;
                (-0.5 * ((p - apex) / 1.0).powi(2)).exp()
            })
            .collect();
        Spectrum1D {
            name: label.to_string(),
            experiment: exp,
            axis: AxisPpm {
                label: label.to_string(),
                size: n,
                first_ppm,
                step_ppm,
                obs_mhz: mhz,
            },
            real,
            imag: None,
            solvent: Some("CDCl3".to_string()),
            temperature_k: None,
            phase_applied: (0.0, 0.0, 0.5),
            applied_reference_shift_ppm: None,
            processing_warnings: Vec::new(),
        }
    };

    let meas_13c = make_spec(
        Experiment1DKind::Carbon13Decoupled,
        "13C",
        220.0,
        -220.0 / 255.0,
        129.0,
        125.7,
    );
    let pred_1h = make_spec(
        Experiment1DKind::Proton1D,
        "1H",
        12.0,
        -12.0 / 255.0,
        7.2,
        500.0,
    );

    let mut stack = Stack1dState::default();
    stack.load_user_spectra(vec![meas_13c]);
    stack.predict_smiles_input = "CCO".to_string();
    stack.set_predicted_overlay(pred_1h, "Predicted 1H");
    stack.show_predicted_overlay = true;
    assert!(stack.active_trace_is_13c());
    assert!(!stack.predicted_overlay_matches_active_nucleus());

    let mut harness = egui_kittest::Harness::builder()
        .with_size(egui::vec2(1280.0, 760.0))
        .allow_missing_glyphs()
        .with_accessibility_check(false)
        .build_ui_state(
            |ui, st: &mut Stack1dState| {
                render_stack1d_panel(ui, st);
            },
            stack,
        );
    harness.run();

    harness.get_by_label("Overlay Pred").click();
    harness.run();

    assert_eq!(
        harness.state().pending_predict_1d_request,
        Some(("CCO".to_string(), true)),
        "clicking mismatched 'Overlay Pred' on a 13C trace must request a 13C prediction"
    );
    assert!(harness.state().show_predicted_overlay);
}

#[test]
fn g1_r8_predict_button_on_13c_preserves_1h_signals_qm_fits_and_dossier() {
    use egui_kittest::kittest::Queryable;
    use nmr_core::session::WorkbenchSessionState;
    use nmr_gui::project_bridge::{apply_project_to_workbench, hydrate_builtin_starting_point};

    let proj = hydrate_builtin_starting_point("small-mol-ethyl-2-acetoxybenzoate")
        .expect("hydrate ethyl starter");
    let mut session = WorkbenchSessionState::default();
    let mut stack = Stack1dState::default();
    let mut octet = ChemDrawPanel::new();
    apply_project_to_workbench(&proj, &mut session, &mut stack, &mut octet)
        .expect("apply ethyl starter");

    let refined = stack.refine_all_signals_with_qm();
    assert!(refined > 0, "expected 1H Refine All (QM) to refine signals");
    assert_eq!(stack.fitted_signals.len(), 7);
    assert!(
        stack
            .fitted_signals
            .iter()
            .any(|s| (s.center_ppm - 7.98).abs() <= 0.05),
        "expected 1H signal near 7.98 ppm before switching to 13C"
    );
    assert!(stack.fitted_signals.iter().all(|s| s.center_ppm < 20.0));

    let capture_sig_snapshot = |st: &Stack1dState| {
        st.fitted_signals
            .iter()
            .map(|s| {
                (
                    s.center_ppm,
                    s.rms_residual,
                    s.r_squared,
                    s.signed_couplings_hz.clone(),
                    s.qm_refined,
                )
            })
            .collect::<Vec<_>>()
    };
    let h1_sigs_before = capture_sig_snapshot(&stack);
    let h1_rms_before = stack
        .global_fit_rms_residual
        .expect("global_fit_rms_residual before 13C");

    struct WbState {
        stack: Stack1dState,
        octet: ChemDrawPanel,
    }
    let mut harness = egui_kittest::Harness::builder()
        .with_size(egui::vec2(1280.0, 760.0))
        .allow_missing_glyphs()
        .with_accessibility_check(false)
        .build_ui_state(
            |ui, st: &mut WbState| {
                render_small_molecule_3zone_workbench(ui, &mut st.stack, &mut st.octet);
            },
            WbState { stack, octet },
        );
    harness.run();

    harness.get_by_label("13C").click();
    harness.run();
    assert!(harness.state().stack.active_trace_is_13c());

    // Click "2. Predict" on 13C with unchanged structure: must NOT clobber 1H signals or QM fits.
    harness.get_by_label("2. Predict").click();
    harness.run();
    assert!(harness.state().stack.show_predicted_overlay);
    assert!(
        harness
            .state()
            .stack
            .predicted_overlay_matches_active_nucleus(),
        "2. Predict on 13C must produce a 13C predicted overlay"
    );
    if let Some(ov) = harness.state().stack.predicted_overlay_spectrum.as_ref() {
        assert!(
            ov.axis.obs_mhz > 90.0 && ov.axis.obs_mhz < 250.0,
            "13C predicted overlay must use converted proton Larmor MHz (got 13C obs_mhz={})",
            ov.axis.obs_mhz
        );
    }

    // Switch back to 1H and verify all 7 1H signals & QM fits are completely intact.
    harness.get_by_label("1H").click();
    harness.run();
    let st = &harness.state().stack;
    assert!(!st.active_trace_is_13c());
    assert_eq!(st.fitted_signals.len(), 7);
    assert!(
        st.fitted_signals.iter().all(|s| s.center_ppm < 20.0),
        "13C signals must never leak into 1H fitted_signals"
    );
    assert_eq!(capture_sig_snapshot(st), h1_sigs_before);
    assert!(
        (st.global_fit_rms_residual.expect("global rms after") - h1_rms_before).abs() <= 1e-12,
        "global 1H RMS must remain intact across 13C -> 2. Predict -> 1H"
    );

    let wb = harness.state_mut();
    let dossier = wb
        .stack
        .export_assignment_dossier_html(&wb.octet, Some("G1 R8 1H Dossier"))
        .expect("export HTML dossier");
    assert!(
        dossier.contains("7.98"),
        "exported 1H dossier must contain 7.98 ppm signal"
    );
    assert!(
        !dossier.contains("168.88"),
        "exported 1H dossier must not contain 13C 168.88 ppm signal"
    );
}

#[test]
fn g1_r8_structure_edit_on_13c_rebuilds_1h_signals_on_return() {
    use nmr_core::session::WorkbenchSessionState;
    use nmr_gui::project_bridge::{apply_project_to_workbench, hydrate_builtin_starting_point};

    let proj = hydrate_builtin_starting_point("small-mol-ethyl-2-acetoxybenzoate")
        .expect("hydrate ethyl starter");
    let mut session = WorkbenchSessionState::default();
    let mut stack = Stack1dState::default();
    let mut octet = ChemDrawPanel::new();
    apply_project_to_workbench(&proj, &mut session, &mut stack, &mut octet)
        .expect("apply ethyl starter");

    let refined = stack.refine_all_signals_with_qm();
    assert!(refined > 0);
    let idx_1h = stack
        .traces
        .iter()
        .position(|t| nmr_gui::workbook::trace_1d_nucleus(t) == "1H")
        .expect("1H trace");
    let idx_13c = stack
        .traces
        .iter()
        .position(|t| nmr_gui::workbook::trace_1d_nucleus(t) == "13C")
        .expect("13C trace");

    stack.activate_trace_page(idx_13c);
    assert!(stack.active_trace_is_13c());
    let prev_rev = octet.prediction_revision;
    let sprouted = (0..octet.scene.atoms.len()).any(|ai| {
        octet.selected_atoms.clear();
        octet.selected_atoms.insert(ai);
        octet.sprout_functional_group("OH")
    });
    assert!(sprouted, "expected at least one atom to accept +OH sprout");
    octet.recompute_live_analytics();
    assert_ne!(octet.prediction_revision, prev_rev);

    // Syncing on 13C after a structure edit must NOT replace 1H signals or mark revision synced.
    stack.sync_from_octet_workbench(&octet, &[]);
    assert_ne!(
        stack.last_synced_octet_revision, octet.prediction_revision,
        "last_synced_octet_revision must remain unsynced on 13C so returning to 1H rebuilds"
    );
    assert!(
        stack.fitted_signals.iter().all(|s| s.center_ppm < 20.0),
        "13C sync after structure edit must preserve 1H signals"
    );

    // Returning to 1H immediately rebuilds 1H fitted_signals from 1H detected_multiplets against edited structure.
    stack.activate_trace_page(idx_1h);
    stack.sync_from_octet_workbench(&octet, &[]);
    assert_eq!(stack.last_synced_octet_revision, octet.prediction_revision);
    assert!(!stack.fitted_signals.is_empty());
    assert!(
        stack.fitted_signals.iter().all(|s| s.center_ppm < 20.0),
        "returning to 1H after structure edit must rebuild 1H signals (not 13C 168.88 ppm)"
    );
    assert!(stack
        .fitted_signals
        .iter()
        .any(|s| (s.center_ppm - 7.98).abs() <= 0.05));
}

#[test]
fn g1_r8_13c_only_session_sync_still_populates_signals() {
    let mut octet = ChemDrawPanel::new();
    octet.load_ethyl_2_acetoxybenzoate_demo();
    octet.recompute_live_analytics();

    let n = 512usize;
    let first_ppm = 220.0_f64;
    let step_ppm = -220.0 / (n as f64 - 1.0);
    let real: Vec<f64> = (0..n)
        .map(|i| {
            let p = first_ppm + (i as f64) * step_ppm;
            let p1 = 100.0 * (-0.5 * ((p - 168.88) / 0.25).powi(2)).exp();
            let p2 = 80.0 * (-0.5 * ((p - 129.50) / 0.25).powi(2)).exp();
            p1 + p2
        })
        .collect();
    let spec_13c = Spectrum1D::new(
        "13C Only",
        Experiment1DKind::Carbon13Decoupled,
        AxisPpm {
            label: "13C".to_string(),
            size: n,
            first_ppm,
            step_ppm,
            obs_mhz: 125.7,
        },
        real,
        None,
    );
    let mut stack =
        Stack1dState::with_traces(vec![Trace1d::from_spectrum1d("c13_only", 0.0, spec_13c)]);
    assert!(stack.active_trace_is_13c());
    stack.refresh_active_trace_peaks_and_multiplets();
    stack.analyze_active_trace_multiplets();
    stack.sync_from_octet_workbench(&octet, &[]);

    assert!(
        !stack.fitted_signals.is_empty(),
        "13C-only session must still populate fitted_signals on sync"
    );
    assert_eq!(stack.last_synced_octet_revision, octet.prediction_revision);
}

#[test]
fn g2_r8_save_reopen_on_13c_rebuilds_1h_fit_and_residual_on_return() {
    use nmr_core::project::{load_project_bytes, save_project_bytes};
    use nmr_core::session::WorkbenchSessionState;
    use nmr_gui::project_bridge::{
        apply_project_to_workbench, capture_project_from_workbench, hydrate_builtin_starting_point,
        WorkbenchCaptureOptions,
    };

    let proj = hydrate_builtin_starting_point("small-mol-ethyl-2-acetoxybenzoate")
        .expect("hydrate ethyl starter");
    let mut session = WorkbenchSessionState::default();
    let mut stack = Stack1dState::default();
    let mut octet = ChemDrawPanel::new();
    apply_project_to_workbench(&proj, &mut session, &mut stack, &mut octet)
        .expect("apply ethyl starter");

    let refined = stack.refine_all_signals_with_qm();
    assert!(refined > 0);
    let h1_fitted_len = stack.fitted_trace_ppm.len();
    let h1_rms = stack
        .global_fit_rms_residual
        .expect("pre-save 1H global RMS");
    let h1_noise_sigma = stack
        .last_residual_audit
        .as_ref()
        .expect("pre-save 1H audit")
        .noise_sigma;
    assert!(h1_fitted_len > 0);

    let idx_1h = stack
        .traces
        .iter()
        .position(|t| nmr_gui::workbook::trace_1d_nucleus(t) == "1H")
        .expect("1H trace");
    let idx_13c = stack
        .traces
        .iter()
        .position(|t| nmr_gui::workbook::trace_1d_nucleus(t) == "13C")
        .expect("13C trace");

    stack.activate_trace_page(idx_13c);
    let captured = capture_project_from_workbench(
        &session,
        &stack,
        &octet,
        &WorkbenchCaptureOptions::default(),
    )
    .expect("capture on 13C");
    let bytes = save_project_bytes(&captured).expect("save bytes");
    let reloaded = load_project_bytes(&bytes).expect("load bytes");

    let mut session2 = WorkbenchSessionState::default();
    let mut stack2 = Stack1dState::default();
    let mut octet2 = ChemDrawPanel::new();
    apply_project_to_workbench(&reloaded, &mut session2, &mut stack2, &mut octet2)
        .expect("reapply project saved on 13C");
    assert!(stack2.active_trace_is_13c());

    // Switch back to 1H -> global fit & residual curves + audit must rebuild cleanly.
    stack2.activate_trace_page(idx_1h);
    assert!(!stack2.active_trace_is_13c());
    assert_eq!(stack2.fitted_trace_ppm.len(), h1_fitted_len);
    assert!(!stack2.fitted_trace_is_13c);
    assert_eq!(
        stack2.residual_trace_intensities.len(),
        stack2.fitted_trace_ppm.len()
    );
    let restored_rms = stack2
        .global_fit_rms_residual
        .expect("rebuilt 1H global RMS after reopen");
    assert!(
        (restored_rms - h1_rms).abs() <= 1e-6,
        "1H global RMS after save/reopen on 13C must match pre-save ({h1_rms}), got {restored_rms}"
    );
    let restored_sigma = stack2
        .last_residual_audit
        .as_ref()
        .expect("rebuilt 1H residual audit")
        .noise_sigma;
    assert!((restored_sigma - h1_noise_sigma).abs() <= 1e-6);
}

#[test]
fn g3_r8_signals_row_and_lasso_chip_refine_disabled_on_13c() {
    use egui_kittest::kittest::{NodeT, Queryable};
    use nmr_core::session::WorkbenchSessionState;
    use nmr_gui::project_bridge::{apply_project_to_workbench, hydrate_builtin_starting_point};
    use nmr_gui::stack1d_panel::UiRegionMultipletSummary;

    let proj = hydrate_builtin_starting_point("small-mol-ethyl-2-acetoxybenzoate")
        .expect("hydrate ethyl starter");
    let mut session = WorkbenchSessionState::default();
    let mut stack = Stack1dState::default();
    let mut octet = ChemDrawPanel::new();
    apply_project_to_workbench(&proj, &mut session, &mut stack, &mut octet)
        .expect("apply ethyl starter");

    assert!(!stack.fitted_signals.is_empty());
    let first_sig = stack.fitted_signals[0].clone();
    stack.bottom_drawer_open = true;
    stack.selected_inspector_tab = InspectorTab1d::Signals;
    stack.active_region_selection = Some(UiRegionSelection {
        experiment: ExperimentKind::H1,
        experiment_label: "1H 1D".to_string(),
        lo_ppm: first_sig.lo_ppm,
        hi_ppm: first_sig.hi_ppm,
        f1_lo_ppm: None,
        f1_hi_ppm: None,
        point_count: 64,
        rms_residual: Some(first_sig.rms_residual),
        max_abs_residual: Some(first_sig.rms_residual),
        nearby_peaks: Vec::new(),
        fitted_multiplets: vec![UiRegionMultipletSummary {
            label: first_sig.atom_label.clone(),
            center_ppm: first_sig.center_ppm,
            multiplicity: first_sig.multiplicity.clone(),
            couplings_hz: first_sig.signed_couplings_hz.clone(),
            fwhm_hz: Some(first_sig.fwhm_hz),
            rms_residual: Some(first_sig.rms_residual),
            r_squared: Some(first_sig.r_squared),
            integral: Some(first_sig.integral),
            fit_model: Some(first_sig.fit_model),
        }],
        linked_observation_ids: Vec::new(),
        linked_resonance_ids: Vec::new(),
        linked_target_ids: Vec::new(),
        linked_alternative_set_ids: Vec::new(),
        summary_markdown: None,
    });

    struct WbState {
        stack: Stack1dState,
        octet: ChemDrawPanel,
    }
    let mut harness = egui_kittest::Harness::builder()
        .with_size(egui::vec2(1280.0, 900.0))
        .allow_missing_glyphs()
        .with_accessibility_check(false)
        .build_ui_state(
            |ui, st: &mut WbState| {
                render_small_molecule_3zone_workbench(ui, &mut st.stack, &mut st.octet);
            },
            WbState { stack, octet },
        );
    harness.run();

    // Ensure drawer is open on 1H and Refine buttons are enabled.
    harness.state_mut().stack.bottom_drawer_open = true;
    harness.run();
    let h1_refine_nodes: Vec<_> = harness.query_all_by_label("Refine").collect();
    assert!(
        h1_refine_nodes.len() >= 2,
        "expected lasso-chip + per-row Signals Refine buttons on 1H, got {}",
        h1_refine_nodes.len()
    );
    assert!(
        h1_refine_nodes
            .iter()
            .all(|n| !n.accesskit_node().is_disabled()),
        "all Refine buttons must be enabled on 1H"
    );

    // Switch to 13C -> every Refine button (lasso chip + per-row Signals) must be disabled.
    harness.get_by_label("13C").click();
    harness.run();
    assert!(harness.state().stack.active_trace_is_13c());
    let c13_refine_nodes: Vec<_> = harness.query_all_by_label("Refine").collect();
    assert!(
        c13_refine_nodes.len() >= 2,
        "expected lasso-chip + per-row Signals Refine buttons visible (disabled) on 13C, got {}",
        c13_refine_nodes.len()
    );
    for (idx, node) in c13_refine_nodes.iter().enumerate() {
        assert!(
            node.accesskit_node().is_disabled(),
            "Refine button #{idx} must be disabled on 13C"
        );
    }
}

#[test]
fn g1_r8_predict_button_recomputes_immediately_when_debounce_pending() {
    use egui_kittest::kittest::Queryable;
    use nmr_core::session::WorkbenchSessionState;
    use nmr_gui::project_bridge::{apply_project_to_workbench, hydrate_builtin_starting_point};

    let proj = hydrate_builtin_starting_point("small-mol-ethyl-2-acetoxybenzoate")
        .expect("hydrate ethyl starter");
    let mut session = WorkbenchSessionState::default();
    let mut stack = Stack1dState::default();
    let mut octet = ChemDrawPanel::new();
    apply_project_to_workbench(&proj, &mut session, &mut stack, &mut octet)
        .expect("apply ethyl starter");
    octet.set_backend_adapter(Box::new(TestOctetAnalytBackend));
    octet.recompute_live_analytics();

    assert!(!octet.cached_1h.is_empty());
    assert!(!octet.cached_13c.is_empty());
    let prev_rev = octet.prediction_revision;
    let prev_1h = octet.cached_1h.clone();

    struct WbState {
        stack: Stack1dState,
        octet: ChemDrawPanel,
    }
    let mut harness = egui_kittest::Harness::builder()
        .with_size(egui::vec2(1280.0, 760.0))
        .allow_missing_glyphs()
        .with_accessibility_check(false)
        .build_ui_state(
            |ui, st: &mut WbState| {
                render_small_molecule_3zone_workbench(ui, &mut st.stack, &mut st.octet);
            },
            WbState { stack, octet },
        );
    harness.run();

    // Perform a debounced edit without clearing cached_1h/cached_13c or ticking debounce.
    {
        let oct = &mut harness.state_mut().octet;
        let idx = oct
            .scene
            .atoms
            .iter()
            .position(|a| a.label == "C")
            .expect("carbon atom");
        oct.scene.atoms[idx].label = "N".to_string();
        oct.scene.atoms[idx].text = None;
        oct.scene.atoms[idx].show_carbon = false;
        oct.mark_structure_or_solvent_edited(1.0);
        assert!(oct.is_prediction_debounce_pending());
        assert!(oct.is_prediction_stale());
        assert!(
            !oct.cached_1h.is_empty(),
            "mark_structure_or_solvent_edited keeps pre-edit cache until recompute"
        );
    }

    // Clicking "2. Predict" within the debounce window must recompute immediately.
    harness.get_by_label("2. Predict").click();
    harness.run();

    let oct = &harness.state().octet;
    assert!(!oct.is_prediction_debounce_pending());
    assert!(!oct.is_prediction_stale());
    assert!(
        oct.prediction_revision > prev_rev,
        "2. Predict must bump prediction_revision when debounce/dirty is pending"
    );
    assert_ne!(
        oct.cached_1h, prev_1h,
        "2. Predict must recompute fresh predictions instead of serving stale pre-edit cache"
    );
}

fn synthetic_six_peak_ibu_1h() -> Spectrum1D {
    let n = 4096usize;
    let first_ppm = 10.0_f64;
    let step_ppm = -10.5 / (n as f64 - 1.0);
    let peaks = [
        (7.20, 1.0),
        (7.10, 1.0),
        (3.70, 0.8),
        (2.45, 0.9),
        (1.85, 0.6),
        (0.90, 1.4),
    ];
    let gamma = 0.008_f64;
    let real: Vec<f64> = (0..n)
        .map(|i| {
            let p = first_ppm + (i as f64) * step_ppm;
            peaks
                .iter()
                .map(|&(center, amp)| {
                    let dx = (p - center) / gamma;
                    100.0 * amp / (1.0 + dx * dx)
                })
                .sum()
        })
        .collect();
    Spectrum1D::new(
        "ibu_1h",
        Experiment1DKind::Proton1D,
        AxisPpm {
            label: "1H".to_string(),
            size: n,
            first_ppm,
            step_ppm,
            obs_mhz: 500.0,
        },
        real,
        None,
    )
}

#[test]
fn h1_r9_fresh_launch_load_user_1h_replaces_stale_signals_and_dossier() {
    use egui_kittest::kittest::Queryable;

    let mut octet = ChemDrawPanel::new();
    octet.recompute_live_analytics();
    let mut stack = Stack1dState::default();
    stack.load_user_spectra(vec![synthetic_six_peak_ibu_1h()]);
    let expected_id = stack
        .active_trace_id()
        .expect("active user trace")
        .to_string();

    // Sync immediately after loading onto fresh launch state.
    stack.sync_from_octet_workbench(&octet, &[]);
    assert_eq!(
        stack.fitted_signals_trace_id.as_deref(),
        Some(expected_id.as_str())
    );
    let expected_peaks = [7.20, 7.10, 3.70, 2.45, 1.85, 0.90];
    assert_eq!(
        stack.fitted_signals.len(),
        expected_peaks.len(),
        "expected 6 loaded 1H signals, got {:?}",
        stack
            .fitted_signals
            .iter()
            .map(|s| s.center_ppm)
            .collect::<Vec<_>>()
    );
    for &p in &expected_peaks {
        assert!(
            stack
                .fitted_signals
                .iter()
                .any(|s| (s.center_ppm - p).abs() <= 0.04),
            "missing expected loaded peak near {p:.2} ppm in {:?}",
            stack
                .fitted_signals
                .iter()
                .map(|s| s.center_ppm)
                .collect::<Vec<_>>()
        );
    }
    assert!(
        stack
            .fitted_signals
            .iter()
            .all(|s| (s.center_ppm - 7.98).abs() > 0.08 && (s.center_ppm - 4.34).abs() > 0.08),
        "stale ethyl starter peaks (7.98/4.34) must not appear after loading ibu_1h"
    );

    // Verify through 2. Predict UI button as well.
    struct WbState {
        stack: Stack1dState,
        octet: ChemDrawPanel,
    }
    let mut harness = egui_kittest::Harness::builder()
        .with_size(egui::vec2(1280.0, 760.0))
        .allow_missing_glyphs()
        .with_accessibility_check(false)
        .build_ui_state(
            |ui, st: &mut WbState| {
                render_small_molecule_3zone_workbench(ui, &mut st.stack, &mut st.octet);
            },
            WbState { stack, octet },
        );
    harness.run();
    harness.get_by_label("2. Predict").click();
    harness.run();

    let st = harness.state();
    assert_eq!(st.stack.fitted_signals.len(), 6);
    assert_eq!(
        st.stack.fitted_signals_trace_id.as_deref(),
        Some(expected_id.as_str())
    );
    assert!(st
        .stack
        .fitted_signals
        .iter()
        .all(|s| (s.center_ppm - 7.98).abs() > 0.08 && (s.center_ppm - 4.34).abs() > 0.08));

    let st_mut = harness.state_mut();
    let dossier = st_mut
        .stack
        .build_assignment_dossier_input(&st_mut.octet, Some("H1 R9 Fresh ibu_1h"));
    assert_eq!(dossier.multiplets.len(), 6);
    for &p in &expected_peaks {
        assert!(
            dossier
                .multiplets
                .iter()
                .any(|m| (m.center_ppm() - p).abs() <= 0.04),
            "dossier missing expected peak near {p:.2} ppm"
        );
    }
    assert!(
        dossier
            .multiplets
            .iter()
            .all(|m| (m.center_ppm() - 7.98).abs() > 0.08 && (m.center_ppm() - 4.34).abs() > 0.08),
        "dossier multiplets must not contain 7.98 or 4.34 ppm"
    );
    let html = st_mut
        .stack
        .export_assignment_dossier_html(&st_mut.octet, Some("H1 R9 Fresh ibu_1h"))
        .expect("export dossier HTML");
    assert!(html.contains("3.70"), "dossier must contain 3.70 ppm");
    assert!(html.contains("1.85"), "dossier must contain 1.85 ppm");
    assert!(
        !html.contains(">7.98") && !html.contains("7.98 ppm") && !html.contains("7.980"),
        "dossier HTML must not report a 7.98 ppm signal"
    );
    assert!(
        !html.contains(">4.34") && !html.contains("4.34 ppm") && !html.contains("4.340"),
        "dossier HTML must not report a 4.34 ppm signal"
    );
}

#[test]
fn h1_r9_ethyl_starter_load_user_1h_replaces_starter_signals_and_dossier() {
    use egui_kittest::kittest::Queryable;
    use nmr_core::session::WorkbenchSessionState;
    use nmr_gui::project_bridge::{apply_project_to_workbench, hydrate_builtin_starting_point};

    let proj = hydrate_builtin_starting_point("small-mol-ethyl-2-acetoxybenzoate")
        .expect("hydrate ethyl starter");
    let mut session = WorkbenchSessionState::default();
    let mut stack = Stack1dState::default();
    let mut octet = ChemDrawPanel::new();
    apply_project_to_workbench(&proj, &mut session, &mut stack, &mut octet)
        .expect("apply ethyl starter");
    let old_id = stack
        .fitted_signals_trace_id
        .clone()
        .expect("ethyl starter trace ownership inferred");
    assert!(
        stack
            .fitted_signals
            .iter()
            .any(|s| (s.center_ppm - 7.98).abs() <= 0.05),
        "precondition: ethyl starter has 7.98 ppm signal"
    );

    stack.load_user_spectra(vec![synthetic_six_peak_ibu_1h()]);
    let new_id = stack.active_trace_id().expect("new ibu_1h id").to_string();
    assert_ne!(old_id, new_id);

    // Before sync, demo signals must already be cleared if all starter traces were demo.
    if stack.traces.len() == 1 {
        assert!(stack.fitted_signals.is_empty());
        assert!(stack.fitted_signals_trace_id.is_none());
    }

    stack.sync_from_octet_workbench(&octet, &[]);
    assert_eq!(
        stack.fitted_signals_trace_id.as_deref(),
        Some(new_id.as_str())
    );
    let expected_peaks = [7.20, 7.10, 3.70, 2.45, 1.85, 0.90];
    assert_eq!(stack.fitted_signals.len(), expected_peaks.len());
    for &p in &expected_peaks {
        assert!(stack
            .fitted_signals
            .iter()
            .any(|s| (s.center_ppm - p).abs() <= 0.04));
    }
    assert!(stack
        .fitted_signals
        .iter()
        .all(|s| (s.center_ppm - 7.98).abs() > 0.08 && (s.center_ppm - 4.34).abs() > 0.08));

    struct WbState {
        stack: Stack1dState,
        octet: ChemDrawPanel,
    }
    let mut harness = egui_kittest::Harness::builder()
        .with_size(egui::vec2(1280.0, 760.0))
        .allow_missing_glyphs()
        .with_accessibility_check(false)
        .build_ui_state(
            |ui, st: &mut WbState| {
                render_small_molecule_3zone_workbench(ui, &mut st.stack, &mut st.octet);
            },
            WbState { stack, octet },
        );
    harness.run();
    harness.get_by_label("2. Predict").click();
    harness.run();

    let st_mut = harness.state_mut();
    assert_eq!(st_mut.stack.fitted_signals.len(), 6);
    assert!(st_mut
        .stack
        .fitted_signals
        .iter()
        .all(|s| (s.center_ppm - 7.98).abs() > 0.08 && (s.center_ppm - 4.34).abs() > 0.08));
    let dossier = st_mut
        .stack
        .build_assignment_dossier_input(&st_mut.octet, Some("H1 R9 Ethyl->ibu_1h"));
    assert_eq!(dossier.multiplets.len(), 6);
    for &p in &expected_peaks {
        assert!(
            dossier
                .multiplets
                .iter()
                .any(|m| (m.center_ppm() - p).abs() <= 0.04),
            "dossier missing expected peak near {p:.2} ppm"
        );
    }
    assert!(
        dossier
            .multiplets
            .iter()
            .all(|m| (m.center_ppm() - 7.98).abs() > 0.08 && (m.center_ppm() - 4.34).abs() > 0.08),
        "dossier multiplets must not contain 7.98 or 4.34 ppm"
    );
    let html = st_mut
        .stack
        .export_assignment_dossier_html(&st_mut.octet, Some("H1 R9 Ethyl->ibu_1h"))
        .expect("export dossier HTML");
    assert!(html.contains("3.70"), "dossier must contain 3.70 ppm");
    assert!(html.contains("1.85"), "dossier must contain 1.85 ppm");
    assert!(
        !html.contains(">7.98") && !html.contains("7.98 ppm") && !html.contains("7.980"),
        "dossier HTML must not report a 7.98 ppm signal"
    );
    assert!(
        !html.contains(">4.34") && !html.contains("4.34 ppm") && !html.contains("4.340"),
        "dossier HTML must not report a 4.34 ppm signal"
    );
}

#[test]
fn h1_r9_c13_first_then_load_1h_clears_168_88_and_rebuilds_1h_signals() {
    use egui_kittest::kittest::Queryable;

    let mut octet = ChemDrawPanel::new();
    octet.load_ethyl_2_acetoxybenzoate_demo();
    octet.recompute_live_analytics();

    let n = 512usize;
    let first_ppm = 220.0_f64;
    let step_ppm = -220.0 / (n as f64 - 1.0);
    let real_c13: Vec<f64> = (0..n)
        .map(|i| {
            let p = first_ppm + (i as f64) * step_ppm;
            let p1 = 100.0 * (-0.5 * ((p - 168.88) / 0.25).powi(2)).exp();
            let p2 = 80.0 * (-0.5 * ((p - 129.50) / 0.25).powi(2)).exp();
            p1 + p2
        })
        .collect();
    let spec_13c = Spectrum1D::new(
        "c13_first",
        Experiment1DKind::Carbon13Decoupled,
        AxisPpm {
            label: "13C".to_string(),
            size: n,
            first_ppm,
            step_ppm,
            obs_mhz: 125.7,
        },
        real_c13,
        None,
    );

    let mut stack = Stack1dState::default();
    stack.load_user_spectra(vec![spec_13c]);
    let c13_id = stack.active_trace_id().expect("c13 id").to_string();
    stack.sync_from_octet_workbench(&octet, &[]);
    assert_eq!(
        stack.fitted_signals_trace_id.as_deref(),
        Some(c13_id.as_str())
    );
    assert!(
        stack
            .fitted_signals
            .iter()
            .any(|s| (s.center_ppm - 168.88).abs() <= 0.5),
        "precondition: 13C-only session must contain 168.88 ppm"
    );

    // Load 1H spectrum onto the 13C-only session.
    stack.load_user_spectra(vec![synthetic_six_peak_ibu_1h()]);
    let h1_id = stack.active_trace_id().expect("h1 id").to_string();
    assert_ne!(c13_id, h1_id);
    stack.sync_from_octet_workbench(&octet, &[]);
    assert_eq!(
        stack.fitted_signals_trace_id.as_deref(),
        Some(h1_id.as_str())
    );
    assert_eq!(stack.fitted_signals.len(), 6);
    assert!(
        stack.fitted_signals.iter().all(|s| s.center_ppm < 20.0),
        "13C 168.88 ppm must be cleared after loading 1H"
    );

    struct WbState {
        stack: Stack1dState,
        octet: ChemDrawPanel,
    }
    let mut harness = egui_kittest::Harness::builder()
        .with_size(egui::vec2(1280.0, 760.0))
        .allow_missing_glyphs()
        .with_accessibility_check(false)
        .build_ui_state(
            |ui, st: &mut WbState| {
                render_small_molecule_3zone_workbench(ui, &mut st.stack, &mut st.octet);
            },
            WbState { stack, octet },
        );
    harness.run();
    harness.get_by_label("2. Predict").click();
    harness.run();

    let st = harness.state();
    assert_eq!(st.stack.fitted_signals.len(), 6);
    assert!(st.stack.fitted_signals.iter().all(|s| s.center_ppm < 20.0));
}

#[test]
fn h2_r9_dossier_from_13c_after_structure_edit_rebuilds_against_edited_structure() {
    use nmr_core::session::WorkbenchSessionState;
    use nmr_gui::project_bridge::{apply_project_to_workbench, hydrate_builtin_starting_point};

    let proj = hydrate_builtin_starting_point("small-mol-ethyl-2-acetoxybenzoate")
        .expect("hydrate ethyl starter");
    let mut session = WorkbenchSessionState::default();
    let mut stack = Stack1dState::default();
    let mut octet = ChemDrawPanel::new();
    apply_project_to_workbench(&proj, &mut session, &mut stack, &mut octet)
        .expect("apply ethyl starter");
    octet.set_backend_adapter(Box::new(TestOctetAnalytBackend));
    octet.recompute_live_analytics();
    stack.sync_from_octet_workbench(&octet, &[]);
    let refined = stack.refine_all_signals_with_qm();
    assert!(refined > 0);
    assert!(stack.fitted_signals.iter().any(|s| s.qm_refined));
    let old_formula = octet.cached_props.formula_hill.clone();

    let idx_13c = stack
        .traces
        .iter()
        .position(|t| nmr_gui::workbook::trace_1d_nucleus(t) == "13C")
        .expect("13C trace");
    stack.activate_trace_page(idx_13c);
    assert!(stack.active_trace_is_13c());

    let sprouted = (0..octet.scene.atoms.len()).any(|ai| {
        octet.selected_atoms.clear();
        octet.selected_atoms.insert(ai);
        octet.sprout_functional_group("OH")
    });
    assert!(sprouted, "expected at least one atom to accept +OH sprout");
    octet.recompute_live_analytics();
    assert_ne!(octet.cached_props.formula_hill, old_formula);
    stack.sync_from_octet_workbench(&octet, &[]);
    // Live stack on 13C still holds pre-edit QM fits until returning to 1H.
    assert!(stack.fitted_signals.iter().any(|s| s.qm_refined));

    // Export dossier directly from 13C: must rebuild against edited structure (NOT stale old QM fits).
    let dossier = stack.build_assignment_dossier_input(&octet, Some("H2 R9 13C Edited Dossier"));
    assert_eq!(
        dossier.formula.as_deref(),
        Some(octet.cached_props.formula_hill.as_str())
    );
    assert!(
        dossier
            .multiplets
            .iter()
            .all(|m| !m.notes.contains("QM lineshape refined")),
        "dossier exported from 13C after structure edit must not ship stale pre-edit QM fits"
    );
    assert!(
        dossier.spectra_1d.iter().any(|s| s.nucleus == "1H"),
        "dossier from 13C when a 1H trace exists must use the 1H trace"
    );
    // And live state on 13C remains untouched.
    assert!(stack.active_trace_is_13c());
    assert!(stack.fitted_signals.iter().any(|s| s.qm_refined));

    // Also verify debounced/stale edit (recompute NOT yet called) refreshes dossier read-only.
    let prev_formula_2 = octet.cached_props.formula_hill.clone();
    let sprouted2 = (0..octet.scene.atoms.len()).any(|ai| {
        octet.selected_atoms.clear();
        octet.selected_atoms.insert(ai);
        octet.sprout_functional_group("OH")
    });
    assert!(sprouted2, "expected second +OH sprout");
    octet.mark_structure_or_solvent_edited(2.0);
    assert!(octet.is_prediction_stale());
    let dossier_stale =
        stack.build_assignment_dossier_input(&octet, Some("H2 R9 13C Debounced Dossier"));
    assert_ne!(
        dossier_stale.formula.as_deref(),
        Some(prev_formula_2.as_str())
    );
    assert!(octet.is_prediction_stale(), "export must not mutate octet");
}

fn synthetic_1h_with_peaks(name: &str, peaks: &[(f64, f64)]) -> Spectrum1D {
    let n = 4096usize;
    let first_ppm = 10.0_f64;
    let step_ppm = -10.5 / (n as f64 - 1.0);
    let gamma = 0.008_f64;
    let real: Vec<f64> = (0..n)
        .map(|i| {
            let p = first_ppm + (i as f64) * step_ppm;
            peaks
                .iter()
                .map(|&(center, amp)| {
                    let dx = (p - center) / gamma;
                    100.0 * amp / (1.0 + dx * dx)
                })
                .sum()
        })
        .collect();
    Spectrum1D::new(
        name,
        Experiment1DKind::Proton1D,
        AxisPpm {
            label: "1H".to_string(),
            size: n,
            first_ppm,
            step_ppm,
            obs_mhz: 500.0,
        },
        real,
        None,
    )
}

fn synthetic_c13_simple(name: &str) -> Spectrum1D {
    let n = 512usize;
    let first_ppm = 220.0_f64;
    let step_ppm = -220.0 / (n as f64 - 1.0);
    let real: Vec<f64> = (0..n)
        .map(|i| {
            let p = first_ppm + (i as f64) * step_ppm;
            100.0 * (-0.5 * ((p - 168.88) / 0.25).powi(2)).exp()
                + 80.0 * (-0.5 * ((p - 129.50) / 0.25).powi(2)).exp()
        })
        .collect();
    Spectrum1D::new(
        name,
        Experiment1DKind::Carbon13Decoupled,
        AxisPpm {
            label: "13C".to_string(),
            size: n,
            first_ppm,
            step_ppm,
            obs_mhz: 125.7,
        },
        real,
        None,
    )
}

#[test]
fn i1_r10_monotonic_trace_ids_survive_remove_and_reopen() {
    use nmr_core::project::{load_project_bytes, save_project_bytes};
    use nmr_core::session::WorkbenchSessionState;
    use nmr_gui::project_bridge::{
        apply_project_to_workbench, capture_project_from_workbench, WorkbenchCaptureOptions,
    };
    use std::collections::BTreeSet;

    let mut octet = ChemDrawPanel::new();
    octet.recompute_live_analytics();
    let mut stack = Stack1dState::default();

    // Load A, load B, sync (owner = B).
    stack.load_user_spectra(vec![synthetic_1h_with_peaks(
        "spec_a",
        &[(8.10, 1.0), (6.40, 0.8), (2.10, 1.2)],
    )]);
    let a_id = stack.active_trace_id().expect("A id").to_string();
    stack.load_user_spectra(vec![synthetic_1h_with_peaks(
        "spec_b",
        &[(7.20, 1.0), (3.70, 0.9), (1.85, 0.7), (0.90, 1.3)],
    )]);
    let b_id = stack.active_trace_id().expect("B id").to_string();
    assert_ne!(a_id, b_id);
    stack.sync_from_octet_workbench(&octet, &[]);
    assert_eq!(
        stack.fitted_signals_trace_id.as_deref(),
        Some(b_id.as_str())
    );

    // Close/remove A (index 0), mirroring Remove1dPage.
    let removed = stack.traces.remove(0);
    assert_eq!(removed.id, a_id);
    let next_idx = stack.ref_trace_idx.min(stack.traces.len() - 1);
    stack.restore_or_init_trace_page_without_saving(next_idx);
    assert_eq!(stack.active_trace_id(), Some(b_id.as_str()));

    // Load C and sync: ID must NOT collide with B, owner must become C, signals must match C.
    let c_peaks = [9.30, 5.15, 2.80];
    stack.load_user_spectra(vec![synthetic_1h_with_peaks(
        "spec_c",
        &[(9.30, 1.0), (5.15, 0.9), (2.80, 1.1)],
    )]);
    let c_id = stack.active_trace_id().expect("C id").to_string();
    assert_ne!(c_id, b_id, "new trace C must not collide with surviving B");
    assert_ne!(c_id, a_id, "monotonic ID must not reuse removed A id");
    let unique_ids: BTreeSet<&str> = stack.traces.iter().map(|t| t.id.as_str()).collect();
    assert_eq!(
        unique_ids.len(),
        stack.traces.len(),
        "all trace IDs must be unique"
    );

    stack.sync_from_octet_workbench(&octet, &[]);
    assert_eq!(
        stack.fitted_signals_trace_id.as_deref(),
        Some(c_id.as_str())
    );
    assert_eq!(
        stack.fitted_signals.len(),
        c_peaks.len(),
        "expected C's 3 signals, got {:?}",
        stack
            .fitted_signals
            .iter()
            .map(|s| s.center_ppm)
            .collect::<Vec<_>>()
    );
    for &p in &c_peaks {
        assert!(
            stack
                .fitted_signals
                .iter()
                .any(|s| (s.center_ppm - p).abs() <= 0.04),
            "missing C peak near {p:.2} ppm"
        );
    }
    assert!(
        stack
            .fitted_signals
            .iter()
            .all(|s| (s.center_ppm - 7.20).abs() > 0.08 && (s.center_ppm - 3.70).abs() > 0.08),
        "stale B peaks must not remain after loading C"
    );

    // Save + reopen + close page 0 + load D -> ID must still be unique and never collide with C.
    let session = WorkbenchSessionState::default();
    let captured = capture_project_from_workbench(
        &session,
        &stack,
        &octet,
        &WorkbenchCaptureOptions::default(),
    )
    .expect("capture project");
    let bytes = save_project_bytes(&captured).expect("save bytes");
    let reloaded = load_project_bytes(&bytes).expect("load bytes");

    let mut session2 = WorkbenchSessionState::default();
    let mut stack2 = Stack1dState::default();
    let mut octet2 = ChemDrawPanel::new();
    apply_project_to_workbench(&reloaded, &mut session2, &mut stack2, &mut octet2)
        .expect("reapply project");
    assert_eq!(
        stack2.fitted_signals_trace_id.as_deref(),
        Some(c_id.as_str())
    );

    let removed2 = stack2.traces.remove(0);
    assert_eq!(removed2.id, b_id);
    let next_idx2 = stack2.ref_trace_idx.min(stack2.traces.len() - 1);
    stack2.restore_or_init_trace_page_without_saving(next_idx2);

    stack2.load_user_spectra(vec![synthetic_1h_with_peaks(
        "spec_d",
        &[(7.75, 1.0), (4.45, 0.8), (1.20, 1.1)],
    )]);
    let d_id = stack2.active_trace_id().expect("D id").to_string();
    assert_ne!(d_id, c_id, "post-reopen trace D must not collide with C");
    assert_ne!(
        d_id, b_id,
        "post-reopen trace D must not reuse removed B id"
    );
    assert_ne!(
        d_id, a_id,
        "post-reopen trace D must not reuse removed A id"
    );
    let unique_ids2: BTreeSet<&str> = stack2.traces.iter().map(|t| t.id.as_str()).collect();
    assert_eq!(
        unique_ids2.len(),
        stack2.traces.len(),
        "post-reopen trace IDs must all be unique"
    );
    stack2.sync_from_octet_workbench(&octet2, &[]);
    assert_eq!(
        stack2.fitted_signals_trace_id.as_deref(),
        Some(d_id.as_str())
    );
    assert!(
        stack2
            .fitted_signals
            .iter()
            .any(|s| (s.center_ppm - 7.75).abs() <= 0.04),
        "expected D peak near 7.75 ppm after post-reopen load"
    );
}

#[test]
fn i2_r10_preferred_1h_owner_used_for_dossier_and_workbench_switcher() {
    use egui_kittest::kittest::Queryable;

    let mut octet = ChemDrawPanel::new();
    octet.recompute_live_analytics();
    let mut stack = Stack1dState::default();

    let a_peaks = [(8.20, 1.0), (6.50, 0.8), (2.15, 1.2)];
    let b_peaks = [(7.20, 1.0), (3.70, 0.9), (1.85, 0.7), (0.90, 1.3)];
    stack.load_user_spectra(vec![synthetic_1h_with_peaks("spec_a", &a_peaks)]);
    let a_id = stack.active_trace_id().expect("A id").to_string();
    stack.load_user_spectra(vec![synthetic_1h_with_peaks("spec_b", &b_peaks)]);
    let b_id = stack.active_trace_id().expect("B id").to_string();
    let b_idx = stack.ref_trace_idx;
    stack.load_user_spectra(vec![synthetic_c13_simple("spec_c13")]);
    let idx_13c = stack.ref_trace_idx;

    // Activate B, sync, Refine All on B.
    stack.activate_trace_page(b_idx);
    assert_eq!(stack.active_trace_id(), Some(b_id.as_str()));
    stack.sync_from_octet_workbench(&octet, &[]);
    let refined = stack.refine_all_signals_with_qm();
    assert!(refined > 0, "expected B signals to QM-refine");
    assert_eq!(
        stack.fitted_signals_trace_id.as_deref(),
        Some(b_id.as_str())
    );
    assert!(stack.fitted_signals.iter().any(|s| s.qm_refined));
    assert_eq!(stack.preferred_1h_trace_idx(), Some(b_idx));

    // Switch to 13C.
    stack.activate_trace_page(idx_13c);
    assert!(stack.active_trace_is_13c());
    assert_ne!(a_id, b_id);

    // Export dossier directly from 13C: must use B's refined signals (NOT A's unrefined signals).
    let dossier = stack.build_assignment_dossier_input(&octet, Some("I2 R10 13C Dossier"));
    assert!(
        dossier
            .multiplets
            .iter()
            .any(|m| m.notes.contains("QM lineshape refined")),
        "dossier from 13C must preserve owner B's QM-refined signals"
    );
    for &(p, _) in &b_peaks {
        assert!(
            dossier
                .multiplets
                .iter()
                .any(|m| (m.center_ppm() - p).abs() <= 0.05),
            "dossier from 13C missing owner B peak near {p:.2} ppm: {:?}",
            dossier
                .multiplets
                .iter()
                .map(|m| m.center_ppm())
                .collect::<Vec<_>>()
        );
    }
    assert!(
        dossier
            .multiplets
            .iter()
            .all(|m| (m.center_ppm() - 8.20).abs() > 0.08 && (m.center_ppm() - 6.50).abs() > 0.08),
        "dossier from 13C must not pull unrefined trace A's peaks"
    );

    // Click Workbench [1H] switcher from 13C: must return to B (NOT A) with QM fits intact.
    struct WbState {
        stack: Stack1dState,
        octet: ChemDrawPanel,
    }
    stack.small_mol_3zone_mode = true;
    let mut harness = egui_kittest::Harness::builder()
        .with_size(egui::vec2(1280.0, 760.0))
        .allow_missing_glyphs()
        .with_accessibility_check(false)
        .build_ui_state(
            |ui, st: &mut WbState| {
                render_small_molecule_3zone_workbench(ui, &mut st.stack, &mut st.octet);
            },
            WbState { stack, octet },
        );
    harness.run();
    harness.get_by_label("1H").click();
    harness.run();

    let st = harness.state();
    assert_eq!(
        st.stack.active_trace_id(),
        Some(b_id.as_str()),
        "Workbench [1H] button must return to owner trace B, not first 1H trace A"
    );
    assert_eq!(
        st.stack.fitted_signals_trace_id.as_deref(),
        Some(b_id.as_str())
    );
    assert!(
        st.stack.fitted_signals.iter().any(|s| s.qm_refined),
        "returning to B via Workbench [1H] button must preserve B's QM fits"
    );
}

#[test]
fn r10_fitted_curves_match_active_trace_gates_stale_overlay() {
    let mut octet = ChemDrawPanel::new();
    octet.recompute_live_analytics();
    let mut stack = Stack1dState::default();

    stack.load_user_spectra(vec![synthetic_1h_with_peaks(
        "spec_a",
        &[(7.20, 1.0), (3.70, 0.9), (1.85, 0.7), (0.90, 1.3)],
    )]);
    let a_id = stack.active_trace_id().expect("A id").to_string();
    stack.sync_from_octet_workbench(&octet, &[]);
    let refined = stack.refine_all_signals_with_qm();
    assert!(refined > 0);
    assert!(!stack.fitted_trace_ppm.is_empty());
    assert!(stack.fitted_curves_match_active_trace());

    // Load B without calling sync_from_octet_workbench (simulating Process view):
    // A's cached fitted/residual curves must NOT match active trace B.
    stack.load_user_spectra(vec![synthetic_1h_with_peaks(
        "spec_b",
        &[(9.30, 1.0), (5.15, 0.9), (2.80, 1.1)],
    )]);
    let b_id = stack.active_trace_id().expect("B id").to_string();
    assert_ne!(a_id, b_id);
    assert_eq!(
        stack.fitted_signals_trace_id.as_deref(),
        Some(a_id.as_str())
    );
    assert!(
        !stack.fitted_curves_match_active_trace(),
        "stale fit curve from A must not draw over newly loaded 1H trace B before sync"
    );

    // After sync, B owns fitted_signals and curves match active trace again.
    stack.sync_from_octet_workbench(&octet, &[]);
    assert_eq!(
        stack.fitted_signals_trace_id.as_deref(),
        Some(b_id.as_str())
    );
    assert!(stack.fitted_curves_match_active_trace());
}

#[test]
fn r10_activate_non_owner_1h_does_not_rebuild_owner_curves_against_wrong_trace() {
    let mut octet = ChemDrawPanel::new();
    octet.recompute_live_analytics();
    let mut stack = Stack1dState::default();

    stack.load_user_spectra(vec![synthetic_1h_with_peaks(
        "spec_a",
        &[(8.20, 1.0), (6.50, 0.8), (2.15, 1.2)],
    )]);
    let a_idx = stack.ref_trace_idx;
    stack.load_user_spectra(vec![synthetic_1h_with_peaks(
        "spec_b",
        &[(7.20, 1.0), (3.70, 0.9), (1.85, 0.7), (0.90, 1.3)],
    )]);
    let b_id = stack.active_trace_id().expect("B id").to_string();
    let b_idx = stack.ref_trace_idx;

    stack.sync_from_octet_workbench(&octet, &[]);
    let refined = stack.refine_all_signals_with_qm();
    assert!(refined > 0);
    assert_eq!(
        stack.fitted_signals_trace_id.as_deref(),
        Some(b_id.as_str())
    );

    // Simulate reopened-on-13C state where curves are marked 13C/stale while B owns fitted_signals.
    stack.fitted_trace_is_13c = true;
    stack.fitted_trace_ppm.clear();
    let b_sig_before = stack.fitted_signals.clone();

    // Visiting non-owner 1H trace A must NOT rebuild B's fitted curves against A's spectrum.
    stack.activate_trace_page(a_idx);
    assert!(stack.fitted_trace_ppm.is_empty());
    assert!(!stack.fitted_curves_match_active_trace());

    // Visiting owner B rebuilds cleanly against B.
    stack.activate_trace_page(b_idx);
    assert!(!stack.fitted_trace_ppm.is_empty());
    assert!(!stack.fitted_trace_is_13c);
    assert!(stack.fitted_curves_match_active_trace());
    assert_eq!(stack.fitted_signals.len(), b_sig_before.len());
}

#[test]
fn r11_j1_non_owner_1h_blocks_all_five_mutators_and_preserves_owner_bit_identically() {
    let mut octet = ChemDrawPanel::new();
    octet.recompute_live_analytics();
    let mut stack = Stack1dState::default();

    stack.load_user_spectra(vec![synthetic_1h_with_peaks(
        "spec_a",
        &[(8.20, 1.0), (6.50, 0.8), (2.15, 1.2)],
    )]);
    let a_idx = stack.ref_trace_idx;
    stack.load_user_spectra(vec![synthetic_1h_with_peaks(
        "spec_b",
        &[(7.20, 1.0), (3.70, 0.9), (1.85, 0.7), (0.90, 1.3)],
    )]);
    let b_idx = stack.ref_trace_idx;
    let b_id = stack.active_trace_id().expect("B id").to_string();

    stack.sync_from_octet_workbench(&octet, &[]);
    let refined = stack.refine_all_signals_with_qm();
    assert!(refined > 0);
    assert_eq!(
        stack.fitted_signals_trace_id.as_deref(),
        Some(b_id.as_str())
    );
    assert!(!stack.active_trace_does_not_own_signals());
    assert_eq!(stack.signal_owner_trace_label(), Some("spec_b"));

    // Snapshot owner B's complete fit, curve, residual, audit, and dossier state.
    let b_sigs_before = stack.fitted_signals.clone();
    let b_ppm_bits: Vec<u64> = stack.fitted_trace_ppm.iter().map(|v| v.to_bits()).collect();
    let b_fit_bits: Vec<u64> = stack
        .fitted_trace_intensities
        .iter()
        .map(|v| v.to_bits())
        .collect();
    let b_res_bits: Vec<u64> = stack
        .residual_trace_intensities
        .iter()
        .map(|v| v.to_bits())
        .collect();
    let b_global_rms_bits = stack.global_fit_rms_residual.map(f64::to_bits);
    let b_global_r2_bits = stack.global_fit_r_squared.map(f64::to_bits);
    let b_windows_before = stack.residual_windows.clone();
    let b_audit_before = stack.last_residual_audit.clone();
    let b_dossier_before = stack.build_assignment_dossier_input(&octet, Some("owner_b"));

    // Activate non-owner A (without syncing) and invoke ALL 5 guarded state functions.
    stack.activate_trace_page(a_idx);
    assert!(stack.active_trace_does_not_own_signals());
    assert_eq!(stack.signal_owner_trace_label(), Some("spec_b"));

    assert_eq!(stack.refine_all_signals_with_qm(), 0);
    assert!(
        stack.status_message.contains("spec_b"),
        "expected owner label in refine_all status_message, got: {}",
        stack.status_message
    );

    let err_single = stack
        .refine_signal_with_qm(0)
        .expect_err("refine_signal_with_qm must fail on non-owner 1H trace");
    assert!(
        err_single.contains("spec_b"),
        "expected owner label in refine_signal error, got: {err_single}"
    );

    let err_whole = stack
        .refine_whole_molecule_with_qm()
        .expect_err("refine_whole_molecule_with_qm must fail on non-owner 1H trace");
    assert!(
        err_whole.contains("spec_b"),
        "expected owner label in refine_whole_molecule error, got: {err_whole}"
    );

    stack.rebuild_global_fitted_and_residual_traces();
    stack.rebuild_residual_windows();

    // All cached curves, metrics, windows, and audits must be untouched while on A.
    assert_eq!(
        stack
            .fitted_trace_ppm
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        b_ppm_bits
    );
    assert_eq!(
        stack
            .fitted_trace_intensities
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        b_fit_bits
    );
    assert_eq!(
        stack
            .residual_trace_intensities
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        b_res_bits
    );
    assert_eq!(
        stack.global_fit_rms_residual.map(f64::to_bits),
        b_global_rms_bits
    );
    assert_eq!(
        stack.global_fit_r_squared.map(f64::to_bits),
        b_global_r2_bits
    );
    assert_eq!(stack.residual_windows.len(), b_windows_before.len());
    assert_eq!(stack.last_residual_audit, b_audit_before);

    // Return to owner B: fits, curves, residual RMS/R^2, windows, audit, and dossier are bit-identical.
    stack.activate_trace_page(b_idx);
    assert!(!stack.active_trace_does_not_own_signals());
    assert_eq!(stack.fitted_signals.len(), b_sigs_before.len());
    for (i, (after, before)) in stack
        .fitted_signals
        .iter()
        .zip(b_sigs_before.iter())
        .enumerate()
    {
        assert_eq!(
            after.center_ppm.to_bits(),
            before.center_ppm.to_bits(),
            "sig {i} center_ppm drifted"
        );
        assert_eq!(
            after.rms_residual.to_bits(),
            before.rms_residual.to_bits(),
            "sig {i} rms_residual drifted"
        );
        assert_eq!(
            after.r_squared.to_bits(),
            before.r_squared.to_bits(),
            "sig {i} r_squared drifted"
        );
        assert_eq!(
            after
                .window_fitted
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            before
                .window_fitted
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "sig {i} window_fitted drifted"
        );
    }
    assert_eq!(
        stack
            .fitted_trace_ppm
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        b_ppm_bits
    );
    assert_eq!(
        stack
            .fitted_trace_intensities
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        b_fit_bits
    );
    assert_eq!(
        stack
            .residual_trace_intensities
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        b_res_bits
    );
    assert_eq!(
        stack.global_fit_rms_residual.map(f64::to_bits),
        b_global_rms_bits
    );
    assert_eq!(
        stack.global_fit_r_squared.map(f64::to_bits),
        b_global_r2_bits
    );
    assert_eq!(stack.last_residual_audit, b_audit_before);
    let b_dossier_after = stack.build_assignment_dossier_input(&octet, Some("owner_b"));
    assert_eq!(
        b_dossier_after.multiplets.len(),
        b_dossier_before.multiplets.len()
    );
    for (a, b) in b_dossier_after
        .multiplets
        .iter()
        .zip(b_dossier_before.multiplets.iter())
    {
        assert_eq!(a.label, b.label);
        assert_eq!(a.lo_ppm.to_bits(), b.lo_ppm.to_bits());
        assert_eq!(a.hi_ppm.to_bits(), b.hi_ppm.to_bits());
        assert_eq!(a.fit.rms_residual.to_bits(), b.fit.rms_residual.to_bits());
    }
    assert_eq!(
        b_dossier_after.unassigned_residuals.len(),
        b_dossier_before.unassigned_residuals.len()
    );
}

#[test]
fn r11_t4_reopen_on_non_owner_1h_leaves_curves_empty_until_owner_activated() {
    use nmr_core::project::{load_project_bytes, save_project_bytes};
    use nmr_core::session::WorkbenchSessionState;
    use nmr_gui::project_bridge::{
        apply_project_to_workbench, capture_project_from_workbench, WorkbenchCaptureOptions,
    };

    let session = WorkbenchSessionState::default();
    let mut octet = ChemDrawPanel::new();
    octet.recompute_live_analytics();
    let mut stack = Stack1dState::default();

    stack.load_user_spectra(vec![synthetic_1h_with_peaks(
        "spec_a",
        &[(8.20, 1.0), (6.50, 0.8), (2.15, 1.2)],
    )]);
    let a_idx = stack.ref_trace_idx;
    stack.load_user_spectra(vec![synthetic_1h_with_peaks(
        "spec_b",
        &[(7.20, 1.0), (3.70, 0.9), (1.85, 0.7), (0.90, 1.3)],
    )]);
    let b_idx = stack.ref_trace_idx;
    let b_id = stack.active_trace_id().expect("B id").to_string();

    stack.sync_from_octet_workbench(&octet, &[]);
    let refined = stack.refine_all_signals_with_qm();
    assert!(refined > 0);
    let b_rms_before = stack
        .global_fit_rms_residual
        .expect("owner B global RMS before save");
    let b_r2_before = stack
        .global_fit_r_squared
        .expect("owner B global R2 before save");

    // Switch to non-owner A (without syncing) and save project.
    stack.activate_trace_page(a_idx);
    assert!(stack.active_trace_does_not_own_signals());

    let captured = capture_project_from_workbench(
        &session,
        &stack,
        &octet,
        &WorkbenchCaptureOptions::default(),
    )
    .expect("capture project on non-owner A");
    let bytes = save_project_bytes(&captured).expect("save project bytes");
    let reloaded = load_project_bytes(&bytes).expect("load project bytes");

    let mut session2 = WorkbenchSessionState::default();
    let mut stack2 = Stack1dState::default();
    let mut octet2 = ChemDrawPanel::new();
    apply_project_to_workbench(&reloaded, &mut session2, &mut stack2, &mut octet2)
        .expect("reopen project saved on non-owner A");

    // Reopening on non-owner A must NOT rebuild B's curves against A.
    assert_eq!(stack2.ref_trace_idx, a_idx);
    assert_eq!(
        stack2.fitted_signals_trace_id.as_deref(),
        Some(b_id.as_str())
    );
    assert!(stack2.active_trace_does_not_own_signals());
    assert!(
        stack2.fitted_trace_ppm.is_empty(),
        "fitted_trace_ppm must stay empty when reopening on non-owner page A"
    );

    // Switching to owner B rebuilds B's curves & residuals cleanly against B.
    stack2.activate_trace_page(b_idx);
    assert!(!stack2.active_trace_does_not_own_signals());
    assert!(!stack2.fitted_trace_ppm.is_empty());
    assert!(stack2.fitted_curves_match_active_trace());
    let b_rms_after = stack2
        .global_fit_rms_residual
        .expect("owner B global RMS after reopen + switch");
    let b_r2_after = stack2
        .global_fit_r_squared
        .expect("owner B global R2 after reopen + switch");
    assert!(
        (b_rms_after - b_rms_before).abs() <= 1e-12 * b_rms_before.abs().max(1.0),
        "owner B RMS mismatch after reopen: {b_rms_after} vs {b_rms_before}"
    );
    assert!(
        (b_r2_after - b_r2_before).abs() <= 1e-12,
        "owner B R2 mismatch after reopen: {b_r2_after} vs {b_r2_before}"
    );
}

#[test]
fn r11_process_signals_drawer_uses_dark_ink_on_paper_white_in_dark_theme() {
    use nmr_gui::stack1d_panel::render_stack1d_panel;

    let ctx = egui::Context::default();
    ctx.set_visuals(egui::Visuals::dark());
    let mut stack = Stack1dState::default();
    stack.load_user_spectra(vec![synthetic_1h_with_peaks(
        "spec_a",
        &[(8.20, 1.0), (6.50, 0.8), (2.15, 1.2)],
    )]);
    stack.load_user_spectra(vec![synthetic_1h_with_peaks(
        "spec_b",
        &[(7.20, 1.0), (3.70, 0.9), (1.85, 0.7)],
    )]);
    let mut octet = ChemDrawPanel::new();
    octet.recompute_live_analytics();
    stack.sync_from_octet_workbench(&octet, &[]);
    stack.activate_trace_page(0);
    stack.paper_white_override = Some(true);
    stack.show_1d_analysis_drawer = true;
    stack.selected_inspector_tab = InspectorTab1d::Signals;

    let raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1280.0, 820.0),
        )),
        ..Default::default()
    };
    let out = run_ui_clean(&ctx, raw, |ui| {
        render_stack1d_panel(ui, &mut stack);
    });

    let mut found_header_dark = false;
    let mut found_banner = false;
    let mut found_go_to_btn = false;
    for clipped in &out.shapes {
        if let egui::Shape::Text(txt) = &clipped.shape {
            let s = txt.galley.text();
            let col = txt.fallback_color;
            let lum =
                0.2126 * (col.r() as f32) + 0.7152 * (col.g() as f32) + 0.0722 * (col.b() as f32);
            if s.contains("Shift (ppm)") && lum < 120.0 {
                found_header_dark = true;
            }
            if s.contains("Signals belong to 'spec_b'") && lum < 140.0 {
                found_banner = true;
            }
            if s.contains("Go to spec_b") && lum < 120.0 {
                found_go_to_btn = true;
            }
        }
    }
    assert!(
        found_header_dark,
        "Process Signals table column headers must render with dark ink on paper_white canvas inside dark theme"
    );
    assert!(
        found_banner,
        "Foreign-owner notice banner must render visibly with dark ink on paper_white canvas"
    );
    assert!(
        found_go_to_btn,
        "Go to <owner> button must render visibly with dark ink on paper_white canvas"
    );
}

#[test]
fn test_foreign_signal_owner_banner_text_on_13c_and_workbench() {
    use nmr_gui::stack1d_panel::foreign_signal_owner_banner_text;

    let mut st = Stack1dState::default();
    st.load_user_spectra(vec![synthetic_1h_with_peaks(
        "Sample C",
        &[(6.5, 1.0), (5.1, 0.8)],
    )]);
    st.load_user_spectra(vec![synthetic_c13_simple("Sample C 13C")]);
    st.ref_trace_idx = 0;
    st.fitted_signals_trace_id = Some(st.traces[0].id.clone());
    st.activate_trace_page(1);
    st.small_mol_3zone_mode = true;

    let msg_13c = foreign_signal_owner_banner_text(&st);
    assert!(
        msg_13c.contains("13C") && msg_13c.contains("Sample C"),
        "expected 13C banner to name nucleus and owner, got: {msg_13c}"
    );
    assert!(
        !msg_13c.to_ascii_lowercase().contains("open workbench"),
        "13C banner must not tell users to open Workbench to sync, got: {msg_13c}"
    );
}

#[test]
fn r11_workbench_open_preserves_sample_c_refined_fits() {
    use nmr_core::project::{load_project_bytes, save_project_bytes};
    use nmr_core::session::WorkbenchSessionState;
    use nmr_gui::project_bridge::{
        apply_project_to_workbench, capture_project_from_workbench, WorkbenchCaptureOptions,
    };
    use nmr_gui::stack1d_panel::render_small_molecule_3zone_workbench;

    let session = WorkbenchSessionState::default();
    let mut octet = ChemDrawPanel::new();
    octet.recompute_live_analytics();
    let mut stack = Stack1dState::default();

    stack.load_user_spectra(vec![synthetic_1h_with_peaks(
        "Ibuprofen",
        &[(7.20, 1.0), (3.70, 0.9), (1.85, 0.7), (0.90, 1.3)],
    )]);
    let ibu_idx = stack.ref_trace_idx;
    stack.load_user_spectra(vec![synthetic_1h_with_peaks(
        "Sample C",
        &[(8.20, 1.0), (6.50, 0.8), (2.15, 1.2)],
    )]);
    let c_id = stack.active_trace_id().expect("Sample C id").to_string();

    stack.sync_from_octet_workbench(&octet, &[]);
    assert!(stack.refine_all_signals_with_qm() > 0);
    let refined_before = stack.fitted_signals.clone();
    assert!(refined_before.iter().any(|s| s.qm_refined));

    // Switch to Ibuprofen (Process) and save `.ferric`.
    stack.activate_trace_page(ibu_idx);
    stack.small_mol_3zone_mode = false;
    let project = capture_project_from_workbench(
        &session,
        &stack,
        &octet,
        &WorkbenchCaptureOptions::default(),
    )
    .expect("capture project in Process on Ibuprofen");
    let bytes = save_project_bytes(&project).expect("save bytes");
    let reloaded = load_project_bytes(&bytes).expect("reload bytes");

    let mut session2 = WorkbenchSessionState::default();
    let mut stack2 = Stack1dState::default();
    let mut octet2 = ChemDrawPanel::new();
    apply_project_to_workbench(&reloaded, &mut session2, &mut stack2, &mut octet2)
        .expect("reopen project");

    // Open 3-Zone Workbench passively while Ibuprofen is still active.
    let ctx = egui::Context::default();
    let raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1440.0, 900.0),
        )),
        ..Default::default()
    };
    let _ = run_ui_clean(&ctx, raw, |ui| {
        render_small_molecule_3zone_workbench(ui, &mut stack2, &mut octet2);
    });

    assert_eq!(
        stack2.fitted_signals_trace_id.as_deref(),
        Some(c_id.as_str()),
        "opening Workbench on Ibuprofen must keep Sample C as owner"
    );
    assert_eq!(stack2.fitted_signals.len(), refined_before.len());
    assert!(
        stack2.fitted_signals.iter().any(|s| s.qm_refined),
        "opening Workbench on Ibuprofen must preserve Sample C's refined 1D fits"
    );
}

#[test]
fn r2_s1_s2_foreign_refined_guard_refreshes_metadata_and_banner_warns() {
    use nmr_core::chem_mol::layout::clean_2d;
    use nmr_core::chem_mol::parse_smiles;
    use nmr_gui::stack1d_panel::foreign_signal_owner_banner_text;

    let mut octet = ChemDrawPanel::new();
    octet.recompute_live_analytics();
    let mut stack = Stack1dState::default();

    stack.load_user_spectra(vec![synthetic_1h_with_peaks(
        "Ibuprofen",
        &[(7.20, 1.0), (3.70, 0.9), (1.85, 0.7), (0.90, 1.3)],
    )]);
    let ibu_idx = stack.ref_trace_idx;
    stack.load_user_spectra(vec![synthetic_1h_with_peaks(
        "Sample C",
        &[(8.20, 1.0), (6.50, 0.8), (2.15, 1.2)],
    )]);
    let c_id = stack.active_trace_id().expect("Sample C id").to_string();

    stack.sync_from_octet_workbench(&octet, &[]);
    assert!(stack.refine_all_signals_with_qm() > 0);
    let refined_before = stack.fitted_signals.clone();
    let old_hsqc_count = stack.cross_peaks_2d.len();

    // Switch to Ibuprofen (non-owner) and load ethanol (C2H6O, 6 H) into octet.
    stack.activate_trace_page(ibu_idx);
    let mut eth = parse_smiles("CCO").expect("ethanol smiles");
    clean_2d(&mut eth);
    octet.set_scene(nmr_core::chem_render::RenderScene::from(&eth));
    octet.recompute_live_analytics();

    stack.sync_from_octet_workbench_preserving_foreign_refined(&octet, &[]);

    // S1: proton count and HSQC preview refreshed to ethanol, while Sample C's refined fits stayed intact.
    assert_eq!(
        stack.expected_formula_protons,
        Some(6),
        "S1: expected_formula_protons must refresh to ethanol (6 H) even while guard is active"
    );
    assert!(
        stack.cross_peaks_2d.len() != old_hsqc_count || old_hsqc_count <= 3,
        "S1: HSQC cross-peaks must refresh for the new molecule"
    );
    assert_eq!(
        stack.fitted_signals_trace_id.as_deref(),
        Some(c_id.as_str()),
        "S1: Sample C must remain signal owner"
    );
    assert_eq!(stack.fitted_signals, refined_before);

    // S2: both Process and Workbench foreign-owner messages point to 2. Predict and warn about replacement.
    for in_wb in [false, true] {
        stack.small_mol_3zone_mode = in_wb;
        let msg = foreign_signal_owner_banner_text(&stack);
        assert!(
            !msg.to_ascii_lowercase().contains("open workbench"),
            "S2 (wb={in_wb}): must not say 'open Workbench': {msg}"
        );
        assert!(
            msg.contains("2. Predict") && msg.contains("replaces"),
            "S2 (wb={in_wb}): must mention '2. Predict' and warn it replaces refined fits: {msg}"
        );
    }
    let err = stack
        .refine_signal_with_qm(0)
        .expect_err("refine on non-owner must error");
    assert!(
        !err.to_ascii_lowercase().contains("open workbench")
            && err.contains("2. Predict")
            && err.contains("replaces"),
        "S2: refine error must mention '2. Predict' and replacement warning: {err}"
    );
}
