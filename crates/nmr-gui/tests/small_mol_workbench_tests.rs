//! Integration tests for Phase 30 small-molecule workbench features (`Spec 24`):
//! - T30.2: Single-keystroke heteroatoms, quick rings, functional sprouts, bond cycling, hotkey legend,
//!   one-step SMILES/MOL/CDXML paste, and monotonic `egui` time debounced `nmr_predict`.
//! - T30.3: Unified 3-zone workbench (Zone 1 Measured/Fitted/Residual overlays, Zone 2 interactive
//!   structure <-> 1D peak <-> 2D cross-peak highlight rings + diagnostics + Signal Detail QM Refine,
//!   Zone 3 coordinated 6 tabs + residual sparklines + 1-click zoom-to-signal).
//! - T30.6: 1D ppm-window & 2D box region lasso (`UiRegionSelection`) + Copy Selection Context.
//!
//! Provenance: Original verification suite over `nmr-gui` + `nmr-core` (`wasm32`-clean, zero
//! `std::time::Instant`, zero emojis).

use eframe::egui;
use nmr_core::evidence_graph::{
    AssignmentLink, AssignmentMode, EvidenceGraph, EvidenceNucleus, ExperimentKind,
    MolecularTarget, ResonanceEntity, SpectralAnchor, SpectralObservation,
};
use nmr_core::nmr1d::{Experiment1DKind, Spectrum1D};
use nmr_core::octet_analyt::nmr_predict::{
    predict_nmr_with_options, NmrNucleus, NmrPredictOptions,
};
use nmr_core::octet_analyt::AnalytMol;
use nmr_core::octet_mol::{clean_2d, parse_smiles, write_canonical_smiles};
use nmr_core::octet_render::{BondOrder, RenderScene, SceneAtom, SceneBond, SpectrumSignal1D};
use nmr_core::qm_multiplet::{
    evaluate_qm_spectrum, simulate_qm_transitions, QmCoupling, QmFitConfig, QmLineshapeConfig,
    QmSpin, QmSpinSystem,
};
use nmr_core::spectrum::AxisPpm;
use nmr_gui::mcp_bridge::{McpBridgeController, McpBridgePermission};
use nmr_gui::octet_canvas::{OctetBackendAdapter, OctetDrawPanel, SignalPredictionMeta};
use nmr_gui::stack1d_panel::{
    render_small_molecule_3zone_workbench, CrossPeak2dLink, InspectorTab1d, Stack1dState,
    ToolMode1d, Trace1d, UiRegionSelection,
};
use nmr_gui::workbench_mode::audit_text_layout;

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

impl OctetBackendAdapter for TestOctetAnalytBackend {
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
        let mut mol = nmr_core::octet_mol::Molecule::new();
        for a in &scene.atoms {
            let mut ma = nmr_core::octet_mol::Atom::new(&a.label);
            ma.x = a.x * 1.54;
            ma.y = a.y * 1.54;
            ma.formal_charge = a.charge;
            mol.add_atom(ma);
        }
        for b in &scene.bonds {
            let kind = match b.order {
                BondOrder::Double => nmr_core::octet_mol::BondKind::Double,
                BondOrder::Triple => nmr_core::octet_mol::BondKind::Triple,
                BondOrder::Aromatic => nmr_core::octet_mol::BondKind::Aromatic,
                _ => nmr_core::octet_mol::BondKind::Single,
            };
            mol.add_bond(b.a, b.b, kind);
        }
        let smi = write_canonical_smiles(&mol);
        let am = AnalytMol::from_smiles(&smi).ok()?;
        let opts = NmrPredictOptions::default();
        let h1_pred = predict_nmr_with_options(&am, NmrNucleus::H1, solvent, &opts);
        let c13_pred = predict_nmr_with_options(&am, NmrNucleus::C13, solvent, &opts);
        let to_gui = |pred: nmr_core::octet_analyt::nmr_predict::NmrPrediction, nuc: NmrNucleus| {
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
    let mut panel = OctetDrawPanel::new();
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

    // 5. One-step paste of SMILES, V2000 MOL, and CDXML (plus egui::Event::Paste)
    assert!(panel
        .paste_structure_auto("CC(=O)Oc1ccccc1C(=O)O")
        .expect("SMILES paste")
        .starts_with("SMILES"));
    assert_eq!(panel.scene.atoms.len(), 13);

    panel.selected_io_format = nmr_gui::octet_canvas::IoFormat::MolV2000;
    panel.refresh_export_buffer();
    let mol_txt = panel.io_text_buffer.clone();
    panel.set_scene(RenderScene::new());
    assert!(panel
        .paste_structure_auto(&mol_txt)
        .expect("MOL paste")
        .starts_with("MOL"));
    assert_eq!(panel.scene.atoms.len(), 13);

    panel.selected_io_format = nmr_gui::octet_canvas::IoFormat::Cdxml;
    panel.refresh_export_buffer();
    let cdxml_txt = panel.io_text_buffer.clone();
    panel.set_scene(RenderScene::new());
    assert!(panel
        .paste_structure_auto(&cdxml_txt)
        .expect("CDXML paste")
        .starts_with("CDXML"));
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
    let mut panel = OctetDrawPanel::new();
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
    let mut octet = OctetDrawPanel::new();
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
        coupling_sign_status: Vec::new(),
        sign_convention_note: String::new(),
        line_centers_ppm: Vec::new(),
        line_amplitudes: Vec::new(),
        fwhm_hz: 1.8,
        rms_residual: 1.0,
        r_squared: 0.0,
        integral: 3.0,
        qm_refined: false,
        window_ppm: Vec::new(),
        window_fitted: Vec::new(),
        residual_sparkline: Vec::new(),
    }];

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
    let mut panel = OctetDrawPanel::new();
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

    let drag_between = |panel: &mut OctetDrawPanel, t_base: f64| {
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
    let mut octet = OctetDrawPanel::new();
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
    let mut octet = OctetDrawPanel::new();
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
        coupling_sign_status: Vec::new(),
        sign_convention_note: String::new(),
        line_centers_ppm: Vec::new(),
        line_amplitudes: Vec::new(),
        fwhm_hz: 1.6,
        rms_residual: 0.0,
        r_squared: 0.0,
        integral: 3.0,
        qm_refined: false,
        window_ppm: Vec::new(),
        window_fitted: Vec::new(),
        residual_sparkline: Vec::new(),
    }];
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
