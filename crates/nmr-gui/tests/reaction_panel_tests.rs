//! Integration tests for `nmr_gui::reaction_panel`, `stack1d_panel` drift banner,
//! command-palette registration, and backward-compatible `project_bridge` snapshots (`T33.4`).

use eframe::egui;
use nmr_core::project::{load_project_bytes, save_project_bytes, ProjectKind, StorageMode};
use nmr_core::reaction_monitor::{
    synthesize_five_component_reaction, synthesize_stationary_control, KineticModelKind, RoiSpec,
    SpeciesRole, SyntheticReactionConfig,
};
use nmr_core::session::WorkbenchSessionState;
use nmr_gui::chem_canvas::ChemDrawPanel;
use nmr_gui::command_palette::CommandPalette;
use nmr_gui::project_bridge::{
    apply_project_to_workbench, capture_project_from_workbench,
    get_project_reaction_monitor_snapshot, set_project_reaction_monitor_snapshot, SmallMolSnapshot,
    WorkbenchCaptureOptions,
};
use nmr_gui::reaction_panel::{
    quick_detect_stack1d_drift, render_reaction_panel, ReactionPanelState, ReactionPanelTab,
    SpectrumDisplayMode,
};
use nmr_gui::stack1d_panel::{render_stack1d_panel, Stack1dState, Trace1d};
use nmr_gui::workbench_mode::apply_type_scale;
use nmr_gui::workflow_bar::WorkbenchAction;

fn run_ui_frame<F: FnMut(&mut egui::Ui)>(ctx: &egui::Context, w: f32, h: f32, mut f: F) {
    let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(w, h));
    let raw = egui::RawInput {
        screen_rect: Some(rect),
        ..Default::default()
    };
    let mut out = ctx.run_ui(raw, |ui| {
        apply_type_scale(ui.ctx());
        egui::CentralPanel::default().show(ui, |ui| f(ui));
    });
    out.textures_delta.clear();
}

#[test]
fn test_demos_reacting_and_stationary_control() {
    let mut panel = ReactionPanelState::new();
    panel
        .load_demo_five_component()
        .expect("5-component demo should succeed");

    let dr = panel.drift_report.as_ref().expect("drift report");
    assert!(dr.is_reacting, "5-comp demo must flag reacting mixture");
    assert!(dr.intermediate_count >= 1 || dr.growing_count >= 1);
    assert!(panel.trajectories.is_some());
    assert!(panel.kinetic_fit.is_some());
    assert!(!panel.model_comparison.is_empty());
    let mcr = panel.mcr_result.as_ref().expect("mcr result");
    assert!(mcr.r_squared > 0.90, "MCR R2={}", mcr.r_squared);
    assert!(mcr.lof_pct < 30.0, "MCR LOF={}", mcr.lof_pct);

    let conv = panel.conversion_rows();
    assert!(conv.len() >= 4);

    // Fit a specific model manually
    panel
        .fit_selected_model(KineticModelKind::FirstOrder)
        .expect("first-order fit");
    assert_eq!(panel.selected_model, Some(KineticModelKind::FirstOrder));

    // Stationary control must report zero drift flags
    panel
        .load_demo_stationary_control()
        .expect("stationary control demo");
    let ctrl_dr = panel.drift_report.as_ref().expect("ctrl drift report");
    assert!(
        !ctrl_dr.is_reacting,
        "stationary control must not flag drift: {ctrl_dr:?}"
    );
}

#[test]
fn test_import_from_stack1d_and_drift_banner_detection() {
    let cfg = SyntheticReactionConfig {
        n_timepoints: 8,
        duration_s: 900.0,
        n_points_ppm: 256,
        noise_sigma: 0.001,
        seed: 19,
        ..SyntheticReactionConfig::default()
    };
    let (series, _) = synthesize_five_component_reaction(&cfg, 0.003, 0.002);
    let traces: Vec<Trace1d> = series
        .points
        .into_iter()
        .map(|pt| Trace1d::from_spectrum1d(format!("t_{:.0}", pt.time_s), pt.time_s, pt.spectrum))
        .collect();

    let alert = quick_detect_stack1d_drift(&traces).expect("drift alert for 8 traces");
    assert!(alert.is_reacting, "expected reacting drift: {alert:?}");
    assert!(alert.flagged_count >= 1);

    let ctrl_series = synthesize_stationary_control(&cfg);
    let ctrl_traces: Vec<Trace1d> = ctrl_series
        .points
        .into_iter()
        .map(|pt| Trace1d::from_spectrum1d(format!("c_{:.0}", pt.time_s), pt.time_s, pt.spectrum))
        .collect();
    let ctrl_alert = quick_detect_stack1d_drift(&ctrl_traces).expect("ctrl alert");
    assert!(
        !ctrl_alert.is_reacting,
        "unexpected ctrl drift: {ctrl_alert:?}"
    );

    let mut stack = Stack1dState::with_traces(traces);
    let mut panel = ReactionPanelState::new();
    let n = panel.import_from_stack1d(&stack).expect("import stack1d");
    assert_eq!(n, 8);
    assert!(panel.series.is_some());
    assert!(panel.drift_report.is_some());

    // Render stack1d_panel with 2+ traces to ensure banner renders without panic
    let ctx = egui::Context::default();
    run_ui_frame(&ctx, 1280.0, 800.0, |ui| {
        render_stack1d_panel(ui, &mut stack);
    });
}

#[test]
fn test_csv_jcamp_import_and_error_handling() {
    let mut panel = ReactionPanelState::new();
    let csv = "ppm,0,60,120,180\n\
5.0,1.0,0.8,0.6,0.4\n\
4.5,0.5,0.5,0.5,0.5\n\
4.0,0.0,0.2,0.4,0.6\n\
3.5,0.0,0.0,0.0,0.0\n";
    let n = panel.import_csv_str("csv_test", csv).expect("csv import");
    assert_eq!(n, 4);

    // Invalid CSV / NaN must return Err cleanly (never panic)
    let bad_csv = "ppm,0,60\n5.0,NaN,1.0\n4.0,0.2,0.3\n";
    assert!(panel.import_csv_str("bad_csv", bad_csv).is_err());
    assert!(panel.import_csv_str("empty", "").is_err());

    // Stacked multi-block JCAMP-DX v5.0 import
    let jdx = "\
##TITLE=rxn_t0\n\
##JCAMP-DX=5.00\n\
##DATA TYPE=NMR SPECTRUM\n\
##XUNITS=PPM\n\
##YUNITS=ARBITRARY UNITS\n\
##FIRSTX=10.0\n\
##LASTX=6.0\n\
##NPOINTS=5\n\
##TIME=0\n\
##XYDATA=(X++(Y..Y))\n\
10.0 1.0 0.5 0.2 0.1 0.0\n\
##END=\n\
##TITLE=rxn_t60\n\
##JCAMP-DX=5.00\n\
##DATA TYPE=NMR SPECTRUM\n\
##XUNITS=PPM\n\
##YUNITS=ARBITRARY UNITS\n\
##FIRSTX=10.0\n\
##LASTX=6.0\n\
##NPOINTS=5\n\
##TIME=60\n\
##XYDATA=(X++(Y..Y))\n\
10.0 0.6 0.4 0.3 0.3 0.5\n\
##END=\n";
    let n_jdx = panel
        .import_jcamp_str("jdx_test", jdx)
        .expect("jcamp import");
    assert_eq!(n_jdx, 2);

    // ROI validation rejects empty name / zero-width / non-positive protons
    assert!(panel
        .add_roi(RoiSpec {
            name: " ".to_string(),
            role: SpeciesRole::Reactant,
            lo_ppm: 1.0,
            hi_ppm: 2.0,
            proton_count: 1.0,
        })
        .is_err());
    assert!(panel
        .add_roi(RoiSpec {
            name: "bad".to_string(),
            role: SpeciesRole::Reactant,
            lo_ppm: 2.0,
            hi_ppm: 2.0,
            proton_count: 1.0,
        })
        .is_err());
}

#[test]
fn test_svg_and_html_dossier_export() {
    let mut panel = ReactionPanelState::new();
    panel.load_demo_five_component().expect("load demo");

    let svg = panel.render_svg_report();
    assert!(svg.starts_with("<svg"));
    assert!(svg.ends_with("</svg>"));
    assert!(svg.contains("FERRIC Reaction Monitoring"));
    assert!(svg.contains("AICc"));

    let html = panel.render_html_dossier();
    assert!(html.contains("<!DOCTYPE html>"));
    assert!(html.contains("<svg"));
    assert!(html.contains("Kinetic Model Comparison"));
    assert!(html.contains("Conversion &amp; Mass Balance"));
    assert!(html.contains("MCR-ALS Curve Resolution"));
}

#[test]
fn test_project_bridge_reaction_monitor_backward_compatible() {
    let session = WorkbenchSessionState::default();
    let stack = Stack1dState::with_traces(vec![Trace1d::new(
        "1h",
        "1D 1H",
        0.0,
        vec![9.0, 5.0, 1.0],
        vec![0.1, 1.0, 0.2],
    )]);
    let octet = ChemDrawPanel::new();
    let opts = WorkbenchCaptureOptions {
        project_id: "rxn-compat",
        title: "Reaction Compat",
        description: "Test backward compatibility",
        authors: vec![],
        tags: vec![],
        kind: ProjectKind::Project,
        storage_mode: StorageMode::Embedded,
        bit_groom_bits: None,
        created_utc: "2026-12-24T00:00:00Z",
        updated_utc: "2026-12-24T00:00:00Z",
        sanitize: None,
        private_notes: None,
    };

    // 1. Snapshot WITHOUT reaction_monitor omits the key and loads cleanly
    let base_proj =
        capture_project_from_workbench(&session, &stack, &octet, &opts).expect("capture base");
    let sm_val = base_proj.small_molecule.as_ref().expect("small_molecule");
    assert!(
        sm_val.get("reaction_monitor").is_none(),
        "empty reaction_monitor should be omitted"
    );
    let parsed_legacy = SmallMolSnapshot::from_json_value(sm_val).expect("parse legacy snapshot");
    assert!(parsed_legacy.reaction_monitor.is_none());
    assert!(get_project_reaction_monitor_snapshot(&base_proj).is_none());

    // 2. Snapshot WITH reaction_monitor round-trips through .ferric bytes
    let mut rxn_panel = ReactionPanelState::new();
    rxn_panel.load_demo_five_component().expect("load demo");
    let rm_json = rxn_panel
        .to_snapshot_json()
        .expect("serialize reaction monitor");

    let mut proj_with_rm = base_proj.clone();
    set_project_reaction_monitor_snapshot(&mut proj_with_rm, Some(rm_json))
        .expect("attach reaction_monitor");
    proj_with_rm.sync_manifest();

    let bytes = save_project_bytes(&proj_with_rm).expect("save .ferric");
    let loaded = load_project_bytes(&bytes).expect("load .ferric");
    let restored_val =
        get_project_reaction_monitor_snapshot(&loaded).expect("reaction_monitor preserved");
    let restored_panel =
        ReactionPanelState::from_snapshot_json(restored_val).expect("restore reaction panel");
    assert!(restored_panel.series.is_some());
    assert_eq!(restored_panel.rois.len(), rxn_panel.rois.len());
    assert!(restored_panel.drift_report.is_some());

    // Also verify apply_project_to_workbench tolerates the extra reaction_monitor key
    let mut dst_s = WorkbenchSessionState::default();
    let mut dst_st = Stack1dState::default();
    let mut dst_oc = ChemDrawPanel::new();
    apply_project_to_workbench(&loaded, &mut dst_s, &mut dst_st, &mut dst_oc)
        .expect("apply project with reaction_monitor");
}

#[test]
fn test_command_palette_finds_reaction_monitoring_studio() {
    let palette = CommandPalette::new();
    let hits = palette.search("Reaction Monitoring Studio");
    assert!(!hits.is_empty(), "expected command palette hit");
    assert_eq!(
        hits[0].command.action,
        WorkbenchAction::OpenReactionMonitoringStudio
    );
    assert_eq!(hits[0].command.title, "Reaction Monitoring Studio");
}

#[test]
fn test_headless_render_all_tabs_and_display_modes() {
    let mut panel = ReactionPanelState::new();
    panel.load_demo_five_component().expect("load demo");
    let ctx = egui::Context::default();

    for tab in ReactionPanelTab::ALL {
        panel.active_tab = tab;
        run_ui_frame(&ctx, 1280.0, 800.0, |ui| {
            let _ = render_reaction_panel(ui, &mut panel, 5);
        });
    }

    panel.active_tab = ReactionPanelTab::Spectra;
    panel.display_mode = SpectrumDisplayMode::Heatmap;
    run_ui_frame(&ctx, 1280.0, 800.0, |ui| {
        let _ = render_reaction_panel(ui, &mut panel, 5);
    });
    assert!(panel.last_canvas_rect.is_some());
}
