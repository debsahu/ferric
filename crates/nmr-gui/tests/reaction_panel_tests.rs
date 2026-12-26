//! Integration tests for `nmr_gui::reaction_panel`, `stack1d_panel` drift banner,
//! command-palette registration, and backward-compatible `project_bridge` snapshots (`T33.4`).

use eframe::egui;
use nmr_core::project::{load_project_bytes, save_project_bytes, ProjectKind, StorageMode};
use nmr_core::reaction_monitor::{
    synthesize_five_component_reaction, synthesize_stationary_control, KineticModelKind,
    PeakTrendKind, RoiSpec, SpeciesRole, SyntheticReactionConfig,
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
    kinetic_model_label, quick_detect_stack1d_drift, render_reaction_panel, ReactionPanelState,
    ReactionPanelTab, SpectrumDisplayMode, ALL_KINETIC_MODELS,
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

fn collect_texts_and_min_font(shapes: &[egui::epaint::ClippedShape]) -> (Vec<String>, f32) {
    let mut texts = Vec::new();
    let mut min_font = f32::INFINITY;
    fn visit(shape: &egui::Shape, texts: &mut Vec<String>, min_font: &mut f32) {
        match shape {
            egui::Shape::Text(t) => {
                let txt = t.galley.job.text.clone();
                if !txt.is_empty() {
                    texts.push(txt);
                }
                for sec in &t.galley.job.sections {
                    if sec.format.font_id.size.is_finite() && sec.format.font_id.size > 0.0 {
                        *min_font = (*min_font).min(sec.format.font_id.size);
                    }
                }
            }
            egui::Shape::Vec(children) => {
                for ch in children {
                    visit(ch, texts, min_font);
                }
            }
            _ => {}
        }
    }
    for cs in shapes {
        visit(&cs.shape, &mut texts, &mut min_font);
    }
    (texts, min_font)
}

fn run_ui_frame_out<F: FnMut(&mut egui::Ui)>(
    ctx: &egui::Context,
    w: f32,
    h: f32,
    mut f: F,
) -> Vec<egui::epaint::ClippedShape> {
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
    out.shapes
}

fn has_convex_polygon_with_tilt(shapes: &[egui::epaint::ClippedShape]) -> bool {
    fn visit(shape: &egui::Shape) -> bool {
        match shape {
            egui::Shape::Path(p) => {
                p.closed
                    && p.points.len() == 4
                    && (p.points[0].x - p.points[3].x).abs() > 1.0
                    && (p.points[0].y - p.points[3].y).abs() > 1.0
            }
            egui::Shape::Vec(children) => children.iter().any(visit),
            _ => false,
        }
    }
    shapes.iter().any(|cs| visit(&cs.shape))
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

#[test]
fn test_i2_warnings_banner_dedup_and_html_dossier() {
    let mut panel = ReactionPanelState::new();
    panel.load_demo_five_component().expect("load demo");
    // Fit a misspecified model (ConsecutiveFirstOrder on A+B->I->P) to trigger warnings.
    panel
        .fit_selected_model(KineticModelKind::ConsecutiveFirstOrder)
        .expect("misspecified consecutive fit");
    // Also inject a synthetic duplicate + XML-special warning to test dedup & escaping.
    let xml_warn = "Check <A> & \"B\" shift alignment".to_string();
    if let Some(ref mut s) = panel.series {
        s.warnings.push(xml_warn.clone());
    }
    if let Some(ref mut d) = panel.drift_report {
        d.warnings.push(xml_warn.clone());
    }

    let warnings = panel.collected_warnings();
    assert!(
        !warnings.is_empty(),
        "expected warnings on misspecified fit / injected warning"
    );
    assert_eq!(
        warnings.iter().filter(|w| *w == &xml_warn).count(),
        1,
        "collected_warnings must deduplicate repeated messages"
    );
    // Fit a clearly misspecified parametric model (ZeroOrder on A+B->I->P) to trigger lack-of-fit warning.
    panel
        .fit_selected_model(KineticModelKind::ZeroOrder)
        .expect("ZeroOrder fit on reacting mixture");
    let lof_warnings = panel.collected_warnings();
    assert!(
        lof_warnings
            .iter()
            .any(|w| w.to_ascii_lowercase().contains("lack of fit")),
        "expected lack-of-fit warning when fitting ZeroOrder to A+B->I->P demo: {lof_warnings:?}"
    );

    let ctx = egui::Context::default();
    for tab in [ReactionPanelTab::Overview, ReactionPanelTab::Kinetics] {
        panel.active_tab = tab;
        let shapes = run_ui_frame_out(&ctx, 1280.0, 900.0, |ui| {
            let _ = render_reaction_panel(ui, &mut panel, 5);
        });
        let (texts, min_font) = collect_texts_and_min_font(&shapes);
        assert!(
            texts.iter().any(|t| t.contains("Warnings (")),
            "tab {tab:?} must render Warnings banner, got {:?}",
            texts
                .iter()
                .filter(|t| t.contains("Warn"))
                .collect::<Vec<_>>()
        );
        assert!(
            min_font >= 11.0 - 1e-3,
            "tab {tab:?} violated 11px font floor: {min_font}"
        );
    }

    let html = panel.render_html_dossier();
    assert!(
        html.contains("<h2>Warnings</h2>"),
        "HTML dossier must include <h2>Warnings</h2> section"
    );
    assert!(
        html.contains("Check &lt;A&gt; &amp; &quot;B&quot; shift alignment"),
        "HTML dossier warnings must be XML-escaped"
    );
    assert!(
        html.contains("Wald 95% CI"),
        "HTML dossier must label CI column as Wald 95% CI"
    );
}

#[test]
fn test_i3_stationary_control_selects_no_reaction_and_banner() {
    assert_eq!(ALL_KINETIC_MODELS.len(), 8);
    assert!(ALL_KINETIC_MODELS.contains(&KineticModelKind::NoReaction));
    assert!(kinetic_model_label(KineticModelKind::NoReaction).contains("No Reaction"));

    let mut panel = ReactionPanelState::new();
    assert_eq!(panel.concentration_unit, "a.u.", "N1 default unit is a.u.");

    panel
        .load_demo_stationary_control()
        .expect("load stationary control");
    panel
        .recompute_kinetics()
        .expect("fit & rank all models on stationary control");
    assert_eq!(
        panel.selected_model,
        Some(KineticModelKind::NoReaction),
        "stationary control should select NoReaction null model, got {:?}",
        panel.selected_model
    );
    assert!(panel.is_stationary_or_no_reaction());

    let ctx = egui::Context::default();
    for tab in [ReactionPanelTab::Overview, ReactionPanelTab::Kinetics] {
        panel.active_tab = tab;
        let shapes = run_ui_frame_out(&ctx, 1280.0, 900.0, |ui| {
            let _ = render_reaction_panel(ui, &mut panel, 0);
        });
        let (texts, min_font) = collect_texts_and_min_font(&shapes);
        assert!(
            texts
                .iter()
                .any(|t| t.contains("No Reaction") && t.contains("Stationary")),
            "tab {tab:?} must show No Reaction / Stationary banner, got {texts:?}"
        );
        assert!(
            min_font >= 11.0 - 1e-3,
            "tab {tab:?} violated 11px font floor: {min_font}"
        );
    }
}

#[test]
fn test_i4_axes_legend_residual_header_tilted_waterfall_and_q_turn() {
    let mut panel = ReactionPanelState::new();
    panel.load_demo_five_component().expect("load demo");
    let ctx = egui::Context::default();

    // 1. Waterfall Spectra tab must draw tilt-skewed ROI parallelograms
    panel.active_tab = ReactionPanelTab::Spectra;
    panel.display_mode = SpectrumDisplayMode::Waterfall;
    panel.waterfall_tilt_px = 12.0;
    let wf_shapes = run_ui_frame_out(&ctx, 1280.0, 900.0, |ui| {
        let _ = render_reaction_panel(ui, &mut panel, 5);
    });
    assert!(
        has_convex_polygon_with_tilt(&wf_shapes),
        "Waterfall mode must render tilt-skewed parallelogram ROI bands"
    );
    let (_, wf_min_font) = collect_texts_and_min_font(&wf_shapes);
    assert!(
        wf_min_font >= 11.0 - 1e-3,
        "Waterfall min font {wf_min_font}"
    );

    // 2. Heatmap Spectra tab renders cleanly
    panel.display_mode = SpectrumDisplayMode::Heatmap;
    let hm_shapes = run_ui_frame_out(&ctx, 1280.0, 900.0, |ui| {
        let _ = render_reaction_panel(ui, &mut panel, 5);
    });
    let (_, hm_min_font) = collect_texts_and_min_font(&hm_shapes);
    assert!(hm_min_font >= 11.0 - 1e-3, "Heatmap min font {hm_min_font}");

    // 3. Kinetics tab: labelled axes (duration=1200s -> Time (min)), Conc (mM), Legend, Wald 95% CI,
    //    and residual title strictly above residual circle markers.
    panel.active_tab = ReactionPanelTab::Kinetics;
    let kin_shapes = run_ui_frame_out(&ctx, 1280.0, 1000.0, |ui| {
        let _ = render_reaction_panel(ui, &mut panel, 5);
    });
    let (kin_texts, kin_min_font) = collect_texts_and_min_font(&kin_shapes);
    assert!(
        kin_min_font >= 11.0 - 1e-3,
        "Kinetics min font {kin_min_font}"
    );
    assert!(
        kin_texts.iter().any(|t| t == "Time (min)"),
        "expected Time (min) axis label when duration > 300s"
    );
    assert!(
        kin_texts.iter().any(|t| t.contains("Conc (mM)")),
        "expected Conc (mM) axis label on 5-comp demo"
    );
    assert!(
        kin_texts.iter().any(|t| t.contains("Legend:")),
        "expected species legend on kinetics plot"
    );
    assert!(
        kin_texts.iter().any(|t| t == "Wald 95% CI"),
        "expected Wald 95% CI column header"
    );
    // Residual header title must sit above every residual dot (y_title_bottom < y_dot_top)
    let mut res_title_bottom: Option<f32> = None;
    let mut res_circle_min_y = f32::INFINITY;
    for cs in &kin_shapes {
        if let egui::Shape::Text(t) = &cs.shape {
            if t.galley.job.text.starts_with("Residuals (") {
                res_title_bottom = Some(t.pos.y + t.galley.rect.height());
            }
        }
    }
    if let Some(title_bot) = res_title_bottom {
        for cs in &kin_shapes {
            if let egui::Shape::Circle(c) = &cs.shape {
                if (c.radius - 2.4).abs() < 0.05 {
                    res_circle_min_y = res_circle_min_y.min(c.center.y - c.radius);
                }
            }
        }
        assert!(
            res_circle_min_y >= title_bot - 0.5,
            "residual data points (min_y={res_circle_min_y}) must not overlap residual title (bottom={title_bot})"
        );
    }

    // 4. Overview tab also renders labelled axes & legend
    panel.active_tab = ReactionPanelTab::Overview;
    let ov_shapes = run_ui_frame_out(&ctx, 1280.0, 1000.0, |ui| {
        let _ = render_reaction_panel(ui, &mut panel, 5);
    });
    let (ov_texts, ov_min_font) = collect_texts_and_min_font(&ov_shapes);
    assert!(
        ov_min_font >= 11.0 - 1e-3,
        "Overview min font {ov_min_font}"
    );
    assert!(ov_texts.iter().any(|t| t == "Time (min)"));
    assert!(ov_texts.iter().any(|t| t.contains("Legend:")));

    // 5. Drift Alerts displays q_turn= for RiseThenDecay / DecayThenRise (N2)
    let has_turn = panel.drift_report.as_ref().is_some_and(|d| {
        d.observations.iter().any(|o| {
            matches!(
                o.trend,
                PeakTrendKind::RiseThenDecay | PeakTrendKind::DecayThenRise
            )
        })
    });
    panel.active_tab = ReactionPanelTab::DriftAlerts;
    let dr_shapes = run_ui_frame_out(&ctx, 1280.0, 900.0, |ui| {
        let _ = render_reaction_panel(ui, &mut panel, 5);
    });
    let (dr_texts, dr_min_font) = collect_texts_and_min_font(&dr_shapes);
    assert!(
        dr_min_font >= 11.0 - 1e-3,
        "DriftAlerts min font {dr_min_font}"
    );
    assert!(dr_texts.iter().any(|t| t == "q / q_turn"));
    if has_turn {
        assert!(
            dr_texts.iter().any(|t| t.starts_with("q_turn=")),
            "expected q_turn= label on turnaround drift observation"
        );
    }

    // 6. N1: CSV import without IS reference defaults to a.u.
    let mut csv_panel = ReactionPanelState::new();
    let csv = "ppm,0,60,120,180\n5.0,1.0,0.8,0.6,0.4\n4.0,0.0,0.2,0.4,0.6\n";
    csv_panel
        .import_csv_str("unit_check", csv)
        .expect("csv import");
    assert_eq!(csv_panel.concentration_unit, "a.u.");
    if let Some(ref t) = csv_panel.trajectories {
        assert_eq!(t.concentration_unit, "a.u.");
    }
}

#[test]
fn test_compute_nice_ticks_uses_1_2_5_steps() {
    use nmr_gui::reaction_panel::compute_nice_ticks;

    let check_nice_step = |ticks: &[f64]| {
        assert!(ticks.len() >= 2, "expected >= 2 ticks, got {ticks:?}");
        for w in ticks.windows(2) {
            let step = w[1] - w[0];
            assert!(step > 0.0, "ticks must strictly increase: {ticks:?}");
            let pow = 10.0_f64.powf(step.log10().floor());
            let mantissa = step / pow;
            let ok = [1.0, 2.0, 5.0, 10.0]
                .iter()
                .any(|&m| (mantissa - m).abs() < 1e-6);
            assert!(
                ok,
                "step {step} (mantissa {mantissa}) is not 1/2/5 × 10^k in {ticks:?}"
            );
        }
    };

    check_nice_step(&compute_nice_ticks(0.0, 1.1, 5));
    check_nice_step(&compute_nice_ticks(0.0, 36.7, 5));
    check_nice_step(&compute_nice_ticks(12.3, 47.9, 5));
    check_nice_step(&compute_nice_ticks(0.0, 0.0083, 5));
    assert_eq!(compute_nice_ticks(0.0, 0.0, 5), vec![0.0]);

    // M2: narrow range 10.0..10.2 uses 2 decimals derived from tick step (no duplicate/wrong labels).
    use nmr_gui::reaction_panel::format_axis_tick_for_step;
    let narrow = compute_nice_ticks(10.0, 10.2, 5);
    let step = narrow[1] - narrow[0];
    let labels: Vec<String> = narrow
        .iter()
        .map(|&v| format_axis_tick_for_step(v, step))
        .collect();
    let unique: std::collections::BTreeSet<&str> = labels.iter().map(String::as_str).collect();
    assert_eq!(
        unique.len(),
        labels.len(),
        "M2: narrow tick labels must all be distinct: {labels:?} (step={step})"
    );
    assert!(
        labels.iter().any(|l| l == "10.05" || l == "10.15"),
        "M2: expected 2-decimal tick label for 10.0..10.2, got {labels:?}"
    );

    // M5: consistent notation across an entire axis (no mixing 5.0e-4 with 0.0010).
    use nmr_gui::reaction_panel::format_axis_ticks_consistent;
    let small_labels = format_axis_ticks_consistent(&[0.0, 0.0005, 0.0010, 0.0015], 0.0005);
    assert_eq!(
        small_labels,
        vec!["0", "0.0005", "0.0010", "0.0015"],
        "M5: axis must not mix scientific notation and fixed decimals"
    );
}
