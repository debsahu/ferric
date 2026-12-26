//! Headless GUI consolidation, pixel-area budget, control-count budget, text clipping/overlap,
//! font-floor, zero-emoji, scientific candor, and `<= 5`-click workflow tests
//! (`UI-B1`..`UI-B11`, `21.W3:P1-12`, `21.W3:P1-15`, `21.W3:P2`).
//!
//! Provenance: original clean-room integration tests for FERRIC (`nmr-gui`).

use std::collections::BTreeSet;
use std::path::Path;

use eframe::egui;
use nmr_core::idp_propensity::PropensityConfig;
use nmr_core::nmr1d::{Experiment1DKind, Spectrum1D};
use nmr_core::nmrstar::read_star_str;
use nmr_core::picker::{
    pick_hsqc_2d, pick_triple_3d_two_pass, CorroboratedRepickConfig, PickerConfig,
};
use nmr_core::priors::Priors;
use nmr_core::solver::{
    assign_from_matrices, pair_matrix, unary_matrix, AnnealConfig, ScoreConfig,
};
use nmr_core::spectrum::AxisPpm;
use nmr_core::spinsystems::{build_spin_systems, Tolerances};
use nmr_gui::chem_canvas::{extract_active_molecule_subgraph, ChemDrawPanel};
use nmr_gui::demo_preset::{build_builtin_demo_suite, BUILTIN_DEMO_SUITE_SEED};
use nmr_gui::dosy_panel::render_dosy_panel;
use nmr_gui::integrative_af_panel::{IntegrativeAfPanel, IntegrativeStudioTab};
use nmr_gui::label_layout::count_collisions;
use nmr_gui::metabolomics_panel::MetabolomicsStudioPanel;
use nmr_gui::mol3d_viewer::Mol3dViewerPanel;
use nmr_gui::ss_ribbon_widget::{SsRibbonPanel, SsRibbonState, SsRibbonWorkspaceInput};
use nmr_gui::stack1d_panel::{
    build_clean_1h_showcase_trace, render_small_molecule_3zone_workbench, render_stack1d_panel,
    Stack1dState, Trace1d,
};
use nmr_gui::strip_tiler::{StripSpectra3D, StripTilerContext, StripTilerPanel};
use nmr_gui::workbench_mode::{
    apply_type_scale, audit_text_layout, draw_mode_switcher, draw_mode_switcher_with_rect,
    draw_sub_view_selector, primary_controls, SmallMoleculeView, WorkbenchMode,
    MAX_PRIMARY_CONTROLS_PER_MODE, MIN_CANVAS_AREA_FRACTION, MIN_FONT_PX,
};
use nmr_gui::workbook::{
    build_showcase_small_molecule_1h_trace, render_workbook_sidebar, ActiveWorkbookSelection,
    WorkbookState,
};

const SYNTH_UBQ_STR: &str = include_str!("../../../data/fixtures/synthetic_ubiquitin.str");
const UBQ_1UBQ_PDB: &str = include_str!("../../../data/fixtures/ubiquitin_1ubq_xray.pdb");

fn run_two_passes<F: FnMut(&mut egui::Ui)>(
    ctx: &egui::Context,
    width: f32,
    height: f32,
    mut ui_fn: F,
) -> egui::FullOutput {
    let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(width, height));
    for pass in 0..2 {
        let raw = egui::RawInput {
            screen_rect: Some(rect),
            ..Default::default()
        };
        let mut out = ctx.run_ui(raw, |ui| {
            apply_type_scale(ui.ctx());
            ui_fn(ui);
        });
        out.textures_delta.clear();
        if pass == 1 {
            return out;
        }
    }
    unreachable!()
}

#[test]
fn test_single_mode_switcher_and_no_duplicate_sidebar_studios() {
    let ctx = egui::Context::default();
    let mut wb = WorkbookState::default();
    let stack = Stack1dState::with_traces(vec![Trace1d::new(
        "1h",
        "1D 1H",
        0.0,
        vec![9.0, 7.2, 3.8, 1.2, 0.0],
        vec![0.1, 8.5, 4.2, 12.0, 0.05],
    )]);
    let mut active_mode = WorkbenchMode::Process;
    let mut header_rect = egui::Rect::ZERO;

    let out = run_two_passes(&ctx, 1440.0, 900.0, |ui| {
        let top = egui::Panel::top("test_consolidated_header").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("FERRIC").size(15.0).strong());
                if let Some(m) = draw_mode_switcher(ui, active_mode) {
                    active_mode = m;
                }
            });
        });
        header_rect = top.response.rect;
        egui::Panel::left("test_consolidated_sidebar")
            .default_size(168.0)
            .show(ui, |ui| {
                let _ = render_workbook_sidebar(
                    ui,
                    &mut wb,
                    &stack,
                    ActiveWorkbookSelection::Trace1D(0),
                    true,
                    true,
                    false,
                    false,
                );
            });
        egui::CentralPanel::default().show(ui, |ui| {
            ui.label("Canvas");
        });
    });

    let viewport = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1440.0, 900.0));
    let audit = audit_text_layout(&out.shapes, viewport);
    let all_texts: Vec<&str> = audit.texts.iter().map(|t| t.text.as_str()).collect();

    // All 6 canonical modes appear in the single mode switcher
    for expected in [
        "Process",
        "Assign",
        "Structure",
        "Dynamics",
        "Small molecule",
        "Metabolomics",
    ] {
        assert!(
            all_texts.contains(&expected),
            "mode switcher missing {expected:?} in {all_texts:?}"
        );
    }

    // Sidebar must NOT render any duplicate "Tools & Studios" navigation entries (`UI-B1`)
    for forbidden in [
        "Tools & Studios",
        "DOSY Diffusion",
        "AlphaFold & PAE",
        "Chemical Draw",
    ] {
        assert!(
            !all_texts.iter().any(|t| t.contains(forbidden)),
            "duplicate sidebar studio navigation entry {forbidden:?} must be gone"
        );
    }

    // FERRIC branding rendered once (`UI-B5`)
    let ferric_count = all_texts.iter().filter(|t| t.trim() == "FERRIC").count();
    assert_eq!(ferric_count, 1, "expected exactly 1 FERRIC brand label");
    assert!(header_rect.height() <= 46.0);
}

#[test]
fn test_primary_control_budget_le_12_and_canvas_area_ge_65_percent_at_1440x900() {
    let suite =
        build_builtin_demo_suite(BUILTIN_DEMO_SUITE_SEED).expect("build builtin demo suite");
    let ref_data = suite.ubiquitin_ref;
    let seq = ref_data.sequence.clone();
    let seq_ids = ref_data.seq_ids.clone();

    let mut stack1d = Stack1dState::with_traces(vec![Trace1d::new(
        "1h",
        "1D 1H",
        0.0,
        vec![9.0, 7.2, 3.8, 1.2, 0.0],
        vec![0.1, 8.5, 4.2, 12.0, 0.05],
    )]);
    stack1d.fit_full_ppm_bounds();

    let mut mol3d = suite.mol3d_panel;
    let mut ss_ribbon = SsRibbonState::new();
    ss_ribbon.sync_from_ensemble_and_nmr(
        seq.len(),
        mol3d.ensemble.as_ref(),
        Some(&ref_data),
        &PropensityConfig::default(),
        None,
    );

    let mut octet = ChemDrawPanel::new();
    octet.show_right_drawer = false;
    let mut dosy = suite.dosy_panel;
    let mut metab = suite.metabolomics_panel;

    let screen_area = 1440.0_f32 * 900.0_f32;

    // 1. Process mode (1D) — uses TRUE `stack1d.last_plot_rect` and `draw_mode_switcher_with_rect` (`0` toolbar exclusions!)
    {
        let ctx = egui::Context::default();
        let mut switcher_r = egui::Rect::ZERO;
        let _ = run_two_passes(&ctx, 1440.0, 900.0, |ui| {
            egui::Panel::top("hdr_proc").show(ui, |ui| {
                switcher_r = draw_mode_switcher_with_rect(ui, WorkbenchMode::Process).1;
            });
            egui::CentralPanel::default().show(ui, |ui| {
                render_stack1d_panel(ui, &mut stack1d);
            });
        });
        let canvas_r = stack1d
            .last_plot_rect
            .expect("stack1d must record last_plot_rect");
        let ctrls = primary_controls(&ctx, &[switcher_r, canvas_r], 40_000.0);
        assert!(
            ctrls.len() <= MAX_PRIMARY_CONTROLS_PER_MODE,
            "Process (1D) exceeded 12 primary controls: got {}",
            ctrls.len()
        );
        let share = canvas_r.area() / screen_area;
        assert!(
            share >= MIN_CANVAS_AREA_FRACTION,
            "Process (1D) canvas share {share:.3} < {MIN_CANVAS_AREA_FRACTION}"
        );
    }

    // 2. Assign mode with real `StripTilerPanel` docked OPEN at 1440x900 & 1280x800 (`B11`)
    //    (Full `NmrWorkbenchApp` Assign closed + open budget is also enforced in `main.rs`.)
    {
        let p_mat = pair_matrix(&suite.systems, &ScoreConfig::default());
        let mut tiler = StripTilerPanel::new();
        for (vw, vh) in [(1440.0_f32, 900.0_f32), (1280.0_f32, 800.0_f32)] {
            let ctx = egui::Context::default();
            let mut switcher_r = egui::Rect::ZERO;
            let mut canvas_r = egui::Rect::ZERO;
            let mut dock_r = egui::Rect::ZERO;
            let out = run_two_passes(&ctx, vw, vh, |ui| {
                egui::Panel::top("hdr_assign_real").show(ui, |ui| {
                    ui.horizontal(|ui| {
                        switcher_r = draw_mode_switcher_with_rect(ui, WorkbenchMode::Assign).1;
                        let _ = ui.button("Pick Peaks");
                        let _ = ui.button("Run Assignment");
                        let _ = ui.button("3D Strips");
                        ui.menu_button("Advanced", |ui| {
                            let _ = ui.button("Solver");
                        });
                    });
                });
                let dr = egui::Panel::right("strip_dock_real")
                    .default_size(300.0)
                    .min_size(236.0)
                    .show(ui, |ui| {
                        let tctx = StripTilerContext {
                            systems: &suite.systems,
                            pair_mat: &p_mat,
                            u_mat: None,
                            sequence: &seq,
                            seq_ids: &seq_ids,
                            active_root: 0,
                            assignments: None,
                            locks: None,
                            confirmed_links: None,
                            spectra_3d: StripSpectra3D {
                                aliphatic_3d: Some(&suite.hncacb_3d),
                                carbonyl_3d: Some(&suite.hnco_3d),
                            },
                        };
                        let _ = tiler.show(ui, &tctx, None);
                    });
                dock_r = dr.response.rect;
                let _ = egui::CentralPanel::default().show(ui, |ui| {
                    let avail = ui.available_size();
                    let (r, _) = ui.allocate_exact_size(
                        egui::vec2(avail.x - 48.0, avail.y - 24.0),
                        egui::Sense::click_and_drag(),
                    );
                    canvas_r = r;
                });
            });
            let strip_r = tiler
                .last_canvas_rect
                .expect("StripTilerPanel must record last_canvas_rect");
            let ctrls = primary_controls(&ctx, &[switcher_r, canvas_r, strip_r], 40_000.0);
            assert!(
                ctrls.len() <= MAX_PRIMARY_CONTROLS_PER_MODE,
                "Assign + real 3D Strips ({vw}x{vh}) exceeded 12 primary controls: got {}",
                ctrls.len()
            );
            // Share = stand-in central plot rect (this harness has no real HSQC canvas) + the REAL
            // strip data-plot band boxes (`last_plot_rects`, excl. ppm gutter / headers / gaps).
            // The honest full-app data-plot metric lives in `main.rs` (`21F:B11`).
            let strip_plot_area: f32 = tiler.last_plot_rects.iter().map(|r| r.area()).sum();
            let share = (canvas_r.area() + strip_plot_area) / (vw * vh);
            assert!(
                share >= MIN_CANVAS_AREA_FRACTION,
                "Assign + real 3D Strips ({vw}x{vh}) stand-in plot + strip data-plot share {share:.3} < {MIN_CANVAS_AREA_FRACTION}"
            );
            assert!(
                tiler.last_column_rects.len() >= 3,
                "Assign + real 3D Strips ({vw}x{vh}) must render all 3 strips, got {}",
                tiler.last_column_rects.len()
            );
            for (ci, col_r) in tiler.last_column_rects.iter().enumerate() {
                assert!(
                    col_r.left() >= dock_r.left() - 1.0 && col_r.right() <= dock_r.right() + 1.0,
                    "Strip #{ci} clipped outside dock at {vw}x{vh}: col={col_r:?} dock={dock_r:?}"
                );
            }
            let vp = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(vw, vh));
            let audit = audit_text_layout(&out.shapes, vp);
            assert!(
                audit.clipped.is_empty(),
                "Assign + real 3D Strips ({vw}x{vh}) clipped text: {:?}",
                audit.clipped
            );
        }
    }

    // 3. Structure mode (`3D Model` AND `PAE & Co-Fold` across all 4 IntegrativeStudioTabs)
    {
        let ctx = egui::Context::default();
        let mut switcher_r = egui::Rect::ZERO;
        let mut show_pae = false;
        let _ = run_two_passes(&ctx, 1440.0, 900.0, |ui| {
            egui::Panel::top("hdr_struct").show(ui, |ui| {
                ui.horizontal(|ui| {
                    switcher_r = draw_mode_switcher_with_rect(ui, WorkbenchMode::Structure).1;
                    let _ = draw_sub_view_selector(
                        ui,
                        &mut show_pae,
                        &[(false, "3D Model"), (true, "PAE & Co-Fold")],
                    );
                });
            });
            egui::Panel::top("struct_ss_ribbon").show(ui, |ui| {
                let _ = SsRibbonPanel::show(
                    ui,
                    &mut ss_ribbon,
                    &SsRibbonWorkspaceInput {
                        sequence: &seq,
                        seq_ids: &seq_ids,
                        paper_white: true,
                        has_3d_structure: true,
                    },
                );
            });
            egui::CentralPanel::default().show(ui, |ui| {
                let _ = mol3d.show(ui, None, &seq, &seq_ids, Some(&ref_data));
            });
        });
        let canvas_r = mol3d.last_canvas_rect.expect("mol3d last_canvas_rect");
        let ctrls = primary_controls(&ctx, &[switcher_r, canvas_r], 40_000.0);
        assert!(
            ctrls.len() <= MAX_PRIMARY_CONTROLS_PER_MODE,
            "Structure (3D Model) exceeded 12 primary controls: got {}",
            ctrls.len()
        );
        let share = canvas_r.area() / screen_area;
        assert!(
            share >= MIN_CANVAS_AREA_FRACTION,
            "Structure (3D Model) canvas share {share:.3} < {MIN_CANVAS_AREA_FRACTION}"
        );
    }
    {
        let mut af_panel = IntegrativeAfPanel::new();
        let _ = af_panel
            .load_ubiquitin_single_domain_demo()
            .expect("load 2-domain af demo");
        for tab in IntegrativeStudioTab::ALL {
            af_panel.active_tab = tab;
            let ctx = egui::Context::default();
            let mut switcher_r = egui::Rect::ZERO;
            let mut show_pae = true;
            let _ = run_two_passes(&ctx, 1440.0, 900.0, |ui| {
                egui::Panel::top("hdr_struct_pae").show(ui, |ui| {
                    ui.horizontal(|ui| {
                        switcher_r = draw_mode_switcher_with_rect(ui, WorkbenchMode::Structure).1;
                        let _ = draw_sub_view_selector(
                            ui,
                            &mut show_pae,
                            &[(false, "3D Model"), (true, "PAE & Co-Fold")],
                        );
                    });
                });
                egui::CentralPanel::default().show(ui, |ui| {
                    let _ = af_panel.show(ui, true);
                });
            });
            let canvas_r = af_panel
                .last_canvas_rect
                .expect("af_panel last_canvas_rect");
            let ctrls = primary_controls(&ctx, &[switcher_r, canvas_r], 40_000.0);
            assert!(
                ctrls.len() <= MAX_PRIMARY_CONTROLS_PER_MODE,
                "Structure (PAE & Co-Fold: {tab:?}) exceeded 12 primary controls: got {}",
                ctrls.len()
            );
            let share = canvas_r.area() / screen_area;
            assert!(
                share >= MIN_CANVAS_AREA_FRACTION,
                "Structure (PAE & Co-Fold: {tab:?}) canvas share {share:.3} < {MIN_CANVAS_AREA_FRACTION}"
            );
        }
    }

    // 4. Small molecule mode (Workbench, 2D Sketcher & DOSY) — counts pills honestly!
    for view in SmallMoleculeView::ALL {
        let ctx = egui::Context::default();
        let mut switcher_r = egui::Rect::ZERO;
        let mut wb_rect = egui::Rect::ZERO;
        let mut wb_stack = Stack1dState::with_traces(vec![build_clean_1h_showcase_trace()]);
        let mut sv = view;
        let _ = run_two_passes(&ctx, 1440.0, 900.0, |ui| {
            egui::Panel::top("hdr_sm").show(ui, |ui| {
                ui.horizontal(|ui| {
                    switcher_r = draw_mode_switcher_with_rect(ui, WorkbenchMode::SmallMolecule).1;
                    let _ = draw_sub_view_selector(
                        ui,
                        &mut sv,
                        &[
                            (SmallMoleculeView::Workbench, "Workbench"),
                            (SmallMoleculeView::Sketcher, "2D Sketcher"),
                            (SmallMoleculeView::Dosy, "DOSY"),
                        ],
                    );
                });
            });
            match sv {
                SmallMoleculeView::Workbench => {
                    egui::CentralPanel::default().show(ui, |ui| {
                        wb_rect = ui.available_rect_before_wrap();
                        render_small_molecule_3zone_workbench(ui, &mut wb_stack, &mut octet);
                    });
                }
                SmallMoleculeView::Sketcher => {
                    octet.show(ui);
                }
                SmallMoleculeView::Dosy => {
                    egui::CentralPanel::default().show(ui, |ui| {
                        let _ = render_dosy_panel(ui, &mut dosy);
                    });
                }
            }
        });
        let canvas_r = match view {
            SmallMoleculeView::Workbench => wb_rect,
            SmallMoleculeView::Sketcher => octet.last_canvas_rect.expect("octet canvas rect"),
            SmallMoleculeView::Dosy => dosy.last_canvas_rect.expect("dosy canvas rect"),
        };
        let ctrls = primary_controls(&ctx, &[switcher_r, canvas_r], 40_000.0);
        assert!(
            ctrls.len() <= MAX_PRIMARY_CONTROLS_PER_MODE,
            "Small molecule ({view:?}) exceeded 12 primary controls: got {}",
            ctrls.len()
        );
        let share = canvas_r.area() / screen_area;
        assert!(
            share >= MIN_CANVAS_AREA_FRACTION,
            "Small molecule ({view:?}) canvas share {share:.3} < {MIN_CANVAS_AREA_FRACTION}"
        );
    }

    // 5. Metabolomics mode — uses TRUE `metab.last_canvas_rect`
    {
        let ctx = egui::Context::default();
        let mut switcher_r = egui::Rect::ZERO;
        let _ = run_two_passes(&ctx, 1440.0, 900.0, |ui| {
            egui::Panel::top("hdr_metab").show(ui, |ui| {
                switcher_r = draw_mode_switcher_with_rect(ui, WorkbenchMode::Metabolomics).1;
            });
            egui::CentralPanel::default().show(ui, |ui| {
                metab.ui(ui);
            });
        });
        let plot_r = metab
            .last_canvas_rect
            .expect("metabolomics last_canvas_rect");
        let ctrls = primary_controls(&ctx, &[switcher_r, plot_r], 40_000.0);
        assert!(
            ctrls.len() <= MAX_PRIMARY_CONTROLS_PER_MODE,
            "Metabolomics exceeded 12 primary controls: got {}",
            ctrls.len()
        );
        let share = plot_r.area() / screen_area;
        assert!(
            share >= MIN_CANVAS_AREA_FRACTION,
            "Metabolomics canvas share {share:.3} < {MIN_CANVAS_AREA_FRACTION}"
        );
    }
}

#[test]
fn test_zero_clipped_or_overlapping_text_and_min_11px_font_at_1280x800() {
    let suite =
        build_builtin_demo_suite(BUILTIN_DEMO_SUITE_SEED).expect("build builtin demo suite");
    let ref_data = suite.ubiquitin_ref;
    let seq = ref_data.sequence.clone();
    let seq_ids = ref_data.seq_ids.clone();
    let viewport = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1280.0, 800.0));

    // 1. Process (1D)
    {
        let ctx = egui::Context::default();
        let mut stack1d = Stack1dState::with_traces(vec![Trace1d::new(
            "1h",
            "1D 1H",
            0.0,
            vec![10.0, 7.26, 3.65, 1.25, -0.5],
            vec![0.0, 5.0, 3.0, 9.0, 0.0],
        )]);
        stack1d.fit_full_ppm_bounds();
        let out = run_two_passes(&ctx, 1280.0, 800.0, |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                render_stack1d_panel(ui, &mut stack1d);
            });
        });
        let audit = audit_text_layout(&out.shapes, viewport);
        assert!(
            audit.clipped.is_empty(),
            "1280x800 Process 1D clipped: {:?}",
            audit.clipped
        );
        assert!(
            audit.overlapping.is_empty(),
            "1280x800 Process 1D overlapping: {:?}",
            audit.overlapping
        );
        assert!(
            audit.min_font_px >= MIN_FONT_PX - 1e-3,
            "1280x800 Process 1D min_font_px {} < {}",
            audit.min_font_px,
            MIN_FONT_PX
        );
    }

    // 2. Structure (3D Model + SS Concordance Ribbon)
    {
        let ctx = egui::Context::default();
        let mut mol3d = Mol3dViewerPanel::new();
        mol3d
            .load_structure_text(UBQ_1UBQ_PDB, &seq, &seq_ids)
            .expect("1ubq");
        let mut ss_ribbon = SsRibbonState::new();
        ss_ribbon.sync_from_ensemble_and_nmr(
            seq.len(),
            mol3d.ensemble.as_ref(),
            Some(&ref_data),
            &PropensityConfig::default(),
            None,
        );
        let out = run_two_passes(&ctx, 1280.0, 800.0, |ui| {
            egui::Panel::top("ss_top").show(ui, |ui| {
                let _ = SsRibbonPanel::show(
                    ui,
                    &mut ss_ribbon,
                    &SsRibbonWorkspaceInput {
                        sequence: &seq,
                        seq_ids: &seq_ids,
                        paper_white: true,
                        has_3d_structure: true,
                    },
                );
            });
            egui::CentralPanel::default().show(ui, |ui| {
                let _ = mol3d.show(ui, None, &seq, &seq_ids, Some(&ref_data));
            });
        });
        let audit = audit_text_layout(&out.shapes, viewport);
        assert!(
            audit.clipped.is_empty(),
            "1280x800 Structure clipped: {:?}",
            audit.clipped
        );
        assert!(
            audit.overlapping.is_empty(),
            "1280x800 Structure overlapping: {:?}",
            audit.overlapping
        );
        assert!(audit.min_font_px >= MIN_FONT_PX - 1e-3);
    }

    // 3. Small molecule (DOSY & Sketcher)
    {
        let ctx = egui::Context::default();
        let mut dosy = suite.dosy_panel;
        let out = run_two_passes(&ctx, 1280.0, 800.0, |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                let _ = render_dosy_panel(ui, &mut dosy);
            });
        });
        let audit = audit_text_layout(&out.shapes, viewport);
        assert!(
            audit.clipped.is_empty(),
            "1280x800 DOSY clipped: {:?}",
            audit.clipped
        );
        assert!(
            audit.overlapping.is_empty(),
            "1280x800 DOSY overlapping: {:?}",
            audit.overlapping
        );
        assert!(audit.min_font_px >= MIN_FONT_PX - 1e-3);
        assert!(
            audit
                .texts
                .iter()
                .any(|t| t.text.contains("log10(D") && t.text.contains("m^2")),
            "DOSY must display explicit log10(D / m^2 s^-1) axis title (`UI-B8`): {:?}",
            audit.texts
        );
    }
    {
        let ctx = egui::Context::default();
        let mut octet = ChemDrawPanel::new();
        octet.show_right_drawer = false;
        let out = run_two_passes(&ctx, 1280.0, 800.0, |ui| {
            octet.show(ui);
        });
        let audit = audit_text_layout(&out.shapes, viewport);
        assert!(
            audit.clipped.is_empty(),
            "1280x800 Sketcher clipped: {:?}",
            audit.clipped
        );
        assert!(
            audit.overlapping.is_empty(),
            "1280x800 Sketcher overlapping: {:?}",
            audit.overlapping
        );
        assert!(audit.min_font_px >= MIN_FONT_PX - 1e-3);
    }

    // 4. Metabolomics (2x2 / vertical layout fixing horizontal crush `UI-B9`)
    {
        let ctx = egui::Context::default();
        let mut metab = suite.metabolomics_panel;
        let out = run_two_passes(&ctx, 1280.0, 800.0, |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                metab.ui(ui);
            });
        });
        let audit = audit_text_layout(&out.shapes, viewport);
        assert!(
            audit.clipped.is_empty(),
            "1280x800 Metabolomics clipped: {:?}",
            audit.clipped
        );
        assert!(
            audit.overlapping.is_empty(),
            "1280x800 Metabolomics overlapping: {:?}",
            audit.overlapping
        );
        assert!(audit.min_font_px >= MIN_FONT_PX - 1e-3);
    }
}

#[test]
fn test_zero_emojis_and_font_floor_across_entire_nmr_gui_crate() {
    let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut visited = 0usize;

    fn scan_dir(dir: &Path, visited: &mut usize) {
        let entries = std::fs::read_dir(dir).expect("read_dir");
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                scan_dir(&path, visited);
                continue;
            }
            if path.extension().and_then(|s| s.to_str()) != Some("rs") {
                continue;
            }
            let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if fname == "ingest_panel.rs" || fname == "ingest_panel_tests.rs" {
                continue;
            }
            *visited += 1;
            let content = std::fs::read_to_string(&path).expect("read file");
            for (lineno, line) in content.lines().enumerate() {
                for ch in line.chars() {
                    let cp = ch as u32;
                    let is_emoji = (0x1F300..=0x1FAFF).contains(&cp)
                        || (0x2600..=0x27BF).contains(&cp)
                        || (0xFE00..=0xFE0F).contains(&cp);
                    assert!(
                        !is_emoji,
                        "Emoji U+{cp:04X} ({ch:?}) found in {}:{}",
                        path.display(),
                        lineno + 1
                    );
                }
            }
        }
    }

    scan_dir(&crate_root.join("src"), &mut visited);
    scan_dir(&crate_root.join("tests"), &mut visited);
    assert!(
        visited >= 20,
        "expected >= 20 audited .rs files, got {visited}"
    );
}

#[test]
fn test_1h_wide_sweep_default_zoom_and_label_collision_solver() {
    let n = 4096usize;
    let axis = AxisPpm::from_bounds("1H", n, 150.0, -50.0, 600.13);
    let mut real = vec![0.0_f64; n];
    for &(center, amp) in &[
        (7.72_f64, 14.0_f64),
        (7.70, 14.5),
        (7.28, 18.0),
        (4.12, 11.0),
        (4.10, 32.0),
        (4.08, 31.5),
        (4.06, 10.5),
        (1.26, 45.0),
        (1.24, 90.0),
        (1.22, 44.0),
    ] {
        let ci = axis.ppm_to_index(center);
        for (i, slot) in real.iter_mut().enumerate() {
            let d = (i as f64 - ci) / 1.8;
            if d.abs() <= 8.0 {
                *slot += amp / (1.0 + d * d);
            }
        }
    }
    let spec = Spectrum1D::new(
        "wide_200ppm_1h",
        Experiment1DKind::Proton1D,
        axis,
        real,
        None,
    );
    let mut stack = Stack1dState::default();
    stack.load_user_spectra(vec![spec]);

    let span = (stack.view_ppm_max - stack.view_ppm_min).abs();
    assert!(
        span <= 14.0 && stack.view_ppm_min >= -1.5 && stack.view_ppm_max <= 12.5,
        "1H 200 ppm sweep must auto-zoom to physical signal window, got [{:.2}, {:.2}] (span {span:.2})",
        stack.view_ppm_min,
        stack.view_ppm_max
    );
    assert!(!stack.show_params_card);
    assert!(!stack.show_1d_analysis_drawer);

    let ctx = egui::Context::default();
    let _ = run_two_passes(&ctx, 1280.0, 800.0, |ui| {
        egui::CentralPanel::default().show(ui, |ui| {
            render_stack1d_panel(ui, &mut stack);
        });
    });
    assert_eq!(
        count_collisions(&stack.last_label_rects),
        0,
        "1D greedy AABB label layout must produce 0 collisions"
    );
}

#[test]
fn test_scientific_candor_metabolomics_integrative_af_and_octet() {
    // 1. Metabolomics: neutral CV/perm statistics + "Synthetic Demo Cohort" badge (`UI-B10`)
    {
        let ctx = egui::Context::default();
        let mut metab = MetabolomicsStudioPanel::new();
        metab.load_demo_cohort();
        let viewport = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1440.0, 900.0));
        let out = run_two_passes(&ctx, 1440.0, 900.0, |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                metab.ui(ui);
            });
        });
        let audit = audit_text_layout(&out.shapes, viewport);
        let joined: String = audit
            .texts
            .iter()
            .map(|t| t.text.as_str())
            .collect::<Vec<_>>()
            .join(" | ");
        assert!(
            !joined.to_ascii_uppercase().contains("VALIDATED"),
            "Metabolomics must never claim VALIDATED on synthetic cohort: {joined}"
        );
        assert!(
            joined.contains("Synthetic Demo Cohort"),
            "Metabolomics must display Synthetic Demo Cohort badge: {joined}"
        );
        assert!(
            joined.contains("CV Q") && joined.contains("permutation p"),
            "Metabolomics must report neutral CV Q^2 and permutation p: {joined}"
        );
    }

    // 2. IntegrativeAfPanel: "Analyzed {n} residues (synthetic demo..." (`21.W3:P2`)
    {
        let ctx = egui::Context::default();
        let mut af = IntegrativeAfPanel::new();
        let (_, msg) = af
            .load_ubiquitin_single_domain_demo()
            .expect("ubiquitin AF demo");
        assert!(
            !msg.contains("Validated") && msg.contains("Analyzed"),
            "IntegrativeAfPanel status must say Analyzed ... (synthetic demo), got {msg:?}"
        );
        af.active_tab = IntegrativeStudioTab::ConcordanceSummary;
        let viewport = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1440.0, 900.0));
        let out = run_two_passes(&ctx, 1440.0, 900.0, |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                let _ = af.show(ui, true);
            });
        });
        let audit = audit_text_layout(&out.shapes, viewport);
        for t in &audit.texts {
            assert!(
                !t.text.contains("Validated "),
                "IntegrativeAfPanel UI must not claim 'Validated': {:?}",
                t.text
            );
        }
    }

    // 3. ChemDrawPanel: NaOH/H2O 95% coherent caption + per-molecule Aspirin C9H8O4 (`UI-B10`)
    {
        let ctx = egui::Context::default();
        let mut octet = ChemDrawPanel::new();
        octet.show_right_drawer = true;
        let (sub_mol0, _, total_mols) =
            extract_active_molecule_subgraph(&octet.scene, &BTreeSet::new(), 0);
        let (sub_mol1, _, _) = extract_active_molecule_subgraph(&octet.scene, &BTreeSet::new(), 1);
        assert!(
            total_mols >= 2,
            "Aspirin hydrolysis showcase must contain >= 2 connected molecules (reactant + product)"
        );
        let c0 = sub_mol0
            .atoms
            .iter()
            .filter(|a| a.label.starts_with('C'))
            .count();
        let c1 = sub_mol1
            .atoms
            .iter()
            .filter(|a| a.label.starts_with('C'))
            .count();
        assert_eq!(c0, 9, "Molecule 1 must be Aspirin (9 C atoms)");
        assert_eq!(c1, 7, "Molecule 2 must be Salicylic acid (7 C atoms)");

        let viewport = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1440.0, 900.0));
        let out = run_two_passes(&ctx, 1440.0, 900.0, |ui| {
            octet.show(ui);
        });
        let audit = audit_text_layout(&out.shapes, viewport);
        let joined: String = audit
            .texts
            .iter()
            .map(|t| t.text.as_str())
            .collect::<Vec<_>>()
            .join(" | ");
        assert!(
            joined.contains("180.16") && !joined.contains("C16H"),
            "Octet right drawer must report per-molecule Aspirin MW 180.16, never summed reaction graph: {joined}"
        );
        assert!(
            joined.contains("NaOH") && joined.contains("95%"),
            "Octet reaction caption must coherently match NaOH / H2O (95%): {joined}"
        );
    }
}

#[test]
fn test_mock_widgets_demo_suite_open_water_pick_assign_within_5_clicks() {
    // MOCK-WIDGET test (`21F:B12`): real `egui::RawInput` pointer events, but on HAND-BUILT buttons in
    // this test whose handlers call library functions directly (`pick_hsqc_2d`, `assign_from_matrices`).
    // "Open Dataset" loads the built-in synthetic demo suite, NOT a Bruker directory. It checks that
    // the library pipeline behind 5 buttons assigns the demo protein; it does NOT exercise the real app.
    // The real-app first-run test (on-disk Bruker HSQC + HNCA dropped onto `NmrWorkbenchApp`, real
    // clicks on the app's own buttons, ground-truth residue check) is
    // `test_first_run_bruker_open_process_pick_assign_within_5_real_clicks` in `src/main.rs`.
    let ctx = egui::Context::default();
    let vp = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1440.0, 900.0));
    let mut mode = WorkbenchMode::Process;
    let mut loaded_suite: Option<nmr_gui::demo_preset::BuiltinDemoSuite> = None;
    let mut ref_data: Option<nmr_core::nmrstar::Reference> = None;
    let mut water_done = false;
    let mut picked_roots = 0usize;
    let mut assigned_count = 0usize;

    let run_pass = |events: Vec<egui::Event>,
                    mode: &mut WorkbenchMode,
                    loaded_suite: &mut Option<nmr_gui::demo_preset::BuiltinDemoSuite>,
                    ref_data: &mut Option<nmr_core::nmrstar::Reference>,
                    water_done: &mut bool,
                    picked_roots: &mut usize,
                    assigned_count: &mut usize|
     -> egui::FullOutput {
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(vp),
                events,
                ..Default::default()
            },
            |ui| {
                apply_type_scale(ui.ctx());
                egui::Panel::top("b12_hdr").show(ui, |ui| {
                    ui.horizontal(|ui| {
                        if let Some(m) = draw_mode_switcher(ui, *mode) {
                            *mode = m;
                        }
                        if ui.button("Open Dataset").clicked() {
                            *ref_data = Some(read_star_str(SYNTH_UBQ_STR, None).expect("star"));
                            *loaded_suite = Some(
                                build_builtin_demo_suite(BUILTIN_DEMO_SUITE_SEED).expect("suite"),
                            );
                        }
                        if *mode == WorkbenchMode::Process && ui.button("Water").clicked() {
                            if let Some(s) = loaded_suite.as_mut() {
                                let _ = nmr_core::water::suppress_water_spectrum_2d(
                                    &mut s.hsqc_2d,
                                    &nmr_core::water::WaterSuppressionConfig::default(),
                                );
                                *water_done = true;
                            }
                        }
                        if *mode == WorkbenchMode::Assign && ui.button("Pick Peaks").clicked() {
                            if let Some(s) = loaded_suite.as_ref() {
                                let pcfg = PickerConfig::default();
                                let roots = pick_hsqc_2d(&s.hsqc_2d, &pcfg);
                                let cubes_ref = [&s.hncacb_3d, &s.hnco_3d];
                                let p3 = pick_triple_3d_two_pass(
                                    &cubes_ref,
                                    &roots,
                                    &pcfg,
                                    &CorroboratedRepickConfig::default(),
                                );
                                assert!(!p3.is_empty());
                                *picked_roots = roots.len();
                            }
                        }
                        if *mode == WorkbenchMode::Assign && ui.button("Run Assignment").clicked() {
                            if let (Some(s), Some(r)) = (loaded_suite.as_ref(), ref_data.as_ref()) {
                                let systems =
                                    build_spin_systems(&s.peaks, &Tolerances::default(), 3, false)
                                        .expect("systems");
                                let priors = Priors::bmrb();
                                let scfg = ScoreConfig::default();
                                let u = unary_matrix(&systems, &r.sequence, &priors, &scfg);
                                let p = pair_matrix(&systems, &scfg);
                                let res = assign_from_matrices(&u, &p, &AnnealConfig::default());
                                *assigned_count = res.position.iter().filter(|&&k| k >= 0).count();
                            }
                        }
                    });
                });
                egui::CentralPanel::default().show(ui, |ui| {
                    ui.label("Spectrum Canvas");
                });
            },
        );
        out.textures_delta.clear();
        out
    };

    let mut dispatched_clicks = 0usize;
    let mut dispatch_click = |label: &str,
                              mode: &mut WorkbenchMode,
                              loaded_suite: &mut Option<nmr_gui::demo_preset::BuiltinDemoSuite>,
                              ref_data: &mut Option<nmr_core::nmrstar::Reference>,
                              water_done: &mut bool,
                              picked_roots: &mut usize,
                              assigned_count: &mut usize| {
        let pre = run_pass(
            Vec::new(),
            mode,
            loaded_suite,
            ref_data,
            water_done,
            picked_roots,
            assigned_count,
        );
        let audit = audit_text_layout(&pre.shapes, vp);
        let pos = audit
            .texts
            .iter()
            .find(|t| t.text.trim() == label)
            .map(|t| t.rect.center())
            .unwrap_or_else(|| panic!("button {label:?} not rendered"));
        dispatched_clicks += 1;
        let _ = run_pass(
            vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            mode,
            loaded_suite,
            ref_data,
            water_done,
            picked_roots,
            assigned_count,
        );
        let _ = run_pass(
            vec![egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            }],
            mode,
            loaded_suite,
            ref_data,
            water_done,
            picked_roots,
            assigned_count,
        );
    };

    dispatch_click(
        "Open Dataset",
        &mut mode,
        &mut loaded_suite,
        &mut ref_data,
        &mut water_done,
        &mut picked_roots,
        &mut assigned_count,
    );
    assert!(loaded_suite.is_some());

    dispatch_click(
        "Water",
        &mut mode,
        &mut loaded_suite,
        &mut ref_data,
        &mut water_done,
        &mut picked_roots,
        &mut assigned_count,
    );
    assert!(water_done);

    dispatch_click(
        "Assign",
        &mut mode,
        &mut loaded_suite,
        &mut ref_data,
        &mut water_done,
        &mut picked_roots,
        &mut assigned_count,
    );
    assert_eq!(mode, WorkbenchMode::Assign);

    dispatch_click(
        "Pick Peaks",
        &mut mode,
        &mut loaded_suite,
        &mut ref_data,
        &mut water_done,
        &mut picked_roots,
        &mut assigned_count,
    );
    assert!(picked_roots >= 55);

    dispatch_click(
        "Run Assignment",
        &mut mode,
        &mut loaded_suite,
        &mut ref_data,
        &mut water_done,
        &mut picked_roots,
        &mut assigned_count,
    );
    assert!(
        dispatched_clicks <= 5,
        "First-run workflow must complete in <= 5 real clicks, took {dispatched_clicks}"
    );
    assert!(
        assigned_count >= 45,
        "Expected >= 45 assigned residues, got {assigned_count}"
    );
}

/// `21F:B11`: Top-K must change what the docked match-finder can show. The compact dock renders one
/// `i-1 | i | i+1` triplet plus a collapsible list of the K ranked competing `i-1` / `i+1`
/// candidates (rank, residue badge, pair score, relative probability); clicking a row swaps that
/// candidate into the side strip. Driven with real pointer events on the real `StripTilerPanel`.
#[test]
fn test_strip_dock_top_k_lists_competing_candidates_and_swaps_side_strip() {
    use nmr_gui::strip_tiler::{CandidateMatchFinder, MatchFinderConfig};
    let suite =
        build_builtin_demo_suite(BUILTIN_DEMO_SUITE_SEED).expect("build builtin demo suite");
    let seq = suite.ubiquitin_ref.sequence.clone();
    let seq_ids = suite.ubiquitin_ref.seq_ids.clone();
    let p_mat = pair_matrix(&suite.systems, &ScoreConfig::default());
    let root = 0usize;
    let (vw, vh) = (1440.0_f32, 900.0_f32);
    let vp = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(vw, vh));
    let ctx = egui::Context::default();
    let mut tiler = StripTilerPanel::new();
    let mut dock_r = egui::Rect::ZERO;
    let frame = |tiler: &mut StripTilerPanel,
                 dock_r: &mut egui::Rect,
                 events: Vec<egui::Event>|
     -> egui::FullOutput {
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(vp),
                events,
                ..Default::default()
            },
            |ui| {
                apply_type_scale(ui.ctx());
                let dr = egui::Panel::right("topk_dock")
                    .default_size(300.0)
                    .min_size(236.0)
                    .show(ui, |ui| {
                        let tctx = StripTilerContext {
                            systems: &suite.systems,
                            pair_mat: &p_mat,
                            u_mat: None,
                            sequence: &seq,
                            seq_ids: &seq_ids,
                            active_root: root,
                            assignments: None,
                            locks: None,
                            confirmed_links: None,
                            spectra_3d: StripSpectra3D {
                                aliphatic_3d: Some(&suite.hncacb_3d),
                                carbonyl_3d: Some(&suite.hnco_3d),
                            },
                        };
                        let _ = tiler.show(ui, &tctx, None);
                    });
                *dock_r = dr.response.rect;
                egui::CentralPanel::default().show(ui, |ui| ui.label("HSQC"));
            },
        );
        out.textures_delta.clear();
        out
    };
    let click = |pos: egui::Pos2| {
        vec![
            egui::Event::PointerMoved(pos),
            egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            },
            egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            },
        ]
    };
    let find = |out: &egui::FullOutput, pred: &dyn Fn(&str) -> bool| -> Option<egui::Rect> {
        audit_text_layout(&out.shapes, vp)
            .texts
            .iter()
            .find(|t| pred(t.text.trim()))
            .map(|t| t.rect)
    };

    // Top-K = 1: no competitors exist, so no list is offered.
    tiler.cfg.top_k = 1;
    let _ = frame(&mut tiler, &mut dock_r, Vec::new());
    let out1 = frame(&mut tiler, &mut dock_r, Vec::new());
    assert_eq!(tiler.last_competitor_counts, (1, 1));
    assert!(find(&out1, &|t: &str| t.contains("Competing")).is_none());

    // Top-K = 8: the ranked lists grow and a collapsible competing-candidates list appears.
    tiler.cfg.top_k = 8;
    let ranked = CandidateMatchFinder::rank_neighbors(
        &suite.systems,
        &p_mat,
        root,
        None,
        None,
        None,
        &MatchFinderConfig {
            top_k: 8,
            ..MatchFinderConfig::default()
        },
    );
    assert!(
        ranked.predecessors.len() >= 2,
        "fixture root must have >= 2 ranked i-1 candidates, got {}",
        ranked.predecessors.len()
    );
    let _ = frame(&mut tiler, &mut dock_r, Vec::new());
    let out8 = frame(&mut tiler, &mut dock_r, Vec::new());
    assert_eq!(
        tiler.last_competitor_counts,
        (ranked.predecessors.len(), ranked.successors.len())
    );
    assert_eq!(tiler.last_column_spin_systems.len(), 3);
    assert_eq!(
        tiler.last_column_spin_systems[0], ranked.predecessors[0].spin_system_idx,
        "default i-1 strip is the best-ranked candidate"
    );
    let hdr = find(&out8, &|t: &str| t.contains("Competing i-1/i+1 (Top-8"))
        .expect("Top-8 competing-candidates header must render");
    let strips_h_collapsed = tiler.last_canvas_rect.expect("strip canvas").height();

    // Expand the list with a real click.
    let _ = frame(&mut tiler, &mut dock_r, click(hdr.center()));
    let _ = frame(&mut tiler, &mut dock_r, Vec::new());
    let out_exp = frame(&mut tiler, &mut dock_r, Vec::new());
    assert!(tiler.show_competitors, "header click must expand the list");
    let audit = audit_text_layout(&out_exp.shapes, vp);
    assert!(
        audit.clipped.is_empty(),
        "expanded list clipped text: {:?}",
        audit.clipped
    );
    let rank2 = audit
        .texts
        .iter()
        .find(|t| t.text.trim().starts_with("#2 ") && t.rect.center().x < dock_r.center().x)
        .map(|t| t.rect)
        .expect("rank #2 i-1 competitor row (with its P score) must render");
    assert!(dock_r.contains_rect(rank2), "competitor row outside dock");
    assert!(
        audit
            .texts
            .iter()
            .any(|t| t.text.trim().starts_with("#2 ") && t.text.contains('P')),
        "competitor rows carry match scores"
    );
    for (ci, col_r) in tiler.last_column_rects.iter().enumerate() {
        assert!(
            col_r.left() >= dock_r.left() - 1.0 && col_r.right() <= dock_r.right() + 1.0,
            "strip #{ci} clipped outside dock with list expanded"
        );
    }
    let canvas_exp = tiler.last_canvas_rect.expect("strip canvas");
    assert!(
        canvas_exp.height() < strips_h_collapsed,
        "strips must shrink to make room for the expanded list (no overlap)"
    );
    assert!(
        rank2.top() >= canvas_exp.bottom(),
        "list must sit below the strips"
    );

    // Click the rank-2 i-1 row: that competitor is now drawn in the i-1 strip.
    let _ = frame(&mut tiler, &mut dock_r, click(rank2.center()));
    let _ = frame(&mut tiler, &mut dock_r, Vec::new());
    assert_eq!(tiler.pred_display_rank, 1);
    assert_eq!(
        tiler.last_column_spin_systems[0], ranked.predecessors[1].spin_system_idx,
        "i-1 strip must now show the rank-2 competing candidate"
    );
}

#[test]
fn test_r3_small_molecule_1600x757_drawer_fit_and_u10r_obstacle_separation() {
    use nmr_gui::stack1d_panel::InspectorTab1d;

    let mut octet = ChemDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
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
        stack.fitted_signals.len(),
        7,
        "QM showcase must yield 7 distinct 1H signals"
    );
    let _ = stack.select_region_window(4.10, 4.60);
    // Refine all signals and install a predicted mirror trace to verify U10r obstacle separation
    let _ = stack.refine_all_signals_with_qm();
    stack.predicted_overlay_spectrum = Some(
        nmr_gui::workbook::build_showcase_small_molecule_1h_trace()
            .0
            .raw_spec
            .as_ref()
            .unwrap()
            .0
            .clone(),
    );
    stack.predicted_overlay_label = "Predicted 1H".to_string();
    stack.show_predicted_overlay = true;
    stack.predicted_overlay_mirror = true;

    let ctx = egui::Context::default();
    for &(vp_w, vp_h) in &[(1600.0_f32, 757.0_f32), (1600.0_f32, 900.0_f32)] {
        let vp = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(vp_w, vp_h));
        for tab in [InspectorTab1d::Signals, InspectorTab1d::Peaks] {
            stack.selected_inspector_tab = tab;
            stack.bottom_drawer_open = true;
            let out = run_two_passes(&ctx, vp_w, vp_h, |ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    render_small_molecule_3zone_workbench(ui, &mut stack, &mut octet);
                });
            });
            let audit = audit_text_layout(&out.shapes, vp);
            assert!(
                audit.clipped.is_empty(),
                "U7r/U9r: {vp_w}x{vp_h} tab {tab:?} clipped text: {:?}",
                audit.clipped
            );
            assert!(
                audit.overlapping.is_empty(),
                "U7r/U9r: {vp_w}x{vp_h} tab {tab:?} overlapping text: {:?}",
                audit.overlapping
            );
            assert!(
                audit
                    .texts
                    .iter()
                    .all(|t| t.min_font_px >= MIN_FONT_PX - 0.1),
                "{vp_w}x{vp_h} tab {tab:?} violated MIN_FONT_PX ({MIN_FONT_PX})"
            );
            assert!(!stack.last_integral_curve_rects.is_empty());
            assert!(!stack.last_spectrum_ink_rects.is_empty());
            assert!(!stack.last_integral_label_rects.is_empty());
            assert!(!stack.last_predicted_mirror_rects.is_empty());
            assert!(stack.last_lasso_caption_rect.is_some());
            assert_eq!(count_collisions(&stack.last_label_rects), 0);

            // N4r: all 7 analyte multiplet centers and all 7 integral labels must remain placed
            // at both 1600x757 and 1600x900 without being displaced by CHCl3 (7.260) or TMS (0.000).
            if tab == InspectorTab1d::Signals {
                for center_lbl in [
                    "7.980", "7.540", "7.100", "6.940", "4.340", "2.350", "1.370",
                ] {
                    assert!(
                        audit.texts.iter().any(|t| t.text.trim() == center_lbl),
                        "N4r ({vp_w}x{vp_h}): missing analyte multiplet center label {center_lbl:?} in {:?}",
                        audit
                            .texts
                            .iter()
                            .map(|t| t.text.as_str())
                            .collect::<Vec<_>>()
                    );
                }
                assert_eq!(
                    stack.last_integral_label_rects.len(),
                    7,
                    "N4r ({vp_w}x{vp_h}): expected all 7 integral labels placed (no dropped 1.00 under H-5/H-3)"
                );
            }

            for (i, lr) in stack.last_label_rects.iter().enumerate() {
                let is_int = stack.last_integral_label_rects.contains(lr);
                for (k, ir) in stack.last_integral_curve_rects.iter().enumerate() {
                    assert!(
                        !lr.intersects(*ir),
                        "U10r ({vp_w}x{vp_h}): label {i} overlaps integral S-curve segment {k}"
                    );
                }
                if !is_int {
                    for (k, sr) in stack.last_spectrum_ink_rects.iter().enumerate() {
                        assert!(
                            !lr.intersects(*sr),
                            "U10r ({vp_w}x{vp_h}): peak label {i} {lr:?} overlaps spectrum/stem ink {k} {sr:?}"
                        );
                    }
                }
                if let Some(lcr) = stack.last_lasso_caption_rect {
                    assert!(
                        !lr.intersects(lcr),
                        "U10r ({vp_w}x{vp_h}): label {i} overlaps Lasso caption {lcr:?}"
                    );
                }
            }
            for (i, ilr) in stack.last_integral_label_rects.iter().enumerate() {
                for (k, mr) in stack.last_predicted_mirror_rects.iter().enumerate() {
                    assert!(
                        !ilr.intersects(*mr),
                        "U10r ({vp_w}x{vp_h}): integral label {i} {ilr:?} overlaps downward mirror trace {k} {mr:?}"
                    );
                }
                for (k, sr) in stack.last_spectrum_ink_rects.iter().enumerate() {
                    assert!(
                        !ilr.intersects(*sr),
                        "U10r ({vp_w}x{vp_h}): integral label {i} {ilr:?} overlaps spectrum/stem ink {k} {sr:?}"
                    );
                }
            }
            // U16: 2D structure bounding box must occupy >= 55% of Zone 2 card height
            let card_r = stack
                .last_structure_card_rect
                .expect("Zone 2 structure card rect recorded");
            let bbox_r = stack
                .last_structure_bbox_rect
                .expect("Zone 2 structure bbox rect recorded");
            assert!(
                bbox_r.height() >= 0.55 * card_r.height(),
                "U16 ({vp_w}x{vp_h}): structure bbox height {:.1} < 55% of card height {:.1}",
                bbox_r.height(),
                card_r.height()
            );

            // U18: HSQC mini-plot height >= 70px, all markers contained inside plot, 50/100/150 ticks present
            let hsqc_plot = stack.last_hsqc_plot_rect.expect("HSQC plot rect recorded");
            assert!(
                hsqc_plot.height() >= 70.0,
                "U18 ({vp_w}x{vp_h}): HSQC plot height {:.1} < 70.0",
                hsqc_plot.height()
            );
            assert!(
                !stack.last_hsqc_marker_rects.is_empty(),
                "U18 ({vp_w}x{vp_h}): expected HSQC markers to be recorded"
            );
            for (mi, mr) in stack.last_hsqc_marker_rects.iter().enumerate() {
                assert!(
                    hsqc_plot.contains_rect(*mr),
                    "U18 ({vp_w}x{vp_h}): HSQC marker {mi} {mr:?} overflows {hsqc_plot:?}"
                );
            }
            for req_c in [50.0_f64, 100.0, 150.0] {
                assert!(
                    stack
                        .last_hsqc_c13_ticks
                        .iter()
                        .any(|&t| (t - req_c).abs() < 1e-6),
                    "U18 ({vp_w}x{vp_h}): missing {req_c} 13C tick in {:?}",
                    stack.last_hsqc_c13_ticks
                );
            }
            // Verify 13C tick labels align vertically to `inner_plot`, matching marker projection.
            let marker_pad = 5.5_f32
                .min(hsqc_plot.width() * 0.2)
                .min(hsqc_plot.height() * 0.2);
            let inner_plot = hsqc_plot.shrink(marker_pad);
            let (mut c_min, mut c_max) = (f64::INFINITY, f64::NEG_INFINITY);
            for cp in &stack.cross_peaks_2d {
                if cp.f1_ppm.is_finite() {
                    c_min = c_min.min(cp.f1_ppm);
                    c_max = c_max.max(cp.f1_ppm);
                }
            }
            let c_span_raw = (c_max - c_min).max(20.0);
            let c_pad = (c_span_raw * 0.16).max(20.0);
            let f1_lo = (c_min - c_pad).clamp(-10.0, 0.0);
            let f1_hi = (c_max + c_pad).max(168.0);
            let expected_y_100 = inner_plot.top()
                + (((100.0 - f1_lo) / (f1_hi - f1_lo)) as f32) * inner_plot.height();
            let tick_100_pos = out.shapes.iter().find_map(|c| match &c.shape {
                egui::Shape::Text(t) if t.galley.text() == "100" && t.pos.x < hsqc_plot.left() => {
                    Some(t.pos)
                }
                _ => None,
            });
            if let Some(tp) = tick_100_pos {
                assert!(
                    (tp.y - expected_y_100).abs() <= 8.0,
                    "HSQC 100 ppm tick y={} should align near inner_plot y={expected_y_100}",
                    tp.y
                );
            }
        }
    }
}

#[test]
fn test_r8_n4r_small_molecule_1600x900_and_810_all_7_labels_launch_and_refined() {
    use nmr_gui::stack1d_panel::InspectorTab1d;

    let mut octet = ChemDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
    let (tr, rois) = build_showcase_small_molecule_1h_trace();
    let mut stack = Stack1dState::with_traces(vec![tr]);
    stack.ref_trace_idx = 0;
    stack.roi_regions = rois;
    stack.target_total_protons = 12.0;
    stack.fit_full_ppm_bounds();
    stack.refresh_active_trace_peaks_and_multiplets();
    stack.analyze_active_trace_multiplets();
    stack.sync_from_octet_workbench(&octet, &[]);
    // Mirror the exact initial launch state of Small Molecule mode (predicted mirror ON, no lasso, drawer open)
    stack.predicted_overlay_spectrum = Some(
        nmr_gui::workbook::build_showcase_small_molecule_1h_trace()
            .0
            .raw_spec
            .as_ref()
            .unwrap()
            .0
            .clone(),
    );
    stack.predicted_overlay_label = "Predicted 1H".to_string();
    stack.show_predicted_overlay = true;
    stack.predicted_overlay_mirror = true;
    stack.selected_inspector_tab = InspectorTab1d::Signals;
    stack.bottom_drawer_open = true;

    let ctx = egui::Context::default();
    let req_centers = [
        "7.980", "7.540", "7.100", "6.940", "4.340", "2.350", "1.370",
    ];
    for phase in ["launch", "refined"] {
        if phase == "refined" {
            let _ = stack.refine_all_signals_with_qm();
            stack.selected_signal_idx = stack
                .fitted_signals
                .iter()
                .position(|s| (s.center_ppm - 7.540).abs() < 0.05);
        }
        // Check 1600x757, 1600x820 (actual CentralPanel height inside 1600x900 chrome), and 1600x900
        for &(vp_w, vp_h) in &[
            (1600.0_f32, 757.0_f32),
            (1600.0_f32, 820.0_f32),
            (1600.0_f32, 900.0_f32),
        ] {
            let vp = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(vp_w, vp_h));
            let out = run_two_passes(&ctx, vp_w, vp_h, |ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    render_small_molecule_3zone_workbench(ui, &mut stack, &mut octet);
                });
            });
            let audit = audit_text_layout(&out.shapes, vp);
            assert!(
                audit.clipped.is_empty(),
                "R7-B2 ({phase} {vp_w}x{vp_h}): clipped {:?}",
                audit.clipped
            );
            assert!(
                audit.overlapping.is_empty(),
                "R7-B2 ({phase} {vp_w}x{vp_h}): overlapping {:?}",
                audit.overlapping
            );
            for center_lbl in req_centers {
                assert!(
                    audit.texts.iter().any(|t| t.text.trim() == center_lbl),
                    "R7-B2/N4r ({phase} {vp_w}x{vp_h}): missing analyte center label {center_lbl:?} in {:?}",
                    audit
                        .texts
                        .iter()
                        .map(|t| t.text.as_str())
                        .collect::<Vec<_>>()
                );
            }
            assert_eq!(
                stack.last_integral_label_rects.len(),
                7,
                "R7-B2 ({phase} {vp_w}x{vp_h}): expected 7 integral labels"
            );
            for (i, lr) in stack.last_label_rects.iter().enumerate() {
                for (k, ir) in stack.last_integral_curve_rects.iter().enumerate() {
                    assert!(
                        !lr.intersects(*ir),
                        "R7-B2 ({phase} {vp_w}x{vp_h}): label {i} overlaps integral segment {k}"
                    );
                }
                if !stack.last_integral_label_rects.contains(lr) {
                    for (k, sr) in stack.last_spectrum_ink_rects.iter().enumerate() {
                        assert!(
                            !lr.intersects(*sr),
                            "R7-B2 ({phase} {vp_w}x{vp_h}): label {i} overlaps spectrum/stem ink {k}"
                        );
                    }
                }
            }
        }
    }
}
