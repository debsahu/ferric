//! Integration tests for `nmr_gui::project_bridge` (`.ferric` workbench state bridge,
//! starting-point hydration, `#p=v1:` URL share links, and drag-and-drop archive sniffing).

use nmr_core::archive_io::{ArrayCodec, ZipWriter};
use nmr_core::project::{
    encode_share_fragment_with_title_mode, load_project_bytes, save_project_bytes, AssetStorage,
    ProjectKind, SanitizeOptions, StorageMode, BUILTIN_STARTING_POINT_IDS,
    SHARE_FRAGMENT_WARN_BYTES,
};
use nmr_core::session::WorkbenchSessionState;
use nmr_gui::chem_canvas::ChemDrawPanel;
use nmr_gui::project_bridge::{
    apply_project_to_workbench, capture_project_from_workbench, create_share_link_from_workbench,
    hydrate_builtin_starting_point, is_ferric_project_drop, project_from_share_fragment,
    WorkbenchCaptureOptions,
};
use nmr_gui::stack1d_panel::{InspectorTab1d, Stack1dState, ToolMode1d};
use nmr_gui::workbook::build_showcase_small_molecule_1h_trace;

fn build_ethyl_2_acetoxybenzoate_workbench() -> (WorkbenchSessionState, Stack1dState, ChemDrawPanel)
{
    let session = WorkbenchSessionState {
        protein_name: "Ethyl 2-acetoxybenzoate".to_string(),
        ..WorkbenchSessionState::default()
    };
    let octet = ChemDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
    let (tr, rois) = build_showcase_small_molecule_1h_trace();
    let mut stack = Stack1dState::with_traces(vec![tr]);
    stack.ref_trace_idx = 0;
    stack.roi_regions = rois;
    stack.target_total_protons = 12.0;
    stack.solvent_choice = "CDCl3".to_string();
    stack.small_mol_3zone_mode = true;
    stack.tool_mode = ToolMode1d::Multiplet;
    stack.selected_inspector_tab = InspectorTab1d::Signals;
    stack.show_j_trees = false;
    stack.show_multiplet_boxes = true;
    stack.peak_labels_in_hz = true;
    stack.show_residual_trace = true;
    stack.fit_full_ppm_bounds();
    stack.view_ppm_min = 0.8;
    stack.view_ppm_max = 8.4;
    stack.refresh_active_trace_peaks_and_multiplets();
    stack.analyze_active_trace_multiplets();
    stack.sync_from_octet_workbench(&octet, &[]);
    if !stack.fitted_signals.is_empty() {
        let _ = stack.refine_signal_with_qm(0);
    }
    (session, stack, octet)
}

fn assert_f64_close(got: f64, exp: f64, label: &str) {
    let scale = exp.abs().max(1.0);
    assert!(
        (got - exp).abs() <= 1e-12 * scale,
        "{label} mismatch: got {got}, expected {exp}"
    );
}

fn assert_peaks_close(
    got: &[nmr_gui::stack1d_panel::Peak1dEntry],
    exp: &[nmr_gui::stack1d_panel::Peak1dEntry],
) {
    assert_eq!(got.len(), exp.len());
    for (i, (g, e)) in got.iter().zip(exp.iter()).enumerate() {
        assert_f64_close(g.ppm, e.ppm, &format!("peak[{i}].ppm"));
        assert_f64_close(g.hz, e.hz, &format!("peak[{i}].hz"));
        assert_f64_close(g.height, e.height, &format!("peak[{i}].height"));
        assert_f64_close(g.snr, e.snr, &format!("peak[{i}].snr"));
        assert_f64_close(g.fwhm_hz, e.fwhm_hz, &format!("peak[{i}].fwhm_hz"));
        assert_eq!(g.note, e.note, "peak[{i}].note");
        assert_eq!(
            g.is_solvent_or_impurity, e.is_solvent_or_impurity,
            "peak[{i}].is_solvent_or_impurity"
        );
    }
}

#[test]
fn ethyl_2_acetoxybenzoate_lossless_and_bit_groomed_round_trip() {
    let (session, stack, octet) = build_ethyl_2_acetoxybenzoate_workbench();
    assert!(octet.scene.atoms.len() >= 15);
    assert!(octet.scene.bonds.len() >= 15);
    assert!(!stack.picked_peaks.is_empty());
    assert_eq!(stack.roi_regions.len(), 7);
    assert!(!stack.fitted_signals.is_empty());

    let orig_tr = &stack.traces[0];
    let orig_raw_y = orig_tr.raw_intensities().to_vec();
    let orig_work_y = orig_tr.intensities().to_vec();
    let orig_imag = orig_tr
        .raw_spec
        .as_ref()
        .and_then(|a| a.0.imag.clone())
        .expect("demo 1H trace carries imaginary channel");

    // 1. Lossless round-trip (`ShuffleDeltaDeflateF64`, bit-exact IEEE-754 f64).
    let opts = WorkbenchCaptureOptions {
        project_id: "ethyl-ester-rt",
        title: "Ethyl 2-acetoxybenzoate Round-Trip",
        description: "12-spin QM demo state snapshot",
        authors: vec!["NMR Lab".to_string()],
        tags: vec!["small-molecule".to_string(), "1h".to_string()],
        kind: ProjectKind::Project,
        storage_mode: StorageMode::Embedded,
        bit_groom_bits: None,
        created_utc: "2026-12-20T00:00:00Z",
        updated_utc: "2026-12-20T01:00:00Z",
        sanitize: None,
        private_notes: Some("Internal check note".to_string()),
    };
    let captured = capture_project_from_workbench(&session, &stack, &octet, &opts)
        .expect("capture lossless project");
    let lossless_bytes = save_project_bytes(&captured).expect("save lossless .ferric bytes");
    let loaded = load_project_bytes(&lossless_bytes).expect("load lossless .ferric bytes");

    assert!(loaded.spectra.iter().any(|s| {
        matches!(
            s.storage,
            AssetStorage::Embedded {
                codec: ArrayCodec::ShuffleDeltaDeflateF64,
                ..
            }
        )
    }));

    let mut dst_session = WorkbenchSessionState::default();
    let mut dst_stack = Stack1dState::default();
    let mut dst_octet = ChemDrawPanel::new();
    let summary =
        apply_project_to_workbench(&loaded, &mut dst_session, &mut dst_stack, &mut dst_octet)
            .expect("apply lossless project");

    assert!(!summary.opened_as_untitled_copy);
    assert!(summary.restored_small_molecule);
    assert_eq!(summary.restored_traces, 1);
    assert_eq!(summary.restored_peaks, stack.picked_peaks.len());
    assert_eq!(summary.restored_rois, stack.roi_regions.len());
    assert_eq!(summary.restored_fitted_signals, stack.fitted_signals.len());
    assert_eq!(summary.restored_atoms, octet.scene.atoms.len());
    assert_eq!(summary.restored_bonds, octet.scene.bonds.len());
    assert!(summary.missing_or_linked_spectra.is_empty());

    // Molecule atoms & bonds exact match.
    assert_eq!(dst_octet.scene.atoms.len(), octet.scene.atoms.len());
    for (a, b) in dst_octet.scene.atoms.iter().zip(octet.scene.atoms.iter()) {
        assert_eq!(a.label, b.label);
        assert!((a.x - b.x).abs() < 1e-12);
        assert!((a.y - b.y).abs() < 1e-12);
    }
    assert_eq!(dst_octet.scene.bonds.len(), octet.scene.bonds.len());
    for (a, b) in dst_octet.scene.bonds.iter().zip(octet.scene.bonds.iter()) {
        assert_eq!((a.a, a.b, a.order, a.stereo), (b.a, b.b, b.order, b.stereo));
    }
    assert_eq!(dst_octet.prediction_solvent, "CDCl3");
    assert!((dst_octet.spectrometer_mhz - 600.13).abs() < 1e-9);

    // Peaks, ROIs, fits, view bounds, tool mode, and overlay toggles preserved.
    assert_peaks_close(&dst_stack.picked_peaks, &stack.picked_peaks);
    assert_eq!(dst_stack.roi_regions, stack.roi_regions);
    assert_eq!(dst_stack.fitted_signals.len(), stack.fitted_signals.len());
    for (idx, (dst_s, src_s)) in dst_stack
        .fitted_signals
        .iter()
        .zip(stack.fitted_signals.iter())
        .enumerate()
    {
        assert_eq!(dst_s.signal_id, src_s.signal_id);
        assert_eq!(dst_s.multiplicity, src_s.multiplicity);
        assert_eq!(
            dst_s.signed_couplings_hz.len(),
            src_s.signed_couplings_hz.len()
        );
        for (j, (&gj, &ej)) in dst_s
            .signed_couplings_hz
            .iter()
            .zip(src_s.signed_couplings_hz.iter())
            .enumerate()
        {
            assert_f64_close(gj, ej, &format!("signal[{idx}].coupling[{j}]"));
        }
        assert_eq!(dst_s.qm_refined, src_s.qm_refined);
        assert_eq!(dst_s.last_qm_fit.is_some(), src_s.last_qm_fit.is_some());
    }
    assert_eq!(dst_stack.tool_mode, ToolMode1d::Multiplet);
    assert_eq!(dst_stack.selected_inspector_tab, InspectorTab1d::Signals);
    assert_eq!(dst_stack.view_ppm_min.to_bits(), 0.8_f64.to_bits());
    assert_eq!(dst_stack.view_ppm_max.to_bits(), 8.4_f64.to_bits());
    assert!(!dst_stack.show_j_trees);
    assert!(dst_stack.show_multiplet_boxes);
    assert!(dst_stack.peak_labels_in_hz);
    assert!(dst_stack.show_residual_trace);
    assert!(dst_stack.small_mol_3zone_mode);
    assert!(dst_stack.structure_h_topology.is_some());

    // Bit-exact lossless trace intensities (`raw_y`, `intensities`, and `imag`).
    let dst_tr = &dst_stack.traces[0];
    assert_eq!(dst_tr.raw_intensities().len(), orig_raw_y.len());
    for (i, (&got, &exp)) in dst_tr
        .raw_intensities()
        .iter()
        .zip(orig_raw_y.iter())
        .enumerate()
    {
        assert_eq!(
            got.to_bits(),
            exp.to_bits(),
            "raw_y mismatch at sample {i}: {got} vs {exp}"
        );
    }
    for (i, (&got, &exp)) in dst_tr
        .intensities()
        .iter()
        .zip(orig_work_y.iter())
        .enumerate()
    {
        assert_eq!(
            got.to_bits(),
            exp.to_bits(),
            "working_y mismatch at sample {i}: {got} vs {exp}"
        );
    }
    let dst_imag = dst_tr
        .raw_spec
        .as_ref()
        .and_then(|a| a.0.imag.as_ref())
        .expect("restored imaginary channel");
    for (i, (&got, &exp)) in dst_imag.iter().zip(orig_imag.iter()).enumerate() {
        assert_eq!(
            got.to_bits(),
            exp.to_bits(),
            "imag mismatch at sample {i}: {got} vs {exp}"
        );
    }

    // 2. Opt-in Zender 12-bit bit-grooming round-trip (< 1e-3 relative RMS).
    let bg_opts = WorkbenchCaptureOptions {
        bit_groom_bits: Some(12),
        ..opts.clone()
    };
    let bg_captured = capture_project_from_workbench(&session, &stack, &octet, &bg_opts)
        .expect("capture bit-groomed project");
    let bg_bytes = save_project_bytes(&bg_captured).expect("save bit-groomed .ferric bytes");
    assert!(
        bg_bytes.len() < lossless_bytes.len(),
        "expected bit-groomed archive ({} B) smaller than lossless ({} B)",
        bg_bytes.len(),
        lossless_bytes.len()
    );
    let bg_loaded = load_project_bytes(&bg_bytes).expect("load bit-groomed .ferric bytes");
    assert!(bg_loaded.spectra.iter().any(|s| {
        matches!(
            s.storage,
            AssetStorage::Embedded {
                codec: ArrayCodec::BitGroomedShuffleDeltaDeflateF32 {
                    keep_mantissa_bits: 12
                },
                ..
            }
        )
    }));
    let mut bg_session = WorkbenchSessionState::default();
    let mut bg_stack = Stack1dState::default();
    let mut bg_octet = ChemDrawPanel::new();
    apply_project_to_workbench(&bg_loaded, &mut bg_session, &mut bg_stack, &mut bg_octet)
        .expect("apply bit-groomed project");

    let bg_y = bg_stack.traces[0].raw_intensities();
    assert_eq!(bg_y.len(), orig_raw_y.len());
    let mut sq_err = 0.0_f64;
    let mut sq_ref = 0.0_f64;
    for (&got, &exp) in bg_y.iter().zip(orig_raw_y.iter()) {
        let d = got - exp;
        sq_err += d * d;
        sq_ref += exp * exp;
    }
    let rel_rms = (sq_err / sq_ref.max(1e-30)).sqrt();
    eprintln!(
        "archive sizes: lossless={} B, bit_groom_12={} B, rel_rms={rel_rms:.3e}",
        lossless_bytes.len(),
        bg_bytes.len()
    );
    assert!(
        rel_rms < 1e-3,
        "bit-groomed 12-bit rel RMS {rel_rms:.3e} exceeded 1e-3"
    );

    // Invalid bit_groom_bits rejected cleanly.
    let bad0 = WorkbenchCaptureOptions {
        bit_groom_bits: Some(0),
        ..opts.clone()
    };
    assert!(capture_project_from_workbench(&session, &stack, &octet, &bad0).is_err());
    let bad24 = WorkbenchCaptureOptions {
        bit_groom_bits: Some(24),
        ..opts
    };
    assert!(capture_project_from_workbench(&session, &stack, &octet, &bad24).is_err());
}

#[test]
fn storage_modes_and_sanitization_work_end_to_end() {
    let (session, stack, octet) = build_ethyl_2_acetoxybenzoate_workbench();

    for mode in [
        StorageMode::Embedded,
        StorageMode::AutoHybrid {
            max_embed_bytes: 25_000_000,
        },
        StorageMode::Linked,
        StorageMode::Compact,
    ] {
        let opts = WorkbenchCaptureOptions {
            project_id: "mode-test",
            title: "Mode Check",
            description: "Loaded from /Users/example/data/run.fid",
            authors: vec!["Alice".to_string()],
            tags: vec!["test".to_string()],
            kind: ProjectKind::Project,
            storage_mode: mode,
            bit_groom_bits: None,
            created_utc: "2026-12-20T00:00:00Z",
            updated_utc: "2026-12-20T00:00:00Z",
            sanitize: Some(SanitizeOptions::default()),
            private_notes: Some("secret lab note".to_string()),
        };
        let proj = capture_project_from_workbench(&session, &stack, &octet, &opts)
            .expect("capture project for storage mode");
        assert!(proj.authors.is_empty());
        assert!(proj.created_utc.is_empty());
        assert!(proj.updated_utc.is_empty());
        assert!(proj.private_notes.is_none());
        assert!(!proj.description.contains("/Users/"));

        let bytes = save_project_bytes(&proj).expect("save bytes");
        let loaded = load_project_bytes(&bytes).expect("load bytes");
        let mut s = WorkbenchSessionState::default();
        let mut st = Stack1dState::default();
        let mut oc = ChemDrawPanel::new();
        let summary =
            apply_project_to_workbench(&loaded, &mut s, &mut st, &mut oc).expect("apply bytes");
        assert!(summary.restored_small_molecule);
        assert_eq!(summary.restored_atoms, octet.scene.atoms.len());
        match mode {
            StorageMode::Embedded | StorageMode::AutoHybrid { .. } => {
                assert_eq!(summary.restored_traces, 1);
                assert!(summary.missing_or_linked_spectra.is_empty());
            }
            StorageMode::Linked | StorageMode::Compact => {
                assert_eq!(summary.restored_traces, 0);
                assert!(!summary.missing_or_linked_spectra.is_empty());
            }
        }
    }
}

#[test]
fn all_eight_starting_points_hydrate_and_apply_cleanly() {
    for starter_id in BUILTIN_STARTING_POINT_IDS {
        let proj = hydrate_builtin_starting_point(starter_id)
            .unwrap_or_else(|e| panic!("hydrate {starter_id} failed: {e}"));
        assert_eq!(proj.kind, ProjectKind::StartingPoint);

        let bytes =
            save_project_bytes(&proj).unwrap_or_else(|e| panic!("save {starter_id} failed: {e}"));
        let loaded =
            load_project_bytes(&bytes).unwrap_or_else(|e| panic!("load {starter_id} failed: {e}"));

        // Start from a populated workbench so blank starter must actively clear it.
        let (mut session, mut stack, mut octet) = build_ethyl_2_acetoxybenzoate_workbench();
        let summary = apply_project_to_workbench(&loaded, &mut session, &mut stack, &mut octet)
            .unwrap_or_else(|e| panic!("apply {starter_id} failed: {e}"));
        assert!(
            summary.opened_as_untitled_copy,
            "{starter_id} must open as an untitled copy"
        );

        match starter_id {
            "small-mol-ethyl-2-acetoxybenzoate" => {
                assert!(summary.restored_small_molecule);
                assert!(summary.restored_atoms >= 15);
                assert!(summary.restored_bonds >= 15);
                // 1H (~600.13 MHz) + predicted 13C (~150.90 MHz) synthesized from recipe (N3b).
                assert_eq!(summary.restored_traces, 2);
                assert_eq!(stack.traces[0].len(), 32_768);
                assert_eq!(summary.restored_rois, 7);
            }
            "small-mol-aspirin-1h-13c" | "small-mol-ibuprofen-chiral" => {
                assert!(summary.restored_small_molecule);
                assert!(summary.restored_atoms >= 10);
                assert!(summary.restored_bonds >= 10);
                // 1H (400 MHz) + predicted 13C (~100.58 MHz) synthesized from recipe (N3b).
                assert_eq!(summary.restored_traces, 2);
                assert_eq!(stack.traces[0].len(), 32_768);
                let expected_h = if starter_id == "small-mol-aspirin-1h-13c" {
                    8.0
                } else {
                    18.0
                };
                assert!(
                    (stack.target_total_protons - expected_h).abs() < 1e-6,
                    "{starter_id} expected target_total_protons={expected_h}, got {}",
                    stack.target_total_protons
                );
                let sum_h: f64 = (0..stack.roi_regions.len())
                    .map(|i| stack.normalized_roi_integral(i))
                    .sum();
                assert!(
                    (sum_h - expected_h).abs() <= 0.5,
                    "{starter_id} expected calibrated ROI sum ~{expected_h}H (±0.5H), got {sum_h:.3}H"
                );
                let has_nonzero_arom_j = stack.detected_multiplets.iter().any(|m| {
                    (6.8..=8.4).contains(&m.center_ppm) && m.j_values_hz().iter().any(|&j| j > 1.0)
                });
                assert!(
                    has_nonzero_arom_j,
                    "{starter_id} must exhibit non-zero aromatic J couplings, got multiplets: {:?}",
                    stack
                        .detected_multiplets
                        .iter()
                        .map(|m| (m.center_ppm, m.j_values_hz()))
                        .collect::<Vec<_>>()
                );
            }
            "protein-gb1-idp-hn" => {
                assert_eq!(loaded.title, "GB1 Backbone (56 aa)");
                assert!(!loaded.tags.iter().any(|t| t == "idp"));
                assert!(!loaded.spectra.is_empty());
            }
            "blank-small-molecule" => {
                assert!(summary.restored_small_molecule);
                assert_eq!(octet.scene.atoms.len(), 0);
                assert_eq!(octet.scene.bonds.len(), 0);
                assert!(stack.traces.is_empty());
                assert!(stack.picked_peaks.is_empty());
                assert!(stack.roi_regions.is_empty());
            }
            _ => {
                assert!(!loaded.spectra.is_empty());
            }
        }
    }

    assert!(hydrate_builtin_starting_point("does-not-exist").is_err());
}

#[test]
fn template_load_marks_opened_as_untitled_copy() {
    let (session, stack, octet) = build_ethyl_2_acetoxybenzoate_workbench();
    let opts = WorkbenchCaptureOptions {
        project_id: "lab-template-1h",
        title: "Lab 1H SOP Template",
        kind: ProjectKind::Template,
        storage_mode: StorageMode::Compact,
        ..WorkbenchCaptureOptions::default()
    };
    let template =
        capture_project_from_workbench(&session, &stack, &octet, &opts).expect("capture template");
    let bytes = save_project_bytes(&template).expect("save .ferric-template bytes");
    let loaded = load_project_bytes(&bytes).expect("load .ferric-template bytes");
    assert_eq!(loaded.kind, ProjectKind::Template);

    let mut dst_session = WorkbenchSessionState::default();
    let mut dst_stack = Stack1dState::default();
    let mut dst_octet = ChemDrawPanel::new();
    let summary =
        apply_project_to_workbench(&loaded, &mut dst_session, &mut dst_stack, &mut dst_octet)
            .expect("apply template");
    assert!(summary.opened_as_untitled_copy);
    assert_eq!(summary.kind, ProjectKind::Template);
    assert_eq!(summary.restored_atoms, octet.scene.atoms.len());
}

#[test]
fn share_link_round_trips_and_stays_under_8kib() {
    let (session, stack, octet) = build_ethyl_2_acetoxybenzoate_workbench();
    let link = create_share_link_from_workbench(
        "https://ferric.nmr.example/",
        &session,
        &stack,
        &octet,
        "Ethyl 2-acetoxybenzoate Share",
        true,
    )
    .expect("create share link");

    assert!(link.fragment.starts_with("#p=v1:"));
    assert!(link.url.starts_with("https://ferric.nmr.example/#p=v1:"));
    assert_eq!(link.byte_len, link.fragment.len());
    assert!(
        link.byte_len < SHARE_FRAGMENT_WARN_BYTES,
        "expected share fragment < 8 KiB, got {} B",
        link.byte_len
    );
    eprintln!("share_link byte_len (sanitize=true) = {} B", link.byte_len);
    assert!(!link.exceeds_warn_threshold);
    assert!(link.warning.is_none());

    let link_keep_title = create_share_link_from_workbench(
        "https://ferric.nmr.example/",
        &session,
        &stack,
        &octet,
        "Ethyl 2-acetoxybenzoate Share",
        false,
    )
    .expect("create share link keeping safe title");
    assert!(link_keep_title.fragment.starts_with("#p=v1:"));
    assert!(
        link_keep_title.byte_len < SHARE_FRAGMENT_WARN_BYTES,
        "expected unsanitized-title share fragment < 8 KiB, got {} B",
        link_keep_title.byte_len
    );
    eprintln!(
        "share_link byte_len (sanitize=false) = {} B",
        link_keep_title.byte_len
    );
    assert_ne!(
        link.fragment, link_keep_title.fragment,
        "toggling sanitize must produce distinct refreshed share fragments"
    );

    let decoded = project_from_share_fragment(&link.fragment).expect("decode share fragment");
    assert_eq!(decoded.title, "[redacted-title]");
    assert_eq!(decoded.project_id, "sanitized-project");
    assert_eq!(decoded.session.protein_name, "[redacted]");

    let decoded_keep =
        project_from_share_fragment(&link_keep_title.fragment).expect("decode keep-title fragment");
    assert_eq!(decoded_keep.title, "Ethyl 2-acetoxybenzoate Share");
    assert_eq!(decoded_keep.project_id, "share-snapshot");
    assert_eq!(decoded_keep.session.protein_name, "Ethyl 2-acetoxybenzoate");
    let mut dst_session = WorkbenchSessionState::default();
    let mut dst_stack = Stack1dState::default();
    let mut dst_octet = ChemDrawPanel::new();
    let summary =
        apply_project_to_workbench(&decoded, &mut dst_session, &mut dst_stack, &mut dst_octet)
            .expect("apply share link project");

    assert!(summary.opened_as_untitled_copy);
    assert!(summary.restored_small_molecule);
    assert_eq!(dst_octet.scene.atoms.len(), octet.scene.atoms.len());
    assert_eq!(dst_octet.scene.bonds.len(), octet.scene.bonds.len());
    assert_eq!(dst_octet.prediction_solvent, "CDCl3");
    assert_eq!(dst_stack.roi_regions, stack.roi_regions);
    assert_peaks_close(&dst_stack.picked_peaks, &stack.picked_peaks);
    assert_eq!(dst_stack.tool_mode, ToolMode1d::Multiplet);
    assert_eq!(dst_stack.view_ppm_min, stack.view_ppm_min);
    assert_eq!(dst_stack.view_ppm_max, stack.view_ppm_max);

    assert!(project_from_share_fragment("#unrelated").is_err());
    assert!(project_from_share_fragment("").is_err());
}

#[test]
fn share_link_both_modes_scrub_secrets_and_host_paths() {
    let (mut session, mut stack, octet) = build_ethyl_2_acetoxybenzoate_workbench();
    session.protein_name = "Ethyl /Users/alice/private/prot.str".to_string();
    session
        .load_warnings
        .push("Loaded /Users/alice/secret/sample.fid".to_string());
    if let Some(pk) = stack.picked_peaks.first_mut() {
        pk.note = "Peak from /Users/alice/data/1h.ucsf".to_string();
    }

    let link_true = create_share_link_from_workbench(
        "https://ferric.nmr.example/",
        &session,
        &stack,
        &octet,
        "Safe Ethyl Study /Users/alice/secret/run.fid",
        true,
    )
    .expect("create sanitized share link");
    let link_false = create_share_link_from_workbench(
        "https://ferric.nmr.example/",
        &session,
        &stack,
        &octet,
        "Safe Ethyl Study /Users/alice/secret/run.fid",
        false,
    )
    .expect("create title-retained share link");

    assert_ne!(link_true.fragment, link_false.fragment);

    let dec_true = project_from_share_fragment(&link_true.fragment).expect("decode true");
    let dec_false = project_from_share_fragment(&link_false.fragment).expect("decode false");
    assert_eq!(dec_true.title, "[redacted-title]");
    assert_eq!(dec_true.session.protein_name, "[redacted]");
    assert!(dec_false.title.contains("Safe Ethyl Study"));

    for (mode, dec) in [(true, &dec_true), (false, &dec_false)] {
        let json_str = serde_json::to_string(dec).expect("serialize decoded share project");
        assert!(dec.session.load_warnings.is_empty());
        for forbidden in [
            "/Users/alice",
            "sample.fid",
            "run.fid",
            "prot.str",
            "1h.ucsf",
        ] {
            assert!(
                !json_str.contains(forbidden),
                "workbench share link (sanitize={mode}) leaked {forbidden:?}"
            );
        }
    }

    // Verify encode_share_fragment_with_title_mode (used by create_share_link_from_workbench)
    // unconditionally scrubs N4 secret keys and host paths for both sanitize=true and sanitize=false.
    let mut secret_proj = nmr_core::project::FerricProject::new(
        "ethyl-n4-id",
        "Ethyl Safe Title",
        WorkbenchSessionState {
            protein_name: "Ethyl /Users/alice/private/prot.str".to_string(),
            load_warnings: vec!["Loaded /Users/alice/secret/sample.fid".to_string()],
            ..WorkbenchSessionState::default()
        },
    );
    secret_proj.description = "Path /Users/alice/secret/run.fid".to_string();
    secret_proj.authors = vec!["Dr. Secret".to_string()];
    secret_proj.created_utc = "2026-12-01T10:00:00Z".to_string();
    secret_proj.updated_utc = "2026-12-01T11:00:00Z".to_string();
    secret_proj.private_notes = Some("SECRET_LAB_NOTE".to_string());
    secret_proj.storage_mode = StorageMode::Compact;
    secret_proj.small_molecule = Some(serde_json::json!({
        "smiles": "CC(=O)Oc1ccccc1C(=O)OCC",
        "inchikey": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
        "api_key": "sk-LEAK-API-KEY",
        "token": "tok-LEAK-TOKEN",
        "password": "pw-LEAK-PASSWORD",
    }));
    secret_proj.sync_manifest();

    let enc_true = encode_share_fragment_with_title_mode(&secret_proj, true).expect("encode true");
    let enc_false =
        encode_share_fragment_with_title_mode(&secret_proj, false).expect("encode false");
    assert_ne!(enc_true.fragment, enc_false.fragment);

    let sec_true = project_from_share_fragment(&enc_true.fragment).expect("decode sec true");
    let sec_false = project_from_share_fragment(&enc_false.fragment).expect("decode sec false");
    assert_eq!(sec_true.title, "[redacted-title]");
    assert_eq!(sec_false.title, "Ethyl Safe Title");

    for (mode, dec) in [(true, &sec_true), (false, &sec_false)] {
        let json_str = serde_json::to_string(dec).expect("serialize decoded secret test");
        assert!(dec.session.load_warnings.is_empty());
        assert_eq!(
            dec.small_molecule.as_ref().unwrap()["smiles"],
            "CC(=O)Oc1ccccc1C(=O)OCC"
        );
        for forbidden in [
            "api_key",
            "token",
            "password",
            "sk-LEAK-API-KEY",
            "tok-LEAK-TOKEN",
            "pw-LEAK-PASSWORD",
            "/Users/alice",
            "Dr. Secret",
            "2026-12-01T10:00:00Z",
            "SECRET_LAB_NOTE",
        ] {
            assert!(
                !json_str.contains(forbidden),
                "encoded share link (sanitize={mode}) leaked {forbidden:?}"
            );
        }
    }
}

#[test]
fn share_link_from_populated_protein_and_small_mol_demo_stays_under_8kib() {
    let (mut session, stack, octet) = build_ethyl_2_acetoxybenzoate_workbench();
    // Simulate default demo session carrying 700+ unrelated Ubiquitin protein peaks.
    for i in 0..700 {
        session.peaks.push(nmr_core::peaks::Peak::hsqc(
            6.5 + (i % 40) as f64 * 0.08,
            105.0 + (i % 30) as f64 * 0.9,
        ));
    }
    let link = create_share_link_from_workbench(
        "https://ferric.nmr.example/",
        &session,
        &stack,
        &octet,
        "Default Demo Share",
        true,
    )
    .expect("create share link from populated default demo");
    assert!(
        link.byte_len < SHARE_FRAGMENT_WARN_BYTES,
        "default demo share link must stay < 8 KiB, got {} B",
        link.byte_len
    );
}

#[test]
fn is_ferric_project_drop_detects_valid_archives_and_rejects_unrelated_files() {
    let (session, stack, octet) = build_ethyl_2_acetoxybenzoate_workbench();

    let proj = capture_project_from_workbench(
        &session,
        &stack,
        &octet,
        &WorkbenchCaptureOptions {
            storage_mode: StorageMode::Compact,
            ..WorkbenchCaptureOptions::default()
        },
    )
    .expect("capture project");
    let proj_bytes = save_project_bytes(&proj).expect("save project bytes");

    let tpl = capture_project_from_workbench(
        &session,
        &stack,
        &octet,
        &WorkbenchCaptureOptions {
            kind: ProjectKind::Template,
            storage_mode: StorageMode::Compact,
            ..WorkbenchCaptureOptions::default()
        },
    )
    .expect("capture template");
    let tpl_bytes = save_project_bytes(&tpl).expect("save template bytes");

    // Extension matching.
    assert!(is_ferric_project_drop("sample.ferric", &[]));
    assert!(is_ferric_project_drop("SOP.FERRIC-TEMPLATE", &[]));
    // Magic-byte sniffing even when renamed.
    assert!(is_ferric_project_drop("renamed.zip", &proj_bytes));
    assert!(is_ferric_project_drop("blob.bin", &tpl_bytes));

    // Reject unrelated files and generic/wrong-mimetype ZIP archives.
    assert!(!is_ferric_project_drop("spectrum.ucsf", b"SPARKY_DATA"));
    assert!(!is_ferric_project_drop("notes.txt", b"hello world"));
    assert!(!is_ferric_project_drop("short.zip", b"PK\x03\x04"));

    let mut wrong_zip = ZipWriter::with_mimetype("application/vnd.oasis.opendocument.text")
        .expect("create unrelated zip");
    wrong_zip
        .add_deflated("content.xml", b"<doc/>", 6)
        .expect("add entry");
    let wrong_zip_bytes = wrong_zip.finish().expect("finish unrelated zip");
    assert!(!is_ferric_project_drop("paper.odt", &wrong_zip_bytes));
}

#[test]
fn retained_assets_preserve_spec_13c_and_dosy_recipe_across_save() {
    use nmr_gui::project_bridge::{
        capture_project_from_workbench_with_retained, collect_non_snapshot_assets,
        hydrate_builtin_starting_point, is_dosy_project,
    };

    // Ethyl starter keeps spec_13c when recaptured with retained non-snapshot assets.
    let ethyl = hydrate_builtin_starting_point("small-mol-ethyl-2-acetoxybenzoate")
        .expect("hydrate ethyl starter");
    let retained_ethyl = collect_non_snapshot_assets(&ethyl);
    assert!(
        retained_ethyl.iter().any(|a| a.id == "spec_13c"),
        "spec_13c must be classified as retained non-snapshot asset"
    );
    let mut sess = WorkbenchSessionState::default();
    let mut stack = Stack1dState::default();
    let mut octet = ChemDrawPanel::new();
    apply_project_to_workbench(&ethyl, &mut sess, &mut stack, &mut octet).expect("apply ethyl");
    let resaved = capture_project_from_workbench_with_retained(
        &sess,
        &stack,
        &octet,
        &WorkbenchCaptureOptions {
            project_id: "ethyl-resaved",
            title: "Ethyl Resaved",
            ..WorkbenchCaptureOptions::default()
        },
        &retained_ethyl,
        None,
    )
    .expect("resave ethyl");
    assert!(resaved.spectra.iter().any(|a| a.id == "spec_13c"));
    assert!(resaved.manifest.spectra_count == resaved.spectra.len());

    // DOSY starter retains mixture metadata and dosy_synthetic_mixture recipe.
    let dosy = hydrate_builtin_starting_point("dosy-mixture-2comp").expect("hydrate dosy starter");
    assert!(is_dosy_project(&dosy));
    let retained_dosy = collect_non_snapshot_assets(&dosy);
    let mut dsess = WorkbenchSessionState::default();
    let mut dstack = Stack1dState::default();
    let mut doctet = ChemDrawPanel::new();
    apply_project_to_workbench(&dosy, &mut dsess, &mut dstack, &mut doctet).expect("apply dosy");
    let dosy_resaved = capture_project_from_workbench_with_retained(
        &dsess,
        &dstack,
        &doctet,
        &WorkbenchCaptureOptions {
            project_id: "dosy-resaved",
            title: "DOSY Resaved",
            ..WorkbenchCaptureOptions::default()
        },
        &retained_dosy,
        dosy.small_molecule.as_ref(),
    )
    .expect("resave dosy");
    assert!(is_dosy_project(&dosy_resaved));
    assert!(dosy_resaved.spectra.iter().any(|a| a.id == "dosy_2comp"));
}

fn count_json_nodes(v: &serde_json::Value) -> usize {
    match v {
        serde_json::Value::Array(a) => 1 + a.iter().map(count_json_nodes).sum::<usize>(),
        serde_json::Value::Object(m) => 1 + m.values().map(count_json_nodes).sum::<usize>(),
        _ => 1,
    }
}

#[test]
fn b1_100_mirrored_traces_roundtrip_without_molecule_json_bloat() {
    use nmr_core::chem_render::SceneSpectrum1D;
    use nmr_core::project::{load_project_bytes, save_project_bytes};
    use nmr_gui::stack1d_panel::Trace1d;

    let sess = WorkbenchSessionState::default();
    let mut stack = Stack1dState::default();
    let mut octet = ChemDrawPanel::new();

    for i in 0..100usize {
        let label = format!("Mirror Trace {i:03}");
        let ppm: Vec<f64> = (0..1024).map(|k| 10.0 - (k as f64) * 0.01).collect();
        let vals: Vec<f64> = (0..1024)
            .map(|k| ((k as f64 + i as f64) * 0.05).sin().abs())
            .collect();
        let custom_trace: Vec<[f64; 2]> =
            ppm.iter().zip(vals.iter()).map(|(&p, &v)| [p, v]).collect();
        stack.traces.push(Trace1d::new(
            format!("trace_{i:03}"),
            label.clone(),
            i as f64,
            ppm,
            vals,
        ));
        octet.experimental_spectra.push(SceneSpectrum1D {
            origin: [0.0, 0.0],
            width_mol: 10.0,
            height_mol: 3.0,
            nucleus: "1H".to_string(),
            spectrometer_mhz: 600.0,
            ppm_min: -0.24,
            ppm_max: 10.0,
            linewidth_hz: 1.5,
            show_integrals: false,
            show_peak_labels: false,
            title: Some(label),
            signals: Vec::new(),
            custom_trace,
        });
        octet.experimental_spectra_solvents.push(None);
    }

    let proj = capture_project_from_workbench(
        &sess,
        &stack,
        &octet,
        &WorkbenchCaptureOptions {
            project_id: "b1-100-mirrored",
            title: "B1 100 Mirrored Traces",
            ..WorkbenchCaptureOptions::default()
        },
    )
    .expect("capture 100 mirrored traces");

    let sm_val = proj.small_molecule.as_ref().expect("small_molecule JSON");
    let sm_bytes = serde_json::to_vec(sm_val).expect("serialize molecule.json");
    let node_count = count_json_nodes(sm_val);
    assert!(
        sm_bytes.len() < 250_000,
        "molecule.json bloated to {} bytes (expected < 250 KiB)",
        sm_bytes.len()
    );
    assert!(
        node_count < 15_000,
        "molecule.json node count bloated to {node_count} (expected < 15,000)"
    );
    let exp_arr = sm_val["chem_canvas"]["experimental_spectra"]
        .as_array()
        .expect("experimental_spectra array");
    assert_eq!(exp_arr.len(), 100);
    for entry in exp_arr {
        assert!(
            entry["custom_trace"]
                .as_array()
                .is_some_and(|a| a.is_empty()),
            "mirrored custom_trace must be cleared in molecule.json"
        );
    }

    let bytes = save_project_bytes(&proj).expect("save 100-trace .ferric");
    let loaded = load_project_bytes(&bytes).expect("load 100-trace .ferric");

    let mut r_sess = WorkbenchSessionState::default();
    let mut r_stack = Stack1dState::default();
    let mut r_octet = ChemDrawPanel::new();
    apply_project_to_workbench(&loaded, &mut r_sess, &mut r_stack, &mut r_octet)
        .expect("apply 100-trace .ferric");

    assert_eq!(r_stack.traces.len(), 100);
    assert_eq!(r_octet.experimental_spectra.len(), 100);
    for (i, sp) in r_octet.experimental_spectra.iter().enumerate() {
        assert_eq!(
            sp.custom_trace.len(),
            1024,
            "restored mirrored custom_trace[{i}] should rebuild all 1024 points"
        );
    }
}

#[test]
fn b1_direct_pasted_editor_spectrum_uses_binary_asset() {
    use nmr_core::chem_render::SceneSpectrum1D;
    use nmr_core::project::{load_project_bytes, save_project_bytes};
    use nmr_gui::project_bridge::collect_non_snapshot_assets;

    let sess = WorkbenchSessionState::default();
    let stack = Stack1dState::default();
    let mut octet = ChemDrawPanel::new();
    let pasted_trace: Vec<[f64; 2]> = (0..512)
        .map(|k| [12.0 - k as f64 * 0.02, ((k as f64) * 0.1).cos()])
        .collect();
    octet.experimental_spectra.push(SceneSpectrum1D {
        origin: [0.0, 0.0],
        width_mol: 10.0,
        height_mol: 3.0,
        nucleus: "1H".to_string(),
        spectrometer_mhz: 500.0,
        ppm_min: 1.78,
        ppm_max: 12.0,
        linewidth_hz: 1.5,
        show_integrals: false,
        show_peak_labels: false,
        title: Some("Pasted JCAMP".to_string()),
        signals: Vec::new(),
        custom_trace: pasted_trace.clone(),
    });
    octet
        .experimental_spectra_solvents
        .push(Some("CDCl3".to_string()));

    let proj = capture_project_from_workbench(
        &sess,
        &stack,
        &octet,
        &WorkbenchCaptureOptions {
            project_id: "b1-editor-only",
            title: "B1 Editor Only Spectrum",
            ..WorkbenchCaptureOptions::default()
        },
    )
    .expect("capture editor-only spectrum");

    let sm_val = proj.small_molecule.as_ref().expect("small_molecule JSON");
    assert!(
        sm_val["chem_canvas"]["experimental_spectra"][0]["custom_trace"]
            .as_array()
            .is_some_and(|a| a.is_empty())
    );
    let asset = proj
        .spectra
        .iter()
        .find(|a| a.id == "editor_exp_000")
        .expect("editor_exp_000 binary asset");
    assert_eq!(asset.dims, vec![512, 2]);
    assert!(
        collect_non_snapshot_assets(&proj)
            .iter()
            .all(|a| a.id != "editor_exp_000"),
        "editor_exp_000 must be owned by snapshot so re-save never duplicates it"
    );

    let bytes = save_project_bytes(&proj).expect("save editor-only .ferric");
    let loaded = load_project_bytes(&bytes).expect("load editor-only .ferric");

    let mut r_sess = WorkbenchSessionState::default();
    let mut r_stack = Stack1dState::default();
    let mut r_octet = ChemDrawPanel::new();
    apply_project_to_workbench(&loaded, &mut r_sess, &mut r_stack, &mut r_octet)
        .expect("apply editor-only .ferric");

    assert_eq!(r_octet.experimental_spectra.len(), 1);
    assert_eq!(r_octet.experimental_spectra[0].custom_trace, pasted_trace);
}

#[test]
fn m5_recipe_13c_field_mhz_at_1ghz_and_explicit_h1_field() {
    use nmr_core::project::{AssetStorage, RegenerateRecipe, SpectrumAsset, StorageMode};

    let mut proj = hydrate_builtin_starting_point("small-mol-ethyl-2-acetoxybenzoate")
        .expect("hydrate ethyl starter");
    let spec_13c = proj
        .spectra
        .iter_mut()
        .find(|a| a.id == "spec_13c")
        .expect("spec_13c asset");
    spec_13c.title = "1 GHz Carbon-13".to_string();
    spec_13c.storage = AssetStorage::RegenerateFromRecipe {
        recipe: RegenerateRecipe {
            kind: "small_mol_13c_analytical".to_string(),
            source_ref: None,
            params: serde_json::json!({
                "smiles": "CCOC(=O)c1ccccc1OC(=O)C",
                "solvent": "CDCl3",
                "nucleus": "13C",
                "field_mhz": 251.44
            }),
        },
    };
    spec_13c.storage_override = Some(StorageMode::Compact);

    let mut sess = WorkbenchSessionState::default();
    let mut stack = Stack1dState::default();
    let mut octet = ChemDrawPanel::new();
    apply_project_to_workbench(&proj, &mut sess, &mut stack, &mut octet)
        .expect("apply 1 GHz 13C recipe");

    let tr_13c = stack
        .traces
        .iter()
        .find(|t| t.id == "spec_13c")
        .expect("synthesized 13C trace");
    assert!(
        tr_13c.is_predicted,
        "recipe 13C trace must be marked predicted"
    );
    assert!(
        tr_13c.label.contains("Predicted 13C"),
        "recipe 13C label must contain 'Predicted 13C', got {:?}",
        tr_13c.label
    );
    let obs_mhz = tr_13c.raw_spec.as_ref().expect("raw_spec").0.axis.obs_mhz;
    assert!(
        (obs_mhz - 251.44).abs() < 1.5,
        "1 GHz 13C recipe (field_mhz=251.44, nucleus=13C) must stay ~251.44 MHz 13C, got {obs_mhz}"
    );

    // Explicit `h1_field_mhz` takes precedence over `field_mhz`.
    let mut proj2 = proj.clone();
    if let Some(a) = proj2.spectra.iter_mut().find(|a| a.id == "spec_13c") {
        let mut r = SpectrumAsset {
            id: a.id.clone(),
            title: "Predicted 13C (800 MHz)".to_string(),
            experiment: a.experiment.clone(),
            dims: a.dims.clone(),
            sha256: a.sha256.clone(),
            storage: AssetStorage::RegenerateFromRecipe {
                recipe: RegenerateRecipe {
                    kind: "small_mol_13c_analytical".to_string(),
                    source_ref: None,
                    params: serde_json::json!({
                        "smiles": "CCOC(=O)c1ccccc1OC(=O)C",
                        "h1_field_mhz": 800.0,
                        "field_mhz": 150.9,
                        "nucleus": "13C"
                    }),
                },
            },
            storage_override: a.storage_override,
            codec_override: a.codec_override,
            notes: None,
            inline_data: None,
        };
        r.inline_data = None;
        *a = r;
    }
    let mut stack2 = Stack1dState::default();
    let mut octet2 = ChemDrawPanel::new();
    apply_project_to_workbench(&proj2, &mut sess, &mut stack2, &mut octet2)
        .expect("apply explicit h1_field_mhz recipe");
    let tr_800 = stack2
        .traces
        .iter()
        .find(|t| t.id == "spec_13c")
        .expect("800 MHz 13C trace");
    let obs_800 = tr_800.raw_spec.as_ref().expect("raw_spec").0.axis.obs_mhz;
    let expected_800 = nmr_core::chem_assign::c13_frequency_mhz(800.0);
    assert!(
        (obs_800 - expected_800).abs() < 1.0,
        "explicit h1_field_mhz=800 must produce ~{expected_800:.2} MHz 13C, got {obs_800}"
    );
}

#[test]
fn b3_user_facing_strings_free_of_octet_and_clipware() {
    use std::path::{Path, PathBuf};

    fn walk_ext(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for ent in entries.flatten() {
                let p = ent.path();
                if p.is_dir() {
                    walk_ext(&p, ext, out);
                } else if p.extension().and_then(|s| s.to_str()) == Some(ext) {
                    out.push(p);
                }
            }
        }
    }

    fn extract_quoted_literals(line: &str) -> Vec<&str> {
        let bytes = line.as_bytes();
        let mut out = Vec::new();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'"' {
                let start = i + 1;
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\\' {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'"' {
                        out.push(&line[start..i]);
                        break;
                    }
                    i += 1;
                }
            }
            i += 1;
        }
        out
    }

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .expect("workspace root");

    // Internal IDs, egui salts, JSON serialization keys, IPC tags, CLI slugs/filenames,
    // and MIME test fixtures (scheduled for full internal identifier rename in Phase 32).
    let allowed_literals = [
        "octet",
        "chem_canvas",
        "octet_live_1h",
        "octet_atoms_0based",
        // Legacy v0.20.2 read-compat fallback key in project_bridge.rs.
        "active_octet_smiles_hint",
        "octet_ibuprofen",
        "06_nmr1d_multiplet_qnmr_octet",
        "08_chem_structure_link.svg",
        "SmallMolSnapshot missing 'chem_canvas' (or legacy 'octet') object",
        "data:application/octet-stream;base64,AA==",
    ];

    let mut rs_files = Vec::new();
    walk_ext(&repo_root.join("crates/nmr-gui/src"), "rs", &mut rs_files);
    walk_ext(&repo_root.join("crates/nmr-cli/src"), "rs", &mut rs_files);
    rs_files.push(repo_root.join("crates/nmr-core/src/multiplet.rs"));

    let mut violations = Vec::new();
    for path in rs_files {
        let text = std::fs::read_to_string(&path).expect("read rs file");
        let mut in_test_mod = false;
        let mut in_multiline_str = false;
        for (idx, line) in text.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed == "#[cfg(test)]" {
                in_test_mod = true;
            }
            if in_test_mod {
                continue;
            }
            if !in_multiline_str && trimmed.starts_with("//") {
                continue;
            }

            let is_egui_id = trimmed.contains("id_salt(")
                || trimmed.contains("from_id_salt(")
                || trimmed.contains("egui::Grid::new(")
                || trimmed.contains("egui::Panel::")
                || trimmed.contains("egui::Id::unique(");

            // Handle both single-line quoted literals and backslash-continued multi-line strings.
            let mut lits = extract_quoted_literals(line);
            let quote_count = line
                .as_bytes()
                .windows(2)
                .filter(|w| w[0] != b'\\' && w[1] == b'"')
                .count()
                + usize::from(line.starts_with('"'));
            let ends_cont = line.ends_with('\\');
            if in_multiline_str {
                lits.push(trimmed);
                if quote_count % 2 == 1 && !ends_cont {
                    in_multiline_str = false;
                }
            } else if quote_count % 2 == 1 && ends_cont {
                if let Some(pos) = line.find('"') {
                    lits.push(&line[pos + 1..]);
                }
                in_multiline_str = true;
            }

            for lit in lits {
                let sanitized = lit
                    .replace("06_nmr1d_multiplet_qnmr_octet", "")
                    .replace("08_chem_structure_link.svg", "")
                    .replace("exchange|octet", "exchange");
                let low = sanitized.to_ascii_lowercase();
                if !(low.contains("octet") || low.contains("clipware")) {
                    continue;
                }
                if is_egui_id || allowed_literals.contains(&lit) {
                    continue;
                }
                violations.push(format!(
                    "{}:{}: {:?}",
                    path.strip_prefix(repo_root).unwrap_or(&path).display(),
                    idx + 1,
                    lit
                ));
            }
        }
    }

    // Also scan Cargo.toml and .github/ISSUE_TEMPLATE/ for forbidden brand/product names.
    let mut meta_files = vec![repo_root.join("Cargo.toml")];
    let tpl_dir = repo_root.join(".github/ISSUE_TEMPLATE");
    for ext in ["yml", "yaml", "md"] {
        walk_ext(&tpl_dir, ext, &mut meta_files);
    }
    for path in meta_files {
        let text = std::fs::read_to_string(&path).expect("read meta/template file");
        for (idx, line) in text.lines().enumerate() {
            let low = line.to_ascii_lowercase();
            if low.contains("octet") || low.contains("clipware") {
                violations.push(format!(
                    "{}:{}: {}",
                    path.strip_prefix(repo_root).unwrap_or(&path).display(),
                    idx + 1,
                    line.trim()
                ));
            }
        }
    }

    let mut md_files = vec![repo_root.join("README.md")];
    walk_ext(&repo_root.join("docs/manual"), "md", &mut md_files);
    for path in md_files {
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        // Preserve required Apache-2.0 §4(c) attribution in references & clean-room provenance docs.
        if fname == "10-references-and-acknowledgments.md" || fname == "07-clean-room-provenance.md"
        {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("read md file");
        for (idx, line) in text.lines().enumerate() {
            // Strip inline backticked identifiers/flags and `.html`/`.svg` asset paths before scanning prose.
            let mut stripped = String::with_capacity(line.len());
            let mut in_code = false;
            for ch in line.chars() {
                if ch == '`' {
                    in_code = !in_code;
                } else if !in_code {
                    stripped.push(ch);
                }
            }
            let sanitized = stripped
                .replace("tours/06_nmr1d_multiplet_qnmr_octet.html", "")
                .replace("../assets/08_chem_structure_link.svg", "")
                .replace("docs/assets/08_chem_structure_link.svg", "")
                .replace("exchange|octet]", "exchange]");
            let low = sanitized.to_ascii_lowercase();
            if low.contains("octet") || low.contains("clipware") {
                violations.push(format!(
                    "{}:{}: {}",
                    path.strip_prefix(repo_root).unwrap_or(&path).display(),
                    idx + 1,
                    line.trim()
                ));
            }
        }
    }

    // Verify JCAMP-DX ##ORIGIN= header does not leak internal module name `chem_analyt` or `octet_analyt`.
    let jcamp_src =
        std::fs::read_to_string(repo_root.join("crates/nmr-core/src/chem_analyt/jcamp_spec1d.rs"))
            .expect("read jcamp_spec1d.rs");
    for (idx, line) in jcamp_src.lines().enumerate() {
        if line.contains("##ORIGIN=") && line.to_ascii_lowercase().contains("octet_analyt") {
            violations.push(format!(
                "crates/nmr-core/src/octet_analyt/jcamp_spec1d.rs:{}: {}",
                idx + 1,
                line.trim()
            ));
        }
    }

    // Verify scripts/build_interactive_tours.py has no unexempted user-facing 'octet'/'clipware' strings.
    let tours_path = repo_root.join("scripts/build_interactive_tours.py");
    let tours_src = std::fs::read_to_string(&tours_path).expect("read build_interactive_tours.py");
    let mut in_mock_bundles = false;
    for (idx, line) in tours_src.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with("def _make_mock_bundles(") {
            in_mock_bundles = true;
        } else if in_mock_bundles && trimmed.starts_with("def ") {
            in_mock_bundles = false;
        }
        // Exempt only the self-test fixture row inside `_make_mock_bundles`, the data key `octet_ibuprofen`,
        // and the `.html` filename `06_nmr1d_multiplet_qnmr_octet.html`.
        if in_mock_bundles
            && line.contains("\"06_nmr1d_multiplet_qnmr_octet\"")
            && line.contains("\"1D Multiplets, qNMR & Octet\"")
            && line.contains("\"(S)-Ibuprofen Hoye ddd, GUM qNMR & Octet\"")
        {
            continue;
        }
        let sanitized = line
            .replace("06_nmr1d_multiplet_qnmr_octet.html", "")
            .replace("octet_ibuprofen", "");
        let low = sanitized.to_ascii_lowercase();
        if low.contains("octet") || low.contains("clipware") {
            violations.push(format!(
                "scripts/build_interactive_tours.py:{}: {}",
                idx + 1,
                trimmed
            ));
        }
    }

    assert!(
        violations.is_empty(),
        "found forbidden user-facing 'octet'/'clipware' strings:\n{}",
        violations.join("\n")
    );
}

#[test]
fn d1_scene_spectra_1d_custom_trace_externalized_and_roundtrips() {
    use nmr_core::archive_io::ZipArchive;
    use nmr_core::chem_render::SceneSpectrum1D;
    use nmr_core::project::{load_project_bytes, save_project_bytes, StorageMode};

    let curve: Vec<[f64; 2]> = (0..2_048)
        .map(|i| {
            let ppm = 10.0 - (i as f64) * (10.0 / 2_047.0);
            let y = (-0.5 * ((ppm - 3.65) / 0.04).powi(2)).exp();
            [ppm, y]
        })
        .collect();

    let session = WorkbenchSessionState::default();
    let stack = Stack1dState::default();
    let mut octet = ChemDrawPanel::new();
    octet.scene.spectra_1d.push(SceneSpectrum1D {
        origin: [0.0, 0.0],
        width_mol: 12.0,
        height_mol: 4.0,
        nucleus: "1H".to_string(),
        spectrometer_mhz: 500.0,
        ppm_min: 0.0,
        ppm_max: 10.0,
        linewidth_hz: 1.2,
        show_integrals: true,
        show_peak_labels: true,
        title: Some("Pasted 1H".to_string()),
        signals: Vec::new(),
        custom_trace: curve.clone(),
    });

    let opts = WorkbenchCaptureOptions {
        project_id: "d1-scene-spec",
        title: "D1 Scene Spec",
        description: "D1 externalized scene spectrum",
        authors: Vec::new(),
        tags: Vec::new(),
        kind: ProjectKind::Project,
        storage_mode: StorageMode::Embedded,
        bit_groom_bits: None,
        created_utc: "2026-12-21T00:00:00Z",
        updated_utc: "2026-12-21T00:00:00Z",
        sanitize: None,
        private_notes: None,
    };
    let proj =
        capture_project_from_workbench(&session, &stack, &octet, &opts).expect("capture project");
    let bytes = save_project_bytes(&proj).expect("save project");

    // Verify molecule.json contains `"custom_trace":[]` (externalized to binary asset).
    let archive = ZipArchive::open(&bytes).expect("open zip");
    let mol_bytes = archive
        .read_entry("molecule.json")
        .expect("read molecule.json");
    let mol_str = String::from_utf8(mol_bytes).expect("utf8 molecule.json");
    assert!(
        mol_str.contains("\"custom_trace\":[]"),
        "expected externalized custom_trace in molecule.json"
    );

    let loaded = load_project_bytes(&bytes).expect("load project");
    let mut session2 = WorkbenchSessionState::default();
    let mut stack2 = Stack1dState::default();
    let mut octet2 = ChemDrawPanel::new();
    apply_project_to_workbench(&loaded, &mut session2, &mut stack2, &mut octet2)
        .expect("apply project");

    assert_eq!(octet2.scene.spectra_1d.len(), 1);
    let restored = &octet2.scene.spectra_1d[0].custom_trace;
    assert_eq!(restored.len(), curve.len());
    for (i, (a, b)) in curve.iter().zip(restored.iter()).enumerate() {
        assert_eq!(a[0].to_bits(), b[0].to_bits(), "x mismatch at {i}");
        assert_eq!(a[1].to_bits(), b[1].to_bits(), "y mismatch at {i}");
    }
}

#[test]
fn d2_experimental_spectra_mirrored_match_checks_nucleus_and_ppm_bounds() {
    use nmr_core::chem_render::SceneSpectrum1D;
    use nmr_core::nmr1d::{Experiment1DKind, Spectrum1D};
    use nmr_core::project::{load_project_bytes, save_project_bytes, StorageMode};
    use nmr_core::spectrum::AxisPpm;

    // Stack1d holds a 1H trace titled "Ibuprofen" over 0..12 ppm.
    let n = 512usize;
    let step_h1 = -12.0 / ((n - 1) as f64);
    let real_h1: Vec<f64> = (0..n)
        .map(|i| {
            let p = 12.0 + (i as f64) * step_h1;
            (-0.5 * ((p - 7.1) / 0.1).powi(2)).exp()
        })
        .collect();
    let spec_h1 = Spectrum1D {
        name: "Ibuprofen".to_string(),
        experiment: Experiment1DKind::Proton1D,
        axis: AxisPpm {
            label: "1H".to_string(),
            size: n,
            first_ppm: 12.0,
            step_ppm: step_h1,
            obs_mhz: 500.0,
        },
        real: real_h1,
        imag: None,
        solvent: Some("CDCl3".to_string()),
        temperature_k: None,
        phase_applied: (0.0, 0.0, 0.5),
        applied_reference_shift_ppm: None,
        processing_warnings: Vec::new(),
    };
    let mut stack = Stack1dState::default();
    stack.load_user_spectra(vec![spec_h1]);
    stack.traces[0].label = "Ibuprofen".to_string();

    // Editor experimental_spectra holds a 13C curve with the SAME title "Ibuprofen" and apex at 129.0 ppm.
    let curve_13c: Vec<[f64; 2]> = (0..512)
        .map(|i| {
            let ppm = 220.0 - (i as f64) * (220.0 / 511.0);
            let y = (-0.5 * ((ppm - 129.0) / 0.6).powi(2)).exp();
            [ppm, y]
        })
        .collect();
    let mut octet = ChemDrawPanel::new();
    octet.experimental_spectra.push(SceneSpectrum1D {
        origin: [0.0, 0.0],
        width_mol: 12.0,
        height_mol: 4.0,
        nucleus: "13C".to_string(),
        spectrometer_mhz: 125.7,
        ppm_min: 0.0,
        ppm_max: 220.0,
        linewidth_hz: 1.5,
        show_integrals: false,
        show_peak_labels: true,
        title: Some("Ibuprofen".to_string()),
        signals: Vec::new(),
        custom_trace: curve_13c.clone(),
    });

    let session = WorkbenchSessionState::default();
    let opts = WorkbenchCaptureOptions {
        project_id: "d2-same-title",
        title: "D2 Same Title",
        description: "D2 nucleus and ppm bounds matching",
        authors: Vec::new(),
        tags: Vec::new(),
        kind: ProjectKind::Project,
        storage_mode: StorageMode::Embedded,
        bit_groom_bits: None,
        created_utc: "2026-12-21T00:00:00Z",
        updated_utc: "2026-12-21T00:00:00Z",
        sanitize: None,
        private_notes: None,
    };
    let proj = capture_project_from_workbench(&session, &stack, &octet, &opts).expect("capture");
    let bytes = save_project_bytes(&proj).expect("save");
    let loaded = load_project_bytes(&bytes).expect("load");

    let mut session2 = WorkbenchSessionState::default();
    let mut stack2 = Stack1dState::default();
    let mut octet2 = ChemDrawPanel::new();
    apply_project_to_workbench(&loaded, &mut session2, &mut stack2, &mut octet2).expect("apply");

    assert_eq!(octet2.experimental_spectra.len(), 1);
    let restored_exp = &octet2.experimental_spectra[0];
    assert_eq!(restored_exp.nucleus, "13C");
    let apex = restored_exp
        .custom_trace
        .iter()
        .max_by(|a, b| a[1].total_cmp(&b[1]))
        .expect("apex point");
    assert!(
        (apex[0] - 129.0).abs() < 0.5,
        "expected 13C apex near 129.0 ppm, got {}",
        apex[0]
    );
    let identical = restored_exp.custom_trace.len() == curve_13c.len()
        && restored_exp
            .custom_trace
            .iter()
            .zip(curve_13c.iter())
            .all(|(a, b)| a[0].to_bits() == b[0].to_bits() && a[1].to_bits() == b[1].to_bits());
    assert!(
        identical,
        "expected bit-exact 13C experimental curve round-trip"
    );
}

#[test]
fn h2_r9_save_reload_on_13c_after_structure_edit_rebuilds_1h_on_return() {
    use nmr_core::project::{load_project_bytes, save_project_bytes};
    use nmr_core::session::WorkbenchSessionState;
    use nmr_gui::project_bridge::{
        apply_project_to_workbench, capture_project_from_workbench, hydrate_builtin_starting_point,
        SmallMolSnapshot, WorkbenchCaptureOptions,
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
    assert!(stack.fitted_signals.iter().any(|s| s.qm_refined));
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

    // Syncing on 13C leaves 1H signals unsynced.
    stack.sync_from_octet_workbench(&octet, &[]);
    assert_ne!(stack.last_synced_octet_revision, octet.prediction_revision);

    let captured = capture_project_from_workbench(
        &session,
        &stack,
        &octet,
        &WorkbenchCaptureOptions::default(),
    )
    .expect("capture project on 13C after edit");
    let sm_val = captured
        .small_molecule
        .as_ref()
        .expect("small_molecule payload");
    let snap = SmallMolSnapshot::from_json_value(sm_val).expect("parse snapshot");
    assert!(snap.signals_sync_stale);
    assert!(snap.fitted_signals_trace_id.is_some());

    let bytes = save_project_bytes(&captured).expect("save bytes");
    let reloaded = load_project_bytes(&bytes).expect("load bytes");

    let mut session2 = WorkbenchSessionState::default();
    let mut stack2 = Stack1dState::default();
    let mut octet2 = ChemDrawPanel::new();
    apply_project_to_workbench(&reloaded, &mut session2, &mut stack2, &mut octet2)
        .expect("apply reloaded project");
    assert!(stack2.active_trace_is_13c());
    assert_eq!(
        stack2.last_synced_octet_revision, 0,
        "stale sync state must be preserved as last_synced_octet_revision == 0 after reload"
    );

    // Returning to 1H and syncing must rebuild signals against edited structure (not stale QM fits).
    stack2.activate_trace_page(idx_1h);
    stack2.sync_from_octet_workbench(&octet2, &[]);
    assert_eq!(
        stack2.last_synced_octet_revision,
        octet2.prediction_revision
    );
    assert!(!stack2.fitted_signals.is_empty());
    assert!(
        stack2.fitted_signals.iter().all(|s| !s.qm_refined),
        "returning to 1H after reload must rebuild signals against edited structure instead of keeping stale pre-edit QM fits"
    );
    assert_eq!(
        stack2.fitted_signals_trace_id.as_deref(),
        stack2.active_trace_id()
    );
}

#[test]
fn h2_r9_legacy_snapshot_without_ownership_fields_preserves_qm_fits() {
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
    let idx_1h = stack
        .traces
        .iter()
        .position(|t| nmr_gui::workbook::trace_1d_nucleus(t) == "1H")
        .expect("1H trace");
    let h1_id = stack.traces[idx_1h].id.clone();

    let mut captured = capture_project_from_workbench(
        &session,
        &stack,
        &octet,
        &WorkbenchCaptureOptions::default(),
    )
    .expect("capture");
    if let Some(obj) = captured
        .small_molecule
        .as_mut()
        .and_then(serde_json::Value::as_object_mut)
    {
        obj.remove("fitted_signals_trace_id");
        obj.remove("signals_sync_stale");
    }

    let mut session2 = WorkbenchSessionState::default();
    let mut stack2 = Stack1dState::default();
    let mut octet2 = ChemDrawPanel::new();
    apply_project_to_workbench(&captured, &mut session2, &mut stack2, &mut octet2)
        .expect("apply legacy snapshot");
    assert_eq!(
        stack2.fitted_signals_trace_id.as_deref(),
        Some(h1_id.as_str())
    );
    assert_eq!(
        stack2.last_synced_octet_revision,
        octet2.prediction_revision
    );
    stack2.sync_from_octet_workbench(&octet2, &[]);
    assert!(
        stack2.fitted_signals.iter().any(|s| s.qm_refined),
        "legacy snapshot must not spuriously drop QM fits on first sync"
    );
}

#[test]
fn test_restored_small_molecule_in_process_1d_flag_tracks_saved_view_mode() {
    let proj =
        hydrate_builtin_starting_point("small-mol-ethyl-2-acetoxybenzoate").expect("hydrate ethyl");
    let mut session = WorkbenchSessionState::default();
    let mut stack = Stack1dState::default();
    let mut octet = ChemDrawPanel::new();
    apply_project_to_workbench(&proj, &mut session, &mut stack, &mut octet)
        .expect("apply ethyl starter");

    stack.small_mol_3zone_mode = false;
    let proj_proc = capture_project_from_workbench(
        &session,
        &stack,
        &octet,
        &WorkbenchCaptureOptions::default(),
    )
    .expect("capture process 1d project");
    let mut s_out = WorkbenchSessionState::default();
    let mut st_out = Stack1dState::default();
    let mut oc_out = ChemDrawPanel::new();
    let sum_proc = apply_project_to_workbench(&proj_proc, &mut s_out, &mut st_out, &mut oc_out)
        .expect("apply process 1d project");
    assert!(sum_proc.restored_small_molecule);
    assert!(
        sum_proc.restored_small_molecule_in_process_1d,
        "saving in Process 1D (!small_mol_3zone_mode) with traces must restore Process 1D mode"
    );

    stack.small_mol_3zone_mode = true;
    let proj_wb = capture_project_from_workbench(
        &session,
        &stack,
        &octet,
        &WorkbenchCaptureOptions::default(),
    )
    .expect("capture workbench project");
    let sum_wb = apply_project_to_workbench(&proj_wb, &mut s_out, &mut st_out, &mut oc_out)
        .expect("apply workbench project");
    assert!(sum_wb.restored_small_molecule);
    assert!(
        !sum_wb.restored_small_molecule_in_process_1d,
        "saving in 3-zone Workbench must keep Workbench restore mode"
    );
}

#[test]
fn test_small_mol_snapshot_emits_chem_canvas_and_reads_legacy_octet_alias() {
    let proj =
        hydrate_builtin_starting_point("small-mol-ethyl-2-acetoxybenzoate").expect("hydrate ethyl");
    let mut session = WorkbenchSessionState::default();
    let mut stack = Stack1dState::default();
    let mut panel = ChemDrawPanel::new();
    let sum_new = apply_project_to_workbench(&proj, &mut session, &mut stack, &mut panel)
        .expect("apply starter");
    assert!(sum_new.restored_atoms > 0);

    let captured = capture_project_from_workbench(
        &session,
        &stack,
        &panel,
        &WorkbenchCaptureOptions::default(),
    )
    .expect("capture project");
    let sm_val = captured
        .small_molecule
        .as_ref()
        .expect("small_molecule JSON");
    assert!(
        sm_val.get("chem_canvas").is_some(),
        "new SmallMolSnapshot must emit neutral 'chem_canvas' key"
    );
    assert!(
        sm_val.get("octet").is_none(),
        "new SmallMolSnapshot must not emit legacy 'octet' key"
    );

    // Simulate a legacy v0.20.2 save file whose key is `"octet"` instead of `"chem_canvas"`.
    let mut legacy_proj = captured.clone();
    if let Some(obj) = legacy_proj
        .small_molecule
        .as_mut()
        .and_then(serde_json::Value::as_object_mut)
    {
        let canvas_val = obj.remove("chem_canvas").expect("chem_canvas key");
        obj.insert("octet".to_string(), canvas_val);
    }

    let mut session_legacy = WorkbenchSessionState::default();
    let mut stack_legacy = Stack1dState::default();
    let mut panel_legacy = ChemDrawPanel::new();
    let sum_legacy = apply_project_to_workbench(
        &legacy_proj,
        &mut session_legacy,
        &mut stack_legacy,
        &mut panel_legacy,
    )
    .expect("apply legacy v0.20.2 'octet' snapshot");
    assert_eq!(sum_legacy.restored_atoms, sum_new.restored_atoms);
    assert_eq!(sum_legacy.restored_bonds, sum_new.restored_bonds);
    assert_eq!(panel_legacy.scene.atoms.len(), panel.scene.atoms.len());
    assert_eq!(panel_legacy.scene.bonds.len(), panel.scene.bonds.len());
}

#[test]
fn test_stack1d_view_emits_active_chem_smiles_hint_and_reads_legacy_key() {
    let (session, mut stack, panel) = build_ethyl_2_acetoxybenzoate_workbench();
    stack.active_octet_smiles_hint = Some("CCOC(=O)c1ccccc1OC(C)=O".to_string());

    let captured = capture_project_from_workbench(
        &session,
        &stack,
        &panel,
        &WorkbenchCaptureOptions::default(),
    )
    .expect("capture project");
    let mut sm_val = captured
        .small_molecule
        .clone()
        .expect("small_molecule JSON");
    let raw = serde_json::to_string(&sm_val).expect("serialize small_molecule snapshot");
    assert!(
        raw.contains("\"active_chem_smiles_hint\""),
        "serialized SmallMolSnapshot must emit 'active_chem_smiles_hint'"
    );
    assert!(
        !raw.contains("\"active_octet_smiles_hint\""),
        "serialized SmallMolSnapshot must not emit legacy 'active_octet_smiles_hint'"
    );

    // Check exact value in view object and verify legacy read fallback.
    let view_obj = sm_val
        .get_mut("view")
        .and_then(serde_json::Value::as_object_mut)
        .expect("small_molecule.view object");
    assert_eq!(
        view_obj
            .get("active_chem_smiles_hint")
            .and_then(serde_json::Value::as_str),
        Some("CCOC(=O)c1ccccc1OC(C)=O")
    );
    let hint_val = view_obj
        .remove("active_chem_smiles_hint")
        .expect("active_chem_smiles_hint key");
    view_obj.insert("active_octet_smiles_hint".to_string(), hint_val);

    let mut legacy_proj = captured.clone();
    legacy_proj.small_molecule = Some(sm_val.clone());
    let mut st_legacy = Stack1dState::default();
    apply_project_to_workbench(
        &legacy_proj,
        &mut WorkbenchSessionState::default(),
        &mut st_legacy,
        &mut ChemDrawPanel::new(),
    )
    .expect("apply legacy project");
    assert_eq!(
        st_legacy.active_octet_smiles_hint.as_deref(),
        Some("CCOC(=O)c1ccccc1OC(C)=O")
    );

    // When both keys exist, neutral active_chem_smiles_hint wins (including explicit null).
    let view_obj = sm_val
        .get_mut("view")
        .and_then(serde_json::Value::as_object_mut)
        .expect("small_molecule.view object");
    view_obj.insert(
        "active_chem_smiles_hint".to_string(),
        serde_json::json!("CCO"),
    );
    let mut both_proj = captured.clone();
    both_proj.small_molecule = Some(sm_val.clone());
    let mut st_both = Stack1dState::default();
    apply_project_to_workbench(
        &both_proj,
        &mut WorkbenchSessionState::default(),
        &mut st_both,
        &mut ChemDrawPanel::new(),
    )
    .expect("apply project with both keys");
    assert_eq!(st_both.active_octet_smiles_hint.as_deref(), Some("CCO"));

    let view_obj = sm_val
        .get_mut("view")
        .and_then(serde_json::Value::as_object_mut)
        .expect("small_molecule.view object");
    view_obj.insert(
        "active_chem_smiles_hint".to_string(),
        serde_json::Value::Null,
    );
    let mut null_proj = captured;
    null_proj.small_molecule = Some(sm_val);
    let mut st_null = Stack1dState::default();
    apply_project_to_workbench(
        &null_proj,
        &mut WorkbenchSessionState::default(),
        &mut st_null,
        &mut ChemDrawPanel::new(),
    )
    .expect("apply project with explicit null");
    assert_eq!(st_null.active_octet_smiles_hint, None);
}
