//! Headless `egui_kittest` UI tests for the Project Hub, Save Project, Share Link, Remote HTTPS
//! Import Confirmation, and Crash Recovery modal suite (`crates/nmr-gui/src/project_hub_modal.rs`).
//!
//! Provenance: Clean-room verification suite over `nmr-gui` + `nmr-core`
//! (`docs/specs/25-projects-save-files-and-shareable-starting-points.md`, zero emojis).

use eframe::egui;
use egui_kittest::kittest::{NodeT, Queryable};
use nmr_core::archive_io::{ArrayCodec, DEFAULT_BIT_GROOM_KEEP_MANTISSA_BITS};
use nmr_core::project::{
    builtin_starting_points, ProjectKind, SanitizeOptions, StorageMode, BUILTIN_STARTING_POINT_IDS,
    DEFAULT_AUTO_HYBRID_MAX_EMBED_BYTES, SHARE_FRAGMENT_MAX_BYTES, SHARE_FRAGMENT_WARN_BYTES,
};
use nmr_gui::project_hub_modal::{
    classify_share_budget, CrashRecoveryModal, ProjectHubModalState, ProjectHubTab,
    ProjectHubUiCommand, RemoteImportConfirmModal, SaveProjectModalState, ShareBudgetLevel,
    ShareLinkModalState,
};
use nmr_gui::project_io::{
    RecentProjectEntry, RecentProjectsStore, RecoverySnapshotMeta, KIND_PROJECT, KIND_TEMPLATE,
    URL_FRAGMENT_MAX_BYTES, URL_FRAGMENT_WARN_BYTES,
};

fn build_harness<S: 'static>(
    state: S,
    mut ui_fn: impl FnMut(&egui::Context, &mut S) + 'static,
) -> egui_kittest::Harness<'static, S> {
    egui_kittest::Harness::builder()
        .with_size(egui::vec2(1024.0, 900.0))
        .allow_missing_glyphs()
        .with_accessibility_check(false)
        .build_ui_state(
            move |ui, st| {
                ui_fn(ui.ctx(), st);
            },
            state,
        )
}

#[test]
fn test_share_budget_constant_parity_and_thresholds() {
    assert_eq!(SHARE_FRAGMENT_WARN_BYTES, URL_FRAGMENT_WARN_BYTES);
    assert_eq!(SHARE_FRAGMENT_MAX_BYTES, URL_FRAGMENT_MAX_BYTES);

    assert_eq!(classify_share_budget(0), ShareBudgetLevel::Ok);
    assert_eq!(
        classify_share_budget(SHARE_FRAGMENT_WARN_BYTES - 1),
        ShareBudgetLevel::Ok
    );
    assert_eq!(
        classify_share_budget(SHARE_FRAGMENT_WARN_BYTES),
        ShareBudgetLevel::Warning
    );
    assert_eq!(
        classify_share_budget(SHARE_FRAGMENT_MAX_BYTES),
        ShareBudgetLevel::Warning
    );
    assert_eq!(
        classify_share_budget(SHARE_FRAGMENT_MAX_BYTES + 1),
        ShareBudgetLevel::OverCap
    );
}

#[test]
fn test_project_hub_all_8_starters_launch_and_filter() {
    struct State {
        modal: ProjectHubModalState,
        recent: RecentProjectsStore,
        cmds: Vec<ProjectHubUiCommand>,
    }

    let starters = builtin_starting_points();
    assert_eq!(starters.len(), 8);

    for sp in &starters {
        let mut modal = ProjectHubModalState::new();
        modal.open_tab(ProjectHubTab::StartingPoints);
        let state = State {
            modal,
            recent: RecentProjectsStore::new(),
            cmds: Vec::new(),
        };
        let mut harness = build_harness(state, |ctx, st| {
            let emitted = st.modal.show(ctx, &st.recent);
            st.cmds.extend(emitted);
        });
        harness.run();
        let expected_title = if sp.id == "protein-gb1-idp-hn" {
            "GB1 Backbone (56 aa)"
        } else {
            sp.title.as_str()
        };
        let btn_label = format!("Launch {expected_title}");
        harness.get_by_label(&btn_label).click();
        harness.run();
        assert_eq!(
            harness.state().cmds,
            vec![ProjectHubUiCommand::OpenStarter(sp.id.clone())],
            "starter button {btn_label:?} must emit OpenStarter({:?})",
            sp.id
        );
    }

    let ids: Vec<String> = starters.into_iter().map(|s| s.id).collect();
    assert_eq!(
        ids,
        BUILTIN_STARTING_POINT_IDS
            .iter()
            .map(|s| (*s).to_string())
            .collect::<Vec<_>>()
    );

    // Search filter narrows visible cards cleanly.
    let mut modal = ProjectHubModalState::new();
    modal.open_tab(ProjectHubTab::StartingPoints);
    modal.search_query = "ibuprofen".to_string();
    let state = State {
        modal,
        recent: RecentProjectsStore::new(),
        cmds: Vec::new(),
    };
    let mut harness = build_harness(state, |ctx, st| {
        let emitted = st.modal.show(ctx, &st.recent);
        st.cmds.extend(emitted);
    });
    harness.run();
    assert!(harness
        .query_by_label("Launch (S)-Ibuprofen (chiral 1H/13C)")
        .is_some());
    assert!(harness
        .query_by_label("Launch Ubiquitin Backbone (76 aa)")
        .is_none());
}

#[test]
fn test_project_hub_recent_pinned_first_open_pin_remove_and_relink() {
    struct State {
        modal: ProjectHubModalState,
        recent: RecentProjectsStore,
        cmds: Vec<ProjectHubUiCommand>,
    }

    let mut recent = RecentProjectsStore::new();
    recent.add_or_touch(RecentProjectEntry {
        path_or_id: "/lab/unpinned.ferric".to_string(),
        title: "Unpinned Run".to_string(),
        kind: KIND_PROJECT.to_string(),
        updated_utc: "2026-12-18T10:00:00Z".to_string(),
        spectra_count: 2,
        pinned: false,
    });
    recent.add_or_touch(RecentProjectEntry {
        path_or_id: "/lab/pinned_sop.ferric-template".to_string(),
        title: "Pinned Lab SOP".to_string(),
        kind: KIND_TEMPLATE.to_string(),
        updated_utc: "2026-12-17T08:00:00Z".to_string(),
        spectra_count: 4,
        pinned: true,
    });
    assert!(recent.entries()[0].pinned);

    let mut modal = ProjectHubModalState::new();
    modal.open_tab(ProjectHubTab::Recent);
    modal.missing_spectra_count = 2;

    let mut harness = build_harness(
        State {
            modal,
            recent,
            cmds: Vec::new(),
        },
        |ctx, st| {
            let emitted = st.modal.show(ctx, &st.recent);
            st.cmds.extend(emitted);
        },
    );
    harness.run();

    // Missing spectra banner exposes Relink Spectra.
    harness.get_by_label("Relink Spectra").click();
    harness.run();
    assert_eq!(
        harness.state().cmds.last(),
        Some(&ProjectHubUiCommand::RelinkSpectra)
    );

    // Pinned row appears first with "Unpin" button; unpinned row has "Pin".
    assert!(harness.query_by_label("Pinned").is_some());
    harness.get_by_label("Unpin").click();
    harness.run();
    assert_eq!(
        harness.state().cmds.last(),
        Some(&ProjectHubUiCommand::TogglePinRecent(
            "/lab/pinned_sop.ferric-template".to_string()
        ))
    );

    harness.get_by_label("Pin").click();
    harness.run();
    assert_eq!(
        harness.state().cmds.last(),
        Some(&ProjectHubUiCommand::TogglePinRecent(
            "/lab/unpinned.ferric".to_string()
        ))
    );

    // First Open & Remove correspond to the pinned entry at the top.
    let open_buttons: Vec<_> = harness.query_all_by_label("Open").collect();
    assert_eq!(open_buttons.len(), 2);
    drop(open_buttons);
    harness.get_all_by_label("Open").next().unwrap().click();
    harness.run();
    assert_eq!(
        harness.state().cmds.last(),
        Some(&ProjectHubUiCommand::OpenRecent(
            "/lab/pinned_sop.ferric-template".to_string()
        ))
    );

    harness.get_all_by_label("Remove").nth(1).unwrap().click();
    harness.run();
    assert_eq!(
        harness.state().cmds.last(),
        Some(&ProjectHubUiCommand::RemoveRecent(
            "/lab/unpinned.ferric".to_string()
        ))
    );
}

#[test]
fn test_project_hub_open_import_picker_fragment_https_and_ssrf_block() {
    struct State {
        modal: ProjectHubModalState,
        recent: RecentProjectsStore,
        cmds: Vec<ProjectHubUiCommand>,
    }

    let mut modal = ProjectHubModalState::new();
    modal.open_tab(ProjectHubTab::OpenImport);
    let mut harness = build_harness(
        State {
            modal,
            recent: RecentProjectsStore::new(),
            cmds: Vec::new(),
        },
        |ctx, st| {
            let emitted = st.modal.show(ctx, &st.recent);
            st.cmds.extend(emitted);
        },
    );
    harness.run();

    harness
        .get_by_label("Open .ferric / .ferric-template...")
        .click();
    harness.run();
    assert_eq!(
        harness.state().cmds,
        vec![ProjectHubUiCommand::OpenFilePicker]
    );

    // Paste full share URL containing #p=v1:...
    harness.state_mut().modal.import_input = "https://ferric.app/#p=v1:abc_DEF-123".to_string();
    harness.run();
    harness.get_by_label("Import").click();
    harness.run();
    assert_eq!(
        harness.state().cmds.last(),
        Some(&ProjectHubUiCommand::ImportShareFragment(
            "#p=v1:abc_DEF-123".to_string()
        ))
    );
    assert!(harness.state().modal.import_error.is_none());

    // Paste valid public HTTPS URL -> emits RequestRemoteUrl.
    harness.state_mut().modal.import_input = "https://example.org/data/ubq.ferric".to_string();
    harness.run();
    harness.get_by_label("Import").click();
    harness.run();
    assert_eq!(
        harness.state().cmds.last(),
        Some(&ProjectHubUiCommand::RequestRemoteUrl(
            "https://example.org/data/ubq.ferric".to_string()
        ))
    );

    // Paste unsafe local/private URL -> blocked inline without emitting.
    let count_before = harness.state().cmds.len();
    harness.state_mut().modal.import_input = "http://127.0.0.1:8080/secret.ferric".to_string();
    harness.run();
    harness.get_by_label("Import").click();
    harness.run();
    assert_eq!(harness.state().cmds.len(), count_before);
    assert!(harness.state().modal.import_error.is_some());
    assert!(harness.query_by_label("Cannot Import Input").is_some());
}

#[test]
fn test_save_project_modal_flags_codec_disclosure_and_validation() {
    struct State {
        modal: SaveProjectModalState,
        cmds: Vec<ProjectHubUiCommand>,
    }

    let mut modal = SaveProjectModalState::new();
    modal.open_with_defaults(
        "",
        "Initial draft",
        &["A. Researcher".to_string(), "B. Scientist".to_string()],
        &["ubiquitin".to_string(), "backbone".to_string()],
        ProjectKind::Project,
        StorageMode::AutoHybrid {
            max_embed_bytes: DEFAULT_AUTO_HYBRID_MAX_EMBED_BYTES,
        },
    );

    let mut harness = build_harness(
        State {
            modal,
            cmds: Vec::new(),
        },
        |ctx, st| {
            let emitted = st.modal.show(ctx);
            st.cmds.extend(emitted);
        },
    );
    harness.run();

    // Empty title blocks save with inline error.
    harness
        .get_by_role_and_label(egui::accesskit::Role::Button, "Save Project")
        .click();
    harness.run();
    assert!(harness.state().cmds.is_empty());
    assert!(harness.state().modal.validation_error.is_some());
    assert!(harness.state().modal.open);

    // Set title, switch to Lab Template, Compact mode, Zender 12-bit bit-grooming, and sanitize.
    harness.state_mut().modal.title = "Lab Backbone SOP".to_string();
    harness.run();
    harness
        .get_by_label("Lab Template (.ferric-template)")
        .click();
    harness.run();
    harness.get_by_label("Compact").click();
    harness.run();
    harness
        .get_by_label("Opt-in Zender 12-bit bit-grooming (lossy)")
        .click();
    harness.run();
    // Accuracy disclosure must be rendered immediately when lossy option is chosen.
    assert!(harness
        .query_by_label("Lossy Quantization Disclosure (Zender, 2016)")
        .is_some());
    harness
        .get_by_label(
            "Sanitize for blind review (strip absolute paths, authors, timestamps, private notes)",
        )
        .click();
    harness.run();

    harness
        .get_by_role_and_label(egui::accesskit::Role::Button, "Save Project")
        .click();
    harness.run();

    assert!(!harness.state().modal.open);
    assert_eq!(harness.state().cmds.len(), 1);
    let ProjectHubUiCommand::SaveNow(ref req) = harness.state().cmds[0] else {
        panic!("expected SaveNow command");
    };
    assert_eq!(req.title, "Lab Backbone SOP");
    assert_eq!(req.description, "Initial draft");
    assert_eq!(req.authors, vec!["A. Researcher", "B. Scientist"]);
    assert_eq!(req.tags, vec!["ubiquitin", "backbone"]);
    assert_eq!(req.kind, ProjectKind::Template);
    assert_eq!(req.storage_mode, StorageMode::Compact);
    assert!(req.lossy_bit_grooming);
    assert_eq!(req.keep_mantissa_bits, DEFAULT_BIT_GROOM_KEEP_MANTISSA_BITS);
    assert_eq!(
        req.array_codec(),
        ArrayCodec::BitGroomedShuffleDeltaDeflateF32 {
            keep_mantissa_bits: 12
        }
    );
    assert!(req.sanitize_for_blind_review);
    assert_eq!(req.sanitize_options(), Some(SanitizeOptions::default()));
    assert_eq!(req.suggested_filename, "Lab_Backbone_SOP.ferric-template");

    // Verify 2^-12 (≈ 2.44e-4) bit-grooming disclosure and B4-gui Linked warnings/disabling.
    let mut web_modal = SaveProjectModalState::new();
    web_modal.linked_mode_disabled = true;
    web_modal.open_with_defaults(
        "Web Save",
        "",
        &[],
        &[],
        ProjectKind::Project,
        StorageMode::Linked,
    );
    assert!(
        !matches!(web_modal.storage_mode, StorageMode::Linked),
        "linked_mode_disabled must clamp Linked away when opening modal"
    );
    let mut web_h = build_harness(
        State {
            modal: web_modal,
            cmds: Vec::new(),
        },
        |ctx, st| {
            st.cmds.extend(st.modal.show(ctx));
        },
    );
    web_h.run();
    assert!(web_h
        .query_by_label("Linked")
        .expect("Linked radio rendered")
        .accesskit_node()
        .is_disabled());
    assert!(web_h
        .query_by_label(
            "Linked mode requires desktop filesystem paths and is disabled in the browser. Use Auto-Hybrid, Embedded, or Compact."
        )
        .is_some());

    let mut desk_modal = SaveProjectModalState::new();
    desk_modal.linked_mode_disabled = false;
    desk_modal.has_unbacked_spectra_for_link = true;
    desk_modal.open_with_defaults(
        "Desktop Save",
        "",
        &[],
        &[],
        ProjectKind::Project,
        StorageMode::Linked,
    );
    let mut desk_h = build_harness(
        State {
            modal: desk_modal,
            cmds: Vec::new(),
        },
        |ctx, st| {
            st.cmds.extend(st.modal.show(ctx));
        },
    );
    desk_h.run();
    assert!(desk_h
        .query_by_label("Warning — In-Memory Spectra Have No Backing Path on Disk")
        .is_some());
}

#[test]
fn test_share_link_modal_budget_green_warning_and_over_cap_states() {
    struct State {
        modal: ShareLinkModalState,
        cmds: Vec<ProjectHubUiCommand>,
    }

    // 1. Green (< 8 KiB) + sanitize toggle + Copy click
    let mut modal = ShareLinkModalState::new();
    modal.open_with_fragment("https://ferric.app/", "#p=v1:abcd_0123", None, true);
    assert_eq!(modal.budget_level(), ShareBudgetLevel::Ok);
    let mut harness = build_harness(
        State {
            modal,
            cmds: Vec::new(),
        },
        |ctx, st| {
            let emitted = st.modal.show(ctx);
            st.cmds.extend(emitted);
        },
    );
    harness.run();
    assert!(harness
        .query_by_label("Compact Share Link (< 8 KiB)")
        .is_some());
    harness
        .get_by_label("Blind review: redact title & project ID")
        .click();
    harness.run();
    harness.get_by_label("Copy Share Link").click();
    harness.run();
    assert_eq!(
        harness.state().cmds,
        vec![
            ProjectHubUiCommand::RefreshSharePreview {
                base_url: "https://ferric.app/".to_string(),
                sanitize: false,
            },
            ProjectHubUiCommand::CopyShareLink {
                base_url: "https://ferric.app/".to_string(),
                sanitize: false,
            },
        ]
    );

    // 2. Amber warning (8-64 KiB)
    let warn_frag = format!("#p=v1:{}", "A".repeat(SHARE_FRAGMENT_WARN_BYTES + 200));
    let mut warn_modal = ShareLinkModalState::new();
    warn_modal.open_with_fragment("https://ferric.app/", warn_frag, None, true);
    assert_eq!(warn_modal.budget_level(), ShareBudgetLevel::Warning);
    let mut warn_harness = build_harness(
        State {
            modal: warn_modal,
            cmds: Vec::new(),
        },
        |ctx, st| {
            let emitted = st.modal.show(ctx);
            st.cmds.extend(emitted);
        },
    );
    warn_harness.run();
    assert!(warn_harness
        .query_by_label("Large Share Link (8-64 KiB Warning)")
        .is_some());
    warn_harness.get_by_label("Copy Share Link").click();
    warn_harness.run();
    assert_eq!(warn_harness.state().cmds.len(), 1);

    // 3. Red over-cap (> 64 KiB): disables Copy and recommends .ferric download.
    let mut over_modal = ShareLinkModalState::new();
    over_modal.open_with_fragment(
        "https://ferric.app/",
        "",
        Some(SHARE_FRAGMENT_MAX_BYTES + 4096),
        true,
    );
    assert_eq!(over_modal.budget_level(), ShareBudgetLevel::OverCap);
    let mut over_harness = build_harness(
        State {
            modal: over_modal,
            cmds: Vec::new(),
        },
        |ctx, st| {
            let emitted = st.modal.show(ctx);
            st.cmds.extend(emitted);
        },
    );
    over_harness.run();
    assert!(over_harness
        .query_by_label("Over 64 KiB Cap - Download .ferric Instead")
        .is_some());
    over_harness.get_by_label("Copy Share Link").click();
    over_harness.run();
    assert!(
        over_harness.state().cmds.is_empty(),
        "over-cap Copy Share Link must be disabled and emit no command"
    );

    // 4. Error state with attempted byte count (e.g. 76,184 B) shows actual count + red Over-Cap
    //    badge and NEVER shows 0 B or green "Compact Share Link (< 8 KiB)".
    let mut err_modal = ShareLinkModalState::new();
    err_modal.open_with_error(
        "https://ferric.app/",
        "share fragment length 76184 bytes exceeds hard limit 65536 bytes",
        Some(76_184),
        true,
    );
    let mut err_harness = build_harness(
        State {
            modal: err_modal,
            cmds: Vec::new(),
        },
        |ctx, st| {
            let emitted = st.modal.show(ctx);
            st.cmds.extend(emitted);
        },
    );
    err_harness.run();
    assert!(err_harness
        .query_by_label("Over 64 KiB Cap - Download .ferric Instead")
        .is_some());
    assert!(err_harness
        .query_by_label("Compact Share Link (< 8 KiB)")
        .is_none());
    assert!(err_harness
        .query_by_label("Link size: 74.4 KiB (76184 B) / 64.0 KiB (65536 B)")
        .is_some());

    // 5. Generic encode error without byte count must also never show green "safe to paste".
    let mut gen_err_modal = ShareLinkModalState::new();
    gen_err_modal.open_with_error("https://ferric.app/", "serialization failed", None, true);
    let mut gen_err_harness = build_harness(
        State {
            modal: gen_err_modal,
            cmds: Vec::new(),
        },
        |ctx, st| {
            let emitted = st.modal.show(ctx);
            st.cmds.extend(emitted);
        },
    );
    gen_err_harness.run();
    assert!(gen_err_harness
        .query_by_label("Share Link Encoding Failed")
        .is_some());
    assert!(gen_err_harness
        .query_by_label("Compact Share Link (< 8 KiB)")
        .is_none());
}

#[test]
fn test_remote_import_confirm_modal_valid_confirm_and_ssrf_refusal() {
    struct State {
        modal: RemoteImportConfirmModal,
        cmds: Vec<ProjectHubUiCommand>,
    }

    // 1. Valid public HTTPS URL displays host/path/cap + security warning and confirms explicitly.
    let mut modal = RemoteImportConfirmModal::new();
    modal.open_for_url("https://example.org/studies/ubq.ferric#ignored");
    let mut harness = build_harness(
        State {
            modal,
            cmds: Vec::new(),
        },
        |ctx, st| {
            let emitted = st.modal.show(ctx);
            st.cmds.extend(emitted);
        },
    );
    harness.run();
    assert!(harness.query_by_label("example.org").is_some());
    assert!(harness.query_by_label("/studies/ubq.ferric").is_some());
    assert!(harness
        .query_by_label("Security Warning - Explicit Confirmation Required")
        .is_some());

    harness.get_by_label("Download & Open").click();
    harness.run();
    assert!(!harness.state().modal.open);
    assert_eq!(harness.state().cmds.len(), 1);
    match &harness.state().cmds[0] {
        ProjectHubUiCommand::ConfirmRemoteFetch(token) => {
            assert_eq!(
                token.approved_url(),
                "https://example.org/studies/ubq.ferric"
            );
        }
        other => panic!("expected ConfirmRemoteFetch, got {other:?}"),
    }

    // 2. SSRF / insecure URLs are refused inline without offering Download & Open.
    let blocked_urls = [
        "http://example.org/studies/ubq.ferric",
        "https://localhost/ubq.ferric",
        "https://127.0.0.1/ubq.ferric",
        "https://10.0.0.5/ubq.ferric",
        "https://192.168.1.20/ubq.ferric",
        "https://169.254.169.254/latest/meta-data",
        "https://127.0x.0x.1/",
        "https://0x/",
        "https://10.0x.0x.1/",
        "https://192.168.0x.1/",
        "https://[::ffff:127.0.0.1]/",
        "https://2130706433/ubq.ferric",
        "https://0x7f000001/ubq.ferric",
        "https://user:pass@example.org/ubq.ferric",
        "file:///etc/passwd",
    ];
    for url in blocked_urls {
        let mut bad_modal = RemoteImportConfirmModal::new();
        bad_modal.open_for_url(url);
        let mut bad_harness = build_harness(
            State {
                modal: bad_modal,
                cmds: Vec::new(),
            },
            |ctx, st| {
                let emitted = st.modal.show(ctx);
                st.cmds.extend(emitted);
            },
        );
        bad_harness.run();
        assert!(
            bad_harness
                .query_by_label("Refused Unsafe Remote URL")
                .is_some(),
            "expected inline refusal for {url:?}"
        );
        assert!(
            bad_harness.query_by_label("Download & Open").is_none(),
            "must NOT render Confirm button for blocked URL {url:?}"
        );
        bad_harness.get_by_label("Cancel").click();
        bad_harness.run();
        assert_eq!(
            bad_harness.state().cmds,
            vec![ProjectHubUiCommand::CancelRemoteFetch]
        );
        assert!(!bad_harness.state().modal.open);
    }
}

#[test]
fn test_crash_recovery_modal_caps_to_3_restore_latest_individual_and_discard() {
    struct State {
        modal: CrashRecoveryModal,
        cmds: Vec<ProjectHubUiCommand>,
    }

    let make_snap = |slot: usize, seq: u64, title: &str| RecoverySnapshotMeta {
        slot,
        seq,
        filename: format!("recovery_{slot}.ferric"),
        title: title.to_string(),
        source_path: Some("/lab/work.ferric".to_string()),
        saved_utc: format!("2026-12-19T22:0{seq}:00Z"),
        byte_len: 1024 * (seq as usize + 1),
    };

    // Provide 4 snapshots; modal must show only the 3 newest (seq 3, 2, 1).
    let snaps = vec![
        make_snap(0, 0, "Oldest Dropped"),
        make_snap(1, 1, "Snapshot One"),
        make_snap(2, 2, "Snapshot Two"),
        make_snap(0, 3, "Snapshot Three"),
    ];

    // 1. Restore Latest
    let mut modal = CrashRecoveryModal::new();
    modal.open_with_snapshots(snaps.clone());
    assert_eq!(modal.snapshots.len(), 3);
    let mut harness = build_harness(
        State {
            modal,
            cmds: Vec::new(),
        },
        |ctx, st| {
            let emitted = st.modal.show(ctx);
            st.cmds.extend(emitted);
        },
    );
    harness.run();
    assert!(harness.query_by_label("Snapshot Three").is_some());
    assert!(harness.query_by_label("Snapshot Two").is_some());
    assert!(harness.query_by_label("Snapshot One").is_some());
    assert!(harness.query_by_label("Oldest Dropped").is_none());
    assert!(harness.query_by_label("Latest").is_some());

    harness.get_by_label("Restore Latest").click();
    harness.run();
    assert!(!harness.state().modal.open);
    assert_eq!(
        harness.state().cmds,
        vec![ProjectHubUiCommand::RecoverCrashSnapshot(
            "recovery_0.ferric".to_string()
        )]
    );

    // 2. Restore an older specific snapshot (seq 1 -> recovery_1.ferric)
    let mut modal2 = CrashRecoveryModal::new();
    modal2.open_with_snapshots(snaps.clone());
    let mut harness2 = build_harness(
        State {
            modal: modal2,
            cmds: Vec::new(),
        },
        |ctx, st| {
            let emitted = st.modal.show(ctx);
            st.cmds.extend(emitted);
        },
    );
    harness2.run();
    harness2.get_all_by_label("Restore").nth(2).unwrap().click();
    harness2.run();
    assert_eq!(
        harness2.state().cmds,
        vec![ProjectHubUiCommand::RecoverCrashSnapshot(
            "recovery_1.ferric".to_string()
        )]
    );

    // 3. Discard
    let mut modal3 = CrashRecoveryModal::new();
    modal3.open_with_snapshots(snaps);
    let mut harness3 = build_harness(
        State {
            modal: modal3,
            cmds: Vec::new(),
        },
        |ctx, st| {
            let emitted = st.modal.show(ctx);
            st.cmds.extend(emitted);
        },
    );
    harness3.run();
    harness3.get_by_label("Discard").click();
    harness3.run();
    assert!(!harness3.state().modal.open);
    assert_eq!(
        harness3.state().cmds,
        vec![ProjectHubUiCommand::DiscardCrashRecovery]
    );
}

#[test]
fn test_share_modal_sanitize_toggle_live_refreshes_preview_and_badge() {
    struct State {
        modal: ShareLinkModalState,
        cmds: Vec<ProjectHubUiCommand>,
    }

    let mut modal = ShareLinkModalState::new();
    modal.open_with_fragment(
        "https://ferric.app/",
        "#p=v1:sanitized_short",
        Some(21),
        true,
    );
    let mut harness = build_harness(
        State {
            modal,
            cmds: Vec::new(),
        },
        |ctx, st| {
            let emitted = st.modal.show(ctx);
            for cmd in emitted {
                if let ProjectHubUiCommand::RefreshSharePreview {
                    ref base_url,
                    sanitize,
                } = cmd
                {
                    if !sanitize {
                        let larger =
                            format!("#p=v1:{}", "B".repeat(SHARE_FRAGMENT_WARN_BYTES + 64));
                        st.modal.open_with_fragment(
                            base_url.clone(),
                            larger.clone(),
                            Some(larger.len()),
                            false,
                        );
                    }
                }
                st.cmds.push(cmd);
            }
        },
    );
    harness.run();
    assert!(harness
        .query_by_label("Compact Share Link (< 8 KiB)")
        .is_some());

    harness
        .get_by_label("Blind review: redact title & project ID")
        .click();
    harness.run();
    harness.run();
    assert_eq!(
        harness.state().cmds,
        vec![ProjectHubUiCommand::RefreshSharePreview {
            base_url: "https://ferric.app/".to_string(),
            sanitize: false,
        }]
    );
    assert!(harness
        .query_by_label("Large Share Link (8-64 KiB Warning)")
        .is_some());
}

#[test]
fn test_remote_import_blocked_modal_closes_on_escape() {
    struct State {
        modal: RemoteImportConfirmModal,
        cmds: Vec<ProjectHubUiCommand>,
    }

    let mut modal = RemoteImportConfirmModal::new();
    modal.open_for_url("http://127.0.0.1/blocked.ferric");
    let mut harness = build_harness(
        State {
            modal,
            cmds: Vec::new(),
        },
        |ctx, st| {
            let emitted = st.modal.show(ctx);
            st.cmds.extend(emitted);
        },
    );
    harness.run();
    assert!(harness
        .query_by_label("Refused Unsafe Remote URL")
        .is_some());
    assert!(harness
        .query_by_role_and_label(egui::accesskit::Role::Window, "Remote URL Blocked")
        .is_some());
    harness.key_press(egui::Key::Escape);
    harness.run();
    assert!(!harness.state().modal.open);
    assert_eq!(
        harness.state().cmds,
        vec![ProjectHubUiCommand::CancelRemoteFetch]
    );
}

#[test]
fn test_project_hub_modal_closes_on_escape() {
    struct State {
        hub: ProjectHubModalState,
        recent: RecentProjectsStore,
    }

    let mut hub = ProjectHubModalState::new();
    hub.open_tab(ProjectHubTab::StartingPoints);
    let mut harness = build_harness(
        State {
            hub,
            recent: RecentProjectsStore::default(),
        },
        |ctx, st| {
            let _ = st.hub.show(ctx, &st.recent);
        },
    );
    harness.run();
    assert!(harness.query_by_label("FERRIC Project Hub").is_some());
    harness.key_press(egui::Key::Escape);
    harness.run();
    assert!(!harness.state().hub.open);
}
