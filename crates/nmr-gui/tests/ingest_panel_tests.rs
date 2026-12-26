//! Integration tests for `nmr_gui::ingest_panel` (`T09.2` Editable Experiment Selection Matrix
//! and cross-platform `DroppedFile` folder/archive/`.nef` ingestion).

use nmr_core::classify::{
    ClassifiedAxis, ClassifiedExperiment, DataState, ExperimentDimensionality, ExperimentVendor,
    NusSummary, ProblemRegime, PulseSequenceClass, QuadratureKind, WorkspaceInventory,
};
use nmr_core::session::{write_session_nef_str, WorkbenchSessionState};
use nmr_gui::ingest_panel::{
    ingest_dropped_files_native, ingest_dropped_payloads, DroppedPayload, InMemoryDroppedFile,
    IngestDropOutcome, IngestPanelState,
};

fn make_exp(
    rel_path: &str,
    dim: ExperimentDimensionality,
    data_state: DataState,
    mhz: f64,
    pulse_class: PulseSequenceClass,
    selected_by_default: bool,
) -> ClassifiedExperiment {
    ClassifiedExperiment {
        relative_path: rel_path.to_string(),
        display_name: rel_path.to_string(),
        vendor: ExperimentVendor::Bruker,
        dimensionality: dim,
        data_state,
        spectrometer_mhz: Some(mhz),
        axes: vec![ClassifiedAxis {
            label: "F2".to_string(),
            nucleus: "1H".to_string(),
            points: 1024,
            sw_ppm: Some(14.0),
            carrier_ppm: Some(4.7),
            obs_mhz: Some(mhz),
            quadrature: QuadratureKind::Dqd,
        }],
        quadrature_badge: "Echo-Antiecho".to_string(),
        nus: NusSummary::default(),
        pulse_class,
        pulse_program: Some("hsqcetf3gpsi".to_string()),
        title: None,
        raw_signal_bytes: 65536,
        processed_bytes: 0,
        selected_by_default,
        notes: Vec::new(),
    }
}

/// Build an uncompressed IEEE 1003.1 `ustar` archive in memory from `(path, payload)` entries.
fn build_ustar_archive(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    for &(name, data) in files {
        let mut hdr = [0u8; 512];
        let name_bytes = name.as_bytes();
        let copy_len = name_bytes.len().min(100);
        hdr[..copy_len].copy_from_slice(&name_bytes[..copy_len]);
        hdr[100..108].copy_from_slice(b"0000644\0");
        hdr[108..116].copy_from_slice(b"0001000\0");
        hdr[116..124].copy_from_slice(b"0001000\0");
        let size_octal = format!("{:011o}\0", data.len());
        hdr[124..136].copy_from_slice(size_octal.as_bytes());
        hdr[136..148].copy_from_slice(b"14600000000\0");
        hdr[148..156].fill(b' ');
        hdr[156] = b'0';
        hdr[257..263].copy_from_slice(b"ustar\0");
        hdr[263..265].copy_from_slice(b"00");

        let cksum: u32 = hdr.iter().map(|&b| u32::from(b)).sum();
        let chk_str = format!("{cksum:06o}\0 ");
        hdr[148..156].copy_from_slice(chk_str.as_bytes());

        out.extend_from_slice(&hdr);
        out.extend_from_slice(data);
        let pad = (512 - (data.len() % 512)) % 512;
        if pad > 0 {
            out.resize(out.len() + pad, 0);
        }
    }
    out.resize(out.len() + 1024, 0);
    out
}

/// Wrap raw bytes in a valid RFC 1952 GZIP + RFC 1951 stored-DEFLATE stream (zero extra crates).
fn wrap_gzip_stored(raw: &[u8]) -> Vec<u8> {
    fn crc32_ieee(bytes: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in bytes {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg() & 0xEDB8_8320;
                crc = (crc >> 1) ^ mask;
            }
        }
        !crc
    }

    let mut gz = vec![0x1f, 0x8b, 0x08, 0x00, 0, 0, 0, 0, 0x00, 0x03];
    let chunks: Vec<&[u8]> = if raw.is_empty() {
        vec![&[]]
    } else {
        raw.chunks(32_768).collect()
    };
    for (idx, chunk) in chunks.iter().enumerate() {
        let bfinal = u8::from(idx + 1 == chunks.len());
        gz.push(bfinal); // BFINAL | BTYPE=00 (stored)
        let len = chunk.len() as u16;
        let nlen = !len;
        gz.extend_from_slice(&len.to_le_bytes());
        gz.extend_from_slice(&nlen.to_le_bytes());
        gz.extend_from_slice(chunk);
    }
    gz.extend_from_slice(&crc32_ieee(raw).to_le_bytes());
    gz.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    gz
}

#[test]
fn test_ingest_panel_initialization_decoy_exclusion_and_override_persistence() {
    let inv = WorkspaceInventory {
        root_name: "protein_bundle".to_string(),
        experiments: vec![
            // Row 0: 1D pulsecal decoy (even if selected_by_default were true, 1D must be excluded!)
            make_exp(
                "1_pulsecal",
                ExperimentDimensionality::Dim1D,
                DataState::RawFid,
                600.13,
                PulseSequenceClass::Unknown,
                true,
            ),
            // Row 1: 2D 15N-HSQC on 600 MHz magnet
            make_exp(
                "10_hsqc",
                ExperimentDimensionality::Dim2D,
                DataState::Both,
                600.13,
                PulseSequenceClass::N15Hsqc,
                true,
            ),
            // Row 2: 3D HNCACB on 800 MHz magnet (multi-magnet bundle — never penalized!)
            make_exp(
                "20_hncacb",
                ExperimentDimensionality::Dim3D,
                DataState::Processed,
                800.13,
                PulseSequenceClass::Hncacb,
                true,
            ),
            // Row 3: Ambiguous custom pulse program initially classified Unknown (2D/3D)
            make_exp(
                "30_custom_cbca",
                ExperimentDimensionality::Dim3D,
                DataState::RawFid,
                800.13,
                PulseSequenceClass::Unknown,
                false,
            ),
        ],
        auxiliary_files: Vec::new(),
        problem_regime: ProblemRegime::GlobularBackbone,
        secondary_regimes: Vec::new(),
        missing_input_hints: vec!["No polymer sequence found in workspace.".to_string()],
        elapsed_ms: 4.2,
    };

    let mut panel = IngestPanelState::from_inventory(inv);

    // 1D & Unknown decoys default to unchecked; 2D/3D backbone experiments default to checked
    assert_eq!(panel.selected, vec![false, true, true, false]);
    assert_eq!(panel.selected_count(), 2);

    // Missing sequence hint present initially, cleared once user pastes sequence
    assert!(!panel.dynamic_missing_hints().is_empty());
    // Multi-magnet (600 MHz + 800 MHz) never generates any penalty hint
    assert!(panel
        .dynamic_missing_hints()
        .iter()
        .all(|h| !h.to_ascii_lowercase().contains("magnet") && !h.contains("MHz")));

    panel.sequence_text = ">ubq_mini\nMQIFVKTLTGK".to_string();
    assert!(panel.dynamic_missing_hints().is_empty());
    assert_eq!(panel.parsed_sequence_three_letter().len(), 11);

    // Override Row 3 (`Unknown` -> `Cbcaconh`): persists override and auto-includes the 3D row
    panel.override_pulse_class(3, PulseSequenceClass::Cbcaconh);
    assert_eq!(panel.effective_classes[3], PulseSequenceClass::Cbcaconh);
    assert!(panel.user_overridden[3]);
    assert!(panel.selected[3]);

    // Override Row 2 (`Hncacb` -> `Hnca`): persists across select_all_2d_3d and plan build
    panel.override_pulse_class(2, PulseSequenceClass::Hnca);
    panel.select_all_2d_3d();
    assert_eq!(panel.selected, vec![false, true, true, true]);

    let plan = panel.build_execution_plan();
    assert_eq!(plan.selected_experiments.len(), 3);
    assert_eq!(
        plan.selected_experiments[0].effective_class,
        PulseSequenceClass::N15Hsqc
    );
    assert_eq!(
        plan.selected_experiments[1].effective_class,
        PulseSequenceClass::Hnca
    );
    assert_eq!(plan.selected_experiments[1].solver_exp_name, Some("HNCA"));
    assert_eq!(
        plan.selected_experiments[2].effective_class,
        PulseSequenceClass::Cbcaconh
    );
    assert_eq!(
        plan.selected_experiments[2].solver_exp_name,
        Some("CBCACONH")
    );
}

#[test]
fn test_nef_session_drop_detection_native_and_wasm_payload() {
    let sess = WorkbenchSessionState::from_fasta_sequence("MiniUbq", ">u\nMQIFVKTL");
    let nef_bytes = write_session_nef_str(&sess).into_bytes();

    // 1. Cross-platform `wasm32`-compatible `DroppedPayload`
    let outcome = ingest_dropped_payloads(&[DroppedPayload::new(
        "mini_ubq_session.nef",
        nef_bytes.clone(),
    )])
    .expect("NEF payload ingest");
    match outcome {
        IngestDropOutcome::NefSession {
            source_name,
            nef_bytes: out_bytes,
        } => {
            assert_eq!(source_name, "mini_ubq_session.nef");
            assert_eq!(out_bytes, nef_bytes);
        }
        other => panic!("expected NefSession, got {other:?}"),
    }

    // 2. `egui::DroppedFile` trait handle (`InMemoryDroppedFile`)
    let handle = InMemoryDroppedFile::into_handle("restored.nef", nef_bytes.clone());
    let outcome2 = ingest_dropped_files_native(&[handle]).expect("DroppedFile NEF ingest");
    assert!(matches!(outcome2, IngestDropOutcome::NefSession { .. }));
}

#[test]
fn test_wasm_compatible_tar_and_targz_bundle_byte_ingestion() {
    let fasta = b">cisd3_frag\nMQIFVKTLTGKTITLEVEPS\n";
    let pulsecal_acqus = b"##TITLE= Parameter file\n##$PULPROG= <pulsecal>\n##$TD= 16384\n##$SW= 16.0\n##$SFO1= 800.13\n##$BF1= 800.13\n##$NUC1= <1H>\n";
    let hsqc_acqus = b"##TITLE= 15N-HSQC\n##$PULPROG= <hsqcetf3gpsi>\n##$PARMODE= 1\n##$TD= 2048\n##$SW= 14.0\n##$SFO1= 800.13\n##$BF1= 800.13\n##$NUC1= <1H>\n";
    let hsqc_acqu2s =
        b"##$TD= 256\n##$SW= 32.0\n##$SFO1= 81.08\n##$BF1= 81.08\n##$NUC1= <15N>\n##$FnMODE= 6\n";
    let hncacb_acqus = b"##TITLE= 3D HNCACB\n##$PULPROG= <hncacbgpwg3d>\n##$PARMODE= 2\n##$FnTYPE= 2\n##$TD= 2048\n##$SW= 14.0\n##$SFO1= 800.13\n##$BF1= 800.13\n##$NUC1= <1H>\n";
    let hncacb_acqu2s =
        b"##$TD= 128\n##$SW= 64.0\n##$SFO1= 201.20\n##$BF1= 201.20\n##$NUC1= <13C>\n##$FnMODE= 5\n";
    let hncacb_acqu3s =
        b"##$TD= 64\n##$SW= 32.0\n##$SFO1= 81.08\n##$BF1= 81.08\n##$NUC1= <15N>\n##$FnMODE= 6\n";
    let nuslist = b"0 0\n1 2\n3 1\n5 4\n";
    let dummy_ser = vec![0u8; 8192];

    let tar_bytes = build_ustar_archive(&[
        ("bundle/protein.fasta", fasta),
        ("bundle/1/acqus", pulsecal_acqus),
        ("bundle/1/fid", &dummy_ser[..1024]),
        ("bundle/10/acqus", hsqc_acqus),
        ("bundle/10/acqu2s", hsqc_acqu2s),
        ("bundle/10/ser", &dummy_ser),
        ("bundle/20/acqus", hncacb_acqus),
        ("bundle/20/acqu2s", hncacb_acqu2s),
        ("bundle/20/acqu3s", hncacb_acqu3s),
        ("bundle/20/nuslist", nuslist),
        ("bundle/20/ser", &dummy_ser),
    ]);

    // Test 1: Uncompressed `.tar` via `egui::DroppedFile` (`InMemoryDroppedFile`)
    let tar_handle = InMemoryDroppedFile::into_handle("spectrometer_bundle.tar", tar_bytes.clone());
    let tar_outcome = ingest_dropped_files_native(&[tar_handle]).expect("tar drop ingest");
    let panel_tar = match tar_outcome {
        IngestDropOutcome::Workspace(p) => p,
        other => panic!("expected Workspace outcome for .tar, got {other:?}"),
    };

    assert_eq!(
        panel_tar.inventory.problem_regime,
        ProblemRegime::GlobularBackbone
    );
    assert_eq!(panel_tar.parsed_sequence_three_letter().len(), 20);
    assert_eq!(panel_tar.inventory.experiments.len(), 3);

    // Verify 1D `pulsecal` is unchecked while 2D `N15Hsqc` and 3D `Hncacb` are checked
    for (idx, exp) in panel_tar.inventory.experiments.iter().enumerate() {
        if exp.dimensionality == ExperimentDimensionality::Dim1D {
            assert!(
                !panel_tar.selected[idx],
                "1D pulsecal decoy must be unchecked"
            );
        } else {
            assert!(
                panel_tar.selected[idx],
                "2D/3D backbone row must be checked"
            );
        }
    }

    // Test 2: GZIP `.tar.gz` via `wasm32`-compatible `ingest_dropped_payloads`
    let targz_bytes = wrap_gzip_stored(&tar_bytes);
    let targz_outcome = ingest_dropped_payloads(&[DroppedPayload::new(
        "spectrometer_bundle.tar.gz",
        targz_bytes,
    )])
    .expect("tar.gz byte ingest");
    let panel_gz = match targz_outcome {
        IngestDropOutcome::Workspace(p) => p,
        other => panic!("expected Workspace outcome for .tar.gz, got {other:?}"),
    };

    assert_eq!(panel_gz.inventory.experiments.len(), 3);
    assert_eq!(panel_gz.selected_count(), 2);
    assert_eq!(panel_gz.parsed_sequence_three_letter().len(), 20);
    assert!(panel_gz
        .inventory
        .experiments
        .iter()
        .any(|e| e.pulse_class == PulseSequenceClass::Hncacb && e.nus.is_nus));
}

#[test]
fn test_1d_only_folder_routes_to_spectra1d_and_bare_1r_gives_actionable_error() {
    let si = 64usize;
    let procs = format!(
        "##TITLE= test\n##$SI= {si}\n##$OFFSET= 10.0\n##$SW_p= 5000.0\n##$SF= 500.0\n##$NC_proc= 0\n##$BYTORDP= 0\n##$DTYPP= 0\n##$AXNUC= <1H>\n##END=\n"
    );
    let acqus = "##TITLE= acqus\n##$PULPROG= <zg30>\n##$NUC1= <1H>\n##END=\n";
    let mut bytes_1r = Vec::with_capacity(si * 4);
    for i in 0..si {
        let v: i32 = if i == 20 { 100_000 } else { 50 };
        bytes_1r.extend_from_slice(&v.to_le_bytes());
    }

    // 1. Multi-expno 1D Bruker folder -> IngestDropOutcome::Spectra1D directly
    let payloads_1d = vec![
        DroppedPayload::new("study/1/acqus", acqus.as_bytes().to_vec()),
        DroppedPayload::new("study/1/pdata/1/procs", procs.as_bytes().to_vec()),
        DroppedPayload::new("study/1/pdata/1/1r", bytes_1r.clone()),
        DroppedPayload::new("study/2/acqus", acqus.as_bytes().to_vec()),
        DroppedPayload::new("study/2/pdata/1/procs", procs.as_bytes().to_vec()),
        DroppedPayload::new("study/2/pdata/1/1r", bytes_1r.clone()),
    ];
    let out_1d = ingest_dropped_payloads(&payloads_1d).expect("1D multi-expno folder");
    match out_1d {
        IngestDropOutcome::Spectra1D {
            source_name,
            spectra,
        } => {
            assert_eq!(source_name, "study");
            assert_eq!(spectra.len(), 2);
            assert_eq!(spectra[0].len(), si);
        }
        other => panic!("expected Spectra1D for 1D-only folder, got {other:?}"),
    }

    // 2. Bare `1r` without `procs` -> friendly actionable error instead of empty 0-experiment matrix
    let bare_err = ingest_dropped_payloads(&[DroppedPayload::new("1r", bytes_1r)])
        .expect_err("bare 1r must surface actionable guidance");
    assert!(
        bare_err.contains("requires its sibling 'procs'"),
        "{bare_err}"
    );
}

#[allow(clippy::too_many_arguments)]
fn build_ucsf_header_and_tiles_2d(
    nuc0: &str,
    n0: u32,
    obs0: f32,
    sw0_hz: f32,
    ref0_ppm: f32,
    nuc1: &str,
    n1: u32,
    obs1: f32,
    sw1_hz: f32,
    ref1_ppm: f32,
) -> Vec<u8> {
    let mut b = vec![0u8; 180 + 2 * 128 + (n0 as usize) * (n1 as usize) * 4];
    b[0..8].copy_from_slice(b"UCSF NMR");
    b[10] = 2;
    b[11] = 1;
    b[13] = 2;
    let put_ax = |slot: &mut [u8], nuc: &str, n: u32, obs: f32, sw: f32, rppm: f32| {
        let nb = nuc.as_bytes();
        slot[0..nb.len().min(6)].copy_from_slice(&nb[..nb.len().min(6)]);
        slot[8..12].copy_from_slice(&n.to_be_bytes());
        slot[16..20].copy_from_slice(&n.to_be_bytes());
        slot[20..24].copy_from_slice(&obs.to_be_bytes());
        slot[24..28].copy_from_slice(&sw.to_be_bytes());
        slot[28..32].copy_from_slice(&rppm.to_be_bytes());
    };
    put_ax(&mut b[180..308], nuc0, n0, obs0, sw0_hz, ref0_ppm);
    put_ax(&mut b[308..436], nuc1, n1, obs1, sw1_hz, ref1_ppm);
    b
}

#[test]
fn test_usf_ucsf_homonuclear_and_heteronuclear_2d_small_molecule_regime_and_1d_usf() {
    let noesy_usf = build_ucsf_header_and_tiles_2d(
        "1H", 16, 600.0, 6000.0, 10.0, "1H", 16, 600.0, 6000.0, 10.0,
    );
    let tocsy_usf = build_ucsf_header_and_tiles_2d(
        "1H", 16, 600.0, 6000.0, 10.0, "1H", 16, 600.0, 6000.0, 10.0,
    );
    let cosy_ucsf = build_ucsf_header_and_tiles_2d(
        "1H", 16, 600.0, 6000.0, 10.0, "1H", 16, 600.0, 6000.0, 10.0,
    );
    let roesy_sp2 = build_ucsf_header_and_tiles_2d(
        "1H", 16, 600.0, 6000.0, 10.0, "1H", 16, 600.0, 6000.0, 10.0,
    );
    let hmbc_usf = build_ucsf_header_and_tiles_2d(
        "13C", 16, 150.9, 33_200.0, 220.0, "1H", 16, 600.0, 6000.0, 10.0,
    );
    let con_usf = build_ucsf_header_and_tiles_2d(
        "15N", 16, 60.8, 2432.0, 142.0, "13C", 16, 150.9, 2414.0, 182.0,
    );

    // 1. Multi-file `.usf`/`.ucsf`/`.sp2` small-molecule correlation suite -> SmallMolecule2D, 0 sequence warning!
    let outcome = ingest_dropped_payloads(&[
        DroppedPayload::new("sample_noesy.usf", noesy_usf),
        DroppedPayload::new("sample_tocsy.usf", tocsy_usf),
        DroppedPayload::new("dqfcosy.ucsf", cosy_ucsf),
        DroppedPayload::new("troesy.sp2", roesy_sp2),
        DroppedPayload::new("c13_hmbc.usf", hmbc_usf),
    ])
    .expect("2D small-molecule .usf/.ucsf/.sp2 suite ingest");

    let panel = match outcome {
        IngestDropOutcome::Workspace(p) => p,
        other => panic!("expected Workspace for 2D .usf suite, got {other:?}"),
    };
    assert_eq!(
        panel.inventory.problem_regime,
        ProblemRegime::SmallMolecule2D
    );
    assert!(panel.is_sequence_free_regime());
    assert!(
        panel.dynamic_missing_hints().is_empty(),
        "SmallMolecule2D must NOT warn about missing polymer sequence, got {:?}",
        panel.dynamic_missing_hints()
    );
    assert_eq!(panel.inventory.experiments.len(), 5);
    assert_eq!(panel.selected_count(), 5);

    let classes: Vec<PulseSequenceClass> = panel
        .inventory
        .experiments
        .iter()
        .map(|e| e.pulse_class)
        .collect();
    assert!(classes.contains(&PulseSequenceClass::Noesy2D));
    assert!(classes.contains(&PulseSequenceClass::Tocsy2D));
    assert!(classes.contains(&PulseSequenceClass::Cosy2D));
    assert!(classes.contains(&PulseSequenceClass::Roesy2D));
    assert!(classes.contains(&PulseSequenceClass::C13Hmbc));

    // Verify `.usf` stem stripping (`sample_noesy.usf` -> `"sample_noesy"`)
    assert!(panel
        .inventory
        .experiments
        .iter()
        .any(|e| nmr_core::classify::strip_ucsf_extension(&e.display_name) == "sample_noesy"));
    assert!(panel
        .inventory
        .experiments
        .iter()
        .any(|e| nmr_core::classify::strip_ucsf_extension(&e.display_name) == "sample_tocsy"));

    // 2. Pseudo-2D DOSY standalone drop -> selected_by_default = true, sequence-free!
    let dosy_acqus = "##TITLE= dosy\n##$PULPROG= <ledbpgp2s>\n##$NUC1= <1H>\n##$SFO1= 500.0\n##$SW_h= 6000.0\n##$TD= 1024\n##END=\n";
    let dosy_acqu2s = "##TITLE= dosy\n##$TD= 16\n##$SW_h= 100.0\n##$SFO1= 500.0\n##END=\n";
    let dosy_out = ingest_dropped_payloads(&[
        DroppedPayload::new("dosy_run/1/acqus", dosy_acqus.as_bytes().to_vec()),
        DroppedPayload::new("dosy_run/1/acqu2s", dosy_acqu2s.as_bytes().to_vec()),
        DroppedPayload::new("dosy_run/1/difflist", b"0.02\n0.10\n0.50\n".to_vec()),
        DroppedPayload::new("dosy_run/1/ser", vec![0u8; 256]),
    ])
    .expect("DOSY ingest");
    let panel_dosy = match dosy_out {
        IngestDropOutcome::Workspace(p) => p,
        other => panic!("expected Workspace for DOSY, got {other:?}"),
    };
    assert_eq!(
        panel_dosy.inventory.experiments[0].pulse_class,
        PulseSequenceClass::Dosy2D
    );
    assert!(panel_dosy.selected[0]);
    assert!(panel_dosy.is_sequence_free_regime());
    assert!(panel_dosy.dynamic_missing_hints().is_empty());

    // 3. `2D CON` `.usf` drop -> `Con2D` + `Idp13cDetected`
    let con_out = ingest_dropped_payloads(&[DroppedPayload::new("asyn_con.usf", con_usf)])
        .expect("2D CON .usf ingest");
    let panel_con = match con_out {
        IngestDropOutcome::Workspace(p) => p,
        other => panic!("expected Workspace for 2D CON .usf, got {other:?}"),
    };
    assert_eq!(
        panel_con.inventory.experiments[0].pulse_class,
        PulseSequenceClass::Con2D
    );
    assert_eq!(
        panel_con.inventory.problem_regime,
        ProblemRegime::Idp13cDetected
    );

    // 4. 1D `.usf` (`ndim = 1`) drop -> routes directly to `IngestDropOutcome::Spectra1D`!
    let mut ucsf_1d = vec![0u8; 180 + 128 + 32 * 4];
    ucsf_1d[0..8].copy_from_slice(b"UCSF NMR");
    ucsf_1d[10] = 1; // ndim = 1
    ucsf_1d[11] = 1;
    ucsf_1d[13] = 2;
    ucsf_1d[180..182].copy_from_slice(b"1H");
    ucsf_1d[188..192].copy_from_slice(&32u32.to_be_bytes());
    ucsf_1d[196..200].copy_from_slice(&32u32.to_be_bytes());
    ucsf_1d[200..204].copy_from_slice(&500.0f32.to_be_bytes());
    ucsf_1d[204..208].copy_from_slice(&5000.0f32.to_be_bytes());
    ucsf_1d[208..212].copy_from_slice(&10.0f32.to_be_bytes());
    for i in 0..32usize {
        let v = if i == 12 { 100.0f32 } else { 0.5f32 };
        ucsf_1d[308 + i * 4..308 + (i + 1) * 4].copy_from_slice(&v.to_be_bytes());
    }
    let out_1d_usf = ingest_dropped_payloads(&[DroppedPayload::new("proton_1d.usf", ucsf_1d)])
        .expect("1D .usf ingest");
    match out_1d_usf {
        IngestDropOutcome::Spectra1D { spectra, .. } => {
            assert_eq!(spectra.len(), 1);
            assert_eq!(spectra[0].len(), 32);
        }
        other => panic!("expected Spectra1D for 1D .usf, got {other:?}"),
    }
}

#[test]
fn test_v0150_p1_8_browser_archive_caps_bulk_skip_1d_hostile_and_js_rust_cap_parity() {
    use nmr_gui::ingest_panel::try_load_1d_ucsf_or_pipe_bytes;

    // 1. JS/Rust browser cap parity: `ingest_panel.rs` inline JS has zero `512 MiB` / `384 MiB` vs
    //    `256 MiB` message mismatch, and never calls the 16 GiB `extract_archive_virtual_entries`!
    let src = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/ingest_panel.rs"),
    )
    .expect("read ingest_panel.rs");
    assert!(src.contains("Reached 256 MiB browser drop memory cap"));
    assert!(src.contains("Reached 256 MiB browser folder memory cap"));
    assert!(!src.contains("Reached 512 MiB browser drop memory cap"));
    assert!(!src.contains("extract_archive_virtual_entries(&p.name"));

    // 2. Archive containing valid 2D HSQC (`procs`/`proc2s`/`2rr`), unused imaginary quadrants
    //    (`2ii`, `3rri`), AND a 3D experiment: unused imaginary files are NEVER retained in `in_memory_files`.
    let hsqc_acqus = b"##TITLE= 15N-HSQC\n##$PULPROG= <hsqcetf3gpsi>\n##$PARMODE= 1\n##$TD= 256\n##$SW= 14.0\n##$SFO1= 600.13\n##$BF1= 600.13\n##$NUC1= <1H>\n";
    let hsqc_acqu2s =
        b"##$TD= 64\n##$SW= 32.0\n##$SFO1= 60.81\n##$BF1= 60.81\n##$NUC1= <15N>\n##$FnMODE= 6\n";
    let procs =
        b"##$SI= 4\n##$XDIM= 4\n##$SW_p= 6000.0\n##$SF= 600.13\n##$OFFSET= 10.0\n##$AXNUC= <1H>\n";
    let proc2s =
        b"##$SI= 4\n##$XDIM= 4\n##$SW_p= 2000.0\n##$SF= 60.81\n##$OFFSET= 130.0\n##$AXNUC= <15N>\n";
    let small_2rr = vec![0u8; 64];
    let imag_junk = vec![0xAAu8; 4096];

    let tar_bytes = build_ustar_archive(&[
        ("./study/10/acqus", hsqc_acqus),
        ("./study/10/acqu2s", hsqc_acqu2s),
        ("./study/10/pdata/1/procs", procs),
        ("./study/10/pdata/1/proc2s", proc2s),
        ("./study/10/pdata/1/2rr", &small_2rr),
        ("./study/10/pdata/1/2ii", &imag_junk),
        ("./study/10/pdata/1/3rri", &imag_junk),
    ]);
    let tgz_bytes = wrap_gzip_stored(&tar_bytes);
    let out = ingest_dropped_payloads(&[DroppedPayload::new("study.tgz", tgz_bytes)])
        .expect("ingest .tgz with ./ prefixes and imaginary files");
    let panel = match out {
        IngestDropOutcome::Workspace(p) => p,
        other => panic!("expected Workspace, got {other:?}"),
    };
    assert_eq!(panel.inventory.experiments.len(), 1);
    assert!(panel.in_memory_files.contains_key("study/10/pdata/1/2rr"));
    assert!(!panel.in_memory_files.contains_key("study/10/pdata/1/2ii"));
    assert!(!panel.in_memory_files.contains_key("study/10/pdata/1/3rri"));

    // 3. Hostile `.tar` header declaring > 1 GiB (> MAX_INMEMORY_ARCHIVE_INFLATE_BYTES) must be
    //    rejected immediately by `ingest_dropped_payloads` instead of using the 16 GiB disk cap!
    let huge_fake_tar = vec![0u8; 1024];
    let mut over_cap_tar = Vec::with_capacity(1536);
    {
        let mut hdr = [0u8; 512];
        let name = b"study/10/ser";
        hdr[..name.len()].copy_from_slice(name);
        hdr[100..108].copy_from_slice(b"0000644\0");
        hdr[108..116].copy_from_slice(b"0001000\0");
        hdr[116..124].copy_from_slice(b"0001000\0");
        // GNU base-256 size = 2 GiB (> 1 GiB native in-memory cap)
        let two_gib: u64 = 2 * 1024 * 1024 * 1024;
        hdr[124] = 0x80;
        hdr[128..136].copy_from_slice(&two_gib.to_be_bytes());
        hdr[136..148].copy_from_slice(b"14600000000\0");
        hdr[148..156].fill(b' ');
        hdr[156] = b'0';
        hdr[257..263].copy_from_slice(b"ustar\0");
        hdr[263..265].copy_from_slice(b"00");
        let cksum: u32 = hdr.iter().map(|&b| u32::from(b)).sum();
        hdr[148..156].copy_from_slice(format!("{cksum:06o}\0 ").as_bytes());
        over_cap_tar.extend_from_slice(&hdr);
        over_cap_tar.extend_from_slice(&huge_fake_tar);
    }
    assert!(
        ingest_dropped_payloads(&[DroppedPayload::new("over_1gib.tar", over_cap_tar)]).is_err(),
        "in-memory archive exceeding MAX_INMEMORY_ARCHIVE_INFLATE_BYTES must be rejected"
    );

    // 4. Hostile 1D UCSF (`npoints = 2^30` + 1) and 1D NMRPipe (`FDSIZE = NaN`, `Inf`, `-1`, `4e9`)
    //    must return `None` cleanly without panicking or allocating!
    let mut bad_ucsf_1d = vec![0u8; 320];
    bad_ucsf_1d[0..8].copy_from_slice(b"UCSF NMR");
    bad_ucsf_1d[10] = 1;
    bad_ucsf_1d[11] = 1;
    bad_ucsf_1d[13] = 2;
    bad_ucsf_1d[180..182].copy_from_slice(b"1H");
    bad_ucsf_1d[188..192].copy_from_slice(&((1i32 << 30) + 1).to_be_bytes());
    bad_ucsf_1d[196..200].copy_from_slice(&64i32.to_be_bytes());
    bad_ucsf_1d[200..204].copy_from_slice(&500.0f32.to_be_bytes());
    bad_ucsf_1d[204..208].copy_from_slice(&5000.0f32.to_be_bytes());
    bad_ucsf_1d[208..212].copy_from_slice(&4.7f32.to_be_bytes());
    assert!(try_load_1d_ucsf_or_pipe_bytes("hostile1d.ucsf", &bad_ucsf_1d).is_none());

    for bad_fdsize in [f32::NAN, f32::INFINITY, -1.0, 4.0e9] {
        let mut hdr = [0.0f32; 512];
        hdr[2] = 2.345;
        hdr[9] = 1.0;
        hdr[99] = bad_fdsize;
        hdr[100] = 5000.0;
        hdr[119] = 500.0;
        let mut bytes = Vec::with_capacity(2064);
        for v in hdr {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes.extend_from_slice(&[0u8; 16]);
        assert!(try_load_1d_ucsf_or_pipe_bytes("hostile1d.ft1", &bytes).is_none());
    }
}

#[test]
fn test_dropped_smi_and_fasta_route_directly_to_text_table() {
    use nmr_gui::ingest_panel::{
        ingest_dropped_payloads, load_native_path_1d_or_workspace, DroppedPayload,
        IngestDropOutcome,
    };

    for (name, body) in [
        ("aspirin.smi", "CC(=O)Oc1ccccc1C(=O)O aspirin\n"),
        ("ethanol.smiles", "CCO ethanol\n"),
        ("ubq.fasta", ">ubq\nMQIFVKTLTG\n"),
        ("peptide.fa", ">pep\nACDEFG\n"),
        ("frag.seq", "ALA 1\nGLY 2\n"),
    ] {
        let out = ingest_dropped_payloads(&[DroppedPayload::new(
            name.to_string(),
            body.as_bytes().to_vec(),
        )])
        .unwrap_or_else(|e| panic!("payload {name} should ingest cleanly: {e}"));
        assert!(
            matches!(out, IngestDropOutcome::TextTable { .. }),
            "expected TextTable for payload {name}, got workspace/other"
        );
    }

    let tmp_dir =
        std::env::temp_dir().join(format!("ferric_drop_smi_fasta_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    for (name, body) in [
        ("aspirin.smi", "CC(=O)Oc1ccccc1C(=O)O\n"),
        ("ubq.fasta", ">ubq\nMQIFVKTLTG\n"),
    ] {
        let p = tmp_dir.join(name);
        std::fs::write(&p, body).unwrap();
        let out = load_native_path_1d_or_workspace(&p)
            .unwrap_or_else(|e| panic!("native path {name} should ingest cleanly: {e}"));
        assert!(
            matches!(out, IngestDropOutcome::TextTable { .. }),
            "expected TextTable for native path {name}"
        );
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);
}
