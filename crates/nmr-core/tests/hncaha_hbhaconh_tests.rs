use nmr_core::evo_graph::{assign_evo_graph_from_peaks, EvoGraphConfig};
use nmr_core::fid::{Fid3D, FidAxisMeta, FidVendor, QuadMode, StoredDimProc};
use nmr_core::nef::{read_nef_str, write_nef_str, NefDocument};
use nmr_core::nmrstar::{read_star, Reference};
use nmr_core::peaks::{experiment_rules, is_backbone_experiment, is_i_minus_1_only, Peak};
use nmr_core::picker::{
    corroborated_re_pick_3d, pick_hsqc_2d, CorroboratedRepickConfig, PickerConfig, StripBank3D,
};
use nmr_core::priors::Priors;
use nmr_core::process::infer_3d_experiment_label;
use nmr_core::qc::{evaluate_dataset_qc, DatasetQcVerdict};
use nmr_core::simulate::{
    render_hsqc_2d, render_triple_3d, simulate, SimConfig, SpectrumRenderConfig,
};
use nmr_core::solver::{assign, pair_matrix, unary_matrix, AnnealConfig, ScoreConfig};
use nmr_core::spectrum::{
    expected_axis_shift_window, read_bruker_pdata_3d_from_bytes, read_ucsf_3d, write_ucsf_3d,
    Spectrum3D,
};
use nmr_core::spinsystems::{build_spin_systems_with_options, SpinSystemBuildOptions, Tolerances};
use std::collections::BTreeMap;
use std::path::PathBuf;

fn build_synthetic_protein_with_ha_hb() -> Reference {
    let seq_str = [
        "MET", "GLY", "ALA", "SER", "VAL", "LEU", "ILE", "ASP", "THR", "GLU", "PRO", "LYS", "PHE",
        "ARG", "GLN", "GLY", "ASN", "TYR", "TRP", "HIS",
    ];
    let sequence: Vec<String> = seq_str.iter().map(|s| (*s).to_string()).collect();
    let seq_ids: Vec<i32> = (1..=sequence.len() as i32).collect();
    let mut shifts = BTreeMap::new();
    let bb = Priors::bmrb();
    let all = Priors::all_atoms();

    for (i, aa) in sequence.iter().enumerate() {
        // Deterministic spread across residues so identical residue types (GLY, etc.) are distinct.
        let spread = ((i % 7) as f64 - 3.0) * 0.35 + ((i / 7) as f64 - 1.0) * 0.22;
        if aa != "PRO" {
            let (mh, sh) = bb.get(aa, "H").unwrap_or((8.25, 0.55));
            let (mn, sn) = bb.get(aa, "N").unwrap_or((119.5, 4.0));
            shifts.insert((i, "H".to_string()), mh + 0.35 * sh * spread);
            shifts.insert((i, "N".to_string()), mn + 0.45 * sn * spread);
        }
        for atom in ["CA", "CB", "C"] {
            if let Some((mu, sd)) = bb.get(aa, atom) {
                shifts.insert((i, atom.to_string()), mu + 0.38 * sd * spread);
            }
        }
        if aa == "GLY" {
            let (m2, s2) = all.get(aa, "HA2").unwrap();
            let (m3, s3) = all.get(aa, "HA3").unwrap();
            shifts.insert((i, "HA2".to_string()), m2 + 0.32 * s2 * spread - 0.08);
            shifts.insert((i, "HA3".to_string()), m3 + 0.32 * s3 * spread + 0.08);
        } else {
            let (ma, sa) = all.get(aa, "HA").unwrap();
            shifts.insert((i, "HA".to_string()), ma + 0.34 * sa * spread);
            if let Some((mb, sb)) = all.get(aa, "HB") {
                shifts.insert((i, "HB".to_string()), mb + 0.34 * sb * spread);
            } else {
                if let Some((mb2, sb2)) = all.get(aa, "HB2") {
                    shifts.insert((i, "HB2".to_string()), mb2 + 0.30 * sb2 * spread - 0.06);
                }
                if let Some((mb3, sb3)) = all.get(aa, "HB3") {
                    shifts.insert((i, "HB3".to_string()), mb3 + 0.30 * sb3 * spread + 0.06);
                }
            }
        }
    }

    Reference {
        sequence,
        seq_ids,
        shifts,
        ambiguity_codes: BTreeMap::new(),
    }
}

fn ha_hb_sim_exps() -> Vec<String> {
    vec![
        "HSQC".into(),
        "HNCA".into(),
        "HNCACB".into(),
        "HNCAHA".into(),
        "HBHACONH".into(),
    ]
}

#[test]
fn test_spectrum_ucsf_and_bruker_3d_hncaha_hbhaconh_indirect_1h() {
    let w_hncaha_h = expected_axis_shift_window("HNCAHA", 2, 3, "1H").unwrap();
    assert!(w_hncaha_h.min_ppm <= 0.0 && w_hncaha_h.max_ppm >= 6.5);
    let w_hbha_h = expected_axis_shift_window("HBHACONH", 2, 3, "1H").unwrap();
    assert!(w_hbha_h.min_ppm <= 0.0 && w_hbha_h.max_ppm >= 6.5);
    let w_hncaha_n = expected_axis_shift_window("HNCAHA", 1, 3, "15N").unwrap();
    assert!(w_hncaha_n.min_ppm <= 105.0 && w_hncaha_n.max_ppm >= 135.0);

    let ref_data = build_synthetic_protein_with_ha_hb();
    let (peaks, _) = simulate(
        &ref_data,
        &SimConfig {
            experiments: ha_hb_sim_exps(),
            p_missing_peak: 0.0,
            spurious_rate: 0.0,
            noise_h: 0.0,
            noise_n: 0.0,
            noise_c: 0.0,
            seed: 42,
            ..SimConfig::default()
        },
    );
    assert!(peaks.iter().any(|p| p.exp == "HNCAHA"));
    assert!(peaks.iter().any(|p| p.exp == "HBHACONH"));

    let rcfg = SpectrumRenderConfig {
        nx_h: 128,
        ny_n: 64,
        nz_c: 96,
        ..SpectrumRenderConfig::default()
    };
    let hncaha = render_triple_3d("HNCAHA", &peaks, &rcfg);
    let hbhaconh = render_triple_3d("HBHACONH", &peaks, &rcfg);
    assert_eq!(hncaha.axis_x.label, "1H");
    assert_eq!(hncaha.axis_y.label, "15N");
    assert_eq!(hncaha.axis_z.label, "1H");
    assert!(hncaha.axis_z.max_ppm() < 7.5 && hncaha.axis_z.min_ppm() < 0.0);
    assert_eq!(hbhaconh.axis_z.label, "1H");

    // UCSF roundtrip (canonical order) + permuted (1H_ind, 15N, 1H_amide) order auto-permutation
    let tmp = std::env::temp_dir().join(format!("ferric_hncaha_ucsf_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let hncaha_path = tmp.join("HNCAHA.ucsf");
    let hbhaconh_path = tmp.join("HBHACONH.ucsf");
    write_ucsf_3d(&hncaha_path, &hncaha).unwrap();
    write_ucsf_3d(&hbhaconh_path, &hbhaconh).unwrap();

    let rt_hncaha = read_ucsf_3d(&hncaha_path, "HNCAHA").unwrap();
    assert_eq!(rt_hncaha.axis_x.label, "1H");
    assert_eq!(rt_hncaha.axis_y.label, "15N");
    assert_eq!(rt_hncaha.axis_z.label, "1H");
    assert!(
        rt_hncaha.axis_x.max_ppm() > 9.5 && rt_hncaha.axis_z.max_ppm() < 7.5,
        "UCSF reader must place amide 1H on X and aliphatic 1H on Z: X={:?} Z={:?}",
        (rt_hncaha.axis_x.min_ppm(), rt_hncaha.axis_x.max_ppm()),
        (rt_hncaha.axis_z.min_ppm(), rt_hncaha.axis_z.max_ppm())
    );

    // Swap X (amide 1H) and Z (aliphatic 1H) in an input Spectrum3D before UCSF write/read:
    let mut swapped_data = vec![0.0f32; hncaha.data.len()];
    let (nx, ny, nz) = (hncaha.nx(), hncaha.ny(), hncaha.nz());
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                swapped_data[(ix * ny + iy) * nz + iz] = hncaha.get(ix, iy, iz);
            }
        }
    }
    let swapped = Spectrum3D {
        name: "swapped".into(),
        exp: "HNCAHA".into(),
        axis_x: hncaha.axis_z.clone(),
        axis_y: hncaha.axis_y.clone(),
        axis_z: hncaha.axis_x.clone(),
        data: swapped_data,
    };
    let swapped_path = tmp.join("swapped_hncaha.ucsf");
    write_ucsf_3d(&swapped_path, &swapped).unwrap();
    let unswapped = read_ucsf_3d(&swapped_path, "HNCAHA").unwrap();
    assert!(
        unswapped.axis_x.max_ppm() > 9.5
            && unswapped.axis_y.label == "15N"
            && unswapped.axis_z.max_ppm() < 7.5,
        "UCSF permutation should restore amide X / 15N Y / aliphatic Z: X={:?}, Y={}, Z={:?}",
        (unswapped.axis_x.min_ppm(), unswapped.axis_x.max_ppm()),
        unswapped.axis_y.label,
        (unswapped.axis_z.min_ppm(), unswapped.axis_z.max_ppm()),
    );
    let _ = std::fs::remove_dir_all(&tmp);

    // Bruker pdata 3rrr with explicit AXNUC and transposed indirect axes (proc2s = 1H aliphatic, proc3s = 15N):
    // X=4 (amide 1H), Y=4 (1H_ind), Z=4 (15N) -> read_bruker_pdata_3d_from_bytes transposes Y/Z
    let procs = "##$SI= 4\n##$XDIM= 4\n##$SW_p= 3200.0\n##$SF= 800.0\n##$OFFSET= 10.5\n##$AXNUC= <1H>\n##$BYTORDP= 0\n##$DTYPP= 0\n##$NC_proc= 0\n";
    let proc2s = "##$SI= 4\n##$XDIM= 4\n##$SW_p= 5760.0\n##$SF= 800.0\n##$OFFSET= 6.8\n##$AXNUC= <1H>\n##$BYTORDP= 0\n##$DTYPP= 0\n##$NC_proc= 0\n";
    let proc3s = "##$SI= 4\n##$XDIM= 4\n##$SW_p= 2400.0\n##$SF= 80.0\n##$OFFSET= 132.0\n##$AXNUC= <15N>\n##$BYTORDP= 0\n##$DTYPP= 0\n##$NC_proc= 0\n";
    let mut raw_i32 = vec![0i32; 4 * 4 * 4];
    raw_i32[(2 * 4 + 1) * 4 + 3] = 50_000; // before transpose: ix=3 (amide), iy=1 (1H_ind), iz=2 (15N)
    let raw_bytes: Vec<u8> = raw_i32.into_iter().flat_map(|v| v.to_le_bytes()).collect();
    let bruker_3d = read_bruker_pdata_3d_from_bytes(
        "hncaha_bruker",
        "HNCAHA",
        procs,
        proc2s,
        proc3s,
        &raw_bytes,
    )
    .unwrap();
    assert_eq!(bruker_3d.axis_x.label, "1H");
    assert_eq!(bruker_3d.axis_y.label, "15N");
    assert_eq!(bruker_3d.axis_z.label, "1H");
    // After Y/Z transpose: iy=2 (15N), iz=1 (1H_ind) must hold the peak!
    assert!((bruker_3d.get(3, 2, 1) - 50_000.0).abs() < 1e-3);

    // Without AXNUC tags, fallback for HNCAHA/HBHACONH must default Z to "1H" (never "13C")
    let procs_no_nuc = "##$SI= 4\n##$XDIM= 4\n##$SW_p= 3200.0\n##$SF= 800.0\n##$OFFSET= 10.5\n##$BYTORDP= 0\n##$NC_proc= 0\n";
    let proc2s_no_nuc = "##$SI= 4\n##$XDIM= 4\n##$SW_p= 2400.0\n##$SF= 80.0\n##$OFFSET= 132.0\n##$BYTORDP= 0\n##$NC_proc= 0\n";
    let proc3s_no_nuc = "##$SI= 4\n##$XDIM= 4\n##$SW_p= 5760.0\n##$SF= 800.0\n##$OFFSET= 6.8\n##$BYTORDP= 0\n##$NC_proc= 0\n";
    let bruker_no_nuc = read_bruker_pdata_3d_from_bytes(
        "hbha_no_axnuc",
        "HBHACONH",
        procs_no_nuc,
        proc2s_no_nuc,
        proc3s_no_nuc,
        &raw_bytes,
    )
    .unwrap();
    assert_eq!(bruker_no_nuc.axis_y.label, "15N");
    assert_eq!(bruker_no_nuc.axis_z.label, "1H");

    // 3D FID label inference with 1H / (15N, 1H) axes
    let make_ax = |label: &str, n: usize, sw_hz: f64, obs_mhz: f64, car_ppm: f64| FidAxisMeta {
        label: label.to_string(),
        td_raw: n * 2,
        complex_points: n,
        sw_hz,
        obs_mhz,
        carrier_mhz: obs_mhz * (1.0 + car_ppm * 1e-6),
        first_ppm: car_ppm + 0.5 * (sw_hz / obs_mhz),
        quad_mode: QuadMode::StatesTppi,
        states_recombined: true,
        group_delay: 0.0,
        conjugate_for_fft: false,
        stored_proc: StoredDimProc::default(),
    };
    let mut dummy_fid = Fid3D {
        name: "hncaha_fid".into(),
        vendor: FidVendor::Bruker,
        pulse_program: "hncahagp3d".into(),
        axis_x: make_ax("1H", 8, 9600.0, 800.0, 4.7),
        axis_y: make_ax("15N", 4, 2400.0, 80.0, 118.0),
        axis_z: make_ax("1H", 4, 5600.0, 800.0, 3.5),
        data: Vec::new(),
        nus_mask: None,
        truncated_traces: None,
    };
    assert_eq!(infer_3d_experiment_label(&dummy_fid), "HN(CA)HA");
    dummy_fid.pulse_program = "hbhaconhgp3d".into();
    assert_eq!(infer_3d_experiment_label(&dummy_fid), "HBHA(CO)NH");
}

#[test]
fn test_picker_two_pass_and_corroborated_repick_hncaha_hbhaconh() {
    let ref_data = build_synthetic_protein_with_ha_hb();
    let (mut sim_peaks, _) = simulate(
        &ref_data,
        &SimConfig {
            experiments: vec!["HSQC".into(), "HNCAHA".into(), "HBHACONH".into()],
            p_missing_peak: 0.0,
            spurious_rate: 0.0,
            noise_h: 0.0,
            noise_n: 0.0,
            noise_c: 0.0,
            sidechain_nh2: false,
            seed: 9,
            ..SimConfig::default()
        },
    );
    sim_peaks.retain(|p| matches!(p.exp.as_str(), "HSQC" | "HNCAHA" | "HBHACONH"));
    let target_h = *ref_data.shifts.get(&(2, "H".to_string())).unwrap(); // ALA3 amide
    let target_n = *ref_data.shifts.get(&(2, "N".to_string())).unwrap();
    let gly_ha2 = *ref_data.shifts.get(&(1, "HA2".to_string())).unwrap();
    let mut attenuated_target = false;
    for p in &mut sim_peaks {
        if p.exp == "HNCAHA"
            && (p.h - target_h).abs() < 0.02
            && (p.n - target_n).abs() < 0.1
            && p.c.is_some_and(|c| (c - gly_ha2).abs() < 0.02)
        {
            p.height = Some(19.0);
            attenuated_target = true;
        }
    }
    assert!(attenuated_target);

    let rcfg = SpectrumRenderConfig {
        nx_h: 256,
        ny_n: 128,
        nz_c: 128,
        noise_level: 3.8,
        seed: 19,
        ..SpectrumRenderConfig::default()
    };
    let hsqc_2d = render_hsqc_2d(&sim_peaks, &rcfg);
    let hncaha_3d = render_triple_3d("HNCAHA", &sim_peaks, &rcfg);
    let hbhaconh_3d = render_triple_3d("HBHACONH", &sim_peaks, &rcfg);

    let pcfg = PickerConfig::default();
    let hsqc_pks = pick_hsqc_2d(&hsqc_2d, &pcfg);
    let mut bank = StripBank3D::new();
    let p1_hncaha = bank.pick_and_record_3d(&hncaha_3d, &hsqc_pks, &pcfg);
    let p1_hbha = bank.pick_and_record_3d(&hbhaconh_3d, &hsqc_pks, &pcfg);

    assert!(
        p1_hncaha
            .iter()
            .filter_map(|p| p.c.or(p.h2))
            .all(|v| (-0.5..=6.8).contains(&v)),
        "HNCAHA picked indirect shifts should stay in proton aliphatic range"
    );
    assert!(p1_hncaha.len() >= 15 && p1_hbha.len() >= 25);

    let mut pass1_all = Vec::new();
    pass1_all.extend(hsqc_pks.clone());
    pass1_all.extend(p1_hncaha.clone());
    pass1_all.extend(p1_hbha.clone());
    let rescued = corroborated_re_pick_3d(
        &bank,
        &hsqc_pks,
        &pass1_all,
        &pcfg,
        &CorroboratedRepickConfig::default(),
    );
    let all_hncaha: Vec<&Peak> = p1_hncaha
        .iter()
        .chain(rescued.iter().filter(|p| p.exp == "HNCAHA"))
        .collect();
    assert!(
        all_hncaha.iter().any(|p| {
            (p.h - target_h).abs() < 0.05
                && (p.n - target_n).abs() < 0.4
                && p.c.or(p.h2).is_some_and(|v| (v - gly_ha2).abs() < 0.06)
        }),
        "HNCAHA peak should be present after Pass-1 + Pass-2 HBHACONH corroboration"
    );
}

#[test]
fn test_nef_roundtrip_hncaha_and_hbhaconh() {
    let ref_data = build_synthetic_protein_with_ha_hb();
    let (mut peaks, _) = simulate(
        &ref_data,
        &SimConfig {
            experiments: vec!["HSQC".into(), "HNCAHA".into(), "HBHACONH".into()],
            p_missing_peak: 0.0,
            spurious_rate: 0.0,
            noise_h: 0.0,
            noise_n: 0.0,
            noise_c: 0.0,
            seed: 3,
            ..SimConfig::default()
        },
    );
    peaks.retain(|p| matches!(p.exp.as_str(), "HSQC" | "HNCAHA" | "HBHACONH"));

    let doc = NefDocument::from_reference_and_peaks("test_hncaha_hbha", &ref_data, None, &peaks);
    assert!(doc.peak_lists.iter().any(|pl| {
        pl.experiment_classification.as_deref() == Some("H_N_CA_HA")
            && pl.experiment_type.as_deref() == Some("HN(CA)HA")
    }));
    assert!(doc.peak_lists.iter().any(|pl| {
        pl.experiment_classification.as_deref() == Some("H_N_CO_CA_HA_HB")
            && pl.experiment_type.as_deref() == Some("HBHA(CO)NH")
    }));

    let nef_text = write_nef_str(&doc);
    let parsed = read_nef_str(&nef_text).unwrap();
    let rt_peaks = parsed.to_peaks();
    let n_hncaha = rt_peaks.iter().filter(|p| p.exp == "HNCAHA").count();
    let n_hbha = rt_peaks.iter().filter(|p| p.exp == "HBHACONH").count();
    assert_eq!(n_hncaha, peaks.iter().filter(|p| p.exp == "HNCAHA").count());
    assert_eq!(n_hbha, peaks.iter().filter(|p| p.exp == "HBHACONH").count());
    let first_orig = peaks.iter().find(|p| p.exp == "HNCAHA").unwrap();
    let first_rt = rt_peaks.iter().find(|p| p.exp == "HNCAHA").unwrap();
    assert!((first_orig.h - first_rt.h).abs() < 1e-3);
    assert!((first_orig.n - first_rt.n).abs() < 1e-3);
    assert!((first_orig.c.unwrap() - first_rt.c.unwrap()).abs() < 1e-3);
}

#[test]
fn test_e2e_hsqc_hncaha_hbhaconh_alone_and_with_carbon_standard_and_evo_graph() {
    assert!(is_backbone_experiment("HNCAHA"));
    assert!(is_backbone_experiment("HBHACONH"));
    assert!(is_i_minus_1_only("HBHACONH"));
    assert!(!is_i_minus_1_only("HNCAHA"));
    assert_eq!(
        experiment_rules("HNCAHA"),
        Some([("HA", 0, 1), ("HA", -1, 1)].as_slice())
    );

    let ref_data = build_synthetic_protein_with_ha_hb();
    let (all_peaks, truth) = simulate(
        &ref_data,
        &SimConfig {
            experiments: ha_hb_sim_exps(),
            p_missing_peak: 0.0,
            spurious_rate: 0.0,
            noise_h: 0.008,
            noise_n: 0.05,
            noise_c: 0.05,
            seed: 17,
            ..SimConfig::default()
        },
    );
    let priors = Priors::bmrb();
    let tol = Tolerances::default();
    let scfg = ScoreConfig::default();

    // A. Pure HA/HB backbone: HSQC + HNCAHA + HBHACONH (NO carbon triple-resonance experiments)
    let ha_hb_only: Vec<Peak> = all_peaks
        .iter()
        .filter(|p| matches!(p.exp.as_str(), "HSQC" | "HNCAHA" | "HBHACONH"))
        .cloned()
        .collect();
    let rep_only = build_spin_systems_with_options(
        &ha_hb_only,
        &tol,
        4,
        false,
        SpinSystemBuildOptions::default(),
    )
    .unwrap();
    assert!(rep_only.systems.len() >= 19); // 20 residues minus PRO11 (+ optional sidechain NH2 roots)
    let n_ha0 = rep_only
        .systems
        .iter()
        .filter(|s| s.cands.contains_key(&("HA".to_string(), 0)))
        .count();
    let n_ham1 = rep_only
        .systems
        .iter()
        .filter(|s| s.cands.contains_key(&("HA".to_string(), -1)))
        .count();
    let n_hbm1 = rep_only
        .systems
        .iter()
        .filter(|s| s.cands.contains_key(&("HB".to_string(), -1)))
        .count();
    assert!(n_ha0 >= 15 && n_ham1 >= 15 && n_hbm1 >= 12);

    // Match root truth by (H, N) since simulate builds truth in HSQC root order
    let find_true_res = |s_h: f64, s_n: f64| -> Option<usize> {
        truth
            .iter()
            .filter_map(|&r| (r >= 0).then_some(r as usize))
            .min_by(|&a, &b| {
                let da = ((ref_data
                    .shifts
                    .get(&(a, "H".into()))
                    .copied()
                    .unwrap_or(0.0)
                    - s_h)
                    / 0.03)
                    .hypot(
                        (ref_data
                            .shifts
                            .get(&(a, "N".into()))
                            .copied()
                            .unwrap_or(0.0)
                            - s_n)
                            / 0.25,
                    );
                let db = ((ref_data
                    .shifts
                    .get(&(b, "H".into()))
                    .copied()
                    .unwrap_or(0.0)
                    - s_h)
                    / 0.03)
                    .hypot(
                        (ref_data
                            .shifts
                            .get(&(b, "N".into()))
                            .copied()
                            .unwrap_or(0.0)
                            - s_n)
                            / 0.25,
                    );
                da.total_cmp(&db)
            })
    };

    let res_std_only = assign(
        &rep_only.systems,
        &ref_data.sequence,
        &priors,
        &scfg,
        &AnnealConfig {
            runs: 16,
            steps_per_system: 1500,
            seed: 42,
            ..AnnealConfig::default()
        },
    );
    let mut std_ok = 0usize;
    let mut std_tot = 0usize;
    for (idx, s) in rep_only.systems.iter().enumerate() {
        if res_std_only.position[idx] >= 0 {
            std_tot += 1;
            if Some(res_std_only.position[idx] as usize) == find_true_res(s.h, s.n) {
                std_ok += 1;
            }
        }
    }
    let std_acc = std_ok as f64 / std_tot.max(1) as f64;
    assert!(
        std_acc >= 0.75,
        "standard solver accuracy on HSQC+HNCAHA+HBHACONH too low: {std_ok}/{std_tot} ({:.1}%)",
        std_acc * 100.0
    );

    let qc_only = evaluate_dataset_qc(
        Some(&ha_hb_only),
        &rep_only.systems,
        &ref_data.sequence,
        &priors,
        &scfg,
        &res_std_only,
        None,
    );
    assert!(
        qc_only.aliphatic_support_frac > 0.75 && qc_only.verdict != DatasetQcVerdict::Abstain,
        "QC should recognize HA/HB support and not falsely abstain: {:?}",
        (
            qc_only.verdict,
            qc_only.aliphatic_support_frac,
            &qc_only.reasons
        )
    );

    let evo_cfg = EvoGraphConfig::default();
    let (evo_sys_only, res_evo_only, _evo_rep_only) =
        assign_evo_graph_from_peaks(&ha_hb_only, &ref_data.sequence, &priors, &evo_cfg);
    let mut evo_ok = 0usize;
    let mut evo_tot = 0usize;
    for (idx, s) in evo_sys_only.iter().enumerate() {
        if res_evo_only.position[idx] >= 0 {
            evo_tot += 1;
            if Some(res_evo_only.position[idx] as usize) == find_true_res(s.h, s.n) {
                evo_ok += 1;
            }
        }
    }
    let evo_acc = evo_ok as f64 / evo_tot.max(1) as f64;
    assert!(
        evo_acc >= 0.75,
        "evo-graph accuracy on HSQC+HNCAHA+HBHACONH too low: {evo_ok}/{evo_tot} ({:.1}%)",
        evo_acc * 100.0
    );

    // B. Combined carbon + proton backbone: HSQC + HNCA + HNCACB + HNCAHA + HBHACONH
    let combined_peaks: Vec<Peak> = all_peaks
        .iter()
        .filter(|p| {
            matches!(
                p.exp.as_str(),
                "HSQC" | "HNCA" | "HNCACB" | "HNCAHA" | "HBHACONH"
            )
        })
        .cloned()
        .collect();
    let (evo_sys_comb, res_evo_comb, _) =
        assign_evo_graph_from_peaks(&combined_peaks, &ref_data.sequence, &priors, &evo_cfg);
    assert!(evo_sys_comb.iter().any(|s| {
        s.cands.contains_key(&("CA".to_string(), 0))
            && s.cands.contains_key(&("HA".to_string(), 0))
            && s.cands.contains_key(&("HB".to_string(), -1))
    }));
    let mut comb_ok = 0usize;
    let mut comb_tot = 0usize;
    for (idx, s) in evo_sys_comb.iter().enumerate() {
        if res_evo_comb.position[idx] >= 0 {
            comb_tot += 1;
            if Some(res_evo_comb.position[idx] as usize) == find_true_res(s.h, s.n) {
                comb_ok += 1;
            }
        }
    }
    assert!(
        (comb_ok as f64 / comb_tot.max(1) as f64) >= 0.90,
        "combined carbon+HA/HB accuracy expected >=90%, got {comb_ok}/{comb_tot}"
    );
}

#[test]
fn test_seven_carbon_experiments_unchanged_without_ha_hb() {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let ubq_path = manifest.join("../../data/fixtures/synthetic_ubiquitin.str");
    let ubq = read_star(&ubq_path, None).unwrap();
    let (peaks, truth) = simulate(
        &ubq,
        &SimConfig {
            p_missing_peak: 0.0,
            spurious_rate: 0.0,
            seed: 1,
            ..SimConfig::default()
        },
    );
    // Synthetic ubiquitin star has no HA/HB shifts, so simulate produces the standard 7 carbon experiments only.
    assert!(!peaks
        .iter()
        .any(|p| p.exp == "HNCAHA" || p.exp == "HBHACONH"));

    let rep = build_spin_systems_with_options(
        &peaks,
        &Tolerances::default(),
        4,
        false,
        SpinSystemBuildOptions::default(),
    )
    .unwrap();
    for s in &rep.systems {
        assert!(
            !s.cands.keys().any(|(a, _)| a == "HA" || a == "HB"),
            "no HA/HB candidates may be created without HNCAHA/HBHACONH peaks"
        );
    }

    let priors = Priors::bmrb();
    let cfg = ScoreConfig::default();
    let u1 = unary_matrix(&rep.systems, &ubq.sequence, &priors, &cfg);
    let u2 = unary_matrix(&rep.systems, &ubq.sequence, &priors, &cfg);
    let p1 = pair_matrix(&rep.systems, &cfg);
    let p2 = pair_matrix(&rep.systems, &cfg);
    assert_eq!(u1.data.len(), u2.data.len());
    for (a, b) in u1.data.iter().zip(u2.data.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    for (a, b) in p1.data.iter().zip(p2.data.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    let res = assign(
        &rep.systems,
        &ubq.sequence,
        &priors,
        &cfg,
        &AnnealConfig {
            runs: 12,
            steps_per_system: 1500,
            seed: 5,
            ..AnnealConfig::default()
        },
    );
    let mut correct = 0usize;
    let mut assigned = 0usize;
    for (i, &pos) in res.position.iter().enumerate() {
        if pos >= 0 {
            assigned += 1;
            if truth.get(i).copied() == Some(pos) {
                correct += 1;
            }
        }
    }
    assert!(
        assigned >= 60 && (correct as f64 / assigned as f64) >= 0.95,
        "standard 7-experiment ubiquitin regression check failed: {correct}/{assigned}"
    );
}

#[test]
fn hbhaconh_close_ha_collision_preserves_ha_i_and_ha_im1() {
    use nmr_core::spinsystems::build_spin_systems;

    let peaks = vec![
        Peak::hsqc(8.20, 120.0),
        // HN(CA)HA contains both HA(i-1) = 4.32 and HA(i) = 4.35 (separated by 0.03 ppm < match_ha=0.05)
        Peak::triple("HNCAHA", 8.20, 120.0, 4.32, 1),
        Peak::triple("HNCAHA", 8.20, 120.0, 4.35, 1),
        // HBHA(CO)NH contains HA(i-1) = 4.32 and HB(i-1) = 1.95
        Peak::triple("HBHACONH", 8.20, 120.0, 4.32, 1),
        Peak::triple("HBHACONH", 8.20, 120.0, 1.95, 1),
    ];
    let tol = Tolerances::default();
    let systems = build_spin_systems(&peaks, &tol, 4, false).expect("build spin systems");
    assert_eq!(systems.len(), 1);
    let ss = &systems[0];
    let ha_i = ss
        .cands
        .get(&("HA".to_string(), 0))
        .expect("HA(i) must be preserved alongside HA(i-1)");
    let ha_im1 = ss
        .cands
        .get(&("HA".to_string(), -1))
        .expect("HA(i-1) must be present");
    assert!(
        ha_im1.iter().any(|&(v, _)| (v - 4.32).abs() < 0.01),
        "expected HA(i-1) ~ 4.32, got {ha_im1:?}"
    );
    assert!(
        ha_i.iter().any(|&(v, _)| (v - 4.35).abs() < 0.01),
        "expected HA(i) ~ 4.35 preserved on close collision, got {ha_i:?}"
    );
}

#[test]
fn build_spin_systems_normalizes_15n_hsqc_and_trosy_roots() {
    use nmr_core::spinsystems::build_spin_systems;

    let make = |root_exp: &str| {
        let mut out = Vec::new();
        for (h, n, ca, ca_m1) in [
            (8.15, 118.4, 54.2, 52.1),
            (8.45, 121.2, 56.0, 54.2),
            (7.92, 115.6, 61.3, 56.0),
        ] {
            let mut root = Peak::hsqc(h, n);
            root.exp = root_exp.to_string();
            out.push(root);
            out.push(Peak::triple("HNCA", h, n, ca, 1));
            out.push(Peak::triple("HNCOCA", h, n, ca_m1, 1));
        }
        out
    };
    let tol = Tolerances::default();
    let base = build_spin_systems(&make("HSQC"), &tol, 3, false).expect("HSQC base");
    assert_eq!(base.len(), 3);

    // Standalone aliases all normalize identically to 3 spin systems.
    for alias in ["15N-HSQC", "TROSY", "[15N,1H]-HSQC", "1H,15N-HSQC"] {
        let got = build_spin_systems(&make(alias), &tol, 3, false).expect(alias);
        assert_eq!(got.len(), 3, "alias {alias} must yield 3 spin systems");
        assert_eq!(got[0].cands, base[0].cands, "alias {alias} cands mismatch");
    }

    // B4: When plain HSQC is already present, identical 15N-HSQC or shifted TROSY must NOT double roots.
    let mut with_dup = make("HSQC");
    for (h, n) in [(8.15, 118.4), (8.45, 121.2), (7.92, 115.6)] {
        let mut r = Peak::hsqc(h, n);
        r.exp = "15N-HSQC".to_string();
        with_dup.push(r);
    }
    let got_dup = build_spin_systems(&with_dup, &tol, 3, false).expect("HSQC + 15N-HSQC");
    assert_eq!(got_dup.len(), 3, "HSQC + identical 15N-HSQC must yield 3");

    let mut with_trosy = make("HSQC");
    for (h, n) in [(8.15, 118.4), (8.45, 121.2), (7.92, 115.6)] {
        let mut r = Peak::hsqc(h + 0.056, n + 0.56);
        r.exp = "TROSY".to_string();
        with_trosy.push(r);
    }
    let got_trosy = build_spin_systems(&with_trosy, &tol, 3, false).expect("HSQC + shifted TROSY");
    assert_eq!(got_trosy.len(), 3, "HSQC + shifted TROSY must yield 3");

    // S1: Intra-family duplicates must also select one canonical raw label (yield 3, never 6).
    for (primary, secondary, h_off, n_off) in [
        ("15N-HSQC", "[15N,1H]-HSQC", 0.0, 0.0),
        ("TROSY", "15N-TROSY", 0.0, 0.0),
        ("HSQC-TROSY", "TROSY", 0.056, 0.56),
        ("hsqc", "HSQC", 0.0, 0.0),
    ] {
        let mut peaks = make(primary);
        for (h, n) in [(8.15, 118.4), (8.45, 121.2), (7.92, 115.6)] {
            let mut r = Peak::hsqc(h + h_off, n + n_off);
            r.exp = secondary.to_string();
            peaks.push(r);
        }
        let got = build_spin_systems(&peaks, &tol, 3, false).expect(primary);
        assert_eq!(
            got.len(),
            3,
            "intra-family pair {primary} + {secondary} must yield 3, got {}",
            got.len()
        );
    }
}

#[test]
fn s2_double_picked_ha_im1_does_not_steal_separated_ha_i() {
    use nmr_core::spinsystems::build_spin_systems;

    // HN(CA)HA has double-picked HA(i-1) at 4.320 & 4.325 plus separated HA(i) at 4.70,
    // with HBHA(CO)NH at 4.32. HA(i) MUST remain 4.70 (must not promote 4.325 as HA(i)).
    let peaks = vec![
        Peak::hsqc(8.20, 120.0),
        Peak::triple("HNCAHA", 8.20, 120.0, 4.320, 1),
        Peak::triple("HNCAHA", 8.20, 120.0, 4.325, 1),
        Peak::triple("HNCAHA", 8.20, 120.0, 4.700, 1),
        Peak::triple("HBHACONH", 8.20, 120.0, 4.320, 1),
    ];
    let systems = build_spin_systems(&peaks, &Tolerances::default(), 4, false).expect("build");
    let ha_i = systems[0]
        .cands
        .get(&("HA".to_string(), 0))
        .expect("HA(i) must be present");
    assert!(
        ha_i.iter().any(|&(v, _)| (v - 4.700).abs() < 0.01),
        "expected HA(i) ~ 4.700, got {ha_i:?}"
    );
    assert!(
        !ha_i.iter().any(|&(v, _)| (v - 4.325).abs() < 0.01),
        "double-picked HA(i-1) 4.325 must NOT be promoted to HA(i): {ha_i:?}"
    );
}
