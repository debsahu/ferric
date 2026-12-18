//! Integration tests for `nmr_core::dossier_export` and `fig_pdf::render_assignment_dossier_pdf` (`T30.7`).

use nmr_core::dossier_export::{
    audit_1d_residuals, detect_residual_windows_partitioned, detect_unassigned_residual_windows,
    escape_html, estimate_robust_noise_sigma_1d, render_assignment_dossier_html,
    render_assignment_dossier_pdf as dossier_pdf_wrapper, AssignmentDossierInput,
    DossierReferencingRecord, DossierSpectrum1D, QmMultipletFitResult, UnassignedResidualWindow,
    DOSSIER_SCHEMA_VERSION,
};
use nmr_core::evidence_graph::{
    AlternativePairing, AssignmentAlternativeCandidate, AssignmentAlternativeSet, AssignmentLink,
    AssignmentMode, EvidenceGraph, EvidenceNucleus, ExperimentKind, MolecularTarget,
    MultipletFitSummary, ReferencingAudit, ResonanceEntity, SpectralAnchor, SpectralObservation,
};
use nmr_core::fig_pdf::{
    render_assignment_dossier_pdf, render_assignment_dossier_pdf_with_options,
    AssignmentDossierPdfOptions,
};
use nmr_core::nmr1d::{Experiment1DKind, Spectrum1D};
use nmr_core::octet_mol::{clean_2d, parse_smiles};
use nmr_core::octet_render::PageSetup;
use nmr_core::qm_multiplet::{
    evaluate_qm_spectrum, fit_qm_multiplet, simulate_qm_transitions, CouplingSignStatus,
    MultipletFitModel, QmCoupling, QmFitConfig, QmFitResult, QmLineshapeConfig, QmParamStdErrors,
    QmSpin, QmSpinSystem,
};
use nmr_core::spectrum::AxisPpm;

fn verify_pdf_14_bytes(pdf: &[u8]) -> usize {
    assert!(pdf.starts_with(b"%PDF-1.4\n"), "missing %PDF-1.4 header");
    let text = String::from_utf8_lossy(pdf);
    assert!(text.ends_with("%%EOF\n"), "missing trailing %%EOF");

    let startxref_pos = text.rfind("startxref\n").expect("startxref marker");
    let after = &text[startxref_pos + "startxref\n".len()..];
    let xref_off: usize = after
        .lines()
        .next()
        .expect("xref offset line")
        .trim()
        .parse()
        .expect("numeric xref offset");
    assert!(
        pdf[xref_off..].starts_with(b"xref\n"),
        "startxref offset {xref_off} does not point to xref"
    );

    let xref_section =
        std::str::from_utf8(&pdf[xref_off..]).expect("PDF xref tail must be valid ASCII");
    let mut lines = xref_section.lines();
    assert_eq!(lines.next(), Some("xref"));
    let header = lines.next().expect("xref count line");
    let parts: Vec<&str> = header.split_whitespace().collect();
    assert_eq!(parts[0], "0");
    let total_objs: usize = parts[1].parse().expect("total object count");
    assert!(total_objs >= 9 && (total_objs - 7).is_multiple_of(2));
    let n_pages = (total_objs - 7) / 2;

    let count_tag = format!("/Count {n_pages} >>");
    assert!(
        text.contains(&count_tag),
        "expected `{count_tag}` in PDF Pages dict"
    );

    assert_eq!(lines.next(), Some("0000000000 65535 f "));
    for obj_id in 1..total_objs {
        let entry = lines.next().expect("xref object entry");
        assert_eq!(entry.len(), 19, "xref entry + LF must be 20 bytes");
        let off: usize = entry
            .split_whitespace()
            .next()
            .expect("offset field")
            .parse()
            .expect("numeric object offset");
        let expected_prefix = format!("{obj_id} 0 obj\n");
        assert!(
            pdf[off..].starts_with(expected_prefix.as_bytes()),
            "object {obj_id} offset {off} invalid"
        );
    }
    assert_eq!(lines.next(), Some("trailer"));
    n_pages
}

fn build_rich_abx_dossier_fixture() -> AssignmentDossierInput {
    // Chiral / diastereotopic small molecule: 3-chloro-2-methylpropanoic acid
    let mut mol = parse_smiles("CC(CCl)C(=O)O").expect("valid SMILES");
    clean_2d(&mut mol);

    // Build a strongly coupled ABC QM spin system with negative geminal 2J(Ha, Hb) = -12.40 Hz
    let field_mhz = 400.0;
    let true_sys = QmSpinSystem {
        spins: vec![
            QmSpin::new("H3a", 3.685),
            QmSpin::new("H3b", 3.620),
            QmSpin::new("H2", 3.545),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, -12.40), // negative geminal 2J
            QmCoupling::new(0, 2, 5.80),
            QmCoupling::new(1, 2, 9.60),
        ],
        field_mhz,
    };
    let true_ls = QmLineshapeConfig {
        fwhm_hz: 1.4,
        gaussian_fraction: 0.15,
        scale: 120.0,
        baseline_offset: 0.0,
        baseline_slope: 0.0,
    };
    let true_tr = simulate_qm_transitions(&true_sys, 1e-6).expect("simulate transitions");

    let n_local = 360usize;
    let local_ppm: Vec<f64> = (0..n_local)
        .map(|i| 3.84 - (i as f64 / (n_local - 1) as f64) * 0.44)
        .collect();
    let local_obs = evaluate_qm_spectrum(&local_ppm, &true_tr, field_mhz, &true_ls);

    // Wrong-sign initial guess (+11.5 Hz instead of -12.4 Hz) to verify signed-J recovery
    let init_sys = QmSpinSystem {
        spins: vec![
            QmSpin::new("H3a", 3.690),
            QmSpin::new("H3b", 3.615),
            QmSpin::new("H2", 3.550),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, 11.50),
            QmCoupling::new(0, 2, 6.40),
            QmCoupling::new(1, 2, 9.00),
        ],
        field_mhz,
    };
    let fit_cfg = QmFitConfig {
        try_sign_flips: true,
        ..QmFitConfig::default()
    };
    let qm_fit = fit_qm_multiplet(&local_ppm, &local_obs, &init_sys, &true_ls, &fit_cfg)
        .expect("fit_qm_multiplet succeeds");
    assert!(
        qm_fit.fitted_system.couplings[0].j_hz < -11.5,
        "expected negative geminal 2J recovery, got {}",
        qm_fit.fitted_system.couplings[0].j_hz
    );

    // Full 1D spectrum (0.5..5.0 ppm) embedding the ABX multiplet plus an unmodeled impurity at 2.10 ppm
    let n_full = 900usize;
    let full_ppm: Vec<f64> = (0..n_full)
        .map(|i| 5.0 - (i as f64 / (n_full - 1) as f64) * 4.5)
        .collect();
    let full_fitted_abx =
        evaluate_qm_spectrum(&full_ppm, &qm_fit.transitions, field_mhz, &qm_fit.lineshape);
    let mut full_obs = full_fitted_abx.clone();
    let mut full_res = vec![0.0_f64; n_full];
    for i in 0..n_full {
        // Add methyl doublet at ~1.28 ppm (modeled) + unmodeled acetone/impurity singlet at 2.10 ppm
        let d_me = ((full_ppm[i] - 1.28) * field_mhz) / 0.9;
        let me_sig = 95.0 / (1.0 + d_me * d_me);
        let d_imp = ((full_ppm[i] - 2.10) * field_mhz) / 0.8;
        let imp_sig = 48.0 / (1.0 + d_imp * d_imp);
        full_obs[i] += me_sig + imp_sig;
        full_res[i] = full_fitted_abx[i] + me_sig - full_obs[i]; // = -imp_sig
    }
    let full_fitted: Vec<f64> = full_obs
        .iter()
        .zip(full_res.iter())
        .map(|(o, r)| o + r)
        .collect();

    let mut ev = EvidenceGraph::new(
        Some("3-chloro-2-methylpropanoic acid".to_string()),
        Some("CC(CCl)C(=O)O".to_string()),
    );
    // Targets
    ev.add_target(MolecularTarget {
        id: "tgt_me".to_string(),
        label: "Me-4 (CH3)".to_string(),
        atom_indices: vec![0],
        sdf_atom_numbers: vec![1],
        component_label: None,
    })
    .unwrap();
    ev.add_target(MolecularTarget {
        id: "tgt_h2".to_string(),
        label: "C2-H".to_string(),
        atom_indices: vec![1],
        sdf_atom_numbers: vec![2],
        component_label: None,
    })
    .unwrap();
    ev.add_target(MolecularTarget {
        id: "tgt_c3_pro_r".to_string(),
        label: "C3-H(pro-R)".to_string(),
        atom_indices: vec![2],
        sdf_atom_numbers: vec![3],
        component_label: None,
    })
    .unwrap();
    ev.add_target(MolecularTarget {
        id: "tgt_c3_pro_s".to_string(),
        label: "C3-H(pro-S)".to_string(),
        atom_indices: vec![3],
        sdf_atom_numbers: vec![4],
        component_label: None,
    })
    .unwrap();
    ev.add_target(MolecularTarget {
        id: "tgt_carbonyl".to_string(),
        label: "C1=O".to_string(),
        atom_indices: vec![4, 5],
        sdf_atom_numbers: vec![5, 6],
        component_label: None,
    })
    .unwrap();

    // Observations (1D + HSQC + HMBC + COSY + unassigned solvent)
    ev.add_observation(SpectralObservation {
        id: "obs_1h_abx".to_string(),
        experiment: ExperimentKind::H1,
        experiment_label: "1H 500 MHz (CDCl3)".to_string(),
        anchor: SpectralAnchor::Region1D {
            lo_ppm: 2.68,
            hi_ppm: 3.92,
        },
        referencing: Some(ReferencingAudit {
            reference_compound: "TMS (0.000 ppm)".to_string(),
            f2_offset_ppm: 0.012,
            f1_offset_ppm: None,
            notes: "Internal TMS lock".to_string(),
        }),
        fit_summary: Some(MultipletFitSummary {
            multiplicity: "ABX".to_string(),
            couplings_hz: vec![-12.40, 5.80, 7.60],
            fwhm_hz: Some(1.40),
            rms_residual: Some(qm_fit.rms_residual),
            r_squared: Some(qm_fit.r_squared),
            integral: Some(3.0),
        }),
        assigned_resonance_ids: Vec::new(),
        notes: "ABX spin system".to_string(),
    })
    .unwrap();

    ev.add_observation(SpectralObservation {
        id: "obs_hsqc_h2".to_string(),
        experiment: ExperimentKind::Hsqc,
        experiment_label: "1H-13C HSQC".to_string(),
        anchor: SpectralAnchor::CrossPeak2D {
            f2_ppm: 2.860,
            f1_ppm: 42.4,
            f2_tol_ppm: 0.03,
            f1_tol_ppm: 0.4,
        },
        referencing: Some(ReferencingAudit {
            reference_compound: "CDCl3 (7.26 / 77.16 ppm)".to_string(),
            f2_offset_ppm: 0.012,
            f1_offset_ppm: Some(-0.08),
            notes: "2D HSQC referencing".to_string(),
        }),
        fit_summary: None,
        assigned_resonance_ids: Vec::new(),
        notes: "Methine CH correlation".to_string(),
    })
    .unwrap();

    ev.add_observation(SpectralObservation {
        id: "obs_hmbc_co".to_string(),
        experiment: ExperimentKind::Hmbc,
        experiment_label: "1H-13C HMBC".to_string(),
        anchor: SpectralAnchor::CrossPeak2D {
            f2_ppm: 2.860,
            f1_ppm: 178.5,
            f2_tol_ppm: 0.04,
            f1_tol_ppm: 0.6,
        },
        referencing: None,
        fit_summary: None,
        assigned_resonance_ids: Vec::new(),
        notes: "2J H2 -> C1=O".to_string(),
    })
    .unwrap();

    ev.add_observation(SpectralObservation {
        id: "obs_cosy_3a_2".to_string(),
        experiment: ExperimentKind::Cosy,
        experiment_label: "1H-1H COSY".to_string(),
        anchor: SpectralAnchor::CrossPeak2D {
            f2_ppm: 3.620,
            f1_ppm: 2.860,
            f2_tol_ppm: 0.04,
            f1_tol_ppm: 0.04,
        },
        referencing: None,
        fit_summary: None,
        assigned_resonance_ids: Vec::new(),
        notes: "Vicinal 3J H3a-H2".to_string(),
    })
    .unwrap();

    ev.add_observation(SpectralObservation {
        id: "obs_unassigned_solvent".to_string(),
        experiment: ExperimentKind::H1,
        experiment_label: "1H 500 MHz (CDCl3)".to_string(),
        anchor: SpectralAnchor::Point1D {
            ppm: 2.10,
            lo_ppm: 2.06,
            hi_ppm: 2.14,
        },
        referencing: None,
        fit_summary: None,
        assigned_resonance_ids: Vec::new(),
        notes: "Unassigned trace acetone singlet".to_string(),
    })
    .unwrap();

    // Resonances
    ev.add_resonance(ResonanceEntity {
        id: "res_me".to_string(),
        label: "H-Me4 (1.280 ppm)".to_string(),
        nucleus: EvidenceNucleus::H1,
        shift_ppm: 1.280,
        sd_ppm: Some(0.02),
        observation_ids: vec!["obs_1h_abx".to_string()],
    })
    .unwrap();
    ev.add_resonance(ResonanceEntity {
        id: "res_h2".to_string(),
        label: "H2 (2.860 ppm)".to_string(),
        nucleus: EvidenceNucleus::H1,
        shift_ppm: 2.860,
        sd_ppm: Some(0.01),
        observation_ids: vec![
            "obs_1h_abx".to_string(),
            "obs_hsqc_h2".to_string(),
            "obs_hmbc_co".to_string(),
            "obs_cosy_3a_2".to_string(),
        ],
    })
    .unwrap();
    ev.add_resonance(ResonanceEntity {
        id: "res_h3a".to_string(),
        label: "H3a (3.620 ppm)".to_string(),
        nucleus: EvidenceNucleus::H1,
        shift_ppm: 3.620,
        sd_ppm: Some(0.01),
        observation_ids: vec!["obs_1h_abx".to_string(), "obs_cosy_3a_2".to_string()],
    })
    .unwrap();
    ev.add_resonance(ResonanceEntity {
        id: "res_h3b".to_string(),
        label: "H3b (3.740 ppm)".to_string(),
        nucleus: EvidenceNucleus::H1,
        shift_ppm: 3.740,
        sd_ppm: Some(0.01),
        observation_ids: vec!["obs_1h_abx".to_string()],
    })
    .unwrap();
    ev.add_resonance(ResonanceEntity {
        id: "res_c1".to_string(),
        label: "C1=O (178.5 ppm)".to_string(),
        nucleus: EvidenceNucleus::C13,
        shift_ppm: 178.5,
        sd_ppm: Some(0.3),
        observation_ids: vec!["obs_hmbc_co".to_string()],
    })
    .unwrap();

    // Direct links: Exact (locked), Collective, Ambiguous
    ev.add_link(AssignmentLink {
        id: "lnk_h2".to_string(),
        resonance_id: "res_h2".to_string(),
        target_id: "tgt_h2".to_string(),
        mode: AssignmentMode::Exact,
        confidence: 0.98,
        locked: true,
        rationale: "HSQC + COSY + QM ABX locked".to_string(),
    })
    .unwrap();
    ev.add_link(AssignmentLink {
        id: "lnk_me".to_string(),
        resonance_id: "res_me".to_string(),
        target_id: "tgt_me".to_string(),
        mode: AssignmentMode::Collective,
        confidence: 0.94,
        locked: false,
        rationale: "Equivalent 3H methyl group".to_string(),
    })
    .unwrap();
    ev.add_link(AssignmentLink {
        id: "lnk_c1".to_string(),
        resonance_id: "res_c1".to_string(),
        target_id: "tgt_carbonyl".to_string(),
        mode: AssignmentMode::Ambiguous,
        confidence: 0.72,
        locked: false,
        rationale: "HMBC carbonyl assignment".to_string(),
    })
    .unwrap();

    // Mutually exclusive swap-set alternative for diastereotopic CH2 protons (H3a/H3b)
    ev.add_alternative_set(AssignmentAlternativeSet {
        id: "swap_ch2_h3".to_string(),
        label: "Diastereotopic C3-CH2 pro-R/pro-S swap".to_string(),
        candidates: vec![
            AssignmentAlternativeCandidate {
                candidate_id: "cand_RS".to_string(),
                pairings: vec![
                    AlternativePairing {
                        resonance_id: "res_h3a".to_string(),
                        target_id: "tgt_c3_pro_r".to_string(),
                    },
                    AlternativePairing {
                        resonance_id: "res_h3b".to_string(),
                        target_id: "tgt_c3_pro_s".to_string(),
                    },
                ],
                posterior_prob: Some(0.52),
                note: "H3a->pro-R, H3b->pro-S".to_string(),
            },
            AssignmentAlternativeCandidate {
                candidate_id: "cand_SR".to_string(),
                pairings: vec![
                    AlternativePairing {
                        resonance_id: "res_h3a".to_string(),
                        target_id: "tgt_c3_pro_s".to_string(),
                    },
                    AlternativePairing {
                        resonance_id: "res_h3b".to_string(),
                        target_id: "tgt_c3_pro_r".to_string(),
                    },
                ],
                posterior_prob: Some(0.48),
                note: "Swapped pro-R/pro-S assignment".to_string(),
            },
        ],
    })
    .unwrap();

    let detected_windows = detect_unassigned_residual_windows(
        &full_ppm,
        &full_res,
        &full_obs,
        "1H 500 MHz (CDCl3)",
        "1H",
        5.0,
    );
    assert!(
        !detected_windows.is_empty(),
        "expected unassigned impurity residual window near 2.10 ppm"
    );

    let mult_record = QmMultipletFitResult::from_qm_fit(
        "qm_abx_1",
        "H3a/H3b/H2 ABX Multiplet",
        "1H",
        local_ppm,
        local_obs,
        qm_fit,
    )
    .with_links(
        Some("obs_1h_abx".to_string()),
        vec![
            "res_h3a".to_string(),
            "res_h3b".to_string(),
            "res_h2".to_string(),
        ],
        vec![
            "tgt_h2".to_string(),
            "tgt_c3_pro_r".to_string(),
            "tgt_c3_pro_s".to_string(),
        ],
        vec![1, 2, 3],
    );

    let spec_1d = DossierSpectrum1D::new("spec_1h", "1H 400 MHz", "1H", full_ppm, full_obs)
        .with_fitted_and_residual(full_fitted, full_res);

    let mut dossier =
        AssignmentDossierInput::new("Assignment Dossier — 3-Chloro-2-methylpropanoic Acid", ev)
            .with_molecule(mol)
            .with_solvent("CDCl3")
            .with_spectrometer_mhz(400.0)
            .with_spectrum_1d(spec_1d)
            .with_multiplet(mult_record);
    dossier.unassigned_residuals = detected_windows;
    dossier.generated_timestamp_utc = Some("2026-12-15T20:00:00Z".to_string());
    dossier
        .notes
        .push("Verified second-order ABX sign flip.".to_string());
    dossier
}

#[test]
fn test_full_dossier_html_structure_spectra_qm_correlations_and_zero_cdn() {
    let input = build_rich_abx_dossier_fixture();
    input
        .validate()
        .expect("fixture input must validate cleanly");

    let html = render_assignment_dossier_html(&input);

    // Self-contained HTML5 + inline SVG elements
    assert!(html.starts_with("<!DOCTYPE html>"));
    assert!(html.contains("</html>"));
    assert!(html.contains("id=\"dossier-structure-svg\""));
    assert!(html.contains("class=\"dossier-atom\""));
    assert!(html.contains("id=\"dossier-spec1d-svg\""));
    assert!(html.contains("id=\"trace-obs\""));
    assert!(html.contains("id=\"trace-fit\""));
    assert!(html.contains("id=\"trace-res\""));
    assert!(html.contains("id=\"spec1d-transitions\""));
    assert!(html.contains("id=\"btn-zoom-in\""));
    assert!(html.contains("id=\"spec1d-zoom-brush\""));

    // Both heteronuclear (HSQC/HMBC) and homonuclear (COSY) 2D correlation SVGs
    assert!(html.contains("id=\"dossier-corr2d-hetero-svg\""));
    assert!(html.contains("id=\"dossier-corr2d-homo-svg\""));
    assert!(html.contains("data-obs2d-id=\"obs_hsqc_h2\""));
    assert!(html.contains("data-obs2d-id=\"obs_cosy_3a_2\""));

    // Signed-J negative coupling & badges
    assert!(html.contains("-12.40"));
    assert!(html.contains("J&lt;0"));
    assert!(html.contains("SWAP SET"));
    assert!(html.contains("EXACT"));
    assert!(html.contains("COLLECTIVE"));
    assert!(html.contains("AMBIGUOUS"));
    assert!(html.contains("cand_RS"));
    assert!(html.contains("cand_SR"));

    // Referencing audit & unassigned residual audit
    assert!(html.contains("TMS (0.000 ppm)"));
    assert!(html.contains("+0.0120"));
    assert!(html.contains("obs_unassigned_solvent"));
    assert!(html.contains("res_win_1"));

    // Embedded bidirectional correlation payload
    assert!(html.contains("id=\"dossier-data\""));
    assert!(html.contains("\"obs2d_ids\""));
    assert!(html.contains("\"multiplet_ids\""));

    // Zero external CDN / network dependencies
    let lower = html.to_ascii_lowercase();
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
            !lower.contains(forbidden),
            "HTML dossier must not reference external resource `{forbidden}`"
        );
    }
    // Every `http://` occurrence must strictly be the standard SVG/XML namespace URI
    for (idx, _) in lower.match_indices("http://") {
        let slice = &lower[idx..];
        assert!(
            slice.starts_with("http://www.w3.org/2000/svg"),
            "unexpected external http:// URL in HTML: {}",
            &slice[..slice.len().min(48)]
        );
    }
}

#[test]
fn test_full_dossier_pdf_14_structure_vectors_and_warnings() {
    let input = build_rich_abx_dossier_fixture();
    let pdf = render_assignment_dossier_pdf(&input);
    let n_pages = verify_pdf_14_bytes(&pdf);
    assert!(
        n_pages >= 3,
        "expected multi-page PDF dossier (>= 3 pages), got {n_pages}"
    );
    assert_eq!(pdf, dossier_pdf_wrapper(&input));

    let text = String::from_utf8_lossy(&pdf);
    assert!(text.contains("3-Chloro-2-methylpropanoic Acid"));
    assert!(text.contains("GRAPH VALIDATED"));
    assert!(text.contains("SWAP SETS: 1"));
    assert!(text.contains("RESIDUAL WARN:"));
    assert!(text.contains("TMS"));
    assert!(text.contains("-12.40"));
    assert!(text.contains("[SWAP SET]"));
    assert!(text.contains("re W n"), "expected PDF clipping rect");

    let custom = AssignmentDossierPdfOptions {
        page_setup: PageSetup::A4,
        show_atom_numbers: false,
        max_multiplet_insets: 2,
        ..AssignmentDossierPdfOptions::default()
    };
    let pdf_a4 = render_assignment_dossier_pdf_with_options(&input, &custom);
    verify_pdf_14_bytes(&pdf_a4);
    assert!(String::from_utf8_lossy(&pdf_a4).contains("/MediaBox [0 0 595.00 842.00]"));
}

#[test]
fn test_strict_html_escaping_xss_and_all_five_chars() {
    assert_eq!(
        escape_html("a & b < c > \"d\" 'e'"),
        "a &amp; b &lt; c &gt; &quot;d&quot; &#39;e&#39;"
    );

    let payload = "</script><script>alert('xss')</script> & \"quote\" 'apos' > <";
    let mut input = build_rich_abx_dossier_fixture();
    input.title = payload.to_string();
    input.sample_name = Some(payload.to_string());
    input.formula = Some(payload.to_string());
    input.solvent = Some(payload.to_string());
    input.notes = vec![payload.to_string()];
    input.evidence.structure_label = Some(payload.to_string());
    input.evidence.observations[0].experiment_label = payload.to_string();
    input.evidence.observations[0].notes = payload.to_string();
    input.evidence.resonances[0].label = payload.to_string();
    input.evidence.targets[0].label = payload.to_string();
    input.evidence.links[0].rationale = payload.to_string();
    input.evidence.alternative_sets[0].label = payload.to_string();
    input.evidence.alternative_sets[0].candidates[0].note = payload.to_string();
    input.multiplets[0].label = payload.to_string();
    input.multiplets[0].notes = payload.to_string();
    input.unassigned_residuals[0].notes = payload.to_string();
    input.spectra_1d[0].label = payload.to_string();
    input.spectra_1d[0].nucleus = payload.to_string();
    input.referencing_audits.push(DossierReferencingRecord {
        source_id: payload.to_string(),
        spectrum_label: payload.to_string(),
        nucleus: payload.to_string(),
        reference_compound: payload.to_string(),
        f2_offset_ppm: 0.0,
        f1_offset_ppm: None,
        verified: true,
        notes: payload.to_string(),
    });

    let html = render_assignment_dossier_html(&input);
    assert!(
        !html.contains("<script>alert"),
        "raw <script>alert injection must never appear in HTML"
    );
    assert!(
        !html.contains("alert('xss')"),
        "raw single-quoted XSS payload must never appear unescaped in HTML"
    );
    assert!(
        html.contains("&lt;/script&gt;&lt;script&gt;alert(&#39;xss&#39;)&lt;/script&gt; &amp; &quot;quote&quot; &#39;apos&#39; &gt; &lt;"),
        "all five HTML special characters (& < > \" ') must be strictly escaped"
    );
    // Embedded JSON inside `<script id="dossier-data">` must escape `</script>` as `\u003c/script\u003e`
    assert!(html.contains("\\u003c/script\\u003e"));
}

#[test]
fn test_custom_structure_svg_sanitization_and_pdf_fallback() {
    let mut input = AssignmentDossierInput::new("Custom SVG Dossier", EvidenceGraph::default())
        .with_structure_svg(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 120 80\">\
             <circle cx=\"60\" cy=\"40\" r=\"24\" fill=\"#0284c7\" onload=\"alert(1)\"/>\
             <script>alert('bad')</script>\
             </svg>",
        );
    input.formula = Some("C6H6".to_string());

    let html = render_assignment_dossier_html(&input);
    assert!(html.contains("id=\"custom-structure-svg-wrap\""));
    assert!(html.contains("src=\"data:image/svg+xml;base64,"));
    assert!(!html.contains("<circle cx=\"60\" cy=\"40\" r=\"24\""));
    assert!(!html.contains("alert('bad')"));
    assert!(!html.contains("alert(1)"));
    assert!(!html.contains("onload="));

    let pdf = render_assignment_dossier_pdf(&input);
    verify_pdf_14_bytes(&pdf);
    assert!(String::from_utf8_lossy(&pdf).contains("Custom SVG provided"));
}

#[test]
fn test_custom_structure_svg_xss_bypass_payloads_never_execute_inline() {
    let payloads = [
        "<svg/onload=alert(1)>",
        "<svg><scr<script></script>ipt>alert(2)</script></svg>",
        "<svg><a href=\"jaVascript:alert(3)\"><rect width=\"10\" height=\"10\"/></a></svg>",
        "<svg><a href=\"javascript&#58;alert(4)\"><rect width=\"10\" height=\"10\"/></a></svg>",
    ];
    for payload in payloads {
        let input = AssignmentDossierInput::new("XSS Payload Probe", EvidenceGraph::default())
            .with_structure_svg(payload);
        let html = render_assignment_dossier_html(&input);
        assert!(
            html.contains("<img class=\"custom-structure-img\" alt=\"2D molecular structure\" src=\"data:image/svg+xml;base64,"),
            "payload must render exclusively inside base64 <img> data URI: {payload}"
        );
        assert!(
            !html.contains("alert("),
            "raw alert( must not survive outside inert base64 data URI for payload: {payload}"
        );
        assert!(
            !html.contains("onload="),
            "raw onload= must not survive for payload: {payload}"
        );
        assert!(
            !html.contains("jaVascript:"),
            "raw jaVascript: must not survive for payload: {payload}"
        );
        assert!(
            !html.contains("javascript&#58;"),
            "raw javascript&#58; must not survive for payload: {payload}"
        );
    }
}

#[test]
fn test_ascending_ppm_normalization_auto_residual_and_decimation() {
    // 10,000-point ascending-ppm spectrum with a sharp peak at 7.50 ppm and an unmodeled peak at 2.25 ppm
    let n = 10_000usize;
    let ppm: Vec<f64> = (0..n).map(|i| (i as f64 / (n - 1) as f64) * 10.0).collect();
    let mut observed = Vec::with_capacity(n);
    let mut fitted = Vec::with_capacity(n);
    for &p in &ppm {
        let d_fit = (p - 7.50) / 0.004;
        let fit_v = 100.0 / (1.0 + d_fit * d_fit);
        let d_unm = (p - 2.25) / 0.005;
        let unm_v = 45.0 / (1.0 + d_unm * d_unm);
        fitted.push(fit_v);
        observed.push(fit_v + unm_v);
    }
    let residual: Vec<f64> = fitted
        .iter()
        .zip(observed.iter())
        .map(|(f, o)| f - o)
        .collect();
    let wins = detect_unassigned_residual_windows(&ppm, &residual, &observed, "1H", "1H", 5.0);
    assert_eq!(wins.len(), 1);
    assert!((wins[0].peak_ppm.unwrap() - 2.25).abs() < 0.02);

    // Also test DossierSpectrum1D::from_spectrum_1d and empty residual auto-derivation
    let axis = AxisPpm::from_bounds("1H", 64, 10.0, 0.0, 400.0);
    let mut spec1d = Spectrum1D::new(
        "bruker_1h",
        Experiment1DKind::Proton1D,
        axis,
        vec![1.0; 64],
        None,
    );
    spec1d.applied_reference_shift_ppm = Some(-0.025);
    let from_spec = DossierSpectrum1D::from_spectrum_1d("s_bruker", &spec1d, None, None);
    assert!(from_spec.referencing.is_some());

    let input = AssignmentDossierInput::new("Large Ascending Spectrum", EvidenceGraph::default())
        .with_spectrum_1d(
            DossierSpectrum1D::new("asc_1h", "Ascending 1H", "1H", ppm, observed)
                .with_fitted_and_residual(fitted, Vec::new()),
        );
    let html = render_assignment_dossier_html(&input);
    assert!(
        html.contains("id=\"trace-res\""),
        "auto-derived residual trace must render"
    );
    let pdf = render_assignment_dossier_pdf(&input);
    verify_pdf_14_bytes(&pdf);
}

#[test]
fn test_empty_dossier_input_json_roundtrip_and_validation() {
    let empty = AssignmentDossierInput::new("Empty Assignment Dossier", EvidenceGraph::default());
    empty.validate().expect("empty dossier should validate");
    let html = render_assignment_dossier_html(&empty);
    assert!(html.contains(DOSSIER_SCHEMA_VERSION));
    assert!(html.contains("No 2D molecular structure or SVG provided"));
    assert!(html.contains("No 1D spectral trace or fitted multiplet grid provided"));

    let pdf = render_assignment_dossier_pdf(&empty);
    let n_pages = verify_pdf_14_bytes(&pdf);
    assert_eq!(n_pages, 2);

    // JSON round-trip on rich dossier
    let rich = build_rich_abx_dossier_fixture();
    let json = rich.to_json_pretty().expect("serialize dossier JSON");
    let roundtrip = AssignmentDossierInput::from_json_str(&json).expect("deserialize dossier JSON");
    assert_eq!(roundtrip.schema_version, DOSSIER_SCHEMA_VERSION);
    assert_eq!(roundtrip.multiplets.len(), rich.multiplets.len());
    assert_eq!(
        roundtrip.unassigned_residuals.len(),
        rich.unassigned_residuals.len()
    );
    assert_eq!(roundtrip.evidence.alternative_sets.len(), 1);

    // Validation catches mismatched array lengths
    let mut bad = empty.clone();
    bad.spectra_1d.push(DossierSpectrum1D::new(
        "bad",
        "Bad",
        "1H",
        vec![1.0, 2.0],
        vec![1.0],
    ));
    assert!(bad.validate().is_err());

    // Unassigned window constructor normalizes inverted bounds
    let w = UnassignedResidualWindow::new("w1", "1H", "1H", 4.5, 4.2, 0.1, 0.3);
    assert!(w.lo_ppm < w.hi_ppm);
}

#[test]
fn test_f1_f2_f3_f4_and_u13_dossier_regressions() {
    use nmr_core::qm_multiplet::{
        fit_first_order_multiplet, simulate_qm_transitions, FirstOrderCouplingResult,
        MultipletFitModel, QmFitResult, QmParamStdErrors, QmStopReason,
    };

    // F3: empty EvidenceGraph must show neutral "Graph valid — 0 assignments" pill, never green VALIDATED
    let mut mol = parse_smiles("CCO").expect("ethanol");
    clean_2d(&mut mol);

    // Build a first-order quartet fit (F2: [First-order], unsigned |J|) and a rank-deficient QM fit (F1: n.i.)
    let field = 500.0;
    let q_grid: Vec<f64> = (0..201).map(|i| 3.60 + (i as f64) * 0.001).collect();
    let q_sys = QmSpinSystem {
        spins: vec![
            QmSpin::new("CH2", 3.70),
            QmSpin::fixed_active("Me1", 1.20),
            QmSpin::fixed_active("Me2", 1.20),
            QmSpin::fixed_active("Me3", 1.20),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, 7.1).with_group(0),
            QmCoupling::new(0, 2, 7.1).with_group(0),
            QmCoupling::new(0, 3, 7.1).with_group(0),
        ],
        field_mhz: field,
    };
    let q_tr = simulate_qm_transitions(&q_sys, 1e-8).unwrap();
    let mut q_obs = evaluate_qm_spectrum(&q_grid, &q_tr, field, &QmLineshapeConfig::default());
    for (i, y) in q_obs.iter_mut().enumerate() {
        *y += (((i * 29 + 3) % 40) as f64 - 20.0) * 1e-4;
    }
    let fo_fit = fit_first_order_multiplet(
        &q_grid,
        &q_obs,
        field,
        "H-CH2",
        3.70,
        "q",
        &[7.1],
        &QmLineshapeConfig::default(),
        &QmFitConfig::default(),
    )
    .expect("first-order fit");
    assert_eq!(fo_fit.fit_model, MultipletFitModel::FirstOrder);

    // Provisional un-refined entry (F2: shows |J| and provisional, no sign badge)
    let prov_fit = QmFitResult {
        fit_model: MultipletFitModel::FirstOrder,
        fitted_system: QmSpinSystem {
            spins: vec![QmSpin::new("Sig-Prov", 7.50)],
            couplings: Vec::new(),
            field_mhz: field,
        },
        first_order_couplings: vec![FirstOrderCouplingResult {
            label: "|J1|".to_string(),
            n_equivalent: 1,
            j_hz: 7.85,
            j_se_hz: 0.0,
            identifiable: false,
        }],
        lineshape: QmLineshapeConfig::default(),
        transitions: Vec::new(),
        fitted_trace: Vec::new(),
        residual_trace: Vec::new(),
        rms_residual: 0.0,
        normalized_rms: 0.0,
        r_squared: 0.99,
        iterations: 0,
        total_iterations_all_hypotheses: 0,
        converged: false,
        stop_reason: QmStopReason::Converged,
        sign_flips_tested: 0,
        param_std_errors: QmParamStdErrors {
            shift_ppm_se: vec![0.0],
            coupling_hz_se: vec![0.0],
            fwhm_hz_se: None,
            shift_ppm_identifiable: vec![false],
            coupling_hz_identifiable: vec![false],
            fwhm_identifiable: false,
        },
        coupling_sign_status: Vec::new(),
        coupling_sign_delta_chi2: Vec::new(),
        sign_convention_note: String::new(),
    };

    // Unidentifiable coupling SE entry (F1: shows n.i. when identifiable == false)
    let mut ni_fit = fo_fit.clone();
    ni_fit.fit_model = MultipletFitModel::Qm;
    ni_fit.first_order_couplings.clear();
    ni_fit.fitted_system = QmSpinSystem {
        spins: vec![QmSpin::new("Ha", 3.70), QmSpin::fixed_active("Hx", 1.20)],
        couplings: vec![QmCoupling::new(0, 1, 7.1)],
        field_mhz: field,
    };
    ni_fit.param_std_errors = QmParamStdErrors {
        shift_ppm_se: vec![0.001, 0.0],
        coupling_hz_se: vec![0.0],
        fwhm_hz_se: None,
        shift_ppm_identifiable: vec![true, false],
        coupling_hz_identifiable: vec![false],
        fwhm_identifiable: false,
    };
    ni_fit.coupling_sign_status = vec![nmr_core::qm_multiplet::CouplingSignStatus::Undetermined];
    ni_fit.coupling_sign_delta_chi2 = vec![0.0];

    let mut input = AssignmentDossierInput::new("Empty Graph Dossier", EvidenceGraph::default())
        .with_molecule(mol)
        .with_spectrum_1d(DossierSpectrum1D::new(
            "s1",
            "1H",
            "1H",
            q_grid.clone(),
            q_obs.clone(),
        ))
        .with_unassigned_residual(UnassignedResidualWindow::new(
            "res_0", "1H", "1H", 3.80, 3.60, 0.01, 0.05,
        ));
    input.multiplets.push(QmMultipletFitResult::from_qm_fit(
        "m_fo",
        "CH2",
        "1H",
        q_grid.clone(),
        q_obs.clone(),
        fo_fit,
    ));
    input.multiplets.push(QmMultipletFitResult::from_qm_fit(
        "m_prov",
        "Sig-Prov",
        "1H",
        Vec::new(),
        Vec::new(),
        prov_fit,
    ));
    input.multiplets.push(QmMultipletFitResult::from_qm_fit(
        "m_ni",
        "Ha",
        "1H",
        q_grid.clone(),
        q_obs.clone(),
        ni_fit,
    ));
    input
        .validate()
        .expect("empty-graph dossier regression fixture must validate");

    let html = render_assignment_dossier_html(&input);
    // F3
    assert!(
        html.contains("Graph valid &mdash; 0 assignments"),
        "empty graph must display neutral 0 assignments status"
    );
    assert!(
        !html.contains("GRAPH INTEGRITY: VALIDATED"),
        "empty graph must not show green GRAPH INTEGRITY: VALIDATED"
    );
    // F4: never double-escape em-dash into &amp;mdash;
    assert!(
        !html.contains("&amp;mdash;"),
        "double-escaped &amp;mdash; must never appear in HTML"
    );
    assert!(
        html.contains("<td>\u{2014}</td>"),
        "empty Linked Atoms cell must render literal em-dash cleanly"
    );
    // F1 + F2
    assert!(html.contains(">n.i.<"), "rank-deficient SE must show n.i.");
    assert!(
        html.contains("First-order"),
        "first-order fit must be labeled First-order"
    );
    assert!(
        html.contains("|J1|"),
        "provisional / first-order couplings must show |J|"
    );
    assert!(
        !html.contains("(passive)"),
        "no fabricated passive placeholders allowed"
    );
    // U13: small atom font size + white halo + single unassigned banner (zero yellow rect bands when 0 assignments)
    assert!(html.contains("structure-svg-wrap"));
    assert!(html.contains("font-size=\"4.4\""));
    assert!(html.contains("Per-peak yellow overlays are collapsed"));
    let html_before_script = html.split("<script>").next().unwrap_or(&html);
    assert!(!html_before_script.contains("class=\"residual-band\""));
    assert!(html.contains("\"residuals\":[]"));

    let pdf = render_assignment_dossier_pdf(&input);
    verify_pdf_14_bytes(&pdf);
    let pdf_txt = String::from_utf8_lossy(&pdf);
    assert!(pdf_txt.contains("Graph valid - 0 assignments"));
    assert!(pdf_txt.contains("n.i."));
}

#[test]
fn test_f8_f9_f11_dossier_sign_se_sigfigs_and_partitioned_residuals() {
    use nmr_core::qm_multiplet::{
        CouplingSignStatus, MultipletFitModel, QmFitResult, QmParamStdErrors, QmStopReason,
    };

    // F11: Partition residuals into fit_residual_windows (inside fitted ranges) vs unassigned_residuals (outside)
    let n = 1000usize;
    let ppm: Vec<f64> = (0..n)
        .map(|i| 8.5 - (i as f64 / (n - 1) as f64) * 7.5)
        .collect();
    let mut residual = vec![0.0_f64; n];
    let mut observed = vec![0.0_f64; n];
    for (i, &p) in ppm.iter().enumerate() {
        let d_fit = (p - 7.54) / 0.006;
        let fit_bump = 25.0 * d_fit / (1.0 + d_fit * d_fit).powi(2); // derivative-shaped fit residual inside H-4
        let d_un = (p - 2.10) / 0.005;
        let un_peak = 35.0 / (1.0 + d_un * d_un); // unassigned impurity outside fitted windows
        residual[i] = fit_bump - un_peak;
        observed[i] = 100.0 / (1.0 + d_fit * d_fit) + un_peak;
    }
    let fitted_ranges = vec![(7.48, 7.60)];
    let (unasg, fit_res) = detect_residual_windows_partitioned(
        &ppm,
        &residual,
        &observed,
        &fitted_ranges,
        "1H 600 MHz",
        "1H",
        5.0,
    );
    assert_eq!(unasg.len(), 1, "expected 1 outside unassigned window");
    assert!((unasg[0].peak_ppm.unwrap() - 2.10).abs() < 0.03);
    assert_eq!(
        unasg[0].classification.as_deref(),
        Some("unmodeled_residual")
    );
    assert_eq!(fit_res.len(), 1, "expected 1 inside fit-residual window");
    assert!((fit_res[0].peak_ppm.unwrap() - 7.54).abs() < 0.03);
    assert_eq!(fit_res[0].classification.as_deref(), Some("fit_residual"));

    // Build a dossier with ZERO unassigned residuals and ONLY fit_residual_windows,
    // plus an Undetermined multiplet with negative internal j_hz and small 2-sig-fig SEs.
    let field = 600.0;
    let fit_undet = QmFitResult {
        fit_model: MultipletFitModel::Qm,
        fitted_system: QmSpinSystem {
            spins: vec![QmSpin::new("H4", 7.540), QmSpin::fixed_active("H5", 7.100)],
            couplings: vec![QmCoupling::new(0, 1, -7.85)],
            field_mhz: field,
        },
        first_order_couplings: Vec::new(),
        lineshape: QmLineshapeConfig {
            fwhm_hz: 1.15,
            ..QmLineshapeConfig::default()
        },
        transitions: Vec::new(),
        fitted_trace: Vec::new(),
        residual_trace: Vec::new(),
        rms_residual: 1e-3,
        normalized_rms: 1e-3,
        r_squared: 0.996,
        iterations: 12,
        total_iterations_all_hypotheses: 12,
        converged: true,
        stop_reason: QmStopReason::Converged,
        sign_flips_tested: 1,
        param_std_errors: QmParamStdErrors {
            shift_ppm_se: vec![1.9e-6, 0.0],
            coupling_hz_se: vec![0.0031],
            fwhm_hz_se: Some(0.012),
            shift_ppm_identifiable: vec![true, false],
            coupling_hz_identifiable: vec![true],
            fwhm_identifiable: true,
        },
        coupling_sign_status: vec![CouplingSignStatus::Undetermined],
        coupling_sign_delta_chi2: vec![0.0],
        sign_convention_note: "Only |J| measurable".to_string(),
    };

    let mut mol = parse_smiles("c1ccccc1").unwrap();
    clean_2d(&mut mol);
    let mut dossier = AssignmentDossierInput::new("F8 F9 F11 Audit", EvidenceGraph::default())
        .with_molecule(mol)
        .with_spectrum_1d(DossierSpectrum1D::new("s1", "1H", "1H", ppm, observed))
        .with_multiplet(QmMultipletFitResult::from_qm_fit(
            "m_h4",
            "H4",
            "1H",
            Vec::new(),
            Vec::new(),
            fit_undet,
        ));
    dossier.fit_residual_windows = fit_res;
    dossier
        .validate()
        .expect("dossier with fit_residual_windows validates");

    let html = render_assignment_dossier_html(&dossier);
    // F11: UNASSIGNED AUDIT pill and orange unassigned warning banner must NOT appear when unassigned_residuals is empty
    assert!(
        !html.contains("UNASSIGNED AUDIT:"),
        "fit-residual windows must not trigger UNASSIGNED AUDIT pill"
    );
    assert!(
        !html.contains("id=\"banner-unassigned-residuals\""),
        "fit-residual windows must not trigger orange unassigned warning banner"
    );
    assert!(html.contains("6c. Fit-Residual Windows"));
    assert!(html.contains("fit_res_win_1"));

    // F8: Undetermined sign must display `|J| = 7.85` without `-7.85` or `J<0` pill
    assert!(html.contains("|J| = 7.85"), "missing |J| = 7.85 in HTML");
    assert!(
        !html.contains("-7.85"),
        "Undetermined sign leaked -7.85 in HTML"
    );
    assert!(
        !html.contains("J&lt;0"),
        "Undetermined sign leaked J<0 badge"
    );

    // N1 + N6: HTML/PDF clamp tiny statistical SEs as cleanly phrased `(SE < ...)` while keeping exact tooltip/JSON
    assert!(
        html.contains("7.5400 ppm (SE <span title=\"Statistical SE (covariance): 1.9e-6\">&lt; 0.0005</span>)"),
        "expected N6 shift `(SE < 0.0005)` in HTML"
    );
    assert!(
        html.contains(
            "Hz (SE <span title=\"Statistical SE (covariance): 0.0031\">&lt; 0.01</span>)"
        ),
        "expected N6 J `(SE < 0.01)` in HTML"
    );
    assert!(
        html.contains("Statistical SE (covariance): 1.9e-6"),
        "expected statistical SE hover tooltip in HTML"
    );
    assert!(html.contains("0.012"), "expected 0.012 FWHM SE in HTML");
    assert!(!html.contains("&plusmn; 0.00<"), "must never print ± 0.00");
    assert!(
        !html.contains("&plusmn; <span title=\"Statistical SE (covariance): 1.9e-6\">&lt;")
            && !html.contains("&plusmn; <span title=\"Statistical SE (covariance): 0.0031\">&lt;")
            && !html.contains("&plusmn; &lt;"),
        "N6: sub-floor SEs must use (SE < ...) rather than `± < ...`"
    );

    let json_raw = dossier.to_json_pretty().expect("serialize dossier JSON");
    let roundtrip = AssignmentDossierInput::from_json_str(&json_raw).expect("roundtrip dossier");
    assert!(
        (roundtrip.multiplets[0].fit.param_std_errors.coupling_hz_se[0] - 0.0031).abs() < 1e-12,
        "JSON must preserve full numerical SE precision"
    );

    let pdf = render_assignment_dossier_pdf(&dossier);
    verify_pdf_14_bytes(&pdf);
    let pdf_txt = String::from_utf8_lossy(&pdf);
    assert!(
        !pdf_txt.contains("RESIDUAL WARN:"),
        "fit-residual windows must not trigger PDF RESIDUAL WARN"
    );
    assert!(pdf_txt.contains("Zero unassigned residual windows"));
    assert!(pdf_txt.contains("Fit-Residual Windows"));
    assert!(pdf_txt.contains("|J| = 7.85"));
    assert!(
        !pdf_txt.contains("-7.85"),
        "Undetermined sign leaked -7.85 in PDF"
    );
    assert!(
        pdf_txt.contains("\\(SE < 0.0005\\)"),
        "expected N6 `(SE < 0.0005)` shift SE in PDF"
    );
    assert!(
        pdf_txt.contains("Hz \\(SE < 0.01\\)"),
        "expected N6 `Hz (SE < 0.01)` J SE in PDF"
    );
}

#[test]
fn test_r5_f11_f14_b8_provisional_badges_solvent_audit_and_reciprocity() {
    let n = 3000;
    let ppm: Vec<f64> = (0..n).map(|i| -0.2 + (i as f64) * 0.003).collect();
    let mut observed = vec![0.0_f64; n];
    let mut residual = vec![0.0_f64; n];
    for (i, &p) in ppm.iter().enumerate() {
        // Simulated residual with: (a) 1-pt noise blip, (b) CDCl3 7.26 ppm, (c) TMS 0.00 ppm,
        // and (d) fit residual inside fitted [7.50, 7.62]
        let blip = if i == 1200 { 5.2e-4 } else { 0.0 };
        let cdcl3 = 0.25 / (1.0 + ((p - 7.26) / 0.003).powi(2));
        let tms = 0.30 / (1.0 + ((p - 0.0) / 0.003).powi(2));
        let in_fit = 0.08 / (1.0 + ((p - 7.56) / 0.003).powi(2));
        let noise = ((i as f64) * 1.37).sin() * 1e-4;
        residual[i] = noise + blip + cdcl3 + tms + in_fit;
        observed[i] = residual[i] + 1.0 / (1.0 + ((p - 7.56) / 0.005).powi(2));
    }

    let sigma = estimate_robust_noise_sigma_1d(&residual);
    assert!(
        sigma > 5e-5 && sigma < 5e-4,
        "unexpected noise sigma {sigma}"
    );

    let audit = audit_1d_residuals(
        &ppm,
        &residual,
        &observed,
        &[(7.50, 7.62)],
        &[
            (7.21, 7.31, "CDCl3 solvent (7.26 ppm)"),
            (-0.06, 0.06, "TMS reference (0.00 ppm)"),
        ],
        "1H",
        "1H",
        5.0,
    );
    assert_eq!(
        audit.unassigned_windows.len(),
        0,
        "CDCl3, TMS, 1-pt blip, and in-fit residual must yield 0 unassigned windows, got: {:?}",
        audit.unassigned_windows
    );
    assert_eq!(audit.fit_residual_windows.len(), 1);
    assert_eq!(audit.solvent_reference_windows.len(), 2);

    // F14 + B8: multiplet linked to atom #1 without EvidenceGraph links gets LINKED · PROVISIONAL
    let fit = QmFitResult {
        fit_model: MultipletFitModel::Qm,
        fitted_system: QmSpinSystem {
            spins: vec![QmSpin::new("H-4", 7.56), QmSpin::new("H-5", 7.09)],
            couplings: vec![QmCoupling::new(0, 1, 7.50)],
            field_mhz: 600.0,
        },
        first_order_couplings: Vec::new(),
        lineshape: QmLineshapeConfig::default(),
        transitions: Vec::new(),
        fitted_trace: Vec::new(),
        residual_trace: Vec::new(),
        rms_residual: 0.045,
        normalized_rms: 0.04,
        r_squared: 0.99999,
        iterations: 8,
        total_iterations_all_hypotheses: 16,
        converged: true,
        stop_reason: nmr_core::qm_multiplet::QmStopReason::Converged,
        sign_flips_tested: 1,
        param_std_errors: QmParamStdErrors {
            shift_ppm_se: vec![0.0001, 0.0002],
            coupling_hz_se: vec![0.02],
            fwhm_hz_se: Some(0.015),
            shift_ppm_identifiable: vec![true, true],
            coupling_hz_identifiable: vec![true],
            fwhm_identifiable: true,
        },
        coupling_sign_status: vec![CouplingSignStatus::GaugeRelative],
        coupling_sign_delta_chi2: vec![18.0],
        sign_convention_note: String::new(),
    };
    let mult =
        QmMultipletFitResult::from_qm_fit("sig_h4", "H-4", "1H", Vec::new(), Vec::new(), fit)
            .with_links(None, Vec::new(), Vec::new(), vec![0])
            .with_rms_over_sigma(3.40)
            .with_reciprocity_warnings(vec!["J(H-4,H-5)=8.20 vs J(H-5,H-4)=7.50 Hz".to_string()]);

    let mut mol = parse_smiles("c1ccccc1").unwrap();
    clean_2d(&mut mol);
    let mut dossier =
        AssignmentDossierInput::new("R5 Provisional + Solvent Test", EvidenceGraph::default())
            .with_molecule(mol)
            .with_multiplet(mult);
    dossier.unassigned_residuals = audit.unassigned_windows;
    dossier.fit_residual_windows = audit.fit_residual_windows;
    dossier.solvent_reference_windows = audit.solvent_reference_windows;
    dossier.validate().expect("R5 dossier must validate");

    let html = render_assignment_dossier_html(&dossier);
    assert!(html.contains("badge-provisional\">LINKED · PROVISIONAL"));
    assert!(html.contains("Graph valid &mdash; 1 provisional link (unconfirmed)"));
    assert!(!html.contains("UNASSIGNED AUDIT"));
    assert!(html.contains("6d. Solvent &amp; Reference Peaks"));
    assert!(html.contains("RMS/&sigma;=3.40"));
    assert!(html.contains("J(H-4,H-5)=8.20"));

    let pdf = render_assignment_dossier_pdf(&dossier);
    verify_pdf_14_bytes(&pdf);
    let pdf_txt = String::from_utf8_lossy(&pdf);
    assert!(pdf_txt.contains("Graph valid - 1 provisional link \\(unconfirmed\\)"));
    assert!(pdf_txt.contains("6b. Solvent & Reference Peaks"));
    assert!(pdf_txt.contains("3.40x"));
}

#[test]
fn test_r7_f16_s1_s2_n8_n9_n10_n11_dossier_fixes() {
    let field = 600.13;
    let grid: Vec<f64> = (0..120).map(|i| 7.04 + (i as f64) * 0.001).collect();
    let trace = vec![1.0_f64; 120];
    let res_trace = vec![0.0_f64; 120];

    // H-5 with 3 fitted couplings + equivalent CH3 group + 1 fixed partner-partner coupling (9.47 Hz)
    // H-6 with Undetermined J(H-6, H-5) (delta_chi2 = 3.3) while H-5 has GaugeRelative J(H-5, H-6) (delta_chi2 = 29.0)
    let fit_h5 = QmFitResult {
        fit_model: MultipletFitModel::Qm,
        fitted_system: QmSpinSystem {
            spins: vec![
                QmSpin::new("H-5", 7.100),
                QmSpin::fixed_active("H-6", 7.980),
                QmSpin::fixed_active("H-4", 7.540),
                QmSpin::fixed_active("H-3", 6.940),
            ],
            couplings: vec![
                QmCoupling::new(0, 1, 7.90),
                QmCoupling::new(0, 2, 7.50),
                QmCoupling::new(0, 3, 1.10),
                QmCoupling::new(2, 3, 9.47).with_fixed(true),
            ],
            field_mhz: field,
        },
        first_order_couplings: Vec::new(),
        lineshape: QmLineshapeConfig::default(),
        transitions: Vec::new(),
        fitted_trace: trace.clone(),
        residual_trace: res_trace.clone(),
        rms_residual: 0.005,
        normalized_rms: 0.005,
        r_squared: 0.9997,
        iterations: 6,
        total_iterations_all_hypotheses: 6,
        converged: true,
        stop_reason: nmr_core::qm_multiplet::QmStopReason::Converged,
        sign_flips_tested: 1,
        param_std_errors: QmParamStdErrors {
            shift_ppm_se: vec![0.0002, 0.0, 0.0, 0.0],
            coupling_hz_se: vec![0.015, 0.018, 0.021, 0.0],
            fwhm_hz_se: Some(0.012),
            shift_ppm_identifiable: vec![true, false, false, false],
            coupling_hz_identifiable: vec![true, true, true, false],
            fwhm_identifiable: true,
        },
        coupling_sign_status: vec![
            CouplingSignStatus::GaugeRelative,
            CouplingSignStatus::GaugeRelative,
            CouplingSignStatus::GaugeRelative,
            CouplingSignStatus::Undetermined,
        ],
        coupling_sign_delta_chi2: vec![29.0, 24.5, 11.2, 0.0],
        sign_convention_note: "signs relative to fixed background J (as listed)".to_string(),
    };

    let fit_h6 = QmFitResult {
        fit_model: MultipletFitModel::Qm,
        fitted_system: QmSpinSystem {
            spins: vec![
                QmSpin::new("H-6", 7.980),
                QmSpin::fixed_active("H-5", 7.100),
            ],
            couplings: vec![QmCoupling::new(0, 1, 7.90)],
            field_mhz: field,
        },
        first_order_couplings: Vec::new(),
        lineshape: QmLineshapeConfig::default(),
        transitions: Vec::new(),
        fitted_trace: trace.clone(),
        residual_trace: res_trace.clone(),
        rms_residual: 0.004,
        normalized_rms: 0.004,
        r_squared: 0.9998,
        iterations: 4,
        total_iterations_all_hypotheses: 4,
        converged: true,
        stop_reason: nmr_core::qm_multiplet::QmStopReason::Converged,
        sign_flips_tested: 1,
        param_std_errors: QmParamStdErrors {
            shift_ppm_se: vec![0.0002, 0.0],
            coupling_hz_se: vec![0.02],
            fwhm_hz_se: Some(0.012),
            shift_ppm_identifiable: vec![true, false],
            coupling_hz_identifiable: vec![true],
            fwhm_identifiable: true,
        },
        coupling_sign_status: vec![CouplingSignStatus::Undetermined],
        coupling_sign_delta_chi2: vec![3.3],
        sign_convention_note:
            "only |J| identifiable (coupling signs undetermined from 1D lineshape)".to_string(),
    };

    // Equivalent CH3/CH2 multiplet plus 4 extra multiplets (total 7) so N8 shows H-11 on PDF page 2
    let fit_h10 = QmFitResult {
        fit_model: MultipletFitModel::Qm,
        fitted_system: QmSpinSystem {
            spins: vec![
                QmSpin::new("H-10#1", 4.340).with_shift_group(0),
                QmSpin::new("H-10#2", 4.340).with_shift_group(0),
                QmSpin::fixed_active("H-11_1", 1.370),
                QmSpin::fixed_active("H-11_2", 1.370),
                QmSpin::fixed_active("H-11_3", 1.370),
            ],
            couplings: (0..2usize)
                .flat_map(|a| (2..5usize).map(move |b| QmCoupling::new(a, b, 7.10).with_group(0)))
                .collect(),
            field_mhz: field,
        },
        first_order_couplings: Vec::new(),
        lineshape: QmLineshapeConfig::default(),
        transitions: Vec::new(),
        fitted_trace: trace.clone(),
        residual_trace: res_trace.clone(),
        rms_residual: 0.004,
        normalized_rms: 0.004,
        r_squared: 0.9999,
        iterations: 5,
        total_iterations_all_hypotheses: 5,
        converged: true,
        stop_reason: nmr_core::qm_multiplet::QmStopReason::Converged,
        sign_flips_tested: 0,
        param_std_errors: QmParamStdErrors {
            shift_ppm_se: vec![0.0001, 0.0001, 0.0, 0.0, 0.0],
            coupling_hz_se: vec![0.015; 6],
            fwhm_hz_se: Some(0.012),
            shift_ppm_identifiable: vec![true, true, false, false, false],
            coupling_hz_identifiable: vec![true; 6],
            fwhm_identifiable: true,
        },
        coupling_sign_status: vec![CouplingSignStatus::Undetermined; 6],
        coupling_sign_delta_chi2: vec![0.0; 6],
        sign_convention_note: "only |J| identifiable".to_string(),
    };

    let make_simple_fit = |lbl: &str, shift: f64| QmFitResult {
        fit_model: MultipletFitModel::Qm,
        fitted_system: QmSpinSystem {
            spins: vec![QmSpin::new(lbl, shift)],
            couplings: Vec::new(),
            field_mhz: field,
        },
        first_order_couplings: Vec::new(),
        lineshape: QmLineshapeConfig::default(),
        transitions: Vec::new(),
        fitted_trace: trace.clone(),
        residual_trace: res_trace.clone(),
        rms_residual: 0.003,
        normalized_rms: 0.003,
        r_squared: 0.9999,
        iterations: 3,
        total_iterations_all_hypotheses: 3,
        converged: true,
        stop_reason: nmr_core::qm_multiplet::QmStopReason::Converged,
        sign_flips_tested: 0,
        param_std_errors: QmParamStdErrors {
            shift_ppm_se: vec![0.0001],
            coupling_hz_se: Vec::new(),
            fwhm_hz_se: Some(0.01),
            shift_ppm_identifiable: vec![true],
            coupling_hz_identifiable: Vec::new(),
            fwhm_identifiable: true,
        },
        coupling_sign_status: Vec::new(),
        coupling_sign_delta_chi2: Vec::new(),
        sign_convention_note: String::new(),
    };

    let mut mol = parse_smiles("c1ccccc1").unwrap();
    clean_2d(&mut mol);
    let mut dossier = AssignmentDossierInput::new("R7 Dossier Audit", EvidenceGraph::default())
        .with_molecule(mol)
        .with_spectrum_1d(DossierSpectrum1D::new(
            "s1",
            "1H",
            "1H",
            grid.clone(),
            trace.clone(),
        ))
        .with_multiplet(
            QmMultipletFitResult::from_qm_fit(
                "m_h6",
                "H-6",
                "1H",
                grid.clone(),
                trace.clone(),
                fit_h6,
            )
            .with_links(None, Vec::new(), Vec::new(), vec![0]),
        )
        .with_multiplet(
            QmMultipletFitResult::from_qm_fit(
                "m_h5",
                "H-5",
                "1H",
                grid.clone(),
                trace.clone(),
                fit_h5,
            )
            .with_links(None, Vec::new(), Vec::new(), vec![1]),
        )
        .with_multiplet(
            QmMultipletFitResult::from_qm_fit(
                "m_h10",
                "H-10",
                "1H",
                grid.clone(),
                trace.clone(),
                fit_h10,
            )
            .with_links(None, Vec::new(), Vec::new(), vec![2]),
        )
        .with_multiplet(
            QmMultipletFitResult::from_qm_fit(
                "m_h4",
                "H-4",
                "1H",
                grid.clone(),
                trace.clone(),
                make_simple_fit("H-4", 7.540),
            )
            .with_links(None, Vec::new(), Vec::new(), vec![3]),
        )
        .with_multiplet(
            QmMultipletFitResult::from_qm_fit(
                "m_h3",
                "H-3",
                "1H",
                grid.clone(),
                trace.clone(),
                make_simple_fit("H-3", 6.940),
            )
            .with_links(None, Vec::new(), Vec::new(), vec![4]),
        )
        .with_multiplet(
            QmMultipletFitResult::from_qm_fit(
                "m_h15",
                "H-15",
                "1H",
                grid.clone(),
                trace.clone(),
                make_simple_fit("H-15", 2.350),
            )
            .with_links(None, Vec::new(), Vec::new(), vec![5]),
        )
        .with_multiplet(
            QmMultipletFitResult::from_qm_fit(
                "m_h11",
                "H-11",
                "1H",
                grid.clone(),
                trace.clone(),
                make_simple_fit("H-11", 1.370),
            )
            .with_links(None, Vec::new(), Vec::new(), vec![5]),
        );

    // N10: leave fit_residual_windows empty and attach solvent_reference_windows only
    let mut solv_win =
        UnassignedResidualWindow::new("solv_cdcl3", "1H", "1H", 7.22, 7.30, 0.005, 0.14);
    solv_win.classification = Some("solvent_reference".to_string());
    solv_win.peak_ppm = Some(7.26);
    solv_win.notes = "Residual CHCl3".to_string();
    dossier.solvent_reference_windows.push(solv_win);
    dossier.validate().expect("R7 dossier must validate");

    let html = render_assignment_dossier_html(&dossier);
    // N11: no confusing "0 (0 1D / 0 2D)" or "0 targets / 0 links" next to provisional links
    assert!(!html.contains("0 (0 1D / 0 2D)"));
    assert!(!html.contains("0 targets / 0 links"));
    assert!(html.contains("Provisional Links"));
    assert!(html.contains("7 signal links (0 locked)"));

    // S1: conditional disclosure + fixed background J line
    assert!(html.contains("conditional on held-fixed partner shifts and fixed background J values"));
    assert!(html.contains("Fixed background J (not fitted): J(H-4,H-3) = +9.47 Hz"));
    assert!(html.contains("signs relative to fixed background J (as listed)"));

    // S2: H-6 J(H-6,H-5) reconciled to H-5's stronger GaugeRelative evidence
    assert!(
        html.contains("rel · from H-5 Δχ²=29.0"),
        "S2: H-6 row must reconcile J(H-6,H-5) with reciprocal provenance from H-5"
    );
    assert!(
        !html.contains("only |J| identifiable (coupling signs undetermined from 1D lineshape)"),
        "S2: H-6 row must not leave contradicting undetermined note when reconciled"
    );

    // N10: HTML §6 must jump cleanly to 6c when fit_residual_windows is empty
    assert!(html.contains("<h2>6c. Solvent &amp; Reference Peaks</h2>"));
    assert!(!html.contains("6d. Solvent &amp; Reference Peaks"));

    let pdf = render_assignment_dossier_pdf(&dossier);
    verify_pdf_14_bytes(&pdf);
    let pdf_txt = String::from_utf8_lossy(&pdf);

    // N8: all 7 multiplets including H-11 appear on PDF page 2
    assert!(
        pdf_txt.contains("(H-11)"),
        "N8: default max_multiplet_insets=12 must include 7th multiplet H-11 on PDF page 2"
    );

    // F16: PDF inset caption J=[...] uses grouped_couplings(), shows (x3) for H-10, and never leaks fixed 9.47
    assert!(
        pdf_txt.contains("|J|=7.10\\(x3\\)"),
        "F16: H-10 inset caption must show grouped (x3) coupling"
    );
    for inset_line in pdf_txt.lines().filter(|l| l.contains("J=[")) {
        assert!(
            !inset_line.contains("9.47"),
            "F16: fixed background coupling 9.47 leaked into PDF inset caption: {inset_line}"
        );
    }

    // N9: all 3 H-5 couplings appear in PDF §1 multiplet table without truncation
    assert!(pdf_txt.contains("+7.90") && pdf_txt.contains("+7.50") && pdf_txt.contains("+1.10"));

    // S1 & S2 in PDF (line-wrapped inside table cell)
    assert!(pdf_txt.contains("Fixed background J \\(not fitted\\):"));
    assert!(pdf_txt.contains("J\\(H-4,H-3\\) = +9.47 Hz"));
    assert!(pdf_txt.contains("rel from H-5 delta-chi2=29.0"));

    // N10 in PDF: "6. Solvent & Reference Peaks" (not lone "6a.") when fit_residual_windows is empty
    assert!(pdf_txt.contains("6. Solvent & Reference Peaks"));
    assert!(!pdf_txt.contains("6a. Solvent & Reference Peaks"));

    // R8 PDF S2 inset nit: H-6 inset caption uses reconciled [rel] and never leaves "|J|=7.90[|J| only]"
    let h6_inset_line = pdf_txt
        .lines()
        .find(|l| l.contains("7.040..7.159 ppm") && l.contains("J=[+7.90"))
        .unwrap_or("");
    assert!(
        !pdf_txt.contains("|J|=7.90[|J| only]"),
        "R8 S2 PDF inset nit: H-6 inset must reconcile J(H-6,H-5) instead of printing |J|=7.90[|J| only]: {h6_inset_line}"
    );
    assert!(
        pdf_txt.contains("J=[+7.90[rel]]"),
        "R8 S2 PDF inset nit: H-6 inset caption must show reconciled +7.90[rel]"
    );
}
