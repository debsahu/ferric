//! End-to-end CLI integration tests for `ferric nmr1d dossier` (`T30.7`).
//!
//! # Clean-Room Provenance & Literature Citations
//! - Ulrich, E. L. et al. (*J. Biomol. NMR* **2019**, 73, 5-9: NMR-STAR v3.2 ambiguity codes).
//! - Elyashberg, M. E.; Williams, A. J.; Blinov, K. A. (*Contemporary Computer-Assisted
//!   Approaches to Molecular Structure Elucidation*, RSC, **2012**).
//! - Pople, J. A.; Schneider, W. G.; Bernstein, H. J. (*High-Resolution Nuclear Magnetic
//!   Resonance*, McGraw-Hill, **1959**); Castellano, S.; Bothner-By, A. A. (*J. Chem. Phys.*
//!   **1964**, 41, 3863-3869).

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::json;

use nmr_core::dossier_export::{AssignmentDossierInput, DOSSIER_SCHEMA_VERSION};
use nmr_core::evidence_graph::{
    AlternativePairing, AssignmentAlternativeCandidate, AssignmentAlternativeSet, AssignmentLink,
    AssignmentMode, EvidenceGraph, EvidenceNucleus, ExperimentKind, MolecularTarget,
    MultipletFitSummary, ReferencingAudit, ResonanceEntity, SpectralAnchor, SpectralObservation,
};
use nmr_core::nmr1d::{Experiment1DKind, Spectrum1D};
use nmr_core::octet_analyt::jcamp_spec1d::{
    write_jcamp_nmr, JcampCompression, Spectrum1d as JcampSpectrum1d, SpectrumKind,
};
use nmr_core::octet_mol::{clean_2d, parse_smiles, write_mol_v2000};
use nmr_core::qm_multiplet::{
    evaluate_qm_spectrum, simulate_qm_transitions, QmCoupling, QmLineshapeConfig, QmSpin,
    QmSpinSystem,
};
use nmr_core::spectrum::AxisPpm;

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(1);

struct ScopedTempDir {
    path: PathBuf,
}

impl ScopedTempDir {
    fn new(prefix: &str) -> Self {
        let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ferric_dossier_cli_{prefix}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self { path: dir }
    }
}

impl Drop for ScopedTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn ferric_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_ferric"))
}

fn verify_zero_cdn_html(html: &str) {
    assert!(html.starts_with("<!DOCTYPE html>"), "expected DOCTYPE html");
    assert!(html.contains("</html>"), "expected closing </html>");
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
    for (idx, _) in lower.match_indices("http://") {
        let slice = &lower[idx..];
        assert!(
            slice.starts_with("http://www.w3.org/2000/svg"),
            "unexpected external http:// URL in HTML: {}",
            &slice[..slice.len().min(48)]
        );
    }
}

fn verify_pdf_14_structure(pdf: &[u8]) -> usize {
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
    assert!(text.contains("re W n"), "expected PDF clipping rect");
    n_pages
}

fn build_abx_evidence_graph() -> EvidenceGraph {
    let mut ev = EvidenceGraph::new(
        Some("3-chloro-2-methylpropanoic acid".to_string()),
        Some("CC(CCl)C(=O)O".to_string()),
    );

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

    ev.add_observation(SpectralObservation {
        id: "obs_1h_abx".to_string(),
        experiment: ExperimentKind::H1,
        experiment_label: "1H 400 MHz (CDCl3)".to_string(),
        anchor: SpectralAnchor::Region1D {
            lo_ppm: 3.45,
            hi_ppm: 3.80,
        },
        referencing: Some(ReferencingAudit {
            reference_compound: "TMS (0.000 ppm)".to_string(),
            f2_offset_ppm: 0.011,
            f1_offset_ppm: None,
            notes: "Internal TMS lock".to_string(),
        }),
        fit_summary: Some(MultipletFitSummary {
            multiplicity: "ABX".to_string(),
            couplings_hz: vec![-12.40, 5.80, 9.60],
            fwhm_hz: Some(1.30),
            rms_residual: Some(0.005),
            r_squared: Some(0.9995),
            integral: Some(3.0),
        }),
        assigned_resonance_ids: Vec::new(),
        notes: "Strongly coupled ABX multiplet".to_string(),
    })
    .unwrap();
    ev.add_observation(SpectralObservation {
        id: "obs_hsqc_h2".to_string(),
        experiment: ExperimentKind::Hsqc,
        experiment_label: "1H-13C HSQC".to_string(),
        anchor: SpectralAnchor::CrossPeak2D {
            f2_ppm: 3.545,
            f1_ppm: 42.4,
            f2_tol_ppm: 0.03,
            f1_tol_ppm: 0.4,
        },
        referencing: None,
        fit_summary: None,
        assigned_resonance_ids: Vec::new(),
        notes: "Methine CH correlation".to_string(),
    })
    .unwrap();
    ev.add_observation(SpectralObservation {
        id: "obs_cosy_3a_2".to_string(),
        experiment: ExperimentKind::Cosy,
        experiment_label: "1H-1H COSY".to_string(),
        anchor: SpectralAnchor::CrossPeak2D {
            f2_ppm: 3.685,
            f1_ppm: 3.545,
            f2_tol_ppm: 0.04,
            f1_tol_ppm: 0.04,
        },
        referencing: None,
        fit_summary: None,
        assigned_resonance_ids: Vec::new(),
        notes: "Vicinal 3J H3a-H2".to_string(),
    })
    .unwrap();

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
        label: "H2 (3.545 ppm)".to_string(),
        nucleus: EvidenceNucleus::H1,
        shift_ppm: 3.545,
        sd_ppm: Some(0.01),
        observation_ids: vec![
            "obs_1h_abx".to_string(),
            "obs_hsqc_h2".to_string(),
            "obs_cosy_3a_2".to_string(),
        ],
    })
    .unwrap();
    ev.add_resonance(ResonanceEntity {
        id: "res_h3a".to_string(),
        label: "H3a (3.685 ppm)".to_string(),
        nucleus: EvidenceNucleus::H1,
        shift_ppm: 3.685,
        sd_ppm: Some(0.01),
        observation_ids: vec!["obs_1h_abx".to_string(), "obs_cosy_3a_2".to_string()],
    })
    .unwrap();
    ev.add_resonance(ResonanceEntity {
        id: "res_h3b".to_string(),
        label: "H3b (3.620 ppm)".to_string(),
        nucleus: EvidenceNucleus::H1,
        shift_ppm: 3.620,
        sd_ppm: Some(0.01),
        observation_ids: vec!["obs_1h_abx".to_string()],
    })
    .unwrap();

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

    ev
}

#[test]
fn cli_nmr1d_dossier_from_evidence_qm_fit_spec_and_smiles_e2e() {
    let tmp = ScopedTempDir::new("evidence_e2e");
    let field_mhz = 400.0;

    // 1. Produce a genuine `ferric nmr1d qm-fit --json-out` output for an ABC multiplet
    let true_sys = QmSpinSystem {
        spins: vec![
            QmSpin::new("H3a", 3.685),
            QmSpin::new("H3b", 3.620),
            QmSpin::new("H2", 3.545),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, -12.40),
            QmCoupling::new(0, 2, 5.80),
            QmCoupling::new(1, 2, 9.60),
        ],
        field_mhz,
    };
    let true_ls = QmLineshapeConfig {
        fwhm_hz: 1.30,
        gaussian_fraction: 0.15,
        scale: 110.0,
        baseline_offset: 0.0,
        baseline_slope: 0.0,
    };
    let tr = simulate_qm_transitions(&true_sys, 1e-7).expect("simulate ABC");
    let n_local = 360usize;
    let local_ppm: Vec<f64> = (0..n_local)
        .map(|i| 3.84 - (i as f64 / (n_local - 1) as f64) * 0.44)
        .collect();
    let local_obs = evaluate_qm_spectrum(&local_ppm, &tr, field_mhz, &true_ls);

    let qm_bundle_path = tmp.path.join("abc_qm_input.json");
    let qm_bundle = json!({
        "name": "H3a/H3b/H2 ABX Multiplet",
        "ppm_grid": local_ppm,
        "observed": local_obs,
        "field_mhz": field_mhz,
        "spin_system": {
            "spins": [
                {"label": "H3a", "shift_ppm": 3.690},
                {"label": "H3b", "shift_ppm": 3.615},
                {"label": "H2", "shift_ppm": 3.550}
            ],
            "couplings": [
                {"spin_i": 0, "spin_j": 1, "j_hz": 11.40},
                {"spin_i": 0, "spin_j": 2, "j_hz": 6.30},
                {"spin_i": 1, "spin_j": 2, "j_hz": 9.10}
            ]
        },
        "lineshape": {
            "fwhm_hz": 1.35,
            "gaussian_fraction": 0.15
        }
    });
    fs::write(
        &qm_bundle_path,
        serde_json::to_string(&qm_bundle).expect("serialize qm bundle"),
    )
    .expect("write qm bundle");

    let qm_fit_json = tmp.path.join("abx_fit.json");
    let qm_out = Command::new(ferric_bin())
        .args([
            "nmr1d",
            "qm-fit",
            "--in",
            qm_bundle_path.to_str().expect("utf8"),
            "--try-sign-flips",
            "--json-out",
            qm_fit_json.to_str().expect("utf8"),
        ])
        .output()
        .expect("run qm-fit");
    assert!(
        qm_out.status.success(),
        "qm-fit failed: {}",
        String::from_utf8_lossy(&qm_out.stderr)
    );

    // 2. Write a full 1D spectrum TSV containing fitted model + unmodeled impurity at 2.10 ppm
    let n_full = 800usize;
    let full_ppm: Vec<f64> = (0..n_full)
        .map(|i| 4.80 - (i as f64 / (n_full - 1) as f64) * 4.00)
        .collect();
    let full_fitted = evaluate_qm_spectrum(&full_ppm, &tr, field_mhz, &true_ls);
    let mut tsv = String::from("# name=abx_1h_full; nucleus=1H; obs_mhz=400.0; solvent=CDCl3\nppm\treal\tfitted\tresidual\n");
    for (&p, &fit_v) in full_ppm.iter().zip(full_fitted.iter()) {
        let d_imp = ((p - 2.10) * field_mhz) / 0.85;
        let imp_sig = 42.0 / (1.0 + d_imp * d_imp);
        let obs_v = fit_v + imp_sig;
        let res_v = fit_v - obs_v;
        tsv.push_str(&format!("{p:.6}\t{obs_v:.8e}\t{fit_v:.8e}\t{res_v:.8e}\n"));
    }
    let spec_tsv = tmp.path.join("full_1h.tsv");
    fs::write(&spec_tsv, tsv).expect("write spec TSV");

    // 3. Write EvidenceGraph JSON
    let ev = build_abx_evidence_graph();
    let ev_path = tmp.path.join("evidence.json");
    fs::write(
        &ev_path,
        ev.to_json_pretty().expect("serialize evidence graph"),
    )
    .expect("write evidence JSON");

    // 4. Run `ferric nmr1d dossier` producing HTML + PDF + canonical AssignmentDossierInput JSON
    let html_path = tmp.path.join("dossier.html");
    let pdf_path = tmp.path.join("dossier.pdf");
    let json_path = tmp.path.join("dossier.json");

    let dossier_out = Command::new(ferric_bin())
        .args([
            "nmr1d",
            "dossier",
            "--evidence",
            ev_path.to_str().expect("utf8"),
            "--spec",
            spec_tsv.to_str().expect("utf8"),
            "--smiles",
            "CC(CCl)C(=O)O",
            "--multiplets",
            qm_fit_json.to_str().expect("utf8"),
            "--title",
            "CLI Dossier: 3-Chloro-2-methylpropanoic Acid",
            "--solvent",
            "CDCl3",
            "--mhz",
            "400.0",
            "--html",
            html_path.to_str().expect("utf8"),
            "--pdf",
            pdf_path.to_str().expect("utf8"),
            "--json-out",
            json_path.to_str().expect("utf8"),
        ])
        .output()
        .expect("run ferric nmr1d dossier");
    let stdout = String::from_utf8_lossy(&dossier_out.stdout);
    let stderr = String::from_utf8_lossy(&dossier_out.stderr);
    assert!(
        dossier_out.status.success(),
        "ferric nmr1d dossier failed:\nstdout: {stdout}\nstderr: {stderr}"
    );
    assert!(stdout.contains("nmr1d dossier:"));
    assert!(stdout.contains("multiplets=1"));
    assert!(stdout.contains("residuals=1"));

    // Verify self-contained zero-CDN HTML
    let html = fs::read_to_string(&html_path).expect("read dossier.html");
    verify_zero_cdn_html(&html);
    assert!(html.contains("CLI Dossier: 3-Chloro-2-methylpropanoic Acid"));
    assert!(html.contains("id=\"dossier-structure-svg\""));
    assert!(html.contains("id=\"dossier-spec1d-svg\""));
    assert!(html.contains("id=\"dossier-corr2d-hetero-svg\""));
    assert!(html.contains("id=\"dossier-corr2d-homo-svg\""));
    assert!(html.contains("-12.40"));
    assert!(html.contains("SWAP SET"));
    assert!(html.contains("EXACT"));
    assert!(html.contains("res_win_1"));
    assert!(html.contains("CDCl3"));

    // Verify %PDF-1.4 vector PDF
    let pdf = fs::read(&pdf_path).expect("read dossier.pdf");
    let n_pages = verify_pdf_14_structure(&pdf);
    assert!(
        n_pages >= 3,
        "expected >= 3 dossier PDF pages, got {n_pages}"
    );
    let pdf_text = String::from_utf8_lossy(&pdf);
    assert!(pdf_text.contains("GRAPH VALIDATED"));
    assert!(pdf_text.contains("SWAP SETS: 1"));
    assert!(pdf_text.contains("RESIDUAL WARN:"));
    assert!(pdf_text.contains("-12.40"));

    // Verify JSON round-trip and --in ingestion
    let json_txt = fs::read_to_string(&json_path).expect("read dossier.json");
    let parsed = AssignmentDossierInput::from_json_str(&json_txt)
        .expect("serialized dossier.json must validate");
    assert_eq!(parsed.schema_version, DOSSIER_SCHEMA_VERSION);
    assert_eq!(parsed.spectra_1d.len(), 1);
    assert_eq!(parsed.multiplets.len(), 1);
    assert_eq!(parsed.unassigned_residuals.len(), 1);
    assert!(parsed.molecule.is_some());

    let rt_html = tmp.path.join("roundtrip.html");
    let rt_pdf = tmp.path.join("roundtrip.pdf");
    let rt_out = Command::new(ferric_bin())
        .args([
            "nmr1d",
            "dossier",
            "--in",
            json_path.to_str().expect("utf8"),
            "--html",
            rt_html.to_str().expect("utf8"),
            "--pdf",
            rt_pdf.to_str().expect("utf8"),
        ])
        .output()
        .expect("run nmr1d dossier --in");
    assert!(
        rt_out.status.success(),
        "dossier --in failed: {}",
        String::from_utf8_lossy(&rt_out.stderr)
    );
    let rt_html_str = fs::read_to_string(&rt_html).expect("read roundtrip.html");
    verify_zero_cdn_html(&rt_html_str);
    assert!(rt_html_str.contains("-12.40"));
    let rt_pdf_bytes = fs::read(&rt_pdf).expect("read roundtrip.pdf");
    verify_pdf_14_structure(&rt_pdf_bytes);
}

#[test]
fn cli_nmr1d_dossier_mol_jcamp_and_json_spectrum_inputs() {
    let tmp = ScopedTempDir::new("mol_jdx_json");

    let mut mol = parse_smiles("CC(=O)Oc1ccccc1C(=O)O").expect("aspirin SMILES");
    clean_2d(&mut mol);
    let mol_path = tmp.path.join("aspirin.mol");
    fs::write(
        &mol_path,
        write_mol_v2000(&mol).expect("serialize V2000 mol"),
    )
    .expect("write V2000 mol");

    let jcamp = JcampSpectrum1d {
        title: "aspirin_1h".to_string(),
        kind: SpectrumKind::Nmr,
        nucleus: Some("1H".to_string()),
        mhz: Some(500.0),
        solvent: Some("CDCl3".to_string()),
        x_unit: "PPM".to_string(),
        y_unit: "ARBITRARY UNITS".to_string(),
        first_x: 9.0,
        last_x: 1.0,
        y: (0..401)
            .map(|i| {
                let ppm = 9.0 - 0.02 * (i as f64);
                let d = (ppm - 2.35) / 0.015;
                100.0 / (1.0 + d * d)
            })
            .collect(),
        xs: None,
        sticks: false,
        peaks: None,
        integral: None,
    };
    let jdx_path = tmp.path.join("aspirin.jdx");
    let jdx_txt = write_jcamp_nmr(&jcamp, JcampCompression::Affn);
    fs::write(&jdx_path, jdx_txt).expect("write jdx");

    let axis_c13 = AxisPpm::from_bounds("13C", 128, 180.0, 20.0, 125.7);
    let mut c13_spec = Spectrum1D::new(
        "aspirin_13c",
        Experiment1DKind::Carbon13Decoupled,
        axis_c13,
        vec![1.0; 128],
        None,
    );
    c13_spec.solvent = Some("CDCl3".to_string());
    let c13_json_path = tmp.path.join("aspirin_13c.json");
    fs::write(
        &c13_json_path,
        serde_json::to_string(&c13_spec).expect("serialize 13C"),
    )
    .expect("write 13C json");

    // Synthetic Bruker pdata/1 directory
    let pdata_n = 128usize;
    let pdir = tmp.path.join("bruker_1h").join("pdata").join("1");
    fs::create_dir_all(&pdir).expect("create pdata/1");
    let procs_txt = format!(
        "##TITLE= Parameter file\n##$SI= {pdata_n}\n##$OFFSET= 10.0\n##$SW_p= 4000.0\n##$SF= 400.0\n##$NC_proc= -4\n##$BYTORDP= 0\n##$DTYPP= 0\n##END=\n"
    );
    fs::write(pdir.join("procs"), procs_txt).expect("write procs");
    let mut bytes_1r = Vec::with_capacity(pdata_n * 4);
    for idx in 0..pdata_n {
        let ppm = 10.0 - (idx as f64 / (pdata_n - 1) as f64) * 10.0;
        let d = (ppm - 7.26) / 0.05;
        let val = (1000.0 / (1.0 + d * d)).round() as i32;
        bytes_1r.extend_from_slice(&val.to_le_bytes());
    }
    fs::write(pdir.join("1r"), bytes_1r).expect("write 1r");

    let ev = EvidenceGraph::new(Some("Aspirin".to_string()), None);
    let ev_path = tmp.path.join("aspirin_ev.json");
    fs::write(&ev_path, ev.to_json_pretty().expect("serialize ev")).expect("write ev");

    let out_html = tmp.path.join("aspirin.html");
    let out_pdf = tmp.path.join("aspirin.pdf");
    let out_json = tmp.path.join("aspirin_dossier.json");

    let out = Command::new(ferric_bin())
        .args([
            "nmr1d",
            "dossier",
            "--evidence",
            ev_path.to_str().expect("utf8"),
            "--spec",
            jdx_path.to_str().expect("utf8"),
            "--spec",
            c13_json_path.to_str().expect("utf8"),
            "--spec",
            pdir.to_str().expect("utf8"),
            "--mol",
            mol_path.to_str().expect("utf8"),
            "--html",
            out_html.to_str().expect("utf8"),
            "--pdf",
            out_pdf.to_str().expect("utf8"),
            "--json-out",
            out_json.to_str().expect("utf8"),
        ])
        .output()
        .expect("run dossier with mol + jdx + json + pdata spec");
    assert!(
        out.status.success(),
        "dossier failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let html = fs::read_to_string(&out_html).expect("read aspirin.html");
    verify_zero_cdn_html(&html);
    assert!(html.contains("Assignment Dossier: Aspirin"));
    assert!(html.contains("id=\"dossier-structure-svg\""));

    let pdf = fs::read(&out_pdf).expect("read aspirin.pdf");
    verify_pdf_14_structure(&pdf);

    let dossier = AssignmentDossierInput::from_json_str(
        &fs::read_to_string(&out_json).expect("read aspirin dossier json"),
    )
    .expect("validate aspirin dossier");
    assert_eq!(dossier.spectra_1d.len(), 3);
}

#[test]
fn cli_nmr1d_dossier_help_and_fail_closed_validation() {
    let help = Command::new(ferric_bin())
        .args(["nmr1d", "--help"])
        .output()
        .expect("run nmr1d --help");
    assert!(help.status.success());
    let help_text = String::from_utf8_lossy(&help.stdout);
    assert!(help_text.contains("ferric nmr1d dossier"));
    assert!(help_text.contains("--evidence"));
    assert!(help_text.contains("--multiplets"));
    assert!(help_text.contains("--html"));
    assert!(help_text.contains("--pdf"));

    let top_help = Command::new(ferric_bin())
        .arg("--help")
        .output()
        .expect("run --help");
    assert!(top_help.status.success());
    assert!(String::from_utf8_lossy(&top_help.stdout).contains("dossier"));

    let tmp = ScopedTempDir::new("fail_closed");
    let ev_path = tmp.path.join("ev.json");
    fs::write(
        &ev_path,
        EvidenceGraph::default().to_json_pretty().expect("ev json"),
    )
    .expect("write ev.json");

    let empty_dossier_path = tmp.path.join("empty_dossier.json");
    fs::write(
        &empty_dossier_path,
        AssignmentDossierInput::new("Empty", EvidenceGraph::default())
            .to_json_pretty()
            .expect("empty dossier"),
    )
    .expect("write empty_dossier.json");

    // 1. Missing --in / --evidence
    let no_input = Command::new(ferric_bin())
        .args(["nmr1d", "dossier", "--html", "unused.html"])
        .output()
        .expect("run missing input");
    assert!(!no_input.status.success());

    // 2. Both --in and --evidence
    let both_inputs = Command::new(ferric_bin())
        .args([
            "nmr1d",
            "dossier",
            "--in",
            empty_dossier_path.to_str().expect("utf8"),
            "--evidence",
            ev_path.to_str().expect("utf8"),
            "--html",
            "unused.html",
        ])
        .output()
        .expect("run both inputs");
    assert!(!both_inputs.status.success());

    // 3. Both --mol and --smiles
    let both_mol = Command::new(ferric_bin())
        .args([
            "nmr1d",
            "dossier",
            "--evidence",
            ev_path.to_str().expect("utf8"),
            "--mol",
            "unused.mol",
            "--smiles",
            "CCO",
            "--html",
            "unused.html",
        ])
        .output()
        .expect("run both mol and smiles");
    assert!(!both_mol.status.success());

    // 4. Missing any output flag
    let no_out = Command::new(ferric_bin())
        .args([
            "nmr1d",
            "dossier",
            "--evidence",
            ev_path.to_str().expect("utf8"),
        ])
        .output()
        .expect("run missing output");
    assert!(!no_out.status.success());

    // 5. Invalid --mhz
    let bad_mhz = Command::new(ferric_bin())
        .args([
            "nmr1d",
            "dossier",
            "--evidence",
            ev_path.to_str().expect("utf8"),
            "--mhz",
            "-400",
            "--html",
            "unused.html",
        ])
        .output()
        .expect("run bad mhz");
    assert!(!bad_mhz.status.success());

    // 6. Invalid dossier JSON (mismatched spectrum ppm vs observed lengths)
    let bad_spec_len_path = tmp.path.join("bad_spec_len.json");
    let bad_spec_len = json!({
        "schema_version": DOSSIER_SCHEMA_VERSION,
        "title": "Bad Spectrum",
        "evidence": EvidenceGraph::default(),
        "spectra_1d": [{
            "id": "s1",
            "label": "Bad",
            "nucleus": "1H",
            "ppm": [1.0, 2.0, 3.0],
            "observed": [0.1, 0.2]
        }]
    });
    fs::write(
        &bad_spec_len_path,
        serde_json::to_string(&bad_spec_len).expect("bad spec json"),
    )
    .expect("write bad_spec_len.json");
    let bad_spec_out = Command::new(ferric_bin())
        .args([
            "nmr1d",
            "dossier",
            "--in",
            bad_spec_len_path.to_str().expect("utf8"),
            "--html",
            tmp.path
                .join("should_not_exist.html")
                .to_str()
                .expect("utf8"),
        ])
        .output()
        .expect("run bad spec len");
    assert!(!bad_spec_out.status.success());
    assert!(!tmp.path.join("should_not_exist.html").exists());

    // 7. Invalid EvidenceGraph JSON (dangling link target)
    let bad_ev_path = tmp.path.join("bad_ev.json");
    let bad_ev = json!({
        "schema_version": "ferric.evidence_graph.v1",
        "structure_label": null,
        "canonical_smiles": null,
        "observations": [],
        "resonances": [],
        "targets": [],
        "links": [{
            "id": "lnk_bad",
            "resonance_id": "missing_res",
            "target_id": "missing_tgt",
            "mode": "Exact",
            "confidence": 0.9,
            "locked": false,
            "rationale": "dangling"
        }],
        "alternative_sets": []
    });
    fs::write(
        &bad_ev_path,
        serde_json::to_string(&bad_ev).expect("bad ev json"),
    )
    .expect("write bad_ev.json");
    let bad_ev_out = Command::new(ferric_bin())
        .args([
            "nmr1d",
            "dossier",
            "--evidence",
            bad_ev_path.to_str().expect("utf8"),
            "--pdf",
            tmp.path
                .join("should_not_exist.pdf")
                .to_str()
                .expect("utf8"),
        ])
        .output()
        .expect("run bad evidence");
    assert!(!bad_ev_out.status.success());
    assert!(!tmp.path.join("should_not_exist.pdf").exists());

    // 8. Invalid SMILES rejected
    let bad_smi = Command::new(ferric_bin())
        .args([
            "nmr1d",
            "dossier",
            "--evidence",
            ev_path.to_str().expect("utf8"),
            "--smiles",
            "C(unclosed",
            "--html",
            tmp.path.join("bad_smi.html").to_str().expect("utf8"),
        ])
        .output()
        .expect("run bad smiles");
    assert!(!bad_smi.status.success());
    assert!(!tmp.path.join("bad_smi.html").exists());
}
