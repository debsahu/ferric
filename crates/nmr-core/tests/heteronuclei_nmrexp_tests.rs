//! Integration tests for Phase 35 `T35.5` (`heteronuclei_nmrexp`):
//! - Literature `19F`, `31P`, `11B`, `29Si` chemical-shift & *J*-coupling predictors.
//! - Lazy SHA-256-verified `NMREXP-V1` neural head loader (fail-closed checks).
//! - Deterministic Kuhn–Munkres / Hungarian unassigned-peak matcher.

use nmr_core::chem_analyt::heteronuclei_nmrexp::{
    count_predictions_by_nucleus, load_nmrexp_bundle_lazy, load_nmrexp_bundle_lazy_from_cache_dir,
    match_unassigned_peaks_hungarian, nmrexp_lazy_bundle_spec, predict_all_heteronucleus_shifts,
    predict_heteronucleus_shifts, predict_heteronucleus_shifts_from_smiles,
    predict_heteronucleus_shifts_rule_based, HeteroNucleus, HeteroNucleusError,
    HeteroShiftPrediction, HungarianMatchConfig, NmrExpHeadBundle, PeakSitePrediction,
    UnassignedPeak, NMREXP_BUNDLE_FORMAT_V1, NMREXP_CANONICAL_LICENSE, NMREXP_SOURCE_DOI,
};
use nmr_core::chem_analyt::nmr_predict::{predict_nmr, NmrNucleus};
use nmr_core::chem_analyt::{AnalytAtom, AnalytBond, AnalytMol};
use nmr_core::lazy_model_loader::{LazyModelKind, LazyModelRegistry};
use nmr_core::torsion_db::sha256_hex;

fn predict_rule_from_smiles(
    smiles: &str,
    nucleus: HeteroNucleus,
) -> Result<Vec<HeteroShiftPrediction>, HeteroNucleusError> {
    let mol = AnalytMol::from_smiles(smiles).map_err(HeteroNucleusError::InvalidMolecule)?;
    predict_heteronucleus_shifts_rule_based(&mol, nucleus)
}

fn find_coupling<'a>(pred: &'a HeteroShiftPrediction, label: &str) -> &'a f64 {
    &pred
        .couplings
        .iter()
        .find(|c| c.label == label)
        .unwrap_or_else(|| {
            panic!(
                "missing coupling '{label}' on {} ({}); got {:?}",
                pred.nucleus, pred.environment_label, pred.couplings
            )
        })
        .j_hz
}

fn make_valid_trained_bundle(nucleus: HeteroNucleus) -> NmrExpHeadBundle {
    let mut bundle = NmrExpHeadBundle {
        format_version: NMREXP_BUNDLE_FORMAT_V1.to_string(),
        model_id: format!("nmrexp-{}-test", nucleus.as_str().to_ascii_lowercase()),
        nucleus,
        weights_trained: true,
        weights_provenance: "nmrexp-corpus-v1-trained-fold0".to_string(),
        license: NMREXP_CANONICAL_LICENSE.to_string(),
        source_doi: NMREXP_SOURCE_DOI.to_string(),
        sha256_payload: String::new(),
        shift_offset_ppm: 0.25,
        shift_scale: 1.0,
        layer_weights: vec![vec![0.1, -0.2, 0.3], vec![0.05]],
        corpus_entry_count: 1024,
        holdout_firewall_verified: true,
    };
    bundle.sha256_payload = bundle
        .compute_payload_sha256()
        .expect("compute valid payload sha256");
    bundle
}

#[test]
fn f19_shift_ranges_and_couplings() {
    // CF3 alkyl: ~-60..-80 ppm, 1J(C,F) in 160..=280 Hz, 3J(H,F) present.
    let cf3_alkyl = predict_rule_from_smiles("CC(F)(F)F", HeteroNucleus::F19).expect("CF3 alkyl");
    assert_eq!(cf3_alkyl.len(), 3);
    for p in &cf3_alkyl {
        assert!(
            (-80.0..=-60.0).contains(&p.shift_ppm),
            "CF3 alkyl shift out of range: {}",
            p.shift_ppm
        );
        let j_cf = *find_coupling(p, "1J(C,F)");
        assert!((160.0..=280.0).contains(&j_cf));
        let j_3hf = *find_coupling(p, "3J(H,F)");
        assert!(j_3hf > 0.0);
    }

    // Ar-CF3: ~-62 ppm.
    let ar_cf3 = predict_rule_from_smiles("FC(F)(F)c1ccccc1", HeteroNucleus::F19).expect("Ar-CF3");
    assert_eq!(ar_cf3.len(), 3);
    assert!((-66.0..=-58.0).contains(&ar_cf3[0].shift_ppm));
    assert_eq!(ar_cf3[0].environment_label, "Ar-CF3");
    assert!((160.0..=280.0).contains(find_coupling(&ar_cf3[0], "1J(C,F)")));

    // Ar-F (both lowercase aromatic and Kekule benzene representations).
    for smi in ["Fc1ccccc1", "FC1=CC=CC=C1"] {
        let ar_f = predict_rule_from_smiles(smi, HeteroNucleus::F19).expect("Ar-F");
        assert_eq!(ar_f.len(), 1);
        assert!(
            (-125.0..=-105.0).contains(&ar_f[0].shift_ppm),
            "Ar-F shift out of range for {smi}: {}",
            ar_f[0].shift_ppm
        );
        assert_eq!(ar_f[0].environment_label, "Ar-F");
        assert!((160.0..=280.0).contains(find_coupling(&ar_f[0], "1J(C,F)")));
        assert!(*find_coupling(&ar_f[0], "3J(H,F)") > 0.0);
    }

    // Acyl and sulfonyl fluorides: ~+15..+65 ppm.
    let acyl_f = predict_rule_from_smiles("CC(=O)F", HeteroNucleus::F19).expect("acyl-F");
    assert_eq!(acyl_f.len(), 1);
    assert!((15.0..=65.0).contains(&acyl_f[0].shift_ppm));
    assert!((160.0..=280.0).contains(find_coupling(&acyl_f[0], "1J(C,F)")));

    let sulfonyl_f =
        predict_rule_from_smiles("CS(=O)(=O)F", HeteroNucleus::F19).expect("sulfonyl-F");
    assert_eq!(sulfonyl_f.len(), 1);
    assert!((15.0..=65.0).contains(&sulfonyl_f[0].shift_ppm));

    // Aliphatic CH2F / CHF / CF2: ~-110..-230 ppm with 2J(H,F) / 3J(H,F).
    for (smi, expect_label) in [("CCF", "CH2F"), ("CC(F)C", "CHF"), ("CC(F)(F)C", "CF2")] {
        let preds = predict_rule_from_smiles(smi, HeteroNucleus::F19).expect(smi);
        assert!(!preds.is_empty());
        assert_eq!(preds[0].environment_label, expect_label);
        assert!(
            (-230.0..=-110.0).contains(&preds[0].shift_ppm),
            "{smi} shift out of range: {}",
            preds[0].shift_ppm
        );
        assert!((160.0..=280.0).contains(find_coupling(&preds[0], "1J(C,F)")));
        if expect_label != "CF2" {
            assert!(*find_coupling(&preds[0], "2J(H,F)") > 30.0);
        }
        assert!(*find_coupling(&preds[0], "3J(H,F)") > 5.0);
    }

    // PF6- fluorine doublet with 1J(P,F) ≈ 710 Hz.
    let pf6_f =
        predict_rule_from_smiles("F[P-](F)(F)(F)(F)F", HeteroNucleus::F19).expect("PF6- 19F");
    assert_eq!(pf6_f.len(), 6);
    assert!((*find_coupling(&pf6_f[0], "1J(P,F)") - 710.0).abs() < 1e-6);
    assert_eq!(pf6_f[0].multiplicity, "d");
}

#[test]
fn p31_shift_ranges_and_couplings() {
    // Phosphine PR3 / PPh3: ~-60..+10 ppm.
    let pph3 = predict_rule_from_smiles("c1ccc(P(c2ccccc2)c2ccccc2)cc1", HeteroNucleus::P31)
        .expect("PPh3");
    assert_eq!(pph3.len(), 1);
    assert!((-60.0..=10.0).contains(&pph3[0].shift_ppm));
    assert_eq!(pph3[0].environment_label, "PPh3");

    let pme3 = predict_rule_from_smiles("CP(C)C", HeteroNucleus::P31).expect("PMe3");
    assert!((-60.0..=10.0).contains(&pme3[0].shift_ppm));

    // Phosphine oxide R3P=O: ~+25..+55 ppm.
    let p_ox = predict_rule_from_smiles("O=P(C)(C)C", HeteroNucleus::P31).expect("Me3P=O");
    assert!((25.0..=55.0).contains(&p_ox[0].shift_ppm));
    assert_eq!(p_ox[0].environment_label, "R3P=O");

    let ph3po = predict_rule_from_smiles("O=P(c1ccccc1)(c1ccccc1)c1ccccc1", HeteroNucleus::P31)
        .expect("Ph3P=O");
    assert!((25.0..=55.0).contains(&ph3po[0].shift_ppm));

    // Phosphate ester PO4R3: ~-5..+5 ppm.
    let po4 = predict_rule_from_smiles("COP(=O)(OC)OC", HeteroNucleus::P31).expect("PO4Me3");
    assert!((-5.0..=5.0).contains(&po4[0].shift_ppm));
    assert_eq!(po4[0].environment_label, "PO4R3");

    // Phosphonate: ~+15..+35 ppm.
    let phos = predict_rule_from_smiles("CP(=O)(OC)OC", HeteroNucleus::P31).expect("phosphonate");
    assert!((15.0..=35.0).contains(&phos[0].shift_ppm));
    assert_eq!(phos[0].environment_label, "phosphonate");

    // Phosphite P(OR)3: ~+130..+150 ppm.
    let phosphite = predict_rule_from_smiles("COP(OC)OC", HeteroNucleus::P31).expect("phosphite");
    assert!((130.0..=150.0).contains(&phosphite[0].shift_ppm));
    assert_eq!(phosphite[0].environment_label, "P(OR)3");

    // PF6-: ~-144 ppm, 1J(P,F) ≈ 710 Hz, septet.
    let pf6 = predict_rule_from_smiles("F[P-](F)(F)(F)(F)F", HeteroNucleus::P31).expect("PF6-");
    assert!((-148.0..=-140.0).contains(&pf6[0].shift_ppm));
    assert!((*find_coupling(&pf6[0], "1J(P,F)") - 710.0).abs() < 1e-6);
    assert_eq!(pf6[0].multiplicity, "sept");

    // 1J(P,H) in 200..=700 Hz for P(III)-H and P(V)-H.
    let r2ph = predict_rule_from_smiles("CPC", HeteroNucleus::P31).expect("Me2PH");
    assert!((200.0..=700.0).contains(find_coupling(&r2ph[0], "1J(P,H)")));

    let h_phos = predict_rule_from_smiles("O=P(OC)OC", HeteroNucleus::P31).expect("H-phosphonate");
    assert!((200.0..=700.0).contains(find_coupling(&h_phos[0], "1J(P,H)")));
}

#[test]
fn b11_and_si29_shift_ranges_and_couplings() {
    // 11B: boronic acid, boronate ester, BF3, BF4-, BH4-.
    let ba = predict_rule_from_smiles("OB(O)c1ccccc1", HeteroNucleus::B11).expect("PhB(OH)2");
    assert!((25.0..=35.0).contains(&ba[0].shift_ppm));
    assert_eq!(ba[0].environment_label, "RB(OH)2");

    let be = predict_rule_from_smiles("COB(OC)c1ccccc1", HeteroNucleus::B11).expect("PhB(OMe)2");
    assert!((28.0..=35.0).contains(&be[0].shift_ppm));
    assert_eq!(be[0].environment_label, "RB(OR)2");

    let bf3 = predict_rule_from_smiles("FB(F)F", HeteroNucleus::B11).expect("BF3");
    assert!(bf3[0].shift_ppm.abs() <= 5.0);

    let bf4 = predict_rule_from_smiles("F[B-](F)(F)F", HeteroNucleus::B11).expect("BF4-");
    assert!((-4.0..=1.0).contains(&bf4[0].shift_ppm));
    assert_eq!(bf4[0].environment_label, "BF4-");

    let bh4 = predict_rule_from_smiles("[BH4-]", HeteroNucleus::B11).expect("BH4-");
    assert!((-42.0..=-38.0).contains(&bh4[0].shift_ppm));
    assert!((*find_coupling(&bh4[0], "1J(B,H)") - 80.0).abs() <= 5.0);
    assert_eq!(bh4[0].multiplicity, "quint");

    // 29Si: SiMe4, trialkylsilyl, silyl ether, siloxane, Si(OR)4.
    let tms = predict_rule_from_smiles("C[Si](C)(C)C", HeteroNucleus::Si29).expect("SiMe4");
    assert!(tms[0].shift_ppm.abs() < 1e-6);
    assert!(*find_coupling(&tms[0], "1J(Si,C)") > 40.0);
    assert!(*find_coupling(&tms[0], "2J(Si,H)") > 4.0);

    let r3si = predict_rule_from_smiles("CC[Si](C)(C)C", HeteroNucleus::Si29).expect("EtSiMe3");
    assert!((0.0..=15.0).contains(&r3si[0].shift_ppm));

    let silyl_ether =
        predict_rule_from_smiles("C[Si](C)(C)OC", HeteroNucleus::Si29).expect("R3Si-O");
    assert!((10.0..=25.0).contains(&silyl_ether[0].shift_ppm));
    assert_eq!(silyl_ether[0].environment_label, "R3Si-O");

    let siloxane = predict_rule_from_smiles("CO[Si](C)(C)OC", HeteroNucleus::Si29).expect("R2SiO2");
    assert!((-25.0..=-15.0).contains(&siloxane[0].shift_ppm));
    assert_eq!(siloxane[0].environment_label, "R2SiO2");

    let ortho_sil =
        predict_rule_from_smiles("CO[Si](OC)(OC)OC", HeteroNucleus::Si29).expect("Si(OR)4");
    assert!((-110.0..=-80.0).contains(&ortho_sil[0].shift_ppm));
    assert_eq!(ortho_sil[0].environment_label, "Si(OR)4");

    // 29Si silyl-alkyne, silacycle, and disilane environments.
    let silyl_alkyne = predict_rule_from_smiles("C[Si](C)(C)C#Cc1ccccc1", HeteroNucleus::Si29)
        .expect("silyl-alkyne");
    assert_eq!(silyl_alkyne[0].environment_label, "R3Si-alkyne");
    assert!((-24.0..=-12.0).contains(&silyl_alkyne[0].shift_ppm));

    let silacycle =
        predict_rule_from_smiles("C[Si]1(C)CCCC1", HeteroNucleus::Si29).expect("silacycle");
    assert_eq!(silacycle[0].environment_label, "silacycle");
    assert!((-28.0..=-8.0).contains(&silacycle[0].shift_ppm));

    let disilane =
        predict_rule_from_smiles("C[Si](C)(C)[Si](C)(C)C", HeteroNucleus::Si29).expect("disilane");
    assert_eq!(disilane.len(), 2);
    assert_eq!(disilane[0].environment_label, "Si-Si");
    assert!((-26.0..=-14.0).contains(&disilane[0].shift_ppm));

    // Combined multi-nucleus prediction counts.
    let combo = AnalytMol::from_smiles("FC(F)(F)c1ccc(P(=O)(OC)OC)cc1").expect("combo mol");
    let all = predict_all_heteronucleus_shifts(&combo).expect("all heteronuclei");
    let counts = count_predictions_by_nucleus(&all);
    assert_eq!(counts.get(&HeteroNucleus::F19).copied(), Some(3));
    assert_eq!(counts.get(&HeteroNucleus::P31).copied(), Some(1));
    assert_eq!(counts.get(&HeteroNucleus::B11), None);
    assert_eq!(counts.get(&HeteroNucleus::Si29), None);
}

#[test]
fn predictor_rejects_empty_invalid_and_unsupported_inputs() {
    assert!(matches!(
        predict_heteronucleus_shifts(&AnalytMol::new(), HeteroNucleus::F19),
        Err(HeteroNucleusError::EmptyInput(_))
    ));
    assert!(matches!(
        predict_heteronucleus_shifts_from_smiles("   ", HeteroNucleus::P31),
        Err(HeteroNucleusError::EmptyInput(_))
    ));
    assert!(matches!(
        predict_heteronucleus_shifts_from_smiles("C((F", HeteroNucleus::F19),
        Err(HeteroNucleusError::InvalidMolecule(_))
    ));
    assert!(matches!(
        HeteroNucleus::parse("15N"),
        Err(HeteroNucleusError::UnsupportedNucleus(_))
    ));

    let mut bad_mol = AnalytMol::new();
    bad_mol.add_atom(AnalytAtom::new("F"));
    bad_mol.add_bond(AnalytBond::single(0, 9));
    assert!(matches!(
        predict_heteronucleus_shifts(&bad_mol, HeteroNucleus::F19),
        Err(HeteroNucleusError::InvalidMolecule(_))
    ));
}

#[test]
fn nmrexp_lazy_loader_enforces_integrity_nucleus_license_and_trained_gate() {
    let mut registry = LazyModelRegistry::new();
    assert_eq!(registry.loaded_bytes_total(), 0);

    let bundle = make_valid_trained_bundle(HeteroNucleus::F19);
    let bytes = serde_json::to_vec(&bundle).expect("serialize bundle");
    let digest = sha256_hex(&bytes);
    let spec = nmrexp_lazy_bundle_spec(
        &bundle.model_id,
        LazyModelKind::LegolasBackbone,
        "nmrexp_f19_v1.json",
        &digest,
        NMREXP_CANONICAL_LICENSE,
        "https://zenodo.org/records/17296666",
    );
    registry.register(spec);

    // 1. Valid trained bundle succeeds and caches.
    let loaded = load_nmrexp_bundle_lazy(
        &mut registry,
        &bundle.model_id,
        bytes.clone(),
        HeteroNucleus::F19,
        true,
    )
    .expect("valid trained bundle must load");
    assert_eq!(loaded.nucleus, HeteroNucleus::F19);
    assert!(registry.loaded_bytes_total() > 0);

    // 2. Wrong nucleus fails closed.
    let wrong_nuc = load_nmrexp_bundle_lazy(
        &mut registry,
        &bundle.model_id,
        bytes.clone(),
        HeteroNucleus::P31,
        true,
    );
    assert!(matches!(
        wrong_nuc,
        Err(HeteroNucleusError::WrongNucleus {
            expected: HeteroNucleus::P31,
            actual: HeteroNucleus::F19,
        })
    ));

    // 3. Tampered bytes fail SHA-256 verification.
    let mut reg_tamper = LazyModelRegistry::new();
    let spec_tamper = nmrexp_lazy_bundle_spec(
        "tamper-id",
        LazyModelKind::LegolasBackbone,
        "tamper.json",
        &digest,
        NMREXP_CANONICAL_LICENSE,
        "https://zenodo.org/records/17296666",
    );
    reg_tamper.register(spec_tamper);
    let mut tampered = bytes.clone();
    tampered[0] ^= 0x01;
    assert!(matches!(
        load_nmrexp_bundle_lazy(
            &mut reg_tamper,
            "tamper-id",
            tampered,
            HeteroNucleus::F19,
            true,
        ),
        Err(HeteroNucleusError::LazyLoader(_))
    ));

    // 4. Tampered inner payload hash fails closed even when outer hash matches.
    let mut bad_inner = make_valid_trained_bundle(HeteroNucleus::B11);
    bad_inner.shift_offset_ppm = 99.0; // invalidates sha256_payload
    let bad_inner_bytes = serde_json::to_vec(&bad_inner).expect("serialize bad inner");
    let mut reg_inner = LazyModelRegistry::new();
    reg_inner.register(nmrexp_lazy_bundle_spec(
        "bad-inner",
        LazyModelKind::LegolasBackbone,
        "bad_inner.json",
        sha256_hex(&bad_inner_bytes),
        NMREXP_CANONICAL_LICENSE,
        "https://zenodo.org/records/17296666",
    ));
    assert!(matches!(
        load_nmrexp_bundle_lazy(
            &mut reg_inner,
            "bad-inner",
            bad_inner_bytes,
            HeteroNucleus::B11,
            true,
        ),
        Err(HeteroNucleusError::BundleFormat(_))
    ));

    // 5. Untrained weights_trained=false fails closed.
    let mut untrained = make_valid_trained_bundle(HeteroNucleus::Si29);
    untrained.weights_trained = false;
    untrained.sha256_payload = untrained
        .compute_payload_sha256()
        .expect("compute untrained payload hash");
    let untrained_bytes = serde_json::to_vec(&untrained).expect("serialize untrained");
    let mut reg_untrained = LazyModelRegistry::new();
    reg_untrained.register(nmrexp_lazy_bundle_spec(
        "untrained",
        LazyModelKind::LegolasBackbone,
        "untrained.json",
        sha256_hex(&untrained_bytes),
        NMREXP_CANONICAL_LICENSE,
        "https://zenodo.org/records/17296666",
    ));
    assert!(matches!(
        load_nmrexp_bundle_lazy(
            &mut reg_untrained,
            "untrained",
            untrained_bytes.clone(),
            HeteroNucleus::Si29,
            true,
        ),
        Err(HeteroNucleusError::UntrainedWeights(_))
    ));
    // Allowed only when explicitly opting out of require_trained for format inspection.
    assert!(load_nmrexp_bundle_lazy(
        &mut reg_untrained,
        "untrained",
        untrained_bytes,
        HeteroNucleus::Si29,
        false,
    )
    .is_ok());

    // 6. Non-CC-BY-4.0 license fails closed.
    let mut bad_lic = make_valid_trained_bundle(HeteroNucleus::P31);
    bad_lic.license = "CC-BY-NC-4.0".to_string();
    bad_lic.sha256_payload.clear();
    let bad_lic_bytes = serde_json::to_vec(&bad_lic).expect("serialize bad lic");
    let mut reg_lic = LazyModelRegistry::new();
    reg_lic.register(nmrexp_lazy_bundle_spec(
        "bad-lic",
        LazyModelKind::LegolasBackbone,
        "bad_lic.json",
        sha256_hex(&bad_lic_bytes),
        "CC-BY-NC-4.0",
        "https://zenodo.org/records/17296666",
    ));
    assert!(matches!(
        load_nmrexp_bundle_lazy(
            &mut reg_lic,
            "bad-lic",
            bad_lic_bytes,
            HeteroNucleus::P31,
            true,
        ),
        Err(HeteroNucleusError::BundleFormat(_))
    ));

    // 7. Missing file in cache directory fails closed.
    let empty_dir =
        std::env::temp_dir().join(format!("ferric_nmrexp_missing_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&empty_dir);
    std::fs::create_dir_all(&empty_dir).expect("create temp dir");
    let mut reg_missing = LazyModelRegistry::new();
    reg_missing.register(nmrexp_lazy_bundle_spec(
        "missing-file",
        LazyModelKind::LegolasBackbone,
        "does_not_exist.json",
        &digest,
        NMREXP_CANONICAL_LICENSE,
        "https://zenodo.org/records/17296666",
    ));
    assert!(matches!(
        load_nmrexp_bundle_lazy_from_cache_dir(
            &mut reg_missing,
            "missing-file",
            &empty_dir,
            HeteroNucleus::F19,
            true,
        ),
        Err(HeteroNucleusError::LazyLoader(_))
    ));
    let _ = std::fs::remove_dir_all(&empty_dir);
}

#[test]
fn hungarian_matcher_resolves_close_shifts_using_h_count_and_multiplicity() {
    // Two very close 13C sites (0.05 ppm apart); peak shifts are slightly swapped,
    // so H-count and multiplicity must break the swap cleanly.
    let sites = vec![
        PeakSitePrediction {
            site_id: "C_CH2".to_string(),
            nucleus: "13C".to_string(),
            shift_ppm: 40.00,
            sigma_ppm: 1.5,
            h_count: Some(2),
            multiplicity: Some("t".to_string()),
        },
        PeakSitePrediction {
            site_id: "C_CH3".to_string(),
            nucleus: "13C".to_string(),
            shift_ppm: 40.05,
            sigma_ppm: 1.5,
            h_count: Some(3),
            multiplicity: Some("q".to_string()),
        },
    ];
    let peaks = vec![
        UnassignedPeak {
            peak_id: "P_A".to_string(),
            nucleus: "13C".to_string(),
            shift_ppm: 40.04,
            h_count: Some(2),
            multiplicity: Some("triplet".to_string()),
        },
        UnassignedPeak {
            peak_id: "P_B".to_string(),
            nucleus: "13C".to_string(),
            shift_ppm: 39.99,
            h_count: Some(3),
            multiplicity: Some("quartet".to_string()),
        },
        // Out-of-tolerance decoy peak that must stay unmatched.
        UnassignedPeak {
            peak_id: "P_FAR".to_string(),
            nucleus: "13C".to_string(),
            shift_ppm: 120.0,
            h_count: Some(1),
            multiplicity: Some("d".to_string()),
        },
    ];

    let cfg = HungarianMatchConfig {
        shift_tolerance_ppm: 1.0,
        h_count_mismatch_penalty: 5.0,
        multiplicity_mismatch_penalty: 3.0,
        unmatched_site_penalty: 10.0,
        unmatched_peak_penalty: 10.0,
        require_h_count_match: false,
        require_multiplicity_match: false,
    };

    let res = match_unassigned_peaks_hungarian(&sites, &peaks, &cfg).expect("hungarian match");
    assert_eq!(res.assignments.len(), 2);
    assert_eq!(res.unmatched_sites.len(), 0);
    assert_eq!(res.unmatched_peaks, vec![2]);

    let by_site: std::collections::BTreeMap<_, _> = res
        .assignments
        .iter()
        .map(|a| (a.site_id.as_str(), a.peak_id.as_str()))
        .collect();
    assert_eq!(by_site.get("C_CH2").copied(), Some("P_A"));
    assert_eq!(by_site.get("C_CH3").copied(), Some("P_B"));
    assert!(res
        .assignments
        .iter()
        .all(|a| a.h_count_matched == Some(true)));
    assert!(res
        .assignments
        .iter()
        .all(|a| a.multiplicity_matched == Some(true)));

    // Strict permutation invariance when reversing both input slices.
    let sites_rev: Vec<_> = sites.iter().rev().cloned().collect();
    let peaks_rev: Vec<_> = peaks.iter().rev().cloned().collect();
    let res_rev =
        match_unassigned_peaks_hungarian(&sites_rev, &peaks_rev, &cfg).expect("rev match");
    let pairs: Vec<_> = res
        .assignments
        .iter()
        .map(|a| (&a.site_id, &a.peak_id))
        .collect();
    let pairs_rev: Vec<_> = res_rev
        .assignments
        .iter()
        .map(|a| (&a.site_id, &a.peak_id))
        .collect();
    assert_eq!(pairs, pairs_rev);
    assert!((res.total_cost - res_rev.total_cost).abs() < 1e-12);
}

#[test]
fn hungarian_matcher_penalties_hard_gates_and_nmr_predict_pseudo_labels() {
    // Hard H-count mismatch gate leaves site and peak unmatched with exact penalty accounting.
    let sites = vec![PeakSitePrediction {
        site_id: "S1".to_string(),
        nucleus: "19F".to_string(),
        shift_ppm: -62.5,
        sigma_ppm: 3.0,
        h_count: Some(0),
        multiplicity: Some("s".to_string()),
    }];
    let peaks = vec![
        UnassignedPeak {
            peak_id: "P1_WRONG_H".to_string(),
            nucleus: "19F".to_string(),
            shift_ppm: -62.5,
            h_count: Some(1),
            multiplicity: Some("s".to_string()),
        },
        UnassignedPeak {
            peak_id: "P2_WRONG_NUC".to_string(),
            nucleus: "31P".to_string(),
            shift_ppm: -62.5,
            h_count: Some(0),
            multiplicity: Some("s".to_string()),
        },
    ];
    let strict_cfg = HungarianMatchConfig {
        require_h_count_match: true,
        unmatched_site_penalty: 7.0,
        unmatched_peak_penalty: 3.0,
        ..HungarianMatchConfig::default()
    };
    let res = match_unassigned_peaks_hungarian(&sites, &peaks, &strict_cfg).expect("strict");
    assert!(res.assignments.is_empty());
    assert_eq!(res.unmatched_sites, vec![0]);
    assert_eq!(res.unmatched_peaks.len(), 2);
    assert!((res.total_cost - (7.0 + 2.0 * 3.0)).abs() < 1e-12);

    // Weakly-supervised 1H pseudo-labeling bootstrapped from nmr_predict on ethanol.
    let mol = AnalytMol::from_smiles("CCO").expect("ethanol");
    let h1_pred = predict_nmr(&mol, NmrNucleus::H1, None, None);
    let h1_signals = &h1_pred.signals;
    assert!(!h1_signals.is_empty());
    let h1_sites: Vec<_> = h1_signals
        .iter()
        .enumerate()
        .map(|(i, sig)| {
            PeakSitePrediction::from_nmr_signal(
                format!("H{i}"),
                NmrNucleus::H1,
                sig,
                Some(sig.nuclei as u8),
            )
        })
        .collect();
    let h1_peaks: Vec<_> = h1_signals
        .iter()
        .enumerate()
        .map(|(i, sig)| UnassignedPeak {
            peak_id: format!("EXP_H{i}"),
            nucleus: "1H".to_string(),
            shift_ppm: sig.shift_ppm + 0.04,
            h_count: Some(sig.nuclei as u8),
            multiplicity: Some(sig.multiplicity()),
        })
        .collect();
    let h1_cfg = HungarianMatchConfig {
        shift_tolerance_ppm: 0.5,
        ..HungarianMatchConfig::default()
    };
    let h1_match =
        match_unassigned_peaks_hungarian(&h1_sites, &h1_peaks, &h1_cfg).expect("1H match");
    assert_eq!(h1_match.assignments.len(), h1_sites.len());
    assert!(h1_match.unmatched_sites.is_empty());
    assert!(h1_match.unmatched_peaks.is_empty());

    // Invalid tolerance rejected cleanly.
    let bad_cfg = HungarianMatchConfig {
        shift_tolerance_ppm: f64::NAN,
        ..HungarianMatchConfig::default()
    };
    assert!(matches!(
        match_unassigned_peaks_hungarian(&h1_sites, &h1_peaks, &bad_cfg),
        Err(HeteroNucleusError::InvalidParameter(_))
    ));
}

#[test]
fn nmrexp_bundle_float_roundtrip_bit_exact_regression_b1() {
    // Regression test for R1 B1: without serde_json float_roundtrip, these three
    // exact floats and ~9.3% of random f64 weights drift by 1 ULP across JSON
    // serialization/deserialization, breaking the inner sha256_payload check.
    let mut state: u64 = 0x5EED_CAFE_B1D1_2345;
    let mut next_weight = || -> f64 {
        // Deterministic SplitMix64 generator mapping uniformly into [-100.0, 100.0].
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let u = (z >> 11) as f64 / ((1u64 << 53) as f64);
        u * 200.0 - 100.0
    };

    let mut layer0 = vec![10.301_689_147_949_219_f64];
    layer0.extend((0..128).map(|_| next_weight()));
    let layer1: Vec<f64> = (0..128).map(|_| next_weight()).collect();
    assert!(layer0.len() + layer1.len() >= 200);

    let mut bundle = NmrExpHeadBundle {
        format_version: NMREXP_BUNDLE_FORMAT_V1.to_string(),
        model_id: "nmrexp-f19-b1-roundtrip".to_string(),
        nucleus: HeteroNucleus::F19,
        weights_trained: true,
        weights_provenance: "nmrexp-b1-regression-trained".to_string(),
        license: NMREXP_CANONICAL_LICENSE.to_string(),
        source_doi: NMREXP_SOURCE_DOI.to_string(),
        sha256_payload: String::new(),
        shift_offset_ppm: 46.041_864_812_949_996_f64,
        shift_scale: 0.999_983_499_924_894_9_f64,
        layer_weights: vec![layer0, layer1],
        corpus_entry_count: 2048,
        holdout_firewall_verified: true,
    };
    let expected_inner = bundle
        .compute_payload_sha256()
        .expect("author-side payload sha256");
    bundle.sha256_payload = expected_inner.clone();

    let bytes = serde_json::to_vec(&bundle).expect("serialize B1 regression bundle");
    let outer_sha = sha256_hex(&bytes);

    let mut registry = LazyModelRegistry::new();
    registry.register(nmrexp_lazy_bundle_spec(
        &bundle.model_id,
        LazyModelKind::LegolasBackbone,
        "nmrexp_f19_b1.json",
        &outer_sha,
        NMREXP_CANONICAL_LICENSE,
        "https://zenodo.org/records/17296666",
    ));

    let loaded = load_nmrexp_bundle_lazy(
        &mut registry,
        &bundle.model_id,
        bytes,
        HeteroNucleus::F19,
        true,
    )
    .expect("unmodified signed B1 bundle must pass both outer and inner SHA-256 verification");

    assert_eq!(loaded.sha256_payload, expected_inner);
    assert_eq!(
        loaded.shift_offset_ppm.to_bits(),
        bundle.shift_offset_ppm.to_bits()
    );
    assert_eq!(loaded.shift_scale.to_bits(), bundle.shift_scale.to_bits());
    assert_eq!(loaded.layer_weights.len(), bundle.layer_weights.len());
    for (orig_layer, loaded_layer) in bundle.layer_weights.iter().zip(&loaded.layer_weights) {
        assert_eq!(orig_layer.len(), loaded_layer.len());
        for (&orig, &got) in orig_layer.iter().zip(loaded_layer.iter()) {
            assert_eq!(
                orig.to_bits(),
                got.to_bits(),
                "weight drifted across JSON round-trip: {orig:?} vs {got:?}"
            );
        }
    }
}

#[test]
fn embedded_hetero_gnn_v1_bundles_budget_sha256_and_inference() {
    use nmr_core::chem_analyt::heteronuclei_nmrexp::{
        embedded_hetero_gnn_bundle, embedded_hetero_gnn_total_bytes,
        predict_heteronucleus_shifts_in_solvent, NMREXP_GNN_SOURCE_TAG,
    };

    let total = embedded_hetero_gnn_total_bytes();
    assert!(
        total <= 4_500_000,
        "embedded heteronucleus GNN bundles exceed 4.5 MB budget: {total}"
    );
    for nuc in HeteroNucleus::ALL {
        let bundle = embedded_hetero_gnn_bundle(nuc).expect("decode embedded hetero GNN");
        assert!(bundle.weights_trained, "{nuc} bundle must be trained");
    }

    let cases = [
        ("FC(F)(F)c1ccccc1", HeteroNucleus::F19, -70.0..=-55.0),
        ("Fc1ccccc1", HeteroNucleus::F19, -122.0..=-105.0),
        ("CC(F)(F)C", HeteroNucleus::F19, -105.0..=-75.0),
        (
            "c1ccc(P(c2ccccc2)c2ccccc2)cc1",
            HeteroNucleus::P31,
            -15.0..=5.0,
        ),
        (
            "O=P(c1ccccc1)(c1ccccc1)c1ccccc1",
            HeteroNucleus::P31,
            20.0..=40.0,
        ),
        ("COP(=O)(OC)OC", HeteroNucleus::P31, -6.0..=8.0),
        ("COP(OC)OC", HeteroNucleus::P31, 125.0..=155.0),
        ("OP(=O)(O)O", HeteroNucleus::P31, -8.0..=8.0),
        ("OB(O)c1ccccc1", HeteroNucleus::B11, 20.0..=36.0),
        ("C[Si](C)(C)C", HeteroNucleus::Si29, -10.0..=10.0),
        ("CC[Si](C)(C)C", HeteroNucleus::Si29, -5.0..=10.0),
        ("C[Si](C)(C)OC", HeteroNucleus::Si29, 8.0..=28.0),
    ];
    for (smi, nuc, range) in cases {
        let mol = AnalytMol::from_smiles(smi).expect("parse SMILES");
        let preds = predict_heteronucleus_shifts_in_solvent(&mol, nuc, Some("CDCl3"))
            .expect("predict with embedded GNN");
        assert!(!preds.is_empty(), "{smi} produced no {nuc} predictions");
        for p in &preds {
            assert_eq!(p.source, NMREXP_GNN_SOURCE_TAG, "{smi} did not use GNN");
            assert!(
                range.contains(&p.shift_ppm),
                "{smi} ({nuc}) shift {} outside {:?}",
                p.shift_ppm,
                range
            );
            assert!(p.sigma_ppm > 0.0 && p.sigma_ppm.is_finite());
        }
    }
}

#[test]
fn r2_exact_identity_inorganic_rules_calibration_scope_and_solvent_validation() {
    use nmr_core::chem_analyt::heteronuclei_nmrexp::{
        assess_hetero_calibration, embedded_hetero_gnn_bundle,
        predict_heteronucleus_shifts_with_mode, resolve_hetero_solvent, HeteroPredictorMode,
        NMREXP_CALIBRATED_UNCERTAINTY_LABEL, NMREXP_GNN_SOURCE_TAG,
        NMREXP_MULTI_ENV_UNCERTAINTY_LABEL, NMREXP_RULE_SOURCE_TAG, NMREXP_RULE_UNCERTAINTY_LABEL,
    };

    // B1: Embedded bundles carry explicit machine-readable provenance metadata.
    for nuc in HeteroNucleus::ALL {
        let b = embedded_hetero_gnn_bundle(nuc).expect("embedded bundle");
        assert_eq!(b.metadata.target_nucleus.as_deref(), Some(nuc.as_str()));
        assert_eq!(
            b.metadata.license.as_deref(),
            Some(NMREXP_CANONICAL_LICENSE)
        );
        assert_eq!(b.metadata.holdout_firewall_verified, Some(true));
        assert_eq!(b.metadata.calibrated, Some(true));
        assert_eq!(
            b.metadata.calibration_scope.as_deref(),
            Some("single-env-scaffold-val-only")
        );
    }

    // B2: Exact-identity inorganic counterions and standards stay on literature-rule-v1 in GNN mode.
    // BF4- is intentionally NOT guarded (GNN outperforms fixed rule on true BF4- and avoids mis-pinning R-BF3-).
    let exact_cases = [
        ("F[P-](F)(F)(F)(F)F", HeteroNucleus::P31, -144.0, 2.0),
        ("[BH4-]", HeteroNucleus::B11, -40.0, 2.0),
        ("FC(Cl)(Cl)Cl", HeteroNucleus::F19, 0.0, 1.0),
        ("P", HeteroNucleus::P31, -240.0, 2.0),
    ];
    for (smi, nuc, expected_ppm, tol) in exact_cases {
        let mol = AnalytMol::from_smiles(smi).expect("parse SMILES");
        let preds = predict_heteronucleus_shifts_with_mode(
            &mol,
            nuc,
            Some("CDCl3"),
            HeteroPredictorMode::Gnn,
        )
        .expect("predict GNN mode");
        assert!(!preds.is_empty(), "{smi} ({nuc}) empty predictions");
        for p in &preds {
            assert_eq!(
                p.source, NMREXP_RULE_SOURCE_TAG,
                "{smi} ({nuc}) must stay on rule baseline, got {}",
                p.source
            );
            assert!(
                (p.shift_ppm - expected_ppm).abs() <= tol,
                "{smi} ({nuc}) shift {} far from {expected_ppm}",
                p.shift_ppm
            );
        }
        let (cal, label) = assess_hetero_calibration(&mol, &preds, true);
        assert!(!cal, "{smi} ({nuc}) rule-backed site must be uncalibrated");
        assert_eq!(label, NMREXP_RULE_UNCERTAINTY_LABEL);
    }

    // B5 negative tests: BF4-, PhBF3K, vinyl-BF3K, BODIPY, and H3P-BH3 stay on GNN and are not mislabeled BF4-/PH3.
    let bf4_mol = AnalytMol::from_smiles("F[B-](F)(F)F").unwrap();
    for nuc in [HeteroNucleus::F19, HeteroNucleus::B11] {
        let preds = predict_heteronucleus_shifts_with_mode(
            &bf4_mol,
            nuc,
            Some("CDCl3"),
            HeteroPredictorMode::Gnn,
        )
        .unwrap();
        assert!(!preds.is_empty());
        assert!(preds.iter().all(|p| p.source == NMREXP_GNN_SOURCE_TAG));
    }
    for (smi, nuc, forbidden_label) in [
        ("[K+].[B-](F)(F)(F)c1ccccc1", HeteroNucleus::F19, "BF4-"),
        ("[K+].C=C[B-](F)(F)F", HeteroNucleus::F19, "BF4-"),
        (
            "CC1=CC(=C2C=C3C(=CC(=[N+]3[B-](F)(F)N12)C)C)C",
            HeteroNucleus::F19,
            "BF4-",
        ),
        ("[PH3+][BH3-]", HeteroNucleus::P31, "PH3"),
    ] {
        let mol = AnalytMol::from_smiles(smi).expect("parse B5 negative SMILES");
        let preds = predict_heteronucleus_shifts_with_mode(
            &mol,
            nuc,
            Some("CDCl3"),
            HeteroPredictorMode::Gnn,
        )
        .expect("predict B5 negative GNN");
        assert!(!preds.is_empty(), "{smi} produced empty {nuc} predictions");
        for p in &preds {
            assert_eq!(
                p.source, NMREXP_GNN_SOURCE_TAG,
                "{smi} ({nuc}) must use GNN, got {} ({})",
                p.source, p.environment_label
            );
            assert_ne!(
                p.environment_label, forbidden_label,
                "{smi} ({nuc}) must not be labeled '{forbidden_label}'"
            );
        }
    }

    // B3: Single-env GNN -> calibrated; multi-env GNN -> uncalibrated; empty target -> uncalibrated.
    let single_mol = AnalytMol::from_smiles("Fc1ccccc1").unwrap();
    let single_preds = predict_heteronucleus_shifts_with_mode(
        &single_mol,
        HeteroNucleus::F19,
        Some("CDCl3"),
        HeteroPredictorMode::Gnn,
    )
    .unwrap();
    let (cal_s, lbl_s) = assess_hetero_calibration(&single_mol, &single_preds, true);
    assert!(cal_s);
    assert_eq!(lbl_s, NMREXP_CALIBRATED_UNCERTAINTY_LABEL);

    let multi_mol = AnalytMol::from_smiles("FC(F)(F)c1ccc(F)cc1").unwrap();
    let multi_preds = predict_heteronucleus_shifts_with_mode(
        &multi_mol,
        HeteroNucleus::F19,
        Some("CDCl3"),
        HeteroPredictorMode::Gnn,
    )
    .unwrap();
    let (cal_m, lbl_m) = assess_hetero_calibration(&multi_mol, &multi_preds, true);
    assert!(!cal_m);
    assert_eq!(lbl_m, NMREXP_MULTI_ENV_UNCERTAINTY_LABEL);

    let empty_mol = AnalytMol::from_smiles("CCO").unwrap();
    let empty_preds = predict_heteronucleus_shifts_with_mode(
        &empty_mol,
        HeteroNucleus::F19,
        Some("CDCl3"),
        HeteroPredictorMode::Gnn,
    )
    .unwrap();
    assert!(empty_preds.is_empty());
    let (cal_e, lbl_e) = assess_hetero_calibration(&empty_mol, &empty_preds, true);
    assert!(!cal_e);
    assert_eq!(lbl_e, NMREXP_RULE_UNCERTAINTY_LABEL);

    // S1 + Minor: Solvent resolver validates known aliases (incl. MeCN, acetonitrile-d3, pyridine-d5).
    assert_eq!(resolve_hetero_solvent("CDCl3").unwrap(), "CDCl3");
    assert_eq!(resolve_hetero_solvent("dmso").unwrap(), "DMSO-d6");
    assert_eq!(resolve_hetero_solvent("CD2Cl2").unwrap(), "Other");
    assert_eq!(resolve_hetero_solvent("MeCN").unwrap(), "Other");
    assert_eq!(resolve_hetero_solvent("acetonitrile-d3").unwrap(), "Other");
    assert_eq!(resolve_hetero_solvent("pyridine-d5").unwrap(), "Other");
    assert_eq!(resolve_hetero_solvent("D2O").unwrap(), "D2O");
    for bad in ["", "   ", "banana", "CDC13", "chloroform-x"] {
        assert!(
            resolve_hetero_solvent(bad).is_err(),
            "expected error for invalid solvent '{bad}'"
        );
    }
}

#[test]
fn familiarity_unavailable_never_claims_calibrated_for_supported_heteronuclei() {
    use nmr_core::chem_analyt::heteronuclei_nmrexp::{
        assess_hetero_calibration, assess_hetero_calibration_with_warning,
        NMREXP_CALIBRATED_UNCERTAINTY_LABEL, NMREXP_FAMILIARITY_UNAVAILABLE_LABEL,
        NMREXP_GNN_SOURCE_TAG, NMREXP_MULTI_ENV_UNCERTAINTY_LABEL,
    };

    // 19F, 31P, and 29Si with missing familiarity table (familiarity: None) MUST fail closed.
    for (smi, nuc) in [
        ("Fc1ccccc1", HeteroNucleus::F19),
        ("COP(=O)(OC)OC", HeteroNucleus::P31),
        ("C[Si](C)(C)C", HeteroNucleus::Si29),
    ] {
        let mol = AnalytMol::from_smiles(smi).expect("parse SMILES");
        let atom_idx = mol
            .atoms
            .iter()
            .position(|a| a.element == nuc.element_symbol())
            .expect("target atom present");
        let preds = vec![HeteroShiftPrediction {
            nucleus: nuc,
            atom_indices: vec![atom_idx],
            shift_ppm: 0.0,
            sigma_ppm: 2.0,
            reference: nuc.reference_standard().to_string(),
            environment_label: "test".to_string(),
            h_count: 0,
            multiplicity: "s".to_string(),
            couplings: Vec::new(),
            source: NMREXP_GNN_SOURCE_TAG.to_string(),
            familiarity: None,
        }];
        let (cal, lbl) = assess_hetero_calibration(&mol, &preds, true);
        assert!(!cal, "{nuc} with familiarity=None must be uncalibrated");
        assert_eq!(lbl, NMREXP_FAMILIARITY_UNAVAILABLE_LABEL);

        let (cal_w, lbl_w) = assess_hetero_calibration_with_warning(&mol, &preds, true);
        assert!(!cal_w, "{nuc} with familiarity=None must be uncalibrated");
        assert_eq!(lbl_w, NMREXP_FAMILIARITY_UNAVAILABLE_LABEL);
    }

    // Even a multi-env 19F molecule with familiarity=None must flag missing table explicitly.
    let multi_mol = AnalytMol::from_smiles("FC(F)(F)c1ccc(F)cc1").expect("parse multi-env 19F");
    let multi_preds: Vec<HeteroShiftPrediction> = multi_mol
        .atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| a.element == "F")
        .map(|(i, _)| HeteroShiftPrediction {
            nucleus: HeteroNucleus::F19,
            atom_indices: vec![i],
            shift_ppm: -60.0,
            sigma_ppm: 2.0,
            reference: HeteroNucleus::F19.reference_standard().to_string(),
            environment_label: "test".to_string(),
            h_count: 0,
            multiplicity: "s".to_string(),
            couplings: Vec::new(),
            source: NMREXP_GNN_SOURCE_TAG.to_string(),
            familiarity: None,
        })
        .collect();
    let (cal_m, lbl_m) = assess_hetero_calibration(&multi_mol, &multi_preds, true);
    assert!(!cal_m);
    assert_eq!(lbl_m, NMREXP_FAMILIARITY_UNAVAILABLE_LABEL);
    assert_ne!(lbl_m, NMREXP_MULTI_ENV_UNCERTAINTY_LABEL);

    // 11B has no active familiarity check (raw 2σ already >= 95%), so familiarity=None does NOT block it.
    let b11_mol = AnalytMol::from_smiles("OB(O)c1ccccc1").expect("parse PhB(OH)2");
    let b_idx = b11_mol
        .atoms
        .iter()
        .position(|a| a.element == "B")
        .expect("B atom present");
    let b11_preds = vec![HeteroShiftPrediction {
        nucleus: HeteroNucleus::B11,
        atom_indices: vec![b_idx],
        shift_ppm: 28.0,
        sigma_ppm: 1.5,
        reference: HeteroNucleus::B11.reference_standard().to_string(),
        environment_label: "RB(OH)2".to_string(),
        h_count: 0,
        multiplicity: "s".to_string(),
        couplings: Vec::new(),
        source: NMREXP_GNN_SOURCE_TAG.to_string(),
        familiarity: None,
    }];
    let (cal_b, lbl_b) = assess_hetero_calibration(&b11_mol, &b11_preds, true);
    assert!(cal_b, "11B must not be blocked by familiarity=None");
    assert_eq!(lbl_b, NMREXP_CALIBRATED_UNCERTAINTY_LABEL);
}
