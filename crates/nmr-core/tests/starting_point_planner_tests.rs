//! Integration tests for `nmr_core::starting_point_planner` (`T34.5`).

use nmr_core::starting_point_planner::{
    build_starting_point_plan, export_plan_ferric_json, PlannerInput, PlannerLabeling,
    PlannerRegime, StartingPointPlan,
};

const UBIQUITIN_76: &str =
    "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG";

const HIGH_PROLINE_IDP: &str = "MGPAPPGPPSGAPAPQTPGPAGPPTSPGPAQPPGPSGPAPQTPPGPGSAPGP";

// Public UniProt sequences for sequence-only Uversky (2000) charge-hydropathy regression tests.
const ALPHA_SYNUCLEIN_P37840: &str = "\
MDVFMKGLSKAKEGVVAAAEKTKQGVAEAAGKTKEGVLYVGSKTKEGVVHGVATVAEKTK\
EQVTNVGGAVVTGVTAVAQKTVEGAGSIAAATGFVKKDQLGKNEEGAPQEGILEDMPVDP\
DNEAYEMPSEEGYQDYEPEA";

const BETA_SYNUCLEIN_Q16143: &str = "\
MDVFMKGLSMAKEGVVAAAEKTKQGVTEAAEKTKEGVLYVGSKTREGVVQGVASVAEKTK\
EQASHLGGAVFSGAGNIAAATGLVKREEFPTDLKPEEVAQEAAEEPLIEPLMEPEGESYE\
DPPQEEYQEYEPEA";

const TAU_K18_P10636: &str = "\
QTAPVPMPDLKNVKSKIGSTENLKHQPGGGKVQIINKKLDLSNVQSKCGSKDNIKHVPGG\
GSVQIVYKPVDLSKVTSKCGSLGNIHHKPGGGQVEVKSEKLDFKDRVQSKIGSLDNITHV\
PGGGNKKIE";

const FUS_LC_P35637: &str = "\
MASNDYTQQATQSYGAYPTQPGQGYSQQSSQPYGQQSYSGYSQSTDTSGYGQSSYSSYGQ\
SQNTGYGTQSTPQGYGSTGGYGSSQSSQSSYGQQSSYPGYGQQPAPSSTSGSYGSSSQSS\
SYGQPQSGSYSQQPSYGGQQQSYGQQQSYNPPQGYGQQNQYNS";

fn base_input(name: &str, seq: &str) -> PlannerInput {
    PlannerInput {
        protein_name: name.to_string(),
        sequence: seq.to_string(),
        ph: 6.5,
        temperature_k: 298.15,
        ionic_strength_m: 0.10,
        field_mhz: 600.0,
        labeling: PlannerLabeling::Uniform15N13C,
        molecular_weight_kda: None,
        plddt: None,
    }
}

#[test]
fn globular_ubiquitin_plan_has_anchors_and_all_planes() {
    let input = base_input("Ubiquitin", UBIQUITIN_76);
    let plan = build_starting_point_plan(&input).expect("valid ubiquitin plan");

    assert_eq!(plan.residue_count, 76);
    assert_eq!(plan.regime, PlannerRegime::GlobularTripleRes);
    assert!(
        (8.0..=9.5).contains(&plan.estimated_mw_kda),
        "unexpected ubiquitin MW: {}",
        plan.estimated_mw_kda
    );
    assert!((5..=15).contains(&plan.anchor_seed_indices.len()));
    assert!((0.0..=1.0).contains(&plan.crowding_index));
    assert!(!plan.virtual_hsqc.is_empty());
    assert!(!plan.virtual_con.is_empty());
    assert!(!plan.virtual_methyl.is_empty());
    assert_eq!(plan.virtual_con.len(), 75);
    assert!(plan.virtual_hsqc.iter().all(|p| p.aa != 'P'));
    assert!(plan.virtual_con.iter().any(|p| p.aa == 'P'));
    assert!(plan
        .recommended_experiments
        .iter()
        .any(|e| e.name == "HNCACB"));
    assert!(plan
        .recommended_experiments
        .iter()
        .any(|e| e.name == "CBCA(CO)NH"));
    assert!(plan
        .recommended_experiments
        .iter()
        .any(|e| e.name == "15N-HSQC"));

    // Anchor seed flags are consistent across virtual planes and deterministic.
    let seeded_hsqc = plan
        .virtual_hsqc
        .iter()
        .filter(|p| p.is_anchor_seed)
        .count();
    assert_eq!(seeded_hsqc, plan.anchor_seed_indices.len());
    let plan2 = build_starting_point_plan(&input).expect("deterministic repeat");
    assert_eq!(plan.anchor_seed_indices, plan2.anchor_seed_indices);
    assert_eq!(plan.crowding_index, plan2.crowding_index);
}

#[test]
fn high_proline_idp_selects_c13_detected_regime_and_con_canco() {
    let input = base_input("ProRichIDP", HIGH_PROLINE_IDP);
    let plan = build_starting_point_plan(&input).expect("valid high-Pro IDP plan");

    assert!(plan.proline_fraction >= 0.15);
    assert_eq!(plan.regime, PlannerRegime::HighProlineIdp13C);
    assert!((5..=15).contains(&plan.anchor_seed_indices.len()));
    assert!(plan
        .recommended_experiments
        .iter()
        .any(|e| e.name == "13C-CON"));
    assert!(plan
        .recommended_experiments
        .iter()
        .any(|e| e.name == "CANCO"));
    assert!(plan
        .diagnostics
        .iter()
        .any(|d| d.to_ascii_lowercase().contains("proline")));
    // CON plane includes Proline residues directly.
    assert!(plan.virtual_con.iter().any(|p| p.aa == 'P'));
}

#[test]
fn intrinsically_disordered_low_plddt_regime_and_widened_ellipses() {
    let mut input_ord = base_input("UbiOrdered", UBIQUITIN_76);
    input_ord.plddt = Some(vec![92.0; UBIQUITIN_76.len()]);
    let mut input_idp = base_input("UbiDisordered", UBIQUITIN_76);
    input_idp.plddt = Some(vec![45.0; UBIQUITIN_76.len()]);

    let ord = build_starting_point_plan(&input_ord).expect("ordered plan");
    let idp = build_starting_point_plan(&input_idp).expect("disordered plan");

    assert_eq!(ord.regime, PlannerRegime::GlobularTripleRes);
    assert_eq!(idp.regime, PlannerRegime::IntrinsicallyDisorderedHn);
    assert!(idp.virtual_hsqc[0].f2_sigma_ppm > ord.virtual_hsqc[0].f2_sigma_ppm);
    assert!(idp.virtual_hsqc[0].f1_sigma_ppm > ord.virtual_hsqc[0].f1_sigma_ppm);
}

#[test]
fn high_mw_selects_large_supramolecular_methyl_trosy() {
    let mut input = base_input("LargeComplex", UBIQUITIN_76);
    input.molecular_weight_kda = Some(45.0);
    let plan = build_starting_point_plan(&input).expect("high-MW plan");

    assert_eq!(plan.regime, PlannerRegime::LargeSupramolecularMethyl);
    assert!((plan.estimated_mw_kda - 45.0).abs() < 1e-12);
    assert!(plan
        .recommended_experiments
        .iter()
        .any(|e| e.name.contains("Methyl-TROSY")));
    assert!(plan
        .recommended_experiments
        .iter()
        .any(|e| e.name.contains("Methyl-NOESY")));
    assert!(plan
        .diagnostics
        .iter()
        .any(|d| d.contains("45.0 kDa") || d.to_ascii_lowercase().contains("methyl-trosy")));
}

#[test]
fn higher_field_narrows_ppm_ellipses_and_reduces_crowding() {
    let mut low_field = base_input("Ubi500", UBIQUITIN_76);
    low_field.field_mhz = 500.0;
    let mut high_field = base_input("Ubi900", UBIQUITIN_76);
    high_field.field_mhz = 900.0;

    let p500 = build_starting_point_plan(&low_field).expect("500 MHz plan");
    let p900 = build_starting_point_plan(&high_field).expect("900 MHz plan");

    assert!(p900.virtual_hsqc[0].f2_sigma_ppm < p500.virtual_hsqc[0].f2_sigma_ppm);
    assert!(p900.virtual_hsqc[0].f1_sigma_ppm < p500.virtual_hsqc[0].f1_sigma_ppm);
    assert!(p900.virtual_con[0].f2_sigma_ppm < p500.virtual_con[0].f2_sigma_ppm);
    assert!(p900.virtual_methyl[0].f1_sigma_ppm < p500.virtual_methyl[0].f1_sigma_ppm);
    assert!(p900.crowding_index < p500.crowding_index);
}

#[test]
fn temperature_and_ph_shift_virtual_hsqc_in_physical_direction() {
    let mut cold = base_input("Ubi283", UBIQUITIN_76);
    cold.temperature_k = 283.15;
    let mut warm = base_input("Ubi308", UBIQUITIN_76);
    warm.temperature_k = 308.15;

    let p_cold = build_starting_point_plan(&cold).expect("cold plan");
    let p_warm = build_starting_point_plan(&warm).expect("warm plan");
    assert!(
        p_warm.virtual_hsqc[0].f2_ppm < p_cold.virtual_hsqc[0].f2_ppm,
        "amide 1H should shift upfield (negative dδ/dT) with increasing temperature"
    );

    let mut high_ph = base_input("UbiBasic", UBIQUITIN_76);
    high_ph.ph = 8.2;
    let p_basic = build_starting_point_plan(&high_ph).expect("high-pH plan");
    assert!(p_basic
        .diagnostics
        .iter()
        .any(|d| d.to_ascii_lowercase().contains("exchange")));
}

#[test]
fn export_plan_ferric_json_round_trips_without_host_paths() {
    let input = base_input("/Users/example/data/Ubiquitin.fasta", UBIQUITIN_76);
    let plan = build_starting_point_plan(&input).expect("plan");
    let json = export_plan_ferric_json(&plan).expect("export JSON");

    assert!(!json.contains("/Users/"));
    assert!(!json.contains("C:\\"));

    let value: serde_json::Value = serde_json::from_str(&json).expect("valid JSON");
    assert_eq!(value["schema_version"], "ferric-starting-point-v1");
    let decoded: StartingPointPlan =
        serde_json::from_value(value["plan"].clone()).expect("round-trip plan");
    assert_eq!(decoded.protein_name, "Ubiquitin.fasta");
    assert_eq!(decoded.residue_count, plan.residue_count);
    assert_eq!(decoded.regime, plan.regime);
    assert_eq!(decoded.anchor_seed_indices, plan.anchor_seed_indices);
    assert_eq!(decoded.virtual_hsqc.len(), plan.virtual_hsqc.len());
}

#[test]
fn rejects_invalid_and_adversarial_inputs() {
    // Empty sequence.
    let mut bad = base_input("Bad", "   \n\t ");
    assert!(build_starting_point_plan(&bad).is_err());

    // Digits / symbols / non-standard letters.
    for seq in ["MK1TV", "MKTV*", "MKTVX", "MK-TV"] {
        bad = base_input("Bad", seq);
        assert!(
            build_starting_point_plan(&bad).is_err(),
            "expected error for sequence {seq:?}"
        );
    }

    // Out-of-range / non-finite scalars.
    bad = base_input("Bad", "MKTV");
    bad.ph = -0.1;
    assert!(build_starting_point_plan(&bad).is_err());
    bad.ph = 14.5;
    assert!(build_starting_point_plan(&bad).is_err());
    bad.ph = f64::NAN;
    assert!(build_starting_point_plan(&bad).is_err());

    bad = base_input("Bad", "MKTV");
    bad.temperature_k = 0.0;
    assert!(build_starting_point_plan(&bad).is_err());
    bad.temperature_k = -10.0;
    assert!(build_starting_point_plan(&bad).is_err());

    bad = base_input("Bad", "MKTV");
    bad.ionic_strength_m = -0.05;
    assert!(build_starting_point_plan(&bad).is_err());

    bad = base_input("Bad", "MKTV");
    bad.field_mhz = 0.0;
    assert!(build_starting_point_plan(&bad).is_err());
    bad.field_mhz = f64::INFINITY;
    assert!(build_starting_point_plan(&bad).is_err());

    bad = base_input("Bad", "MKTV");
    bad.molecular_weight_kda = Some(0.0);
    assert!(build_starting_point_plan(&bad).is_err());
    bad.molecular_weight_kda = Some(-5.0);
    assert!(build_starting_point_plan(&bad).is_err());

    // Mismatched or out-of-range pLDDT.
    bad = base_input("Bad", "MKTV");
    bad.plddt = Some(vec![80.0, 90.0]);
    assert!(build_starting_point_plan(&bad).is_err());
    bad.plddt = Some(vec![80.0, 90.0, 101.0, 75.0]);
    assert!(build_starting_point_plan(&bad).is_err());
    bad.plddt = Some(vec![80.0, -1.0, 85.0, 75.0]);
    assert!(build_starting_point_plan(&bad).is_err());
    bad.plddt = Some(vec![80.0, f64::NAN, 85.0, 75.0]);
    assert!(build_starting_point_plan(&bad).is_err());
}

#[test]
fn folded_high_proline_protein_with_high_plddt_stays_globular() {
    // 80 aa with 12 Prolines (15.0%) and high model confidence (pLDDT = 92.0).
    let seq = "MKIFVPKTLTPGKITPLEVEPSPTIENPKAKIPDKEGIPPDQQRLIFAPGKQLEPGRTLSPDYNIQKESTLHLVLRLRGG";
    let pro_count = seq.chars().filter(|&c| c == 'P').count();
    assert_eq!(seq.len(), 80);
    assert_eq!(pro_count, 12);

    let mut input = base_input("FoldedProRich", seq);
    input.plddt = Some(vec![92.0; seq.len()]);
    let plan = build_starting_point_plan(&input).expect("valid folded high-Pro plan");

    assert!((plan.proline_fraction - 0.15).abs() < 1e-12);
    assert_eq!(plan.regime, PlannerRegime::GlobularTripleRes);
    assert!(plan.diagnostics.iter().any(|d| {
        let lower = d.to_ascii_lowercase();
        lower.contains("proline") && lower.contains("chain break") && lower.contains("folded")
    }));
}

#[test]
fn sequence_only_uversky_disordered_low_pro_idps_detected() {
    let cases = [
        ("BetaSynuclein", BETA_SYNUCLEIN_Q16143, 134, true),
        ("TauK18", TAU_K18_P10636, 129, true),
        ("FusLC", FUS_LC_P35637, 163, false),
    ];

    for (name, seq, expected_len, expect_borderline) in cases {
        let input = base_input(name, seq);
        let plan = build_starting_point_plan(&input).expect("valid sequence-only IDP plan");

        assert_eq!(plan.residue_count, expected_len, "{name} length");
        assert!(
            plan.proline_fraction < 0.12,
            "{name} expected low Proline fraction, got {}",
            plan.proline_fraction
        );
        assert_eq!(
            plan.regime,
            PlannerRegime::IntrinsicallyDisorderedHn,
            "{name} diagnostics: {:?}",
            plan.diagnostics
        );
        assert!(
            plan.diagnostics
                .iter()
                .any(|d| { d.contains("<R>=") && d.contains("<H>=") && d.contains("<H>_b=") }),
            "{name} missing Uversky metrics in diagnostics: {:?}",
            plan.diagnostics
        );
        let has_borderline = plan
            .diagnostics
            .iter()
            .any(|d| d.to_ascii_lowercase().contains("borderline"));
        assert_eq!(
            has_borderline, expect_borderline,
            "{name} borderline diagnostic mismatch: {:?}",
            plan.diagnostics
        );
    }
}

#[test]
fn sequence_only_alpha_synuclein_documents_uversky_borderline_case() {
    // Full-length human alpha-synuclein (P37840, 140 aa, ~3.6% Pro) is a known borderline
    // false negative of the global Uversky (2000) charge-hydropathy plot at pH 6.5
    // (<H> = 0.4552 > <H>_b = 0.4349) due to its hydrophobic NAC domain (residues 61-95).
    let input = base_input("AlphaSynuclein", ALPHA_SYNUCLEIN_P37840);
    let plan = build_starting_point_plan(&input).expect("valid alpha-synuclein plan");

    assert_eq!(plan.residue_count, 140);
    assert!((plan.proline_fraction - (5.0 / 140.0)).abs() < 1e-12);
    assert_eq!(plan.regime, PlannerRegime::GlobularTripleRes);
    assert!(plan
        .diagnostics
        .iter()
        .any(|d| d.contains("assumes a folded protein")
            && d.contains("<H>=0.4552")
            && d.contains("<H>_b=0.4349")));
    assert!(plan.diagnostics.iter().any(|d| {
        let lower = d.to_ascii_lowercase();
        lower.contains("borderline") && lower.contains("plddt")
    }));
}

#[test]
fn folded_sequence_only_protein_assumes_folded_with_diagnostic() {
    let input = base_input("UbiquitinSeqOnly", UBIQUITIN_76);
    let plan = build_starting_point_plan(&input).expect("valid sequence-only ubiquitin plan");

    assert_eq!(plan.regime, PlannerRegime::GlobularTripleRes);
    assert!(plan.diagnostics.iter().any(|d| {
        d.contains("assumes a folded protein")
            && d.contains("<R>=")
            && d.contains("<H>=")
            && d.contains("<H>_b=")
    }));
}
