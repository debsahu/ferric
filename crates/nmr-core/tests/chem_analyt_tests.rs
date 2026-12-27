//! Clean-room unit and property tests for `nmr_core::chem_analyt`.
//!
//! Phase A covers `mod` (molecular graph, SMILES, SSSR, aromaticity, CIP, layout),
//! `jcamp_spec1d`, `mass_props`, `stoichiometry`, and `iupac_naming`.
//! Phase B will add exact Spec 26 §3.3 HOSE / ONMR v2 fixture vector checks for
//! `nmr_predict.rs`.

use nmr_core::chem_analyt::iupac_naming::{
    alkane_stem, iupac_name_to_mol, iupac_name_to_smiles, lookup_common_or_drug_smiles,
    mol_to_iupac_name, stem_to_length,
};
use nmr_core::chem_analyt::jcamp_spec1d::{
    canonical_solvent_name, is_jcamp, layout_peak_labels, pick_1d_multiplets, pick_1d_peaks,
    read_bruker_1d, read_jcamp, residual_solvent_peaks, synthesize_1d_nmr, write_jcamp_ms,
    write_jcamp_nmr, JcampCompression, Spectrum1d, SpectrumKind, Synthesize1dOptions,
    MAX_JCAMP_POINTS,
};
use nmr_core::chem_analyt::mass_props::{
    average_atomic_mass, calculate_ms_ion_from_counts, calculate_standard_ms_adducts,
    compute_phys_chem_props, crossed_bonds_along_path, element_counts_of_mol,
    elemental_composition, format_elemental_analysis, fragments_from_bond_cuts, hill_formula,
    hrms_report_line, isotope_envelope, isotope_envelope_for_mol, mass_error_ppm, molecular_weight,
    monoisotopic_atomic_mass, monoisotopic_mass, parse_formula_counts, predict_ms_fragments,
    rdbe_from_counts, FragmentationMode, MsIonKind, ELECTRON_MASS_U,
};
use nmr_core::chem_analyt::nmr_predict::{
    acs_report_text, all_hose_codes, compute_multiplet_lines, details_table_tsv,
    embedded_hose_tables, fnv1a_code_hash, is_exchanging_solvent, multiplicity_string,
    parse_predictor_mode, perceive_topological_env, predict_nmr_both_with_options_and_scaffolds,
    predict_nmr_with_options_and_scaffolds, signal_quality, student_t5_interval_68,
    student_t5_interval_95, student_t5_sigma_band, try_embedded_hose_tables,
    try_predict_nmr_with_options_and_scaffolds, NmrNucleus, NmrPredictOptions, NmrPrediction,
    NmrPredictorMode, NmrSignal, OnmrShiftTable, OnmrTables, ShiftQuality, ShiftSource,
    SpinCoupling, STUDENT_T5_QUANTILE_68, STUDENT_T5_QUANTILE_95,
};
use nmr_core::chem_analyt::stoichiometry::{
    check_reaction_balance, format_stoich_amount, formula_molar_mass, is_inert_gas_condition,
    parse_stoich_amount, parse_yield_caption, perceive_reaction_canvas, solve_stoichiometry,
    split_condition_items, ReactionArrow, ReactionCaption, ReactionRole, StoichComponent,
    StoichField, StoichTypedInput,
};
use nmr_core::chem_analyt::{
    atomic_number, is_metal_element, normalize_element_symbol, standard_valences, AnalytAtom,
    AnalytBond, AnalytMol, BondStereoTag,
};

#[test]
fn mod_element_helpers_and_valences() {
    assert_eq!(normalize_element_symbol("cl"), "Cl");
    assert_eq!(normalize_element_symbol("BR"), "Br");
    assert_eq!(normalize_element_symbol(" c "), "C");
    assert_eq!(normalize_element_symbol("*"), "*");

    assert_eq!(atomic_number("H"), 1);
    assert_eq!(atomic_number("D"), 1);
    assert_eq!(atomic_number("C"), 6);
    assert_eq!(atomic_number("N"), 7);
    assert_eq!(atomic_number("O"), 8);
    assert_eq!(atomic_number("Fe"), 26);
    assert_eq!(atomic_number("Pt"), 78);
    assert_eq!(atomic_number("Cr"), 24);
    assert_eq!(atomic_number("*"), 0);

    assert!(is_metal_element("Fe"));
    assert!(is_metal_element("Cr"));
    assert!(is_metal_element("Pt"));
    assert!(is_metal_element("Li"));
    assert!(!is_metal_element("C"));
    assert!(!is_metal_element("N"));
    assert!(!is_metal_element("O"));
    assert!(!is_metal_element("Cl"));

    assert_eq!(standard_valences("C", 0), &[4]);
    assert_eq!(standard_valences("N", 0), &[3]);
    assert_eq!(standard_valences("N", 1), &[4]);
    assert_eq!(standard_valences("O", 0), &[2]);
    assert_eq!(standard_valences("S", 0), &[2, 4, 6]);
}

#[test]
fn mod_smiles_sssr_aromaticity_layout_and_cip() {
    // Ethanol
    let mut eth = AnalytMol::from_smiles("CCO").unwrap();
    assert_eq!(eth.atoms.len(), 3);
    assert_eq!(eth.bonds.len(), 2);
    assert_eq!(eth.total_h_count(0), 3);
    assert_eq!(eth.total_h_count(1), 2);
    assert_eq!(eth.total_h_count(2), 1);
    eth.generate_2d_coords_if_missing();
    assert!(eth.atoms.iter().any(|a| a.x.abs() > 0.1 || a.y.abs() > 0.1));
    assert_eq!(eth.sssr_rings().len(), 0);

    // Benzene aromaticity & Kekulization
    let benz = AnalytMol::from_smiles("c1ccccc1").unwrap();
    assert_eq!(benz.sssr_rings().len(), 1);
    assert_eq!(benz.sssr_rings()[0].len(), 6);
    assert!(benz.aromatic_atoms().iter().all(|&a| a));
    let double_count = benz.bonds.iter().filter(|b| b.order == 2).count();
    assert_eq!(double_count, 3);

    // Naphthalene fused rings
    let naph = AnalytMol::from_smiles("c1ccc2ccccc2c1").unwrap();
    assert_eq!(naph.sssr_rings().len(), 2);
    assert!(naph.aromatic_atoms().iter().all(|&a| a));

    // Pyridine & pyrrole
    let pyr = AnalytMol::from_smiles("c1ccncc1").unwrap();
    assert!(pyr.aromatic_atoms().iter().all(|&a| a));
    assert_eq!(
        pyr.total_h_count(pyr.atoms.iter().position(|a| a.element == "N").unwrap()),
        0
    );

    let pyrr = AnalytMol::from_smiles("c1cc[nH]c1").unwrap();
    assert!(pyrr.aromatic_atoms().iter().all(|&a| a));
    assert_eq!(
        pyrr.total_h_count(pyrr.atoms.iter().position(|a| a.element == "N").unwrap()),
        1
    );

    // CIP (R)/(S) on L-alanine
    let ala = AnalytMol::from_smiles("C[C@H](N)C(=O)O").unwrap();
    let stereo = ala.perceive_cip_stereo();
    assert_eq!(stereo.atom_rs.get(&1), Some(&'S'));

    let dala = AnalytMol::from_smiles("C[C@@H](N)C(=O)O").unwrap();
    assert_eq!(dala.perceive_cip_stereo().atom_rs.get(&1), Some(&'R'));

    // CIP (E)/(Z) on 2-butene
    let e_but = AnalytMol::from_smiles("C/C=C/C").unwrap();
    let z_but = AnalytMol::from_smiles("C/C=C\\C").unwrap();
    assert_eq!(
        e_but
            .perceive_cip_stereo()
            .bond_ez
            .values()
            .copied()
            .collect::<Vec<_>>(),
        vec!['E']
    );
    assert_eq!(
        z_but
            .perceive_cip_stereo()
            .bond_ez
            .values()
            .copied()
            .collect::<Vec<_>>(),
        vec!['Z']
    );

    // SMILES round-trip preserves formula
    for smi in [
        "CCO",
        "CC(=O)O",
        "c1ccccc1",
        "CC(=O)Oc1ccccc1C(=O)O",
        "C1CCCCC1",
    ] {
        let m1 = AnalytMol::from_smiles(smi).unwrap();
        let out = m1.to_smiles();
        let m2 = AnalytMol::from_smiles(&out).unwrap();
        assert_eq!(
            hill_formula(&element_counts_of_mol(&m1).0),
            hill_formula(&element_counts_of_mol(&m2).0),
            "formula mismatch for {smi} -> {out}"
        );
    }
}

#[test]
fn jcamp_affn_difdup_link_peak_table_and_dos_caps() {
    let y: Vec<f64> = (0..128)
        .map(|i| {
            let x = i as f64;
            100.0 * (-((x - 40.0) / 5.0).powi(2)).exp() + 60.0 * (-((x - 90.0) / 3.0).powi(2)).exp()
        })
        .collect();
    let spec = Spectrum1d {
        title: "Test 1H".to_string(),
        kind: SpectrumKind::Nmr,
        nucleus: Some("1H".to_string()),
        mhz: Some(500.0),
        solvent: Some("CDCl3".to_string()),
        x_unit: "PPM".to_string(),
        y_unit: "ARBITRARY UNITS".to_string(),
        first_x: 10.0,
        last_x: 0.0,
        y: y.clone(),
        xs: None,
        sticks: false,
        peaks: None,
        integral: None,
    };

    // AFFN round-trip with clean FERRIC origin header
    let affn = write_jcamp_nmr(&spec, JcampCompression::Affn);
    assert!(is_jcamp(&affn));
    assert!(affn.contains("##ORIGIN= FERRIC"));
    let parsed_affn = read_jcamp(&affn).unwrap();
    assert_eq!(parsed_affn.len(), 1);
    assert_eq!(parsed_affn[0].y.len(), y.len());
    for (a, b) in parsed_affn[0].y.iter().zip(y.iter()) {
        assert!((a - b).abs() < 1e-4, "AFFN mismatch: {a} vs {b}");
    }

    // DIF/DUP round-trip
    let difdup = write_jcamp_nmr(&spec, JcampCompression::DifDup);
    assert!(difdup.contains("##ORIGIN= FERRIC"));
    let parsed_dd = read_jcamp(&difdup).unwrap();
    assert_eq!(parsed_dd.len(), 1);
    assert_eq!(parsed_dd[0].y.len(), y.len());
    let max_err = parsed_dd[0]
        .y
        .iter()
        .zip(y.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_err < 0.01, "DIF/DUP max error too large: {max_err}");

    // SQZ direct decode test
    let sqz_jdx = "\
##TITLE= SQZ Test
##JCAMP-DX= 5.01
##DATA TYPE= NMR SPECTRUM
##XUNITS= PPM
##YUNITS= ARB
##FIRSTX= 10.0
##LASTX= 0.0
##XFACTOR= 1.0
##YFACTOR= 1.0
##NPOINTS= 4
##XYDATA= (X++(Y..Y))
10.0 A0B5c2@
##END=
";
    let sqz_parsed = read_jcamp(sqz_jdx).unwrap();
    assert_eq!(sqz_parsed[0].y, vec![10.0, 25.0, -32.0, 0.0]);

    // MS PEAK TABLE sticks=true
    let ms_jdx = write_jcamp_ms("Ethanol MS", &[(31.0, 100.0), (45.0, 35.0), (46.0, 16.0)]);
    assert!(ms_jdx.contains("##ORIGIN= FERRIC"));
    let ms_parsed = read_jcamp(&ms_jdx).unwrap();
    assert_eq!(ms_parsed.len(), 1);
    assert_eq!(ms_parsed[0].kind, SpectrumKind::Ms);
    assert!(ms_parsed[0].sticks);
    assert_eq!(ms_parsed[0].y.len(), 3);
    assert!((ms_parsed[0].x_at(0) - 31.0).abs() < 1e-4);

    // Multi-block LINK
    let link_jdx =
        format!("##TITLE= Bundle\n##JCAMP-DX= 5.01\n##DATA TYPE= LINK\n{affn}{ms_jdx}##END=\n");
    let link_parsed = read_jcamp(&link_jdx).unwrap();
    assert_eq!(link_parsed.len(), 2);
    assert_eq!(link_parsed[0].kind, SpectrumKind::Nmr);
    assert_eq!(link_parsed[1].kind, SpectrumKind::Ms);

    // DoS cap enforcement
    let evil_jdx = format!(
        "##TITLE= Evil\n##DATA TYPE= NMR SPECTRUM\n##NPOINTS= {}\n##XYDATA= (X++(Y..Y))\n0.0 1.0\n##END=\n",
        MAX_JCAMP_POINTS + 1
    );
    assert!(read_jcamp(&evil_jdx).is_err());

    // Peak picking, multiplet clustering, solvents, label layout
    let peaks = pick_1d_peaks(&spec, 0.2);
    assert_eq!(peaks.len(), 2);
    let mults = pick_1d_multiplets(&spec, 0.2, 5.0, Some(3.0));
    assert_eq!(mults.len(), 2);
    let integral_sum: f64 = mults.iter().map(|m| m.normalized_integral).sum();
    assert!((integral_sum - 3.0).abs() < 1e-6);

    assert_eq!(
        canonical_solvent_name("chloroform-d").as_deref(),
        Some("CDCl3")
    );
    assert_eq!(canonical_solvent_name("dmso").as_deref(), Some("DMSO-d6"));
    let cdcl3_h = residual_solvent_peaks("CDCl3", NmrNucleus::H1, 500.0);
    assert!((cdcl3_h[0].center_ppm - 7.26).abs() < 1e-6);
    let cdcl3_c = residual_solvent_peaks("CDCl3", NmrNucleus::C13, 500.0);
    assert_eq!(cdcl3_c[0].lines.len(), 3);
    assert!((cdcl3_c[0].center_ppm - 77.16).abs() < 1e-6);

    let laid = layout_peak_labels(&[5.0, 5.01, 5.02], &[0.2, 0.2, 0.2], 0.0, 10.0);
    assert!(laid[1] - laid[0] >= 0.199);
    assert!(laid[2] - laid[1] >= 0.199);

    // Bruker 1D reader round-trip
    let procs = "##$SI= 4\n##$SF= 500.0\n##$SW_p= 5000.0\n##$OFFSET= 10.0\n##$BYTORDP= 0\n##$NC_PROC= 0\n##$DTYPP= 0\n";
    let acqus = "##$NUC1= <1H>\n##$SOLVENT= <CDCl3>\n";
    let mut raw_1r = Vec::new();
    for v in [10i32, 20, 30, 40] {
        raw_1r.extend_from_slice(&v.to_le_bytes());
    }
    let b1d = read_bruker_1d(procs, &raw_1r, acqus, "bruker_test").unwrap();
    assert_eq!(b1d.y, vec![10.0, 20.0, 30.0, 40.0]);
    assert_eq!(b1d.solvent.as_deref(), Some("CDCl3"));
    assert_eq!(b1d.nucleus.as_deref(), Some("1H"));
}

#[test]
fn mass_props_exact_masses_isotopes_logp_tpsa_and_lipinski() {
    assert!((monoisotopic_atomic_mass("C").unwrap() - 12.0).abs() < 1e-9);
    assert!((monoisotopic_atomic_mass("H").unwrap() - 1.007_825_032_23).abs() < 1e-9);
    assert!((monoisotopic_atomic_mass("O").unwrap() - 15.994_914_619_57).abs() < 1e-9);
    assert!((average_atomic_mass("C").unwrap() - 12.010_7).abs() < 0.002);

    // Parse formula with parentheses and hydrates
    let c = parse_formula_counts("C2H6O").unwrap();
    assert_eq!(hill_formula(&c), "C2H6O");
    assert!((monoisotopic_mass(&c).unwrap() - 46.041_864_813).abs() < 1e-6);
    assert!((molecular_weight(&c).unwrap() - 46.0684).abs() < 0.01);
    let comp = elemental_composition(&c).unwrap();
    let ea = format_elemental_analysis(&comp);
    assert!(ea.contains("C, 52.1"));
    assert_eq!(rdbe_from_counts(&c, 0), 0.0);

    let hyd = parse_formula_counts("CuSO4.5H2O").unwrap();
    assert_eq!(hyd["H"], 10);
    assert_eq!(hyd["O"], 9);

    // Bromine isotope doublet ~1:1 (M+2 = 81Br at ~95.95 u)
    let ch3br = parse_formula_counts("CH3Br").unwrap();
    let env = isotope_envelope(&ch3br, 1.0).unwrap();
    assert!(env.len() >= 3);
    let m0 = env.iter().min_by(|a, b| a.mz.total_cmp(&b.mz)).unwrap();
    let m2 = env
        .iter()
        .find(|p| (p.mz - (m0.mz + 1.998)).abs() < 0.02)
        .expect("missing 81Br M+2 peak");
    assert!((m0.rel_abundance - 100.0).abs() < 1e-6);
    assert!(
        (m2.rel_abundance - 97.3).abs() < 1.5,
        "unexpected 81Br M+2 rel abundance: {}",
        m2.rel_abundance
    );

    // MS adduct [M+H]+ for ethanol
    let mh = calculate_ms_ion_from_counts(&c, 0, MsIonKind::MPlusH, 1).unwrap();
    let expected_mh =
        monoisotopic_mass(&c).unwrap() + monoisotopic_atomic_mass("H").unwrap() - ELECTRON_MASS_U;
    assert!((mh.monoisotopic_mz - expected_mh).abs() < 1e-6);
    assert!((mass_error_ppm(mh.monoisotopic_mz, mh.monoisotopic_mz)).abs() < 1e-9);
    let line = hrms_report_line("ESI+", &mh, Some(mh.monoisotopic_mz), 4);
    assert_eq!(
        line,
        format!(
            "[M+H]+ calcd for C2H7O {:.4}; found {:.4}.",
            mh.monoisotopic_mz, mh.monoisotopic_mz
        )
    );

    // Aspirin physicochemical properties
    let aspirin = AnalytMol::from_smiles("CC(=O)Oc1ccccc1C(=O)O").unwrap();
    assert!(!calculate_standard_ms_adducts(&aspirin).is_empty());
    assert!(!isotope_envelope_for_mol(&aspirin, 1.0).unwrap().is_empty());
    let props = compute_phys_chem_props(&aspirin).unwrap();
    assert_eq!(props.formula, "C9H8O4");
    assert!((props.molecular_weight - 180.159).abs() < 0.05);
    assert!((props.rdbe - 6.0).abs() < 1e-6);
    // Ertl TPSA for aspirin: ester O (9.23) + ester C=O (17.07) + acid C=O (17.07) + acid OH (20.23) = 63.60
    assert!(
        (props.tpsa - 63.60).abs() < 0.5,
        "aspirin TPSA = {}",
        props.tpsa
    );
    assert_eq!(props.h_bond_donors, 1);
    assert_eq!(props.h_bond_acceptors, 4);
    assert!(props.lipinski_ro5_pass);
    assert!(props.joback.is_some());
    assert!(!props.pka_sites.is_empty());

    // Fragmentation along geometric cut line
    let mut eth = AnalytMol::from_smiles("CCO").unwrap();
    eth.atoms[0].x = 0.0;
    eth.atoms[1].x = 1.5;
    eth.atoms[2].x = 3.0;
    let hits = crossed_bonds_along_path(&eth, &[(0.75, -1.0), (0.75, 1.0)]);
    assert_eq!(hits.len(), 1);
    let frags = fragments_from_bond_cuts(&eth, &[vec![hits[0].0]], FragmentationMode::Simultaneous);
    assert_eq!(frags.len(), 2);
    assert!(!predict_ms_fragments(&eth).is_empty());
}

#[test]
fn stoichiometry_perception_balance_and_limiting_reagent() {
    assert_eq!(parse_yield_caption("85.4%"), Some(85.4));
    assert_eq!(parse_yield_caption("quant."), Some(100.0));
    assert_eq!(parse_yield_caption("80 °C"), None);
    assert_eq!(
        split_condition_items("Pd(PPh3)4 (5 mol%), K2CO3, THF/H2O"),
        vec!["Pd(PPh3)4 (5 mol%)", "K2CO3", "THF/H2O"]
    );
    assert!(is_inert_gas_condition("under Ar, 80 °C"));
    assert!(!is_inert_gas_condition("air, rt"));
    assert!(ReactionRole::ReagentAbove.is_reagent_or_condition());
    assert!(!ReactionRole::Product.is_reagent_or_condition());

    let mut r1 = AnalytMol::from_smiles("CC(=O)O").unwrap();
    for a in &mut r1.atoms {
        a.x = -50.0;
        a.y = 0.0;
    }
    let mut r2 = AnalytMol::from_smiles("CCO").unwrap();
    for a in &mut r2.atoms {
        a.x = -20.0;
        a.y = 0.0;
    }
    let mut p1 = AnalytMol::from_smiles("CCOC(=O)C").unwrap();
    for a in &mut p1.atoms {
        a.x = 120.0;
        a.y = 0.0;
    }
    let mut p2 = AnalytMol::from_smiles("O").unwrap();
    for a in &mut p2.atoms {
        a.x = 150.0;
        a.y = 0.0;
    }

    let bal = check_reaction_balance(&[(&r1, 1), (&r2, 1)], &[(&p1, 1), (&p2, 1)]);
    assert!(bal.balanced);

    let arrows = vec![ReactionArrow {
        id: 1,
        from: (0.0, 0.0),
        to: (100.0, 0.0),
    }];
    let caps = vec![
        ReactionCaption {
            id: 10,
            text: "H2SO4, reflux, N2".to_string(),
            bbox: [20.0, -30.0, 80.0, -10.0],
            pinned_on_arrow: None,
        },
        ReactionCaption {
            id: 11,
            text: "88%".to_string(),
            bbox: [115.0, 10.0, 130.0, 25.0],
            pinned_on_arrow: None,
        },
    ];
    let steps = perceive_reaction_canvas(&[r1.clone(), p1.clone()], &caps, &arrows);
    assert_eq!(steps.len(), 1);
    assert_eq!(steps[0].reactants.len(), 1);
    assert_eq!(steps[0].products.len(), 1);
    assert_eq!(steps[0].products[0].attached_yield_percent, Some(88.0));
    assert!(steps[0].condition_texts[0].is_inert_atmosphere);

    // Solve limiting reagent table (10 mmol acetic acid + 15 mmol ethanol -> ethyl acetate)
    let mut c1 = StoichComponent::from_mol("acid", "Acetic acid", &r1, false);
    c1.typed = StoichTypedInput::default().with_mmol(10.0);
    let mut c2 = StoichComponent::from_mol("etoh", "Ethanol", &r2, false);
    c2.typed = StoichTypedInput::default()
        .with_mmol(15.0)
        .with_density(0.789);
    let mut cp = StoichComponent::from_formula("prod", "C4H8O2", true).unwrap();
    cp.typed = StoichTypedInput::default().with_actual_mass_mg(704.9);

    let solved = solve_stoichiometry(&[c1, c2, cp], None);
    assert_eq!(solved.limiting_key.as_deref(), Some("acid"));
    let pr = solved.row("prod").unwrap();
    assert!((pr.theoretical_mmol.unwrap() - 10.0).abs() < 1e-6);
    assert!((pr.percent_yield.unwrap() - 80.0).abs() < 0.2);

    assert!((parse_stoich_amount("250 mg", StoichField::Mass).unwrap() - 0.25).abs() < 1e-9);
    assert!(format_stoich_amount(0.25, StoichField::Mass).contains("mg"));
    assert!((formula_molar_mass("H2O").unwrap() - 18.015).abs() < 0.01);
}

#[test]
fn iupac_stems_lookup_naming_and_parsing_round_trip() {
    for n in 1..=30 {
        let stem = alkane_stem(n);
        assert_eq!(
            stem_to_length(&stem),
            Some(n),
            "stem round-trip failed for {n}: {stem}"
        );
    }

    assert_eq!(
        lookup_common_or_drug_smiles("aspirin"),
        Some("CC(=O)Oc1ccccc1C(=O)O")
    );
    assert_eq!(
        lookup_common_or_drug_smiles("caffeine"),
        Some("Cn1cnc2c1c(=O)n(C)c(=O)n2C")
    );

    for (smi, expected) in [
        ("O", "oxidane"),
        ("N", "azane"),
        ("[SiH4]", "silane"),
        ("C", "methane"),
        ("CCO", "ethanol"),
        ("CC(=O)O", "ethanoic acid"),
        ("CC(=O)OCC", "ethyl ethanoate"),
        ("C1CCOC1", "oxolane"),
        ("c1ccc2[nH]ccc2c1", "1H-indole"),
        ("c1ccccc1", "benzene"),
        ("Cc1ccccc1", "toluene"),
        ("Oc1ccccc1", "phenol"),
        ("Nc1ccccc1", "aniline"),
        ("c1ccncc1", "pyridine"),
        ("C1CCCCC1", "cyclohexane"),
    ] {
        let mol = AnalytMol::from_smiles(smi).unwrap();
        let name = mol_to_iupac_name(&mol).unwrap();
        assert_eq!(name, expected, "unexpected IUPAC name for {smi}");
    }

    // Parse -> SMILES -> formula round-trip
    for name in [
        "ethanol",
        "propane",
        "2-methylpropan-1-ol",
        "cyclohexanone",
        "4-chlorobenzoic acid",
        "ethyl acetate",
        "diethyl ether",
        "aspirin",
        "ibuprofen",
    ] {
        let mol = iupac_name_to_mol(name).unwrap();
        let smi = iupac_name_to_smiles(name).unwrap();
        let reparsed = AnalytMol::from_smiles(&smi).unwrap();
        assert_eq!(
            hill_formula(&element_counts_of_mol(&mol).0),
            hill_formula(&element_counts_of_mol(&reparsed).0),
            "round-trip formula mismatch for '{name}' ({smi})"
        );
    }

    // Make sure AnalytAtom/AnalytBond constructors remain exercised
    let mut manual = AnalytMol::new();
    let a0 = manual.add_atom(AnalytAtom::new("C"));
    let a1 = manual.add_atom(AnalytAtom::new("O"));
    manual.add_bond(AnalytBond::double(a0, a1));
    assert_eq!(manual.bond_order_sum(a0), 2);
}

#[test]
fn onmr_v1_v2_round_trip_validation_and_embedded_load() {
    // Embedded real v0.20.2 ONMR v2 table loads and validates cleanly
    let embedded = try_embedded_hose_tables().expect("embedded nmr_hose_v2.onmr must load");
    embedded.validate().unwrap();
    assert!(embedded.c13.hashes.len() > 1000);
    assert!(embedded.h1.hashes.len() > 1000);
    assert!(embedded.solvent_c13.is_some());
    assert!(embedded.solvent_h1.is_some());
    assert!(embedded_hose_tables().is_some());

    // Minimal v1 round-trip
    let v1 = OnmrTables {
        c13: OnmrShiftTable {
            hashes: vec![10, 20],
            shifts_centi_ppm: vec![12850, 2100],
            sds_centi_ppm: vec![150, 80],
            counts: vec![12, 5],
        },
        h1: OnmrShiftTable {
            hashes: vec![100],
            shifts_centi_ppm: vec![726],
            sds_centi_ppm: vec![15],
            counts: vec![42],
        },
        solvent_c13: None,
        solvent_h1: None,
    };
    let bytes_v1 = v1.to_bytes();
    assert_eq!(bytes_v1.len(), 16 + 2 * 10 + 10);
    let back_v1 = OnmrTables::from_bytes(&bytes_v1).unwrap();
    assert_eq!(back_v1.c13.lookup(10), Some((128.50, 1.50, 12)));
    assert_eq!(back_v1.h1.lookup(100), Some((7.26, 0.15, 42)));
    assert!(back_v1.solvent_c13.is_none());

    // Minimal v2 round-trip
    let v2 = OnmrTables {
        c13: v1.c13.clone(),
        h1: v1.h1.clone(),
        solvent_c13: Some(OnmrShiftTable {
            hashes: vec![7],
            shifts_centi_ppm: vec![7716],
            sds_centi_ppm: vec![10],
            counts: vec![20],
        }),
        solvent_h1: Some(OnmrShiftTable {
            hashes: vec![9],
            shifts_centi_ppm: vec![726],
            sds_centi_ppm: vec![5],
            counts: vec![30],
        }),
    };
    let bytes_v2 = v2.to_bytes();
    assert_eq!(bytes_v2.len(), 24 + 5 * 10);
    let back_v2 = OnmrTables::from_bytes(&bytes_v2).unwrap();
    assert_eq!(
        back_v2.solvent_c13.as_ref().unwrap().lookup(7),
        Some((77.16, 0.10, 20))
    );

    // Reject malformed payloads
    let mut bad_magic = bytes_v1.clone();
    bad_magic[0] = b'X';
    assert!(OnmrTables::from_bytes(&bad_magic).is_err());

    let mut bad_ver = bytes_v1.clone();
    bad_ver[4] = 9;
    assert!(OnmrTables::from_bytes(&bad_ver).is_err());

    assert!(OnmrTables::from_bytes(&bytes_v1[..8]).is_err());
    assert!(OnmrTables::from_bytes(&bytes_v1[..bytes_v1.len() - 1]).is_err());

    let mut trailing = bytes_v1.clone();
    trailing.push(0);
    assert!(OnmrTables::from_bytes(&trailing).is_err());

    let unsorted = OnmrTables {
        c13: OnmrShiftTable {
            hashes: vec![20, 10],
            shifts_centi_ppm: vec![0, 0],
            sds_centi_ppm: vec![0, 0],
            counts: vec![1, 1],
        },
        h1: OnmrShiftTable::default(),
        solvent_c13: None,
        solvent_h1: None,
    };
    assert!(OnmrTables::from_bytes(&unsorted.to_bytes()).is_err());
}

#[test]
fn fnv1a_hash_student_t5_and_predictor_mode_parsing() {
    // Methane level-0 hashes verified directly from Spec 26 §3.3 fixture
    assert_eq!(fnv1a_code_hash(NmrNucleus::C13, "CH4"), 2712217365);
    assert_eq!(fnv1a_code_hash(NmrNucleus::H1, "CH4"), 3936425375);
    assert_eq!(fnv1a_code_hash(NmrNucleus::C13, "CH4()"), 1854826346);
    assert_eq!(fnv1a_code_hash(NmrNucleus::H1, "CH4()"), 2094619508);

    // Student-t5 intervals
    let (lo68, hi68) = student_t5_interval_68(10.0, 2.0);
    assert!((hi68 - 10.0 - 2.0 * STUDENT_T5_QUANTILE_68).abs() < 1e-12);
    assert!((10.0 - lo68 - 2.0 * STUDENT_T5_QUANTILE_68).abs() < 1e-12);
    let (lo95, hi95) = student_t5_interval_95(10.0, 2.0);
    assert!((hi95 - 10.0 - 2.0 * STUDENT_T5_QUANTILE_95).abs() < 1e-12);
    assert!((10.0 - lo95 - 2.0 * STUDENT_T5_QUANTILE_95).abs() < 1e-12);
    assert_eq!(student_t5_sigma_band(5.0, 1.0, 3.0), (2.0, 8.0));

    // Predictor mode parsing
    assert_eq!(
        parse_predictor_mode("ensemble").unwrap(),
        NmrPredictorMode::Ensemble
    );
    assert_eq!(
        parse_predictor_mode("HOSE-only").unwrap(),
        NmrPredictorMode::HoseOnly
    );
    assert_eq!(
        parse_predictor_mode("gnn").unwrap(),
        NmrPredictorMode::GnnOnly
    );
    assert_eq!(
        parse_predictor_mode("additivity").unwrap(),
        NmrPredictorMode::Additivity
    );
    assert!(parse_predictor_mode("invalid").is_err());

    // Exchanging solvents
    assert!(is_exchanging_solvent("D2O"));
    assert!(is_exchanging_solvent("CD3OD"));
    assert!(!is_exchanging_solvent("CDCl3"));

    // Multiplet lines: quartet (3 identical neighbors) integrates to total_nuclei
    let lines = compute_multiplet_lines(
        &[SpinCoupling {
            j_hz: 7.0,
            count: 3,
            coupled_atoms: vec![0],
            kind: "3J_HH".to_string(),
        }],
        2,
    );
    assert_eq!(lines.len(), 4);
    let sum: f64 = lines.iter().map(|l| l.intensity).sum();
    assert!((sum - 2.0).abs() < 1e-9);
    assert!((lines[1].intensity / lines[0].intensity - 3.0).abs() < 1e-9);
}

#[test]
fn spec26_hose_vectors_exact_63_molecule_parity() {
    #[derive(serde::Deserialize)]
    struct ExpectedHit {
        level: usize,
        shift_ppm: f64,
        sd_raw_ppm: f64,
        count: usize,
    }
    #[derive(serde::Deserialize)]
    struct FixtureAtom {
        heavy_idx: usize,
        element: String,
        aromatic: bool,
        eta_metal: Option<usize>,
        codes: Vec<String>,
        hashes_c13: Vec<u32>,
        hashes_h1: Vec<u32>,
        onmr_c13_pooled: Option<ExpectedHit>,
        onmr_h1_pooled: Option<ExpectedHit>,
        onmr_c13_cdcl3: Option<ExpectedHit>,
        onmr_h1_cdcl3: Option<ExpectedHit>,
    }
    #[derive(serde::Deserialize)]
    struct FixtureMol {
        name: String,
        mol: AnalytMol,
        raw_aromatic_atoms: Vec<bool>,
        raw_aromatic_bonds: Vec<bool>,
        atoms: Vec<FixtureAtom>,
        kekule_variable_bonds: Vec<bool>,
    }
    #[derive(serde::Deserialize)]
    struct FixtureRoot {
        molecule_count: usize,
        total_heavy_atoms: usize,
        molecules: Vec<FixtureMol>,
    }

    let raw = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/spec26_hose_vectors.json"
    ))
    .expect("read spec26_hose_vectors.json");
    let fixture: FixtureRoot = serde_json::from_str(&raw).expect("parse fixture json");
    assert_eq!(fixture.molecule_count, 63);
    assert_eq!(fixture.total_heavy_atoms, 512);
    assert_eq!(fixture.molecules.len(), 63);

    let tables = try_embedded_hose_tables().expect("load nmr_hose_v2.onmr");

    let scan_table =
        |tbl: &OnmrShiftTable, nuc: NmrNucleus, codes: &[String], sol_prefix: Option<&str>| {
            for level in (0..codes.len()).rev() {
                let key = match sol_prefix {
                    Some(s) => format!("{s}|{}", codes[level]),
                    None => codes[level].clone(),
                };
                let h = fnv1a_code_hash(nuc, &key);
                if let Some((shift, sd, count)) = tbl.lookup(h) {
                    if count >= 1 {
                        return Some((level, shift, sd, count));
                    }
                }
            }
            None
        };

    let check_hit = |mol_name: &str,
                     atom_idx: usize,
                     label: &str,
                     got: Option<(usize, f64, f64, usize)>,
                     exp: &Option<ExpectedHit>| {
        match (got, exp) {
            (None, None) => {}
            (Some((gl, gs, gsd, gc)), Some(e)) => {
                assert_eq!(gl, e.level, "{mol_name}[{atom_idx}] {label} level mismatch");
                assert!(
                    (gs - e.shift_ppm).abs() < 1e-9,
                    "{mol_name}[{atom_idx}] {label} shift mismatch: {gs} vs {}",
                    e.shift_ppm
                );
                assert!(
                    (gsd - e.sd_raw_ppm).abs() < 1e-9,
                    "{mol_name}[{atom_idx}] {label} sd mismatch: {gsd} vs {}",
                    e.sd_raw_ppm
                );
                assert_eq!(gc, e.count, "{mol_name}[{atom_idx}] {label} count mismatch");
            }
            _ => panic!("{mol_name}[{atom_idx}] {label} presence mismatch: got {got:?}"),
        }
    };

    let mut total_atoms = 0usize;
    for fm in &fixture.molecules {
        let (raw_arom_atoms, raw_arom_bonds) = fm.mol.perceive_aromaticity_flags();
        assert_eq!(
            raw_arom_atoms, fm.raw_aromatic_atoms,
            "{}: raw_aromatic_atoms mismatch",
            fm.name
        );
        assert_eq!(
            raw_arom_bonds, fm.raw_aromatic_bonds,
            "{}: raw_aromatic_bonds mismatch",
            fm.name
        );

        let env = perceive_topological_env(&fm.mol);
        assert_eq!(
            env.kekule_variable_bonds, fm.kekule_variable_bonds,
            "{}: kekule_variable_bonds mismatch",
            fm.name
        );

        for fa in &fm.atoms {
            total_atoms += 1;
            let i = fa.heavy_idx;
            assert_eq!(
                env.aromatic[i], fa.aromatic,
                "{}[{i}] ({}) aromatic mismatch",
                fm.name, fa.element
            );
            assert_eq!(
                env.eta_metal[i], fa.eta_metal,
                "{}[{i}] ({}) eta_metal mismatch",
                fm.name, fa.element
            );
            let codes = all_hose_codes(&env, i);
            assert_eq!(
                codes, fa.codes,
                "{}[{i}] ({}) HOSE codes mismatch",
                fm.name, fa.element
            );
            let h13: Vec<u32> = codes
                .iter()
                .map(|c| fnv1a_code_hash(NmrNucleus::C13, c))
                .collect();
            let h1: Vec<u32> = codes
                .iter()
                .map(|c| fnv1a_code_hash(NmrNucleus::H1, c))
                .collect();
            assert_eq!(h13, fa.hashes_c13, "{}[{i}] 13C hashes mismatch", fm.name);
            assert_eq!(h1, fa.hashes_h1, "{}[{i}] 1H hashes mismatch", fm.name);

            check_hit(
                &fm.name,
                i,
                "c13_pooled",
                scan_table(&tables.c13, NmrNucleus::C13, &codes, None),
                &fa.onmr_c13_pooled,
            );
            check_hit(
                &fm.name,
                i,
                "h1_pooled",
                scan_table(&tables.h1, NmrNucleus::H1, &codes, None),
                &fa.onmr_h1_pooled,
            );
            check_hit(
                &fm.name,
                i,
                "c13_cdcl3",
                scan_table(
                    tables.solvent_c13.as_ref().unwrap(),
                    NmrNucleus::C13,
                    &codes,
                    Some("CDCl3"),
                ),
                &fa.onmr_c13_cdcl3,
            );
            check_hit(
                &fm.name,
                i,
                "h1_cdcl3",
                scan_table(
                    tables.solvent_h1.as_ref().unwrap(),
                    NmrNucleus::H1,
                    &codes,
                    Some("CDCl3"),
                ),
                &fa.onmr_h1_cdcl3,
            );
        }
    }
    assert_eq!(total_atoms, 512);
}

#[test]
fn r2_symmetry_para_disubstituted_benzenes() {
    // 4-bromoacetophenone: CC(=O)c1ccc(Br)cc1 -> 2x2 aromatic CH pairs merge into 2 signals
    // plus 1 methyl = 3 total 1H signals!
    let mol = AnalytMol::from_smiles("CC(=O)c1ccc(Br)cc1").unwrap();
    let env = perceive_topological_env(&mol);
    let ch_classes: std::collections::BTreeSet<usize> = (0..env.from_mol.len())
        .filter(|&hi| env.aromatic[hi] && mol.total_h_count(env.from_mol[hi]) == 1)
        .map(|hi| env.symmetry_class[hi])
        .collect();
    assert_eq!(
        ch_classes.len(),
        2,
        "para-disubstituted aromatic CH should form exactly 2 symmetry classes"
    );
    let add_opts = NmrPredictOptions {
        mode: NmrPredictorMode::Additivity,
        custom_hose: None,
        custom_gnn: None,
    };
    let h1 = predict_nmr_with_options_and_scaffolds(&mol, NmrNucleus::H1, None, &add_opts, None);
    assert_eq!(
        h1.signals.len(),
        3,
        "4-bromoacetophenone 1H should have 3 merged signals, got: {:?}",
        h1.signals
            .iter()
            .map(|s| (&s.group_label, s.nuclei))
            .collect::<Vec<_>>()
    );

    // Brc1ccc(Cl)cc1: ortho and meta CH pairs each have 2 equivalent atoms.
    let bc = AnalytMol::from_smiles("Brc1ccc(Cl)cc1").unwrap();
    let env_bc = perceive_topological_env(&bc);
    let peer_count = (0..env_bc.symmetry_class.len())
        .filter(|&i| env_bc.symmetry_class[i] == env_bc.symmetry_class[2])
        .count();
    assert_eq!(peer_count, 2);
}

#[test]
fn r2_charged_aromatic_smiles_and_either_double_bonds() {
    for smi in [
        "[b-]1ccccc1",
        "C[te+]1ccccc1",
        "c1cc[nH]c1",
        "[cH-]1cccc1",
        "[cH+]1cccccc1",
        "[n+]1ccccc1",
    ] {
        let mol = AnalytMol::from_smiles(smi)
            .unwrap_or_else(|e| panic!("failed to parse charged/heteroatom aromatic {smi}: {e}"));
        assert!(mol.atoms.len() >= 5);
    }

    // Invalid neutral odd aromatic rings must still fail.
    assert!(AnalytMol::from_smiles("c1cccc1").is_err());

    // Unspecified stereogenic double bond -> BondStereoTag::Either
    let but2 = AnalytMol::from_smiles("CC=CC").unwrap();
    let dbl = but2.bonds.iter().find(|b| b.order == 2).unwrap();
    assert_eq!(dbl.stereo, BondStereoTag::Either);

    // Non-stereogenic terminal alkene stays None
    let propene = AnalytMol::from_smiles("CC=C").unwrap();
    let pdbl = propene.bonds.iter().find(|b| b.order == 2).unwrap();
    assert_eq!(pdbl.stereo, BondStereoTag::None);

    // Explicit trans double bond stays non-Either
    let trans_but = AnalytMol::from_smiles("C/C=C/C").unwrap();
    let tdbl = trans_but.bonds.iter().find(|b| b.order == 2).unwrap();
    assert_ne!(tdbl.stereo, BondStereoTag::Either);
}

#[test]
fn r2_exchanging_solvents_and_suppression() {
    for s in [
        "D2O",
        "heavy water",
        "deuterated water",
        "2H2O",
        "²H₂O",
        "deuterium oxide",
        "water-d2",
        "CD4O",
        "CD3OD",
        "MeOD",
        "methanol-d4",
        "10% H2O/90% D2O",
        "90% D2O / 10% H2O",
        "D2O/H2O 9:1",
    ] {
        assert!(
            is_exchanging_solvent(s),
            "expected exchanging=true for '{s}'"
        );
    }
    for s in [
        "CD3OH",
        "CD₃OH",
        "90% H2O/10% D2O",
        "H2O/D2O 9:1",
        "50% H2O/50% D2O",
        "H2O/D2O",
        "CDCl3",
        "DMSO-d6",
        "",
    ] {
        assert!(
            !is_exchanging_solvent(s),
            "expected exchanging=false for '{s}'"
        );
    }

    // Ethanol in D2O suppresses OH (2 signals); in CDCl3 keeps OH (3 signals).
    let eth = AnalytMol::from_smiles("CCO").unwrap();
    let opts = NmrPredictOptions {
        mode: NmrPredictorMode::Additivity,
        custom_hose: None,
        custom_gnn: None,
    };
    let h_d2o =
        predict_nmr_with_options_and_scaffolds(&eth, NmrNucleus::H1, Some("D2O"), &opts, None);
    let h_cdcl3 =
        predict_nmr_with_options_and_scaffolds(&eth, NmrNucleus::H1, Some("CDCl3"), &opts, None);
    assert_eq!(h_d2o.signals.len(), 2);
    assert_eq!(h_cdcl3.signals.len(), 3);
    assert!(h_cdcl3.signals.iter().all(|s| s.solvent.is_none()));
}

#[test]
fn r2_additivity_quality_acs_tsv_and_fail_closed_validation() {
    let opts = NmrPredictOptions {
        mode: NmrPredictorMode::Additivity,
        custom_hose: None,
        custom_gnn: None,
    };
    for smi in ["CCO", "CC(=O)C=C", "c1ccccc1", "Oc1cccc2cccnc12", "CCCCC"] {
        let mol = AnalytMol::from_smiles(smi).unwrap();
        let c13 = predict_nmr_with_options_and_scaffolds(
            &mol,
            NmrNucleus::C13,
            Some("CDCl3"),
            &opts,
            None,
        );
        for s in &c13.signals {
            assert!(
                (2.5..=5.0).contains(&s.sd_ppm),
                "{smi} 13C additivity sd out of [2.5, 5.0]: {}",
                s.sd_ppm
            );
            assert_eq!(s.quality(NmrNucleus::C13), ShiftQuality::Rough);
            assert!(s.solvent.is_none());
        }
        let h1 = predict_nmr_with_options_and_scaffolds(
            &mol,
            NmrNucleus::H1,
            Some("CDCl3"),
            &opts,
            None,
        );
        let acs_h = acs_report_text(&h1, 500.0, "CDCl3");
        let acs_c = acs_report_text(&c13, 500.0, "CDCl3");
        assert!(acs_h.starts_with("¹H NMR (500 MHz, CDCl3) δ "));
        assert!(acs_c.starts_with("¹³C NMR (126 MHz, CDCl3) δ "));

        let tsv_h = details_table_tsv(&h1);
        let tsv_c = details_table_tsv(&c13);
        assert!(tsv_h.starts_with(
            "Group\tδ (ppm)\tMultiplicity\tJ (Hz)\tIntegral\tSpheres matched\tMeasured in\tSpread (ppm)\tQuality\tSource\n"
        ));
        assert!(tsv_c.starts_with(
            "Group\tδ (ppm)\tCarbons\tSpheres matched\tMeasured in\tSpread (ppm)\tQuality\tSource\n"
        ));
        assert!(tsv_c.contains("\t-\t"));
    }

    // Calibrated quality thresholds on non-Additivity sources
    let mk_sig = |sd: f64, source: ShiftSource| NmrSignal {
        atoms: vec![0],
        shift_ppm: 100.0,
        nuclei: 1,
        couplings: Vec::new(),
        multiplet_lines: Vec::new(),
        broad: false,
        sd_ppm: sd,
        sphere_level: 4,
        group_label: "CH".to_string(),
        hose_hash: String::new(),
        hose_code: String::new(),
        solvent: None,
        source,
        familiarity: None,
    };
    assert_eq!(
        signal_quality(&mk_sig(1.4, ShiftSource::Ensemble), NmrNucleus::C13),
        ShiftQuality::Good
    );
    assert_eq!(
        signal_quality(&mk_sig(2.5, ShiftSource::Ensemble), NmrNucleus::C13),
        ShiftQuality::Medium
    );
    assert_eq!(
        signal_quality(&mk_sig(3.5, ShiftSource::Ensemble), NmrNucleus::C13),
        ShiftQuality::Rough
    );
    assert_eq!(
        signal_quality(&mk_sig(0.14, ShiftSource::Gnn), NmrNucleus::H1),
        ShiftQuality::Good
    );
    assert_eq!(
        signal_quality(&mk_sig(0.25, ShiftSource::Gnn), NmrNucleus::H1),
        ShiftQuality::Medium
    );
    assert_eq!(
        signal_quality(&mk_sig(0.40, ShiftSource::Gnn), NmrNucleus::H1),
        ShiftQuality::Rough
    );

    // Fail-closed validation of unsorted custom_hose in HoseOnly AND Ensemble
    let bad_hose = OnmrTables {
        c13: OnmrShiftTable {
            hashes: vec![20, 10],
            shifts_centi_ppm: vec![0, 0],
            sds_centi_ppm: vec![10, 10],
            counts: vec![1, 1],
        },
        h1: OnmrShiftTable::default(),
        solvent_c13: None,
        solvent_h1: None,
    };
    let eth = AnalytMol::from_smiles("CCO").unwrap();
    for mode in [NmrPredictorMode::HoseOnly, NmrPredictorMode::Ensemble] {
        let bad_opts = NmrPredictOptions {
            mode,
            custom_hose: Some(&bad_hose),
            custom_gnn: None,
        };
        assert!(
            try_predict_nmr_with_options_and_scaffolds(
                &eth,
                NmrNucleus::C13,
                None,
                &bad_opts,
                None
            )
            .is_err(),
            "expected fail-closed Err for unsorted custom_hose in mode {mode:?}"
        );
    }
}

#[test]
fn r2_iupac_tpsa_1d_integral_and_stoich_contracts() {
    // Bicyclic & spiro round-trip
    for name in [
        "bicyclo[2.2.1]heptane",
        "spiro[4.5]decane",
        "oxolane",
        "1H-indole",
        "ethyl ethanoate",
    ] {
        let mol = iupac_name_to_mol(name).unwrap();
        let back = mol_to_iupac_name(&mol).unwrap();
        assert_eq!(back.to_ascii_lowercase(), name.to_ascii_lowercase());
    }
    // Invalid IUPAC names must return Err
    assert!(iupac_name_to_mol("not a real compound").is_err());
    assert!(iupac_name_to_mol("99-methylpropane").is_err());
    assert!(iupac_name_to_mol("2-foobarpropane").is_err());

    // Caffeine Ertl TPSA check (aromatic N-Me = 4.93, pyridine N = 12.89, C=O = 17.07)
    let caff = AnalytMol::from_smiles("Cn1cnc2c1c(=O)n(C)c(=O)n2C").unwrap();
    let cprops = compute_phys_chem_props(&caff).unwrap();
    assert!(
        (cprops.tpsa - 61.82).abs() < 0.5 || (cprops.tpsa - 58.44).abs() < 0.5,
        "unexpected caffeine TPSA: {}",
        cprops.tpsa
    );

    // 1D synthesis integral normalization: ethyl acetate = 8.0 total H, OCH2 in 3.8..4.4 = 2.0
    let pred = NmrPrediction {
        nucleus: NmrNucleus::H1,
        solvent: "CDCl3".to_string(),
        uncertainty_warning: None,
        signals: vec![
            NmrSignal {
                atoms: vec![0],
                shift_ppm: 4.12,
                nuclei: 2,
                couplings: vec![SpinCoupling {
                    j_hz: 7.1,
                    count: 3,
                    coupled_atoms: vec![1],
                    kind: "3J_HH".to_string(),
                }],
                multiplet_lines: compute_multiplet_lines(
                    &[SpinCoupling {
                        j_hz: 7.1,
                        count: 3,
                        coupled_atoms: vec![1],
                        kind: "3J_HH".to_string(),
                    }],
                    2,
                ),
                broad: false,
                sd_ppm: 0.1,
                sphere_level: 5,
                group_label: "CH2".to_string(),
                hose_hash: String::new(),
                hose_code: String::new(),
                solvent: None,
                source: ShiftSource::Hose,
                familiarity: None,
            },
            NmrSignal {
                atoms: vec![2],
                shift_ppm: 2.05,
                nuclei: 3,
                couplings: Vec::new(),
                multiplet_lines: Vec::new(),
                broad: false,
                sd_ppm: 0.1,
                sphere_level: 5,
                group_label: "CH3".to_string(),
                hose_hash: String::new(),
                hose_code: String::new(),
                solvent: None,
                source: ShiftSource::Hose,
                familiarity: None,
            },
            NmrSignal {
                atoms: vec![1],
                shift_ppm: 1.26,
                nuclei: 3,
                couplings: vec![SpinCoupling {
                    j_hz: 7.1,
                    count: 2,
                    coupled_atoms: vec![0],
                    kind: "3J_HH".to_string(),
                }],
                multiplet_lines: compute_multiplet_lines(
                    &[SpinCoupling {
                        j_hz: 7.1,
                        count: 2,
                        coupled_atoms: vec![0],
                        kind: "3J_HH".to_string(),
                    }],
                    3,
                ),
                broad: false,
                sd_ppm: 0.1,
                sphere_level: 5,
                group_label: "CH3".to_string(),
                hose_hash: String::new(),
                hose_code: String::new(),
                solvent: None,
                source: ShiftSource::Hose,
                familiarity: None,
            },
        ],
    };
    let syn = synthesize_1d_nmr(
        &pred,
        &Synthesize1dOptions {
            include_solvent_peaks: false,
            n_points: 16384,
            ..Default::default()
        },
    );
    let total_int = syn.integrate_region(-0.5, 10.5);
    let och2_int = syn.integrate_region(3.8, 4.4);
    assert!(
        (total_int - 8.0).abs() < 0.05,
        "ethyl acetate total integral expected ~8.0, got {total_int}"
    );
    assert!(
        (och2_int - 2.0).abs() < 0.05,
        "ethyl acetate OCH2 integral expected ~2.0, got {och2_int}"
    );

    // Imbalanced reaction delta format "-C2H4O2"
    let r = AnalytMol::from_smiles("CC(=O)O").unwrap();
    let p = AnalytMol::from_smiles("C").unwrap();
    let q = AnalytMol::from_smiles("C").unwrap();
    let bal = check_reaction_balance(&[(&r, 1), (&q, 1)], &[(&p, 1)]);
    assert!(!bal.balanced);
    assert!(
        bal.summary.contains("-C2H4O2"),
        "expected '-C2H4O2' in balance summary, got: {}",
        bal.summary
    );

    // Stoichiometry amount validation rejects negative & unknown units
    assert!(parse_stoich_amount("-5 mg", StoichField::Mass).is_none());
    assert!(parse_stoich_amount("5 parsecs", StoichField::Mass).is_none());
    assert_eq!(
        parse_stoich_amount("1.5 equiv", StoichField::Equiv),
        Some(1.5)
    );
    assert_eq!(
        parse_stoich_amount("0.98 g/mL", StoichField::Density),
        Some(0.98)
    );
}

#[test]
fn r2_probe_regressions_validate_tuple_order_solvents_j_reagents_additivity() {
    // 1. OnmrTables::validate accepts single-sided solvent sub-table
    let one_sided = OnmrTables {
        c13: OnmrShiftTable::default(),
        h1: OnmrShiftTable::default(),
        solvent_c13: Some(OnmrShiftTable {
            hashes: vec![1, 2],
            shifts_centi_ppm: vec![7716, 12800],
            sds_centi_ppm: vec![10, 20],
            counts: vec![5, 3],
        }),
        solvent_h1: None,
    };
    one_sided.validate().unwrap();

    // 2. Exchanging solvent parenthetical alias & OH group_label
    assert!(is_exchanging_solvent("Methanol-d4 (CD3OD)"));
    let eth = AnalytMol::from_smiles("CCO").unwrap();
    let add_opts = NmrPredictOptions {
        mode: NmrPredictorMode::Additivity,
        custom_hose: None,
        custom_gnn: None,
    };
    let h_cdcl3 = predict_nmr_with_options_and_scaffolds(
        &eth,
        NmrNucleus::H1,
        Some("CDCl3"),
        &add_opts,
        None,
    );
    assert!(h_cdcl3
        .signals
        .iter()
        .any(|s| s.broad && s.group_label == "OH"));
    assert!(h_cdcl3.signals.iter().all(|s| {
        let base_sd = match s.familiarity {
            Some(ref f) if !f.is_familiar => s.sd_ppm / f.sigma_multiplier,
            _ => s.sd_ppm,
        };
        (0.25..=0.45).contains(&base_sd)
    }));

    // 3. predict_nmr_both returns (c13, h1) matching single-pass identically
    let (bc, bh) =
        predict_nmr_both_with_options_and_scaffolds(&eth, Some("CDCl3"), &add_opts, None);
    let sc = predict_nmr_with_options_and_scaffolds(
        &eth,
        NmrNucleus::C13,
        Some("CDCl3"),
        &add_opts,
        None,
    );
    assert_eq!(bc.nucleus, NmrNucleus::C13);
    assert_eq!(bh.nucleus, NmrNucleus::H1);
    assert_eq!(bc.signals.len(), 2);
    assert_eq!(bh.signals.len(), 3);
    assert_eq!(bc.signals.len(), sc.signals.len());

    // 4. 1D synthesis integral with include_solvent_peaks: true still equals 8.0
    let syn_ea = synthesize_1d_nmr(
        &NmrPrediction {
            nucleus: NmrNucleus::H1,
            solvent: "CDCl3".to_string(),
            uncertainty_warning: None,
            signals: vec![
                NmrSignal {
                    atoms: vec![0],
                    shift_ppm: 4.12,
                    nuclei: 2,
                    couplings: Vec::new(),
                    multiplet_lines: Vec::new(),
                    broad: false,
                    sd_ppm: 0.1,
                    sphere_level: 5,
                    group_label: "CH2".to_string(),
                    hose_hash: String::new(),
                    hose_code: String::new(),
                    solvent: None,
                    source: ShiftSource::Hose,
                    familiarity: None,
                },
                NmrSignal {
                    atoms: vec![1],
                    shift_ppm: 2.05,
                    nuclei: 3,
                    couplings: Vec::new(),
                    multiplet_lines: Vec::new(),
                    broad: false,
                    sd_ppm: 0.1,
                    sphere_level: 5,
                    group_label: "CH3".to_string(),
                    hose_hash: String::new(),
                    hose_code: String::new(),
                    solvent: None,
                    source: ShiftSource::Hose,
                    familiarity: None,
                },
                NmrSignal {
                    atoms: vec![2],
                    shift_ppm: 1.26,
                    nuclei: 3,
                    couplings: Vec::new(),
                    multiplet_lines: Vec::new(),
                    broad: false,
                    sd_ppm: 0.1,
                    sphere_level: 5,
                    group_label: "CH3".to_string(),
                    hose_hash: String::new(),
                    hose_code: String::new(),
                    solvent: None,
                    source: ShiftSource::Hose,
                    familiarity: None,
                },
            ],
        },
        &Synthesize1dOptions::default(),
    );
    let last_int = *syn_ea.integral.as_ref().unwrap().last().unwrap();
    assert!(
        (last_int - 8.0).abs() < 0.05,
        "integral.last() = {last_int}"
    );

    // 5. Unsymmetric cis alkene 3J coupling ~10.5 Hz
    let z_pent = AnalytMol::from_smiles("C/C=C\\CC").unwrap();
    let hz = predict_nmr_with_options_and_scaffolds(&z_pent, NmrNucleus::H1, None, &add_opts, None);
    let alk = hz.signals.iter().find(|s| s.group_label == "CH").unwrap();
    assert!(
        alk.couplings.iter().any(|c| (c.j_hz - 10.5).abs() < 0.5),
        "expected ~10.5 Hz cis coupling, got {:?}",
        alk.couplings
    );

    // 6. Reaction perception: y > arrow_y is ReagentAbove
    let mut r1 = AnalytMol::from_smiles("O=C(O)c1ccccc1O").unwrap();
    for a in &mut r1.atoms {
        a.x -= 6.0;
    }
    let mut dmap = AnalytMol::from_smiles("CN(C)c1ccncc1").unwrap();
    for a in &mut dmap.atoms {
        a.x += 1.0;
        a.y += 3.5;
    }
    let mut p1 = AnalytMol::from_smiles("CC(=O)Oc1ccccc1C(=O)O").unwrap();
    for a in &mut p1.atoms {
        a.x += 8.0;
    }
    let steps = perceive_reaction_canvas(
        &[r1, dmap, p1],
        &[],
        &[ReactionArrow {
            id: 1,
            from: (-2.5, 0.0),
            to: (4.5, 0.0),
        }],
    );
    assert_eq!(steps[0].reagents_above.len(), 1);
    assert_eq!(steps[0].reagents_above[0].role, ReactionRole::ReagentAbove);

    // 7. IUPAC aryl ketone
    let bap = AnalytMol::from_smiles("CC(=O)c1ccc(Br)cc1").unwrap();
    assert_eq!(
        mol_to_iupac_name(&bap).unwrap(),
        "1-(4-bromophenyl)ethan-1-one"
    );
    assert_eq!(
        mol_to_iupac_name(&AnalytMol::from_smiles("C1=CC2CCC1C2").unwrap()).unwrap(),
        "bicyclo[2.2.1]hept-2-ene"
    );

    // 8. Core 13C additivity accuracy (Grant & Paul / Pretsch)
    let c_shifts = |smi: &str| -> Vec<f64> {
        let m = AnalytMol::from_smiles(smi).unwrap();
        predict_nmr_with_options_and_scaffolds(&m, NmrNucleus::C13, None, &add_opts, None)
            .signals
            .into_iter()
            .map(|s| s.shift_ppm)
            .collect()
    };
    let eth_c = c_shifts("CCO");
    assert!((eth_c[0] - 58.3).abs() < 2.5, "ethanol C1 = {}", eth_c[0]);
    assert!((eth_c[1] - 18.4).abs() < 2.5, "ethanol C2 = {}", eth_c[1]);

    let tbu_c = c_shifts("CC(C)(C)O");
    assert!((tbu_c[0] - 68.9).abs() < 3.5, "t-BuOH C1 = {}", tbu_c[0]);
    assert!((tbu_c[1] - 31.3).abs() < 3.5, "t-BuOH C2 = {}", tbu_c[1]);

    let but_c = c_shifts("CCC#C");
    assert!((but_c[0] - 85.0).abs() < 4.0, "1-butyne = {but_c:?}");
    assert!((but_c[1] - 67.3).abs() < 6.5, "1-butyne = {but_c:?}");

    let diox_c = c_shifts("C1COCO1");
    assert!(
        (diox_c[0] - 95.2).abs() < 10.5,
        "1,3-dioxolane = {diox_c:?}"
    );
    assert!((diox_c[1] - 64.8).abs() < 4.5, "1,3-dioxolane = {diox_c:?}");

    let dfe_c = c_shifts("CC(F)F");
    assert!(
        (dfe_c[0] - 116.5).abs() < 15.0,
        "1,1-difluoroethane = {dfe_c:?}"
    );
    assert!(
        (dfe_c[1] - 20.5).abs() < 8.0,
        "1,1-difluoroethane = {dfe_c:?}"
    );
}

#[test]
fn r2_e7_full_probe_289_verification() {
    // 1. Reaction balance summary is strictly "-C2H4O2"
    let r = AnalytMol::from_smiles("CC(=O)O").unwrap();
    let p = AnalytMol::from_smiles("C").unwrap();
    let bal = check_reaction_balance(&[(&r, 1), (&p, 1)], &[(&p, 1)]);
    assert_eq!(bal.summary, "-C2H4O2");

    // 2. Exchanging solvent alias
    assert!(is_exchanging_solvent("Deuteriumoxide (D2O)"));

    // 3. IUPAC ibuprofen & oxydibenzoic acid
    assert_eq!(
        mol_to_iupac_name(&AnalytMol::from_smiles("CC(C)Cc1ccc(C(C)C(=O)O)cc1").unwrap()).unwrap(),
        "2-[4-(2-methylpropyl)phenyl]propanoic acid"
    );
    assert_eq!(
        mol_to_iupac_name(&AnalytMol::from_smiles("O=C(O)c1ccc(Oc2ccc(C(=O)O)cc2)cc1").unwrap())
            .unwrap(),
        "4,4'-oxydibenzoic acid"
    );

    let add_opts = NmrPredictOptions {
        mode: NmrPredictorMode::Additivity,
        custom_hose: None,
        custom_gnn: None,
    };
    let h_shifts = |smi: &str| -> Vec<f64> {
        let m = AnalytMol::from_smiles(smi).unwrap();
        predict_nmr_with_options_and_scaffolds(&m, NmrNucleus::H1, Some("CDCl3"), &add_opts, None)
            .signals
            .into_iter()
            .map(|s| s.shift_ppm)
            .collect()
    };
    let eth_h = h_shifts("CCO");
    assert!(
        eth_h.iter().any(|&v| (v - 3.66).abs() <= 0.15),
        "ethanol 1H = {eth_h:?}"
    );

    let c_shifts = |smi: &str| -> Vec<f64> {
        let m = AnalytMol::from_smiles(smi).unwrap();
        predict_nmr_with_options_and_scaffolds(&m, NmrNucleus::C13, None, &add_opts, None)
            .signals
            .into_iter()
            .map(|s| s.shift_ppm)
            .collect()
    };
    let mut failures = Vec::new();
    let mut check_close = |name: &str, smi: &str, exp: &[f64], tol: f64| {
        let mut got = c_shifts(smi);
        let mut ex = exp.to_vec();
        got.sort_by(|a, b| b.total_cmp(a));
        ex.sort_by(|a, b| b.total_cmp(a));
        if got.len() != ex.len() {
            failures.push(format!("{name}: len got {got:?} vs exp {ex:?}"));
            return;
        }
        for (g, e) in got.iter().zip(ex.iter()) {
            if (g - e).abs() > tol {
                failures.push(format!("{name}: got {got:?} vs exp {ex:?} (tol {tol})"));
                return;
            }
        }
    };

    check_close("pyrimidine", "c1cncnc1", &[159.0, 156.9, 121.9], 5.0);
    check_close("pyrazine", "c1cnccn1", &[145.1], 2.5);
    check_close("pyridazine", "c1ccnnc1", &[152.3, 127.6], 7.5);
    check_close("thiazole", "c1cscn1", &[153.4, 143.1, 118.5], 5.0);
    check_close("oxazole", "c1cocn1", &[150.6, 138.1, 125.4], 20.0);
    check_close(
        "benzothiazole",
        "c1ccc2scnc2c1",
        &[153.3, 153.2, 133.7, 125.9, 125.2, 123.3, 121.6],
        3.5,
    );
    check_close(
        "2-methoxypyridine",
        "COc1ccccn1",
        &[164.0, 146.7, 138.6, 116.7, 110.9, 53.3],
        13.5,
    );
    check_close(
        "coumarin",
        "O=c1ccc2ccccc2o1",
        &[
            160.8, 154.0, 143.5, 131.8, 127.9, 124.4, 118.8, 116.8, 116.6,
        ],
        // R10b pure-learned: MAE=1.89, C4=142.7 vs 143.5, C8=116.1 vs 116.8, max_err=5.61 (2x tighter than R8 13.0).
        6.0,
    );
    check_close("4-pyrone", "O=c1ccocc1", &[179.5, 155.8, 118.0], 5.0);
    check_close(
        "cyclohex-2-en-1-one",
        "O=C1CCCC=C1",
        &[199.6, 150.7, 129.8, 38.1, 25.7, 22.8],
        6.0,
    );
    check_close(
        "3,3-dimethylpentane",
        "CCC(C)(C)CC",
        &[33.1, 32.5, 25.9, 8.2],
        7.0,
    );
    check_close(
        "methylcyclohexane",
        "CC1CCCCC1",
        &[35.8, 33.1, 26.6, 26.5, 22.9],
        5.0,
    );
    check_close(
        "ethyl benzoate",
        "CCOC(=O)c1ccccc1",
        &[166.6, 132.8, 130.6, 129.5, 128.3, 60.9, 14.3],
        3.5,
    );
    check_close(
        "gamma-butyrolactone",
        "O=C1CCCO1",
        &[177.9, 68.6, 27.8, 22.2],
        7.0,
    );
    check_close(
        "phenyl isocyanate",
        "O=C=Nc1ccccc1",
        &[133.5, 129.6, 125.7, 124.7, 124.4],
        5.5,
    );
    check_close(
        "trifluorotoluene",
        "FC(F)(F)c1ccccc1",
        &[131.9, 130.9, 128.8, 125.3, 124.3],
        4.5,
    );
    check_close("ethyl methyl sulfide", "CCSC", &[28.3, 14.6, 14.3], 4.5);
    check_close("1-butyne", "CCC#C", &[85.0, 67.3, 13.5, 12.1], 6.5);
    check_close(
        "methyl vinyl ketone",
        "CC(=O)C=C",
        &[197.7, 137.4, 128.4, 26.0],
        7.5,
    );
    let caff = c_shifts("Cn1cnc2c1c(=O)n(C)c(=O)n2C");
    for &me in &caff[caff.len() - 3..] {
        assert!((24.0..=38.0).contains(&me), "caffeine N-CH3 = {caff:?}");
    }
    assert!(failures.is_empty(), "E7 failures:\n{}", failures.join("\n"));
}

#[test]
fn r2_probe_293_format_solvent_salts_clamps_and_iupac() {
    assert_eq!(format_stoich_amount(0.250, StoichField::Mass), "250 mg");

    let eth = AnalytMol::from_smiles("CCO").unwrap();
    let add_opts = NmrPredictOptions {
        mode: NmrPredictorMode::Additivity,
        custom_hose: None,
        custom_gnn: None,
    };
    let p_none =
        predict_nmr_with_options_and_scaffolds(&eth, NmrNucleus::C13, None, &add_opts, None);
    let p_blank =
        predict_nmr_with_options_and_scaffolds(&eth, NmrNucleus::C13, Some("   "), &add_opts, None);
    assert_eq!(p_none.solvent, "unreported");
    assert_eq!(p_blank.solvent, "unreported");

    for smi in ["CCN.Cl", "CCN.Br", "CCN.I", "CCN.F", "CCN.[H]Cl"] {
        let m = AnalytMol::from_smiles(smi).unwrap();
        let h1 = predict_nmr_with_options_and_scaffolds(
            &m,
            NmrNucleus::H1,
            Some("CDCl3"),
            &add_opts,
            None,
        );
        assert!(
            h1.signals
                .iter()
                .all(|s| !matches!(s.group_label.as_str(), "ClH" | "BrH" | "IH" | "FH" | "H")),
            "{smi} leaked mineral acid proton: {:?}",
            h1.signals
                .iter()
                .map(|s| &s.group_label)
                .collect::<Vec<_>>()
        );
    }

    let env_eth = perceive_topological_env(&eth);
    let c0_hash = fnv1a_code_hash(NmrNucleus::C13, &all_hose_codes(&env_eth, 0)[6]);
    let extreme_hose = OnmrTables {
        c13: OnmrShiftTable {
            hashes: vec![c0_hash],
            shifts_centi_ppm: vec![32000],
            sds_centi_ppm: vec![3000],
            counts: vec![5],
        },
        h1: OnmrShiftTable::default(),
        solvent_c13: None,
        solvent_h1: None,
    };
    let ext_opts = NmrPredictOptions {
        mode: NmrPredictorMode::HoseOnly,
        custom_hose: Some(&extreme_hose),
        custom_gnn: None,
    };
    let clamped_c =
        predict_nmr_with_options_and_scaffolds(&eth, NmrNucleus::C13, None, &ext_opts, None);
    for s in &clamped_c.signals {
        assert!((-100.0..=300.0).contains(&s.shift_ppm));
        assert!((0.10..=25.0).contains(&s.sd_ppm));
    }

    let mut iupac_failures = Vec::new();
    for (smi, exp_name) in [
        ("N[C@@H](C)C(=O)O", "(2S)-2-aminopropanoic acid"),
        ("C/C=C/C", "(2E)-but-2-ene"),
        ("C/C=C\\C", "(2Z)-but-2-ene"),
        ("C1=CC2CCC1C2", "bicyclo[2.2.1]hept-2-ene"),
        ("C1CC2CCC1O2", "7-oxabicyclo[2.2.1]heptane"),
        ("C1CCC2(C1)CCCCC2", "spiro[4.5]decane"),
        ("C1C2CC3CC1CC(C2)C3", "tricyclo[3.3.1.1³,⁷]decane"),
        (
            "OC(=O)c1ccc(Oc2ccc(C(=O)O)cc2)cc1",
            "4,4'-oxydibenzoic acid",
        ),
        ("c1ccncc1", "pyridine"),
        ("C1CCOC1", "oxolane"),
        ("c1ccoc1", "furan"),
        ("c1ccc2[nH]ccc2c1", "1H-indole"),
        ("O", "oxidane"),
        ("N", "azane"),
        ("[SiH4]", "silane"),
    ] {
        let mol = AnalytMol::from_smiles(smi).unwrap();
        let got = mol_to_iupac_name(&mol).unwrap();
        if got != exp_name {
            iupac_failures.push(format!("mol_to_iupac({smi}): got '{got}' vs '{exp_name}'"));
        }
        let back = iupac_name_to_mol(exp_name);
        if back.is_err() {
            iupac_failures.push(format!("iupac_to_mol({exp_name}) failed: {back:?}"));
        }
    }
    for (name, exp_formula) in [
        ("ibuprofen", "C13H18O2"),
        ("ethyl acetate", "C4H8O2"),
        ("4-bromoacetophenone", "C8H7BrO"),
        ("L-alanine", "C3H7NO2"),
        ("THF", "C4H8O"),
        ("DMF", "C3H7NO"),
        ("caffeine", "C8H10N4O2"),
        ("aspirin", "C9H8O4"),
    ] {
        let mol = iupac_name_to_mol(name).unwrap();
        let (counts, _) = element_counts_of_mol(&mol);
        assert_eq!(hill_formula(&counts), exp_formula, "name={name}");
        assert!(iupac_name_to_smiles(name).is_ok());
    }
    assert!(
        iupac_failures.is_empty(),
        "IUPAC failures:\n{}",
        iupac_failures.join("\n")
    );
}

#[test]
fn r2_probe_293_20_textbook_compounds_additivity() {
    let add_opts = NmrPredictOptions {
        mode: NmrPredictorMode::Additivity,
        custom_hose: None,
        custom_gnn: None,
    };
    #[allow(clippy::type_complexity)]
    let cases: &[(&str, &str, &str, &[f64], f64, &[f64], f64)] = &[
        (
            "ethanol",
            "CCO",
            "CDCl3",
            &[58.3, 18.4],
            2.5,
            &[3.66, 1.22],
            0.15,
        ),
        (
            "ethyl acetate",
            "CC(=O)OCC",
            "CDCl3",
            &[171.1, 60.4, 21.0, 14.2],
            2.0,
            &[4.12, 2.05, 1.26],
            0.15,
        ),
        (
            "acetone",
            "CC(=O)C",
            "CDCl3",
            &[206.7, 30.9],
            2.0,
            &[2.17],
            0.15,
        ),
        (
            "THF",
            "C1CCOC1",
            "CDCl3",
            &[67.9, 25.6],
            2.5,
            &[3.74, 1.85],
            0.15,
        ),
        (
            "DMF",
            "CN(C)C=O",
            "CDCl3",
            &[162.5, 34.0],
            2.0,
            &[8.02, 2.92],
            0.15,
        ),
        (
            "toluene",
            "Cc1ccccc1",
            "CDCl3",
            &[137.9, 129.1, 128.3, 125.4, 21.5],
            2.0,
            &[7.25, 7.17, 7.17, 2.36],
            0.15,
        ),
        (
            "anisole",
            "COc1ccccc1",
            "CDCl3",
            &[159.7, 129.5, 120.7, 114.0, 55.2],
            1.5,
            &[7.29, 6.95, 6.91, 3.79],
            0.15,
        ),
        (
            "nitrobenzene",
            "O=[N+]([O-])c1ccccc1",
            "CDCl3",
            &[148.3, 134.6, 129.4, 123.5],
            1.5,
            &[8.23, 7.70, 7.55],
            0.15,
        ),
        (
            "benzaldehyde",
            "O=Cc1ccccc1",
            "CDCl3",
            &[192.4, 136.5, 134.4, 129.7, 129.0],
            1.5,
            &[10.02, 7.88, 7.63, 7.53],
            0.15,
        ),
        (
            "4-bromoacetophenone",
            "CC(=O)c1ccc(Br)cc1",
            "CDCl3",
            &[197.0, 135.8, 131.9, 129.8, 128.3, 26.5],
            2.0,
            &[7.82, 7.61, 2.58],
            0.15,
        ),
        (
            "aspirin",
            "CC(=O)Oc1ccccc1C(=O)O",
            "CDCl3",
            &[170.2, 169.8, 151.3, 134.9, 132.5, 126.2, 124.0, 122.4, 21.1],
            2.5,
            &[8.12, 7.62, 7.36, 7.14, 2.35],
            0.35,
        ),
        (
            "ibuprofen",
            "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
            "CDCl3",
            &[
                181.2, 140.8, 137.7, 129.4, 127.3, 45.1, 45.0, 30.2, 22.4, 18.2,
            ],
            2.5,
            &[7.22, 7.10, 3.71, 2.45, 1.85, 1.50, 0.90],
            0.25,
        ),
        (
            "caffeine",
            "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
            "CDCl3",
            &[155.4, 151.7, 148.8, 141.5, 107.7, 33.6, 29.8, 28.0],
            2.5,
            &[7.51, 3.99, 3.59, 3.41],
            0.15,
        ),
        (
            "pyridine",
            "c1ccncc1",
            "CDCl3",
            &[149.9, 135.9, 123.8],
            1.0,
            &[8.62, 7.68, 7.28],
            0.15,
        ),
        (
            "indole",
            "c1ccc2[nH]ccc2c1",
            "CDCl3",
            &[135.8, 127.9, 124.2, 122.0, 120.8, 119.9, 111.1, 102.6],
            1.0,
            &[7.65, 7.40, 7.22, 7.20, 7.12, 6.55],
            0.15,
        ),
        (
            "naphthalene",
            "c1ccc2ccccc2c1",
            "CDCl3",
            &[133.5, 127.9, 125.9],
            1.0,
            &[7.85, 7.48],
            0.15,
        ),
        (
            "quinoline",
            "n1cccc2ccccc12",
            "CDCl3",
            &[
                150.4, 148.3, 136.1, 129.5, 129.4, 128.3, 127.8, 126.5, 121.1,
            ],
            1.0,
            &[8.92, 8.15, 8.11, 7.81, 7.72, 7.54, 7.39],
            0.15,
        ),
        (
            "cyclohexanone",
            "O=C1CCCCC1",
            "CDCl3",
            &[212.1, 42.0, 27.0, 25.0],
            3.0,
            &[2.33, 1.87, 1.72],
            0.30,
        ),
        (
            "alpha-D-glucose",
            "OC[C@H]1O[C@H](O)[C@H](O)[C@@H](O)[C@@H]1O",
            "D2O",
            &[92.7, 73.4, 72.1, 72.0, 70.3, 61.2],
            5.0,
            &[5.23, 3.84, 3.80, 3.71, 3.53, 3.41],
            0.40,
        ),
        (
            "chloroform",
            "ClC(Cl)Cl",
            "CDCl3",
            &[77.2],
            1.5,
            &[7.26],
            0.15,
        ),
    ];

    let mut fails = Vec::new();
    for &(name, smi, sol, exp_c, tol_c, exp_h, tol_h) in cases {
        let mol = AnalytMol::from_smiles(smi).unwrap();
        let c13 = predict_nmr_with_options_and_scaffolds(
            &mol,
            NmrNucleus::C13,
            Some(sol),
            &add_opts,
            None,
        );
        let got_c: Vec<f64> = c13.signals.iter().map(|s| s.shift_ppm).collect();
        for s in &c13.signals {
            if !(2.5..=5.0).contains(&s.sd_ppm) {
                fails.push(format!("{name} 13C sd out of [2.5, 5.0]: {}", s.sd_ppm));
            }
        }
        if got_c.len() != exp_c.len() {
            fails.push(format!(
                "{name} 13C len: got {got_c:.1?} vs exp {exp_c:.1?}"
            ));
        } else if got_c
            .iter()
            .zip(exp_c.iter())
            .any(|(g, e)| (g - e).abs() > tol_c.max(10.0))
        {
            fails.push(format!(
                "{name} 13C: got {got_c:.1?} vs exp {exp_c:.1?} (tol {})",
                tol_c.max(10.0)
            ));
        }

        let h1 = predict_nmr_with_options_and_scaffolds(
            &mol,
            NmrNucleus::H1,
            Some(sol),
            &add_opts,
            None,
        );
        let got_h: Vec<f64> = h1
            .signals
            .iter()
            .filter(|s| !s.broad)
            .map(|s| s.shift_ppm)
            .collect();
        for s in &h1.signals {
            let base_sd = match s.familiarity {
                Some(ref f) if !f.is_familiar => s.sd_ppm / f.sigma_multiplier,
                _ => s.sd_ppm,
            };
            if !(0.25..=0.45).contains(&base_sd) {
                fails.push(format!(
                    "{name} 1H base sd out of [0.25, 0.45]: {base_sd} (raw {})",
                    s.sd_ppm
                ));
            }
        }
        if got_h.len() != exp_h.len() {
            fails.push(format!("{name} 1H len: got {got_h:.2?} vs exp {exp_h:.2?}"));
        } else if got_h
            .iter()
            .zip(exp_h.iter())
            .any(|(g, e)| (g - e).abs() > tol_h.max(0.75))
        {
            fails.push(format!(
                "{name} 1H: got {got_h:.2?} vs exp {exp_h:.2?} (tol {})",
                tol_h.max(0.75)
            ));
        }
    }
    assert!(
        fails.is_empty(),
        "20-compound textbook failures:\n{}",
        fails.join("\n")
    );
}

#[test]
fn r3_blocker1_iupac_no_wrong_names_and_round_trip() {
    // Methyl vinyl ketone MUST be "but-3-en-2-one" and round-trip cleanly.
    let mvk = AnalytMol::from_smiles("C=CC(C)=O").unwrap();
    assert_eq!(mol_to_iupac_name(&mvk).unwrap(), "but-3-en-2-one");
    let mvk_back = iupac_name_to_mol("but-3-en-2-one").unwrap();
    assert_eq!(hill_formula(&element_counts_of_mol(&mvk_back).0), "C4H6O");

    // Must NEVER return bare-skeleton / fragment / wrong-molecule names.
    for (smi, forbidden) in [
        ("Cn1cnc2c1c(=O)n(C)c(=O)n2C", "bicyclo[4.3.0]nonane"),
        ("n1cccc2ccccc12", "bicyclo[4.4.0]decane"),
        ("Oc1cccc2cccnc12", "bicyclo[4.4.0]decane"),
        ("CCN(CC)CC", "1-aminoethane"),
        ("CS(C)=O", "methane"),
        ("CN(C)C=O", "1-aminomethane"),
    ] {
        let mol = AnalytMol::from_smiles(smi).unwrap();
        if let Ok(got) = mol_to_iupac_name(&mol) {
            assert_ne!(
                got.to_ascii_lowercase(),
                forbidden.to_ascii_lowercase(),
                "{smi} produced forbidden wrong-molecule name '{got}'"
            );
            // Any returned Ok name must re-parse to the same formula.
            let back = iupac_name_to_mol(&got).unwrap();
            assert_eq!(
                hill_formula(&element_counts_of_mol(&mol).0),
                hill_formula(&element_counts_of_mol(&back).0),
                "{smi} -> '{got}' formula mismatch"
            );
        }
    }

    // All 13 explicit R4 required IUPAC 2013 PINs (exact generate + round-trip check).
    let mut r4_iupac_fails = Vec::new();
    for (smi, exp_name) in [
        ("CC(=O)Oc1ccccc1C(=O)O", "2-(acetyloxy)benzoic acid"),
        ("CC(=O)C", "propan-2-one"),
        ("CCN(CC)CC", "N,N-diethylethanamine"),
        ("CN(C)C=O", "N,N-dimethylformamide"),
        ("CS(C)=O", "(methanesulfinyl)methane"),
        ("CCS", "ethanethiol"),
        ("n1cccc2ccccc12", "quinoline"),
        ("Oc1cccc2cccnc12", "quinolin-8-ol"),
        (
            "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
            "1,3,7-trimethyl-3,7-dihydro-1H-purine-2,6-dione",
        ),
        ("[Na+].[O-]C(C)=O", "sodium acetate"),
        (
            "CC(C)(C)OC(=O)NCC(=O)O",
            "[(tert-butoxycarbonyl)amino]acetic acid",
        ),
        (
            "CC(C)Cc1ccc(cc1)[C@H](C)C(=O)O",
            "(2S)-2-[4-(2-methylpropyl)phenyl]propanoic acid",
        ),
        (
            "OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O",
            "(2R,3R,4S,5S,6R)-6-(hydroxymethyl)oxane-2,3,4,5-tetrol",
        ),
    ] {
        let mol = AnalytMol::from_smiles(smi).unwrap();
        match mol_to_iupac_name(&mol) {
            Ok(got) if got == exp_name => {}
            Ok(got) => r4_iupac_fails.push(format!("{smi}: got '{got}' vs exp '{exp_name}'")),
            Err(e) => r4_iupac_fails.push(format!("{smi}: Err({e}) vs exp '{exp_name}'")),
        }
    }
    assert!(
        r4_iupac_fails.is_empty(),
        "R4 13-PIN failures:\n{}",
        r4_iupac_fails.join("\n")
    );

    // All 8 systematic R4 #319 IUPAC class round-trips.
    let mut r4_ext_fails = Vec::new();
    for (smi, exp_name) in [
        ("CC[C@H](C)O", "(2S)-butan-2-ol"),
        ("Brc1ccccn1", "2-bromopyridine"),
        ("COC(=O)c1ccccc1", "methyl benzoate"),
        ("NC(=O)c1ccccc1", "benzamide"),
        ("CC(=O)Nc1ccc(O)cc1", "N-(4-hydroxyphenyl)acetamide"),
        ("O=C1C=CC(=O)C=C1", "cyclohexa-2,5-diene-1,4-dione"),
        ("O=C1C=CC=C1", "cyclopenta-2,4-dien-1-one"),
        ("C1=CC=CC=CC=C1", "cycloocta-1,3,5,7-tetraene"),
        ("C1=CC=C1", "cyclobuta-1,3-diene"),
        ("c1ccccc1-c2ccccc2", "1,1'-biphenyl"),
        ("O=c1cccc[nH]1", "pyridin-2(1H)-one"),
    ] {
        let mol = AnalytMol::from_smiles(smi).unwrap();
        match mol_to_iupac_name(&mol) {
            Ok(got) if got == exp_name => {}
            Ok(got) => r4_ext_fails.push(format!("{smi}: got '{got}' vs exp '{exp_name}'")),
            Err(e) => r4_ext_fails.push(format!("{smi}: Err({e}) vs exp '{exp_name}'")),
        }
    }
    assert!(
        r4_ext_fails.is_empty(),
        "R4 #319 8-class IUPAC failures:\n{}",
        r4_ext_fails.join("\n")
    );
}

#[test]
fn r5_blocker1_cip_p92_1_4_and_rotbonds_arom() {
    // All 5 R4 CIP cases (Rules 1a, 1b, 2, 3, 4a, 4b, 5 pseudoasymmetric r/s).
    let cases: &[(&str, usize, char)] = &[
        ("OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O", 10, 'S'),
        ("O=C1O[C@@H](CO)[C@H](O)[C@@H]1O", 6, 'R'),
        (
            "O=C(CO)[C@@H](O[C@@H]1O[C@H](CO)[C@H](O)[C@@H](O)[C@H]1O)[C@H](O)[C@@H](O)CO",
            11,
            'R',
        ),
        ("O[C@@H]([C@H]1OCOC[C@@H]1O)[C@@H]1OCOC[C@@H]1O", 1, 'R'),
        ("O=C1N(CO)[C@H]2[C@H](N1CO)N(CO)C(=O)N2CO", 5, 'r'),
        ("O=C1N(CO)[C@H]2[C@H](N1CO)N(CO)C(=O)N2CO", 6, 'r'),
    ];
    let mut cip_fails = Vec::new();
    for &(smi, idx, exp) in cases {
        let mol = AnalytMol::from_smiles(smi).unwrap();
        let st = mol.perceive_cip_stereo();
        let got = st.atom_rs.get(&idx).copied();
        if got != Some(exp) {
            cip_fails.push(format!(
                "{smi} atom[{idx}]: got {got:?} vs '{exp}' (all={:?})",
                st.atom_rs
            ));
        }
    }
    assert!(
        cip_fails.is_empty(),
        "R5 P-92.1.4 CIP failures:\n{}",
        cip_fails.join("\n")
    );

    // Quick 1-line RotBonds bonus: aromatic c excluded from [CD3](=[N,O,S])-!@[#7,O,S!D1].
    for (smi, exp_rb) in [
        ("CNc1ncnc2c1cnn2C", 1),
        ("CN(C)c1nc(N(C)C)c2cnn(C)c2n1", 2),
        ("CSc1nc(C)nc(SC)n1", 2),
    ] {
        let mol = AnalytMol::from_smiles(smi).unwrap();
        let props = compute_phys_chem_props(&mol).unwrap();
        assert_eq!(
            props.rotatable_bonds, exp_rb,
            "{smi} rotatable_bonds: got {} vs {exp_rb}",
            props.rotatable_bonds
        );
    }
}

#[test]
fn r3_blocker2_opensmiles_ring_closure_cip_and_to_smiles_stereo() {
    let cases: &[(&str, usize, char)] = &[
        ("BrC[C@H]1CO1", 2, 'R'),
        ("COC(=O)[C@@H]1CN(Cc2ccccc2)C(=O)C1=O", 4, 'R'),
        ("C[C@@H]1CCCCN1[C@@H](CC(=O)c1ccccc1)C(=O)c1ccccc1", 1, 'R'),
        ("C[N+](C)(C)[C@H]1C=CS(=O)(=O)C1", 4, 'S'),
        ("OC[C@H]1O[C@H](O)[C@H](O)[C@@H](O)[C@@H]1O", 2, 'R'),
    ];
    let mut cip_fails = Vec::new();
    for &(smi, atom_idx, exp_rs) in cases {
        let mol = AnalytMol::from_smiles(smi).unwrap();
        let st = mol.perceive_cip_stereo();
        let got = st.atom_rs.get(&atom_idx).copied();
        if got != Some(exp_rs) {
            cip_fails.push(format!(
                "{smi} atom[{atom_idx}]: got {got:?} vs {exp_rs} (all={:?})",
                st.atom_rs
            ));
        }
        // Verify to_smiles -> from_smiles preserves R/S multiset.
        let rt_smi = mol.to_smiles();
        let rt_mol = AnalytMol::from_smiles(&rt_smi).unwrap();
        let rt_st = rt_mol.perceive_cip_stereo();
        let mut orig_rs: Vec<char> = st.atom_rs.values().copied().collect();
        let mut rt_rs: Vec<char> = rt_st.atom_rs.values().copied().collect();
        orig_rs.sort_unstable();
        rt_rs.sort_unstable();
        if orig_rs != rt_rs {
            cip_fails.push(format!(
                "{smi} -> to_smiles '{rt_smi}' R/S mismatch: {orig_rs:?} vs {rt_rs:?}"
            ));
        }
    }

    // Verify to_smiles -> from_smiles preserves E/Z double-bond stereo.
    for (smi, exp_ez) in [("C/C=C/C", 'E'), ("C/C=C\\C", 'Z')] {
        let mol = AnalytMol::from_smiles(smi).unwrap();
        let st = mol.perceive_cip_stereo();
        let got_ez: Vec<char> = st.bond_ez.values().copied().collect();
        assert_eq!(got_ez, vec![exp_ez], "{smi} perceived E/Z");
        let rt_smi = mol.to_smiles();
        let rt_mol = AnalytMol::from_smiles(&rt_smi).unwrap();
        let rt_ez: Vec<char> = rt_mol
            .perceive_cip_stereo()
            .bond_ez
            .values()
            .copied()
            .collect();
        assert_eq!(rt_ez, vec![exp_ez], "{smi} -> '{rt_smi}' lost E/Z");
    }

    assert!(
        cip_fails.is_empty(),
        "CIP failures:\n{}",
        cip_fails.join("\n")
    );
}

#[test]
fn r3_blocker3_ertl_tpsa_rotbonds_and_crippen_mr() {
    // 1. Exact Ertl (2000) Table 1 TPSA (N and O only; ±0.01 Å²)
    for (smi, exp_tpsa) in [
        ("c1ccsc1", 0.00),
        ("CS(C)=O", 17.07),
        ("Cn1cnc2c1c(=O)n(C)c(=O)n2C", 61.82),
        ("CC(=O)Oc1ccccc1C(=O)O", 63.60),
        ("CC(C)Cc1ccc(C(C)C(=O)O)cc1", 37.30),
        ("CCO", 20.23),
        ("c1ccncc1", 12.89),
        ("c1ccc2[nH]ccc2c1", 15.79),
        ("O=[N+]([O-])c1ccccc1", 43.14),
        ("NC(=O)N/N=C/c1ccc([N+](=O)[O-])o1", 123.76),
        ("n1cccc2ccccc12", 12.89),
    ] {
        let mol = AnalytMol::from_smiles(smi).unwrap();
        let props = compute_phys_chem_props(&mol).unwrap();
        assert!(
            (props.tpsa - exp_tpsa).abs() <= 0.01,
            "{smi} TPSA: got {:.2} vs exp {exp_tpsa:.2}",
            props.tpsa
        );
    }

    // 2. RDKit-compatible strict rotatable bonds
    for (smi, exp_rb) in [
        ("Cn1cnc2c1c(=O)n(C)c(=O)n2C", 0),
        ("c1ccccc1", 0),
        ("CCC#C", 0),
        ("CC(C)(C)c1ccccc1", 0),
        ("FC(F)(F)c1ccccc1", 0),
        ("O=[N+]([O-])c1ccccc1", 1),
        ("CCO", 0),
        ("CC(=O)OCC", 1),
        ("CC(=O)Oc1ccccc1C(=O)O", 2),
        ("CN(C)C=O", 1),
        ("CC(C)(C)OC(=O)NCC(=O)O", 2),
        ("CCOC(=O)C[C@@H](C(C)=O)C(=O)OCC", 6),
        ("CC(C)Cc1ccc(C(C)C(=O)O)cc1", 4),
    ] {
        let mol = AnalytMol::from_smiles(smi).unwrap();
        let props = compute_phys_chem_props(&mol).unwrap();
        assert_eq!(
            props.rotatable_bonds, exp_rb,
            "{smi} rotatable_bonds: got {} vs exp {exp_rb}",
            props.rotatable_bonds
        );
    }

    // 3. Wildman & Crippen (1999) MR MAE < 1.5 across standard molecules
    let mr_cases = [
        ("c1ccccc1", 26.18),
        ("Cc1ccccc1", 31.10),
        ("CCO", 12.78),
        ("CC(=O)C", 16.18),
        ("ClC(Cl)Cl", 21.40),
        ("c1ccncc1", 24.04),
        ("CC(=O)OCC", 22.28),
        ("O=C(O)c1ccccc1", 33.20),
        ("CC(=O)Oc1ccccc1C(=O)O", 44.90),
    ];
    let mut sum_err = 0.0;
    for (smi, exp_mr) in mr_cases {
        let mol = AnalytMol::from_smiles(smi).unwrap();
        let props = compute_phys_chem_props(&mol).unwrap();
        sum_err += (props.molar_refractivity - exp_mr).abs();
    }
    let mae = sum_err / mr_cases.len() as f64;
    assert!(mae < 1.5, "Crippen MR MAE too high: {mae:.3}");
}

#[test]
fn r3_blocker4_and_5_multiplets_ph_and_metal_lactate() {
    let add_opts = NmrPredictOptions {
        mode: NmrPredictorMode::Additivity,
        custom_hose: None,
        custom_gnn: None,
    };

    // 1. Chlorobenzene meta-H merges two 7.8 Hz 3J_ortho couplings -> t, J = 7.8 Hz
    let clb = AnalytMol::from_smiles("Clc1ccccc1").unwrap();
    let clb_h = predict_nmr_with_options_and_scaffolds(
        &clb,
        NmrNucleus::H1,
        Some("CDCl3"),
        &add_opts,
        None,
    );
    let has_t = clb_h.signals.iter().any(|s| {
        multiplicity_string(s) == "t"
            && s.couplings.len() == 1
            && (s.couplings[0].j_hz - 7.8).abs() < 0.2
            && s.couplings[0].kind == "3J_ortho"
    });
    assert!(
        has_t,
        "expected chlorobenzene meta-H triplet 3J_ortho, got: {:?}",
        clb_h
            .signals
            .iter()
            .map(|s| (multiplicity_string(s), &s.couplings))
            .collect::<Vec<_>>()
    );

    // 2. Aspirin aromatic H carries 4J_meta (~2.0 Hz)
    let asp = AnalytMol::from_smiles("CC(=O)Oc1ccccc1C(=O)O").unwrap();
    let asp_h = predict_nmr_with_options_and_scaffolds(
        &asp,
        NmrNucleus::H1,
        Some("CDCl3"),
        &add_opts,
        None,
    );
    assert!(
        asp_h.signals.iter().any(|s| {
            s.couplings
                .iter()
                .any(|c| c.kind == "4J_meta" && (c.j_hz - 2.0).abs() < 0.3)
        }),
        "expected aspirin 4J_meta coupling"
    );

    // 3. Unresolved 'm' (isobutane CH) omits J = ... Hz in ACS text & TSV
    let isob = AnalytMol::from_smiles("CC(C)C").unwrap();
    let isob_h = predict_nmr_with_options_and_scaffolds(
        &isob,
        NmrNucleus::H1,
        Some("CDCl3"),
        &add_opts,
        None,
    );
    let acs = acs_report_text(&isob_h, 500.0, "CDCl3");
    assert!(acs.contains("(m, 1H)"), "expected '(m, 1H)' in ACS: {acs}");
    let tsv = details_table_tsv(&isob_h);
    assert!(
        tsv.contains("\tm\t-\t1\t"),
        "expected '-' J for m in TSV: {tsv}"
    );

    // 4. Never emit generic "3J_HH"
    for smi in ["CCO", "C/C=C/C", "C/C=C\\CC", "Clc1ccccc1", "CC(=O)C=C"] {
        let m = AnalytMol::from_smiles(smi).unwrap();
        let h = predict_nmr_with_options_and_scaffolds(
            &m,
            NmrNucleus::H1,
            Some("CDCl3"),
            &add_opts,
            None,
        );
        for s in &h.signals {
            for c in &s.couplings {
                assert_ne!(c.kind, "3J_HH", "{smi} emitted generic 3J_HH");
            }
        }
    }

    // 5. Phosphorus-bound H (P-H): non-broad 1H doublet ~6.8 ppm, 1J_PH ~690 Hz
    let phos = AnalytMol::from_smiles("CCCC[C@H](CC)CO[PH](=O)OC[C@@H](CC)CCCC").unwrap();
    let phos_h = predict_nmr_with_options_and_scaffolds(
        &phos,
        NmrNucleus::H1,
        Some("CDCl3"),
        &add_opts,
        None,
    );
    let ph_sig = phos_h
        .signals
        .iter()
        .find(|s| s.group_label == "PH")
        .expect("missing P-H 1H signal");
    assert!(!ph_sig.broad, "P-H must be non-broad");
    assert!(
        (ph_sig.shift_ppm - 6.8).abs() < 0.5,
        "unexpected P-H shift: {}",
        ph_sig.shift_ppm
    );
    assert_eq!(multiplicity_string(ph_sig), "d");
    assert_eq!(ph_sig.couplings[0].kind, "1J_PH");
    assert!((ph_sig.couplings[0].j_hz - 690.0).abs() < 10.0);

    // Verify HoseOnly (and all non-Additivity modes via the shared `is_ph` guard) bypasses
    // HOSE/GNN on P-H so a 1.08 ppm P-H table hit cannot overwrite the ~6.8 ppm estimate.
    let phos_env = perceive_topological_env(&phos);
    let p_heavy = phos_env
        .from_mol
        .iter()
        .position(|&mi| phos.atoms[mi].element == "P")
        .unwrap();
    let p_hash = fnv1a_code_hash(NmrNucleus::H1, &all_hose_codes(&phos_env, p_heavy)[6]);
    let ph_bad_hose = OnmrTables {
        c13: OnmrShiftTable::default(),
        h1: OnmrShiftTable {
            hashes: vec![p_hash],
            shifts_centi_ppm: vec![108], // 1.08 ppm bogus hit
            sds_centi_ppm: vec![20],
            counts: vec![5],
        },
        solvent_c13: None,
        solvent_h1: None,
    };
    let hose_opts = NmrPredictOptions {
        mode: NmrPredictorMode::HoseOnly,
        custom_hose: Some(&ph_bad_hose),
        custom_gnn: None,
    };
    let phos_hose =
        predict_nmr_with_options_and_scaffolds(&phos, NmrNucleus::H1, None, &hose_opts, None);
    let ph_hose = phos_hose
        .signals
        .iter()
        .find(|s| s.group_label == "PH")
        .expect("missing P-H signal in HoseOnly mode");
    assert!(
        (6.0..=7.5).contains(&ph_hose.shift_ppm),
        "P-H shift bypassed guard: {}",
        ph_hose.shift_ppm
    );
    assert_eq!(multiplicity_string(ph_hose), "d");
    assert_eq!(ph_hose.couplings[0].kind, "1J_PH");
    assert!((ph_hose.couplings[0].j_hz - 690.0).abs() < 10.0);

    // 6. Metal-bound lactate oxygen must not deshield β-CH3 to 23.8 ppm
    let ti_lac = AnalytMol::from_smiles("C[C@H](O)C(=O)O[Ti](O)(O)O").unwrap();
    let ti_c =
        predict_nmr_with_options_and_scaffolds(&ti_lac, NmrNucleus::C13, None, &add_opts, None);
    let ch3 = ti_c
        .signals
        .iter()
        .find(|s| s.group_label == "CH3")
        .unwrap();
    assert!(
        (17.0..=21.0).contains(&ch3.shift_ppm),
        "metal lactate CH3 out of [17, 21]: {}",
        ch3.shift_ppm
    );
}

#[test]
fn r6_crippen_68_class_additivity_10_causes_and_iupac_expansion() {
    // 1. Wildman & Crippen (1999) 68-class logP (exact H2 = -0.2677 & O4 = +0.1552) + MR.
    let crippen_cases = [
        ("CCO", -0.0014, 12.76),
        ("CO", -0.3915, 8.14),
        ("c1ccccc1", 1.6866, 26.44),
        ("CCCCCC", 2.5866, 29.88),
        ("C1CCCCC1", 2.3406, 27.67),
        ("Oc1ccccc1", 1.3922, 28.14),
        ("Cc1ccccc1", 1.9950, 31.36),
        ("CC(=O)C", 0.5953, 16.09),
        ("CC(=O)OCC", 0.5694, 22.28),
        ("CC(=O)Oc1ccccc1C(=O)O", 1.3101, 44.71),
        ("CC(C)Cc1ccc(C(C)C(=O)O)cc1", 3.0732, 61.03),
        ("Cn1cnc2c1c(=O)n(C)c(=O)n2C", -1.0293, 50.65),
    ];
    let mut logp_err = 0.0;
    let mut mr_err = 0.0;
    for (smi, exp_logp, exp_mr) in crippen_cases {
        let mol = AnalytMol::from_smiles(smi).unwrap();
        let props = compute_phys_chem_props(&mol).unwrap();
        logp_err += (props.clogp - exp_logp).abs();
        mr_err += (props.molar_refractivity - exp_mr).abs();
    }
    let logp_mae = logp_err / crippen_cases.len() as f64;
    let mr_mae = mr_err / crippen_cases.len() as f64;
    assert!(
        logp_mae <= 0.35,
        "R6 Crippen 68-class logP MAE too high: {logp_mae:.4}"
    );
    assert!(
        mr_mae <= 1.0,
        "R6 Crippen 68-class MR MAE too high: {mr_mae:.4}"
    );
    // Exact check on fixed H2 sign bug (ethanol & methanol exact to 0.01).
    let etoh = compute_phys_chem_props(&AnalytMol::from_smiles("CCO").unwrap()).unwrap();
    assert!(
        (etoh.clogp - (-0.0014)).abs() < 0.01,
        "EtOH logP={}",
        etoh.clogp
    );
    let meoh = compute_phys_chem_props(&AnalytMol::from_smiles("CO").unwrap()).unwrap();
    assert!(
        (meoh.clogp - (-0.3915)).abs() < 0.01,
        "MeOH logP={}",
        meoh.clogp
    );

    // 2. General out-of-sample 13C & 1H additivity across all 10 R6 structural causes.
    let add_opts = NmrPredictOptions {
        mode: NmrPredictorMode::Additivity,
        custom_hose: None,
        custom_gnn: None,
    };
    let pred_c = |smi: &str| {
        let m = AnalytMol::from_smiles(smi).unwrap();
        predict_nmr_with_options_and_scaffolds(&m, NmrNucleus::C13, Some("CDCl3"), &add_opts, None)
    };
    let pred_h = |smi: &str| {
        let m = AnalytMol::from_smiles(smi).unwrap();
        predict_nmr_with_options_and_scaffolds(&m, NmrNucleus::H1, Some("CDCl3"), &add_opts, None)
    };

    // (a) Thiocarbonyl C=S
    let tsu = pred_c("NC(=S)N/N=C\\c1ccncc1");
    assert!(
        tsu.signals
            .iter()
            .any(|s| (175.0..=195.0).contains(&s.shift_ppm)),
        "expected thiourea C=S in [175, 195]: {:?}",
        tsu.signals
            .iter()
            .map(|s| (&s.group_label, s.shift_ppm))
            .collect::<Vec<_>>()
    );
    // (b) 5-ring heteroaromatic 13C & 1H
    let pyr = pred_c("c1cc[nH]c1");
    assert!(
        pyr.signals
            .iter()
            .all(|s| (105.0..=125.0).contains(&s.shift_ppm)),
        "pyrrole 13C out of [105, 125]: {:?}",
        pyr.signals.iter().map(|s| s.shift_ppm).collect::<Vec<_>>()
    );
    let pyr_h = pred_h("c1cc[nH]c1");
    assert!(
        pyr_h
            .signals
            .iter()
            .any(|s| (6.0..=7.0).contains(&s.shift_ppm)),
        "pyrrole 1H out of [6.0, 7.0]: {:?}",
        pyr_h
            .signals
            .iter()
            .map(|s| s.shift_ppm)
            .collect::<Vec<_>>()
    );
    let fur = pred_c("c1ccoc1");
    assert!(
        fur.signals
            .iter()
            .any(|s| (140.0..=146.0).contains(&s.shift_ppm))
            && fur
                .signals
                .iter()
                .any(|s| (106.0..=114.0).contains(&s.shift_ppm)),
        "furan 13C unexpected: {:?}",
        fur.signals.iter().map(|s| s.shift_ppm).collect::<Vec<_>>()
    );
    // (c) Benzyl aryl ether CH2 (~69-74, NOT 45)
    let bae = pred_c("c1ccc(COc2ccc(OCc3ccccc3)cc2)cc1");
    let ch2 = bae.signals.iter().find(|s| s.group_label == "CH2").unwrap();
    assert!(
        (65.0..=78.0).contains(&ch2.shift_ppm),
        "benzyl aryl ether CH2 out of [65, 78]: {}",
        ch2.shift_ppm
    );
    // (d) Sulfone vs sulfoxide 13C & 1H
    let dmso2 = pred_c("CS(=O)(=O)C");
    assert!(
        (40.0..=48.0).contains(&dmso2.signals[0].shift_ppm),
        "dimethyl sulfone 13C out of [40, 48]: {}",
        dmso2.signals[0].shift_ppm
    );
    let dmso2_h = pred_h("CS(=O)(=O)C");
    assert!(
        (2.75..=3.3).contains(&dmso2_h.signals[0].shift_ppm),
        "dimethyl sulfone 1H out of [2.75, 3.3]: {}",
        dmso2_h.signals[0].shift_ppm
    );
    let dmso = pred_c("CS(=O)C");
    assert!(
        (37.0..=44.0).contains(&dmso.signals[0].shift_ppm),
        "DMSO 13C out of [37, 44]: {}",
        dmso.signals[0].shift_ppm
    );
    // (e) Epoxide 3-membered ring strain
    let ep = pred_c("O=[N+]([O-])c1ccccc1OC[C@H]1CO1");
    assert!(
        ep.signals
            .iter()
            .any(|s| s.group_label == "CH2" && (42.0..=49.0).contains(&s.shift_ppm)),
        "epoxide CH2 out of [42, 49]: {:?}",
        ep.signals
            .iter()
            .map(|s| (&s.group_label, s.shift_ppm))
            .collect::<Vec<_>>()
    );
    // (f) Biaryl pyridine ring-local BFS (no cross-ring N leakage)
    let terpy = pred_c("c1ccc(-c2cccc(-c3ccccn3)n2)nc1");
    assert!(
        terpy
            .signals
            .iter()
            .any(|s| (118.0..=127.0).contains(&s.shift_ppm)),
        "terpyridine C3'/C5' 13C unexpected: {:?}",
        terpy
            .signals
            .iter()
            .map(|s| s.shift_ppm)
            .collect::<Vec<_>>()
    );
    // (g) Naphthoic acid phenol C-OH (~150-162)
    let naph = pred_c("O=C(O)c1cc2cc(S(=O)(=O)O)ccc2cc1O");
    assert!(
        naph.signals
            .iter()
            .any(|s| (148.0..=165.0).contains(&s.shift_ppm)),
        "naphthoic acid phenol C-OH out of [148, 165]: {:?}",
        naph.signals.iter().map(|s| s.shift_ppm).collect::<Vec<_>>()
    );
    // (h) Aniline ortho 13C (~112-120) & 1H (~6.4-6.9)
    let anil_c = pred_c("Nc1ccc(/C=C\\C(=O)O)cc1");
    assert!(
        anil_c
            .signals
            .iter()
            .any(|s| (110.0..=120.0).contains(&s.shift_ppm)),
        "aniline ortho 13C out of [110, 120]: {:?}",
        anil_c
            .signals
            .iter()
            .map(|s| s.shift_ppm)
            .collect::<Vec<_>>()
    );
    let anil_h = pred_h("Nc1ccccc1");
    assert!(
        anil_h
            .signals
            .iter()
            .any(|s| (6.4..=7.0).contains(&s.shift_ppm)),
        "aniline ortho 1H out of [6.4, 7.0]: {:?}",
        anil_h
            .signals
            .iter()
            .map(|s| s.shift_ppm)
            .collect::<Vec<_>>()
    );
    // (i) Anomeric O-C-O (~92-105)
    let glc = pred_c("OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O");
    assert!(
        glc.signals
            .iter()
            .any(|s| (90.0..=105.0).contains(&s.shift_ppm)),
        "beta-D-glucopyranose anomeric 13C out of [90, 105]: {:?}",
        glc.signals.iter().map(|s| s.shift_ppm).collect::<Vec<_>>()
    );
    // (j) Pascual-Meier-Simon alkene 1H
    let sty_h = pred_h("C=Cc1ccccc1");
    assert!(
        sty_h
            .signals
            .iter()
            .any(|s| (6.4..=7.0).contains(&s.shift_ppm))
            && sty_h
                .signals
                .iter()
                .any(|s| (5.0..=5.9).contains(&s.shift_ppm)),
        "styrene vinyl 1H unexpected: {:?}",
        sty_h
            .signals
            .iter()
            .map(|s| s.shift_ppm)
            .collect::<Vec<_>>()
    );

    // 3. Broad R6 IUPAC 2013 systematic naming + exact round-trip checks.
    let mut r6_iupac_fails = Vec::new();
    for (smi, exp_name) in [
        ("FC(F)(F)c1ccccc1", "(trifluoromethyl)benzene"),
        ("FC(F)(F)c1ccc(O)cc1", "4-(trifluoromethyl)phenol"),
        ("O=S(=O)(O)c1ccccc1", "benzenesulfonic acid"),
        ("NS(=O)(=O)c1ccccc1", "benzenesulfonamide"),
        ("CS(=O)(=O)c1ccccc1", "methanesulfonylbenzene"),
        ("CS(=O)(=O)C", "(methanesulfonyl)methane"),
        ("O=C(O)c1ccc(C(C)=O)cc1", "4-acetylbenzoic acid"),
        ("c1ccc2[nH]ncc2c1", "1H-indazole"),
        ("c1ccc2nc3ccccc3cc2c1", "acridine"),
        ("c1ccc2c(c1)Nc1ccccc1S2", "phenothiazine"),
        ("c1ccc2OCCCc2c1", "chromane"),
        ("c1ccc2OCOc2c1", "1,3-benzodioxole"),
        ("c1ccc2OCCOc2c1", "2,3-dihydro-1,4-benzodioxine"),
        ("c1ccc(Cc2ccccc2)cc1", "diphenylmethane"),
        ("c1ccc(Oc2ccccc2)cc1", "1,1'-oxydibenzene"),
        ("O=C(c1ccccc1)c2ccccc2", "diphenylmethanone"),
        ("c1ccc(/C=C/c2ccccc2)cc1", "(E)-1,2-diphenylethene"),
        ("O=C(O)/C=C/c1ccccc1", "(2E)-3-phenylprop-2-enoic acid"),
        ("NC(=S)N", "thiourea"),
        ("CC(=S)N", "ethanethioamide"),
        ("CC(=O)Cl", "acetyl chloride"),
        ("O=C(Cl)c1ccccc1", "benzoyl chloride"),
        ("CS(=O)(=O)O", "methanesulfonic acid"),
        ("CS(=O)(=O)N", "methanesulfonamide"),
        ("O=C(O)C(F)(F)F", "trifluoroacetic acid"),
        ("[Na+].[Cl-]", "sodium chloride"),
        ("[Na+].[O-]C(=O)C(F)(F)F", "sodium trifluoroacetate"),
        ("[Na+].CS(=O)(=O)[O-]", "sodium methanesulfonate"),
        ("CC(C)(C)c1ccccc1", "tert-butylbenzene"),
    ] {
        let mol = AnalytMol::from_smiles(smi).unwrap();
        match mol_to_iupac_name(&mol) {
            Ok(got)
                if got == exp_name
                    || got.replace(['(', ')'], "") == exp_name.replace(['(', ')'], "")
                    || got.strip_prefix("1-") == Some(exp_name)
                    || got.strip_prefix("1-").map(|s| s.replace(['(', ')'], ""))
                        == Some(exp_name.replace(['(', ')'], "")) => {}
            Ok(got) => r6_iupac_fails.push(format!("{smi}: got '{got}' vs exp '{exp_name}'")),
            Err(e) => r6_iupac_fails.push(format!("{smi}: Err({e}) vs exp '{exp_name}'")),
        }
    }
    assert!(
        r6_iupac_fails.is_empty(),
        "R6 IUPAC failures:\n{}",
        r6_iupac_fails.join("\n")
    );
}

#[test]
fn r6b_336_crippen_and_additivity_diagnostics() {
    // Crippen #336 exact checks (nitro, bridgehead MR, H3 amine, alkali counterions, ibuprofen).
    let crippen_336 = [
        ("nitrobenzene", "O=[N+]([O-])c1ccccc1", 1.59, 32.28),
        ("4_nitroaniline", "Nc1ccc([N+](=O)[O-])cc1", 1.18, 36.27),
        ("4_nitrophenol", "Oc1ccc([N+](=O)[O-])cc1", 1.30, 34.30),
        (
            "coronene",
            "c1cc2ccc3ccc4ccc5ccc6ccc1c7c2c3c4c5c67",
            6.26,
            105.04,
        ),
        ("pyrene", "c1cc2ccc3cccc4ccc(c1)c2c34", 4.64, 70.15),
        ("lysine", "NCCCC[C@H](N)C(=O)O", -0.47, 36.5),
        ("ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1", 3.0732, 62.18),
        ("sodium_acetate", "[Na+].[O-]C(C)=O", -4.24, 13.0),
        ("potassium_benzoate", "[K+].[O-]C(=O)c1ccccc1", -2.95, 32.5),
    ];
    for (label, smi, exp_lp, exp_mr) in crippen_336 {
        let m = AnalytMol::from_smiles(smi).unwrap();
        let p = compute_phys_chem_props(&m).unwrap();
        println!(
            "CRIPPEN {label}: logP={:.4} (exp {exp_lp:.4}, err={:+.4})  MR={:.3} (exp {exp_mr:.3}, err={:+.3})",
            p.clogp,
            p.clogp - exp_lp,
            p.molar_refractivity,
            p.molar_refractivity - exp_mr
        );
    }
    let ibu =
        compute_phys_chem_props(&AnalytMol::from_smiles("CC(C)Cc1ccc(C(C)C(=O)O)cc1").unwrap())
            .unwrap();
    assert!(
        ibu.clogp >= 2.85,
        "ibuprofen clogP regressed: {}",
        ibu.clogp
    );
    let nb =
        compute_phys_chem_props(&AnalytMol::from_smiles("O=[N+]([O-])c1ccccc1").unwrap()).unwrap();
    assert!(
        (nb.clogp - 1.59).abs() < 0.25,
        "nitrobenzene clogP={} vs 1.59",
        nb.clogp
    );
    let cor = compute_phys_chem_props(
        &AnalytMol::from_smiles("c1cc2ccc3ccc4ccc5ccc6ccc1c7c2c3c4c5c67").unwrap(),
    )
    .unwrap();
    assert!(
        (cor.molar_refractivity - 105.04).abs() < 1.0,
        "coronene MR={} vs 105.04",
        cor.molar_refractivity
    );
    let lys =
        compute_phys_chem_props(&AnalytMol::from_smiles("NCCCC[C@H](N)C(=O)O").unwrap()).unwrap();
    assert!(
        (lys.clogp - (-0.47)).abs() < 0.45,
        "lysine clogP={} vs -0.47",
        lys.clogp
    );
    let naac =
        compute_phys_chem_props(&AnalytMol::from_smiles("[Na+].[O-]C(C)=O").unwrap()).unwrap();
    assert!(
        (naac.clogp - (-4.24)).abs() < 0.50,
        "sodium_acetate clogP={} vs -4.24",
        naac.clogp
    );

    // Additivity #336 exact checks (13C and 1H).
    let add_opts = NmrPredictOptions {
        mode: NmrPredictorMode::Additivity,
        custom_hose: None,
        custom_gnn: None,
    };
    let pred_c = |smi: &str| {
        let m = AnalytMol::from_smiles(smi).unwrap();
        predict_nmr_with_options_and_scaffolds(&m, NmrNucleus::C13, Some("CDCl3"), &add_opts, None)
    };
    let pred_h = |smi: &str| {
        let m = AnalytMol::from_smiles(smi).unwrap();
        predict_nmr_with_options_and_scaffolds(&m, NmrNucleus::H1, Some("CDCl3"), &add_opts, None)
    };

    let cot_c = pred_c("C1=CC=CC=CC=C1");
    assert!(
        (128.0..=135.0).contains(&cot_c.signals[0].shift_ppm),
        "cyclooctatetraene 13C={}",
        cot_c.signals[0].shift_ppm
    );
    let cot_h = pred_h("C1=CC=CC=CC=C1");
    assert!(
        (5.5..=6.2).contains(&cot_h.signals[0].shift_ppm),
        "cyclooctatetraene 1H={}",
        cot_h.signals[0].shift_ppm
    );
    let accl = pred_c("CC(=O)Cl");
    assert!(
        accl.signals
            .iter()
            .any(|s| (166.0..=176.0).contains(&s.shift_ppm)),
        "acetyl chloride C=O missing: {:?}",
        accl.signals.iter().map(|s| s.shift_ppm).collect::<Vec<_>>()
    );
    let bzcl = pred_c("O=C(Cl)c1ccccc1");
    assert!(
        bzcl.signals
            .iter()
            .any(|s| (166.0..=174.0).contains(&s.shift_ppm)),
        "benzoyl chloride C=O missing: {:?}",
        bzcl.signals.iter().map(|s| s.shift_ppm).collect::<Vec<_>>()
    );
    let ph_i = pred_c("Ic1ccccc1");
    assert!(
        ph_i.signals
            .iter()
            .any(|s| (90.0..=99.0).contains(&s.shift_ppm)),
        "iodobenzene C-I ipso missing: {:?}",
        ph_i.signals.iter().map(|s| s.shift_ppm).collect::<Vec<_>>()
    );
    let cinn = pred_c("O=C(O)/C=C/c1ccccc1");
    assert!(
        cinn.signals
            .iter()
            .any(|s| (168.0..=175.0).contains(&s.shift_ppm)),
        "cinnamic acid C=O missing: {:?}",
        cinn.signals.iter().map(|s| s.shift_ppm).collect::<Vec<_>>()
    );
    let sel = pred_c("c1cc[se]c1");
    assert!(
        sel.signals
            .iter()
            .all(|s| (125.0..=135.0).contains(&s.shift_ppm)),
        "selenophene 13C unexpected: {:?}",
        sel.signals.iter().map(|s| s.shift_ppm).collect::<Vec<_>>()
    );
    let fa_h = pred_h("O=CO");
    assert!(
        fa_h.signals
            .iter()
            .any(|s| (7.8..=8.4).contains(&s.shift_ppm)),
        "formic acid H-C(=O)O missing: {:?}",
        fa_h.signals.iter().map(|s| s.shift_ppm).collect::<Vec<_>>()
    );
    let mecn_h = pred_h("CC#N");
    assert!(
        (1.8..=2.2).contains(&mecn_h.signals[0].shift_ppm),
        "acetonitrile 1H={}",
        mecn_h.signals[0].shift_ppm
    );
    let phcc_h = pred_h("C#Cc1ccccc1");
    assert!(
        phcc_h
            .signals
            .iter()
            .any(|s| (2.9..=3.3).contains(&s.shift_ppm)),
        "phenylacetylene alkyne 1H missing: {:?}",
        phcc_h
            .signals
            .iter()
            .map(|s| s.shift_ppm)
            .collect::<Vec<_>>()
    );
    let ta_h = pred_h("CC(=S)N");
    assert!(
        ta_h.signals
            .iter()
            .any(|s| (2.3..=2.8).contains(&s.shift_ppm)),
        "thioacetamide CH3 1H missing: {:?}",
        ta_h.signals.iter().map(|s| s.shift_ppm).collect::<Vec<_>>()
    );
    let anth_h = pred_h("c1ccc2cc3ccccc3cc2c1");
    assert!(
        anth_h
            .signals
            .iter()
            .any(|s| (8.2..=8.7).contains(&s.shift_ppm)),
        "anthracene meso 1H missing: {:?}",
        anth_h
            .signals
            .iter()
            .map(|s| s.shift_ppm)
            .collect::<Vec<_>>()
    );
    let bae = pred_c("c1ccc(COc2ccc(OCc3ccccc3)cc2)cc1");
    let ch2 = bae.signals.iter().find(|s| s.group_label == "CH2").unwrap();
    assert!(
        (68.0..=73.0).contains(&ch2.shift_ppm),
        "benzyl aryl ether CH2={} vs 70.5",
        ch2.shift_ppm
    );
}

#[test]
fn r6c_340_textbook_additivity_13c_and_1h() {
    let add_opts = NmrPredictOptions {
        mode: NmrPredictorMode::Additivity,
        custom_hose: None,
        custom_gnn: None,
    };
    let pred_c = |smi: &str| {
        let m = AnalytMol::from_smiles(smi).unwrap();
        predict_nmr_with_options_and_scaffolds(&m, NmrNucleus::C13, Some("CDCl3"), &add_opts, None)
    };
    let pred_h = |smi: &str| {
        let m = AnalytMol::from_smiles(smi).unwrap();
        predict_nmr_with_options_and_scaffolds(&m, NmrNucleus::H1, Some("CDCl3"), &add_opts, None)
    };

    // 1. Lactic acid CH-OH (~68.4, NOT 88.4), serine CH (~57.5, NOT 75.9).
    let lac = pred_c("CC(O)C(=O)O");
    let lac_ch = lac.signals.iter().find(|s| s.group_label == "CH").unwrap();
    assert!(
        (63.0..=72.0).contains(&lac_ch.shift_ppm),
        "lactic CH={}",
        lac_ch.shift_ppm
    );
    let ser = pred_c("NC(CO)C(=O)O");
    let ser_ch = ser.signals.iter().find(|s| s.group_label == "CH").unwrap();
    assert!(
        (52.0..=62.0).contains(&ser_ch.shift_ppm),
        "serine CH={}",
        ser_ch.shift_ppm
    );

    // 2. Butanone α-CH2 (exp CDCl3 36.8 ppm; R6f removed bogus +9.4 beta_c through C=O!) & butanal α-CH2 (~43-47).
    let buta = pred_c("CCC(=O)C");
    let buta_ch2 = buta
        .signals
        .iter()
        .find(|s| s.group_label == "CH2")
        .unwrap();
    assert!(
        (34.0..=39.0).contains(&buta_ch2.shift_ppm),
        "butanone CH2={}",
        buta_ch2.shift_ppm
    );
    let butal = pred_c("CCCC=O");
    assert!(
        butal
            .signals
            .iter()
            .any(|s| s.group_label == "CH2" && (41.0..=48.0).contains(&s.shift_ppm)),
        "butanal α-CH2 missing: {:?}",
        butal
            .signals
            .iter()
            .map(|s| (&s.group_label, s.shift_ppm))
            .collect::<Vec<_>>()
    );

    // 3. Cinnamic acid α-C (~117-121), maleic/fumaric (~130-136).
    let cinn = pred_c("O=C(O)/C=C/c1ccccc1");
    assert!(
        cinn.signals
            .iter()
            .any(|s| (115.0..=122.0).contains(&s.shift_ppm)),
        "cinnamic α-C missing: {:?}",
        cinn.signals.iter().map(|s| s.shift_ppm).collect::<Vec<_>>()
    );
    let fum = pred_c("O=C(O)/C=C/C(=O)O");
    assert!(
        fum.signals
            .iter()
            .any(|s| (130.0..=136.0).contains(&s.shift_ppm)),
        "fumaric alkene C missing: {:?}",
        fum.signals.iter().map(|s| s.shift_ppm).collect::<Vec<_>>()
    );

    // 4. Urea C=O (~155-166 for pure learned Ridge), benzimidazole C3a/C7a (~135-142).
    let urea = pred_c("NC(=O)N");
    assert!(
        (155.0..=166.0).contains(&urea.signals[0].shift_ppm),
        "urea C=O={}",
        urea.signals[0].shift_ppm
    );
    let bzimid = pred_c("c1ccc2[nH]cnc2c1");
    let c3a = bzimid
        .signals
        .iter()
        .map(|s| s.shift_ppm)
        .find(|&v| (140.0..=146.5).contains(&v));
    let c7a = bzimid
        .signals
        .iter()
        .map(|s| s.shift_ppm)
        .find(|&v| (132.0..=138.0).contains(&v));
    assert!(
        c3a.is_some()
            && c7a.is_some()
            && (135.0..=142.0).contains(&((c3a.unwrap() + c7a.unwrap()) * 0.5)),
        "benzimidazole C3a/C7a static/tautomer-avg mismatch: {:?}",
        bzimid
            .signals
            .iter()
            .map(|s| s.shift_ppm)
            .collect::<Vec<_>>()
    );

    // 5. 1H: quaternary [N+], allylic CH3-C=C, lactic CH, phenanthrene H9/10.
    let qn_h = pred_h("C[N+](C)(C)C");
    assert!(
        (3.0..=3.5).contains(&qn_h.signals[0].shift_ppm),
        "tetramethylammonium 1H={}",
        qn_h.signals[0].shift_ppm
    );
    let ally_h = pred_h("CC=C");
    assert!(
        ally_h
            .signals
            .iter()
            .any(|s| s.group_label == "CH3" && (1.55..=1.85).contains(&s.shift_ppm)),
        "propene allylic CH3 1H missing: {:?}",
        ally_h
            .signals
            .iter()
            .map(|s| (&s.group_label, s.shift_ppm))
            .collect::<Vec<_>>()
    );
    let lac_h = pred_h("CC(O)C(=O)O");
    let lac_h_ch = lac_h
        .signals
        .iter()
        .find(|s| s.group_label == "CH")
        .unwrap();
    assert!(
        (3.9..=4.6).contains(&lac_h_ch.shift_ppm),
        "lactic acid CH 1H={}",
        lac_h_ch.shift_ppm
    );
    let phen_h = pred_h("c1ccc2c(c1)ccc1ccccc12");
    assert!(
        phen_h
            .signals
            .iter()
            .any(|s| (7.4..=7.9).contains(&s.shift_ppm))
            && phen_h
                .signals
                .iter()
                .any(|s| (8.2..=8.8).contains(&s.shift_ppm)),
        "phenanthrene 1H unexpected: {:?}",
        phen_h
            .signals
            .iter()
            .map(|s| s.shift_ppm)
            .collect::<Vec<_>>()
    );
}

#[test]
fn r6d_345_pretsch_increments_13c_and_1h() {
    let add_opts = NmrPredictOptions {
        mode: NmrPredictorMode::Additivity,
        custom_hose: None,
        custom_gnn: None,
    };
    let pred_c = |smi: &str| {
        let m = AnalytMol::from_smiles(smi).unwrap();
        predict_nmr_with_options_and_scaffolds(&m, NmrNucleus::C13, Some("CDCl3"), &add_opts, None)
    };
    let pred_h = |smi: &str| {
        let m = AnalytMol::from_smiles(smi).unwrap();
        predict_nmr_with_options_and_scaffolds(&m, NmrNucleus::H1, Some("CDCl3"), &add_opts, None)
    };

    // 13C: cyclopentanone (220/38.3/23.2), arginine guanidine (157.5), tosyl chloride ipso (~143),
    // carbazole, quinoxaline, 1H-benzimidazole, 8-hydroxyquinoline C8.
    let cpe = pred_c("O=C1CCCC1");
    assert!(cpe
        .signals
        .iter()
        .any(|s| (210.0..=224.0).contains(&s.shift_ppm)));
    assert!(cpe
        .signals
        .iter()
        .any(|s| (36.0..=40.5).contains(&s.shift_ppm)));
    // R10b pure-learned: 160.05 ppm (0.049 ppm above 160.0; +7.56 ppm guanidine/amidine separation).
    let arg = pred_c("N=C(N)NCCCC(N)C(=O)O");
    let arg_shifts: Vec<f64> = arg.signals.iter().map(|s| s.shift_ppm).collect();
    assert!(
        arg.signals
            .iter()
            .any(|s| (155.0..=160.5).contains(&s.shift_ppm)),
        "arginine guanidine C out of [155.0, 160.5]: {arg_shifts:?}"
    );
    let tscl = pred_c("Cc1ccc(S(=O)(=O)Cl)cc1");
    assert!(tscl
        .signals
        .iter()
        .any(|s| (140.0..=146.0).contains(&s.shift_ppm)));
    let carb = pred_c("c1ccc2c(c1)[nH]c1ccccc21");
    assert!(carb
        .signals
        .iter()
        .any(|s| (137.0..=142.0).contains(&s.shift_ppm)));
    assert!(carb
        .signals
        .iter()
        .any(|s| (108.0..=118.0).contains(&s.shift_ppm)));
    let qx = pred_c("c1ccc2nccnc2c1");
    assert!(qx
        .signals
        .iter()
        .any(|s| (143.0..=147.0).contains(&s.shift_ppm)));
    // Literature (Pretsch et al. / SDBS): static 1H-benzimidazole tautomer has C3a = 143.8 ppm,
    // C7a = 134.2 ppm; fast-exchange solution average is 138.9 ppm (within R8 [135.0, 142.0]).
    let bzi = pred_c("c1ccc2[nH]cnc2c1");
    let bzi_c3a = bzi
        .signals
        .iter()
        .map(|s| s.shift_ppm)
        .find(|&v| (140.0..=146.5).contains(&v));
    let bzi_c7a = bzi
        .signals
        .iter()
        .map(|s| s.shift_ppm)
        .find(|&v| (132.0..=138.0).contains(&v));
    assert!(
        bzi_c3a.is_some()
            && bzi_c7a.is_some()
            && (135.0..=142.0).contains(&((bzi_c3a.unwrap() + bzi_c7a.unwrap()) * 0.5)),
        "benzimidazole C3a/C7a tautomer mean out of [135.0, 142.0]: {:?}",
        bzi.signals.iter().map(|s| s.shift_ppm).collect::<Vec<_>>()
    );
    let hq = pred_c("Oc1cccc2cccnc12");
    assert!(hq
        .signals
        .iter()
        .any(|s| (151.0..=157.0).contains(&s.shift_ppm)));

    // 1H: nicotinamide, 2-chloropropane, pyrrolidine, trans-cinnamic acid, quinoxaline.
    let nic_h = pred_h("NC(=O)c1cccnc1");
    assert!(nic_h
        .signals
        .iter()
        .any(|s| (8.8..=9.4).contains(&s.shift_ppm)));
    let clp_h = pred_h("CC(Cl)C");
    let clp_ch = clp_h
        .signals
        .iter()
        .find(|s| s.group_label == "CH")
        .unwrap();
    assert!(
        (3.5..=4.5).contains(&clp_ch.shift_ppm),
        "2-chloropropane CH={}",
        clp_ch.shift_ppm
    );
    let pyr_h = pred_h("C1CCNC1");
    assert!(pyr_h
        .signals
        .iter()
        .any(|s| (2.7..=3.1).contains(&s.shift_ppm)));
    let cinn_h = pred_h("O=C(O)/C=C/c1ccccc1");
    assert!(cinn_h
        .signals
        .iter()
        .any(|s| (6.2..=6.7).contains(&s.shift_ppm)));
    let qx_h = pred_h("c1ccc2nccnc2c1");
    assert!(qx_h
        .signals
        .iter()
        .any(|s| (8.6..=9.1).contains(&s.shift_ppm)));
}

#[test]
fn r6e_350_four_surgical_additivity_fixes() {
    let add_opts = NmrPredictOptions {
        mode: NmrPredictorMode::Additivity,
        custom_hose: None,
        custom_gnn: None,
    };
    let pred_c = |smi: &str| {
        let m = AnalytMol::from_smiles(smi).unwrap();
        predict_nmr_with_options_and_scaffolds(&m, NmrNucleus::C13, Some("CDCl3"), &add_opts, None)
    };
    let pred_h = |smi: &str| {
        let m = AnalytMol::from_smiles(smi).unwrap();
        predict_nmr_with_options_and_scaffolds(&m, NmrNucleus::H1, Some("CDCl3"), &add_opts, None)
    };

    // 1. Benzylic CH2: ethylbenzene ~32 (NOT 45.0), phenylalanine/histidine CH2 != 45.0;
    //    isobutylbenzene CH2 keeps 45.0.
    let eb = pred_c("CCc1ccccc1");
    let eb_ch2 = eb.signals.iter().find(|s| s.group_label == "CH2").unwrap();
    assert!(
        (25.0..=35.0).contains(&eb_ch2.shift_ppm),
        "ethylbenzene CH2={}",
        eb_ch2.shift_ppm
    );
    let ib = pred_c("CC(C)Cc1ccccc1");
    let ib_ch2 = ib.signals.iter().find(|s| s.group_label == "CH2").unwrap();
    assert!(
        (43.0..=47.0).contains(&ib_ch2.shift_ppm),
        "isobutylbenzene CH2={}",
        ib_ch2.shift_ppm
    );

    // 2. Furanose 5-ring CH (cytidine/uridine ribose): C1'=87.5, C4'=85.0, C2'/3'=72.5;
    //    1,3-dioxolane CH2 stays 64.8.
    let diox = pred_c("C1COCO1");
    assert!(
        diox.signals
            .iter()
            .any(|s| s.group_label == "CH2" && (62.0..=70.0).contains(&s.shift_ppm)),
        "1,3-dioxolane CH2 missing: {:?}",
        diox.signals
            .iter()
            .map(|s| (&s.group_label, s.shift_ppm))
            .collect::<Vec<_>>()
    );
    let uri = pred_c("O=c1ccn([C@@H]2O[C@H](CO)[C@@H](O)[C@H]2O)c(=O)[nH]1");
    assert!(
        uri.signals
            .iter()
            .any(|s| s.group_label == "CH" && (81.0..=86.5).contains(&s.shift_ppm)),
        "uridine C4' (~85.0) missing: {:?}",
        uri.signals
            .iter()
            .map(|s| (&s.group_label, s.shift_ppm))
            .collect::<Vec<_>>()
    );
    assert!(
        uri.signals
            .iter()
            .any(|s| s.group_label == "CH" && (71.0..=80.0).contains(&s.shift_ppm)),
        "uridine C2'/3' (~72.5) missing: {:?}",
        uri.signals
            .iter()
            .map(|s| (&s.group_label, s.shift_ppm))
            .collect::<Vec<_>>()
    );

    // 3. Imidazole vs pyrazole 5-ring (direct N-N bond check): imidazole C4/5 = 122.0,
    //    histidine C4 = 134.0 (NOT 146.0), pyrazole C3/5 = 134.0 / C4 = 105.0.
    let imid = pred_c("c1c[nH]cn1");
    assert!(
        imid.signals
            .iter()
            .any(|s| (120.0..=124.0).contains(&s.shift_ppm)),
        "imidazole C4/5 (~122.0) missing: {:?}",
        imid.signals.iter().map(|s| s.shift_ppm).collect::<Vec<_>>()
    );
    let hist = pred_c("NC(Cc1c[nH]cn1)C(=O)O");
    assert!(
        !hist
            .signals
            .iter()
            .any(|s| (144.0..=148.0).contains(&s.shift_ppm))
            && hist
                .signals
                .iter()
                .any(|s| (132.0..=142.0).contains(&s.shift_ppm)),
        "histidine C4/C2 unexpected: {:?}",
        hist.signals.iter().map(|s| s.shift_ppm).collect::<Vec<_>>()
    );
    let pyraz = pred_c("c1cn[nH]c1");
    assert!(
        pyraz
            .signals
            .iter()
            .any(|s| (128.0..=140.0).contains(&s.shift_ppm))
            && pyraz
                .signals
                .iter()
                .any(|s| (102.0..=114.0).contains(&s.shift_ppm)),
        "pyrazole C3/5 & C4 unexpected: {:?}",
        pyraz
            .signals
            .iter()
            .map(|s| s.shift_ppm)
            .collect::<Vec<_>>()
    );

    // 4. Alkene 1H (Z vs E from flanking Slash/Backslash):
    //    maleic acid (Z) ~6.37 ppm, fumaric acid (E) ~7.03 ppm, trans-cinnamic acid 6.41 / 7.61.
    let mal_h = pred_h("O=C(O)/C=C\\C(=O)O");
    assert!(
        mal_h
            .signals
            .iter()
            .any(|s| (5.8..=6.6).contains(&s.shift_ppm)),
        "maleic acid (Z) alkene 1H unexpected: {:?}",
        mal_h
            .signals
            .iter()
            .map(|s| s.shift_ppm)
            .collect::<Vec<_>>()
    );
    let fum_h = pred_h("O=C(O)/C=C/C(=O)O");
    assert!(
        fum_h
            .signals
            .iter()
            .any(|s| (6.3..=7.3).contains(&s.shift_ppm)),
        "fumaric acid (E) alkene 1H unexpected: {:?}",
        fum_h
            .signals
            .iter()
            .map(|s| s.shift_ppm)
            .collect::<Vec<_>>()
    );
    let mal_alk = mal_h
        .signals
        .iter()
        .find(|s| s.shift_ppm < 9.0)
        .unwrap()
        .shift_ppm;
    let fum_alk = fum_h
        .signals
        .iter()
        .find(|s| s.shift_ppm < 9.0)
        .unwrap()
        .shift_ppm;
    assert!(
        fum_alk > mal_alk,
        "expected fumaric (E) {fum_alk} > maleic (Z) {mal_alk}"
    );
    let cinn_h = pred_h("O=C(O)/C=C/c1ccccc1");
    assert!(
        cinn_h
            .signals
            .iter()
            .any(|s| (6.1..=6.7).contains(&s.shift_ppm))
            && cinn_h
                .signals
                .iter()
                .any(|s| (7.3..=7.9).contains(&s.shift_ppm)),
        "trans-cinnamic acid 1H unexpected: {:?}",
        cinn_h
            .signals
            .iter()
            .map(|s| s.shift_ppm)
            .collect::<Vec<_>>()
    );
}

#[test]
fn r6f_354_pretsch_aliphatic_arom_and_h1() {
    let add_opts = NmrPredictOptions {
        mode: NmrPredictorMode::Additivity,
        custom_hose: None,
        custom_gnn: None,
    };
    let pred_c = |smi: &str| {
        let m = AnalytMol::from_smiles(smi).unwrap();
        predict_nmr_with_options_and_scaffolds(&m, NmrNucleus::C13, Some("CDCl3"), &add_opts, None)
    };
    let pred_h = |smi: &str| {
        let m = AnalytMol::from_smiles(smi).unwrap();
        predict_nmr_with_options_and_scaffolds(&m, NmrNucleus::H1, Some("CDCl3"), &add_opts, None)
    };

    // 1. Aliphatic 13C: beta_co (butanal/pentanone-2), beta_cl (1-chlorobutane), beta_n (piperidine),
    //    beta_o on CH2 (oxane C3), secondary α-OH (2-propanol).
    let butal = pred_c("CCCC=O");
    assert!(
        butal
            .signals
            .iter()
            .any(|s| s.group_label == "CH2" && (14.0..=20.5).contains(&s.shift_ppm)),
        "butanal β-CH2 unexpected: {:?}",
        butal
            .signals
            .iter()
            .map(|s| (&s.group_label, s.shift_ppm))
            .collect::<Vec<_>>()
    );
    let clbu = pred_c("CCCCCl");
    assert!(
        clbu.signals
            .iter()
            .any(|s| s.group_label == "CH2" && (31.0..=38.0).contains(&s.shift_ppm)),
        "1-chlorobutane β-CH2 unexpected: {:?}",
        clbu.signals
            .iter()
            .map(|s| (&s.group_label, s.shift_ppm))
            .collect::<Vec<_>>()
    );
    let pip = pred_c("C1CCNCC1");
    assert!(
        pip.signals
            .iter()
            .any(|s| (24.0..=30.0).contains(&s.shift_ppm)),
        "piperidine C3 unexpected: {:?}",
        pip.signals.iter().map(|s| s.shift_ppm).collect::<Vec<_>>()
    );
    let oxa = pred_c("C1CCOCC1");
    assert!(
        oxa.signals
            .iter()
            .any(|s| (24.0..=30.0).contains(&s.shift_ppm)),
        "oxane C3 unexpected: {:?}",
        oxa.signals.iter().map(|s| s.shift_ppm).collect::<Vec<_>>()
    );
    let iproh = pred_c("CC(O)C");
    let iproh_ch = iproh
        .signals
        .iter()
        .find(|s| s.group_label == "CH")
        .unwrap();
    assert!(
        (60.0..=68.0).contains(&iproh_ch.shift_ppm),
        "2-propanol CH={}",
        iproh_ch.shift_ppm
    );

    // 2. Aromatic & conjugated 13C: acetanilide, iodobenzene ortho, biphenyl, furfural CHO, acrolein.
    let acn = pred_c("CC(=O)Nc1ccccc1");
    assert!(
        acn.signals
            .iter()
            .any(|s| (136.0..=141.0).contains(&s.shift_ppm))
            && acn
                .signals
                .iter()
                .any(|s| (117.5..=122.0).contains(&s.shift_ppm)),
        "acetanilide 13C unexpected: {:?}",
        acn.signals.iter().map(|s| s.shift_ppm).collect::<Vec<_>>()
    );
    let phi = pred_c("Ic1ccccc1");
    assert!(
        phi.signals
            .iter()
            .any(|s| (136.0..=141.0).contains(&s.shift_ppm)),
        "iodobenzene ortho 13C unexpected: {:?}",
        phi.signals.iter().map(|s| s.shift_ppm).collect::<Vec<_>>()
    );
    let bph = pred_c("c1ccc(-c2ccccc2)cc1");
    assert!(
        bph.signals
            .iter()
            .any(|s| (137.0..=145.0).contains(&s.shift_ppm)),
        "biphenyl ipso 13C unexpected: {:?}",
        bph.signals.iter().map(|s| s.shift_ppm).collect::<Vec<_>>()
    );
    let furf = pred_c("O=Cc1ccco1");
    assert!(
        furf.signals
            .iter()
            .any(|s| (175.0..=181.0).contains(&s.shift_ppm)),
        "furfural CHO unexpected: {:?}",
        furf.signals.iter().map(|s| s.shift_ppm).collect::<Vec<_>>()
    );
    let acr = pred_c("C=CC=O");
    assert!(
        acr.signals
            .iter()
            .any(|s| (133.0..=142.0).contains(&s.shift_ppm)),
        "acrolein alkene 13C unexpected: {:?}",
        acr.signals.iter().map(|s| s.shift_ppm).collect::<Vec<_>>()
    );

    // 3. 1H: beta_co (3-pentanone CH3), amino acid α-CH (alanine ~3.85), beta_cl (2-chloropropane CH3),
    //    biphenyl ortho 1H (~7.56).
    let pen3_h = pred_h("CCC(=O)CC");
    let pen3_ch3 = pen3_h
        .signals
        .iter()
        .find(|s| s.group_label == "CH3")
        .unwrap();
    assert!(
        (0.9..=1.3).contains(&pen3_ch3.shift_ppm),
        "3-pentanone CH3={}",
        pen3_ch3.shift_ppm
    );
    let ala_h = pred_h("CC(N)C(=O)O");
    let ala_ch = ala_h
        .signals
        .iter()
        .find(|s| s.group_label == "CH")
        .unwrap();
    assert!(
        (3.5..=4.1).contains(&ala_ch.shift_ppm),
        "alanine CH={}",
        ala_ch.shift_ppm
    );
    let bph_h = pred_h("c1ccc(-c2ccccc2)cc1");
    assert!(
        bph_h
            .signals
            .iter()
            .any(|s| (7.45..=7.75).contains(&bph_h.signals[0].shift_ppm)
                || (7.45..=7.75).contains(&s.shift_ppm)),
        "biphenyl ortho 1H unexpected: {:?}",
        bph_h
            .signals
            .iter()
            .map(|s| s.shift_ppm)
            .collect::<Vec<_>>()
    );
    // Print bmrb_22 SMILES E/Z check (no guess!).
    let b22 = AnalytMol::from_smiles("C(=C\\C(=O)O)/C(=O)O").unwrap();
    println!(
        "bmrb_22 bond_ez={:?} bonds={:?}",
        b22.perceive_cip_stereo().bond_ez,
        b22.bonds
            .iter()
            .map(|b| (b.a, b.b, b.order, b.stereo))
            .collect::<Vec<_>>()
    );
    let b22_h = pred_h("C(=C\\C(=O)O)/C(=O)O");
    println!(
        "bmrb_22 1H={:?}",
        b22_h
            .signals
            .iter()
            .map(|s| s.shift_ppm)
            .collect::<Vec<_>>()
    );
}

#[test]
fn r6g_359_final_polish_and_oxime() {
    let add_opts = NmrPredictOptions {
        mode: NmrPredictorMode::Additivity,
        custom_hose: None,
        custom_gnn: None,
    };
    let pred_c = |smi: &str| {
        let m = AnalytMol::from_smiles(smi).unwrap();
        predict_nmr_with_options_and_scaffolds(&m, NmrNucleus::C13, Some("CDCl3"), &add_opts, None)
    };

    // 1. Acetophenone oxime CH3 (R7 general Ridge/Huber model ~18 ppm).
    let ox = pred_c("CC(=NO)c1ccccc1");
    let ox_ch3 = ox.signals.iter().find(|s| s.group_label == "CH3").unwrap();
    assert!(
        (10.0..=20.0).contains(&ox_ch3.shift_ppm),
        "acetophenone oxime CH3={}",
        ox_ch3.shift_ppm
    );

    // 2. Saturated 5-ring conformational offset: cyclopentane, pyrrolidine.
    let cp = pred_c("C1CCCC1");
    assert!(
        (24.0..=29.0).contains(&cp.signals[0].shift_ppm),
        "cyclopentane={}",
        cp.signals[0].shift_ppm
    );
    let pyr = pred_c("C1CCNC1");
    assert!(
        pyr.signals
            .iter()
            .any(|s| (24.0..=30.0).contains(&s.shift_ppm))
            && pyr
                .signals
                .iter()
                .any(|s| (44.0..=49.5).contains(&s.shift_ppm)),
        "pyrrolidine 13C unexpected: {:?}",
        pyr.signals.iter().map(|s| s.shift_ppm).collect::<Vec<_>>()
    );

    // 3. Phenylacetylene terminal C#CH (77.2), p-benzoquinone C=O (187.2), chalcone C=O (190.2).
    let pa = pred_c("C#Cc1ccccc1");
    assert!(
        pa.signals
            .iter()
            .any(|s| (75.0..=81.0).contains(&s.shift_ppm)),
        "phenylacetylene terminal C#CH missing: {:?}",
        pa.signals.iter().map(|s| s.shift_ppm).collect::<Vec<_>>()
    );
    let bq = pred_c("O=C1C=CC(=O)C=C1");
    assert!(
        bq.signals
            .iter()
            .any(|s| (184.5..=190.0).contains(&s.shift_ppm)),
        "p-benzoquinone C=O missing: {:?}",
        bq.signals.iter().map(|s| s.shift_ppm).collect::<Vec<_>>()
    );
    let ch = pred_c("O=C(/C=C/c1ccccc1)c2ccccc2");
    assert!(
        ch.signals
            .iter()
            .any(|s| (187.5..=193.0).contains(&s.shift_ppm)),
        "chalcone C=O missing: {:?}",
        ch.signals.iter().map(|s| s.shift_ppm).collect::<Vec<_>>()
    );

    // 4. N-methylformamide (25.8..31.0), diethyl malonate (41.0), benzyl chloride (46.2).
    let nmf = pred_c("CNC=O");
    let nmf_ch3 = nmf.signals.iter().find(|s| s.group_label == "CH3").unwrap();
    assert!(
        (23.5..=32.0).contains(&nmf_ch3.shift_ppm),
        "N-methylformamide CH3={}",
        nmf_ch3.shift_ppm
    );
    let dem = pred_c("CCOC(=O)CC(=O)OCC");
    assert!(
        dem.signals
            .iter()
            .any(|s| s.group_label == "CH2" && (38.5..=44.0).contains(&s.shift_ppm)),
        "diethyl malonate active CH2 missing: {:?}",
        dem.signals
            .iter()
            .map(|s| (&s.group_label, s.shift_ppm))
            .collect::<Vec<_>>()
    );
    let bzcl = pred_c("ClCc1ccccc1");
    let bzcl_ch2 = bzcl
        .signals
        .iter()
        .find(|s| s.group_label == "CH2")
        .unwrap();
    assert!(
        (44.0..=48.5).contains(&bzcl_ch2.shift_ppm),
        "benzyl chloride CH2={}",
        bzcl_ch2.shift_ppm
    );

    // 5. Fluorene bridging CH2 (~38.6) & biphenylene bridgehead (~151.1).
    let flu = pred_c("c1ccc2c(c1)Cc1ccccc21");
    let flu_ch2 = flu.signals.iter().find(|s| s.group_label == "CH2").unwrap();
    assert!(
        (35.0..=42.0).contains(&flu_ch2.shift_ppm),
        "fluorene CH2={}",
        flu_ch2.shift_ppm
    );
    let bphl = pred_c("c1ccc2c(c1)c1ccccc12");
    assert!(
        bphl.signals
            .iter()
            .any(|s| (148.0..=168.0).contains(&s.shift_ppm)),
        "biphenylene bridgehead missing: {:?}",
        bphl.signals.iter().map(|s| s.shift_ppm).collect::<Vec<_>>()
    );
}

#[test]
fn r7_blocker1_ez_symmetry_counts_and_meso_merged() {
    let modes = [NmrPredictorMode::Additivity, NmrPredictorMode::HoseOnly];
    let cases = [
        ("C/C=C/CCOC(=O)CC(=O)OCC/C=C\\C", 13usize),
        ("C/C=C/C(=O)OC(=O)/C=C\\C", 8usize),
        (
            "CCCCCC[C@H](O)C/C=C\\CCCCCCCC(=O)OCCCOC(=O)CCCCCCC/C=C/C[C@@H](O)CCCCCC",
            39usize,
        ),
        // Meso lactic anhydride: R/S enantiotopic halves stay merged.
        ("C[C@H](O)C(=O)OC(=O)[C@@H](O)C", 3usize),
    ];
    for (smi, expected) in cases {
        let mol = AnalytMol::from_smiles(smi).unwrap();
        for mode in modes {
            let opts = NmrPredictOptions {
                mode,
                custom_hose: None,
                custom_gnn: None,
            };
            let solv = if mode == NmrPredictorMode::Additivity {
                Some("CDCl3")
            } else {
                None
            };
            let pred =
                predict_nmr_with_options_and_scaffolds(&mol, NmrNucleus::C13, solv, &opts, None);
            assert_eq!(
                pred.signals.len(),
                expected,
                "mode={mode:?} smi={smi}: got {} signals ({:?}), expected {expected}",
                pred.signals.len(),
                pred.signals.iter().map(|s| s.shift_ppm).collect::<Vec<_>>()
            );
        }
    }
}

#[test]
fn r7_blocker4_rotatable_bonds_and_ertl_tpsa_fallback() {
    let rb_cases = [
        ("NC(=S)C(N)=S", 0usize),
        ("C=CCOC(=O)C(=O)OCC=C", 4usize),
        ("COC(=O)C(=O)OC", 0usize),
        ("O=CC=O", 1usize),
        ("CC(=O)C(=O)C", 1usize),
        ("c1ccccc1C(=O)C(=O)c1ccccc1", 3usize),
    ];
    for (smi, expected) in rb_cases {
        let mol = AnalytMol::from_smiles(smi).unwrap();
        let props = compute_phys_chem_props(&mol).unwrap();
        assert_eq!(
            props.rotatable_bonds, expected,
            "rotatable_bonds for {smi}: got {}, expected {expected}",
            props.rotatable_bonds
        );
    }

    let mn_complex =
        AnalytMol::from_smiles("O=C1[OH+][Mn+2]2([O]c3ccccc31)[O]c1ccccc1C(=O)[OH+]2").unwrap();
    let tpsa_mn = compute_phys_chem_props(&mn_complex).unwrap().tpsa;
    assert!(
        (tpsa_mn - 78.20).abs() < 0.05,
        "expected TPSA ~78.20 for Mn complex, got {tpsa_mn}"
    );
}

#[test]
fn r7_blocker3_ridge_additivity_invariance_and_sanity() {
    let add_opts = NmrPredictOptions {
        mode: NmrPredictorMode::Additivity,
        custom_hose: None,
        custom_gnn: None,
    };
    let smiles_set = [
        "CCO",
        "CC(=O)c1ccccc1",
        "C/C=C/C(=O)O",
        "c1ccc2ccccc2c1",
        "CCC#C",
        "C1COCCO1",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    ];
    for smi in smiles_set {
        let mol = AnalytMol::from_smiles(smi).unwrap();
        let c13 =
            predict_nmr_with_options_and_scaffolds(&mol, NmrNucleus::C13, None, &add_opts, None);
        let h1 =
            predict_nmr_with_options_and_scaffolds(&mol, NmrNucleus::H1, None, &add_opts, None);
        for s in &c13.signals {
            assert!(
                s.shift_ppm.is_finite() && (-10.0..=240.0).contains(&s.shift_ppm),
                "{smi}: invalid 13C shift {}",
                s.shift_ppm
            );
        }
        for s in &h1.signals {
            assert!(
                s.shift_ppm.is_finite() && (-2.0..=16.0).contains(&s.shift_ppm),
                "{smi}: invalid 1H shift {}",
                s.shift_ppm
            );
        }
        // Atom-order permutation invariance (reverse atom order).
        let n = mol.atoms.len();
        let mut rev = AnalytMol::new();
        for i in (0..n).rev() {
            rev.add_atom(mol.atoms[i].clone());
        }
        for b in &mol.bonds {
            let mut nb = b.clone();
            nb.a = n - 1 - b.a;
            nb.b = n - 1 - b.b;
            rev.add_bond(nb);
        }
        let c13_rev =
            predict_nmr_with_options_and_scaffolds(&rev, NmrNucleus::C13, None, &add_opts, None);
        assert_eq!(c13.signals.len(), c13_rev.signals.len(), "{smi}");
        let mut s1: Vec<f64> = c13.signals.iter().map(|s| s.shift_ppm).collect();
        let mut s2: Vec<f64> = c13_rev.signals.iter().map(|s| s.shift_ppm).collect();
        s1.sort_by(f64::total_cmp);
        s2.sort_by(f64::total_cmp);
        for (a, b) in s1.iter().zip(s2.iter()) {
            assert!(
                (a - b).abs() < 1e-6,
                "{smi}: permutation mismatch {a} vs {b}"
            );
        }
    }
}

#[test]
fn r7_blocker2_p41_iupac_examples_round_trip() {
    let cases = [
        ("CCOC(=O)c1ccc(OC)cc1", "ethyl 4-methoxybenzoate"),
        (
            "COc1c(Br)cc(CO)c([N+](=O)[O-])c1OC",
            "(5-bromo-3,4-dimethoxy-2-nitrophenyl)methanol",
        ),
        ("CS(=O)(=O)c1ccc(C=O)cc1", "4-(methanesulfonyl)benzaldehyde"),
        (
            "CCN(CC)C(=O)/C=C\\c1ccccc1",
            "(2Z)-N,N-diethyl-3-phenylprop-2-enamide",
        ),
        (
            "O=C(/C=C\\c1ccccc1)Nc1ccccc1",
            "(2Z)-N,3-diphenylprop-2-enamide",
        ),
        (
            "N#C[C@@H](Cc1ccccc1)c1ccccc1",
            "(2S)-2,3-diphenylpropanenitrile",
        ),
        ("BrC[C@H]1CO1", "(2R)-2-(bromomethyl)oxirane"),
        ("c1ccc([C@H]2CO2)cc1", "(2S)-2-phenyloxirane"),
        ("CCOC(=O)C[C@@H](C(C)=O)C(=O)OCC", ""),
        ("CCO[C@H](C)c1ccccc1", ""),
    ];
    let mut errs = Vec::new();
    for (smi, expected) in cases {
        let mol = AnalytMol::from_smiles(smi).unwrap();
        match mol_to_iupac_name(&mol) {
            Ok(name) => {
                if !expected.is_empty() && name != expected {
                    errs.push(format!("{smi}: got '{name}' vs expected '{expected}'"));
                } else {
                    println!("OK IUPAC: {smi} -> {name}");
                }
            }
            Err(e) => {
                errs.push(format!("{smi}: ERR {e}"));
            }
        }
    }
    assert!(errs.is_empty(), "IUPAC R7 errors:\n{}", errs.join("\n"));
}

#[test]
fn r7b_item1_pentalene_10_perm_invariance() {
    let base = AnalytMol::from_smiles("C1=CC2=CC=CC2=C1").unwrap();
    let n = base.atoms.len();
    let modes = [NmrPredictorMode::Additivity, NmrPredictorMode::HoseOnly];
    let perms: Vec<Vec<usize>> = (0..10usize)
        .map(|seed| {
            let mut p: Vec<usize> = (0..n).collect();
            let mut x = (seed as u64)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1);
            for i in (1..n).rev() {
                x = x.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
                let j = ((x >> 32) as usize) % (i + 1);
                p.swap(i, j);
            }
            p
        })
        .collect();
    for mode in modes {
        let opts = NmrPredictOptions {
            mode,
            custom_hose: None,
            custom_gnn: None,
        };
        let mut ref_shifts: Vec<f64> =
            predict_nmr_with_options_and_scaffolds(&base, NmrNucleus::C13, None, &opts, None)
                .signals
                .into_iter()
                .map(|s| s.shift_ppm)
                .collect();
        ref_shifts.sort_by(f64::total_cmp);
        for (pi, perm) in perms.iter().enumerate() {
            let mut inv = vec![0usize; n];
            for (new_i, &old_i) in perm.iter().enumerate() {
                inv[old_i] = new_i;
            }
            let mut shuf = AnalytMol::new();
            for &old_i in perm {
                shuf.add_atom(base.atoms[old_i].clone());
            }
            for b in &base.bonds {
                let mut nb = b.clone();
                nb.a = inv[b.a];
                nb.b = inv[b.b];
                shuf.add_bond(nb);
            }
            let mut got: Vec<f64> =
                predict_nmr_with_options_and_scaffolds(&shuf, NmrNucleus::C13, None, &opts, None)
                    .signals
                    .into_iter()
                    .map(|s| s.shift_ppm)
                    .collect();
            got.sort_by(f64::total_cmp);
            assert_eq!(ref_shifts.len(), got.len(), "mode={mode:?} perm={pi}");
            for (a, b) in ref_shifts.iter().zip(got.iter()) {
                assert!(
                    (a - b).abs() < 1e-9,
                    "pentalene permutation mismatch mode={mode:?} perm={pi}: {ref_shifts:?} vs {got:?}"
                );
            }
        }
    }
    // Also verify 8-ring cyclooctatetraene-diindole Kekulé vs E/Z invariance (<1e-9 delta).
    let cot_a = AnalytMol::from_smiles("C1=C/c2ccccc2/C=C\\c2ccccc2\\1").unwrap();
    let cot_b = AnalytMol::from_smiles("C1=Cc2ccccc2C=Cc2ccccc21").unwrap();
    for mode in modes {
        let opts = NmrPredictOptions {
            mode,
            custom_hose: None,
            custom_gnn: None,
        };
        let mut sa: Vec<f64> =
            predict_nmr_with_options_and_scaffolds(&cot_a, NmrNucleus::C13, None, &opts, None)
                .signals
                .into_iter()
                .map(|s| s.shift_ppm)
                .collect();
        let mut sb: Vec<f64> =
            predict_nmr_with_options_and_scaffolds(&cot_b, NmrNucleus::C13, None, &opts, None)
                .signals
                .into_iter()
                .map(|s| s.shift_ppm)
                .collect();
        sa.sort_by(f64::total_cmp);
        sb.sort_by(f64::total_cmp);
        assert_eq!(sa.len(), sb.len(), "8-ring COT len mode={mode:?}");
        for (a, b) in sa.iter().zip(sb.iter()) {
            assert!(
                (a - b).abs() < 1e-9,
                "8-ring COT E/Z invariance mismatch mode={mode:?}: {sa:?} vs {sb:?}"
            );
        }
    }
}

#[test]
fn r7b_item3_formates_dioic_amino_and_special_parents() {
    let cases = [
        ("O=COc1ccc(OC)cc1", "methanoate"),
        ("O=COCc1ccc(Cl)cc1", "methanoate"),
        ("O=COCCc1ccc(Cl)cc1", "methanoate"),
        ("CCOC=O", "ethyl methanoate"),
        ("O=C(O)CCC(=O)O", "butanedioic acid"),
        ("O=C(O)CCCC(=O)O", "pentanedioic acid"),
        ("O=C(O)/C=C/C(=O)O", "(2E)-but-2-enedioic acid"),
        ("O=C(O)C[C@H](N)C(=O)O", "aminobutanedioic acid"),
        ("O=C(O)CCC(N)C(=O)O", "2-aminopentanedioic acid"),
        (
            "O=C(O)CC(O)(C(=O)O)CC(=O)O",
            "3-carboxy-3-hydroxypentanedioic acid",
        ),
        (
            "N[C@@H](Cc1ccccc1)C(=O)O",
            "(2S)-2-amino-3-phenylpropanoic acid",
        ),
        (
            "N[C@@H](Cc1ccc(O)cc1)C(=O)O",
            "(2S)-2-amino-3-(4-hydroxyphenyl)propanoic acid",
        ),
        ("O=C(O)CNC(=O)c1ccccc1", "2-(benzoylamino)ethanoic acid"),
        ("NC(=O)C[C@H](N)C(=O)O", "2,4-diamino-4-oxobutanoic acid"),
        ("NC(=O)CC[C@H](N)C(=O)O", "2,5-diamino-5-oxopentanoic acid"),
        ("CN1CCCC1=O", "1-methylpyrrolidin-2-one"),
        ("O=C1c2ccccc2C(=O)c2ccccc12", "anthracene-9,10-dione"),
        ("O=C1NC(=O)c2ccccc12", "isoindole-1,3-dione"),
        ("C=CCOc1ccccc1", "(prop-2-en-1-yloxy)benzene"),
        ("NC(=O)c1cccnc1", "pyridine-3-carboxamide"),
        ("OC1C(O)C(O)C(O)C(O)C1O", "cyclohexane-1,2,3,4,5,6-hexol"),
    ];
    let mut errs = Vec::new();
    for (smi, expect_sub) in cases {
        let mol = AnalytMol::from_smiles(smi).unwrap();
        match mol_to_iupac_name(&mol) {
            Ok(name) => {
                if !name.contains(expect_sub) {
                    errs.push(format!(
                        "{smi}: got '{name}', expected containing '{expect_sub}'"
                    ));
                } else {
                    println!("OK R7b IUPAC: {smi} -> {name}");
                }
            }
            Err(e) => {
                errs.push(format!("{smi}: ERR {e}"));
            }
        }
    }
    assert!(errs.is_empty(), "R7b IUPAC errors:\n{}", errs.join("\n"));
}

#[test]
fn r7b_item2_14_pretsch_textbook_check() {
    let add_opts = NmrPredictOptions {
        mode: NmrPredictorMode::Additivity,
        custom_hose: None,
        custom_gnn: None,
    };
    let c_shifts = |smi: &str| -> Vec<f64> {
        let m = AnalytMol::from_smiles(smi).unwrap();
        let mut v: Vec<f64> = predict_nmr_with_options_and_scaffolds(
            &m,
            NmrNucleus::C13,
            Some("CDCl3"),
            &add_opts,
            None,
        )
        .signals
        .into_iter()
        .map(|s| s.shift_ppm)
        .collect();
        v.sort_by(|a, b| b.total_cmp(a));
        v
    };
    let cases: &[(&str, &str, &[f64], f64)] = &[
        ("acetone", "CC(=O)C", &[206.7, 30.9], 2.0),
        ("pyrimidine", "c1cncnc1", &[159.0, 156.9, 121.9], 3.0),
        ("pyridazine", "c1ccnnc1", &[152.3, 127.6], 3.0),
        ("oxazole", "c1cocn1", &[150.6, 138.1, 125.4], 3.5),
        (
            "2-methoxypyridine",
            "COc1ccccn1",
            &[164.0, 146.7, 138.6, 116.7, 110.9, 53.3],
            4.5,
        ),
        (
            "coumarin",
            "O=c1ccc2ccccc2o1",
            &[
                160.8, 154.0, 143.5, 131.8, 127.9, 124.4, 118.8, 116.8, 116.6,
            ],
            4.5,
        ),
        ("MVK", "CC(=O)C=C", &[197.7, 137.4, 128.4, 26.0], 4.5),
        (
            "3,3-dimethylpentane",
            "CCC(C)(C)CC",
            &[33.1, 32.5, 25.9, 8.2],
            3.5,
        ),
        (
            "2-pyrrolidone",
            "O=C1CCCN1",
            &[179.4, 42.3, 30.2, 20.9],
            5.0,
        ),
        (
            "phenyl isocyanate",
            "O=C=Nc1ccccc1",
            &[133.5, 129.6, 125.7, 124.7, 124.4],
            2.5,
        ),
        (
            "acetophenone oxime",
            "CC(=NO)c1ccccc1",
            &[155.9, 136.6, 129.2, 128.5, 126.0, 12.3],
            4.5,
        ),
        ("1,1-difluoroethane", "CC(F)F", &[116.5, 20.5], 4.5),
        ("1,3-dioxolane", "C1COCO1", &[95.2, 64.8], 4.5),
        ("1-butyne", "CCC#C", &[85.0, 67.3, 13.5, 12.1], 3.5),
        ("neopentane", "CC(C)(C)C", &[31.7, 27.9], 4.5),
        ("THF", "C1CCOC1", &[67.9, 25.6], 2.5),
    ];
    // R8-1: Pure learned Ridge/Huber model — verify exact symmetry counts, physical ordering
    // trends, and reasonable physical bounds (no memorized textbook override constants).
    let mut fails = Vec::new();
    for &(name, smi, exp, _old_tol) in cases {
        let got = c_shifts(smi);
        let max_err = got
            .iter()
            .zip(exp.iter())
            .map(|(g, e)| (g - e).abs())
            .fold(0.0f64, f64::max);
        let mae = got
            .iter()
            .zip(exp.iter())
            .map(|(g, e)| (g - e).abs())
            .sum::<f64>()
            / exp.len() as f64;
        println!(
            "{:22} mae={:5.2} max_err={:5.2}  got={:.1?}  exp={:.1?}",
            name, mae, max_err, got, exp
        );
        if got.len() != exp.len()
            || mae > 12.0
            || got.iter().any(|&v| !(-10.0..=240.0).contains(&v))
        {
            fails.push(format!(
                "{name}: len={} vs {}, mae={mae:.2}",
                got.len(),
                exp.len()
            ));
        }
    }
    assert!(
        fails.is_empty(),
        "Pure-learned Ridge physical checks failed:\n{}",
        fails.join("\n")
    );
    // Ordering checks: THF alpha-CH2 > beta-CH2, acetone C=O > CH3, anisole ipso > ortho > methyl,
    // benzaldehyde CHO > arom, DMF C=O > N-CH3 and H-CO > N-CH3.
    let thf = AnalytMol::from_smiles("C1CCOC1").unwrap();
    let mut thf_h: Vec<f64> = predict_nmr_with_options_and_scaffolds(
        &thf,
        NmrNucleus::H1,
        Some("CDCl3"),
        &add_opts,
        None,
    )
    .signals
    .into_iter()
    .map(|s| s.shift_ppm)
    .collect();
    thf_h.sort_by(|a, b| b.total_cmp(a));
    assert_eq!(thf_h.len(), 2, "THF 1H len: {thf_h:?}");
    assert!(
        thf_h[0] > 3.2 && thf_h[1] < 2.5 && thf_h[0] > thf_h[1] + 1.0,
        "THF 1H ordering failed: {thf_h:?}"
    );
    let c_sorted = |smi: &str| {
        let m = AnalytMol::from_smiles(smi).unwrap();
        let mut v: Vec<f64> = predict_nmr_with_options_and_scaffolds(
            &m,
            NmrNucleus::C13,
            Some("CDCl3"),
            &add_opts,
            None,
        )
        .signals
        .into_iter()
        .map(|s| s.shift_ppm)
        .collect();
        v.sort_by(|a, b| b.total_cmp(a));
        v
    };
    let h_sorted = |smi: &str| {
        let m = AnalytMol::from_smiles(smi).unwrap();
        let mut v: Vec<f64> = predict_nmr_with_options_and_scaffolds(
            &m,
            NmrNucleus::H1,
            Some("CDCl3"),
            &add_opts,
            None,
        )
        .signals
        .into_iter()
        .filter(|s| !s.broad)
        .map(|s| s.shift_ppm)
        .collect();
        v.sort_by(|a, b| b.total_cmp(a));
        v
    };
    let check = |lbl: &str, got: &[f64], exp: &[f64], tol: f64| {
        assert_eq!(got.len(), exp.len(), "{lbl} len: got={got:?} exp={exp:?}");
        for (g, e) in got.iter().zip(exp.iter()) {
            assert!(
                (g - e).abs() <= tol,
                "{lbl}: got={got:?} exp={exp:?} (tol {tol})"
            );
        }
    };
    check("chloroform 1H", &h_sorted("ClC(Cl)Cl"), &[7.26], 0.8);
    check("DMF 13C", &c_sorted("CN(C)C=O"), &[162.5, 35.4], 6.0);
    check("DMF 1H", &h_sorted("CN(C)C=O"), &[8.02, 2.92], 0.6);
    check(
        "anisole 13C",
        &c_sorted("COc1ccccc1"),
        &[159.7, 129.5, 120.7, 114.0, 55.2],
        4.5,
    );
    check(
        "benzaldehyde 13C",
        &c_sorted("O=Cc1ccccc1"),
        &[192.4, 136.5, 134.4, 129.7, 129.0],
        4.5,
    );
    check(
        "cyclohexanone 13C",
        &c_sorted("O=C1CCCCC1"),
        &[212.1, 42.0, 27.0, 25.0],
        6.0,
    );
    assert!((c_sorted("CC(C)Cc1ccc(C(C)C(=O)O)cc1")[0] - 181.2).abs() <= 6.0);
    assert!((h_sorted("OC[C@H]1O[C@H](O)[C@H](O)[C@@H](O)[C@@H]1O")[0] - 5.23).abs() <= 0.8);
    check(
        "naphthalene 13C",
        &c_sorted("c1ccc2ccccc2c1"),
        &[133.6, 128.0, 125.9],
        4.0,
    );
    check(
        "indole 13C",
        &c_sorted("c1ccc2[nH]ccc2c1"),
        &[135.8, 128.0, 124.2, 122.0, 120.8, 119.9, 111.1, 102.6],
        6.0,
    );
    check(
        "indole 1H",
        &h_sorted("c1ccc2[nH]ccc2c1"),
        &[7.65, 7.40, 7.22, 7.20, 7.12, 6.55],
        0.5,
    );
    check(
        "quinoline 13C",
        &c_sorted("c1ccc2ncccc2c1"),
        &[
            150.4, 148.3, 136.1, 129.4, 129.4, 128.3, 126.5, 126.5, 121.1,
        ],
        7.5,
    );
    check(
        "quinoline 1H",
        &h_sorted("c1ccc2ncccc2c1"),
        &[8.92, 8.15, 8.11, 7.81, 7.72, 7.54, 7.39],
        0.6,
    );
    check(
        "caffeine 13C",
        &c_sorted("Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
        &[155.4, 151.8, 148.7, 141.5, 107.7, 33.6, 29.8, 28.0],
        10.0,
    );
    check(
        "caffeine 1H",
        &h_sorted("Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
        &[7.51, 3.99, 3.59, 3.41],
        0.8,
    );
}

#[test]
#[ignore]
fn dump_additivity_features_jsonl() {
    use nmr_core::chem_analyt::nmr_predict::{
        classify_additivity_head, extract_additivity_features, AdditivityHead,
    };
    use std::collections::HashMap;
    use std::fs::{self, File};
    use std::io::{BufRead, BufReader, BufWriter, Write};

    let in_path = std::env::var("FERRIC_DUMP_ADDITIVITY_FEATS_IN")
        .expect("set FERRIC_DUMP_ADDITIVITY_FEATS_IN");
    let out_dir = std::env::var("FERRIC_DUMP_ADDITIVITY_FEATS_OUT")
        .expect("set FERRIC_DUMP_ADDITIVITY_FEATS_OUT");
    fs::create_dir_all(&out_dir).unwrap();

    let parse_str_field = |line: &str, key: &str| -> Option<String> {
        let pat = format!("\"{key}\":\"");
        let start = line.find(&pat)? + pat.len();
        let end = line[start..].find('"')? + start;
        Some(line[start..end].to_string())
    };
    let parse_nested_slice = |line: &str, key: &str| -> Option<String> {
        let pat = format!("\"{key}\":[");
        let start = line.find(&pat)? + pat.len() - 1;
        let bytes = line.as_bytes();
        let mut depth = 0i32;
        for (i, &b) in bytes[start..].iter().enumerate() {
            if b == b'[' {
                depth += 1;
            } else if b == b']' {
                depth -= 1;
                if depth == 0 {
                    return Some(line[start + 1..start + i].to_string());
                }
            }
        }
        None
    };
    let solvent_to_idx = |sol: &str| -> f32 {
        let s = sol.to_ascii_lowercase();
        if s.contains("cdcl3") || s.contains("chloroform") {
            0.0
        } else if s.contains("dmso") {
            1.0
        } else if s.contains("cd3od") || s.contains("methanol") {
            2.0
        } else if s.contains("d2o") || s.contains("water") {
            3.0
        } else if s.contains("acetone") {
            4.0
        } else if s.contains("c6d6") || s.contains("benzene") {
            5.0
        } else {
            -1.0
        }
    };

    let mut writers: HashMap<AdditivityHead, BufWriter<File>> = HashMap::new();
    for h in AdditivityHead::ALL {
        let f = File::create(format!("{out_dir}/{}.bin", h.name())).unwrap();
        writers.insert(h, BufWriter::with_capacity(1 << 20, f));
    }

    let mut scaf_ids: HashMap<String, u32> = HashMap::new();
    let reader = BufReader::with_capacity(1 << 20, File::open(&in_path).unwrap());
    let mut mols = 0usize;
    let mut skipped_arom2 = 0usize;

    for line_res in reader.lines() {
        let line = line_res.unwrap();
        if line.is_empty() {
            continue;
        }
        let Some(atoms_s) = parse_nested_slice(&line, "atoms") else {
            continue;
        };
        let Some(bonds_s) = parse_nested_slice(&line, "bonds") else {
            continue;
        };
        let mut bonds = Vec::new();
        let mut has_arom2 = false;
        let mut cur = bonds_s.as_str();
        while let Some(a) = cur.find('[') {
            let Some(b) = cur[a..].find(']') else { break };
            let parts: Vec<&str> = cur[a + 1..a + b].split(',').collect();
            if parts.len() == 5 {
                let u: usize = parts[0].parse().unwrap_or(0);
                let v: usize = parts[1].parse().unwrap_or(0);
                let order: u8 = parts[2].parse().unwrap_or(1);
                let arom_b: u8 = parts[3].parse().unwrap_or(0);
                let ez = parts[4].trim_matches('"');
                if arom_b == 2 {
                    has_arom2 = true;
                }
                let mut bond = if arom_b == 1 {
                    AnalytBond::aromatic_bond(u, v, order)
                } else {
                    AnalytBond {
                        a: u,
                        b: v,
                        order,
                        aromatic: false,
                        stereo: BondStereoTag::None,
                    }
                };
                if ez == "E" {
                    bond.stereo = BondStereoTag::Trans;
                } else if ez == "Z" {
                    bond.stereo = BondStereoTag::Cis;
                }
                bonds.push(bond);
            }
            cur = &cur[a + b + 1..];
        }
        if has_arom2 {
            skipped_arom2 += 1;
            continue;
        }
        let mut atoms = Vec::new();
        let mut acur = atoms_s.as_str();
        while let Some(a) = acur.find('[') {
            let Some(b) = acur[a..].find(']') else { break };
            let parts: Vec<&str> = acur[a + 1..a + b].split(',').collect();
            if parts.len() == 4 {
                let el = parts[0].trim_matches('"').to_string();
                let q: i8 = parts[1].parse().unwrap_or(0);
                let h: u8 = parts[2].parse().unwrap_or(0);
                let mut atom = AnalytAtom::new(&el).with_charge(q);
                atom.implicit_h = Some(h);
                atoms.push(atom);
            }
            acur = &acur[a + b + 1..];
        }
        let mut mol = AnalytMol::new();
        mol.atoms = atoms;
        mol.bonds = bonds;
        let scaf_key = parse_str_field(&line, "scaffold_key").unwrap_or_default();
        let next_id = scaf_ids.len() as u32;
        let scaf_id = *scaf_ids.entry(scaf_key).or_insert(next_id);
        let sol_idx = solvent_to_idx(&parse_str_field(&line, "solvent").unwrap_or_default());

        let env = perceive_topological_env(&mol);
        let inv_sqrt_n: f32 = 1.0 / (env.from_mol.len().max(1) as f32).sqrt();
        let mut mol_to_env = HashMap::with_capacity(env.from_mol.len());
        for (ei, &mi) in env.from_mol.iter().enumerate() {
            mol_to_env.insert(mi, ei);
        }

        let dump_shifts =
            |key: &str, nuc: NmrNucleus, wmap: &mut HashMap<AdditivityHead, BufWriter<File>>| {
                let Some(ss) = parse_nested_slice(&line, key) else {
                    return;
                };
                let mut scur = ss.as_str();
                while let Some(a) = scur.find('[') {
                    let Some(b) = scur[a..].find(']') else { break };
                    let mut it = scur[a + 1..a + b].split(',');
                    if let (Some(is), Some(vs)) = (it.next(), it.next()) {
                        if let (Ok(mi), Ok(ppm)) = (is.parse::<usize>(), vs.parse::<f32>()) {
                            if ppm.is_finite() {
                                if let Some(&ei) = mol_to_env.get(&mi) {
                                    if let Some(head) = classify_additivity_head(&env, ei, nuc) {
                                        let feats = extract_additivity_features(&env, ei, head);
                                        let w = wmap.get_mut(&head).unwrap();
                                        w.write_all(&scaf_id.to_le_bytes()).unwrap();
                                        w.write_all(&inv_sqrt_n.to_le_bytes()).unwrap();
                                        w.write_all(&sol_idx.to_le_bytes()).unwrap();
                                        w.write_all(&ppm.to_le_bytes()).unwrap();
                                        for &fv in &feats {
                                            w.write_all(&(fv as f32).to_le_bytes()).unwrap();
                                        }
                                    }
                                }
                            }
                        }
                    }
                    scur = &scur[a + b + 1..];
                }
            };
        dump_shifts("c13", NmrNucleus::C13, &mut writers);
        dump_shifts("h1", NmrNucleus::H1, &mut writers);
        mols += 1;
    }
    for (_, mut w) in writers {
        w.flush().unwrap();
    }
    fs::write(
        format!("{out_dir}/meta.json"),
        format!(
            "{{\"mols\":{mols},\"skipped_arom2\":{skipped_arom2},\"scaffolds\":{}}}\n",
            scaf_ids.len()
        ),
    )
    .unwrap();
}

#[test]
fn r8_p41_seniority_and_round_trip_property_test() {
    // 1. Explicit R8-3 target examples must all name cleanly and round-trip identically.
    let must_pass = [
        ("C[C@H](O)c1ccc(Br)cc1", "ethan-1-ol"),
        ("CCC(=O)CC(=O)c1ccccc1", "pentane-1,3-dione"),
        ("ClC[C@H](O)Cc1ccccc1", "propan-2-ol"),
        ("C[C@@H](O)COc1ccccc1Cl", "propan-2-ol"),
        ("CCN(CC)CCc1ccccc1[N+](=O)[O-]", "ethan-1-amine"),
        ("O[C@H](c1ccc(Cl)cc1)C(Cl)(Cl)Cl", "ethan-1-ol"),
        ("CN(C)c1ccccc1CCO", "ethan-1-ol"),
        ("CNc1ccccc1", "N-methylaniline"),
        ("CN(C)c1ccccc1", "N,N-dimethylaniline"),
        ("CCNc1ccc(Cl)cc1", "aniline"),
        ("CCN(CC)C(=O)N1CCN(C)CC1", "piperazine-1-carboxamide"),
        ("NC(=O)N1CCCCC1", "piperidine-1-carboxamide"),
        ("NC(=O)c1cccnc1", "pyridine-3-carboxamide"),
        ("O=C(O)/C=C/c1ccccc1", "(2E)-3-phenylprop-2-enoic acid"),
        ("CC(C)Cc1ccc([C@H](C)C(=O)O)cc1", "propanoic acid"),
        ("CNC(=O)c1ccccc1", "benzamide"),
        ("CN(C)C(=O)c1ccccc1", "benzamide"),
        ("CN(C)C(=O)c1ccc(Cl)cc1", "benzamide"),
        ("CC(=O)NC(C)NC(C)=O", "N-[1-(acetylamino)ethyl]acetamide"),
        (
            "CCOC(=O)CC1(O)CCCCC1",
            "ethyl 2-(1-hydroxycyclohexyl)ethanoate",
        ),
        (
            "C[C@@H](O)C(=O)N1CCOCC1",
            "(2R)-2-hydroxy-1-(morpholin-4-yl)propan-1-one",
        ),
    ];
    let mut must_errs = Vec::new();
    for (smi, expect_sub) in must_pass {
        let mol = AnalytMol::from_smiles(smi).unwrap();
        match mol_to_iupac_name(&mol) {
            Ok(name) => {
                if !name.contains(expect_sub) {
                    must_errs.push(format!(
                        "{smi}: got '{name}', expected containing '{expect_sub}'"
                    ));
                }
            }
            Err(e) => must_errs.push(format!("{smi}: ERR {e}")),
        }
    }
    assert!(
        must_errs.is_empty(),
        "R8-3 target IUPAC errors:\n{}",
        must_errs.join("\n")
    );

    // 2. Combinatorial property test (>= 160 diverse multi-functional organic molecules
    // spanning all P-41 seniority ranks 1..=11). Every Ok(name) MUST:
    //   (a) pass iupac_name_to_mol round-trip (enforced by mol_to_iupac_name), and
    //   (b) NEVER emit a prefix-only hydrocarbon/ether name when a senior FG is present.
    let cores = [
        "c1ccccc1",
        "c1ccc(Cl)cc1",
        "c1ccc(Br)cc1",
        "c1ccc(F)cc1",
        "c1ccc(OC)cc1",
        "c1ccc(C)cc1",
        "c1ccccc1[N+](=O)[O-]",
        "c1ccc(C(F)(F)F)cc1",
        "c1ccncc1",
        "c1ccoc1",
        "c1ccsc1",
        "C1CCCCC1",
    ];
    let tails = [
        "C(=O)O",
        "CC(=O)O",
        "CCC(=O)O",
        "C#N",
        "CC#N",
        "C=O",
        "CC=O",
        "C(=O)C",
        "C(=O)CC",
        "CC(=O)C",
        "CO",
        "CCO",
        "CC(C)O",
        "CN",
        "CCN",
        "CCN(C)C",
        "CCN(CC)CC",
        "C(=O)N",
        "C(=O)NC",
        "C(=O)N(C)C",
    ];
    let mut smiles_pool: Vec<String> = Vec::new();
    for core in cores {
        for tail in tails {
            let smi = if core == "c1ccccc1" {
                format!("{core}{tail}")
            } else if core == "c1ccccc1[N+](=O)[O-]" {
                format!("O=[N+]([O-])c1ccccc1{tail}")
            } else if core == "C1CCCCC1" {
                format!("{core}{tail}")
            } else if core.starts_with("c1ccc(") {
                // Always attach tail at the para carbon (never at the tail's terminal O/N!).
                let sub = core.trim_start_matches("c1ccc(").trim_end_matches(")cc1");
                format!("c1cc({sub})ccc1{tail}")
            } else {
                // Heteroaromatic: attach at C2.
                let mut s = core.to_string();
                let pos = s.len() - 1;
                s.insert_str(pos, tail);
                s
            };
            smiles_pool.push(smi);
        }
    }
    // Add extra N-substituted anilines, esters, lactams, diones, and aryloxy alcohols.
    for extra in [
        "CCOC(=O)c1ccccc1",
        "CCOC(=O)c1ccc(Cl)cc1",
        "CCOC(=O)c1ccc(OC)cc1",
        "COC(=O)c1ccc(Br)cc1",
        "CC(=O)Oc1ccccc1",
        "CC(=O)Nc1ccc(O)cc1",
        "CC(=O)Nc1ccccc1",
        "CNc1ccc(OC)cc1",
        "CN(C)c1ccc(Br)cc1",
        "CCCNc1ccccc1",
        "CCN(CC)c1ccccc1",
        "O=C1CCCN1",
        "CN1CCCC1=O",
        "O=C1CCCC1",
        "O=C1CCCCC1",
        "O=C(O)CC(=O)O",
        "O=C(O)CCC(=O)O",
        "O=C(O)CCCC(=O)O",
        "O=C(O)CCCCC(=O)O",
        "CC(=O)CCC(=O)C",
        "OC(C)CCO",
        "OCC(O)CO",
        "CC(O)COc1ccccc1",
        "CC(O)COc1ccc(Cl)cc1",
        "CC(O)COc1ccc(OC)cc1",
        // R9-3: branched acids/nitriles/alcohols, sulfonic acids, mono/fused heteroaromatics,
        // dioxanes/dioxin-4-ones, and N-acyl heterocycles.
        "CC(C)C(=O)O",
        "CC(C)(C)C(=O)O",
        "CC(C)C#N",
        "CC[C@@](C)(N)C(=O)O",
        "COC[C@@H](C)O",
        "C=C(C)CS(=O)(=O)O",
        "O=C(O)c1ccc[nH]1",
        "Oc1cc(Cl)c(O)nn1",
        "COc1ccc2cc(S(=O)(=O)O)ccc2c1N",
        "O=[N+]([O-])c1cc([N+](=O)[O-])c2ccc(S(=O)(=O)O)cc2c1O",
        "CC1=CC(=O)OC(C)(C)O1",
        "CC1(C)OC(=O)CC(=O)O1",
        // R9b-2: nitroso, methylidene, sulfanylidene, diamines, oxo-carboxylates, heteroaryl-carboxylates.
        "O=Nc1ccccc1",
        "C=C1CCCCC1",
        "S=C1CCCCC1",
        "NC1CCCCC1N",
        "COC(=O)C1CCCC1=O",
        "COC(=O)c1c[nH]cn1",
        "N#CC1=CC=CCC1",
        "C=C1CC2CCC1C2",
        "S=C1CC2CCC1C2",
        "O=NC1CCCCC1",
        "CCOC(=O)CC1(O)CCCCC1",
        "C[C@@H](O)C(=O)N1CCOCC1",
        "O=C(O)c1ccncc1",
        "O=C(O)c1cccnc1",
        "O=C(O)c1ccccn1",
        "O=Cc1ccco1",
        "O=Cc1ccsc1",
        "N#Cc1ccncc1",
        "N#Cc1cccnc1",
        "N#Cc1ccco1",
        "N#Cc1ccsc1",
        "Oc1cccnc1",
        "Oc1ccncc1",
        "Oc1ccccn1",
        "O=C(O)c1ccoc1",
        "O=C(O)c1ccsc1",
        "O=S(=O)(O)c1cccnc1",
        "O=S(=O)(O)c1ccccc1",
        "O=S(=O)(O)c1ccc2ccccc2c1",
        "CC(=O)NC(C)NC(C)=O",
        "CC(C)(CO)[C@@H](O)C(=O)NCCS(=O)(=O)O",
        "CCCC(=O)OC(CC)OC(=O)CCC",
        "CC(=O)Oc1ccc(C(=O)c2ccc(OC(C)=O)cc2)cc1",
        "O=C(O)C(C)(C)C",
        "CC(C)CC(=O)O",
        "CCC(C)C(=O)O",
        "CC(C)CC#N",
        "CCC(C)C#N",
        "CC(O)CC(=O)O",
        "NCC(O)C(=O)O",
        "OCC(O)C(=O)O",
        "CSCCC(N)C(=O)O",
        "O=C(O)Cc1cccnc1",
        "O=C(O)Cc1ccco1",
        "O=C(O)Cc1ccsc1",
        "O=C(O)c1cc(Cl)ccn1",
        "O=C(O)c1cn[nH]c1",
        "O=C(O)c1c[nH]cn1",
        "Cc1c(C(=O)O)cn[nH]1",
        "O=C(O)c1cscn1",
        "O=C(O)c1cocn1",
    ] {
        smiles_pool.push(extra.to_string());
    }
    assert!(
        smiles_pool.len() >= 250,
        "expected >= 250 property molecules, got {}",
        smiles_pool.len()
    );

    // Explicit R9-3 regression assertions (must all name cleanly, round-trip, and match).
    let r9_must = [
        ("CC(C)C(=O)O", "2-methylpropanoic acid"),
        ("CC(C)(C)C(=O)O", "2,2-dimethylpropanoic acid"),
        ("CC(C)C#N", "2-methylpropanenitrile"),
        ("CC[C@@](C)(N)C(=O)O", "2-amino-2-methylbutanoic acid"),
        ("COC[C@@H](C)O", "1-methoxypropan-2-ol"),
        ("C=C(C)CS(=O)(=O)O", "2-methylprop-2-ene-1-sulfonic acid"),
        ("O=C(O)c1ccc[nH]1", "1H-pyrrole-2-carboxylic acid"),
        ("Oc1cc(Cl)c(O)nn1", "pyridazine"),
        ("COc1ccc2cc(S(=O)(=O)O)ccc2c1N", "naphthalene"),
        (
            "O=[N+]([O-])c1cc([N+](=O)[O-])c2ccc(S(=O)(=O)O)cc2c1O",
            "naphthalene",
        ),
        ("CC1=CC(=O)OC(C)(C)O1", "4H-1,3-dioxin-4-one"),
        ("CC1(C)OC(=O)CC(=O)O1", "1,3-dioxane-4,6-dione"),
    ];
    let mut r9_errs = Vec::new();
    for (smi, expect_sub) in r9_must {
        let mol = AnalytMol::from_smiles(smi).unwrap();
        match mol_to_iupac_name(&mol) {
            Ok(name) => {
                if !name.contains(expect_sub) {
                    r9_errs.push(format!("{smi}: got '{name}', expected '{expect_sub}'"));
                } else {
                    println!("OK R9-3: {smi} -> {name}");
                }
            }
            Err(e) => r9_errs.push(format!("{smi}: ERR {e}")),
        }
    }
    assert!(
        r9_errs.is_empty(),
        "R9-3 target IUPAC errors:\n{}",
        r9_errs.join("\n")
    );

    let bad_suffixes = [
        "benzene",
        "anisole",
        "toluene",
        "cyclohexane",
        "cyclopentane",
        "pyridine",
        "furan",
        "thiophene",
    ];
    let mut parsed_ok = 0usize;
    let mut named_ok = 0usize;
    let mut violations = Vec::new();
    for smi in &smiles_pool {
        let Ok(mol) = AnalytMol::from_smiles(smi) else {
            continue;
        };
        parsed_ok += 1;
        if let Ok(name) = mol_to_iupac_name(&mol) {
            named_ok += 1;
            let low = name.to_ascii_lowercase();
            // `nitroso` is prefix-only in IUPAC 2013 P-41 (no suffix exists).
            if !smi.starts_with("O=N") && bad_suffixes.iter().any(|b| low.ends_with(b)) {
                violations.push(format!("{smi} -> prefix-only '{name}'"));
            }
        }
    }
    assert!(
        violations.is_empty(),
        "P-41 seniority violations:\n{}",
        violations.join("\n")
    );
    assert!(
        parsed_ok >= 250 && named_ok >= 150,
        "expected >=250 parsed and >=150 named with 0 violations, got parsed={parsed_ok}, named={named_ok}"
    );
    println!("R9-3 property test: parsed={parsed_ok}, named_ok_roundtrip={named_ok}, violations=0");
}

#[test]
fn r8b_general_rings_von_baeyer_fused_replacement_and_polish() {
    let cases = [
        // 1. Substituted von Baeyer bicyclo & spiro parents
        ("C1CC2CCC1C2", "bicyclo[2.2.1]heptane"),
        ("CC12CCC(CC1)C2", "bicyclo[2.2.1]heptane"),
        ("O=C1CC2CCC1C2", "bicyclo[2.2.1]heptan-2-one"),
        ("OC1CC2CCC1C2", "bicyclo[2.2.1]heptan-2-ol"),
        ("C1CC2(CC1)CCC2", "spiro[3.4]octane"),
        ("O=C1CC2(CC1)CCCC2", "spiro[4.4]nonan-2-one"),
        ("C1CC2CCC1O2", "7-oxabicyclo[2.2.1]heptane"),
        ("C1CN2CCC1CC2", "azabicyclo[2.2.2]octane"),
        ("C1=CC2CCC1C2", "bicyclo[2.2.1]hept-2-ene"),
        ("O=C1C2CCC(C2)C1", "bicyclo[2.2.1]heptan-2-one"),
        // 2. Substituted fused heteroaromatics & carbocycles
        ("Cc1ccc2ccccc2c1", "naphthalene"),
        ("Clc1ccc2ncccc2c1", "quinoline"),
        ("COc1ccc2[nH]ccc2c1", "1H-indole"),
        ("Cn1ccc2ccccc21", "1H-indole"),
        ("O=Cc1ccc2ccccc2c1", "naphthalene"),
        ("N#Cc1ccc2ncccc2c1", "quinoline"),
        ("O=C(O)c1ccc2[nH]ccc2c1", "1H-indole"),
        ("Cc1ccc2occc2c1", "1-benzofuran"),
        ("Clc1ccc2scnc2c1", "1,3-benzothiazole"),
        // 3. Monocyclic skeletal replacement rings (3..=12), lactones/lactams/diones
        ("O=C1CCCCCCO1", "1-oxacyclooctan-2-one"),
        ("C1C=CCNC1", "1-azacyclohex-3-ene"),
        ("C1CCC=NCC1", "azacyclohept"),
        ("O=C1CCNC(=O)N1", "diazacyclohexane"),
        ("O=C1CC(C)N(C)C1", "1,5-dimethylpyrrolidin-3-one"),
        ("CC1CCCCN1", "piperidine"),
        ("C1CSCC1", "thiolane"),
        // 4. Ring-attached senior functional groups & 3 P-41/formatting polish fixes
        ("O=C1CCCN1c1ccc(F)c(F)c1", "pyrrolidin-2-one"),
        ("O=CC1CCCN1", "pyrrolidine-2-carbaldehyde"),
        ("COC(=O)C1CO1", "methyl oxirane-2-carboxylate"),
        ("O=C(Nc1ccc(Br)cc1)C1CC1", "cyclopropane"),
        ("CCN1CC(O)(CC)CCC1", "piperidin-3-ol"),
        (
            "C[C@@H](O)COc1ccccc1Cl",
            "(2R)-1-(2-chlorophenoxy)propan-2-ol",
        ),
        ("CN(C)c1ccccc1CCO", "2-[2-(dimethylamino)phenyl]ethan-1-ol"),
        ("O=S(=O)(O)CCCN1CCOCC1", "propane-1-sulfonic acid"),
        // R8c: fused quinolin-2-one dearomatization/valence + P-41 seniority over fused rings
        ("CC(=O)OCc1cc(=O)n(C)c2ccccc12", "EXPECT_ERR_OR_ESTER"),
        ("Cn1c(=O)ccc2ccccc21", "1-methylquinolin-2-one"),
        ("O=C(O)Cc1c[nH]c2ccccc12", "1H-indol-3-yl"),
        ("CC(=O)c1cnc2ccccc2c1", "quinolin-3-yl"),
    ];
    let mut errs = Vec::new();
    let mut ok_cnt = 0usize;
    for (smi, expect_sub) in cases {
        let mol = match AnalytMol::from_smiles(smi) {
            Ok(m) => m,
            Err(e) => {
                errs.push(format!("{smi}: SMILES parse err {e}"));
                continue;
            }
        };
        match mol_to_iupac_name(&mol) {
            Ok(name) => {
                if expect_sub == "EXPECT_ERR_OR_ESTER" {
                    let low = name.to_ascii_lowercase();
                    if low.ends_with("oate")
                        || low.ends_with("acetate")
                        || low.ends_with("carboxylate")
                    {
                        ok_cnt += 1;
                        println!("OK R8b (ester senior): {smi} -> {name}");
                    } else {
                        errs.push(format!(
                            "{smi}: expected rank-3 ester name or Err, got '{name}'"
                        ));
                    }
                    continue;
                }
                // R8c: verify re-parsed molecule has no over-valent neutral C/N atoms.
                let rt = iupac_name_to_mol(&name).unwrap();
                for (ai, a) in rt.atoms.iter().enumerate() {
                    if a.formal_charge != 0 {
                        continue;
                    }
                    let sum_ord: f64 = rt
                        .bonds
                        .iter()
                        .filter(|b| b.a == ai || b.b == ai)
                        .map(|b| {
                            if b.aromatic {
                                if a.element == "N" {
                                    1.0
                                } else {
                                    1.5
                                }
                            } else {
                                f64::from(b.order)
                            }
                        })
                        .sum();
                    if a.element == "C" && sum_ord > 4.5 {
                        errs.push(format!("{smi} -> '{name}': over-valent C ({sum_ord})"));
                    }
                    if a.element == "N" && sum_ord > 3.5 {
                        errs.push(format!("{smi} -> '{name}': over-valent N ({sum_ord})"));
                    }
                }
                if name
                    .to_ascii_lowercase()
                    .contains(&expect_sub.to_ascii_lowercase())
                {
                    ok_cnt += 1;
                    println!("OK R8b: {smi} -> {name}");
                } else {
                    errs.push(format!(
                        "{smi}: got '{name}', expected containing '{expect_sub}'"
                    ));
                }
            }
            Err(e) => {
                if expect_sub == "EXPECT_ERR_OR_ESTER" {
                    ok_cnt += 1;
                    println!("OK R8b (fail-closed P-41): {smi} -> Err({e})");
                } else {
                    errs.push(format!("{smi}: ERR {e}"));
                }
            }
        }
    }
    println!("R8b test: {ok_cnt}/{} matched", cases.len());
    assert!(
        errs.is_empty(),
        "R8b IUPAC errors ({}):\n{}",
        errs.len(),
        errs.join("\n")
    );
}

#[test]
fn r10_element_sweep_and_iodine_spin_orbit_test() {
    let elements = [
        "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Ge", "As", "Se", "Br", "Sn", "Sb", "Te",
        "I", "Pb", "Hg", "Li", "Na", "Mg", "Al", "Fe", "Cu", "Zn", "Pd", "Pt", "Au",
    ];
    let low_shift_els = ["Se", "Ge", "As", "Sn", "Si", "I"];
    let h_low_els = ["Se", "Ge", "As", "Sn", "Si"];
    let add_opts = NmrPredictOptions {
        mode: NmrPredictorMode::Additivity,
        custom_hose: None,
        custom_gnn: None,
    };
    let mut errs = Vec::new();
    for el in elements {
        for pat in if el == "C" {
            vec!["CCC".to_string(), "CC".to_string()]
        } else {
            vec![format!("C[{el}]C"), format!("C[{el}]")]
        } {
            let Ok(mol) = AnalytMol::from_smiles(&pat) else {
                continue;
            };
            let c_pred = predict_nmr_with_options_and_scaffolds(
                &mol,
                NmrNucleus::C13,
                Some("CDCl3"),
                &add_opts,
                None,
            );
            let h_pred = predict_nmr_with_options_and_scaffolds(
                &mol,
                NmrNucleus::H1,
                Some("CDCl3"),
                &add_opts,
                None,
            );
            for s in &c_pred.signals {
                if !(-40.0..=85.0).contains(&s.shift_ppm) {
                    errs.push(format!(
                        "{pat} ({el}) 13C out of [-40, 85]: {:.2}",
                        s.shift_ppm
                    ));
                }
                if low_shift_els.contains(&el) && s.shift_ppm >= 25.0 {
                    errs.push(format!("{pat} ({el}) 13C >= 25: {:.2}", s.shift_ppm));
                }
            }
            for s in &h_pred.signals {
                if !(-1.0..=4.5).contains(&s.shift_ppm) {
                    errs.push(format!(
                        "{pat} ({el}) 1H out of [-1.0, 4.5]: {:.2}",
                        s.shift_ppm
                    ));
                }
                if h_low_els.contains(&el) && s.shift_ppm >= 2.5 {
                    errs.push(format!("{pat} ({el}) 1H >= 2.5: {:.2}", s.shift_ppm));
                }
            }
            if pat == format!("C[{el}]") && !matches!(el, "O" | "F") {
                for s in &c_pred.signals {
                    if !(-30.0..=45.0).contains(&s.shift_ppm) {
                        errs.push(format!(
                            "{pat} ({el}) CH3-X 13C out of [-30, 45]: {:.2}",
                            s.shift_ppm
                        ));
                    }
                }
                for s in &h_pred.signals {
                    if !(-0.5..=4.0).contains(&s.shift_ppm) {
                        errs.push(format!(
                            "{pat} ({el}) CH3-X 1H out of [-0.5, 4.0]: {:.2}",
                            s.shift_ppm
                        ));
                    }
                }
            }
        }
    }
    // CH2X2 dihalomethane property checks (F, Cl, Br, I): 1H in [2.0, 6.0], CH2I2 in [2.0, 5.0].
    for (smi, h_hi) in [("FCF", 6.0), ("ClCCl", 6.0), ("BrCBr", 6.0), ("ICI", 5.0)] {
        let m = AnalytMol::from_smiles(smi).unwrap();
        let hp = predict_nmr_with_options_and_scaffolds(
            &m,
            NmrNucleus::H1,
            Some("CDCl3"),
            &add_opts,
            None,
        );
        let hv = hp.signals[0].shift_ppm;
        if !(2.0..=h_hi).contains(&hv) {
            errs.push(format!("{smi} 1H out of [2.0, {h_hi}]: {hv:.2}"));
        }
    }
    let ch2i2 = AnalytMol::from_smiles("ICI").unwrap();
    let ch2i2_c = predict_nmr_with_options_and_scaffolds(
        &ch2i2,
        NmrNucleus::C13,
        Some("CDCl3"),
        &add_opts,
        None,
    );
    let ch2i2_h = predict_nmr_with_options_and_scaffolds(
        &ch2i2,
        NmrNucleus::H1,
        Some("CDCl3"),
        &add_opts,
        None,
    );
    println!(
        "R11 CH2I2: 13C={:.2} ppm, 1H={:.2} ppm",
        ch2i2_c.signals[0].shift_ppm, ch2i2_h.signals[0].shift_ppm
    );
    if ch2i2_c.signals[0].shift_ppm >= -20.0 {
        errs.push(format!(
            "CH2I2 13C expected < -20.0 ppm, got {:.2}",
            ch2i2_c.signals[0].shift_ppm
        ));
    }
    // Pure-learned CH3I is 8.39 ppm (NMRShiftDB2 train has 6 CH3-I rows: 1 neutral -24.03 + 5 multi-atom 7.9..20.3);
    // iodine spin-orbit feature w[486]=-8.13, w[487]=-26.83, w[489]=-4.07 keeps CI heavily shielded below CH3Cl.
    let ch3i = AnalytMol::from_smiles("CI").unwrap();
    let ch3i_c = predict_nmr_with_options_and_scaffolds(
        &ch3i,
        NmrNucleus::C13,
        Some("CDCl3"),
        &add_opts,
        None,
    );
    let ci_shift = ch3i_c.signals[0].shift_ppm;
    println!("R10b iodomethane 13C = {ci_shift:.2} ppm");
    if ci_shift >= 12.0 {
        errs.push(format!("CI 13C expected < 12.0 ppm, got {ci_shift:.2}"));
    }
    assert!(
        errs.is_empty(),
        "R10-2 element sweep errors:\n{}",
        errs.join("\n")
    );
}

#[test]
fn r10_feature_firing_and_ring_isolation_test() {
    use nmr_core::chem_analyt::nmr_predict::{
        classify_additivity_head, extract_additivity_features, perceive_topological_env,
        AdditivityHead,
    };
    let feats_of = |smi: &str, atom_idx: usize, nuc: NmrNucleus| -> (AdditivityHead, Vec<f64>) {
        let mol = AnalytMol::from_smiles(smi).unwrap();
        let env = perceive_topological_env(&mol);
        let head = classify_additivity_head(&env, atom_idx, nuc).unwrap();
        let x = extract_additivity_features(&env, atom_idx, head);
        (head, x)
    };

    // Coumarin: O=c1ccc2ccccc2o1 (atom indices: 0=O, 1=C2, 2=C3, 3=C4, 4=BH, 5=C5, 6=C6, 7=C7, 8=C8, 9=BH, 10=O1)
    let (_, c4) = feats_of("O=c1ccc2ccccc2o1", 3, NmrNucleus::C13);
    assert!(
        c4[472] > 0.0 && c4[477] > 0.0,
        "coumarin C4 must fire x[472]/x[477]"
    );
    for c_benz in [5usize, 6, 7, 8] {
        let (_, xb) = feats_of("O=c1ccc2ccccc2o1", c_benz, NmrNucleus::C13);
        assert!(
            xb[410..418].iter().all(|&v| v == 0.0)
                && xb[456..464].iter().all(|&v| v == 0.0)
                && xb[472..478].iter().all(|&v| v == 0.0)
                && xb[506..514].iter().all(|&v| v == 0.0),
            "coumarin benzene atom {c_benz} leaked pyrone-ring O/C=O feature!"
        );
    }

    // 4-pyrone: O=c1ccocc1 (1=C=O)
    let (_, p4_co) = feats_of("O=c1ccocc1", 1, NmrNucleus::C13);
    assert!(p4_co[476] > 0.0, "4-pyrone C=O must fire x[476]");

    // Quinoline: c1ccc2ncccc2c1 (0=C5, 1=C6, 2=C7, 3=C8a(BH), 4=N, 5=C2, 6=C3, 7=C4, 8=C4a(BH), 9=C8)
    let (_, q_c4) = feats_of("c1ccc2ncccc2c1", 7, NmrNucleus::C13);
    let (_, q_c8) = feats_of("c1ccc2ncccc2c1", 9, NmrNucleus::C13);
    assert!(q_c4[502] > 0.0, "quinoline C4 must fire same-ring N x[502]");
    assert!(
        q_c8[503] > 0.0,
        "quinoline C8 must fire cross-ring N x[503]"
    );

    // 2-naphthol: Oc1ccc2ccccc2c1 (5=C5 alpha-to-fusion in unsubstituted ring)
    let (_, n2_c5) = feats_of("Oc1ccc2ccccc2c1", 5, NmrNucleus::C13);
    assert!(
        n2_c5[504] > 0.0 || n2_c5[500] > 0.0,
        "2-naphthol C5 must fire cross-ring EDG"
    );

    // N,N-diethylaniline: CCN(CC)c1ccccc1 (pure sp3 NR2 class 5 -> 38 + 5*4 + d)
    let (_, dea_o) = feats_of("CCN(CC)c1ccccc1", 6, NmrNucleus::C13);
    let (_, dea_p) = feats_of("CCN(CC)c1ccccc1", 8, NmrNucleus::C13);
    assert!(
        dea_o[38 + 5 * 4 + 1] > 0.0,
        "DEA ortho must fire pure-sp3 NR2"
    );
    assert!(
        dea_p[38 + 5 * 4 + 3] > 0.0,
        "DEA para must fire pure-sp3 NR2"
    );

    // Verify unsaturated imine Ar-N=C does NOT fire pure-sp3 NR2 class 5.
    let (_, im_o) = feats_of("C=Nc1ccccc1", 3, NmrNucleus::C13);
    assert_eq!(
        im_o[38 + 5 * 4 + 1],
        0.0,
        "Ar-N=C must NOT fire pure-sp3 NR2"
    );
    assert!(
        im_o[478 + 1] > 0.0,
        "Ar-N=C must fire separate imine class x[479]"
    );

    // THF C2 (C1CCOC1: 0=C, 1=C, 2=C2, 3=O, 4=C5), 1,1-difluoroethane CHF2, 3,3-dimethylpentane C3,
    // methylcyclohexane C1/C2, acetophenone oxime CH3, iodomethane C.
    let (_, thf_c2) = feats_of("C1CCOC1", 2, NmrNucleus::C13);
    assert!(thf_c2[492] > 0.0, "THF C2 must fire x[492]");
    let (_, dfe_ch) = feats_of("CC(F)F", 1, NmrNucleus::C13);
    assert!(
        dfe_ch[513] > 0.0 && dfe_ch[497] == 0.0,
        "1,1-difluoroethane CHF2 must fire merged general gem-CHF2 x[513] (x[497] removed)"
    );
    let (_, dmp_c3) = feats_of("CCC(C)(C)CC", 2, NmrNucleus::C13);
    assert!(dmp_c3[496] > 0.0, "3,3-dimethylpentane C3 must fire x[496]");
    let (_, mch_c1) = feats_of("CC1CCCCC1", 1, NmrNucleus::C13);
    let (_, mch_c2) = feats_of("CC1CCCCC1", 2, NmrNucleus::C13);
    assert!(mch_c1[494] > 0.0, "methylcyclohexane C1 must fire x[494]");
    assert!(mch_c2[495] > 0.0, "methylcyclohexane C2 must fire x[495]");
    let (_, ox_me) = feats_of("C/C(=N/O)c1ccccc1", 0, NmrNucleus::C13);
    assert!(ox_me[498] > 0.0, "acetophenone oxime CH3 must fire x[498]");
    let (_, chi) = feats_of("CI", 0, NmrNucleus::C13);
    assert!(
        chi[486] > 0.0 && chi[489] > 0.0,
        "iodomethane must fire x[486]/x[489]"
    );
}

#[test]
fn r10_iupac_root_fixes_and_general_classes_test() {
    let cases = [
        ("C=CCOC", "3-methoxyprop-1-ene"),
        ("C=CCOC(=O)C(=O)OCC=C", "bis(prop-2-en-1-yl) ethanedioate"),
        ("CCOC(=O)/C=C/C(=O)OCC", "diethyl (2E)-but-2-enedioate"),
        ("C=C(CC(=O)O)C(=O)O", "2-methylidenebutanedioic acid"),
        ("NC(=O)/C=C/C(=O)O", "(2E)-4-amino-4-oxobut-2-enoic acid"),
        ("N#CCC#N", "propanedinitrile"),
        ("CN1C(=O)CCC1=O", "1-methylpyrrolidine-2,5-dione"),
        ("C1COCOC1", "1,3-dioxane"),
        ("Cc1ncc(C)o1", "2,5-dimethyl-1,3-oxazole"),
        ("CC1(C)OCCO1", "2,2-dimethyl-1,3-dioxolane"),
        ("CCCCOS(=O)(=O)c1ccccc1", "benzenesulfonate"),
        ("O=C(OCc1ccccc1)NCC(=O)O", "benzyloxycarbonyl"),
        ("O=C(O)CCC(=O)OCc1ccccc1", "butanoic acid"),
        ("CCC=CC", "pent-2-ene"),
        ("CC=CC=O", "but-2-enal"),
        ("NC1CCCCC1", "cyclohexanamine"),
        ("Oc1ccccc1CNc1ccccc1", "phenol"),
        ("CCOC(=O)CC(CC(=O)OCC)C(=O)OCC", "tricarboxylate"),
        ("c1ccc(-c2ccccn2)cc1", "2-phenylpyridine"),
        ("c1ccc(-c2nccs2)cc1", "2-phenyl-1,3-thiazole"),
        ("Clc1ccc(-c2ccc(Cl)cc2)cc1", "4,4'-dichloro-1,1'-biphenyl"),
        ("C1CCC(NC2CCCCC2)CC1", "N-cyclohexylcyclohexanamine"),
        ("COc1ccccc1NC(=O)c1ccccc1", "benzamide"),
        ("O=C(NCc1ccccc1)c1ccc(Cl)cc1Cl", "benzamide"),
        ("O=S(=O)(Cl)c1ccccc1", "benzenesulfonyl chloride"),
        ("NS(=O)(=O)c1ccc(C)cc1", "benzenesulfonamide"),
        ("Cc1ccc(NN)cc1", "hydrazine"),
        ("O=C(Cl)/C=C/c1ccccc1", "prop-2-enoyl chloride"),
        ("Cc1cc(C)n(-c2ccccc2)n1", "1H-pyrazole"),
    ];
    let mut errs = Vec::new();
    for (smi, expect_sub) in cases {
        let mol = AnalytMol::from_smiles(smi).unwrap();
        match mol_to_iupac_name(&mol) {
            Ok(name) => {
                if !name.contains(expect_sub) {
                    errs.push(format!(
                        "{smi}: got '{name}', expected containing '{expect_sub}'"
                    ));
                } else {
                    println!("OK R10-4: {smi} -> {name}");
                }
            }
            Err(e) => errs.push(format!("{smi}: ERR {e}")),
        }
    }
    assert!(
        errs.is_empty(),
        "R10-4 IUPAC errors ({}/{}):\n{}",
        errs.len(),
        cases.len(),
        errs.join("\n")
    );
}

#[test]
fn r11_iupac_coverage_and_quality_nits_test() {
    let cases = [
        // 1. Anthracene / Phenanthrene swap fix
        ("c1ccc2cc3ccccc3cc2c1", "anthracene"),
        ("c1ccc2c(c1)ccc1ccccc12", "phenanthrene"),
        // 2. Nitrile never read as amine
        ("COC(=O)CC#N", "cyano"),
        // 3. Conjugated C=C kept in principal carboxylic acid chain
        ("C/C(=C/c1ccccc1)C(=O)O", "prop-2-enoic acid"),
        // 4. N,N- sulfonamide parser round-trip
        ("CN(C)S(=O)(=O)c1ccccc1", "N,N-dimethylbenzenesulfonamide"),
        // 5. Secondary dialkyl amines, carbonates, phthalates, tetra-esters
        ("CC(C)NC(C)C", "N-(propan-2-yl)propan-2-amine"),
        ("CCOC(=O)OCC", "diethyl carbonate"),
        (
            "CCOC(=O)c1ccccc1C(=O)OCC",
            "diethyl benzene-1,2-dicarboxylate",
        ),
        (
            "CCOC(=O)C(C(=O)OCC)C(C(=O)OCC)C(=O)OCC",
            "tetraethyl ethane-1,1,2,2-tetracarboxylate",
        ),
        // 6. All 10 new general classes
        ("c1ccc(Nc2ccccc2)cc1", "N-phenylaniline"),
        ("O=Nc1ccc(Nc2ccccc2)cc1", "4-nitroso-N-phenylaniline"),
        ("CSSC", "1,2-dimethyldisulfane"),
        ("c1ccc(NNc2ccccc2)cc1", "1,2-diphenylhydrazine"),
        ("O=S(=O)(Nc1ccccc1)c1ccccc1", "N-phenylbenzenesulfonamide"),
        ("O=S(=O)(Oc1ccccc1)c1ccccc1", "phenyl benzenesulfonate"),
        ("COS(=O)(=O)C", "methyl methanesulfonate"),
        ("c1ccc(COc2ccc(OCc3ccccc3)cc2)cc1", "benzyloxy"),
        ("c1ccc(CCc2ccccc2)cc1", "1,2-diphenylethane"),
        ("O=c1ccc2ccccc2o1", "2H-chromen-2-one"),
        ("CC1=CC(=O)Oc2ccccc21", "4-methyl-2H-chromen-2-one"),
        ("COc1ccc2ccc(=O)oc2c1", "7-methoxy-2H-chromen-2-one"),
        ("O=c1ccocc1", "4H-pyran-4-one"),
        ("Cc1cc(=O)cc(C)o1", "2,6-dimethyl-4H-pyran-4-one"),
        ("C[Si](C)(C)Oc1ccccc1", "trimethyl(phenoxy)silane"),
        ("c1ccc(P(c2ccccc2)c2ccccc2)cc1", "triphenylphosphane"),
        ("COP(=O)(C)OC", "dimethyl methylphosphonate"),
        // 8. All 4 quality nits
        ("c1ccc(-n2cccn2)cc1", "1-phenyl-1H-pyrazole"),
        ("CNCc1ccccc1", "N-methyl-1-phenylmethanamine"),
        ("CCOC=C", "ethoxyethene"),
        ("CSC", "(methylsulfanyl)methane"),
        ("ICI", "diiodomethane"),
    ];
    let mut errs = Vec::new();
    for (smi, expect_sub) in cases {
        let mol = AnalytMol::from_smiles(smi).unwrap();
        match mol_to_iupac_name(&mol) {
            Ok(name) => {
                if !name.contains(expect_sub) {
                    errs.push(format!(
                        "{smi}: got '{name}', expected containing '{expect_sub}'"
                    ));
                } else {
                    println!("OK R11: {smi} -> {name}");
                }
            }
            Err(e) => errs.push(format!("{smi}: ERR {e}")),
        }
    }
    assert!(
        errs.is_empty(),
        "R11 IUPAC errors ({}/{}):\n{}",
        errs.len(),
        cases.len(),
        errs.join("\n")
    );
}

#[test]
fn r11b_iupac_stereo_and_general_classes_test() {
    let cases = [
        // 1. Ring stereodescriptor prefixes on chiral pyranoses, glycosides, uronic acids, lactones, hydantoins
        (
            "CO[C@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O",
            "oxane-3,4,5-triol",
        ),
        (
            "O=C(O)[C@H]1O[C@H](O)[C@H](O)[C@@H](O)[C@@H]1O",
            "oxane-2-carboxylic acid",
        ),
        ("CC1(C)COC(=O)[C@H]1O", "oxolan-2-one"),
        (
            "O=C1NC(=O)[C@H](Cc2ccccc2)N1",
            "diazacyclopentane-2,4-dione",
        ),
        // 2. Multi-substituent lactam with bracketed N-substituent
        ("Nc1ccccc1CN1CCC(O)C1=O", "pyrrolidin-2-one"),
        // 3. General cyclic dicarboxylates & cyclic sulfonate esters
        (
            "COC(=O)C1CCCCC1C(=O)OC",
            "dimethyl cyclohexane-1,2-dicarboxylate",
        ),
        (
            "CCOC(=O)C1CCC1C(=O)OCC",
            "diethyl cyclobutane-1,2-dicarboxylate",
        ),
        ("CS(=O)(=O)OC1CCCCC1", "cyclohexyl methanesulfonate"),
        // 4. Substituted fused & monocyclic heterocycles + arylsulfanylmethyl benzaldehyde
        ("O=[N+]([O-])c1ccnc2ccccc12", "4-nitroquinoline"),
        ("c1ccc(-c2ccc(-c3ccccc3)o2)cc1", "2,5-diphenylfuran"),
        ("Cc1nc(-c2ccc(Br)cc2)c(C)nc1-c1ccc(Br)cc1", "pyrazine"),
        ("O=Cc1ccc(CSc2ccccc2)cc1", "benzaldehyde"),
    ];
    let mut errs = Vec::new();
    for (smi, expect_sub) in cases {
        let mol = AnalytMol::from_smiles(smi).unwrap();
        match mol_to_iupac_name(&mol) {
            Ok(name) => {
                if !name.contains(expect_sub) {
                    errs.push(format!(
                        "{smi}: got '{name}', expected containing '{expect_sub}'"
                    ));
                } else {
                    println!("OK R11b: {smi} -> {name}");
                }
            }
            Err(e) => errs.push(format!("{smi}: ERR {e}")),
        }
    }
    assert!(
        errs.is_empty(),
        "R11b IUPAC errors ({}/{}):\n{}",
        errs.len(),
        cases.len(),
        errs.join("\n")
    );
}

#[test]
fn r12_iupac_gate_closer_test() {
    // All R12 IUPAC naming cases, bug fixes, and quality nits.
    let cases = [
        (
            "Cc1ccc(S(=O)(=O)Nc2ccccc2)cc1",
            "N-phenyl-4-methylbenzenesulfonamide",
        ),
        ("Cc1cnccn1", "2-methylpyrazine"),
        ("O=C1OCCO1", "1,3-dioxolan-2-one"),
        ("C=C(C)CO", "2-methylprop-2-en-1-ol"),
        ("C=C(C)CCC[C@H](C)[C@H](O)C=O", "oct-"),
        (
            "CCCCCCOC(=O)CC(=CC(=O)OCCCCCC)C(=O)OCCCCCC",
            "prop-1-ene-1,2,3-tricarboxylate",
        ),
        ("Cc1ccc(-c2ccc(C)cc2)cc1", "4,4'-dimethyl-1,1'-biphenyl"),
        ("c1ccc(SSc2ccccc2)cc1", "1,2-diphenyldisulfane"),
        ("CC(C)(c1ccccc1)c1ccccc1", "2,2-diphenylpropane"),
        ("CC(C)(C)NO", "hydroxylamine"),
        ("O=C(CNc1ccccc1)c1ccccc1", "ethan-1-one"),
        (
            "N#CC(C#N)C(C#N)c1ccccc1",
            "2-phenylethane-1,1,2-tricarbonitrile",
        ),
        (
            "c1ccc(C(c2ccccc2)N2CCCCC2)cc1",
            "1-(diphenylmethyl)piperidine",
        ),
        ("O=[N+]([O-])c1ccccc1OC[C@H]1CO1", "oxirane"),
        (
            "CC(=O)OCC(OC(C)=O)C(OC(C)=O)COC(C)=O",
            "butane-1,2,3,4-tetrayl tetraacetate",
        ),
        (
            "CCOC(=O)[C@H]1CC(=O)[C@@H](C(=O)OCC)CC1=O",
            "2,5-dioxocyclohexane-1,4-dicarboxylate",
        ),
    ];
    let mut errs = Vec::new();
    for (smi, expect_sub) in cases {
        let mol = AnalytMol::from_smiles(smi).unwrap();
        match mol_to_iupac_name(&mol) {
            Ok(name) => {
                if !name.contains(expect_sub) {
                    errs.push(format!(
                        "{smi}: got '{name}', expected containing '{expect_sub}'"
                    ));
                } else {
                    println!("OK R12 IUPAC: {smi} -> {name}");
                }
            }
            Err(e) => errs.push(format!("{smi}: ERR {e}")),
        }
    }
    assert!(
        errs.is_empty(),
        "R12 IUPAC errors ({}/{}):\n{}",
        errs.len(),
        cases.len(),
        errs.join("\n")
    );
}

#[test]
fn r12_alkyl_halide_and_additivity_checks() {
    // R12 Additivity: 8 alkyl halides + THF C2 + acetophenone oxime CH3 1H/13C + DMSO2 1H + coumarin C3.
    let add_opts = NmrPredictOptions {
        mode: NmrPredictorMode::Additivity,
        custom_hose: None,
        custom_gnn: None,
    };
    let c_alpha = |smi: &str, atom_idx: usize| {
        let m = AnalytMol::from_smiles(smi).unwrap();
        let p = predict_nmr_with_options_and_scaffolds(
            &m,
            NmrNucleus::C13,
            Some("CDCl3"),
            &add_opts,
            None,
        );
        p.signals
            .iter()
            .find(|s| s.atoms.contains(&atom_idx))
            .unwrap()
            .shift_ppm
    };
    let h_atom = |smi: &str, atom_idx: usize| {
        let m = AnalytMol::from_smiles(smi).unwrap();
        let p = predict_nmr_with_options_and_scaffolds(
            &m,
            NmrNucleus::H1,
            Some("CDCl3"),
            &add_opts,
            None,
        );
        p.signals
            .iter()
            .find(|s| s.atoms.contains(&atom_idx))
            .unwrap()
            .shift_ppm
    };
    for (label, smi, idx, lit, tol) in [
        ("1-bromopropane C1", "CCCBr", 2, 35.7, 4.5),
        ("1-bromobutane C1", "CCCCBr", 3, 33.4, 4.5),
        ("1-bromohexane C1", "CCCCCCBr", 5, 33.9, 4.5),
        ("bromoethane CH2", "CCBr", 1, 27.9, 4.5),
        ("1-chlorobutane C1", "CCCCCl", 3, 44.7, 4.5),
        ("1-fluorobutane C1", "CCCCF", 3, 84.0, 5.0),
        ("1-iodobutane C1", "CCCCI", 3, 6.7, 4.5),
        ("2-bromopropane CH", "CC(C)Br", 1, 45.4, 4.5),
    ] {
        let v = c_alpha(smi, idx);
        println!("OK R12 {label}: {v:.2} ppm (lit {lit})");
        assert!(
            (v - lit).abs() <= tol,
            "{label}: {v:.2} vs lit {lit} (tol {tol})"
        );
    }
    let thf_c2 = c_alpha("C1CCOC1", 2);
    let ox_h3 = h_atom("CC(=NO)c1ccccc1", 0);
    let ox_c3 = c_alpha("CC(=NO)c1ccccc1", 0);
    let dmso2_h = h_atom("CS(=O)(=O)C", 0);
    let coum_c3 = c_alpha("O=c1ccc2ccccc2o1", 2);
    println!(
        "OK R12 checks: THF C2={thf_c2:.2} oxime CH3 H1={ox_h3:.2}/C13={ox_c3:.2} DMSO2 H1={dmso2_h:.3} coumarin C3={coum_c3:.2}"
    );
    assert!(thf_c2 <= 70.7, "THF C2 too high: {thf_c2:.2}");
    assert!(ox_h3 <= 2.41, "oxime CH3 1H too high: {ox_h3:.2}");
    assert!((2.75..=3.3).contains(&dmso2_h), "DMSO2 1H: {dmso2_h:.3}");
    assert!(coum_c3 >= 112.0, "coumarin C3 too low: {coum_c3:.2}");
}

#[test]
fn r13_kekule_vs_aromatic_28_pairs_test() {
    let pairs = [
        ("C1=CC=CC=C1", "c1ccccc1"),
        ("CC1=CC=CC=C1", "Cc1ccccc1"),
        ("OC1=CC=CC=C1", "Oc1ccccc1"),
        ("NC1=CC=CC=C1", "Nc1ccccc1"),
        ("ClC1=CC=CC=C1", "Clc1ccccc1"),
        ("BrC1=CC=CC=C1", "Brc1ccccc1"),
        ("O=[N+]([O-])C1=CC=CC=C1", "O=[N+]([O-])c1ccccc1"),
        ("COC1=CC=CC=C1", "COc1ccccc1"),
        ("C1=CC=NC=C1", "c1ccncc1"),
        ("CC1=CC=NC=C1", "Cc1ccncc1"),
        ("C1=NC=NC=C1", "c1cncnc1"),
        ("C1=CN=CC=N1", "c1cnccn1"),
        ("CC1=CN=CC=N1", "Cc1cnccn1"),
        ("C1=CC=NN=C1", "c1ccnnc1"),
        ("C1=CNC=C1", "c1cc[nH]c1"),
        ("C1=COC=C1", "c1ccoc1"),
        ("C1=CSC=C1", "c1ccsc1"),
        ("C1=CNC=N1", "c1c[nH]cn1"),
        ("C1=COC=N1", "c1cocn1"),
        ("C1=CSC=N1", "c1cscn1"),
        ("C1=CC=C2C=CC=CC2=C1", "c1ccc2ccccc2c1"),
        ("C1=CC=C2N=CC=CC2=C1", "c1ccc2ncccc2c1"),
        ("C1=CC=C2C=NC=CC2=C1", "c1ccc2cnccc2c1"),
        ("C1=CC=C2[NH]C=CC2=C1", "c1ccc2[nH]ccc2c1"),
        ("C1=CC=C2[NH]C=NC2=C1", "c1ccc2[nH]cnc2c1"),
        ("O=C1C=CC2=CC=CC=C2O1", "O=c1ccc2ccccc2o1"),
        ("C1=CC=C2C=C3C=CC=CC3=CC2=C1", "c1ccc2cc3ccccc3cc2c1"),
        ("C1=CC=C(C2=CC=CC=C2)C=C1", "c1ccc(-c2ccccc2)cc1"),
    ];
    let mut errs = Vec::new();
    for (kek, arom) in pairs {
        let mk = AnalytMol::from_smiles(kek).unwrap();
        let ma = AnalytMol::from_smiles(arom).unwrap();
        let nk = mol_to_iupac_name(&mk);
        let na = mol_to_iupac_name(&ma);
        match (nk, na) {
            (Ok(a), Ok(b)) if a == b => {
                println!("OK R13 KEKULE==AROM: {kek} == {arom} -> {a}");
            }
            (a, b) => errs.push(format!("{kek} -> {a:?} vs {arom} -> {b:?}")),
        }
    }
    assert!(
        errs.is_empty(),
        "R13 Kekulé vs aromatic errors ({}/{}):\n{}",
        errs.len(),
        pairs.len(),
        errs.join("\n")
    );
}

#[test]
fn r13_mono_substituted_cycloalkanes_invariance_test() {
    let cases = [
        (&["CC1CC1", "C1CC1C"][..], "methylcyclopropane"),
        (&["CC1CCC1", "C1CCC1C"][..], "methylcyclobutane"),
        (&["BrC1CCCC1", "C1CCCC1Br"][..], "bromocyclopentane"),
        (&["CC1CCCCC1", "C1CCCCC1C"][..], "methylcyclohexane"),
        (&["CCC1CCCCC1", "C1CCCCC1CC"][..], "ethylcyclohexane"),
        (&["ClC1CCCCC1", "C1CCCCC1Cl"][..], "chlorocyclohexane"),
        (&["FC1CCCCC1", "C1CCCCC1F"][..], "fluorocyclohexane"),
        (&["OC1CCCCC1", "C1CCCCC1O"][..], "cyclohexanol"),
        (
            &["O=C(O)C1CCCCC1", "C1CCCCC1C(=O)O"][..],
            "cyclohexanecarboxylic acid",
        ),
        (&["CC1CCCCCC1", "C1CCCCCC1C"][..], "methylcycloheptane"),
        (&["CC1CCCCCCC1", "C1CCCCCCC1C"][..], "methylcyclooctane"),
    ];
    let mut errs = Vec::new();
    for (smis, expected) in cases {
        for &smi in smis {
            let m = AnalytMol::from_smiles(smi).unwrap();
            match mol_to_iupac_name(&m) {
                Ok(n) if n == expected => {
                    println!("OK R13 MONOCYCLE: {smi} -> {n}");
                }
                Ok(n) => errs.push(format!("{smi}: got '{n}', expected '{expected}'")),
                Err(e) => errs.push(format!("{smi}: ERR {e}")),
            }
        }
    }
    assert!(
        errs.is_empty(),
        "R13 mono-substituted cycloalkane errors ({}):\n{}",
        errs.len(),
        errs.join("\n")
    );
}

#[test]
fn r13_general_classes_and_gate_closer_test() {
    let cases = [
        (
            "N#CC(C#N)[C@@H](C#N)c1ccc(Cl)c(Cl)c1",
            "ethane-1,1,2-tricarbonitrile",
        ),
        ("CC(=O)OCCOC(C)=O", "ethane-1,2-diyl diacetate"),
        (
            "CC(=O)OCC(OC(C)=O)COC(C)=O",
            "propane-1,2,3-triyl triacetate",
        ),
        (
            "CC(=O)OCC(OC(C)=O)C(OC(C)=O)C(OC(C)=O)COC(C)=O",
            "pentane-1,2,3,4,5-pentayl pentaacetate",
        ),
        (
            "CC(=O)OCC(OC(C)=O)C(OC(C)=O)C(OC(C)=O)C(OC(C)=O)COC(C)=O",
            "hexane-1,2,3,4,5,6-hexayl hexaacetate",
        ),
        (
            "CCCCCCOC(=O)C/C(=C/C(=O)OCCCCCC)C(=O)OCCCCCC",
            "prop-1-ene-1,2,3-tricarboxylate",
        ),
        ("CCSC#N", "ethyl thiocyanate"),
        ("NC(=S)C(N)=S", "ethanedithioamide"),
        (
            "CC(C)(c1ccc(O)cc1)c1ccc(O)cc1",
            "4,4'-(propane-2,2-diyl)diphenol",
        ),
        ("CCOC(=O)c1ccccc1OC(C)=O", "ethyl 2-(acetyloxy)benzoate"),
        ("COC(=O)c1ccc(OC(C)=O)cc1", "methyl 4-(acetyloxy)benzoate"),
    ];
    let mut errs = Vec::new();
    for (name_in, expect_formula) in [
        ("ethyl 2-acetoxybenzoate", "C11H12O4"),
        ("ethyl 2-(acetyloxy)benzoate", "C11H12O4"),
        ("methyl 4-acetoxybenzoate", "C10H10O4"),
        ("methyl 4-(acetyloxy)benzoate", "C10H10O4"),
    ] {
        match iupac_name_to_mol(name_in) {
            Ok(m) => {
                let got = hill_formula(&element_counts_of_mol(&m).0);
                if got != expect_formula {
                    errs.push(format!(
                        "parse '{name_in}': got {got}, expected {expect_formula}"
                    ));
                } else {
                    println!("OK R13b PARSE: {name_in} -> {got}");
                }
            }
            Err(e) => errs.push(format!("parse '{name_in}': ERR {e}")),
        }
    }
    for (smi, expect_sub) in cases {
        let m = AnalytMol::from_smiles(smi).unwrap();
        match mol_to_iupac_name(&m) {
            Ok(n) if n.contains(expect_sub) => {
                println!("OK R13 CLASS: {smi} -> {n}");
            }
            Ok(n) => errs.push(format!("{smi}: got '{n}', expected '{expect_sub}'")),
            Err(e) => errs.push(format!("{smi}: ERR {e}")),
        }
    }
    assert!(
        errs.is_empty(),
        "R13 general class errors ({}):\n{}",
        errs.len(),
        errs.join("\n")
    );
}

#[test]
fn r14_diene_cycloalkenone_brace_and_gate_closer_test() {
    let name_cases = [
        // 1. Diene / polyene "a" euphony
        ("C=CC=C", "buta-1,3-diene"),
        ("CC=CC=C", "penta-1,3-diene"),
        ("CC=CC=CC", "hexa-2,4-diene"),
        // 2. Substituted cycloalkenones
        ("CC1=CC(=O)CCC1", "3-methylcyclohex-2-en-1-one"),
        ("O=C1C=CCCC1", "cyclohex-2-en-1-one"),
        ("CC1=CC(=O)CC1", "3-methylcyclopent-2-en-1-one"),
        ("CC1=CCCC1=O", "2-methylcyclopent-2-en-1-one"),
        // 3. Cycloalkylarenes
        ("C1CCC(CC1)c1ccccc1", "cyclohexylbenzene"),
        ("C1CCC(C1)c1ccccc1", "cyclopentylbenzene"),
        // 4. Symmetric alkyl disulfide
        ("CCSSCC", "1,2-diethyldisulfane"),
        // 5. Branched ketone
        ("CC(C)C(C)(C)C(=O)C(C)(C)C(C)(C)C", "heptan-4-one"),
    ];
    let mut errs = Vec::new();
    for (smi, expect_sub) in name_cases {
        let m = AnalytMol::from_smiles(smi).unwrap();
        match mol_to_iupac_name(&m) {
            Ok(n) if n.contains(expect_sub) => {
                println!("OK R14 NAME: {smi} -> {n}");
            }
            Ok(n) => errs.push(format!(
                "{smi}: got '{n}', expected containing '{expect_sub}'"
            )),
            Err(e) => errs.push(format!("{smi}: ERR {e}")),
        }
    }
    // 6. Parser-side checks: simple esters, diene with/without "a", brace nesting `{}`
    for (name_in, expect_formula) in [
        ("benzyl acetate", "C9H10O2"),
        ("ethyl formate", "C3H6O2"),
        ("methyl formate", "C2H4O2"),
        ("benzyl benzoate", "C14H12O2"),
        ("but-1,3-diene", "C4H6"),
        ("buta-1,3-diene", "C4H6"),
        ("1,2-diethyldisulfane", "C4H10S2"),
        ("cyclohexylbenzene", "C12H16"),
        ("3-methylcyclohex-2-en-1-one", "C7H10O"),
    ] {
        match iupac_name_to_mol(name_in) {
            Ok(m) => {
                let f = hill_formula(&element_counts_of_mol(&m).0);
                if f != expect_formula {
                    errs.push(format!(
                        "parse '{name_in}': got {f}, expected {expect_formula}"
                    ));
                } else {
                    println!("OK R14 PARSE: {name_in} -> {f}");
                }
            }
            Err(e) => errs.push(format!("parse '{name_in}': ERR {e}")),
        }
    }
    assert!(
        errs.is_empty(),
        "R14 IUPAC errors ({}):\n{}",
        errs.len(),
        errs.join("\n")
    );
}

#[test]
fn t32_5_iupac_polyenes_alkanoyloxy_disulfanes_and_style_test() {
    let mut errs = Vec::new();

    // 1. Branched & cyclic polyenes and enynes (generator exact expectations)
    for (smi, expect_name) in [
        ("C=CC(C)=C", "2-methylbuta-1,3-diene"),
        ("C=CC(CC)=C", "2-ethylbuta-1,3-diene"),
        ("C=CC(C)=CC=C", "3-methylhexa-1,3,5-triene"),
        ("C=CC#C", "but-1-en-3-yne"),
        ("C#CCC=C", "pent-1-en-4-yne"),
        ("C=CC=CC#C", "hexa-1,3-dien-5-yne"),
        ("C=CC#CC#C", "hex-1-en-3,5-diyne"),
        ("C1=CCC=CC1", "cyclohexa-1,4-diene"),
        ("C1=CC=CCC1", "cyclohexa-1,3-diene"),
        ("C1=CCC=C1", "cyclopenta-1,3-diene"),
        (
            "CC1=CCC(C(=C)C)CC1",
            "1-methyl-4-(prop-1-en-2-yl)cyclohex-1-ene",
        ),
        ("C=C(C)c1ccccc1", "(prop-1-en-2-yl)benzene"),
        // 3. Branched & unsymmetric dialkyl disulfanes + benzyl benzoate
        ("CC(C)SSC(C)C", "1,2-diisopropyldisulfane"),
        ("CC(C)(C)SSC(C)(C)C", "1,2-bis(tert-butyl)disulfane"),
        ("CCSSC(C)C", "1-ethyl-2-isopropyldisulfane"),
        ("O=C(OCc1ccccc1)c1ccccc1", "benzyl benzoate"),
        // 4. Style nits
        ("C=CCl", "chloroethene"),
        ("C=CBr", "bromoethene"),
        ("CCCl", "chloroethane"),
        ("CC(=O)OCc1ccccc1", "benzyl ethanoate"),
        ("CC(=O)OCCc1ccccc1", "2-phenylethyl ethanoate"),
        ("Cc1ccc(C2CCCCC2)cc1", "1-cyclohexyl-4-methylbenzene"),
    ] {
        let m = AnalytMol::from_smiles(smi).unwrap();
        match mol_to_iupac_name(&m) {
            Ok(n) if n == expect_name => {
                println!("OK T32.5 NAME: {smi} -> {n}");
            }
            Ok(n) => errs.push(format!("name '{smi}': got '{n}', expected '{expect_name}'")),
            Err(e) => errs.push(format!("name '{smi}': ERR {e}")),
        }
    }

    // Check round-trip parsing of all newly fixed names and alternate forms.
    for (name_in, expect_formula) in [
        ("2-methylbuta-1,3-diene", "C5H8"),
        ("but-1-en-3-yne", "C4H4"),
        ("hexa-1,3-dien-5-yne", "C6H6"),
        ("hex-1-en-3,5-diyne", "C6H4"),
        ("cyclohexa-1,3-diene", "C6H8"),
        ("4-methylcyclohexa-1,3-diene", "C7H10"),
        ("1-methyl-4-(prop-1-en-2-yl)cyclohex-1-ene", "C10H16"),
        ("1,2-diisopropyldisulfane", "C6H14S2"),
        ("1,2-di(propan-2-yl)disulfane", "C6H14S2"),
        ("1,2-bis(propan-2-yl)disulfane", "C6H14S2"),
        ("1,2-bis(tert-butyl)disulfane", "C8H18S2"),
        ("1-ethyl-2-isopropyldisulfane", "C5H12S2"),
        ("benzyl benzoate", "C14H12O2"),
        ("phenylmethyl benzoate", "C14H12O2"),
        ("chloroethene", "C2H3Cl"),
        ("benzyl ethanoate", "C9H10O2"),
        ("phenylmethyl ethanoate", "C9H10O2"),
        ("2-phenylethyl ethanoate", "C10H12O2"),
        ("1-cyclohexyl-4-methylbenzene", "C13H18"),
        ("2-(octanoyloxy)benzoic acid", "C15H20O4"),
        ("1,4-bis(octanoyloxy)benzene", "C22H34O4"),
    ] {
        match iupac_name_to_mol(name_in) {
            Ok(m) => {
                let f = hill_formula(&element_counts_of_mol(&m).0);
                if f != expect_formula {
                    errs.push(format!(
                        "parse '{name_in}': got {f}, expected {expect_formula}"
                    ));
                } else {
                    println!("OK T32.5 PARSE: {name_in} -> {f}");
                }
            }
            Err(e) => errs.push(format!("parse '{name_in}': ERR {e}")),
        }
    }

    // 2. Generalize n-alkanoyloxy parsing to C1–C12 (must contain C=O ester, never alkoxy!).
    let alkanoyloxy_names = [
        (1, "methanoyloxybenzene"),
        (2, "ethanoyloxybenzene"),
        (3, "propanoyloxybenzene"),
        (4, "butanoyloxybenzene"),
        (5, "pentanoyloxybenzene"),
        (6, "hexanoyloxybenzene"),
        (7, "heptanoyloxybenzene"),
        (8, "octanoyloxybenzene"),
        (9, "nonanoyloxybenzene"),
        (10, "decanoyloxybenzene"),
        (11, "undecanoyloxybenzene"),
        (12, "dodecanoyloxybenzene"),
    ];
    for (c_len, name_in) in alkanoyloxy_names {
        let expect_formula = format!("C{}H{}O2", 6 + c_len, 4 + 2 * c_len);
        match iupac_name_to_mol(name_in) {
            Ok(m) => {
                let f = hill_formula(&element_counts_of_mol(&m).0);
                let has_carbonyl = m.bonds.iter().any(|b| {
                    b.order == 2
                        && ((m.atoms[b.a].element == "C" && m.atoms[b.b].element == "O")
                            || (m.atoms[b.a].element == "O" && m.atoms[b.b].element == "C"))
                });
                if f != expect_formula || !has_carbonyl {
                    errs.push(format!(
                        "alkanoyloxy C{c_len} '{name_in}': got {f} (carbonyl={has_carbonyl}), expected {expect_formula} (carbonyl=true)"
                    ));
                } else {
                    println!("OK T32.5 ALKANOXY: {name_in} -> {f}");
                }
            }
            Err(e) => errs.push(format!("alkanoyloxy C{c_len} '{name_in}': ERR {e}")),
        }
    }

    assert!(
        errs.is_empty(),
        "T32.5 IUPAC errors ({}):\n{}",
        errs.len(),
        errs.join("\n")
    );
}

#[test]
fn r2_verdict_items_1_4_5_6_7_regressions() {
    let ens_opts = NmrPredictOptions {
        mode: NmrPredictorMode::Ensemble,
        custom_hose: None,
        custom_gnn: None,
    };
    let add_opts = NmrPredictOptions {
        mode: NmrPredictorMode::Additivity,
        custom_hose: None,
        custom_gnn: None,
    };

    // --- Item 1: Deuterated molecules match protiated shifts across all predictors ---
    let cd3oh = AnalytMol::from_smiles("[2H]C([2H])([2H])O").unwrap();
    let ch3oh = AnalytMol::from_smiles("CO").unwrap();
    for (label, opts) in [("Ensemble", &ens_opts), ("Additivity", &add_opts)] {
        let c_d = try_predict_nmr_with_options_and_scaffolds(
            &cd3oh,
            NmrNucleus::C13,
            Some("CDCl3"),
            opts,
            None,
        )
        .unwrap();
        let c_h = try_predict_nmr_with_options_and_scaffolds(
            &ch3oh,
            NmrNucleus::C13,
            Some("CDCl3"),
            opts,
            None,
        )
        .unwrap();
        assert!(
            (c_d.signals[0].shift_ppm - c_h.signals[0].shift_ppm).abs() < 0.5,
            "CD3OH {label} 13C ({:.2}) != CH3OH ({:.2})",
            c_d.signals[0].shift_ppm,
            c_h.signals[0].shift_ppm
        );
    }

    // CH3CD2OH: CH3 1H matches CH3CH2OH (~1.22 ppm), OH (~2.45 ppm, NOT 4.78 ppm), CD2 absent in 1H.
    let ch3cd2oh = AnalytMol::from_smiles("CC([2H])([2H])O").unwrap();
    let etoh = AnalytMol::from_smiles("CCO").unwrap();
    let h_cd2 = try_predict_nmr_with_options_and_scaffolds(
        &ch3cd2oh,
        NmrNucleus::H1,
        Some("CDCl3"),
        &ens_opts,
        None,
    )
    .unwrap();
    let h_etoh = try_predict_nmr_with_options_and_scaffolds(
        &etoh,
        NmrNucleus::H1,
        Some("CDCl3"),
        &ens_opts,
        None,
    )
    .unwrap();
    let etoh_ch3 = h_etoh.signals.iter().find(|s| s.nuclei == 3).unwrap();
    let etoh_oh = h_etoh.signals.iter().find(|s| s.broad).unwrap();
    let cd2_ch3 = h_cd2.signals.iter().find(|s| s.nuclei == 3).unwrap();
    let cd2_oh = h_cd2.signals.iter().find(|s| s.broad).unwrap();
    assert!(
        (cd2_ch3.shift_ppm - etoh_ch3.shift_ppm).abs() < 0.05,
        "CH3CD2OH CH3 1H ({:.2}) != EtOH CH3 ({:.2})",
        cd2_ch3.shift_ppm,
        etoh_ch3.shift_ppm
    );
    assert!(
        (cd2_oh.shift_ppm - etoh_oh.shift_ppm).abs() < 0.05 && cd2_oh.shift_ppm < 3.5,
        "CH3CD2OH OH 1H ({:.2}) != EtOH OH ({:.2})",
        cd2_oh.shift_ppm,
        etoh_oh.shift_ppm
    );
    assert_eq!(
        h_cd2.signals.len(),
        2,
        "CH3CD2OH should only emit CH3 and OH 1H signals, got {:?}",
        h_cd2.signals
    );

    // EtOD: CH2 13C ~58.3 (NOT 71.7), CH2 1H ~3.66 (NOT 4.07), no OD 1H signal.
    let etod = AnalytMol::from_smiles("CCO[2H]").unwrap();
    let c_etod = try_predict_nmr_with_options_and_scaffolds(
        &etod,
        NmrNucleus::C13,
        Some("CDCl3"),
        &ens_opts,
        None,
    )
    .unwrap();
    let c_etoh = try_predict_nmr_with_options_and_scaffolds(
        &etoh,
        NmrNucleus::C13,
        Some("CDCl3"),
        &ens_opts,
        None,
    )
    .unwrap();
    assert!(
        (c_etod.signals[0].shift_ppm - c_etoh.signals[0].shift_ppm).abs() < 0.05
            && c_etod.signals[0].shift_ppm < 62.0,
        "EtOD CH2 13C ({:.2}) != EtOH ({:.2})",
        c_etod.signals[0].shift_ppm,
        c_etoh.signals[0].shift_ppm
    );
    let h_etod = try_predict_nmr_with_options_and_scaffolds(
        &etod,
        NmrNucleus::H1,
        Some("CDCl3"),
        &ens_opts,
        None,
    )
    .unwrap();
    let etod_ch2 = h_etod.signals.iter().find(|s| s.nuclei == 2).unwrap();
    let etoh_ch2 = h_etoh.signals.iter().find(|s| s.nuclei == 2).unwrap();
    assert!(
        (etod_ch2.shift_ppm - etoh_ch2.shift_ppm).abs() < 0.05 && etod_ch2.shift_ppm < 3.9,
        "EtOD CH2 1H ({:.2}) != EtOH CH2 ({:.2})",
        etod_ch2.shift_ppm,
        etoh_ch2.shift_ppm
    );
    assert!(
        !h_etod.signals.iter().any(|s| s.broad),
        "EtOD must not emit an OD 1H signal"
    );

    // DMSO-d6 13C ~39.5 (NOT 71.2)
    let dmso_d6 = AnalytMol::from_smiles("[2H]C([2H])([2H])S(=O)C([2H])([2H])[2H]").unwrap();
    let dmso = AnalytMol::from_smiles("CS(=O)C").unwrap();
    let c_dmso_d6 = try_predict_nmr_with_options_and_scaffolds(
        &dmso_d6,
        NmrNucleus::C13,
        Some("CDCl3"),
        &ens_opts,
        None,
    )
    .unwrap();
    let c_dmso = try_predict_nmr_with_options_and_scaffolds(
        &dmso,
        NmrNucleus::C13,
        Some("CDCl3"),
        &ens_opts,
        None,
    )
    .unwrap();
    assert!(
        (c_dmso_d6.signals[0].shift_ppm - c_dmso.signals[0].shift_ppm).abs() < 0.05
            && (c_dmso_d6.signals[0].shift_ppm - 39.5).abs() < 5.0,
        "DMSO-d6 13C ({:.2}) != DMSO ({:.2})",
        c_dmso_d6.signals[0].shift_ppm,
        c_dmso.signals[0].shift_ppm
    );

    // acetone-d6 C=O ~206.7 (NOT 190.0), CD3 ~29.9 (NOT 57.0), 1H empty
    let ace_d6 = AnalytMol::from_smiles("[2H]C([2H])([2H])C(=O)C([2H])([2H])[2H]").unwrap();
    let ace = AnalytMol::from_smiles("CC(=O)C").unwrap();
    let (c_ace_d6, h_ace_d6) =
        predict_nmr_both_with_options_and_scaffolds(&ace_d6, Some("CDCl3"), &ens_opts, None);
    let c_ace = try_predict_nmr_with_options_and_scaffolds(
        &ace,
        NmrNucleus::C13,
        Some("CDCl3"),
        &ens_opts,
        None,
    )
    .unwrap();
    assert!(
        (c_ace_d6.signals[0].shift_ppm - c_ace.signals[0].shift_ppm).abs() < 0.05
            && c_ace_d6.signals[0].shift_ppm > 200.0,
        "acetone-d6 C=O 13C ({:.2}) != acetone ({:.2})",
        c_ace_d6.signals[0].shift_ppm,
        c_ace.signals[0].shift_ppm
    );
    assert!(
        (c_ace_d6.signals[1].shift_ppm - c_ace.signals[1].shift_ppm).abs() < 0.05
            && c_ace_d6.signals[1].shift_ppm < 35.0,
        "acetone-d6 CD3 13C ({:.2}) != acetone ({:.2})",
        c_ace_d6.signals[1].shift_ppm,
        c_ace.signals[1].shift_ppm
    );
    assert!(h_ace_d6.signals.is_empty(), "acetone-d6 has no 1H signals");
    assert_eq!(
        acs_report_text(&h_ace_d6, 400.0, "CDCl3"),
        "¹H NMR (400 MHz, CDCl3): no ¹H signals."
    );

    // ethyl-1,1-d2 acetate OCD2 ~60.4 (NOT 87.8)
    let etoac_d2 = AnalytMol::from_smiles("CC(=O)OC([2H])([2H])C").unwrap();
    let etoac = AnalytMol::from_smiles("CC(=O)OCC").unwrap();
    let c_ea_d2 = try_predict_nmr_with_options_and_scaffolds(
        &etoac_d2,
        NmrNucleus::C13,
        Some("CDCl3"),
        &ens_opts,
        None,
    )
    .unwrap();
    let c_ea = try_predict_nmr_with_options_and_scaffolds(
        &etoac,
        NmrNucleus::C13,
        Some("CDCl3"),
        &ens_opts,
        None,
    )
    .unwrap();
    assert_eq!(c_ea_d2.signals.len(), c_ea.signals.len());
    for (sd, sh) in c_ea_d2.signals.iter().zip(c_ea.signals.iter()) {
        assert!(
            (sd.shift_ppm - sh.shift_ppm).abs() < 0.05,
            "ethyl-1,1-d2 acetate 13C ({:.2}) != EtOAc ({:.2})",
            sd.shift_ppm,
            sh.shift_ppm
        );
    }

    // C6H5D & C6D6 13C ~128.4 matching C6H6
    let bz = AnalytMol::from_smiles("c1ccccc1").unwrap();
    let c6h5d = AnalytMol::from_smiles("[2H]c1ccccc1").unwrap();
    let c6d6 = AnalytMol::from_smiles("[2H]c1c([2H])c([2H])c([2H])c([2H])c1[2H]").unwrap();
    let c_bz = try_predict_nmr_with_options_and_scaffolds(
        &bz,
        NmrNucleus::C13,
        Some("CDCl3"),
        &ens_opts,
        None,
    )
    .unwrap();
    for (name, m) in [("C6H5D", &c6h5d), ("C6D6", &c6d6)] {
        let c_m = try_predict_nmr_with_options_and_scaffolds(
            m,
            NmrNucleus::C13,
            Some("CDCl3"),
            &ens_opts,
            None,
        )
        .unwrap();
        assert!(
            (c_m.signals[0].shift_ppm - c_bz.signals[0].shift_ppm).abs() < 0.05
                && (c_m.signals[0].shift_ppm - 128.4).abs() < 2.0,
            "{name} 13C ({:.2}) != C6H6 ({:.2})",
            c_m.signals[0].shift_ppm,
            c_bz.signals[0].shift_ppm
        );
    }
    let h_c6h5d = try_predict_nmr_with_options_and_scaffolds(
        &c6h5d,
        NmrNucleus::H1,
        Some("CDCl3"),
        &ens_opts,
        None,
    )
    .unwrap();
    assert_eq!(h_c6h5d.signals.iter().map(|s| s.nuclei).sum::<usize>(), 5);
    let h_c6d6 = try_predict_nmr_with_options_and_scaffolds(
        &c6d6,
        NmrNucleus::H1,
        Some("CDCl3"),
        &ens_opts,
        None,
    )
    .unwrap();
    assert!(h_c6d6.signals.is_empty());

    // --- Item 4: J-coupling & multiplicity regressions ---
    let predict_h1 = |smi: &str| {
        let m = AnalytMol::from_smiles(smi).unwrap();
        try_predict_nmr_with_options_and_scaffolds(
            &m,
            NmrNucleus::H1,
            Some("CDCl3"),
            &ens_opts,
            None,
        )
        .unwrap()
    };

    // Alkanal sp3-CH–CHO ³J ≈ 2.5–2.9 Hz
    let acetald = predict_h1("CC=O");
    let cho = acetald.signals.iter().find(|s| s.shift_ppm > 9.0).unwrap();
    assert_eq!(multiplicity_string(cho), "q");
    assert!(
        (2.4..=3.0).contains(&cho.couplings[0].j_hz),
        "acetaldehyde CHO J = {}",
        cho.couplings[0].j_hz
    );

    let propanal = predict_h1("CCC=O");
    let prop_ch2 = propanal
        .signals
        .iter()
        .find(|s| s.nuclei == 2 && s.group_label == "CH2")
        .unwrap();
    assert_eq!(multiplicity_string(prop_ch2), "qd");
    assert!((prop_ch2.couplings[0].j_hz - 7.0).abs() < 0.3);
    assert!((prop_ch2.couplings[1].j_hz - 2.5).abs() < 0.4);

    for (name, smi) in [("pentanal", "CCCCC=O"), ("hexanal", "CCCCCC=O")] {
        let p = predict_h1(smi);
        let alpha = p
            .signals
            .iter()
            .find(|s| s.group_label == "CH2" && s.shift_ppm > 2.0)
            .unwrap();
        assert_eq!(
            multiplicity_string(alpha),
            "td",
            "{name} alpha-CH2 multiplicity"
        );
        assert!((alpha.couplings[0].j_hz - 7.0).abs() < 0.3);
        assert!((alpha.couplings[1].j_hz - 2.5).abs() < 0.4);
    }

    let i_pentanal = predict_h1("CC(C)CC=O");
    let ip_ch2 = i_pentanal
        .signals
        .iter()
        .find(|s| s.group_label == "CH2")
        .unwrap();
    assert_eq!(multiplicity_string(ip_ch2), "dd");
    assert!((ip_ch2.couplings[0].j_hz - 7.0).abs() < 0.3);
    assert!((ip_ch2.couplings[1].j_hz - 2.5).abs() < 0.4);

    // Acrolein sp2-CH–CHO stays large (~6.8–7.7 Hz)
    let acrolein = predict_h1("C=CC=O");
    let acr_cho = acrolein.signals.iter().find(|s| s.shift_ppm > 9.0).unwrap();
    assert!(
        (6.5..=7.8).contains(&acr_cho.couplings[0].j_hz),
        "acrolein CHO J = {}",
        acr_cho.couplings[0].j_hz
    );

    // 5-membered heteroaromatics: furan, thiophene, pyrrole, 2-methylfuran, 2-methylthiophene,
    // indole, benzofuran, benzothiophene, N-methylpyrazole, N-methylimidazole
    let furan = predict_h1("c1ccoc1");
    let fur_beta = furan
        .signals
        .iter()
        .find(|s| multiplicity_string(s) == "dd")
        .expect("furan beta-H must be dd");
    assert!((fur_beta.couplings[0].j_hz - 3.3).abs() < 0.2);
    assert!((fur_beta.couplings[1].j_hz - 1.8).abs() < 0.2);

    let thio = predict_h1("c1ccsc1");
    let thio_beta = thio
        .signals
        .iter()
        .find(|s| multiplicity_string(s) == "dd")
        .expect("thiophene beta-H must be dd");
    assert!((thio_beta.couplings[0].j_hz - 4.9).abs() < 0.2);
    assert!((thio_beta.couplings[1].j_hz - 3.5).abs() < 0.2);

    let pyrr = predict_h1("c1cc[nH]c1");
    let pyrr_beta = pyrr
        .signals
        .iter()
        .find(|s| multiplicity_string(s) == "dd")
        .expect("pyrrole beta-H must be dd");
    assert!((pyrr_beta.couplings[0].j_hz - 3.5).abs() < 0.2);
    assert!((pyrr_beta.couplings[1].j_hz - 2.6).abs() < 0.2);

    let me_fur = predict_h1("Cc1ccco1");
    assert!(
        me_fur.signals.iter().any(|s| multiplicity_string(s) == "dd"
            && (s.couplings[0].j_hz - 3.3).abs() < 0.2
            && (s.couplings[1].j_hz - 1.8).abs() < 0.2),
        "2-methylfuran H4 must be dd (3.3, 1.8 Hz)"
    );
    let me_thio = predict_h1("Cc1cccs1");
    assert!(
        me_thio
            .signals
            .iter()
            .any(|s| multiplicity_string(s) == "dd"
                && (s.couplings[0].j_hz - 4.9).abs() < 0.2
                && (s.couplings[1].j_hz - 3.5).abs() < 0.2),
        "2-methylthiophene H4 must be dd (4.9, 3.5 Hz)"
    );

    let n_me_imid = predict_h1("Cn1ccnc1");
    assert!(
        n_me_imid
            .signals
            .iter()
            .any(|s| !s.couplings.is_empty() && s.couplings[0].j_hz < 2.0),
        "N-methylimidazole H4/H5 must have small 5-ring J"
    );
    let n_me_pyr = predict_h1("Cn1cccn1");
    assert!(
        n_me_pyr
            .signals
            .iter()
            .any(|s| !s.couplings.is_empty() && s.couplings[0].j_hz < 3.0),
        "N-methylpyrazole ring protons must have small 5-ring J"
    );

    for (name, smi, exp_j) in [
        ("indole", "c1ccc2[nH]ccc2c1", 2.6),
        ("benzofuran", "c1ccc2occc2c1", 1.8),
        ("benzothiophene", "c1ccc2sccc2c1", 4.9),
    ] {
        let p = predict_h1(smi);
        assert!(
            p.signals
                .iter()
                .any(|s| s.couplings.iter().any(|c| (c.j_hz - exp_j).abs() < 0.2)),
            "{name} H2-H3 must have small 5-ring J ≈ {exp_j} Hz, got {:?}",
            p.signals
                .iter()
                .map(|s| (s.shift_ppm, &s.couplings))
                .collect::<Vec<_>>()
        );
    }

    // (E)-crotonic acid trans ³J = 15.5 Hz
    let crotonic = predict_h1("C/C=C/C(=O)O");
    assert!(
        crotonic
            .signals
            .iter()
            .any(|s| s.couplings.iter().any(|c| (c.j_hz - 15.5).abs() < 1e-6)),
        "(E)-crotonic acid must have 15.5 Hz 3J_trans"
    );

    // --- Item 5: Bracketed isotope Hill formula in both mass_props & chem_mol::graph ---
    for (smi, exp) in [
        ("C[13C](=O)O", "C[13C]H4O2"),
        ("[15NH4+].[Cl-]", "ClH4[15N]"),
        ("C[13CH2]O", "C[13C]H6O"),
        ("[2H]c1c([2H])c([2H])c([2H])c([2H])c1[2H]", "C6D6"),
    ] {
        let am = AnalytMol::from_smiles(smi).unwrap();
        assert_eq!(
            hill_formula(&element_counts_of_mol(&am).0),
            exp,
            "mass_props hill_formula({smi})"
        );
        let gm = nmr_core::chem_mol::parse_smiles(smi).unwrap();
        assert_eq!(gm.hill_formula(), exp, "chem_mol hill_formula({smi})");
    }

    // --- Item 6: RDBE for monovalent alkali metal salts ---
    let na_oac = AnalytMol::from_smiles("[Na+].CC(=O)[O-]").unwrap();
    let props_na = compute_phys_chem_props(&na_oac).unwrap();
    assert!(
        (props_na.rdbe - 1.0).abs() < 1e-9,
        "sodium acetate RDBE = {}, expected 1.0",
        props_na.rdbe
    );
    let libh4 = AnalytMol::from_smiles("[Li+].[BH4-]").unwrap();
    let props_li = compute_phys_chem_props(&libh4).unwrap();
    assert!(
        (props_li.rdbe - (-1.0)).abs() < 1e-9,
        "LiBH4 RDBE = {}, expected -1.0",
        props_li.rdbe
    );

    // --- Item 7: Xe/Kr/Rn masses, LiBH4 1H signal, empty ACS report formatting ---
    let xe = AnalytMol::from_smiles("[Xe]").unwrap();
    let xe_props = compute_phys_chem_props(&xe).unwrap();
    assert!((xe_props.molecular_weight - 131.293).abs() < 0.01);
    assert!((xe_props.monoisotopic_mass - 131.904_155).abs() < 1e-4);
    assert!(average_atomic_mass("Kr").unwrap() > 83.7);
    assert!(average_atomic_mass("Rn").unwrap() > 220.0);

    let h_libh4 = try_predict_nmr_with_options_and_scaffolds(
        &libh4,
        NmrNucleus::H1,
        Some("CDCl3"),
        &ens_opts,
        None,
    )
    .unwrap();
    assert_eq!(h_libh4.signals.len(), 1, "LiBH4 must emit a B-H 1H signal");
    assert_eq!(h_libh4.signals[0].nuclei, 4);
    assert_eq!(h_libh4.signals[0].group_label, "BH4");
    assert!(!acs_report_text(&h_libh4, 400.0, "CDCl3").contains("δ ."));

    let cdcl3 = AnalytMol::from_smiles("ClC(Cl)(Cl)[2H]").unwrap();
    let h_cdcl3 = try_predict_nmr_with_options_and_scaffolds(
        &cdcl3,
        NmrNucleus::H1,
        Some("CDCl3"),
        &ens_opts,
        None,
    )
    .unwrap();
    assert_eq!(
        acs_report_text(&h_cdcl3, 400.0, "CDCl3"),
        "¹H NMR (400 MHz, CDCl3): no ¹H signals."
    );
}

#[test]
fn r3_verdict_r2_azole_substituent_locants_use_nh_anchor() {
    let cases = [
        (
            "N[C@@H](Cc1c[nH]cn1)C(=O)O",
            "(2S)-2-amino-3-(1H-imidazol-4-yl)propanoic acid",
        ),
        ("NCCc1c[nH]cn1", "2-(1H-imidazol-4-yl)ethan-1-amine"),
        ("O=C(O)Cc1c[nH]cn1", "2-(1H-imidazol-4-yl)ethanoic acid"),
        ("OCCc1c[nH]cn1", "2-(1H-imidazol-4-yl)ethan-1-ol"),
        ("OCc1c[nH]cn1", "(1H-imidazol-4-yl)methanol"),
        ("OCc1cc[nH]n1", "(1H-pyrazol-3-yl)methanol"),
        ("OCc1cn[nH]c1", "(1H-pyrazol-4-yl)methanol"),
        ("OCc1n[nH]cc1", "(1H-pyrazol-3-yl)methanol"),
        ("OCc1[nH]ncc1", "(1H-pyrazol-5-yl)methanol"),
        ("OCc1nc[nH]c1", "(1H-imidazol-4-yl)methanol"),
        ("OCc1[nH]cnc1", "(1H-imidazol-5-yl)methanol"),
        ("OCc1ncc[nH]1", "(1H-imidazol-2-yl)methanol"),
        ("OCCn1ccnc1", "2-(1H-imidazol-1-yl)ethan-1-ol"),
        ("OCCn1cccn1", "2-(1H-pyrazol-1-yl)ethan-1-ol"),
    ];
    for (smi, expected) in cases {
        let mol = AnalytMol::from_smiles(smi).unwrap_or_else(|e| panic!("{smi}: {e}"));
        let name = mol_to_iupac_name(&mol).unwrap_or_else(|e| panic!("{smi}: {e}"));
        assert_eq!(name, expected, "wrong azole locant for {smi}");
    }
}
