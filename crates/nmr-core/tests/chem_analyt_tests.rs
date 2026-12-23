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
    read_bruker_1d, read_jcamp, residual_solvent_peaks, write_jcamp_ms, write_jcamp_nmr,
    JcampCompression, Spectrum1d, SpectrumKind, MAX_JCAMP_POINTS,
};
use nmr_core::chem_analyt::mass_props::{
    average_atomic_mass, calculate_ms_ion_from_counts, calculate_standard_ms_adducts,
    compute_phys_chem_props, crossed_bonds_along_path, element_counts_of_mol,
    elemental_composition, format_elemental_analysis, fragments_from_bond_cuts, hill_formula,
    hrms_report_line, isotope_envelope, isotope_envelope_for_mol, mass_error_ppm, molecular_weight,
    monoisotopic_atomic_mass, monoisotopic_mass, parse_formula_counts, predict_ms_fragments,
    rdbe_from_counts, FragmentationMode, MsIonKind, ELECTRON_MASS_U,
};
use nmr_core::chem_analyt::nmr_predict::NmrNucleus;
use nmr_core::chem_analyt::stoichiometry::{
    check_reaction_balance, format_stoich_amount, formula_molar_mass, is_inert_gas_condition,
    parse_stoich_amount, parse_yield_caption, perceive_reaction_canvas, solve_stoichiometry,
    split_condition_items, ReactionArrow, ReactionCaption, ReactionRole, StoichComponent,
    StoichField, StoichTypedInput,
};
use nmr_core::chem_analyt::{
    atomic_number, is_metal_element, normalize_element_symbol, standard_valences, AnalytAtom,
    AnalytBond, AnalytMol,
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
    assert!(hrms_report_line("ESI+", &mh, Some(mh.monoisotopic_mz), 4).contains("0.0 ppm"));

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
        ("O", "water"),
        ("C", "methane"),
        ("CCO", "ethanol"),
        ("CC(=O)O", "ethanoic acid"),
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
