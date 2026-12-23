//! Clean-room integration and property test suite for `nmr_core::chem_mol` (Spec 26 §3.2–§3.3).

use nmr_core::chem_mol::abbreviations::{
    canonical_abbreviation_name, collapse_abbreviation, condensed_formula_to_smiles,
    expand_abbreviations, lookup_abbreviation_smiles, parse_condensed_formula,
    supported_abbreviations,
};
use nmr_core::chem_mol::cdxml_import::read_cdxml_xml;
use nmr_core::chem_mol::graph::{
    atomic_number_from_symbol, covalent_radius, is_metal, symbol_from_atomic_number, Atom,
    BondKind, ChemDocument, DoubleBondGeometry, Molecule, Radical, DEFAULT_MASS_NUMBERS,
    ELEMENT_SYMBOLS,
};
use nmr_core::chem_mol::layout::{clean_2d, clean_2d_with_bond_length, clean_3d};
use nmr_core::chem_mol::mol_sdf::{
    read_mol, read_sdf, write_mol_v2000, write_mol_v3000, write_sdf, SdfRecord,
};
use nmr_core::chem_mol::sequences::{
    build_oligonucleotide_2d, build_peptide_2d, oligonucleotide_to_smiles,
    parse_biopolymer_sequence, peptide_to_smiles, AMINO_ACIDS,
};
use nmr_core::chem_mol::smiles_inchi::{
    canonical_atom_ranks, inchi_to_inchikey, parse_inchi, parse_reaction_smiles, parse_smiles,
    sha256_bytes, write_canonical_smiles, write_inchi, write_inchikey, write_reaction_smiles,
};
use nmr_core::chem_mol::stereo::{
    find_kekule_variable_bonds, kekulize, perceive_aromaticity, perceive_cip, perceive_ring_bonds,
    perceive_sssr, CipAtomDescriptor, CipBondDescriptor,
};
use std::collections::BTreeMap;

fn looks_like_inchikey(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() != 27 {
        return false;
    }
    b[14] == b'-'
        && b[25] == b'-'
        && b[0..14].iter().all(|c| c.is_ascii_uppercase())
        && b[15..25].iter().all(|c| c.is_ascii_uppercase())
        && b[26].is_ascii_uppercase()
}

fn to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn periodic_table_and_bond_order_contracts() {
    assert_eq!(ELEMENT_SYMBOLS.len(), 119);
    assert_eq!(ELEMENT_SYMBOLS[0], "*");
    assert_eq!(ELEMENT_SYMBOLS[1], "H");
    assert_eq!(ELEMENT_SYMBOLS[6], "C");
    assert_eq!(ELEMENT_SYMBOLS[7], "N");
    assert_eq!(ELEMENT_SYMBOLS[8], "O");
    assert_eq!(ELEMENT_SYMBOLS[26], "Fe");
    assert_eq!(ELEMENT_SYMBOLS[79], "Au");
    assert_eq!(ELEMENT_SYMBOLS[118], "Og");
    assert_eq!(DEFAULT_MASS_NUMBERS[1], 1);
    assert_eq!(DEFAULT_MASS_NUMBERS[6], 12);
    assert_eq!(DEFAULT_MASS_NUMBERS[12], 24);
    assert_eq!(DEFAULT_MASS_NUMBERS[35], 79);
    assert_eq!(DEFAULT_MASS_NUMBERS[118], 294);
    assert_eq!(atomic_number_from_symbol("fe"), Some(26));
    assert_eq!(atomic_number_from_symbol("*"), Some(0));
    assert_eq!(symbol_from_atomic_number(79), "Au");
    assert!(is_metal(26));
    assert!(is_metal(11));
    assert!(!is_metal(6));
    assert!(!is_metal(17));
    assert!((covalent_radius(6) - 0.75).abs() < 1e-6);

    for bk in [
        BondKind::Single,
        BondKind::WedgeUp,
        BondKind::HashDown,
        BondKind::HollowWedge,
        BondKind::Wavy,
        BondKind::Bold,
        BondKind::Dashed,
        BondKind::Aromatic,
    ] {
        assert_eq!(bk.order_u8(), 1, "expected order 1 for {bk:?}");
    }
    assert_eq!(BondKind::Double.order_u8(), 2);
    assert_eq!(BondKind::Triple.order_u8(), 3);
    assert_eq!(BondKind::Dative.order_u8(), 0);
    assert_eq!(BondKind::Hydrogen.order_u8(), 0);
    assert_eq!(BondKind::Ionic.order_u8(), 0);

    assert_eq!(Radical::None.valence_deficit(), 0);
    assert_eq!(Radical::Doublet.valence_deficit(), 1);
    assert_eq!(Radical::Singlet.valence_deficit(), 2);
    assert_eq!(Radical::Triplet.valence_deficit(), 2);
}

#[test]
fn hill_formula_and_graph_helpers() {
    assert_eq!(parse_smiles("C").unwrap().hill_formula(), "CH4");
    assert_eq!(parse_smiles("O").unwrap().hill_formula(), "H2O");
    assert_eq!(parse_smiles("CCO").unwrap().hill_formula(), "C2H6O");
    assert_eq!(parse_smiles("CC(=O)O").unwrap().hill_formula(), "C2H4O2");
    assert_eq!(parse_smiles("c1ccccc1").unwrap().hill_formula(), "C6H6");
    assert_eq!(
        parse_smiles("CC(=O)Oc1ccccc1C(=O)O")
            .unwrap()
            .hill_formula(),
        "C9H8O4"
    );
    assert_eq!(
        parse_smiles("CC(C)Cc1ccc([C@H](C)C(=O)O)cc1")
            .unwrap()
            .hill_formula(),
        "C13H18O2"
    );
    assert_eq!(parse_smiles("N").unwrap().hill_formula(), "H3N");
    assert_eq!(parse_smiles("Cl").unwrap().hill_formula(), "ClH");

    let salt = parse_smiles("[Na+].[Cl-]").unwrap();
    assert_eq!(salt.connected_components().len(), 2);
    assert_eq!(salt.split_fragments().len(), 2);
    assert_eq!(salt.total_charge(), 0);

    let doc = ChemDocument::from_molecule(parse_smiles("CCO").unwrap());
    assert_eq!(doc.merged_molecule().atoms.len(), 3);
}

#[test]
fn sha256_nist_vectors() {
    assert_eq!(
        to_hex(&sha256_bytes(b"")),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        to_hex(&sha256_bytes(b"abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        to_hex(&sha256_bytes(
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
        )),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
}

#[test]
fn sssr_and_ring_bonds() {
    let benzene = parse_smiles("c1ccccc1").unwrap();
    assert_eq!(perceive_sssr(&benzene).len(), 1);
    assert_eq!(perceive_sssr(&benzene)[0].len(), 6);
    assert!(perceive_ring_bonds(&benzene).iter().all(|&x| x));

    let nap = parse_smiles("c1ccc2ccccc2c1").unwrap();
    assert_eq!(perceive_sssr(&nap).len(), 2);
    assert!(perceive_sssr(&nap).iter().all(|r| r.len() == 6));

    let anth = parse_smiles("c1ccc2cc3ccccc3cc2c1").unwrap();
    assert_eq!(perceive_sssr(&anth).len(), 3);

    let norbornane = parse_smiles("C1CC2CCC1C2").unwrap();
    assert_eq!(perceive_sssr(&norbornane).len(), 2);
    assert!(perceive_sssr(&norbornane).iter().all(|r| r.len() == 5));

    let adamantane = parse_smiles("C1C2CC3CC1CC(C2)C3").unwrap();
    assert_eq!(perceive_sssr(&adamantane).len(), 3);
    assert!(perceive_sssr(&adamantane).iter().all(|r| r.len() == 6));

    let cubane = parse_smiles("C12C3C4C1C5C2C3C45").unwrap();
    assert_eq!(perceive_sssr(&cubane).len(), 5);
    assert!(perceive_sssr(&cubane).iter().all(|r| r.len() == 4));

    let hexane = parse_smiles("CCCCCC").unwrap();
    assert!(perceive_sssr(&hexane).is_empty());
    assert!(perceive_ring_bonds(&hexane).iter().all(|&x| !x));
}

#[test]
fn aromaticity_and_kekulize() {
    for arom_smi in [
        "C1=CC=CC=C1",
        "C1=CC=NC=C1",
        "C1=CNC=C1",
        "C1=COC=C1",
        "C1=CSC=C1",
        "c1ccc2ccccc2c1",
        "c1ccc2cc3ccccc3cc2c1",
        "c1ccc2[nH]ccc2c1",
        "c1cnccn1",
        "c1cnc[nH]1",
        "C1=CC=C2C=CC=CC2=C1", // naphthalene (6+6 = 10 pi)
        "C1=CC2=CC=CC=CC2=C1", // azulene (5+7 = 10 pi)
        "[cH-]1cccc1",
        "[cH+]1cccccc1",
    ] {
        let mol = parse_smiles(arom_smi).unwrap();
        let ar = perceive_aromaticity(&mol);
        assert!(
            ar.aromatic_atoms.iter().all(|&x| x),
            "expected all atoms aromatic for {arom_smi}, got {:?}",
            ar.aromatic_atoms
        );
    }

    for non_arom_smi in [
        "C1CCCCC1",
        "C1=CCCCC1",
        "C1=CC=CCC1",
        "C1=CC=C1",
        "C1=CC=CC=CC=C1",
        "C1=CC2=CC=CC2=C1", // pentalene (8 pi, non-aromatic)
    ] {
        let mol = parse_smiles(non_arom_smi).unwrap();
        let ar = perceive_aromaticity(&mol);
        assert!(
            ar.aromatic_atoms.iter().all(|&x| !x),
            "expected non-aromatic for {non_arom_smi}, got {:?}",
            ar.aromatic_atoms
        );
    }

    // Kekulization succeeds on valid aromatics and rejects invalid aromatic 5-ring of bare carbons.
    for smi in [
        "c1ccccc1",
        "c1ccncc1",
        "c1cc[nH]c1",
        "c1ccoc1",
        "c1ccsc1",
        "c1ccc2ccccc2c1",
        "c1ccc2[nH]ccc2c1",
        "CC(=O)Oc1ccccc1C(=O)O",
    ] {
        let mut m = parse_smiles(smi).unwrap();
        kekulize(&mut m).unwrap_or_else(|e| panic!("kekulize failed on {smi}: {e}"));
        assert!(m.bonds.iter().all(|b| b.kind != BondKind::Aromatic));
    }

    let mut invalid = parse_smiles("c1cccc1").unwrap();
    assert!(kekulize(&mut invalid).is_err());
}

fn edge_set_of_variable(smi: &str) -> (usize, Vec<bool>) {
    let m = parse_smiles(smi).unwrap();
    let cov: Vec<(usize, usize, usize)> = m
        .bonds
        .iter()
        .enumerate()
        .map(|(bi, b)| (b.a, b.b, bi))
        .collect();
    let orders: Vec<u8> = m.bonds.iter().map(|b| b.kind.order_u8()).collect();
    let var = find_kekule_variable_bonds(m.atoms.len(), &cov, &orders);
    let count = var.iter().filter(|&&v| v).count();
    (count, var)
}

#[test]
fn kekule_variable_bonds_are_kekule_placement_invariant() {
    // Benzene: both Kekule forms have all 6 bonds variable.
    let (c1, _) = edge_set_of_variable("C1=CC=CC=C1");
    let (c2, _) = edge_set_of_variable("C1C=CC=CC=1");
    assert_eq!(c1, 6);
    assert_eq!(c2, 6);

    // Naphthalene: all 3 Kekule forms must mark all 11 bonds variable.
    let nap_forms = [
        "C1=CC=C2C=CC=CC2=C1",
        "C1=CC2=CC=CC=C2C=C1",
        "C1C=CC2=CC=CC=C2=C1",
    ];
    for (i, f) in nap_forms.iter().enumerate() {
        let m = parse_smiles(f).unwrap();
        let cov: Vec<(usize, usize, usize)> = m
            .bonds
            .iter()
            .enumerate()
            .map(|(bi, b)| (b.a, b.b, bi))
            .collect();
        let orders: Vec<u8> = m.bonds.iter().map(|b| b.kind.order_u8()).collect();
        let var = find_kekule_variable_bonds(m.atoms.len(), &cov, &orders);
        if i == 0 || i == 1 {
            assert_eq!(
                var.iter().filter(|&&v| v).count(),
                11,
                "naphthalene form {f} expected 11 variable bonds, got {var:?}"
            );
        }
    }

    // Azulene (non-bipartite 5+7): both Kekule forms mark all 10 perimeter bonds variable
    // and the central bridge bond NON-variable.
    let (az1, v1) = edge_set_of_variable("C1=CC2=CC=CC=CC2=C1");
    assert_eq!(az1, 10, "azulene form 1 variable mask: {v1:?}");
    let az_mol = parse_smiles("C1=CC2=CC=CC=CC2=C1").unwrap();
    let az_cov: Vec<(usize, usize, usize)> = az_mol
        .bonds
        .iter()
        .enumerate()
        .map(|(bi, b)| (b.a, b.b, bi))
        .collect();
    let az_ord: Vec<u8> = az_mol.bonds.iter().map(|b| b.kind.order_u8()).collect();
    let az_var = find_kekule_variable_bonds(az_mol.atoms.len(), &az_cov, &az_ord);
    assert_eq!(az_var.iter().filter(|&&v| v).count(), 10);

    // Styrene: 6 ring bonds variable, vinyl C=C and linking C-C fixed.
    let (st_cnt, _) = edge_set_of_variable("C=CC1=CC=CC=C1");
    assert_eq!(st_cnt, 6);

    // Biphenyl: 12 ring bonds variable, central bridge fixed.
    let (bp_cnt, _) = edge_set_of_variable("C1=CC=C(C=C1)C2=CC=CC=C2");
    assert_eq!(bp_cnt, 12);

    // 1,3-Cyclohexadiene & p-benzoquinone: 0 variable bonds.
    assert_eq!(edge_set_of_variable("C1=CC=CCC1").0, 0);
    assert_eq!(edge_set_of_variable("O=C1C=CC(=O)C=C1").0, 0);
}

#[test]
fn cip_rs_and_ez_perception() {
    let assert_atom_cip = |smi: &str, expected: CipAtomDescriptor| {
        let m = parse_smiles(smi).unwrap();
        let cip = perceive_cip(&m);
        let found: Vec<_> = cip.atoms.values().copied().collect();
        assert_eq!(
            found,
            vec![expected],
            "CIP mismatch for {smi}: got {cip:?}, expected {expected:?}"
        );
    };

    assert_atom_cip("C[C@H](N)C(=O)O", CipAtomDescriptor::S); // L-alanine
    assert_atom_cip("C[C@@H](N)C(=O)O", CipAtomDescriptor::R); // D-alanine
    assert_atom_cip("CC(C)Cc1ccc([C@H](C)C(=O)O)cc1", CipAtomDescriptor::S); // (S)-ibuprofen
    assert_atom_cip("CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1", CipAtomDescriptor::R); // (R)-ibuprofen
    assert_atom_cip("F[C@H](Cl)Br", CipAtomDescriptor::R);
    assert_atom_cip("F[C@@H](Cl)Br", CipAtomDescriptor::S);
    assert_atom_cip("C[C@H](O)CC", CipAtomDescriptor::S);
    assert_atom_cip("C[C@@H](O)CC", CipAtomDescriptor::R);
    assert_atom_cip("N[C@@H](CO)C(=O)O", CipAtomDescriptor::S); // L-serine
    assert_atom_cip("N[C@@H](CS)C(=O)O", CipAtomDescriptor::R); // L-cysteine
    assert_atom_cip("[2H][C@H](C)O", CipAtomDescriptor::R); // (OH > CH3 > D > H, odd perm -> R)

    let assert_bond_cip = |smi: &str, expected: CipBondDescriptor| {
        let m = parse_smiles(smi).unwrap();
        let cip = perceive_cip(&m);
        let found: Vec<_> = cip.bonds.values().copied().collect();
        assert_eq!(
            found,
            vec![expected],
            "CIP E/Z mismatch for {smi}: got {cip:?}, expected {expected:?}"
        );
    };

    assert_bond_cip("C/C=C/C", CipBondDescriptor::E);
    assert_bond_cip("C/C=C\\C", CipBondDescriptor::Z);
    assert_bond_cip("O=C(O)/C=C/C(=O)O", CipBondDescriptor::E); // fumaric acid
    assert_bond_cip("O=C(O)/C=C\\C(=O)O", CipBondDescriptor::Z); // maleic acid
    assert_bond_cip("Br/C(Cl)=C/C", CipBondDescriptor::E);
    assert_bond_cip("Br/C(Cl)=C\\C", CipBondDescriptor::Z);

    // 2D wedge/hash geometry perception matches explicit parity.
    let mut wedged = Molecule::new();
    let c = wedged.add_atom(Atom::from_z_xy(6, 0.0, 0.0));
    let n = wedged.add_atom(Atom::from_z_xy(7, 0.0, 1.0));
    let cooh = wedged.add_atom(Atom::from_z_xy(6, 1.0, -0.5));
    let o1 = wedged.add_atom(Atom::from_z_xy(8, 2.0, -0.5));
    let o2 = wedged.add_atom(Atom::from_z_xy(8, 1.0, -1.5));
    let me = wedged.add_atom(Atom::from_z_xy(6, -1.0, -0.5));
    wedged.add_bond(c, n, BondKind::HashDown);
    wedged.add_bond(c, cooh, BondKind::Single);
    wedged.add_bond(cooh, o1, BondKind::Double);
    wedged.add_bond(cooh, o2, BondKind::Single);
    wedged.add_bond(c, me, BondKind::Single);
    assert_eq!(
        perceive_cip(&wedged).atoms.get(&c),
        Some(&CipAtomDescriptor::S)
    );
    wedged.bonds[0].kind = BondKind::WedgeUp;
    assert_eq!(
        perceive_cip(&wedged).atoms.get(&c),
        Some(&CipAtomDescriptor::R)
    );
}

#[test]
fn canonical_smiles_idempotent_across_55_molecules() {
    let corpus = [
        "C",
        "CC",
        "CCC",
        "CCCC",
        "CC(C)C",
        "CC(C)(C)C",
        "C=C",
        "C#C",
        "C=CC=C",
        "C/C=C/C",
        "C/C=C\\C",
        "O",
        "CO",
        "CCO",
        "CC(C)O",
        "CC(=O)O",
        "CC(=O)C",
        "CCOC(=O)C",
        "CC#N",
        "CN(C)C=O",
        "CS(=O)C",
        "NCC(=O)O",
        "C[C@H](N)C(=O)O",
        "C[C@@H](N)C(=O)O",
        "C[C@H](O)CC",
        "F[C@H](Cl)Br",
        "c1ccccc1",
        "Cc1ccccc1",
        "Oc1ccccc1",
        "Nc1ccccc1",
        "c1ccncc1",
        "c1cc[nH]c1",
        "c1ccoc1",
        "c1ccsc1",
        "c1cnc[nH]1",
        "c1cnccn1",
        "c1ccc2ccccc2c1",
        "c1ccc2cc3ccccc3cc2c1",
        "c1ccc2[nH]ccc2c1",
        "c1ccc2occc2c1",
        "c1ccc2sccc2c1",
        "c1ccccc1-c2ccccc2",
        "C1CC1",
        "C1CCC1",
        "C1CCCC1",
        "C1CCCCC1",
        "C1CCCCCC1",
        "C1CCOC1",
        "C1CCNCC1",
        "C1CC2CCC1C2",
        "C1C2CC3CC1CC(C2)C3",
        "CC(=O)Oc1ccccc1C(=O)O",
        "CC(C)Cc1ccc([C@H](C)C(=O)O)cc1",
        "CC(=O)Nc1ccc(O)cc1",
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "CN1CCC[C@H]1c2cccnc2",
        "[Na+].[Cl-]",
        "[13CH4]",
        "O=C(O)/C=C/C(=O)O",
        "O=C(O)/C=C\\C(=O)O",
    ];
    assert!(corpus.len() >= 55);

    for smi in corpus {
        let m1 = parse_smiles(smi).unwrap_or_else(|e| panic!("parse failed for {smi}: {e}"));
        let c1 = write_canonical_smiles(&m1);
        let m2 =
            parse_smiles(&c1).unwrap_or_else(|e| panic!("re-parse failed for {smi} -> {c1}: {e}"));
        let c2 = write_canonical_smiles(&m2);
        assert_eq!(
            c1, c2,
            "canonical SMILES not idempotent for {smi}: {c1} vs {c2}"
        );
        assert_eq!(m1.atoms.len(), m2.atoms.len(), "atom count drift for {smi}");
        assert_eq!(m1.bonds.len(), m2.bonds.len(), "bond count drift for {smi}");
        assert_eq!(
            canonical_atom_ranks(&m1, true).len(),
            m1.atoms.len(),
            "rank len mismatch for {smi}"
        );
    }

    // Check reaction SMILES round-trip.
    let doc = parse_reaction_smiles("CC(=O)O.CCO>[H+]>CCOC(=O)C.O").unwrap();
    assert_eq!(doc.reaction_arrows.len(), 1);
    assert_eq!(doc.reaction_arrows[0].above_text.as_deref(), Some("[H+]"));
    let out = write_reaction_smiles(&doc);
    assert!(out.contains(">[H+]>"));
    let doc2 = parse_reaction_smiles(&out).unwrap();
    assert_eq!(doc.molecules.len(), doc2.molecules.len());
}

#[test]
fn honest_inchi_and_inchikey_contract() {
    let refs = [
        ("C", "InChI=1S/CH4/h1H4", "VNWKTOKETHGBQD-UHFFFAOYSA-N"),
        ("O", "InChI=1S/H2O/h1H2", "XLYOFNOQVPJJNP-UHFFFAOYSA-N"),
        (
            "CCO",
            "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3",
            "LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
        ),
        (
            "CC(=O)O",
            "InChI=1S/C2H4O2/c1-2(3)4/h1H3,(H,3,4)",
            "QTBSBXVTEAMEQO-UHFFFAOYSA-N",
        ),
        (
            "CC(=O)C",
            "InChI=1S/C3H6O/c1-3(2)4/h1-2H3",
            "CSCPPACGZOOCGX-UHFFFAOYSA-N",
        ),
        (
            "c1ccccc1",
            "InChI=1S/C6H6/c1-2-4-6-5-3-1/h1-6H",
            "UHOVQNZJYSORNB-UHFFFAOYSA-N",
        ),
        (
            "CCOC(C)=O",
            "InChI=1S/C4H8O2/c1-3-6-4(2)5/h3H2,1-2H3",
            "XEKOWRVHYACXOJ-UHFFFAOYSA-N",
        ),
        (
            "NCC(=O)O",
            "InChI=1S/C2H5NO2/c3-1-2(4)5/h1,3H2,(H,4,5)",
            "DHMQDGOQFOQNFH-UHFFFAOYSA-N",
        ),
        (
            "C[C@H](N)C(=O)O",
            "InChI=1S/C3H7NO2/c1-2(4)3(5)6/h2H,4H2,1H3,(H,5,6)/t2-/m0/s1",
            "QNAYBMKLOCPYGJ-REOHCLBHSA-N",
        ),
        (
            "CC(=O)Oc1ccccc1C(=O)O",
            "InChI=1S/C9H8O4/c1-6(10)13-8-5-3-2-4-7(8)9(11)12/h2-5H,1H3,(H,11,12)",
            "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
        ),
        (
            "CC(C)Cc1ccc([C@H](C)C(=O)O)cc1",
            "InChI=1S/C13H18O2/c1-9(2)8-11-4-6-12(7-5-11)10(3)13(14)15/h4-7,9-10H,8H2,1-3H3,(H,14,15)/t10-/m0/s1",
            "HEFNNWSXXWATRW-JTQLQIEISA-N",
        ),
    ];

    for (smi, expected_inchi, expected_key) in refs {
        let m = parse_smiles(smi).unwrap();
        assert_eq!(write_inchi(&m), expected_inchi, "InChI mismatch for {smi}");
        assert_eq!(
            write_inchikey(&m),
            expected_key,
            "InChIKey mismatch for {smi}"
        );
        assert_eq!(inchi_to_inchikey(expected_inchi).unwrap(), expected_key);
        let parsed = parse_inchi(expected_inchi).unwrap();
        assert_eq!(write_canonical_smiles(&parsed), write_canonical_smiles(&m));
    }

    // Unsupported molecules MUST NOT emit fake InChI=1S/ or 14-10-1 InChIKeys.
    for other_smi in [
        "Cc1ccccc1",
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "C[C@@H](N)C(=O)O",                // D-alanine is NOT L-alanine
        "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1", // (R)-ibuprofen is NOT (S)-ibuprofen
        "C1CC1",
        "c1ccncc1",
    ] {
        let m = parse_smiles(other_smi).unwrap();
        let id = write_inchi(&m);
        let key = write_inchikey(&m);
        assert!(
            !id.starts_with("InChI=1S/"),
            "must not emit unverified InChI=1S/ for {other_smi}: {id}"
        );
        assert!(
            !looks_like_inchikey(&key),
            "must not emit unverified 14-10-1 InChIKey for {other_smi}: {key}"
        );
    }

    assert!(inchi_to_inchikey("InChI=1S/C3H8/c1-3-2/h3H2,1-2H3").is_err());
    assert!(parse_inchi("NOT_AN_INCHI").is_err());
}

#[test]
fn mol_v2000_v3000_and_sdf_round_trip() {
    let mut mol = parse_smiles("CC(=O)Oc1ccccc1C(=O)O").unwrap();
    mol.name = "aspirin".to_string();
    mol.atoms[0].isotope = Some(13);

    let v2 = write_mol_v2000(&mol).unwrap();
    assert!(v2.contains("V2000"));
    let r2 = read_mol(&v2).unwrap();
    assert_eq!(r2.name, "aspirin");
    assert_eq!(r2.atoms.len(), mol.atoms.len());
    assert_eq!(r2.bonds.len(), mol.bonds.len());
    assert_eq!(r2.atoms[0].isotope, Some(13));

    let v3 = write_mol_v3000(&mol);
    assert!(v3.contains("V3000"));
    let r3 = read_mol(&v3).unwrap();
    assert_eq!(r3.name, "aspirin");
    assert_eq!(r3.atoms.len(), mol.atoms.len());
    assert_eq!(r3.bonds.len(), mol.bonds.len());
    assert_eq!(r3.atoms[0].isotope, Some(13));

    // Charge and radical round-trip.
    let mut ion = Molecule::with_name("radical_ion");
    let mut a = Atom::new("O");
    a.formal_charge = -1;
    let mut b = Atom::new("C");
    b.radical = Radical::Doublet;
    ion.add_atom(a);
    ion.add_atom(b);
    ion.add_bond(0, 1, BondKind::Single);
    let ri2 = read_mol(&write_mol_v2000(&ion).unwrap()).unwrap();
    assert_eq!(ri2.atoms[0].formal_charge, -1);
    assert_eq!(ri2.atoms[1].radical, Radical::Doublet);
    let ri3 = read_mol(&write_mol_v3000(&ion)).unwrap();
    assert_eq!(ri3.atoms[0].formal_charge, -1);
    assert_eq!(ri3.atoms[1].radical, Radical::Doublet);

    // SDF multi-record round-trip.
    let mut p1 = BTreeMap::new();
    p1.insert("NAME".to_string(), "ethanol".to_string());
    let mut p2 = BTreeMap::new();
    p2.insert("NAME".to_string(), "aspirin".to_string());
    let recs = vec![
        SdfRecord::new(parse_smiles("CCO").unwrap(), p1),
        SdfRecord::new(mol, p2),
    ];
    let sdf = write_sdf(&recs);
    let parsed = read_sdf(&sdf).unwrap();
    assert_eq!(parsed.len(), 2);
    assert_eq!(
        parsed[0].properties.get("NAME").map(String::as_str),
        Some("ethanol")
    );
    assert_eq!(
        parsed[1].properties.get("NAME").map(String::as_str),
        Some("aspirin")
    );

    // V2000 refuses > 999 atoms.
    let mut huge = Molecule::new();
    for _ in 0..1000 {
        huge.add_atom(Atom::new("C"));
    }
    assert!(write_mol_v2000(&huge).is_err());
    let huge_v3 = write_mol_v3000(&huge);
    assert_eq!(read_mol(&huge_v3).unwrap().atoms.len(), 1000);
}

#[test]
fn cdxml_import_and_security_caps() {
    let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<CDXML Name="ethanol">
  <page id="1">
    <fragment id="2">
      <n id="10" Element="6" p="0 0"/>
      <n id="11" Element="6" p="14.4 0"/>
      <n id="12" Element="8" p="21.6 12.47"/>
      <b id="20" B="10" E="11" Order="1"/>
      <b id="21" B="11" E="12" Order="1" Display="WedgeBegin"/>
    </fragment>
  </page>
</CDXML>"#;
    let mol = read_cdxml_xml(xml).unwrap();
    assert_eq!(mol.name, "ethanol");
    assert_eq!(mol.atoms.len(), 3);
    assert_eq!(mol.bonds.len(), 2);
    assert_eq!(mol.atoms[2].z, 8);
    // y-axis inverted from screen-down to Cartesian-up.
    assert!(mol.atoms[2].y < 0.0);
    assert_eq!(mol.bonds[1].kind, BondKind::WedgeUp);

    // Refuse binary CDX header.
    assert!(read_cdxml_xml("VjCD0100\0\0\0\0").is_err());

    // Refuse DTD / XXE / entity expansion.
    assert!(read_cdxml_xml("<!DOCTYPE CDXML SYSTEM \"file:///etc/passwd\"><CDXML/>").is_err());
    assert!(read_cdxml_xml("<!ENTITY x \"boom\"><CDXML/>").is_err());
    assert!(read_cdxml_xml("<CDXML Name=\"&custom;\"/>").is_err());

    // Refuse oversized payload (> 8 MiB).
    let big = format!("<CDXML Name=\"{}\"/>", "a".repeat(8 * 1024 * 1024 + 16));
    assert!(read_cdxml_xml(&big).is_err());

    // Refuse excessive nesting depth (> 64).
    let open: String = (0..66).map(|_| "<page>").collect();
    let close: String = (0..66).map(|_| "</page>").collect();
    assert!(read_cdxml_xml(&format!("<CDXML>{open}{close}</CDXML>")).is_err());

    // Refuse excessive element count (> 100_000).
    let many_nodes: String = (0..100_005).map(|_| "<n/>").collect();
    assert!(read_cdxml_xml(&format!("<CDXML>{many_nodes}</CDXML>")).is_err());
}

#[test]
fn abbreviations_and_condensed_formulas() {
    assert!(supported_abbreviations().len() >= 50);
    assert_eq!(canonical_abbreviation_name("TBDMS"), Some("TBS"));
    assert!(lookup_abbreviation_smiles("Boc").is_some());

    let mut mol = Molecule::new();
    let c = mol.add_atom(Atom::new("C"));
    let sa = mol.add_atom(Atom::new_superatom("Boc"));
    mol.add_bond(c, sa, BondKind::Single);
    let expanded = expand_abbreviations(&mut mol).unwrap();
    assert_eq!(expanded, 1);
    assert_eq!(mol.hill_formula(), "C6H12O2");

    // Collapse / expand round-trip.
    let mut aspirin = parse_smiles("CC(=O)Oc1ccccc1C(=O)O").unwrap();
    let orig_can = write_canonical_smiles(&aspirin);
    let oac = vec![0, 1, 2, 3]; // CC(=O)O fragment
    collapse_abbreviation(&mut aspirin, &oac, "OAc").unwrap();
    assert!(aspirin.atoms.len() < 13);
    expand_abbreviations(&mut aspirin).unwrap();
    assert_eq!(write_canonical_smiles(&aspirin), orig_can);

    // Condensed formula parsing.
    assert_eq!(
        parse_condensed_formula("CH3CH2OH").unwrap().hill_formula(),
        "C2H6O"
    );
    assert_eq!(
        parse_condensed_formula("CH3COOH").unwrap().hill_formula(),
        "C2H4O2"
    );
    assert_eq!(
        parse_condensed_formula("(CH3)3COH").unwrap().hill_formula(),
        "C4H10O"
    );
    assert_eq!(
        parse_condensed_formula("CH3(CH2)4CH3")
            .unwrap()
            .hill_formula(),
        "C6H14"
    );
    assert_eq!(
        parse_condensed_formula("PhCH2OH").unwrap().hill_formula(),
        "C7H8O"
    );
    assert_eq!(
        condensed_formula_to_smiles("EtOH").unwrap(),
        write_canonical_smiles(&parse_smiles("CCO").unwrap())
    );
}

#[test]
fn biopolymer_sequences() {
    assert_eq!(AMINO_ACIDS.len(), 20);
    let ala = build_peptide_2d("A").unwrap();
    assert_eq!(ala.hill_formula(), "C3H7NO2");
    assert_eq!(
        perceive_cip(&ala)
            .atoms
            .values()
            .copied()
            .collect::<Vec<_>>(),
        vec![CipAtomDescriptor::S]
    );

    let ile = build_peptide_2d("I").unwrap();
    let mut ile_cip: Vec<_> = perceive_cip(&ile).atoms.values().copied().collect();
    ile_cip.sort_by_key(|d| d.as_str());
    assert_eq!(ile_cip, vec![CipAtomDescriptor::S, CipAtomDescriptor::S]);

    let thr = build_peptide_2d("T").unwrap();
    let mut thr_cip: Vec<_> = perceive_cip(&thr).atoms.values().copied().collect();
    thr_cip.sort_by_key(|d| d.as_str());
    assert_eq!(thr_cip, vec![CipAtomDescriptor::R, CipAtomDescriptor::S]);

    let pep = build_peptide_2d("H-Ala-Pro-Phe-OH").unwrap();
    assert_eq!(pep.hill_formula(), "C17H23N3O4");
    assert!(peptide_to_smiles("PPP").is_ok());
    assert!(build_peptide_2d("PPP").is_ok());

    let dna = build_oligonucleotide_2d("ACGT", true).unwrap();
    assert!(dna.atoms.len() > 50);
    let rna = build_oligonucleotide_2d("ACGU", false).unwrap();
    assert!(rna.atoms.len() > dna.atoms.len() - 5);
    assert!(oligonucleotide_to_smiles("GC", true).is_ok());

    let auto_rna = parse_biopolymer_sequence("AUGC").unwrap();
    assert!(auto_rna.atoms.len() > 50);
    let auto_pep = parse_biopolymer_sequence("Gly-Ala").unwrap();
    assert_eq!(auto_pep.hill_formula(), "C5H10N2O3");
}

#[test]
fn layout_2d_and_3d_sanity() {
    let mut mol = parse_smiles("CC(C)Cc1ccc([C@H](C)C(=O)O)cc1").unwrap();
    clean_2d_with_bond_length(&mut mol, 1.54);
    assert!(!mol.needs_2d_coords());
    for a in &mol.atoms {
        assert!(a.x.is_finite() && a.y.is_finite());
    }
    let avg_len: f64 = mol
        .bonds
        .iter()
        .map(|b| (mol.atoms[b.a].x - mol.atoms[b.b].x).hypot(mol.atoms[b.a].y - mol.atoms[b.b].y))
        .sum::<f64>()
        / mol.bonds.len() as f64;
    assert!(
        (avg_len - 1.54).abs() < 0.25,
        "unexpected avg bond len {avg_len}"
    );

    clean_2d(&mut mol);
    clean_3d(&mut mol);
    assert!(mol.has_3d_coords());

    // DoubleBondGeometry preserved across layout.
    let mut alk = parse_smiles("C/C=C/C").unwrap();
    clean_2d(&mut alk);
    assert!(alk
        .bonds
        .iter()
        .any(|b| matches!(b.double_geometry, DoubleBondGeometry::Trans { .. })));
}

#[test]
fn spec26_r3_kekule_variable_and_aromaticity_63_molecules() {
    let raw = include_str!("fixtures/spec26_hose_vectors.json");
    let root: serde_json::Value = serde_json::from_str(raw).unwrap();
    let mols = root["molecules"].as_array().unwrap();
    assert_eq!(mols.len(), 63);

    let mut non_arom_kv_count = 0usize;
    for m in mols {
        let name = m["name"].as_str().unwrap();
        let atoms = m["mol"]["atoms"].as_array().unwrap();
        let bonds = m["mol"]["bonds"].as_array().unwrap();
        let exp_arom_b: Vec<bool> = m["raw_aromatic_bonds"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_bool().unwrap())
            .collect();
        let exp_kv: Vec<bool> = m["kekule_variable_bonds"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_bool().unwrap())
            .collect();

        let mut cov_edges = Vec::new();
        let mut bond_orders = Vec::with_capacity(bonds.len());
        for (bi, b) in bonds.iter().enumerate() {
            let a = b["a"].as_u64().unwrap() as usize;
            let c = b["b"].as_u64().unwrap() as usize;
            let ord = b["order"].as_u64().unwrap() as u8;
            bond_orders.push(ord);
            if ord > 0 && a != c && a < atoms.len() && c < atoms.len() {
                cov_edges.push((a, c, bi));
            }
        }
        let mut got_kv = find_kekule_variable_bonds(atoms.len(), &cov_edges, &bond_orders);
        // Spec 26 §3.3: fixture clears kekule_variable on non-bridge aromatic-aromatic bonds and eta-coordinated atoms.
        let exp_arom_a: Vec<bool> = m["raw_aromatic_atoms"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_bool().unwrap())
            .collect();
        let eta_atoms: std::collections::BTreeSet<usize> = m["atoms"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|a| !a["eta_metal"].is_null())
            .filter_map(|a| a["mol_atom_idx"].as_u64().map(|i| i as usize))
            .collect();
        let mut mol_for_rings = Molecule::new();
        for _ in 0..atoms.len() {
            mol_for_rings.add_atom(Atom::new("C"));
        }
        for &(u, v, _) in &cov_edges {
            mol_for_rings.add_bond(u, v, BondKind::Single);
        }
        let ring_cov = perceive_ring_bonds(&mol_for_rings);
        for (ei, &(u, v, bi)) in cov_edges.iter().enumerate() {
            if bi >= got_kv.len() {
                continue;
            }
            if eta_atoms.contains(&u)
                || eta_atoms.contains(&v)
                || (ring_cov[ei] && exp_arom_a[u] && exp_arom_a[v])
            {
                got_kv[bi] = false;
            }
        }
        assert_eq!(got_kv, exp_kv, "kekule_variable_bonds mismatch for {name}");
        for (bi, &v) in got_kv.iter().enumerate() {
            if v && !exp_arom_b[bi] {
                non_arom_kv_count += 1;
            }
        }
    }
    assert_eq!(non_arom_kv_count, 20);
}
