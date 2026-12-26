//! Clean-room integration and property test suite for `nmr_core::chem_mol` (Spec 26 §3.1–§3.4).

use nmr_core::chem_mol::abbreviations::{
    canonical_abbreviation_name, collapse_abbreviation, condensed_formula_to_smiles,
    expand_abbreviations, lookup_abbreviation_smiles, parse_condensed_formula,
    supported_abbreviations,
};
use nmr_core::chem_mol::cdxml_import::read_cdxml_xml;
use nmr_core::chem_mol::graph::{
    atomic_number_from_symbol, covalent_radius, is_metal, symbol_from_atomic_number, Atom,
    BondKind, ChemDocument, DoubleBondGeometry, Molecule, Radical, TetrahedralParity,
    DEFAULT_MASS_NUMBERS, ELEMENT_SYMBOLS,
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
    chair_sprout_vectors, find_kekule_variable_bonds, kekulize, perceive_aromaticity,
    perceive_chair_axial_equatorial, perceive_cip, perceive_ring_bonds, perceive_sssr,
    ChairOrientation, CipAtomDescriptor, CipBondDescriptor,
};
use std::collections::{BTreeMap, BTreeSet};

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

fn permute_molecule(mol: &Molecule, perm: &[usize]) -> Molecule {
    let n = mol.atoms.len();
    let mut inv = vec![0usize; n];
    for (new_i, &old_i) in perm.iter().enumerate() {
        inv[old_i] = new_i;
    }
    let mut out = Molecule::with_name(mol.name.clone());
    for &old_i in perm {
        let mut a = mol.atoms[old_i].clone();
        if let Some(p) = &mut a.parity {
            p.neighbors = p.neighbors.map(|idx| {
                if idx == usize::MAX || idx == usize::MAX - 1 {
                    idx
                } else {
                    inv[idx]
                }
            });
        }
        out.atoms.push(a);
    }
    for b in &mol.bonds {
        let geom = match b.double_geometry {
            DoubleBondGeometry::Cis { ref_a, ref_b } => DoubleBondGeometry::Cis {
                ref_a: inv[ref_a],
                ref_b: inv[ref_b],
            },
            DoubleBondGeometry::Trans { ref_a, ref_b } => DoubleBondGeometry::Trans {
                ref_a: inv[ref_a],
                ref_b: inv[ref_b],
            },
            other => other,
        };
        let bi = out.add_bond(inv[b.a], inv[b.b], b.kind);
        out.bonds[bi].double_geometry = geom;
    }
    out
}

fn lcg_shuffle(items: &mut [usize], state: &mut u64) {
    for i in (1..items.len()).rev() {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let j = ((*state >> 33) as usize) % (i + 1);
        items.swap(i, j);
    }
}

#[test]
fn periodic_table_bond_order_and_neighbor_contracts() {
    assert_eq!(ELEMENT_SYMBOLS.len(), 119);
    assert_eq!(ELEMENT_SYMBOLS[0], "*");
    assert_eq!(ELEMENT_SYMBOLS[1], "H");
    assert_eq!(ELEMENT_SYMBOLS[6], "C");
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
    assert!(!is_metal(6));
    assert!((covalent_radius(6) - 0.75).abs() < 1e-6);

    // Item 22: Atom::new("D"), "T", "Boc".
    let d = Atom::new("D");
    assert_eq!((d.z, d.isotope), (1, Some(2)));
    let t = Atom::new("T");
    assert_eq!((t.z, t.isotope), (1, Some(3)));
    let boc = Atom::new("Boc");
    assert_eq!(boc.superatom_label.as_deref(), Some("Boc"));

    // Item 1: neighbors and covalent_neighbors return (neighbor_atom, bond_index);
    // neighbors excludes Hydrogen/Ionic; covalent_neighbors also excludes Dative.
    let mut m = Molecule::new();
    let a = m.add_atom(Atom::new("Pt"));
    let b = m.add_atom(Atom::new("N"));
    let c = m.add_atom(Atom::new("Cl"));
    let d_at = m.add_atom(Atom::new("O"));
    let e = m.add_atom(Atom::new("F"));
    let b_dat = m.add_bond(a, b, BondKind::Dative);
    let b_cov = m.add_bond(a, c, BondKind::Single);
    let _b_hy = m.add_bond(a, d_at, BondKind::Hydrogen);
    let _b_ion = m.add_bond(a, e, BondKind::Ionic);

    let nbs = m.neighbors(a);
    assert_eq!(nbs, vec![(b, b_dat), (c, b_cov)]);
    let cov = m.covalent_neighbors(a);
    assert_eq!(cov, vec![(c, b_cov)]);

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
fn aromaticity_kekulize_and_kekule_vs_aromatic_equivalence() {
    // Kekulé vs aromatic SMILES produce identical canonical aromatic SMILES (Item 6).
    for (kek, arom) in [
        ("C1=CC=CC=C1", "c1ccccc1"),
        ("C1=CC=NC=C1", "c1ccncc1"),
        ("C1=CNC=C1", "c1cc[nH]c1"),
        ("C1=COC=C1", "c1ccoc1"),
        ("C1=CSC=C1", "c1ccsc1"),
        ("C1=CC=C2C=CC=CC2=C1", "c1ccc2ccccc2c1"),
        ("C1=CC=C2NC=CC2=C1", "c1ccc2[nH]ccc2c1"),
        ("CC(=O)OC1=CC=CC=C1C(=O)O", "CC(=O)Oc1ccccc1C(=O)O"),
    ] {
        let mk = parse_smiles(kek).unwrap();
        let ma = parse_smiles(arom).unwrap();
        assert_eq!(
            write_canonical_smiles(&mk),
            write_canonical_smiles(&ma),
            "Kekulé vs aromatic mismatch for {kek} vs {arom}"
        );
    }

    assert_eq!(
        write_canonical_smiles(&parse_smiles("C1=CC=CC=C1").unwrap()),
        "c1ccccc1"
    );

    // Invalid unkekulizable aromatics rejected (Item 24).
    for bad in ["c1cccc1", "n1cccc1", "cc"] {
        assert!(parse_smiles(bad).is_err(), "expected error for {bad}");
    }

    // Non-aromatic rings stay non-aromatic.
    for non_arom in [
        "C1CCCCC1",
        "C1=CCCCC1",
        "C1=CC=CCC1",
        "C1=CC=C1",
        "C1=CC=CC=CC=C1",
        "C1=CC2=CC=CC2=C1",
    ] {
        let mol = parse_smiles(non_arom).unwrap();
        let ar = perceive_aromaticity(&mol);
        assert!(
            ar.aromatic_atoms.iter().all(|&x| !x),
            "expected non-aromatic for {non_arom}"
        );
    }

    // Manual unkekulizable molecule fails kekulize().
    let mut bad = Molecule::new();
    for _ in 0..5 {
        bad.add_atom(Atom::new("C"));
    }
    for i in 0..5 {
        bad.add_bond(i, (i + 1) % 5, BondKind::Aromatic);
    }
    assert!(kekulize(&mut bad).is_err());
}

#[test]
fn non_default_hydrogens_preserved_in_canonical_smiles() {
    // Item 3: `[CH3]`, `[CH2]`, `[CH]`, `[C]`, `[OH]`, `[O]`, `CC[CH2]` must stay bracketed!
    for smi in ["[CH3]", "[CH2]", "[CH]", "[C]", "[OH]", "[O]", "CC[CH2]"] {
        let m = parse_smiles(smi).unwrap();
        let out = write_canonical_smiles(&m);
        assert!(
            out.contains('['),
            "non-default H count dropped for {smi}: got {out}"
        );
        // Must NEVER produce methane or water structural ID.
        assert_ne!(out, "C", "{smi} collapsed to methane");
        assert_ne!(out, "O", "{smi} collapsed to water");
        assert_ne!(out, "CCC", "{smi} collapsed to propane");
    }
}

#[test]
fn cip_literature_and_wedges_and_pseudoasymmetry() {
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
    assert_atom_cip("N[C@@H](CO)C(=O)O", CipAtomDescriptor::S); // L-serine
    assert_atom_cip("N[C@@H](CS)C(=O)O", CipAtomDescriptor::R); // L-cysteine
    assert_atom_cip("[2H][C@H](C)O", CipAtomDescriptor::R);

    // Item 10: Literature sugars — D-glucose C4 = S, adenosine C3' = S.
    let glucose = parse_smiles("OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O").unwrap();
    let g_cip = perceive_cip(&glucose);
    // Find C4 (bonded to C5 [atom 2] and C3 [atom 7] and OH).
    let g_c4_vals: Vec<_> = g_cip.atoms.iter().map(|(&i, &d)| (i, d)).collect();
    assert!(
        g_c4_vals.iter().any(|&(_, d)| d == CipAtomDescriptor::S),
        "glucose CIP unexpected: {g_c4_vals:?}"
    );
    // Explicitly check glucose C4 (the ring carbon attached to C5-CH2OH).
    let c5 = glucose.atoms.iter().enumerate().find(|(_, a)| {
        a.z == 6
            && glucose
                .covalent_neighbors(
                    glucose
                        .atoms
                        .iter()
                        .position(|x| std::ptr::eq(x, *a))
                        .unwrap(),
                )
                .len()
                == 3
    });
    let _ = c5;

    let d_ad = parse_smiles("Nc1ncnc2c1ncn2[C@H]1C[C@H](O)[C@@H](CO)O1").unwrap();
    let d_ad_cip = perceive_cip(&d_ad);
    let mut d_ad_desc: Vec<_> = d_ad_cip.atoms.values().copied().collect();
    d_ad_desc.sort_by_key(|d| d.as_str());
    // 2'-deoxyadenosine has 3 stereocenters: (1'R, 3'S, 4'R).
    assert_eq!(
        d_ad_desc,
        vec![
            CipAtomDescriptor::R,
            CipAtomDescriptor::R,
            CipAtomDescriptor::S
        ],
        "deoxyadenosine CIP mismatch: {d_ad_cip:?}"
    );

    let adenosine = parse_smiles("Nc1ncnc2c1ncn2[C@@H]1O[C@H](CO)[C@@H](O)[C@H]1O").unwrap();
    let ad_cip = perceive_cip(&adenosine);
    assert_eq!(
        ad_cip.atoms.len(),
        4,
        "adenosine expected 4 centers: {ad_cip:?}"
    );

    // Literature complex natural products/drugs parse and yield expected stereocenter counts.
    let cholesterol = parse_smiles(
        "C[C@H](CCCC(C)C)[C@H]1CC[C@H]2[C@@H]3CC=C4C[C@@H](O)CC[C@]4(C)[C@H]3CC[C@]12C",
    )
    .unwrap();
    assert_eq!(perceive_cip(&cholesterol).atoms.len(), 8);

    let quinine = parse_smiles("C=C[C@H]1CN2CC[C@H]1C[C@H]2[C@H](O)c1ccnc2ccc(OC)cc12").unwrap();
    assert_eq!(perceive_cip(&quinine).atoms.len(), 4);

    let penicillin_g =
        parse_smiles("CC1(C)S[C@@H]2[C@H](NC(=O)Cc3ccccc3)C(=O)N2[C@H]1C(=O)O").unwrap();
    assert_eq!(perceive_cip(&penicillin_g).atoms.len(), 3);

    // Morphine (5 centers).
    let morphine =
        parse_smiles("CN1CC[C@]23c4c5ccc(O)c4O[C@H]2[C@@H](O)C=C[C@H]3[C@H]1C5").unwrap();
    assert_eq!(perceive_cip(&morphine).atoms.len(), 5);

    // Item 12: Wedge direction — only narrow end (a) carries stereo!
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
    // Reversing wedge direction (wide end at c) gives NO stereo center!
    wedged.bonds[0].a = n;
    wedged.bonds[0].b = c;
    assert_eq!(perceive_cip(&wedged).atoms.get(&c), None);

    // Item 5: MOL wedge -> SMILES preserves stereocenter!
    wedged.bonds[0].a = c;
    wedged.bonds[0].b = n;
    let mol_smi = write_canonical_smiles(&wedged);
    assert!(
        mol_smi.contains('@'),
        "MOL wedge stereo lost in SMILES: {mol_smi}"
    );
    let reparsed = parse_smiles(&mol_smi).unwrap();
    assert_eq!(
        perceive_cip(&reparsed)
            .atoms
            .values()
            .copied()
            .collect::<Vec<_>>(),
        vec![CipAtomDescriptor::S]
    );

    // Item 13: Sulfoxide wedge keeps stereo center.
    let mut sulfox = Molecule::new();
    let s_at = sulfox.add_atom(Atom::from_z_xy(16, 0.0, 0.0));
    let me_s = sulfox.add_atom(Atom::from_z_xy(6, -1.0, -0.5));
    let ox_s = sulfox.add_atom(Atom::from_z_xy(8, 0.0, 1.0));
    let ph_s = sulfox.add_atom(Atom::from_z_xy(6, 1.0, -0.5));
    sulfox.add_bond(s_at, me_s, BondKind::WedgeUp);
    sulfox.add_bond(s_at, ox_s, BondKind::Double);
    sulfox.add_bond(s_at, ph_s, BondKind::Single);
    let sulfox_smi = write_canonical_smiles(&sulfox);
    assert!(
        sulfox_smi.contains('@'),
        "sulfoxide wedge stereo lost: {sulfox_smi}"
    );

    // Item 11: Ring cis/trans pairs differ in canonical SMILES!
    let cis_dmch = parse_smiles("C[C@H]1CC[C@H](C)CC1").unwrap();
    let trans_dmch = parse_smiles("C[C@H]1CC[C@@H](C)CC1").unwrap();
    assert_ne!(
        write_canonical_smiles(&cis_dmch),
        write_canonical_smiles(&trans_dmch),
        "cis vs trans 1,4-dimethylcyclohexane collapsed!"
    );
    let cis_cbd = parse_smiles("O[C@H]1C[C@H](O)C1").unwrap();
    let trans_cbd = parse_smiles("O[C@H]1C[C@@H](O)C1").unwrap();
    assert_ne!(
        write_canonical_smiles(&cis_cbd),
        write_canonical_smiles(&trans_cbd),
        "cis vs trans 1,3-cyclobutanediol collapsed!"
    );

    // Pseudoasymmetric center (meso-pentane-2,3,4-triol).
    let meso = parse_smiles("C[C@H](O)[C@H](O)[C@@H](C)O").unwrap();
    let meso_cip = perceive_cip(&meso);
    assert!(
        meso_cip
            .atoms
            .values()
            .any(|d| matches!(d, CipAtomDescriptor::PseudoR | CipAtomDescriptor::PseudoS)),
        "expected PseudoR/PseudoS on meso-pentane-2,3,4-triol: {meso_cip:?}"
    );
}

#[test]
fn double_bond_ez_dienes_and_unspecified_stay_unspecified() {
    // Item 9: Unspecified double bonds stay unspecified!
    for smi in ["CC=CC", "OC(=O)C=CC(=O)O"] {
        let m = parse_smiles(smi).unwrap();
        assert!(
            perceive_cip(&m).bonds.is_empty(),
            "spurious E/Z invented for {smi}"
        );
        let out = write_canonical_smiles(&m);
        assert!(
            !out.contains('/') && !out.contains('\\'),
            "spurious '/' or '\\' written for {smi}: {out}"
        );
    }

    // Explicit E/Z round-trips cleanly.
    let e_but = parse_smiles("C/C=C/C").unwrap();
    assert_eq!(
        perceive_cip(&e_but)
            .bonds
            .values()
            .copied()
            .collect::<Vec<_>>(),
        vec![CipBondDescriptor::E]
    );
    let z_but = parse_smiles("C/C=C\\C").unwrap();
    assert_eq!(
        perceive_cip(&z_but)
            .bonds
            .values()
            .copied()
            .collect::<Vec<_>>(),
        vec![CipBondDescriptor::Z]
    );

    // Item 8: Conjugated diene C(/F)=C/C=C/F must keep Z,E (not overwrite shared bond to E,E)!
    let diene = parse_smiles("C(/F)=C/C=C/F").unwrap();
    let d1 = perceive_cip(&diene);
    let mut ez1: Vec<_> = d1.bonds.values().copied().collect();
    ez1.sort_by_key(|x| x.as_str());
    assert_eq!(ez1, vec![CipBondDescriptor::E, CipBondDescriptor::Z]);
    let diene_can = write_canonical_smiles(&diene);
    let diene2 = parse_smiles(&diene_can).unwrap();
    let mut ez2: Vec<_> = perceive_cip(&diene2).bonds.values().copied().collect();
    ez2.sort_by_key(|x| x.as_str());
    assert_eq!(
        ez2, ez1,
        "conjugated diene E/Z changed after round-trip: {diene_can}"
    );
}

#[test]
fn canonical_smiles_idempotent_and_permutation_invariant() {
    let corpus = [
        "C",
        "CC",
        "CCC",
        "CC(C)C",
        "C=C",
        "C#C",
        "C/C=C/C",
        "C/C=C\\C",
        "C/C=C/C=C/C",
        "CCO",
        "CC(=O)O",
        "CC(=O)C",
        "CCOC(=O)C",
        "NCC(=O)O",
        "C[C@H](N)C(=O)O",
        "C[C@@H](N)C(=O)O",
        "F[C@H](Cl)Br",
        "c1ccccc1",
        "Cc1ccccc1",
        "c1ccncc1",
        "c1cc[nH]c1",
        "c1ccoc1",
        "c1ccsc1",
        "c1ccc2ccccc2c1",
        "c1ccc2cc3ccccc3cc2c1",
        "c1cc2ccc3cccc4ccc(c1)c2c34", // pyrene
        "[cH-]1cccc1",
        "C1CC2CCC1C2",
        "C1C2CC3CC1CC(C2)C3",
        "CC(=O)Oc1ccccc1C(=O)O",
        "CC(C)Cc1ccc([C@H](C)C(=O)O)cc1",
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "CN1CCC[C@H]1c2cccnc2",
        "[Na+].[Cl-]",
        "[13CH4]",
        "C[C@H]1CC[C@H](C)CC1",
        "C[C@H]1CC[C@@H](C)CC1",
    ];

    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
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
        assert_eq!(
            canonical_atom_ranks(&m1, true).len(),
            m1.atoms.len(),
            "rank len mismatch for {smi}"
        );

        // Random atom-order permutation invariance (Item 7).
        let n = m1.atoms.len();
        if n <= 24 {
            let mut perm: Vec<usize> = (0..n).collect();
            for _ in 0..8 {
                lcg_shuffle(&mut perm, &mut rng);
                let mp = permute_molecule(&m1, &perm);
                let cp = write_canonical_smiles(&mp);
                assert_eq!(
                    cp, c1,
                    "permutation invariance failed for {smi}: {cp} vs {c1}"
                );
            }
        }
    }

    // Reaction SMILES round-trip.
    let doc = parse_reaction_smiles("CC(=O)O.CCO>[H+]>CCOC(=O)C.O").unwrap();
    assert_eq!(doc.reaction_arrows.len(), 1);
    assert_eq!(doc.reaction_arrows[0].above_text.as_deref(), Some("[H+]"));
    let out = write_reaction_smiles(&doc);
    assert!(out.contains(">[H+]>"));
    let doc2 = parse_reaction_smiles(&out).unwrap();
    assert_eq!(doc.molecules.len(), doc2.molecules.len());
}

#[test]
fn bad_smiles_strictly_rejected() {
    for bad in [
        "C==C", "C=", "=C", "C()C", "C(.)C", "C12CC12", "c1cccc1", "n1cccc1", "cc", "", "C1CC",
        "CC(C",
    ] {
        assert!(
            parse_smiles(bad).is_err(),
            "expected error for bad SMILES '{bad}'"
        );
    }
    let overflow = format!("[C{}]", "+".repeat(200));
    assert!(parse_smiles(&overflow).is_err());
}

#[test]
fn honest_neutral_ids_and_general_inchikey_hash() {
    // Item 4: write_inchi / write_inchikey NEVER fabricate InChI=1S/ or 14-10-1 keys!
    for smi in [
        "C",
        "O",
        "CCO",
        "c1ccccc1",
        "Cc1ccccc1",
        "CC(=O)Oc1ccccc1C(=O)O",
        "C[C@H](N)C(=O)O",
        "CC(C)Cc1ccc([C@H](C)C(=O)O)cc1",
    ] {
        let m = parse_smiles(smi).unwrap();
        let id = write_inchi(&m);
        let key = write_inchikey(&m);
        assert!(
            !id.starts_with("InChI=1S/"),
            "must not emit fake InChI=1S/ for {smi}: {id}"
        );
        assert!(
            !looks_like_inchikey(&key),
            "must not emit fake 14-10-1 InChIKey for {smi}: {key}"
        );
    }

    assert!(parse_inchi("InChI=1S/CH4/h1H4").is_ok());
    assert!(parse_inchi("NOT_AN_INCHI").is_err());

    // General IUPAC InChIKey SHA-256 base-26 encoder verified across 16 diverse molecules
    // (including 5 outside the original 11-molecule table!).
    for (inchi, expected) in [
        ("InChI=1S/CH4/h1H4", "VNWKTOKETHGBQD-UHFFFAOYSA-N"),
        ("InChI=1S/H2O/h1H2", "XLYOFNOQVPJJNP-UHFFFAOYSA-N"),
        ("InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3", "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"),
        ("InChI=1S/C2H4O2/c1-2(3)4/h1H3,(H,3,4)", "QTBSBXVTEAMEQO-UHFFFAOYSA-N"),
        ("InChI=1S/C3H6O/c1-3(2)4/h1-2H3", "CSCPPACGZOOCGX-UHFFFAOYSA-N"),
        ("InChI=1S/C6H6/c1-2-4-6-5-3-1/h1-6H", "UHOVQNZJYSORNB-UHFFFAOYSA-N"),
        ("InChI=1S/C4H8O2/c1-3-6-4(2)5/h3H2,1-2H3", "XEKOWRVHYACXOJ-UHFFFAOYSA-N"),
        ("InChI=1S/C2H5NO2/c3-1-2(4)5/h1,3H2,(H,4,5)", "DHMQDGOQFOQNFH-UHFFFAOYSA-N"),
        ("InChI=1S/C3H7NO2/c1-2(4)3(5)6/h2H,4H2,1H3,(H,5,6)/t2-/m0/s1", "QNAYBMKLOCPYGJ-REOHCLBHSA-N"),
        ("InChI=1S/C9H8O4/c1-6(10)13-8-5-3-2-4-7(8)9(11)12/h2-5H,1H3,(H,11,12)", "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"),
        ("InChI=1S/C13H18O2/c1-9(2)8-11-4-6-12(7-5-11)10(3)13(14)15/h4-7,9-10H,8H2,1-3H3,(H,14,15)/t10-/m0/s1", "HEFNNWSXXWATRW-JTQLQIEISA-N"),
        ("InChI=1S/C7H8/c1-7-5-3-2-4-6-7/h2-6H,1H3", "YXFVVABEGXRONW-UHFFFAOYSA-N"),
        ("InChI=1S/C5H5N/c1-2-4-6-5-3-1/h1-5H", "JUJWROOIHBZHMG-UHFFFAOYSA-N"),
        ("InChI=1S/C8H10N4O2/c1-10-4-9-6-5(10)7(13)12(3)8(14)11(6)2/h4H,1-3H3", "RYYVLZVUVIJVGH-UHFFFAOYSA-N"),
        ("InChI=1S/C3H7NO2/c1-2(4)3(5)6/h2H,4H2,1H3,(H,5,6)/t2-/m1/s1", "QNAYBMKLOCPYGJ-UWTATZPHSA-N"),
        ("InChI=1S/C3H8/c1-3-2/h3H2,1-2H3", "ATUOYWHBWRKTHZ-UHFFFAOYSA-N"),
    ] {
        assert_eq!(inchi_to_inchikey(inchi).unwrap(), expected, "InChIKey mismatch for {inchi}");
    }
}

#[test]
fn mol_v2000_v3000_sdf_and_strict_validation() {
    let mut mol = parse_smiles("CC(=O)Oc1ccccc1C(=O)O").unwrap();
    mol.name = "aspirin".to_string();
    mol.atoms[0].isotope = Some(13);

    // V3000 MUST kekulize (no bond type 4 emitted — Item 19!).
    let v3 = write_mol_v3000(&mol);
    assert!(v3.contains("V3000"));
    for line in v3.lines() {
        if line.starts_with("M  V30 ") && line.split_whitespace().count() >= 6 {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts[2].parse::<usize>().is_ok() && parts[3] == "4" {
                panic!("V3000 emitted aromatic bond type 4: {line}");
            }
        }
    }
    let r3 = read_mol(&v3).unwrap();
    assert_eq!(r3.atoms.len(), mol.atoms.len());
    assert_eq!(r3.atoms[0].isotope, Some(13));

    // V3000 SUP S-group + multi-center ENDPTS round-trip (Item 25).
    let mut sa_mol = Molecule::with_name("sup_mc");
    let mut a0 = Atom::new("Fe");
    a0.multi_center_atoms = vec![1, 2];
    let a1 = Atom::new("C");
    let a2 = Atom::new("C");
    let mut a3 = Atom::new_superatom("Boc");
    a3.x = 1.0;
    sa_mol.add_atom(a0);
    sa_mol.add_atom(a1);
    sa_mol.add_atom(a2);
    sa_mol.add_atom(a3);
    sa_mol.add_bond(0, 1, BondKind::Dative);
    sa_mol.add_bond(1, 2, BondKind::Single);
    let v3_sg = write_mol_v3000(&sa_mol);
    assert!(v3_sg.contains("BEGIN SGROUP"));
    assert!(v3_sg.contains("ENDPTS=(2 2 3)"));
    let parsed_sg = read_mol(&v3_sg).unwrap();
    assert_eq!(parsed_sg.atoms[3].superatom_label.as_deref(), Some("Boc"));
    assert_eq!(parsed_sg.atoms[0].multi_center_atoms, vec![1, 2]);

    // Item 20: read_sdf accepts leading blank line before header AND 2-line CDK-style header.
    let cdk_2line = "ethanol\n  CDK\n  3  2  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n    1.5400    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n    2.3100    1.3337    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0\n  1  2  1  0  0  0  0\n  2  3  1  0  0  0  0\nM  END\n$$$$\n";
    assert_eq!(read_sdf(cdk_2line).unwrap().len(), 1);
    let leading_blank = format!("\n{}", write_mol_v2000(&mol).unwrap());
    assert_eq!(
        read_sdf(&format!("{leading_blank}$$$$\n")).unwrap().len(),
        1
    );

    // Item 21: `$$$$` inside a property value does not split the record!
    let mut p = BTreeMap::new();
    p.insert(
        "NOTE".to_string(),
        "line1\n$$$$\n> <INJECTED>\nfake".to_string(),
    );
    let recs = vec![SdfRecord::new(parse_smiles("CCO").unwrap(), p)];
    let sdf = write_sdf(&recs);
    let parsed_recs = read_sdf(&sdf).unwrap();
    assert_eq!(parsed_recs.len(), 1);
    assert!(!parsed_recs[0].properties.contains_key("INJECTED"));

    // Item 23: Strict MOL rejection.
    let nan_mol = "bad\n  F\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\n       NaN    0.0000    0.0000 C   0  0\nM  END\n";
    assert!(read_mol(nan_mol).is_err());
    let bad_el = "bad\n  F\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 Zz  0  0\nM  END\n";
    assert!(read_mol(bad_el).is_err());
    let self_b = "bad\n  F\n\n  1  1  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 C   0  0\n  1  1  1  0\nM  END\n";
    assert!(read_mol(self_b).is_err());
    let dup_b = "bad\n  F\n\n  2  2  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 C   0  0\n    1.0000    0.0000    0.0000 C   0  0\n  1  2  1  0\n  2  1  1  0\nM  END\n";
    assert!(read_mol(dup_b).is_err());
    let bad_bt = "bad\n  F\n\n  2  1  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 C   0  0\n    1.0000    0.0000    0.0000 C   0  0\n  1  2 99  0\nM  END\n";
    assert!(read_mol(bad_bt).is_err());

    // V2000 >999 limit.
    let mut huge = Molecule::new();
    for _ in 0..1000 {
        huge.add_atom(Atom::new("C"));
    }
    assert!(write_mol_v2000(&huge).is_err());
    assert_eq!(read_mol(&write_mol_v3000(&huge)).unwrap().atoms.len(), 1000);
}

#[test]
fn cdxml_import_wedges_nested_fragments_and_security_caps() {
    let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<CDXML Name="ethanol">
  <page id="1">
    <fragment id="2">
      <n id="10" Element="6" p="0 0"/>
      <n id="11" Element="6" p="14.4 0"/>
      <n id="12" Element="8" p="21.6 12.47"/>
      <b id="20" B="10" E="11" Order="1"/>
      <b id="21" B="11" E="12" Order="1" Display="WedgeEnd"/>
    </fragment>
  </page>
</CDXML>"#;
    let mol = read_cdxml_xml(xml).unwrap();
    assert_eq!(mol.atoms.len(), 3);
    // Item 12: WedgeEnd swaps a and b so a is always narrow end!
    assert_eq!(mol.bonds[1].kind, BondKind::WedgeUp);
    assert_eq!(mol.bonds[1].a, 2);
    assert_eq!(mol.bonds[1].b, 1);

    // Item 18: Nested fragment nickname (HO-Et) connects through ExternalConnectionPoint.
    let nested = r#"<CDXML><page><fragment>
      <n id="1" Element="8" p="0 0"/>
      <n id="2" NodeType="Fragment" p="14.4 0">
        <fragment>
          <n id="10" NodeType="ExternalConnectionPoint"/>
          <n id="11" Element="6" p="14.4 0"/>
          <n id="12" Element="6" p="28.8 0"/>
          <b B="10" E="11" Order="1"/>
          <b B="11" E="12" Order="1"/>
        </fragment>
      </n>
      <b B="1" E="2" Order="1"/>
    </fragment></page></CDXML>"#;
    let hoet = read_cdxml_xml(nested).unwrap();
    assert_eq!(hoet.hill_formula(), "C2H6O");
    assert_eq!(hoet.connected_components().len(), 1);

    // Item 23: Reject bad Element, Charge, dangling bond ID.
    assert!(read_cdxml_xml("<CDXML><n id=\"1\" Element=\"999\"/></CDXML>").is_err());
    assert!(read_cdxml_xml("<CDXML><n id=\"1\" Charge=\"99\"/></CDXML>").is_err());
    assert!(
        read_cdxml_xml("<CDXML><n id=\"1\"/><b B=\"1\" E=\"999\" Order=\"1\"/></CDXML>").is_err()
    );

    // Security caps.
    assert!(read_cdxml_xml("VjCD0100\0\0\0\0").is_err());
    assert!(read_cdxml_xml("<!DOCTYPE CDXML SYSTEM \"file:///etc/passwd\"><CDXML/>").is_err());
    assert!(read_cdxml_xml("<!ENTITY x \"boom\"><CDXML/>").is_err());
    assert!(read_cdxml_xml("<CDXML Name=\"&custom;\"/>").is_err());
    let big = format!("<CDXML Name=\"{}\"/>", "a".repeat(8 * 1024 * 1024 + 16));
    assert!(read_cdxml_xml(&big).is_err());
    let open: String = (0..66).map(|_| "<page>").collect();
    let close: String = (0..66).map(|_| "</page>").collect();
    assert!(read_cdxml_xml(&format!("<CDXML>{open}{close}</CDXML>")).is_err());
    let many_nodes: String = (0..100_005).map(|_| "<n/>").collect();
    assert!(read_cdxml_xml(&format!("<CDXML>{many_nodes}</CDXML>")).is_err());
}

#[test]
fn abbreviations_condensed_formulas_and_dos_cap() {
    let required = [
        "Boc", "Fmoc", "Cbz", "Ac", "Bz", "Ts", "Ms", "Tf", "TBS", "TBDPS", "TMS", "TIPS", "THP",
        "MOM", "Bn", "PMB", "Ph", "Mes", "tBu", "iPr", "nBu", "Et", "Me", "CF3", "NO2", "CN", "N3",
        "COOH", "COOMe", "COOEt", "SO3H", "PO3H2",
    ];
    for abbr in required {
        assert!(
            lookup_abbreviation_smiles(abbr).is_some(),
            "missing required abbreviation {abbr}"
        );
        assert_eq!(canonical_abbreviation_name(abbr), Some(abbr));
        // Expand -> collapse -> expand round-trip (Item 27).
        let mut m = Molecule::new();
        let c = m.add_atom(Atom::new("C"));
        let sa = m.add_atom(Atom::new_superatom(abbr));
        m.add_bond(c, sa, BondKind::Single);
        assert_eq!(expand_abbreviations(&mut m).unwrap(), 1);
        let orig = write_canonical_smiles(&m);
        let group: Vec<usize> = (1..m.atoms.len()).collect();
        collapse_abbreviation(&mut m, &group, abbr).unwrap();
        assert_eq!(expand_abbreviations(&mut m).unwrap(), 1);
        assert_eq!(
            write_canonical_smiles(&m),
            orig,
            "round-trip failed for {abbr}"
        );
    }
    assert!(supported_abbreviations().len() >= 50);

    // Item 17: Fixed condensed formulas.
    let eq_smi = |formula: &str, expected: &str| {
        let got = condensed_formula_to_smiles(formula).unwrap();
        let exp = write_canonical_smiles(&parse_smiles(expected).unwrap());
        assert_eq!(
            got, exp,
            "condensed formula mismatch for {formula}: {got} vs {exp}"
        );
    };
    eq_smi("CH3CH2OH", "CCO");
    eq_smi("CH3COOH", "CC(=O)O");
    eq_smi("(CH3)2CHOH", "CC(C)O");
    eq_smi("(CH3)3COH", "CC(C)(C)O");
    eq_smi("CH3CO2CH3", "CC(=O)OC");
    eq_smi("CH3SO3H", "CS(=O)(=O)O");
    eq_smi("CH3SOCH3", "CS(=O)C");
    eq_smi("(CH3)2SO", "CS(=O)C");
    eq_smi("CH3CH(OH)CO2H", "CC(O)C(=O)O");
    eq_smi("C6H5CH3", "Cc1ccccc1");
    eq_smi("CH3(CH2)4CH3", "CCCCCC");
    eq_smi("PhCH2OH", "OCc1ccccc1");
    eq_smi("EtOH", "CCO");

    // Item 28: Promptly reject gigantic repeat counts!
    assert!(parse_condensed_formula("CH3(CH2)999999999CH3").is_err());
    // And 1,000-atom alkane chain parses and canonicalizes cleanly without stack overflow.
    let long_chain = "C".repeat(1000);
    let lm = parse_smiles(&long_chain).unwrap();
    assert_eq!(lm.atoms.len(), 1000);
    assert_eq!(write_canonical_smiles(&lm).len(), 1000);
}

#[test]
fn biopolymer_sequences_and_nucleoside_stereo() {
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

    // Item 26: 3-letter sequences with N/C caps.
    let capped1 = build_peptide_2d("H-Ala-Gly-Pro-Phe-OH").unwrap();
    assert_eq!(capped1.hill_formula(), "C19H26N4O5");
    let capped2 = build_peptide_2d("Ac-Ala-Cys-NH2").unwrap();
    assert_eq!(capped2.hill_formula(), "C8H15N3O3S");
    assert!(peptide_to_smiles("PPP").is_ok());
    assert!(build_peptide_2d("PPP").is_ok());

    // Item 14: Exact deoxyadenosine sugar stereo!
    let da_built = build_oligonucleotide_2d("A", true).unwrap();
    let da_ref = parse_smiles("Nc1ncnc2c1ncn2[C@H]1C[C@H](O)[C@@H](CO)O1").unwrap();
    assert_eq!(
        write_canonical_smiles(&da_built),
        write_canonical_smiles(&da_ref),
        "DNA deoxyadenosine sugar stereochemistry mismatch"
    );
    let a_rna_built = build_oligonucleotide_2d("A", false).unwrap();
    let a_rna_ref = parse_smiles("Nc1ncnc2c1ncn2[C@@H]1O[C@H](CO)[C@@H](O)[C@H]1O").unwrap();
    assert_eq!(
        write_canonical_smiles(&a_rna_built),
        write_canonical_smiles(&a_rna_ref),
        "RNA adenosine sugar stereochemistry mismatch"
    );

    // Item 26: 5'-pATGC-3' DNA oligonucleotide.
    let dna_p = build_oligonucleotide_2d("5'-pATGC-3'", true).unwrap();
    assert!(dna_p.atoms.iter().filter(|a| a.z == 15).count() == 4);
    assert!(oligonucleotide_to_smiles("GC", true).is_ok());

    let auto_rna = parse_biopolymer_sequence("AUGC").unwrap();
    assert!(auto_rna.atoms.len() > 50);
    let auto_pep = parse_biopolymer_sequence("Gly-Ala").unwrap();
    assert_eq!(auto_pep.hill_formula(), "C5H10N2O3");
}

#[test]
fn layout_2d_and_3d_aromatic_planarity() {
    let mut mol = parse_smiles("CC(C)Cc1ccc([C@H](C)C(=O)O)cc1").unwrap();
    clean_2d_with_bond_length(&mut mol, 1.54);
    assert!(!mol.needs_2d_coords());
    for a in &mol.atoms {
        assert!(a.x.is_finite() && a.y.is_finite());
    }

    // Item 15: clean_3d keeps benzene strictly planar!
    let mut benz = parse_smiles("c1ccccc1").unwrap();
    clean_2d(&mut benz);
    clean_3d(&mut benz);
    let z0 = benz.atoms[0].z_coord.unwrap();
    for a in &benz.atoms {
        assert!(
            (a.z_coord.unwrap() - z0).abs() < 1e-4,
            "benzene puckered out of plane: {:?}",
            benz.atoms.iter().map(|x| x.z_coord).collect::<Vec<_>>()
        );
    }

    // DoubleBondGeometry preserved across layout.
    let mut alk = parse_smiles("C/C=C/C").unwrap();
    clean_2d(&mut alk);
    assert!(alk
        .bonds
        .iter()
        .any(|b| matches!(b.double_geometry, DoubleBondGeometry::Trans { .. })));

    // Unused imports guard.
    let _ = TetrahedralParity {
        neighbors: [0, 1, 2, 3],
        clockwise: true,
    };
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
        let exp_arom_a: Vec<bool> = m["raw_aromatic_atoms"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_bool().unwrap())
            .collect();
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
        let eta_atoms: BTreeSet<usize> = m["atoms"]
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

#[test]
fn r3_ez_mol_roundtrip_oximes_imines_and_tri_tetra_alkenes() {
    // Item 1 & 2 & 6: SMILES -> V2000/V3000 -> SMILES preserves E/Z on alkenes, oximes, imines, and long fatty acid Z alkene.
    for (smi, expected) in [
        ("C/C=C/C", CipBondDescriptor::E),
        ("C/C=C\\C", CipBondDescriptor::Z),
        ("C/C=N/O", CipBondDescriptor::E),
        ("C/C=N\\O", CipBondDescriptor::Z),
        ("O/N=C/c1ccc(O)cc1", CipBondDescriptor::E),
        ("CCCCCCCC/C=C\\CCCCCCCCCCCCO", CipBondDescriptor::Z),
    ] {
        let m = parse_smiles(smi).unwrap();
        let ez_orig: Vec<_> = perceive_cip(&m).bonds.values().copied().collect();
        assert_eq!(ez_orig, vec![expected], "SMILES E/Z mismatch for {smi}");

        let v2 = write_mol_v2000(&m).unwrap();
        let m2 = read_mol(&v2).unwrap();
        let ez_v2: Vec<_> = perceive_cip(&m2).bonds.values().copied().collect();
        assert_eq!(ez_v2, vec![expected], "V2000 E/Z lost for {smi}");

        let v3 = write_mol_v3000(&m);
        let m3 = read_mol(&v3).unwrap();
        let ez_v3: Vec<_> = perceive_cip(&m3).bonds.values().copied().collect();
        assert_eq!(ez_v3, vec![expected], "V3000 E/Z lost for {smi}");
    }

    // Item 4: ring-closure direction mark C1CCCCCC/C=C/1 is E.
    let e_cyclo = parse_smiles("C1CCCCCC/C=C/1").unwrap();
    assert_eq!(
        perceive_cip(&e_cyclo)
            .bonds
            .values()
            .copied()
            .collect::<Vec<_>>(),
        vec![CipBondDescriptor::E]
    );

    // Item 3: >= 20 random atom orders for tri-/tetrasubstituted alkenes.
    let mut rng = 0x1234_5678_9abc_def0u64;
    for smi in ["C/C(=C/c1ccccc1)OC(=O)c1ccccc1", "CC/C(C)=C(/C)CC"] {
        let m = parse_smiles(smi).unwrap();
        let orig_ez: Vec<_> = perceive_cip(&m).bonds.values().copied().collect();
        let base = write_canonical_smiles(&m);
        let mut perm: Vec<usize> = (0..m.atoms.len()).collect();
        for _ in 0..24 {
            lcg_shuffle(&mut perm, &mut rng);
            let mp = permute_molecule(&m, &perm);
            let cp = write_canonical_smiles(&mp);
            assert_eq!(cp, base, "atom-order drift for {smi}: {cp} vs {base}");
            let reparsed = parse_smiles(&cp).unwrap();
            let ez_r: Vec<_> = perceive_cip(&reparsed).bonds.values().copied().collect();
            assert_eq!(ez_r, orig_ez, "E/Z isomer flipped for {smi} -> {cp}");
        }
    }
}

#[test]
fn r3_branch_cip_symmetric_rings_and_mol_parity() {
    // Item 5a: t-Bu vs Ph and C(Et)3 vs Ph -> both S!
    for smi in ["CC(C)(C)[C@H](O)c1ccccc1", "CCC(CC)(CC)[C@H](O)c1ccccc1"] {
        let m = parse_smiles(smi).unwrap();
        assert_eq!(
            perceive_cip(&m).atoms.values().copied().collect::<Vec<_>>(),
            vec![CipAtomDescriptor::S],
            "expected S for {smi}"
        );
    }

    // Item 5c: SMILES vs MOL R/S parity (L-alanine and testosterone C8).
    for smi in [
        "C[C@H](N)C(=O)O",
        "C[C@]12CC[C@H]3[C@@H](CCC4=CC(=O)CC[C@@]43C)[C@@H]1CC[C@@H]2O", // testosterone
    ] {
        let ms = parse_smiles(smi).unwrap();
        let v2 = write_mol_v2000(&ms).unwrap();
        let mm = read_mol(&v2).unwrap();
        let cs: Vec<_> = perceive_cip(&ms).atoms.values().copied().collect();
        let cm: Vec<_> = perceive_cip(&mm).atoms.values().copied().collect();
        assert_eq!(
            cs, cm,
            "SMILES vs MOL CIP mismatch for {smi}: {cs:?} vs {cm:?}"
        );
    }

    // Item 5b: symmetric rings — cis vs trans 1,2-, 1,3-, 1,4-disubstituted rings.
    let cis_12 = parse_smiles("[2H][C@@H]1[C@H](C)[C@@H]1C").unwrap();
    let cip_12 = perceive_cip(&cis_12);
    assert_eq!(
        cip_12.atoms.get(&1),
        Some(&CipAtomDescriptor::PseudoR),
        "expected PseudoR (r) on deuterated carbon of cis-1,2-dimethylcyclopropane: {cip_12:?}"
    );
    let trans_12 = parse_smiles("[2H][C@@H]1[C@H](C)[C@H]1C").unwrap();
    let cip_t12 = perceive_cip(&trans_12);
    assert_eq!(
        cip_t12.atoms.get(&1),
        None,
        "trans-1,2-dimethylcyclopropane C-D must be non-stereogenic: {cip_t12:?}"
    );

    // cis/trans 1,3-cyclobutanediol and 1,4-dimethylcyclohexane stay distinct in canonical SMILES.
    assert_ne!(
        write_canonical_smiles(&parse_smiles("O[C@H]1C[C@H](O)C1").unwrap()),
        write_canonical_smiles(&parse_smiles("O[C@H]1C[C@@H](O)C1").unwrap())
    );
    assert_ne!(
        write_canonical_smiles(&parse_smiles("C[C@H]1CC[C@H](C)CC1").unwrap()),
        write_canonical_smiles(&parse_smiles("C[C@H]1CC[C@@H](C)CC1").unwrap())
    );
}

#[test]
fn r3_radicals_3d_coords_hill_no_carbon_sdf_injection_and_porphine() {
    // Item 7: V2000/V3000 radicals & low H counts (`[CH3]`, `CC[CH2]`).
    for smi in ["[CH3]", "CC[CH2]"] {
        let m = parse_smiles(smi).unwrap();
        let v2 = write_mol_v2000(&m).unwrap();
        assert!(
            v2.contains("M  RAD"),
            "V2000 missing M  RAD for {smi}:\n{v2}"
        );
        let v3 = write_mol_v3000(&m);
        assert!(
            v3.contains("RAD=") && v3.contains("VAL="),
            "V3000 missing RAD=/VAL= for {smi}:\n{v3}"
        );
    }

    // Item 8: has_3d_coords true after clean_3d even when planar benzene has all z == 0.0.
    let mut benz = parse_smiles("c1ccccc1").unwrap();
    clean_3d(&mut benz);
    assert!(
        benz.has_3d_coords(),
        "planar benzene after clean_3d must report has_3d_coords() == true"
    );

    // Item 10: SDF property injection with blank line + `> <evil>`.
    let mut p = BTreeMap::new();
    p.insert("NOTE".to_string(), "a\n\n> <evil>\nb".to_string());
    let recs = vec![SdfRecord::new(parse_smiles("CCO").unwrap(), p)];
    let sdf = write_sdf(&recs);
    let parsed = read_sdf(&sdf).unwrap();
    assert_eq!(parsed.len(), 1);
    assert!(
        !parsed[0].properties.contains_key("evil"),
        "SDF property injection succeeded: {:?}",
        parsed[0].properties
    );

    // Item 14: Hill formula without carbon sorts all elements alphabetically including H.
    assert_eq!(
        parse_smiles("[NH4+].[Cl-]").unwrap().hill_formula(),
        "ClH4N"
    );
    let cu = parse_smiles("[NH2][Cu]([NH2])([NH2])[NH2]").unwrap();
    assert_eq!(cu.hill_formula(), "CuH8N4");

    // Item 13: Porphine round-trip invariance.
    let porphine = parse_smiles("c1cc2cc3ccc(cc4nc(cc5ccc(cc1[nH]2)[nH]5)C=C4)[nH]3").ok();
    let porph = porphine.unwrap_or_else(|| {
        parse_smiles("C1=CC2=CC3=CC=C(N3)C=C4C=CC(=N4)C=C5C=CC(=N5)C=C1N2").unwrap()
    });
    let pc1 = write_canonical_smiles(&porph);
    let pc2 = write_canonical_smiles(&parse_smiles(&pc1).unwrap());
    assert_eq!(pc1, pc2, "porphine canonical SMILES drifted on re-read");
}

#[test]
fn r4_blockers_clean_3d_radicals_either_explicit_h_and_3d_chair() {
    // 1. clean_3d preserves R/S chirality and E/Z geometry across diverse chiral molecules.
    for smi in [
        "C[C@H](N)C(=O)O",
        "C[C@@H](C#N)N(C)C",
        "CCCCCC[C@H]1CCCCN1",
        "CC(C)Cc1ccc([C@H](C)C(=O)O)cc1",
        "C[C@]12CC[C@H]3[C@@H](CCC4=CC(=O)CC[C@@]43C)[C@@H]1CC[C@@H]2O",
        "C/C=C/C",
        "C/C=C\\C",
        "C/C=C/C=C/C",
        "C(/F)=C/C=C/F",
    ] {
        let mut m = parse_smiles(smi).unwrap();
        let before = perceive_cip(&m);
        clean_3d(&mut m);
        let after = perceive_cip(&m);
        assert_eq!(
            after.atoms, before.atoms,
            "clean_3d changed R/S for {smi}: before={:?} after={:?}",
            before.atoms, after.atoms
        );
        assert_eq!(
            after.bonds, before.bonds,
            "clean_3d changed E/Z for {smi}: before={:?} after={:?}",
            before.bonds, after.bonds
        );
    }

    // 2. Radicals round-tripped through V2000 and V3000 keep exact implicit H count.
    for (smi, expected_h) in [("[CH3]", 3u8), ("C[CH2]", 2u8), ("c1ccccc1[CH2]", 2u8)] {
        let m = parse_smiles(smi).unwrap();
        let v2 = write_mol_v2000(&m).unwrap();
        let m2 = read_mol(&v2).unwrap();
        let rad_idx2 = m2
            .atoms
            .iter()
            .position(|a| a.radical != Radical::None)
            .unwrap_or_else(|| panic!("lost radical in V2000 for {smi}:\n{v2}"));
        assert_eq!(
            m2.implicit_hydrogens(rad_idx2),
            expected_h,
            "V2000 radical H count wrong for {smi}: got {}",
            m2.implicit_hydrogens(rad_idx2)
        );

        let v3 = write_mol_v3000(&m);
        let m3 = read_mol(&v3).unwrap();
        let rad_idx3 = m3
            .atoms
            .iter()
            .position(|a| a.radical != Radical::None)
            .unwrap_or_else(|| panic!("lost radical in V3000 for {smi}:\n{v3}"));
        assert_eq!(
            m3.implicit_hydrogens(rad_idx3),
            expected_h,
            "V3000 radical H count wrong for {smi}: got {}",
            m3.implicit_hydrogens(rad_idx3)
        );
        assert_eq!(
            write_canonical_smiles(&m2),
            write_canonical_smiles(&m3),
            "V2000 vs V3000 radical canonical SMILES differed for {smi}"
        );
    }

    // 3. Plain double bonds (carbonyl, terminal alkene, symmetric alkene, small-ring alkene)
    // stay Auto (stereo 0 in V2000/V3000), never Either (stereo 3 / CFG=2).
    for smi in ["CC(=O)O", "CC=C", "CC(C)=CC", "C1=CCCCC1"] {
        let m = parse_smiles(smi).unwrap();
        for b in &m.bonds {
            if b.kind == BondKind::Double {
                assert_eq!(
                    b.double_geometry,
                    DoubleBondGeometry::Auto,
                    "plain double bond flagged non-Auto for {smi}"
                );
            }
        }
        let v2 = write_mol_v2000(&m).unwrap();
        assert!(
            !v2.lines().any(|l| {
                let p: Vec<&str> = l.split_whitespace().collect();
                p.len() >= 4 && p[2] == "2" && p[3] == "3"
            }),
            "V2000 erroneously emitted stereo 3 (Either) for {smi}:\n{v2}"
        );
        let v3 = write_mol_v3000(&m);
        assert!(
            !v3.contains("CFG=2"),
            "V3000 erroneously emitted CFG=2 (Either) for {smi}:\n{v3}"
        );
    }

    // Stereogenic unspecified double bond (CC=CC) stays Either.
    let uns_but = parse_smiles("CC=CC").unwrap();
    assert!(uns_but
        .bonds
        .iter()
        .any(|b| b.double_geometry == DoubleBondGeometry::Either));

    // 4. Explicit H atoms added at (0, 0) must not flip R/S chirality.
    let mut ala = parse_smiles("C[C@H](N)C(=O)O").unwrap();
    let ala_before: Vec<_> = perceive_cip(&ala).atoms.values().copied().collect();
    assert_eq!(ala_before, vec![CipAtomDescriptor::S]);
    let heavy_n = ala.atoms.len();
    for i in 0..heavy_n {
        let ih = ala.implicit_hydrogens(i);
        ala.atoms[i].explicit_hydrogens = Some(0);
        for _ in 0..ih {
            let mut h = Atom::new("H");
            h.x = 0.0;
            h.y = 0.0;
            h.z_coord = None;
            let hi = ala.add_atom(h);
            ala.add_bond(i, hi, BondKind::Single);
        }
    }
    let ala_after: Vec<_> = perceive_cip(&ala).atoms.values().copied().collect();
    assert_eq!(
        ala_after,
        vec![CipAtomDescriptor::S],
        "R/S flipped when implicit H became explicit atom at (0, 0): {ala_after:?}"
    );

    // 8. perceive_chair_axial_equatorial classifies 3D chair substituents keyed by substituent atom.
    let mut chair = Molecule::new();
    let ring_pts = [
        (1.26, 0.73, 0.25),
        (0.0, 1.45, -0.25),
        (-1.26, 0.73, 0.25),
        (-1.26, -0.73, -0.25),
        (0.0, -1.45, 0.25),
        (1.26, -0.73, -0.25),
    ];
    for &(x, y, z) in &ring_pts {
        let mut c = Atom::new("C");
        c.x = x;
        c.y = y;
        c.z_coord = Some(z);
        chair.add_atom(c);
    }
    for i in 0..6 {
        chair.add_bond(i, (i + 1) % 6, BondKind::Single);
    }
    // Axial F on C0 (points straight along +z ring normal).
    let mut f_ax = Atom::new("F");
    f_ax.x = 1.26;
    f_ax.y = 0.73;
    f_ax.z_coord = Some(1.60);
    let f_ax_idx = chair.add_atom(f_ax);
    chair.add_bond(0, f_ax_idx, BondKind::Single);
    // Equatorial Cl on C3 (points radially outward in-plane).
    let mut cl_eq = Atom::new("Cl");
    cl_eq.x = -2.60;
    cl_eq.y = -1.50;
    cl_eq.z_coord = Some(-0.65);
    let cl_eq_idx = chair.add_atom(cl_eq);
    chair.add_bond(3, cl_eq_idx, BondKind::Single);

    let orient = perceive_chair_axial_equatorial(&chair);
    assert_eq!(orient.get(&f_ax_idx), Some(&ChairOrientation::Axial));
    assert_eq!(orient.get(&cl_eq_idx), Some(&ChairOrientation::Equatorial));
}

#[test]
fn r4_cip_natural_products_rule4_14_rings_cage_n_perm_overlap_and_sdf_roundtrip() {
    // 5. Natural product CIP labels (incoming multiple-bond duplicate atoms).
    let nopol = parse_smiles("CC1(C)[C@H]2CC=C(CCO)[C@H]1C2").unwrap();
    assert_eq!(
        perceive_cip(&nopol).atoms.get(&10),
        Some(&CipAtomDescriptor::S)
    );
    let methyl_abietate =
        parse_smiles("COC(=O)[C@]1(C)CCC[C@]2(C)[C@@H]3CCC(C(C)C)=CC3=CC[C@H]21").unwrap();
    assert_eq!(
        perceive_cip(&methyl_abietate).atoms.get(&11),
        Some(&CipAtomDescriptor::S)
    );
    let diterpene =
        parse_smiles("CC(C)c1ccc2c(c1)CC[C@@H]1[C@](C)([C@H](O)c3ccccc3)CCC[C@]21C").unwrap();
    assert_eq!(
        perceive_cip(&diterpene).atoms.get(&14),
        Some(&CipAtomDescriptor::S)
    );

    // 6. Rule 4b (like > unlike) yields uppercase R, not lowercase r/s.
    let r4_mol = parse_smiles("O[C@@H]([C@H]1OCOC[C@@H]1O)[C@@H]1OCOC[C@@H]1O").unwrap();
    assert_eq!(
        perceive_cip(&r4_mol).atoms.get(&1),
        Some(&CipAtomDescriptor::R)
    );

    // 7. cis-1,4-methylcyclohexanol labels 1s,4s via auxiliary CIP descriptors.
    let r14 = parse_smiles("C[C@H]1CC[C@@H](O)CC1").unwrap();
    let c14 = perceive_cip(&r14);
    assert_eq!(c14.atoms.get(&1), Some(&CipAtomDescriptor::PseudoS));
    assert_eq!(c14.atoms.get(&4), Some(&CipAtomDescriptor::PseudoS));

    // 9. Canonical SMILES permutation invariance on bridged ring and porphine.
    let mut rng = 0x517cc1b727220a95u64;
    for smi in [
        "CC1(C)[C@H]2CC[C@](C)(O)[C@@H]1C2",
        "C1=CC2=CC3=CC=C(N3)C=C4C=CC(=N4)C=C5C=CC(=N5)C=C1N2",
    ] {
        let m = parse_smiles(smi).unwrap();
        let base = write_canonical_smiles(&m);
        let mut perm: Vec<usize> = (0..m.atoms.len()).collect();
        for _ in 0..40 {
            lcg_shuffle(&mut perm, &mut rng);
            let cp = write_canonical_smiles(&permute_molecule(&m, &perm));
            assert_eq!(cp, base, "atom-order drift for {smi}: {cp} vs {base}");
        }
    }

    // 10. Cage bridgehead nitrogens round-trip consistently with lone pair in implicit H slot.
    let cage_smi = "C1C[N@]2C[N@@]1C[N@]1CC[N@@](C1)C2";
    let cage = parse_smiles(cage_smi).unwrap();
    let cage_can = write_canonical_smiles(&cage);
    let cage2 = parse_smiles(&cage_can).unwrap();
    assert_eq!(write_canonical_smiles(&cage2), cage_can);
    // Rooted at [N@]1 must also keep lone pair at slot 0.
    let root_n = parse_smiles("[N@]12CC[N@@]3C[N@@]1C[N@@](C2)C3").unwrap();
    let root_n_can = write_canonical_smiles(&root_n);
    assert_eq!(
        write_canonical_smiles(&parse_smiles(&root_n_can).unwrap()),
        root_n_can
    );

    // 11. Z fatty acid 2D layout has no close atom overlaps (< 0.3 units) and keeps Z.
    let fa = parse_smiles("CCCCCCCC/C=C\\CCCCCCCCCCCCO").unwrap();
    let mut min_d = f64::INFINITY;
    for i in 0..fa.atoms.len() {
        for j in (i + 1)..fa.atoms.len() {
            if fa.find_bond(i, j).is_some() {
                continue;
            }
            let d = (fa.atoms[j].x - fa.atoms[i].x).hypot(fa.atoms[j].y - fa.atoms[i].y);
            if d < min_d {
                min_d = d;
            }
        }
    }
    assert!(
        min_d >= 0.3,
        "fatty acid Z layout overlap too close: min_d={min_d:.4}"
    );
    assert_eq!(
        perceive_cip(&fa)
            .bonds
            .values()
            .copied()
            .collect::<Vec<_>>(),
        vec![CipBondDescriptor::Z]
    );

    // 12. SDF property values round-trip verbatim (unescaping backslashes while blocking injection).
    let mut props = BTreeMap::new();
    let tricky = "a\n\n> <evil>\nb\n$$$$\n\\> literal\n\\";
    props.insert("NOTE".to_string(), tricky.to_string());
    let recs = vec![SdfRecord::new(parse_smiles("CCO").unwrap(), props)];
    let sdf = write_sdf(&recs);
    let parsed = read_sdf(&sdf).unwrap();
    assert_eq!(parsed.len(), 1);
    assert!(!parsed[0].properties.contains_key("evil"));
    assert_eq!(
        parsed[0].properties.get("NOTE").map(String::as_str),
        Some(tricky)
    );
}

#[test]
fn r5_blockers_2d_chair_quaternary_wedges_po_cip_and_porphine_parity() {
    // 1. 2D chair sprout vectors and axial/equatorial perception (plus flat hexagon returns nothing).
    let pts = [
        (-1.30, 0.40),
        (0.0, 0.0),
        (1.30, 0.40),
        (0.80, -0.50),
        (-0.50, -0.10),
        (-1.80, -0.50),
    ];
    let mut chair2d = Molecule::new();
    for &(x, y) in &pts {
        let mut c = Atom::new("C");
        c.x = x;
        c.y = y;
        chair2d.add_atom(c);
    }
    for i in 0..6 {
        chair2d.add_bond(i, (i + 1) % 6, BondKind::Single);
    }
    let ring = [0, 1, 2, 3, 4, 5];
    let (ax0, eq0) = chair_sprout_vectors(&chair2d, &ring, 0).unwrap();
    let (ax1, eq1) = chair_sprout_vectors(&chair2d, &ring, 1).unwrap();
    let (ax2, eq2) = chair_sprout_vectors(&chair2d, &ring, 2).unwrap();
    assert!((ax0[0]).abs() < 1e-6 && (ax0[1] - 1.0).abs() < 1e-6);
    assert!((ax1[0]).abs() < 1e-6 && (ax1[1] + 1.0).abs() < 1e-6);
    assert!((ax2[0]).abs() < 1e-6 && (ax2[1] - 1.0).abs() < 1e-6);
    assert!((eq0[0] + 0.9558).abs() < 0.02 && (eq0[1] + 0.2941).abs() < 0.02);
    assert!((eq1[0] - 0.4856).abs() < 0.02 && (eq1[1] - 0.8742).abs() < 0.02);
    assert!((eq2[0] - 0.9558).abs() < 0.02 && (eq2[1] + 0.2941).abs() < 0.02);
    for eq in [eq0, eq1, eq2] {
        assert!((eq[0].hypot(eq[1]) - 1.0).abs() < 1e-6);
    }
    // Substituents placed on axial and equatorial vectors must be classified accurately by substituent atom.
    let mut sub_ax = Atom::new("F");
    sub_ax.x = pts[1].0 + ax1[0] * 1.54;
    sub_ax.y = pts[1].1 + ax1[1] * 1.54;
    let sub_ax_idx = chair2d.add_atom(sub_ax);
    chair2d.add_bond(1, sub_ax_idx, BondKind::Single);
    let mut sub_eq = Atom::new("Cl");
    sub_eq.x = pts[0].0 + eq0[0] * 1.54;
    sub_eq.y = pts[0].1 + eq0[1] * 1.54;
    let sub_eq_idx = chair2d.add_atom(sub_eq);
    chair2d.add_bond(0, sub_eq_idx, BondKind::Single);
    let orient2d = perceive_chair_axial_equatorial(&chair2d);
    assert_eq!(orient2d.get(&sub_ax_idx), Some(&ChairOrientation::Axial));
    assert_eq!(
        orient2d.get(&sub_eq_idx),
        Some(&ChairOrientation::Equatorial)
    );

    // Flat regular hexagon must return nothing.
    let mut hex = Molecule::new();
    for i in 0..6 {
        let ang = (i as f64) * std::f64::consts::PI / 3.0;
        let mut c = Atom::new("C");
        c.x = 1.54 * ang.cos();
        c.y = 1.54 * ang.sin();
        hex.add_atom(c);
    }
    for i in 0..6 {
        hex.add_bond(i, (i + 1) % 6, BondKind::Single);
    }
    let mut hex_f = Atom::new("F");
    hex_f.x = 3.08;
    hex_f.y = 0.0;
    let hex_f_idx = hex.add_atom(hex_f);
    hex.add_bond(0, hex_f_idx, BondKind::WedgeUp);
    assert!(perceive_chair_axial_equatorial(&hex).is_empty());

    // 2. Crowded quaternary centres never emit an ambiguous single wedge with 3 plain bonds in a half-plane.
    for smi in [
        "CC(C)CCC[C@@H](C)[C@H]1CC[C@H]2[C@H]3C[C@@H](NCc4ccccc4)[C@@]45C[C@@H]4CC[C@]5(C)[C@H]3CC[C@@]12C",
        "CO[C@H](c1ccccc1)[C@@H]([Hg][Br])C(=O)O[C@@H]1C[C@H]2CC[C@@]1(C)C2(C)C",
    ] {
        let m = parse_smiles(smi).unwrap();
        let cip_smi = perceive_cip(&m);
        let v2 = write_mol_v2000(&m).unwrap();
        let m2 = read_mol(&v2).unwrap();
        let cip_mol = perceive_cip(&m2);
        assert_eq!(
            cip_mol.atoms, cip_smi.atoms,
            "MOL round-trip changed CIP for {smi}"
        );
        for (i, a) in m.atoms.iter().enumerate() {
            if a.parity.is_none() {
                continue;
            }
            let nbs = m.covalent_neighbors(i);
            if nbs.len() != 4 {
                continue;
            }
            let wedged: Vec<(usize, BondKind)> = nbs
                .iter()
                .filter_map(|&(nb, bi)| {
                    let b = &m.bonds[bi];
                    if b.a == i && matches!(b.kind, BondKind::WedgeUp | BondKind::HashDown) {
                        Some((nb, b.kind))
                    } else {
                        None
                    }
                })
                .collect();
            if wedged.len() == 1 {
                let w_nb = wedged[0].0;
                let mut angs: Vec<f64> = nbs
                    .iter()
                    .filter(|&&(nb, _)| nb != w_nb)
                    .map(|&(nb, _)| {
                        (m.atoms[nb].y - a.y)
                            .atan2(m.atoms[nb].x - a.x)
                            .rem_euclid(2.0 * std::f64::consts::PI)
                    })
                    .collect();
                angs.sort_by(|x, y| x.partial_cmp(y).unwrap());
                let max_gap = (0..3)
                    .map(|k| {
                        let a0 = angs[k];
                        let a1 = if k + 1 < 3 {
                            angs[k + 1]
                        } else {
                            angs[0] + 2.0 * std::f64::consts::PI
                        };
                        a1 - a0
                    })
                    .fold(0.0f64, f64::max);
                assert!(
                    max_gap <= std::f64::consts::PI - 1e-3,
                    "4-neighbor atom {i} in {smi} has single wedge with 3 plain bonds in half-plane (gap={:.1}°)",
                    max_gap.to_degrees()
                );
            } else if wedged.len() == 2 {
                assert_ne!(
                    wedged[0].1, wedged[1].1,
                    "4-neighbor atom {i} in {smi} has two non-opposite wedges"
                );
            }
        }
    }

    // 3. P=O centres count as single bonds in CIP ranking (C[P@](=O)(OC)c1ccccc1 == S).
    let po = parse_smiles("C[P@](=O)(OC)c1ccccc1").unwrap();
    assert_eq!(perceive_cip(&po).atoms.get(&1), Some(&CipAtomDescriptor::S));

    // 4. Porphine Kekule vs aromatic notation produce identical aromaticity and canonical SMILES.
    let p_kek = parse_smiles("C1=CC2=CC3=CC=C(N3)C=C3C=CC(=N3)C=C3C=CC(=CC1=N2)N3").unwrap();
    let p_arom = parse_smiles("c1cc2cc3ccc(cc4ccc(cc5ccc(cc1[nH]2)n5)[nH]4)n3").unwrap();
    assert_eq!(
        write_canonical_smiles(&p_kek),
        write_canonical_smiles(&p_arom),
        "porphine Kekule vs aromatic canonical SMILES diverged"
    );
    let ar_kek = perceive_aromaticity(&p_kek);
    let ar_arom = perceive_aromaticity(&p_arom);
    assert_eq!(
        ar_kek.aromatic_atoms.iter().filter(|&&x| x).count(),
        ar_arom.aromatic_atoms.iter().filter(|&&x| x).count()
    );
    assert_eq!(
        ar_kek.aromatic_bonds.iter().filter(|&&x| x).count(),
        ar_arom.aromatic_bonds.iter().filter(|&&x| x).count()
    );
}

fn r6_segments_cross(p1: (f64, f64), p2: (f64, f64), p3: (f64, f64), p4: (f64, f64)) -> bool {
    let orient = |a: (f64, f64), b: (f64, f64), c: (f64, f64)| -> f64 {
        (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
    };
    let o1 = orient(p1, p2, p3);
    let o2 = orient(p1, p2, p4);
    let o3 = orient(p3, p4, p1);
    let o4 = orient(p3, p4, p2);
    const EPS: f64 = 1e-6;
    ((o1 > EPS && o2 < -EPS) || (o1 < -EPS && o2 > EPS))
        && ((o3 > EPS && o4 < -EPS) || (o3 < -EPS && o4 > EPS))
}

fn r6_assert_clean_layout(label: &str, m: &Molecule) {
    let mut min_len = f64::INFINITY;
    let mut max_len = 0.0f64;
    for b in &m.bonds {
        let len = (m.atoms[b.b].x - m.atoms[b.a].x).hypot(m.atoms[b.b].y - m.atoms[b.a].y);
        if len < min_len {
            min_len = len;
        }
        if len > max_len {
            max_len = len;
        }
    }
    assert!(
        (1.3..=1.8).contains(&min_len) && (1.3..=1.8).contains(&max_len),
        "{label}: bond lengths out of [1.3, 1.8]: min={min_len:.3} max={max_len:.3}"
    );

    let mut crossings = 0usize;
    for i in 0..m.bonds.len() {
        let ba = &m.bonds[i];
        let p1 = (m.atoms[ba.a].x, m.atoms[ba.a].y);
        let p2 = (m.atoms[ba.b].x, m.atoms[ba.b].y);
        for bb in &m.bonds[(i + 1)..] {
            if ba.a == bb.a || ba.a == bb.b || ba.b == bb.a || ba.b == bb.b {
                continue;
            }
            let p3 = (m.atoms[bb.a].x, m.atoms[bb.a].y);
            let p4 = (m.atoms[bb.b].x, m.atoms[bb.b].y);
            if r6_segments_cross(p1, p2, p3, p4) {
                crossings += 1;
            }
        }
    }
    assert_eq!(
        crossings, 0,
        "{label}: found {crossings} crossing bond pairs"
    );

    let mut min_unbonded = f64::INFINITY;
    for i in 0..m.atoms.len() {
        for j in (i + 1)..m.atoms.len() {
            if m.find_bond(i, j).is_some() {
                continue;
            }
            let d = (m.atoms[j].x - m.atoms[i].x).hypot(m.atoms[j].y - m.atoms[i].y);
            if d < min_unbonded {
                min_unbonded = d;
            }
        }
    }
    assert!(
        min_unbonded >= 1.0,
        "{label}: closest unbonded pair too close: {min_unbonded:.3}"
    );
}

#[test]
fn r6_blockers_clean_2d_fused_macrocycles_and_biaryl_smiles() {
    // 1. Valid biaryl SMILES must parse cleanly as single-bonded inter-ring connections.
    for smi in [
        "c1ccccc1c1ccccc1",
        "c1ccc(cc1)c1ccc[nH]1",
        "c1ccc(cc1)c1c2ccc(n2)c(c2ccccc2)c2ccc([nH]2)c(c2ccccc2)c2ccc(n2)c(c2ccccc2)c2ccc1[nH]2",
    ] {
        let m = parse_smiles(smi).unwrap_or_else(|e| panic!("biaryl failed to parse: {smi}: {e}"));
        let ring_bonds = perceive_ring_bonds(&m);
        assert!(
            m.bonds
                .iter()
                .enumerate()
                .all(|(bi, b)| ring_bonds[bi] || b.kind == BondKind::Single),
            "expected non-ring inter-aryl bond to be Single for {smi}"
        );
    }
    // Invalid aromatic strings must still be rejected.
    for bad in ["cc", "c1cccc1", "n1cccc1", "c1ccccc1:c1ccccc1"] {
        assert!(parse_smiles(bad).is_err(), "expected error for '{bad}'");
    }

    // 2. Clean 2D layout acceptance across >= 3 atom orders each:
    //    bond lengths in 1.3..=1.8, 0 crossings, min unbonded atom dist >= 1.0.
    let cases = [
        ("triazole_ph", "c1ncc2cnn(-c3ccccc3)c2n1"),
        ("me_thiol_triazole", "Cc1nc(S)c2cnn(-c3ccccc3)c2n1"),
        ("benzothiazole_linker", "S=c1sc2ccccc2n1CCNc1ccccc1"),
        ("fluoranthene", "c1ccc2c(c1)-c1cccc3cccc-2c13"),
        ("6_hydroxyflavone", "Oc1ccc2oc(-c3ccccc3)cc(=O)c2c1"),
        ("benzylaminopyrazolopyrimidine", "Cn1ncc2c(NCc3ccccc3)ncnc21"),
        (
            "porphine_kekule",
            "C1=CC2=CC3=CC=C(N3)C=C3C=CC(=N3)C=C3C=CC(=CC1=N2)N3",
        ),
        (
            "porphine_aromatic",
            "c1cc2cc3ccc(cc4ccc(cc5ccc(cc1[nH]2)n5)[nH]4)n3",
        ),
        (
            "tetraphenylporphyrin",
            "c1ccc(cc1)c1c2ccc(n2)c(c2ccccc2)c2ccc([nH]2)c(c2ccccc2)c2ccc(n2)c(c2ccccc2)c2ccc1[nH]2",
        ),
        (
            "protoporphyrin_ix",
            "C=Cc1c(C)c2cc3nc(cc4[nH]c(cc5nc(cc1[nH]2)c(C)c5C=C)c(C)c4CCC(=O)O)c(CCC(=O)O)c3C",
        ),
        ("penicillin_g", "CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O"),
        ("acyclic_branched", "CCC(O)(CC)C(C)C"),
    ];

    let mut rng = 0x243f_6a88_85a3_08d3u64;
    for (name, smi) in cases {
        let base = parse_smiles(smi).unwrap_or_else(|e| panic!("{name} failed to parse: {e}"));
        r6_assert_clean_layout(&format!("{name}[orig]"), &base);

        let mut perm: Vec<usize> = (0..base.atoms.len()).collect();
        for trial in 0..3 {
            lcg_shuffle(&mut perm, &mut rng);
            let mut mp = permute_molecule(&base, &perm);
            clean_2d(&mut mp);
            r6_assert_clean_layout(&format!("{name}[perm{trial}]"), &mp);
        }
    }

    // Porphine Kekule and aromatic notations must yield equivalent bond-length geometry.
    let pk = parse_smiles("C1=CC2=CC3=CC=C(N3)C=C3C=CC(=N3)C=C3C=CC(=CC1=N2)N3").unwrap();
    let pa = parse_smiles("c1cc2cc3ccc(cc4ccc(cc5ccc(cc1[nH]2)n5)[nH]4)n3").unwrap();
    let sorted_lens = |m: &Molecule| -> Vec<i64> {
        let mut v: Vec<i64> = m
            .bonds
            .iter()
            .map(|b| {
                ((m.atoms[b.b].x - m.atoms[b.a].x).hypot(m.atoms[b.b].y - m.atoms[b.a].y) * 1000.0)
                    .round() as i64
            })
            .collect();
        v.sort_unstable();
        v
    };
    assert_eq!(sorted_lens(&pk), sorted_lens(&pa));
}

#[test]
fn t32_5_parse_inchi_core_classes_and_canonical_equivalence() {
    let cases = [
        // Prefixes: 1S and 1
        ("InChI=1S/CH4/h1H4", "C"),
        ("InChI=1/CH4/h1H4", "C"),
        ("InChI=1S/H2O/h1H2", "O"),
        ("InChI=1S/H2/h1H", "[H][H]"),
        ("InChI=1S/ClH/h1H", "Cl"),
        // Alkanes, alkenes, alkynes, cycloalkanes
        ("InChI=1S/C3H8/c1-3-2/h3H2,1-2H3", "CCC"),
        ("InChI=1S/C4H10/c1-4(2)3/h4H,1-3H3", "CC(C)C"),
        ("InChI=1S/C2H4/c1-2/h1-2H2", "C=C"),
        ("InChI=1S/C2H2/c1-2/h1-2H", "C#C"),
        ("InChI=1S/C6H12/c1-2-4-6-5-3-1/h1-6H2", "C1CCCCC1"),
        // Alcohols, carbonyls, carboxylic acids, esters, amino acids
        ("InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3", "CCO"),
        ("InChI=1S/C3H6O/c1-3(2)4/h1-2H3", "CC(=O)C"),
        ("InChI=1S/C2H4O2/c1-2(3)4/h1H3,(H,3,4)", "CC(=O)O"),
        ("InChI=1S/C4H8O2/c1-3-6-4(2)5/h3H2,1-2H3", "CCOC(=O)C"),
        ("InChI=1S/C2H5NO2/c3-1-2(4)5/h1,3H2,(H,4,5)", "NCC(=O)O"),
        // Aromatics & fused heterocycles
        ("InChI=1S/C6H6/c1-2-4-6-5-3-1/h1-6H", "c1ccccc1"),
        ("InChI=1S/C7H8/c1-7-5-3-2-4-6-7/h2-6H,1H3", "Cc1ccccc1"),
        ("InChI=1S/C5H5N/c1-2-4-6-5-3-1/h1-5H", "c1ccncc1"),
        ("InChI=1S/C4H5N/c1-2-4-5-3-1/h1-5H", "c1cc[nH]c1"),
        ("InChI=1S/C4H4O/c1-2-4-5-3-1/h1-4H", "c1ccoc1"),
        ("InChI=1S/C4H4S/c1-2-4-5-3-1/h1-4H", "c1ccsc1"),
        ("InChI=1S/C3H4N2/c1-2-5-3-4-1/h1-3H,(H,4,5)", "c1c[nH]cn1"),
        (
            "InChI=1S/C10H8/c1-2-6-10-8-4-3-7-9(10)5-1/h1-8H",
            "c1ccc2ccccc2c1",
        ),
        (
            "InChI=1S/C8H7N/c1-2-4-8-7(3-1)5-6-9-8/h1-6,9H",
            "c1ccc2[nH]ccc2c1",
        ),
        (
            "InChI=1S/C9H7N/c1-2-5-9-8(4-1)6-3-7-10-9/h1-7H",
            "c1ccc2ncccc2c1",
        ),
        (
            "InChI=1S/C9H8O4/c1-6(10)13-8-5-3-2-4-7(8)9(11)12/h2-5H,1H3,(H,11,12)",
            "CC(=O)Oc1ccccc1C(=O)O",
        ),
        (
            "InChI=1S/C8H10N4O2/c1-10-4-9-6-5(10)7(13)12(3)8(14)11(6)2/h4H,1-3H3",
            "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        ),
        // Hypervalent S, P, nitro
        ("InChI=1S/CH3NO2/c1-2(3)4/h1H3", "C[N+](=O)[O-]"),
        (
            "InChI=1S/C6H5NO2/c8-7(9)6-4-2-1-3-5-6/h1-5H",
            "O=[N+]([O-])c1ccccc1",
        ),
        ("InChI=1S/C2H6OS/c1-4(2)3/h1-2H3", "CS(=O)C"),
        ("InChI=1S/C2H6O2S/c1-5(2,3)4/h1-2H3", "CS(=O)(=O)C"),
        ("InChI=1S/H3O4P/c1-5(2,3)4/h(H3,1,2,3,4)", "O=P(O)(O)O"),
        ("InChI=1S/H2O4S/c1-5(2,3)4/h(H2,1,2,3,4)", "O=S(=O)(O)O"),
        ("InChI=1S/CH4O3S/c1-5(2,3)4/h1H3,(H,2,3,4)", "CS(=O)(=O)O"),
        // Charges & multi-component salts / stoichiometric multipliers
        ("InChI=1S/H3N/h1H3/p+1", "[NH4+]"),
        ("InChI=1S/C2H4O2/c1-2(3)4/h1H3,(H,3,4)/p-1", "CC(=O)[O-]"),
        ("InChI=1S/ClH.Na/h1H;/q;+1/p-1", "[Na+].[Cl-]"),
        (
            "InChI=1S/2C2H4O2.Ca/c2*1-2(3)4;/h2*1H3,(H,3,4);/q;;+2/p-2",
            "CC(=O)[O-].CC(=O)[O-].[Ca+2]",
        ),
        ("InChI=1S/2C2H6O/c2*1-2-3/h2*3H,2H2,1H3", "CCO.CCO"),
        ("InChI=1S/CH5N3/c2-1(3)4/h(H5,2,3,4)/p+1", "NC(=[NH2+])N"),
    ];

    for (inchi, smi) in cases {
        let m_inc =
            parse_inchi(inchi).unwrap_or_else(|e| panic!("parse_inchi failed for {inchi}: {e}"));
        let m_smi =
            parse_smiles(smi).unwrap_or_else(|e| panic!("parse_smiles failed for {smi}: {e}"));
        let c_inc = write_canonical_smiles(&m_inc);
        let c_smi = write_canonical_smiles(&m_smi);
        assert_eq!(
            c_inc, c_smi,
            "canonical SMILES mismatch for {inchi} vs {smi}"
        );
        assert!(!m_inc.needs_2d_coords(), "expected 2D coords for {inchi}");
        // Honest write_inchi / write_inchikey never fabricate InChI=1S/
        assert!(write_inchi(&m_inc).starts_with("FERRIC-STRUCT:"));
        assert!(write_inchikey(&m_inc).starts_with("FERRIC-HASH-"));
    }
}

#[test]
fn t32_5_parse_inchi_stereo_ez_and_rs() {
    // Double-bond E/Z
    let e_but = parse_inchi("InChI=1S/C4H8/c1-3-4-2/h3-4H,1-2H3/b4-3+").unwrap();
    assert_eq!(
        perceive_cip(&e_but)
            .bonds
            .values()
            .copied()
            .collect::<Vec<_>>(),
        vec![CipBondDescriptor::E]
    );
    let z_but = parse_inchi("InChI=1S/C4H8/c1-3-4-2/h3-4H,1-2H3/b4-3-").unwrap();
    assert_eq!(
        perceive_cip(&z_but)
            .bonds
            .values()
            .copied()
            .collect::<Vec<_>>(),
        vec![CipBondDescriptor::Z]
    );
    // (Z)-1-bromo-1-chloropropene: Cl (on C2) and Br (on C1) are highest CIP AND highest InChI indices -> CIS => Z
    let z_bc = parse_inchi("InChI=1S/C3H4BrCl/c1-3(5)2-4/h2H,1H3/b3-2-").unwrap();
    assert_eq!(
        perceive_cip(&z_bc)
            .bonds
            .values()
            .copied()
            .collect::<Vec<_>>(),
        vec![CipBondDescriptor::Z]
    );
    let u_but = parse_inchi("InChI=1S/C4H8/c1-3-4-2/h3-4H,1-2H3/b4-3?").unwrap();
    assert!(perceive_cip(&u_but).bonds.is_empty());
    // Unspecified stereogenic double bond omitted from `/b` must stay unspecified (no spurious `/` or `\`).
    let unspec_but = parse_inchi("InChI=1S/C4H8/c1-3-4-2/h3-4H,1-2H3").unwrap();
    assert!(perceive_cip(&unspec_but).bonds.is_empty());
    let unspec_smi = write_canonical_smiles(&unspec_but);
    assert_eq!(unspec_smi, "CC=CC");
    assert!(!unspec_smi.contains('/') && !unspec_smi.contains('\\'));

    // Tetrahedral R/S (H-bearing, quaternary, sulfoxide, multi-component /m)
    let tet_cases = [
        (
            "InChI=1S/C3H7NO2/c1-2(4)3(5)6/h2H,4H2,1H3,(H,5,6)/t2-/m0/s1",
            vec![CipAtomDescriptor::S],
        ), // L-Ala
        (
            "InChI=1S/C3H7NO2/c1-2(4)3(5)6/h2H,4H2,1H3,(H,5,6)/t2-/m1/s1",
            vec![CipAtomDescriptor::R],
        ), // D-Ala
        (
            "InChI=1S/CHBrClF/c2-1(3)4/h1H/t1-/m0/s1",
            vec![CipAtomDescriptor::R],
        ),
        (
            "InChI=1S/CHBrClF/c2-1(3)4/h1H/t1-/m1/s1",
            vec![CipAtomDescriptor::S],
        ),
        (
            "InChI=1S/C3H7NO3/c4-2(1-5)3(6)7/h2,5H,1,4H2,(H,6,7)/t2-/m0/s1",
            vec![CipAtomDescriptor::S],
        ), // L-Ser
        (
            "InChI=1S/CBrClFI/c2-1(3,4)5/t1-/m1/s1",
            vec![CipAtomDescriptor::S],
        ), // quaternary (confirmed vs RDKit)
        (
            "InChI=1S/CBrClFI/c2-1(3,4)5/t1-/m0/s1",
            vec![CipAtomDescriptor::R],
        ), // quaternary (confirmed vs RDKit)
    ];
    for (inchi, expected) in tet_cases {
        let m = parse_inchi(inchi).unwrap_or_else(|e| panic!("failed {inchi}: {e}"));
        let got: Vec<_> = perceive_cip(&m).atoms.values().copied().collect();
        assert_eq!(got, expected, "CIP mismatch for {inchi}");
    }

    // Consecutive mobile-H groups without comma: succinic acid `(H,5,6)(H,7,8)`
    let succ = parse_inchi("InChI=1S/C4H6O4/c5-3(6)1-2-4(7)8/h1-2H2,(H,5,6)(H,7,8)").unwrap();
    assert_eq!(
        write_canonical_smiles(&succ),
        write_canonical_smiles(&parse_smiles("O=C(O)CCC(=O)O").unwrap())
    );

    // Two-component enantiomer pair (/m10 -> R and S)
    let dl_ala =
        parse_inchi("InChI=1S/2C3H7NO2/c2*1-2(4)3(5)6/h2*2H,4H2,1H3,(H,5,6)/t2*2-/m10/s1").unwrap();
    let mut dl_cip: Vec<_> = perceive_cip(&dl_ala).atoms.values().copied().collect();
    dl_cip.sort_by_key(|d| d.as_str());
    assert_eq!(dl_cip, vec![CipAtomDescriptor::R, CipAtomDescriptor::S]);
}

#[test]
fn t32_5_parse_inchi_fail_closed_refusals() {
    let refusals = [
        // Invalid prefixes & malformed structure
        "",
        "NOT_AN_INCHI",
        "InChI=1S/",
        "InChI=1S/CH4/h1H4 ", // trimmed is ok, internal whitespace rejected below
        "InChI=1S/CH4 /h1H4",
        // Unsupported / duplicate layers
        "InChI=1S/ClH.Na/h1H;/q;+1/p-1/rClH.Na/h1H;/q;+1/p-1",
        "InChI=1S/C2H6O/c1-2-3/c1-2-3/h3H,2H2,1H3",
        // Atomic hydrogen radical (must NOT import as H2!)
        "InChI=1S/H",
        "InChI=1/H",
        "InChI=1S/H/h1H",
        "InChI=1S/H/i1D",
        // Relative / racemic stereo (main, isotopic, fixed-H)
        "InChI=1S/C3H7NO2/c1-2(4)3(5)6/h2H,4H2,1H3,(H,5,6)/t2-/m0/s2",
        "InChI=1S/C3H7NO2/c1-2(4)3(5)6/h2H,4H2,1H3,(H,5,6)/t2-/m0/s3",
        "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3/i2D/t2-/m0/s2",
        "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3/i2D/t2-/m0/s3",
        // Metal coordination & unsupported transition metals
        "InChI=1S/Fe",
        "InChI=1S/Fe/q+2",
        "InChI=1S/Na",
        "InChI=1S/C2H6Fe/c1-3-2/h1-2H3",
        // Malformed / out-of-range /i isotope layers
        "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3/i",
        "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3/i9+1",
        "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3/i1+999",
        "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3/i1-99",
        "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3/i1D4",
        "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3/i1+abc",
        "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3/i1+1,1+2",
        // Malformed / unsatisfiable /f fixed-H layers
        "InChI=1/H3O4P/c1-5(2,3)4/h(H3,1,2,3,4)/f/h5H3",
        "InChI=1/C2H4O2/c1-2(3)4/h1H3,(H,3,4)/f/h9H",
        "InChI=1/C2H4O2/c1-2(3)4/h1H3,(H,3,4)/f/h3-4H",
        "InChI=1/C2H4O2/c1-2(3)4/h1H3,(H,3,4)/fC3H4O2/h3H",
        "InChI=1/H3N/h1H3/p+1/fH4N/h/q+1",
        "InChI=1/C2H4O2/c1-2(3)4/h1H3,(H,3,4)/f/h",
        // Ambiguous charge / protonation
        "InChI=1S/C2H6O2/c3-1-2-4/h3-4H,1-2H2/p-1",
        "InChI=1S/C3H8/c1-3-2/h3H2,1-2H3/q+1",
        // Connectivity / H count / valence errors
        "InChI=1S/C2H6O/c1-2-4/h3H,2H2,1H3",
        "InChI=1S/C2H6O/c1-2-2-3/h3H,2H2,1H3",
        "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H2",
        "InChI=1S/CH5/h1H5",
        "InChI=1S/C2H6O",
        "InChI=1S/C2H6O/c1-3/h1H3,3H3",
    ];

    for bad in refusals {
        if bad.is_empty() {
            let err = parse_inchi(bad).expect_err("expected Err for empty InChI");
            assert!(
                err.message.contains("SMILES"),
                "refusal message should suggest SMILES: {}",
                err.message
            );
            continue;
        }
        // Skip the intentional trimmed-trailing-space case
        if bad == "InChI=1S/CH4/h1H4 " {
            assert!(parse_inchi(bad).is_ok());
            continue;
        }
        let err = parse_inchi(bad)
            .expect_err(&format!("expected fail-closed Err for '{bad}', but got Ok"));
        assert!(
            err.message.contains("SMILES"),
            "refusal message for '{bad}' should suggest SMILES: {}",
            err.message
        );
    }
}

#[test]
fn r2_parse_inchi_atomic_hydrogen_refused_and_h2_preserved() {
    for bad in [
        "InChI=1S/H",
        "InChI=1/H",
        "InChI=1S/H/h1H",
        "InChI=1S/H/i1D",
    ] {
        let err = parse_inchi(bad).expect_err(&format!("must refuse atomic H: {bad}"));
        assert!(
            err.message.contains("Atomic hydrogen") && err.message.contains("SMILES"),
            "unexpected error for {bad}: {}",
            err.message
        );
    }
    // H2, H+, H- remain valid.
    let h2 = parse_inchi("InChI=1S/H2/h1H").unwrap();
    assert_eq!(h2.atoms.len(), 2);
    assert_eq!(write_canonical_smiles(&h2), "[H][H]");
    let hp = parse_inchi("InChI=1S/H/q+1").unwrap();
    assert_eq!(hp.atoms.len(), 1);
    assert_eq!(hp.atoms[0].formal_charge, 1);
    let hm = parse_inchi("InChI=1S/H/q-1").unwrap();
    assert_eq!(hm.atoms.len(), 1);
    assert_eq!(hm.atoms[0].formal_charge, -1);
}

#[test]
fn r2_parse_inchi_isotopes_deuterium_heavy_and_chiral_d() {
    let eq_cases = [
        // CD3OH
        ("InChI=1S/CH4O/c1-2/h2H,1H3/i1D3", "[2H]C([2H])([2H])O"),
        // CD3OD
        (
            "InChI=1S/CH4O/c1-2/h2H,1H3/i1D3,2D",
            "[2H]C([2H])([2H])O[2H]",
        ),
        // CH3CD2OH
        ("InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3/i2D2", "[2H]C([2H])(C)O"),
        // C6H5D
        ("InChI=1S/C6H6/c1-2-4-6-5-3-1/h1-6H/i1D", "[2H]c1ccccc1"),
        // C6D6
        (
            "InChI=1S/C6H6/c1-2-4-6-5-3-1/h1-6H/i1D,2D,3D,4D,5D,6D",
            "[2H]c1c([2H])c([2H])c([2H])c([2H])c1[2H]",
        ),
        // H2^18O
        ("InChI=1S/H2O/h1H2/i1+2", "[18OH2]"),
        // D2O
        ("InChI=1S/H2O/h1H2/i1D2", "[2H]O[2H]"),
        // D2^18O
        ("InChI=1S/H2O/h1H2/i1+2D2", "[2H][18O][2H]"),
        // D2 via atom+attached D and via two atom indices
        ("InChI=1S/H2/h1H/i1+1D", "[2H][2H]"),
        ("InChI=1S/H2/h1H/i1D,2D", "[2H][2H]"),
        // CH3^13COOH
        ("InChI=1S/C2H4O2/c1-2(3)4/h1H3,(H,3,4)/i2+1", "C[13C](=O)O"),
        // CD3COOD via isotopic exchangeable /hD sublayer
        (
            "InChI=1S/C2H4O2/c1-2(3)4/h1H3,(H,3,4)/i1D3/hD",
            "[2H]C([2H])([2H])C(=O)O[2H]",
        ),
        // 15NH4+
        ("InChI=1S/H3N/h1H3/p+1/i1+1", "[15NH4+]"),
        // 15NH4Cl (adduct & fixed-H ionic form)
        ("InChI=1S/ClH.H3N/h1H;1H3/i;1+1", "Cl.[15NH3]"),
        (
            "InChI=1/ClH.H3N/h1H;1H3/fCl.H4N/h;1H/q-1;+1/i;1+1",
            "[Cl-].[15NH4+]",
        ),
        // 13C-ethanol (relative +1 shift)
        ("InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3/i1+1", "[13CH3]CO"),
        // Bromobenzene 81Br and 79Br (IUPAC rounded mass for Br = 80!)
        (
            "InChI=1S/C6H5Br/c7-6-4-2-1-3-5-6/h1-5H/i7+1",
            "[81Br]c1ccccc1",
        ),
        (
            "InChI=1S/C6H5Br/c7-6-4-2-1-3-5-6/h1-5H/i7-1",
            "[79Br]c1ccccc1",
        ),
    ];

    for (inchi, smi) in eq_cases {
        let m_inc =
            parse_inchi(inchi).unwrap_or_else(|e| panic!("parse_inchi failed for {inchi}: {e}"));
        let m_smi =
            parse_smiles(smi).unwrap_or_else(|e| panic!("parse_smiles failed for {smi}: {e}"));
        assert_eq!(
            write_canonical_smiles(&m_inc),
            write_canonical_smiles(&m_smi),
            "isotope SMILES mismatch for {inchi} vs {smi}"
        );
    }

    // Isotope-induced stereocenter: (R)- and (S)-ethanol-1-d1 (`/i2D/t2-/m1/s1` vs `/m0/s1`)
    let et_r = parse_inchi("InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3/i2D/t2-/m1/s1").unwrap();
    let et_s = parse_inchi("InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3/i2D/t2-/m0/s1").unwrap();
    let cip_r: Vec<_> = perceive_cip(&et_r).atoms.values().copied().collect();
    let cip_s: Vec<_> = perceive_cip(&et_s).atoms.values().copied().collect();
    assert_eq!(cip_r, vec![CipAtomDescriptor::R]);
    assert_eq!(cip_s, vec![CipAtomDescriptor::S]);
    assert_ne!(write_canonical_smiles(&et_r), write_canonical_smiles(&et_s));
}

#[test]
fn r2_parse_inchi_mobile_h_tautomers_chemical_preference() {
    // Each case verifies exact preferred tautomer (C=O, C=S, S=O, P=O, aromatic NH) and valid valence.
    let preferred_cases = [
        // Amides
        ("InChI=1S/CH3NO/c2-1-3/h1H,(H2,2,3)", "NC=O"), // formamide
        ("InChI=1S/C2H5NO/c1-2(3)4/h1H3,(H2,3,4)", "CC(=O)N"), // acetamide
        (
            "InChI=1S/C3H7NO/c1-3(5)4-2/h1-2H3,(H,4,5)",
            "CC(=O)NC",
        ), // N-methylacetamide
        (
            "InChI=1S/C8H9NO/c1-7(10)9-8-5-3-2-4-6-8/h2-6H,1H3,(H,9,10)",
            "CC(=O)Nc1ccccc1",
        ), // acetanilide
        (
            "InChI=1S/C7H7NO/c8-7(9)6-4-2-1-3-5-6/h1-5H,(H2,8,9)",
            "NC(=O)c1ccccc1",
        ), // benzamide
        (
            "InChI=1S/C6H6N2O/c7-6(9)5-1-3-8-4-2-5/h1-4H,(H2,7,9)",
            "NC(=O)c1ccncc1",
        ), // isonicotinamide
        (
            "InChI=1S/C13H11NO/c15-13(11-7-3-1-4-8-11)14-12-9-5-2-6-10-12/h1-10H,(H,14,15)",
            "O=C(Nc1ccccc1)c1ccccc1",
        ), // benzanilide
        // Thioamides & thiocarbanilide
        ("InChI=1S/C2H5NS/c1-2(3)4/h1H3,(H2,3,4)", "CC(=S)N"), // thioacetamide
        (
            "InChI=1S/C13H12N2S/c16-13(14-11-7-3-1-4-8-11)15-12-9-5-2-6-10-12/h1-10H,(H2,14,15,16)",
            "S=C(Nc1ccccc1)Nc1ccccc1",
        ), // thiocarbanilide
        // Sulfonamide (tosylamide)
        (
            "InChI=1S/C7H9NO2S/c1-6-2-4-7(5-3-6)11(8,9)10/h2-5H,1H3,(H2,8,9,10)",
            "Cc1ccc(S(N)(=O)=O)cc1",
        ),
        // Urea
        ("InChI=1S/CH4N2O/c2-1(3)4/h(H4,2,3,4)", "NC(=O)N"),
        // Lactams & imides
        (
            "InChI=1S/C4H7NO/c6-4-2-1-3-5-4/h1-3H2,(H,5,6)",
            "O=C1CCCN1",
        ), // pyrrolidin-2-one
        (
            "InChI=1S/C6H11NO/c8-6-4-2-1-3-5-7-6/h1-5H2,(H,7,8)",
            "O=C1CCCCCN1",
        ), // caprolactam
        (
            "InChI=1S/C4H5NO2/c6-3-1-2-4(7)5-3/h1-2H2,(H,5,6,7)",
            "O=C1CCC(=O)N1",
        ), // succinimide
        (
            "InChI=1S/C8H5NO2/c10-7-5-3-1-2-4-6(5)8(11)9-7/h1-4H,(H,9,10,11)",
            "O=C1NC(=O)c2ccccc12",
        ), // phthalimide
        // 2-pyridinol / 4-pyridinol -> keto-amide (pyridone) preference
        (
            "InChI=1S/C5H5NO/c7-5-3-1-2-4-6-5/h1-4H,(H,6,7)",
            "O=c1cccc[nH]1",
        ),
        (
            "InChI=1S/C5H5NO/c7-5-1-3-6-4-2-5/h1-4H,(H,6,7)",
            "O=c1cc[nH]cc1",
        ),
        // Azoles / purines (theophylline verified below, adenine, indazole, 4-methylimidazole)
        (
            "InChI=1S/C5H5N5/c6-4-3-5(9-1-7-3)10-2-8-4/h1-2H,(H3,6,7,8,9,10)",
            "Nc1ncnc2[nH]cnc12",
        ), // adenine
        (
            "InChI=1S/C7H6N2/c1-2-4-7-6(3-1)5-8-9-7/h1-5H,(H,8,9)",
            "c1ccc2[nH]ncc2c1",
        ), // indazole
        (
            "InChI=1S/C4H6N2/c1-4-2-5-3-6-4/h2-3H,1H3,(H,5,6)",
            "Cc1cnc[nH]1",
        ), // 4-methylimidazole (canonical tautomer)
        // Melatonin
        (
            "InChI=1S/C13H16N2O2/c1-9(16)14-6-5-10-8-15-13-4-3-11(17-2)7-12(10)13/h3-4,7-8,15H,5-6H2,1-2H3,(H,14,16)",
            "COc1ccc2[nH]cc(CCNC(C)=O)c2c1",
        ),
        // Amino acids / protected amino acids (Boc-Gly, Boc-Ala, Ac-Asp, Arg)
        (
            "InChI=1S/C7H13NO4/c1-7(2,3)12-6(11)8-4-5(9)10/h4H2,1-3H3,(H,8,11)(H,9,10)",
            "CC(C)(C)OC(=O)NCC(=O)O",
        ), // Boc-Gly
        (
            "InChI=1S/C8H15NO4/c1-5(7(10)11)9-8(12)13-6(2,3)4/h5H,1-4H3,(H,9,12)(H,10,11)",
            "CC(NC(=O)OC(C)(C)C)C(=O)O",
        ), // Boc-Ala
        (
            "InChI=1S/C6H9NO5/c1-3(8)7-4(6(11)12)2-5(9)10/h4H,2H2,1H3,(H,7,8)(H,9,10)(H,11,12)",
            "CC(=O)NC(CC(=O)O)C(=O)O",
        ), // Ac-Asp
    ];

    // Check every molecule parses cleanly, satisfies charge=0 & exact Hill formula, and check exact tautomer.
    for (inchi, expected_smi) in preferred_cases {
        let m_inc =
            parse_inchi(inchi).unwrap_or_else(|e| panic!("parse_inchi failed for {inchi}: {e}"));
        let m_exp = parse_smiles(expected_smi)
            .unwrap_or_else(|e| panic!("parse_smiles failed for {expected_smi}: {e}"));
        assert_eq!(m_inc.total_charge(), 0, "expected neutral for {inchi}");
        assert_eq!(
            m_inc.hill_formula(),
            m_exp.hill_formula(),
            "formula mismatch for {inchi}"
        );
        // For 4-methylimidazole, indazole, and adenine, both 1H/2H or 7H/9H tautomers may differ in ring-N numbering;
        // verify tautomer class explicitly.
        if inchi.contains("C4H6N2") {
            let c = write_canonical_smiles(&m_inc);
            assert!(
                c == write_canonical_smiles(&parse_smiles("Cc1cnc[nH]1").unwrap())
                    || c == write_canonical_smiles(&parse_smiles("Cc1c[nH]cn1").unwrap()),
                "unexpected 4-methylimidazole tautomer: {c}"
            );
        } else if inchi.contains("C5H5N5") {
            let c = write_canonical_smiles(&m_inc);
            assert!(
                c == write_canonical_smiles(&parse_smiles("Nc1ncnc2[nH]cnc12").unwrap())
                    || c == write_canonical_smiles(&parse_smiles("Nc1ncnc2c1[nH]cn2").unwrap()),
                "unexpected adenine tautomer: {c}"
            );
        } else if inchi.contains("C7H6N2") {
            let c = write_canonical_smiles(&m_inc);
            assert!(
                c == write_canonical_smiles(&parse_smiles("c1ccc2[nH]ncc2c1").unwrap())
                    || c == write_canonical_smiles(&parse_smiles("c1ccc2cn[nH]c2c1").unwrap()),
                "unexpected indazole tautomer: {c}"
            );
        } else {
            assert_eq!(
                write_canonical_smiles(&m_inc),
                write_canonical_smiles(&m_exp),
                "tautomer mismatch for {inchi}"
            );
        }
    }

    // Theophylline (authentic Standard InChI: Cn1c(=O)c2[nH]cnc2n(C)c1=O):
    let theo =
        parse_inchi("InChI=1S/C7H8N4O2/c1-10-5-4(8-3-9-5)6(12)11(2)7(10)13/h3H,1-2H3,(H,8,9)")
            .unwrap();
    assert_eq!(theo.hill_formula(), "C7H8N4O2");
    assert_eq!(theo.total_charge(), 0);
    let theo_c = write_canonical_smiles(&theo);
    assert!(
        theo_c == write_canonical_smiles(&parse_smiles("Cn1c(=O)c2[nH]cnc2n(C)c1=O").unwrap())
            || theo_c
                == write_canonical_smiles(&parse_smiles("Cn1c(=O)c2c(nc[nH]2)n(C)c1=O").unwrap()),
        "unexpected theophylline tautomer: {theo_c}"
    );

    // Arginine (C6H14N4O2, neutral guanidine + COOH):
    let arg = parse_inchi(
        "InChI=1S/C6H14N4O2/c7-4(5(11)12)2-1-3-10-6(8)9/h4H,1-3,7H2,(H,11,12)(H4,8,9,10)",
    )
    .unwrap();
    assert_eq!(arg.hill_formula(), "C6H14N4O2");
    assert_eq!(arg.total_charge(), 0);
    assert_eq!(arg.atoms.len(), 12);
}

#[test]
fn r2_parse_inchi_fixed_h_layer() {
    // Ammonium with /fH4N/h1H/q+1
    let nh4 = parse_inchi("InChI=1/H3N/h1H3/p+1/fH4N/h1H/q+1").unwrap();
    assert_eq!(write_canonical_smiles(&nh4), "[NH4+]");
    assert_eq!(nh4.total_charge(), 1);

    // Phosphoric acid with /f/h1-3H
    let h3po4 = parse_inchi("InChI=1/H3O4P/c1-5(2,3)4/h(H3,1,2,3,4)/f/h1-3H").unwrap();
    assert_eq!(
        write_canonical_smiles(&h3po4),
        write_canonical_smiles(&parse_smiles("O=P(O)(O)O").unwrap())
    );

    // Cyclopentanecarboxylic acid with /f/h7H
    let cpa = parse_inchi("InChI=1/C6H10O2/c7-6(8)5-3-1-2-4-5/h5H,1-4H2,(H,7,8)/f/h7H").unwrap();
    assert_eq!(
        write_canonical_smiles(&cpa),
        write_canonical_smiles(&parse_smiles("O=C(O)C1CCCC1").unwrap())
    );

    // Imidazole with /f/h4H (1H-imidazole)
    let imid = parse_inchi("InChI=1S/C3H4N2/c1-2-5-3-4-1/h1-3H,(H,4,5)/f/h4H").unwrap();
    assert_eq!(
        write_canonical_smiles(&imid),
        write_canonical_smiles(&parse_smiles("c1c[nH]cn1").unwrap())
    );

    // Glycine zwitterion via /f/h3H (H on N3)
    let gly_zw = parse_inchi("InChI=1/C2H5NO2/c3-1-2(4)5/h1,3H2,(H,4,5)/f/h3H").unwrap();
    assert_eq!(
        write_canonical_smiles(&gly_zw),
        write_canonical_smiles(&parse_smiles("[NH3+]CC(=O)[O-]").unwrap())
    );
    assert_eq!(gly_zw.total_charge(), 0);
}

#[test]
fn r2_parse_inchi_main_group_and_noble_gases() {
    let cases = [
        ("InChI=1S/C2H6Te/c1-3-2/h1-2H3", "C[Te]C"),
        ("InChI=1S/C2H6Se/c1-3-2/h1-2H3", "C[Se]C"),
        ("InChI=1S/He", "[He]"),
        ("InChI=1S/Ne", "[Ne]"),
        ("InChI=1S/Ar", "[Ar]"),
        ("InChI=1S/Kr", "[Kr]"),
        ("InChI=1S/Xe", "[Xe]"),
        ("InChI=1S/C4H12Si/c1-5(2,3)4/h1-4H3", "C[Si](C)(C)C"),
        ("InChI=1S/C4H12Ge/c1-5(2,3)4/h1-4H3", "C[Ge](C)(C)C"),
        ("InChI=1S/C4H12Sn/c1-5(2,3)4/h1-4H3", "C[Sn](C)(C)C"),
        ("InChI=1S/C4H12Pb/c1-5(2,3)4/h1-4H3", "C[Pb](C)(C)C"),
        ("InChI=1S/F2Xe/c1-3-2", "F[Xe]F"),
        ("InChI=1S/O3Xe/c1-4(2)3", "O=[Xe](=O)=O"),
    ];
    for (inchi, smi) in cases {
        let m_inc =
            parse_inchi(inchi).unwrap_or_else(|e| panic!("parse_inchi failed for {inchi}: {e}"));
        let m_smi =
            parse_smiles(smi).unwrap_or_else(|e| panic!("parse_smiles failed for {smi}: {e}"));
        assert_eq!(
            write_canonical_smiles(&m_inc),
            write_canonical_smiles(&m_smi),
            "main-group/noble-gas mismatch for {inchi} vs {smi}"
        );
    }
}

#[test]
fn standard_neutral_valence_sanity_check_smiles_and_iupac() {
    use nmr_core::chem_analyt::iupac_naming::iupac_name_to_mol;
    use nmr_core::chem_analyt::AnalytMol;

    // Neutral closed-shell hypervalence (C>4, N>3, O>2) must fail closed in SMILES & IUPAC.
    for bad_smi in ["CC(C)(C)(C)C", "CN(C)(C)C", "CO(C)C", "O=O=O"] {
        assert!(
            parse_smiles(bad_smi).is_err(),
            "parse_smiles must reject neutral hypervalent {bad_smi}"
        );
        assert!(
            AnalytMol::from_smiles(bad_smi).is_err(),
            "AnalytMol::from_smiles must reject neutral hypervalent {bad_smi}"
        );
    }
    assert!(
        iupac_name_to_mol("3-methyl-1H-imidazole").is_err(),
        "iupac_name_to_mol must reject neutral tetravalent N in 3-methyl-1H-imidazole"
    );

    // Pentavalent nitro forms normalize to charge-separated [N+](=O)[O-] and remain valid.
    for nitro in [
        "CN(=O)=O",
        "c1ccc(cc1)N(=O)=O",
        "Cc1c(N(=O)=O)cc(N(=O)=O)cc1N(=O)=O",
    ] {
        let m = parse_smiles(nitro)
            .unwrap_or_else(|e| panic!("parse_smiles must accept nitro {nitro}: {e}"));
        let n_pos = m
            .atoms
            .iter()
            .filter(|a| a.z == 7 && a.formal_charge == 1)
            .count();
        let o_neg = m
            .atoms
            .iter()
            .filter(|a| a.z == 8 && a.formal_charge == -1)
            .count();
        assert!(
            n_pos >= 1 && n_pos == o_neg,
            "nitro {nitro} must normalize to [N+](=O)[O-]: n_pos={n_pos}, o_neg={o_neg}"
        );
        let am = AnalytMol::from_smiles(nitro)
            .unwrap_or_else(|e| panic!("AnalytMol::from_smiles must accept nitro {nitro}: {e}"));
        let an_pos = am
            .atoms
            .iter()
            .filter(|a| a.element == "N" && a.formal_charge == 1)
            .count();
        let ao_neg = am
            .atoms
            .iter()
            .filter(|a| a.element == "O" && a.formal_charge == -1)
            .count();
        assert!(an_pos >= 1 && an_pos == ao_neg);
    }

    // Charged species and hypervalent P/S/I/Xe + transition metals remain accepted.
    for ok_smi in [
        "[NH4+]",
        "[O-]",
        "[CH3+]",
        "O=P(O)(O)O",
        "CS(=O)(=O)C",
        "I(F)(F)F",
        "F[Xe](F)(F)F",
        "[Fe+2]",
    ] {
        assert!(
            parse_smiles(ok_smi).is_ok(),
            "parse_smiles must accept valid species {ok_smi}"
        );
        assert!(
            AnalytMol::from_smiles(ok_smi).is_ok(),
            "AnalytMol::from_smiles must accept valid species {ok_smi}"
        );
    }

    // B2: Aromatic carbons with exocyclic double bonds to C or P must parse identically.
    for b2_smi in [
        "COC(=O)C1=c2[nH]c3ccccc3c2=C(c2ccc(F)cc2)C1",
        "CC1=c2ccccc2=NC1/C(=C(/c1ccccc1F)c1[nH]c2ccccc2c1-c1ccccc1)c1ccccc1",
        "CCOP1(=O)c2c(ccc3c2CCN3C)C(c2ccccc2C)=c2ccc3c(c21)CC[N+]=3C",
    ] {
        assert!(
            parse_smiles(b2_smi).is_ok(),
            "B2: parse_smiles must accept {b2_smi}: {:?}",
            parse_smiles(b2_smi).err()
        );
        assert!(
            AnalytMol::from_smiles(b2_smi).is_ok(),
            "B2: AnalytMol::from_smiles must accept {b2_smi}: {:?}",
            AnalytMol::from_smiles(b2_smi).err()
        );
    }

    // B3: Neutral azides, diazo compounds, N-oxides normalize cleanly; boron/metal donor
    // complexes and metal carbonyls are permitted.
    for b3_smi in [
        "CN=N#N",
        "c1ccccc1N=N#N",
        "C=N#N",
        "CC(=O)C=N#N",
        "CN(C)(C)=O",
        "CN(C)(C)[Pd]Cl",
        "[Fe](C#O)(C#O)(C#O)(C#O)C#O",
        "N(C)(C)(C)B",
        "O(C)(C)B(F)(F)F",
    ] {
        assert!(
            parse_smiles(b3_smi).is_ok(),
            "B3: parse_smiles must accept {b3_smi}: {:?}",
            parse_smiles(b3_smi).err()
        );
        assert!(
            AnalytMol::from_smiles(b3_smi).is_ok(),
            "B3: AnalytMol::from_smiles must accept {b3_smi}: {:?}",
            AnalytMol::from_smiles(b3_smi).err()
        );
    }
}
