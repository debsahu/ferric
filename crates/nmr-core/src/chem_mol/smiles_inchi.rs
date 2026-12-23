//! OpenSMILES v1.0 parser/canonicalizer, reaction SMILES, FIPS 180-4 SHA-256,
//! and honest IUPAC Standard InChI / InChIKey reference bridge.
//!
//! Provenance:
//! - OpenSMILES Specification v1.0 (Craig A. James et al.).
//! - Canonicalization: Weininger, *J. Chem. Inf. Comput. Sci.* 1988, 28, 31–36;
//!   Weininger, Weininger & Weininger, *J. Chem. Inf. Comput. Sci.* 1989, 29, 97–101.
//! - SHA-256: NIST FIPS 180-4.
//! - InChI / InChIKey honest contract (Spec 26 §3.2): emits `InChI=1S/...` or
//!   27-character `14-10-1` InChIKey **exclusively** for the 11 published IUPAC
//!   reference molecules verified verbatim against Heller et al., *J. Cheminform.* 2015, 7:23.
//!   All other molecules emit a clearly labeled neutral structural identifier/hash
//!   (`FERRIC-STRUCT:...` / `FERRIC-HASH-...`) with no `InChI=1S/` prefix and no `14-10-1` format.

use super::graph::{
    atomic_number_from_symbol, symbol_from_atomic_number, Atom, BondKind, ChemDocument, ChemError,
    DoubleBondGeometry, Molecule, Radical, ReactionArrow, ReactionArrowKind, TetrahedralParity,
};
use super::layout::clean_2d;
use super::stereo::{
    is_double_bond_stereogenic, kekulize, perceive_aromaticity, perceive_cip, perceive_sssr,
    permutation_is_odd, CipAtomDescriptor, CipBondDescriptor,
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

/// The 11 published IUPAC Standard InChI / InChIKey reference entries from Spec 26 §3.2.
const VERIFIED_INCHI_REFS: &[(&str, &str, &str)] = &[
    (
        "C",
        "InChI=1S/CH4/h1H4",
        "VNWKTOKETHGBQD-UHFFFAOYSA-N",
    ),
    (
        "O",
        "InChI=1S/H2O/h1H2",
        "XLYOFNOQVPJJNP-UHFFFAOYSA-N",
    ),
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

fn verified_canonical_table() -> &'static Vec<(String, &'static str, &'static str, &'static str)> {
    static TABLE: OnceLock<Vec<(String, &'static str, &'static str, &'static str)>> =
        OnceLock::new();
    TABLE.get_or_init(|| {
        VERIFIED_INCHI_REFS
            .iter()
            .filter_map(|&(smi, inchi, key)| {
                let m = parse_smiles(smi).ok()?;
                let can = write_canonical_smiles(&m);
                Some((can, smi, inchi, key))
            })
            .collect()
    })
}

#[derive(Clone, Copy, Debug)]
enum PendingBondKind {
    None,
    Single,
    Double,
    Triple,
    Aromatic,
    Up,
    Down,
}

#[derive(Clone, Copy, Debug)]
enum ChiralSlot {
    Atom(usize),
    ImplicitH,
    RingPlaceholder(usize),
}

struct PendingChirality {
    atom: usize,
    clockwise: bool,
    slots: Vec<ChiralSlot>,
}

struct RingClosure {
    atom: usize,
    bond: PendingBondKind,
    placeholder_id: usize,
}

/// Parse an OpenSMILES v1.0 string into a `Molecule` with generated 2D coordinates.
pub fn parse_smiles(smiles: &str) -> Result<Molecule, ChemError> {
    let s = smiles.trim();
    if s.is_empty() {
        return Err(ChemError::new("Empty SMILES string"));
    }
    let bytes = s.as_bytes();
    let mut pos = 0usize;
    let mut mol = Molecule::new();

    let mut cur_atom: Option<usize> = None;
    let mut pending_bond = PendingBondKind::None;
    let mut branch_stack: Vec<Option<usize>> = Vec::new();
    let mut open_rings: BTreeMap<u16, RingClosure> = BTreeMap::new();
    let mut next_placeholder_id = 0usize;
    let mut chiral_records: Vec<PendingChirality> = Vec::new();
    let mut atom_to_chiral_idx: BTreeMap<usize, usize> = BTreeMap::new();
    let mut resolved_placeholders: BTreeMap<usize, usize> = BTreeMap::new();
    // Directional bond records: (from, to, is_up).
    let mut dir_bonds: Vec<(usize, usize, bool)> = Vec::new();

    let add_bond_between = |mol: &mut Molecule,
                            a: usize,
                            b: usize,
                            pb: PendingBondKind,
                            dir_bonds: &mut Vec<(usize, usize, bool)>|
     -> Result<usize, ChemError> {
        let kind = match pb {
            PendingBondKind::None => {
                if mol.atoms[a].aromatic && mol.atoms[b].aromatic {
                    BondKind::Aromatic
                } else {
                    BondKind::Single
                }
            }
            PendingBondKind::Single => BondKind::Single,
            PendingBondKind::Double => BondKind::Double,
            PendingBondKind::Triple => BondKind::Triple,
            PendingBondKind::Aromatic => BondKind::Aromatic,
            PendingBondKind::Up => {
                dir_bonds.push((a, b, true));
                BondKind::Single
            }
            PendingBondKind::Down => {
                dir_bonds.push((a, b, false));
                BondKind::Single
            }
        };
        if a == b {
            return Err(ChemError::new("Self-loop bond in SMILES"));
        }
        Ok(mol.add_bond(a, b, kind))
    };

    while pos < bytes.len() {
        match bytes[pos] {
            b'(' => {
                branch_stack.push(cur_atom);
                pos += 1;
            }
            b')' => {
                let Some(prev) = branch_stack.pop() else {
                    return Err(ChemError::new("Unmatched ')' in SMILES"));
                };
                cur_atom = prev;
                pending_bond = PendingBondKind::None;
                pos += 1;
            }
            b'.' => {
                cur_atom = None;
                pending_bond = PendingBondKind::None;
                pos += 1;
            }
            b'-' => {
                pending_bond = PendingBondKind::Single;
                pos += 1;
            }
            b'=' => {
                pending_bond = PendingBondKind::Double;
                pos += 1;
            }
            b'#' => {
                pending_bond = PendingBondKind::Triple;
                pos += 1;
            }
            b':' => {
                pending_bond = PendingBondKind::Aromatic;
                pos += 1;
            }
            b'/' => {
                pending_bond = PendingBondKind::Up;
                pos += 1;
            }
            b'\\' => {
                pending_bond = PendingBondKind::Down;
                pos += 1;
            }
            b'0'..=b'9' | b'%' => {
                let Some(a) = cur_atom else {
                    return Err(ChemError::new(
                        "Ring closure without preceding atom in SMILES",
                    ));
                };
                let digit = if bytes[pos] == b'%' {
                    if pos + 2 >= bytes.len()
                        || !bytes[pos + 1].is_ascii_digit()
                        || !bytes[pos + 2].is_ascii_digit()
                    {
                        return Err(ChemError::new("Invalid '%nn' ring closure in SMILES"));
                    }
                    let d =
                        ((bytes[pos + 1] - b'0') as u16) * 10 + ((bytes[pos + 2] - b'0') as u16);
                    pos += 3;
                    d
                } else {
                    let d = (bytes[pos] - b'0') as u16;
                    pos += 1;
                    d
                };

                if let Some(rc) = open_rings.remove(&digit) {
                    let bond_to_use = match (rc.bond, pending_bond) {
                        (PendingBondKind::None, p) => p,
                        (p, PendingBondKind::None) => p,
                        (p, _) => p,
                    };
                    add_bond_between(&mut mol, rc.atom, a, bond_to_use, &mut dir_bonds)?;
                    resolved_placeholders.insert(rc.placeholder_id, a);
                    if let Some(&ci) = atom_to_chiral_idx.get(&a) {
                        chiral_records[ci].slots.push(ChiralSlot::Atom(rc.atom));
                    }
                } else {
                    let pid = next_placeholder_id;
                    next_placeholder_id += 1;
                    open_rings.insert(
                        digit,
                        RingClosure {
                            atom: a,
                            bond: pending_bond,
                            placeholder_id: pid,
                        },
                    );
                    if let Some(&ci) = atom_to_chiral_idx.get(&a) {
                        chiral_records[ci]
                            .slots
                            .push(ChiralSlot::RingPlaceholder(pid));
                    }
                }
                pending_bond = PendingBondKind::None;
            }
            b'[' => {
                let (atom, chiral_opt, has_impl_h, next_pos) = parse_bracket_atom(bytes, pos)?;
                pos = next_pos;
                let idx = mol.add_atom(atom);
                if let Some(prev) = cur_atom {
                    add_bond_between(&mut mol, prev, idx, pending_bond, &mut dir_bonds)?;
                    if let Some(&ci) = atom_to_chiral_idx.get(&prev) {
                        chiral_records[ci].slots.push(ChiralSlot::Atom(idx));
                    }
                }
                if let Some(clockwise) = chiral_opt {
                    let mut slots = Vec::with_capacity(4);
                    if let Some(prev) = cur_atom {
                        slots.push(ChiralSlot::Atom(prev));
                    }
                    if has_impl_h {
                        slots.push(ChiralSlot::ImplicitH);
                    }
                    let ci = chiral_records.len();
                    chiral_records.push(PendingChirality {
                        atom: idx,
                        clockwise,
                        slots,
                    });
                    atom_to_chiral_idx.insert(idx, ci);
                }
                cur_atom = Some(idx);
                pending_bond = PendingBondKind::None;
            }
            c => {
                let (atom, consumed) = parse_organic_atom(&bytes[pos..], c)?;
                pos += consumed;
                let idx = mol.add_atom(atom);
                if let Some(prev) = cur_atom {
                    add_bond_between(&mut mol, prev, idx, pending_bond, &mut dir_bonds)?;
                    if let Some(&ci) = atom_to_chiral_idx.get(&prev) {
                        chiral_records[ci].slots.push(ChiralSlot::Atom(idx));
                    }
                }
                cur_atom = Some(idx);
                pending_bond = PendingBondKind::None;
            }
        }
    }

    if !branch_stack.is_empty() {
        return Err(ChemError::new("Unclosed '(' branch in SMILES"));
    }
    if !open_rings.is_empty() {
        return Err(ChemError::new("Unclosed ring closure digit in SMILES"));
    }

    // Finalize tetrahedral parity records.
    for rec in chiral_records {
        let mut resolved = Vec::with_capacity(4);
        for slot in rec.slots {
            match slot {
                ChiralSlot::Atom(a) => resolved.push(a),
                ChiralSlot::ImplicitH => resolved.push(usize::MAX),
                ChiralSlot::RingPlaceholder(pid) => {
                    if let Some(&a) = resolved_placeholders.get(&pid) {
                        resolved.push(a);
                    }
                }
            }
        }
        if resolved.len() == 4 {
            mol.atoms[rec.atom].parity = Some(TetrahedralParity {
                neighbors: [resolved[0], resolved[1], resolved[2], resolved[3]],
                clockwise: rec.clockwise,
            });
        } else if resolved.len() == 3 {
            // Lone-pair center (e.g., chiral sulfoxide).
            mol.atoms[rec.atom].parity = Some(TetrahedralParity {
                neighbors: [resolved[0], resolved[1], resolved[2], usize::MAX - 1],
                clockwise: rec.clockwise,
            });
        }
    }

    // Finalize E/Z double-bond geometry from directional `/` and `\` bonds.
    for bi in 0..mol.bonds.len() {
        if mol.bonds[bi].kind != BondKind::Double {
            continue;
        }
        let a = mol.bonds[bi].a;
        let b = mol.bonds[bi].b;
        // Find a directional bond incident to `a` (giving direction of ref_a relative to `a`).
        let find_dir = |end: usize, other: usize| -> Option<(usize, bool)> {
            for &(from, to, is_up) in &dir_bonds {
                if from == end && to != other {
                    // end / to => `to` is UP relative to `end`.
                    return Some((to, is_up));
                }
                if to == end && from != other {
                    // from / end => `end` is UP relative to `from`, so `from` is DOWN relative to `end`.
                    return Some((from, !is_up));
                }
            }
            None
        };
        if let (Some((ref_a, a_up)), Some((ref_b, b_up))) = (find_dir(a, b), find_dir(b, a)) {
            mol.bonds[bi].double_geometry = if a_up == b_up {
                DoubleBondGeometry::Cis { ref_a, ref_b }
            } else {
                DoubleBondGeometry::Trans { ref_a, ref_b }
            };
        }
    }

    // Mark atoms attached to aromatic bonds as aromatic.
    for b in &mol.bonds {
        if b.kind == BondKind::Aromatic {
            mol.atoms[b.a].aromatic = true;
            mol.atoms[b.b].aromatic = true;
        }
    }

    clean_2d(&mut mol);
    Ok(mol)
}

fn parse_organic_atom(slice: &[u8], first: u8) -> Result<(Atom, usize), ChemError> {
    match first {
        b'C' => {
            if slice.get(1) == Some(&b'l') {
                Ok((Atom::new("Cl"), 2))
            } else {
                Ok((Atom::new("C"), 1))
            }
        }
        b'B' => {
            if slice.get(1) == Some(&b'r') {
                Ok((Atom::new("Br"), 2))
            } else {
                Ok((Atom::new("B"), 1))
            }
        }
        b'N' => Ok((Atom::new("N"), 1)),
        b'O' => Ok((Atom::new("O"), 1)),
        b'P' => Ok((Atom::new("P"), 1)),
        b'S' => Ok((Atom::new("S"), 1)),
        b'F' => Ok((Atom::new("F"), 1)),
        b'I' => Ok((Atom::new("I"), 1)),
        b'*' => Ok((Atom::new("*"), 1)),
        b'b' | b'c' | b'n' | b'o' | b'p' | b's' => {
            let sym = (first.to_ascii_uppercase() as char).to_string();
            let mut a = Atom::new(&sym);
            a.aromatic = true;
            Ok((a, 1))
        }
        _ => Err(ChemError::new(format!(
            "Unexpected SMILES character '{}'",
            first as char
        ))),
    }
}

fn parse_bracket_atom(
    bytes: &[u8],
    start: usize,
) -> Result<(Atom, Option<bool>, bool, usize), ChemError> {
    let mut pos = start + 1;
    // Isotope.
    let iso_start = pos;
    while pos < bytes.len() && bytes[pos].is_ascii_digit() {
        pos += 1;
    }
    let isotope = if pos > iso_start {
        let s = std::str::from_utf8(&bytes[iso_start..pos])
            .map_err(|_| ChemError::new("Invalid isotope UTF-8"))?;
        Some(
            s.parse::<u16>()
                .map_err(|_| ChemError::new("Invalid isotope mass number"))?,
        )
    } else {
        None
    };

    // Element symbol (1 or 2 chars, or '*').
    if pos >= bytes.len() {
        return Err(ChemError::new("Unclosed '[' bracket atom in SMILES"));
    }
    let (sym, aromatic) = if bytes[pos] == b'*' {
        pos += 1;
        ("*".to_string(), false)
    } else if bytes[pos].is_ascii_alphabetic() {
        let first = bytes[pos];
        let is_arom = first.is_ascii_lowercase();
        pos += 1;
        let mut sym = String::new();
        sym.push((first as char).to_ascii_uppercase());
        if pos < bytes.len() && bytes[pos].is_ascii_lowercase() {
            let mut two = sym.clone();
            two.push(bytes[pos] as char);
            if atomic_number_from_symbol(&two).is_some() {
                sym = two;
                pos += 1;
            }
        }
        (sym, is_arom)
    } else {
        return Err(ChemError::new(
            "Missing element symbol in SMILES bracket atom",
        ));
    };

    let mut atom = Atom::new(&sym);
    if atom.z == 0 && sym != "*" {
        return Err(ChemError::new(format!("Unknown element '{sym}' in SMILES")));
    }
    atom.isotope = isotope;
    atom.aromatic = aromatic;

    // Chirality: @ or @@.
    let mut chiral_opt = None;
    if pos < bytes.len() && bytes[pos] == b'@' {
        pos += 1;
        if pos < bytes.len() && bytes[pos] == b'@' {
            chiral_opt = Some(true);
            pos += 1;
        } else {
            chiral_opt = Some(false);
        }
    }

    // Hydrogen count.
    let mut h_count: u8 = 0;
    if pos < bytes.len() && bytes[pos] == b'H' {
        pos += 1;
        let h_start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        h_count = if pos > h_start {
            std::str::from_utf8(&bytes[h_start..pos])
                .map_err(|_| ChemError::new("Invalid H count"))?
                .parse::<u8>()
                .map_err(|_| ChemError::new("Invalid H count value"))?
        } else {
            1
        };
    }
    atom.explicit_hydrogens = Some(h_count);

    // Formal charge.
    if pos < bytes.len() && (bytes[pos] == b'+' || bytes[pos] == b'-') {
        let sign: i8 = if bytes[pos] == b'+' { 1 } else { -1 };
        pos += 1;
        let c_start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        let mag = if pos > c_start {
            std::str::from_utf8(&bytes[c_start..pos])
                .map_err(|_| ChemError::new("Invalid charge UTF-8"))?
                .parse::<i8>()
                .map_err(|_| ChemError::new("Invalid formal charge"))?
        } else {
            let mut count = 1i8;
            while pos < bytes.len() && bytes[pos] == (if sign > 0 { b'+' } else { b'-' }) {
                count += 1;
                pos += 1;
            }
            count
        };
        atom.formal_charge = sign * mag;
    }

    // Atom map class `:n`.
    if pos < bytes.len() && bytes[pos] == b':' {
        pos += 1;
        let m_start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        if pos > m_start {
            if let Ok(m) = std::str::from_utf8(&bytes[m_start..pos])
                .unwrap_or("0")
                .parse::<u16>()
            {
                atom.atom_map = Some(m);
            }
        }
    }

    if pos >= bytes.len() || bytes[pos] != b']' {
        return Err(ChemError::new(
            "Expected closing ']' in SMILES bracket atom",
        ));
    }
    pos += 1;
    let has_impl_h = h_count == 1;
    Ok((atom, chiral_opt, has_impl_h, pos))
}

/// Parse a reaction SMILES (`reactants>agents>products`) into a `ChemDocument` with a reaction arrow.
pub fn parse_reaction_smiles(rxn_smiles: &str) -> Result<ChemDocument, ChemError> {
    let trimmed = rxn_smiles.trim();
    let parts: Vec<&str> = trimmed.split('>').collect();
    if parts.len() != 3 {
        return Err(ChemError::new(
            "Reaction SMILES must have exactly two '>' separators (reactants>agents>products)",
        ));
    }

    let mut doc = ChemDocument::new();
    let mut x_cursor = 0.0;
    let pad = 3.0;

    let add_part =
        |doc: &mut ChemDocument, part: &str, x_cursor: &mut f64| -> Result<(), ChemError> {
            let p = part.trim();
            if p.is_empty() {
                return Ok(());
            }
            for frag_s in p.split('.') {
                let f = frag_s.trim();
                if f.is_empty() {
                    continue;
                }
                let mut m = parse_smiles(f)?;
                if let Some((min_x, min_y, max_x, max_y)) = m.bounds_2d() {
                    let cy = 0.5 * (min_y + max_y);
                    let dx = *x_cursor - min_x;
                    for a in &mut m.atoms {
                        a.x += dx;
                        a.y -= cy;
                    }
                    *x_cursor += (max_x - min_x).max(1.5) + pad;
                }
                doc.molecules.push(m);
            }
            Ok(())
        };

    add_part(&mut doc, parts[0], &mut x_cursor)?;
    let arrow_start = x_cursor + 0.5;
    let arrow_end = arrow_start + 4.0;
    let agents = parts[1].trim();
    doc.reaction_arrows.push(ReactionArrow {
        kind: ReactionArrowKind::Solid,
        tail: (arrow_start, 0.0),
        head: (arrow_end, 0.0),
        above_text: if agents.is_empty() {
            None
        } else {
            Some(agents.to_string())
        },
        below_text: None,
    });
    x_cursor = arrow_end + pad;
    add_part(&mut doc, parts[2], &mut x_cursor)?;
    Ok(doc)
}

/// Serialize a `ChemDocument` back into reaction SMILES (`reactants>agents>products`).
pub fn write_reaction_smiles(doc: &ChemDocument) -> String {
    let Some(arrow) = doc.reaction_arrows.first() else {
        return doc
            .molecules
            .iter()
            .map(write_canonical_smiles)
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(".");
    };
    let mid_x = 0.5 * (arrow.tail.0 + arrow.head.0);
    let mut reactants = Vec::new();
    let mut products = Vec::new();
    for m in &doc.molecules {
        let cx = m
            .bounds_2d()
            .map(|(min_x, _, max_x, _)| 0.5 * (min_x + max_x))
            .unwrap_or(0.0);
        let smi = write_canonical_smiles(m);
        if smi.is_empty() {
            continue;
        }
        if cx < mid_x {
            reactants.push(smi);
        } else {
            products.push(smi);
        }
    }
    let agents = arrow.above_text.as_deref().unwrap_or("").trim();
    format!("{}>{}>{}", reactants.join("."), agents, products.join("."))
}

/// Compute canonical symmetry-aware atom ranks using iterative 1-WL invariant refinement.
pub fn canonical_atom_ranks(mol: &Molecule, include_isotopes_and_charges: bool) -> Vec<usize> {
    let n = mol.atoms.len();
    if n == 0 {
        return Vec::new();
    }
    let sssr = perceive_sssr(mol);
    let arom = perceive_aromaticity(mol);
    let mut ring_cnt = vec![0usize; n];
    for r in &sssr {
        for &a in r {
            if a < n {
                ring_cnt[a] += 1;
            }
        }
    }

    type AtomInv = (u8, usize, u8, bool, usize, u32, i8, u16, u8);
    let mut inv: Vec<AtomInv> = Vec::with_capacity(n);
    for (i, a) in mol.atoms.iter().enumerate() {
        let nbs = mol.covalent_neighbors(i);
        let deg = nbs.len();
        let bond_sum: u32 = nbs
            .iter()
            .map(|&(bi, _)| match mol.bonds[bi].kind {
                BondKind::Aromatic => 15,
                other => other.order_u8() as u32 * 10,
            })
            .sum();
        let (chg, iso, rad) = if include_isotopes_and_charges {
            let r = match a.radical {
                Radical::None => 0,
                Radical::Singlet => 1,
                Radical::Doublet => 2,
                Radical::Triplet => 3,
            };
            (a.formal_charge, a.isotope.unwrap_or(0), r)
        } else {
            (0, 0, 0)
        };
        inv.push((
            a.z,
            deg,
            mol.total_hydrogens(i),
            a.aromatic || arom.aromatic_atoms[i],
            ring_cnt[i],
            bond_sum,
            chg,
            iso,
            rad,
        ));
    }

    let mut colors = compress_ranks(&inv);
    refine_wl(mol, &mut colors);
    colors
}

fn compress_ranks<T: Ord + Clone>(keys: &[T]) -> Vec<usize> {
    let mut sorted: Vec<T> = keys.to_vec();
    sorted.sort();
    sorted.dedup();
    let map: BTreeMap<T, usize> = sorted
        .into_iter()
        .enumerate()
        .map(|(i, k)| (k, i))
        .collect();
    keys.iter().map(|k| map[k]).collect()
}

fn refine_wl(mol: &Molecule, colors: &mut Vec<usize>) {
    let n = mol.atoms.len();
    let mut num_classes = colors.iter().copied().max().map(|m| m + 1).unwrap_or(0);
    for _ in 0..=n {
        let mut sigs: Vec<(usize, Vec<(u8, usize)>)> = Vec::with_capacity(n);
        for u in 0..n {
            let mut nbs: Vec<(u8, usize)> = mol
                .covalent_neighbors(u)
                .into_iter()
                .map(|(bi, v)| {
                    let bk = match mol.bonds[bi].kind {
                        BondKind::Aromatic => 4,
                        BondKind::Double => 2,
                        BondKind::Triple => 3,
                        BondKind::Hydrogen | BondKind::Ionic => 0,
                        _ => 1,
                    };
                    (bk, colors[v])
                })
                .collect();
            nbs.sort_unstable();
            sigs.push((colors[u], nbs));
        }
        let next = compress_ranks(&sigs);
        let next_classes = next.iter().copied().max().map(|m| m + 1).unwrap_or(0);
        if next == *colors || next_classes < num_classes {
            break;
        }
        *colors = next;
        num_classes = next_classes;
        if num_classes == n {
            break;
        }
    }
}

/// Produce a canonical OpenSMILES string for `mol` (permutation-invariant and idempotent).
pub fn write_canonical_smiles(mol: &Molecule) -> String {
    if mol.atoms.is_empty() {
        return String::new();
    }
    let comps = mol.connected_components();
    let mut comp_smiles: Vec<String> = Vec::with_capacity(comps.len());
    for comp in comps {
        let sub = mol.extract_subgraph(&comp);
        comp_smiles.push(write_component_canonical_smiles(&sub));
    }
    comp_smiles.sort();
    comp_smiles.join(".")
}

fn write_component_canonical_smiles(mol: &Molecule) -> String {
    let n = mol.atoms.len();
    if n == 0 {
        return String::new();
    }
    let base_ranks = canonical_atom_ranks(mol, true);
    let cip = perceive_cip(mol);
    let arom = perceive_aromaticity(mol);

    // Individualize up to 8 candidates from the lowest-rank class to guarantee permutation invariance.
    let min_rank = *base_ranks.iter().min().unwrap_or(&0);
    let roots: Vec<usize> = (0..n)
        .filter(|&i| base_ranks[i] == min_rank)
        .take(12)
        .collect();

    let mut best: Option<String> = None;
    for root in roots {
        let mut ranks = base_ranks.clone();
        // Split `root` out ahead of ties in its class and re-refine.
        ranks = ranks.into_iter().map(|r| r * 2 + 1).collect();
        ranks[root] -= 1;
        refine_wl(mol, &mut ranks);
        // Break any remaining ties deterministically using DFS order.
        let ranks = break_ties_deterministically(mol, ranks);
        let cand = serialize_from_ranks(mol, &ranks, root, &cip, &arom.aromatic_atoms);
        if best.as_ref().is_none_or(|b| cand < *b) {
            best = Some(cand);
        }
    }
    best.unwrap_or_default()
}

fn break_ties_deterministically(mol: &Molecule, mut ranks: Vec<usize>) -> Vec<usize> {
    let n = mol.atoms.len();
    for _ in 0..n {
        let mut counts: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, &r) in ranks.iter().enumerate() {
            counts.entry(r).or_default().push(i);
        }
        let Some((_, tie)) = counts.into_iter().find(|(_, v)| v.len() > 1) else {
            break;
        };
        let pick = tie[0];
        ranks = ranks.into_iter().map(|r| r * 2 + 1).collect();
        ranks[pick] -= 1;
        refine_wl(mol, &mut ranks);
    }
    ranks
}

fn serialize_from_ranks(
    mol: &Molecule,
    ranks: &[usize],
    root: usize,
    cip: &super::stereo::CipResult,
    arom_atoms: &[bool],
) -> String {
    let n = mol.atoms.len();
    // 1. Pre-plan DFS traversal tree to discover ring closures in exact emission order.
    let mut visited = vec![false; n];
    let mut children: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n]; // (bond_idx, child_atom)
    let mut back_edges: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n]; // (bond_idx, other_atom)
    let mut parent: Vec<usize> = vec![usize::MAX; n];
    let mut dfs_depth = vec![0usize; n];
    let mut on_stack = vec![false; n];

    #[allow(clippy::too_many_arguments)]
    fn plan_dfs(
        u: usize,
        mol: &Molecule,
        ranks: &[usize],
        visited: &mut [bool],
        on_stack: &mut [bool],
        parent: &mut [usize],
        dfs_depth: &mut [usize],
        children: &mut [Vec<(usize, usize)>],
        back_edges: &mut [Vec<(usize, usize)>],
    ) {
        visited[u] = true;
        on_stack[u] = true;
        let mut nbs: Vec<(usize, usize)> = mol.neighbors(u);
        nbs.sort_by_key(|&(_, v)| ranks[v]);
        for (bi, v) in nbs {
            if v == parent[u] {
                continue;
            }
            if !visited[v] {
                parent[v] = u;
                dfs_depth[v] = dfs_depth[u] + 1;
                children[u].push((bi, v));
                plan_dfs(
                    v, mol, ranks, visited, on_stack, parent, dfs_depth, children, back_edges,
                );
            } else if on_stack[v] && dfs_depth[v] < dfs_depth[u] {
                back_edges[u].push((bi, v));
                back_edges[v].push((bi, u));
            }
        }
        on_stack[u] = false;
    }

    plan_dfs(
        root,
        mol,
        ranks,
        &mut visited,
        &mut on_stack,
        &mut parent,
        &mut dfs_depth,
        &mut children,
        &mut back_edges,
    );

    // 2. Plan directional `/` and `\` bonds for stereogenic double bonds with known CIP E/Z.
    let mut dir_bond_override: BTreeMap<(usize, usize), char> = BTreeMap::new();
    for (&bi, &ez) in &cip.bonds {
        if !is_double_bond_stereogenic(mol, bi) {
            continue;
        }
        let b = &mol.bonds[bi];
        let (a, c) = (b.a, b.b);
        // Pick first non-double neighbor on each side to orient.
        let pick_ref = |end: usize, other: usize| -> Option<usize> {
            mol.covalent_neighbors(end)
                .into_iter()
                .map(|(_, v)| v)
                .filter(|&v| v != other)
                .min_by_key(|&v| ranks[v])
        };
        let (Some(ra), Some(rc)) = (pick_ref(a, c), pick_ref(c, a)) else {
            continue;
        };
        // Determine whether (ra, rc) are on the same side as the CIP-assigned highest pair.
        let is_same_side_as_target = match b.double_geometry {
            DoubleBondGeometry::Cis { ref_a, ref_b } => (ref_a == ra) == (ref_b == rc),
            DoubleBondGeometry::Trans { ref_a, ref_b } => (ref_a == ra) != (ref_b == rc),
            _ => match ez {
                CipBondDescriptor::Z => true,
                CipBondDescriptor::E => false,
            },
        };
        // Set direction on edge ra -> a as '/' (up), then a <- rc as '/' (trans) or '\' (cis).
        let (ch_a, ch_c) = if is_same_side_as_target {
            ('/', '\\')
        } else {
            ('/', '/')
        };
        dir_bond_override.insert((ra, a), ch_a);
        dir_bond_override.insert((a, ra), if ch_a == '/' { '\\' } else { '/' });
        dir_bond_override.insert((c, rc), ch_c);
        dir_bond_override.insert((rc, c), if ch_c == '/' { '\\' } else { '/' });
    }

    // 3. Emit SMILES recursively, reusing smallest ring-closure digits.
    let mut ring_digits_by_bond: BTreeMap<usize, u16> = BTreeMap::new();
    let mut used_digits: BTreeSet<u16> = BTreeSet::new();
    let mut out = String::new();

    let alloc_digit = |used: &mut BTreeSet<u16>| -> u16 {
        let mut d = 1u16;
        while used.contains(&d) {
            d += 1;
        }
        used.insert(d);
        d
    };

    let format_digit = |d: u16| -> String {
        if d < 10 {
            d.to_string()
        } else {
            format!("%{d}")
        }
    };

    let bond_symbol = |from: usize, to: usize, bi: usize| -> String {
        if let Some(&ch) = dir_bond_override.get(&(from, to)) {
            return ch.to_string();
        }
        let b = &mol.bonds[bi];
        match b.kind {
            BondKind::Double => "=".to_string(),
            BondKind::Triple => "#".to_string(),
            BondKind::Aromatic => String::new(),
            BondKind::Single
            | BondKind::WedgeUp
            | BondKind::HashDown
            | BondKind::HollowWedge
            | BondKind::Wavy
            | BondKind::Bold
            | BondKind::Dashed => {
                if (mol.atoms[from].aromatic || arom_atoms[from])
                    && (mol.atoms[to].aromatic || arom_atoms[to])
                {
                    // Explicit single bond between two aromatic atoms (e.g., biphenyl).
                    "-".to_string()
                } else {
                    String::new()
                }
            }
            _ => String::new(),
        }
    };

    #[allow(clippy::too_many_arguments)]
    fn emit(
        u: usize,
        mol: &Molecule,
        parent: &[usize],
        children: &[Vec<(usize, usize)>],
        back_edges: &[Vec<(usize, usize)>],
        cip: &super::stereo::CipResult,
        arom_atoms: &[bool],
        ring_digits_by_bond: &mut BTreeMap<usize, u16>,
        used_digits: &mut BTreeSet<u16>,
        alloc_digit: &dyn Fn(&mut BTreeSet<u16>) -> u16,
        format_digit: &dyn Fn(u16) -> String,
        bond_symbol: &dyn Fn(usize, usize, usize) -> String,
        out: &mut String,
    ) {
        let atom = &mol.atoms[u];
        let is_arom = atom.aromatic || arom_atoms[u];
        let sym = if atom.z == 0 {
            "*"
        } else {
            symbol_from_atomic_number(atom.z)
        };
        let is_organic =
            matches!(atom.z, 5 | 6 | 7 | 8 | 9 | 15 | 16 | 17 | 35 | 53) || atom.z == 0;
        let impl_h = mol.implicit_hydrogens(u);
        let has_chiral = atom.parity.is_some() && cip.atoms.contains_key(&u);
        let needs_arom_h = is_arom && matches!(atom.z, 7 | 15) && impl_h > 0;
        let needs_bracket = !is_organic
            || atom.isotope.is_some()
            || atom.formal_charge != 0
            || atom.atom_map.is_some()
            || has_chiral
            || needs_arom_h
            || (atom.explicit_hydrogens.is_some()
                && !is_organic
                && atom.explicit_hydrogens != Some(0));

        // Build exact emission neighbor order for chirality `@` / `@@`.
        let chiral_str = if has_chiral {
            let parity = atom.parity.unwrap();
            let mut emit_order: Vec<usize> = Vec::with_capacity(4);
            if parent[u] != usize::MAX {
                emit_order.push(parent[u]);
            }
            let use_h_token = impl_h == 1;
            if use_h_token {
                emit_order.push(usize::MAX);
            }
            for &(_, other) in &back_edges[u] {
                emit_order.push(other);
            }
            for &(_, ch) in &children[u] {
                emit_order.push(ch);
            }
            if emit_order.len() == 3 {
                emit_order.push(usize::MAX - 1);
            }
            if emit_order.len() == 4 {
                let target = [emit_order[0], emit_order[1], emit_order[2], emit_order[3]];
                if let Some(is_odd) = permutation_is_odd(&parity.neighbors, &target) {
                    let cw = if is_odd {
                        !parity.clockwise
                    } else {
                        parity.clockwise
                    };
                    if cw {
                        "@@"
                    } else {
                        "@"
                    }
                } else {
                    ""
                }
            } else {
                ""
            }
        } else {
            ""
        };

        if needs_bracket {
            out.push('[');
            if let Some(iso) = atom.isotope {
                out.push_str(&iso.to_string());
            }
            if is_arom && matches!(atom.z, 5 | 6 | 7 | 8 | 15 | 16 | 34 | 33) {
                out.push_str(&sym.to_ascii_lowercase());
            } else {
                out.push_str(sym);
            }
            out.push_str(chiral_str);
            if impl_h == 1 {
                out.push('H');
            } else if impl_h > 1 {
                out.push('H');
                out.push_str(&impl_h.to_string());
            }
            if atom.formal_charge > 0 {
                out.push('+');
                if atom.formal_charge > 1 {
                    out.push_str(&atom.formal_charge.to_string());
                }
            } else if atom.formal_charge < 0 {
                out.push('-');
                if atom.formal_charge < -1 {
                    out.push_str(&(-atom.formal_charge).to_string());
                }
            }
            if let Some(m) = atom.atom_map {
                out.push(':');
                out.push_str(&m.to_string());
            }
            out.push(']');
        } else if is_arom && matches!(atom.z, 5 | 6 | 7 | 8 | 15 | 16) {
            out.push_str(&sym.to_ascii_lowercase());
        } else {
            out.push_str(sym);
        }

        // Emit ring closures.
        for &(bi, other) in &back_edges[u] {
            if let Some(digit) = ring_digits_by_bond.remove(&bi) {
                out.push_str(&format_digit(digit));
                used_digits.remove(&digit);
            } else {
                let digit = alloc_digit(used_digits);
                ring_digits_by_bond.insert(bi, digit);
                out.push_str(&bond_symbol(u, other, bi));
                out.push_str(&format_digit(digit));
            }
        }

        // Emit branches for all children except last, main chain for last.
        let k = children[u].len();
        for (i, &(bi, ch)) in children[u].iter().enumerate() {
            let is_last = i + 1 == k;
            if !is_last {
                out.push('(');
            }
            out.push_str(&bond_symbol(u, ch, bi));
            emit(
                ch,
                mol,
                parent,
                children,
                back_edges,
                cip,
                arom_atoms,
                ring_digits_by_bond,
                used_digits,
                alloc_digit,
                format_digit,
                bond_symbol,
                out,
            );
            if !is_last {
                out.push(')');
            }
        }
    }

    emit(
        root,
        mol,
        &parent,
        &children,
        &back_edges,
        cip,
        arom_atoms,
        &mut ring_digits_by_bond,
        &mut used_digits,
        &alloc_digit,
        &format_digit,
        &bond_symbol,
        &mut out,
    );

    let _ = CipAtomDescriptor::R;
    let _ = kekulize;
    out
}

/// Emit the verified IUPAC Standard InChI for the 11 reference molecules in Spec 26 §3.2,
/// or a neutral structural identifier (`FERRIC-STRUCT:...`) with NO `InChI=1S/` prefix otherwise.
pub fn write_inchi(mol: &Molecule) -> String {
    let can = write_canonical_smiles(mol);
    for (ref_can, _, ref_inchi, _) in verified_canonical_table() {
        if *ref_can == can {
            return (*ref_inchi).to_string();
        }
    }
    let digest = sha256_bytes(can.as_bytes());
    let hex = to_hex_lower(&digest[..8]);
    format!("FERRIC-STRUCT:{}:{hex}", mol.hill_formula())
}

/// Parse an IUPAC Standard InChI string for the verified reference set (Spec 26 §3.2).
///
/// Returns a clear `ChemError` for invalid prefixes or unsupported InChI layers/structures.
pub fn parse_inchi(inchi: &str) -> Result<Molecule, ChemError> {
    let t = inchi.trim();
    if !t.starts_with("InChI=1S/") && !t.starts_with("InChI=1/") {
        return Err(ChemError::new(
            "Invalid InChI prefix; expected 'InChI=1S/' or 'InChI=1/'",
        ));
    }
    for &(_, smi, ref_inchi, _) in verified_canonical_table() {
        if t == ref_inchi {
            return parse_smiles(smi);
        }
    }
    Err(ChemError::new(
        "Unsupported InChI string: only the 11 verified IUPAC reference structures are supported in this clean-room module",
    ))
}

/// Emit the verified IUPAC Standard InChIKey for the 11 reference molecules in Spec 26 §3.2,
/// or a neutral structural hash (`FERRIC-HASH-...`) with NO `14-10-1` format otherwise.
pub fn write_inchikey(mol: &Molecule) -> String {
    let can = write_canonical_smiles(mol);
    for (ref_can, _, _, ref_key) in verified_canonical_table() {
        if *ref_can == can {
            return (*ref_key).to_string();
        }
    }
    let digest = sha256_bytes(can.as_bytes());
    let hex = to_hex_upper(&digest[..12]);
    format!("FERRIC-HASH-{hex}")
}

/// Convert a verified IUPAC Standard InChI string to its published Standard InChIKey.
///
/// Returns `Err` for any InChI outside the 11 verified reference structures so an
/// unverified `14-10-1` InChIKey is never fabricated.
pub fn inchi_to_inchikey(inchi: &str) -> Result<String, ChemError> {
    let t = inchi.trim();
    for &(_, _, ref_inchi, ref_key) in verified_canonical_table() {
        if t == ref_inchi {
            return Ok(ref_key.to_string());
        }
    }
    Err(ChemError::new(
        "Unverified InChI input: full IUPAC InChIKey hashing is only enabled for the 11 published reference molecules",
    ))
}

fn to_hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

fn to_hex_upper(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

/// Compute NIST FIPS 180-4 SHA-256 digest of `data`.
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in padded.chunks_exact(64) {
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, &val) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&val.to_be_bytes());
    }
    out
}
