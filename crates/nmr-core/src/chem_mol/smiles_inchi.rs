//! OpenSMILES v1.0 parser/canonicalizer, reaction SMILES, FIPS 180-4 SHA-256,
//! and general IUPAC InChIKey hashing with honest neutral structural IDs.
//!
//! Provenance:
//! - OpenSMILES Specification v1.0 (Craig A. James et al.).
//! - Canonicalization: Weininger, *J. Chem. Inf. Comput. Sci.* 1988, 28, 31–36;
//!   Weininger, Weininger & Weininger, *J. Chem. Inf. Comput. Sci.* 1989, 29, 97–101.
//! - SHA-256: NIST FIPS 180-4.
//! - `inchi_to_inchikey`: IUPAC InChI Technical Manual v1.06 (Heller et al., *J. Cheminform.*
//!   2015, 7:23) SHA-256 base-26 triplet/doublet hash encoding (zero hardcoded lookup table).
//! - `write_inchi` / `write_inchikey`: honest neutral structural identifier/hash
//!   (`FERRIC-STRUCT:...` / `FERRIC-HASH-...`) with NO `InChI=1S/` prefix and NO `14-10-1` format,
//!   since full IUPAC InChI canonicalization is outside the clean-room scope of this module.

use super::graph::{
    atomic_number_from_symbol, symbol_from_atomic_number, Atom, BondKind, ChemDocument, ChemError,
    DoubleBondGeometry, Molecule, Radical, ReactionArrow, ReactionArrowKind, TetrahedralParity,
};
use super::layout::clean_2d;
use super::stereo::{
    kekulize, perceive_aromaticity, perceive_cip, permutation_is_odd, CipBondDescriptor,
};
use std::collections::{BTreeMap, BTreeSet};

const MAX_SMILES_ATOMS: usize = 10_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
    has_prev: bool,
    slots: Vec<ChiralSlot>,
}

struct RingClosure {
    atom: usize,
    bond: PendingBondKind,
    placeholder_id: usize,
}

/// Build adjacency list `(neighbor_atom, bond_index)` excluding hydrogen/ionic bonds.
fn build_adj(mol: &Molecule) -> Vec<Vec<(usize, usize)>> {
    let mut adj = vec![Vec::new(); mol.atoms.len()];
    for (bi, b) in mol.bonds.iter().enumerate() {
        if matches!(b.kind, BondKind::Hydrogen | BondKind::Ionic) {
            continue;
        }
        if b.a < adj.len() && b.b < adj.len() {
            adj[b.a].push((b.b, bi));
            adj[b.b].push((b.a, bi));
        }
    }
    adj
}

/// Parse an OpenSMILES v1.0 string into a `Molecule` with strict validation and generated 2D coords.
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
    let mut seen_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut next_placeholder_id = 0usize;
    let mut chiral_records: Vec<PendingChirality> = Vec::new();
    let mut atom_to_chiral_idx: BTreeMap<usize, usize> = BTreeMap::new();
    let mut resolved_placeholders: BTreeMap<usize, usize> = BTreeMap::new();
    let mut dir_bonds: Vec<(usize, usize, bool)> = Vec::new();
    let mut explicit_arom_bonds: BTreeSet<usize> = BTreeSet::new();

    let add_bond_between = |mol: &mut Molecule,
                            a: usize,
                            b: usize,
                            pb: PendingBondKind,
                            seen_pairs: &mut BTreeSet<(usize, usize)>,
                            dir_bonds: &mut Vec<(usize, usize, bool)>,
                            explicit_arom_bonds: &mut BTreeSet<usize>|
     -> Result<usize, ChemError> {
        if a == b {
            return Err(ChemError::new("Self-loop bond in SMILES"));
        }
        let pair = (a.min(b), a.max(b));
        if !seen_pairs.insert(pair) {
            return Err(ChemError::new("Duplicate parallel bond in SMILES"));
        }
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
        let bi = mol.add_bond(a, b, kind);
        if pb == PendingBondKind::Aromatic {
            explicit_arom_bonds.insert(bi);
        }
        Ok(bi)
    };

    let set_bond = |cur_atom: Option<usize>,
                    pending: &mut PendingBondKind,
                    next: PendingBondKind|
     -> Result<(), ChemError> {
        if cur_atom.is_none() {
            return Err(ChemError::new(
                "Leading bond symbol without preceding atom in SMILES",
            ));
        }
        if *pending != PendingBondKind::None {
            return Err(ChemError::new("Consecutive bond symbols in SMILES"));
        }
        *pending = next;
        Ok(())
    };

    while pos < bytes.len() {
        match bytes[pos] {
            b'(' => {
                if cur_atom.is_none() {
                    return Err(ChemError::new(
                        "Branch '(' without preceding atom in SMILES",
                    ));
                }
                if pending_bond != PendingBondKind::None {
                    return Err(ChemError::new("Bond symbol before branch '(' in SMILES"));
                }
                if bytes.get(pos + 1) == Some(&b')') {
                    return Err(ChemError::new("Empty branch '()' in SMILES"));
                }
                if bytes.get(pos + 1) == Some(&b'.') {
                    return Err(ChemError::new("Empty component '(.', invalid in SMILES"));
                }
                branch_stack.push(cur_atom);
                pos += 1;
            }
            b')' => {
                if pending_bond != PendingBondKind::None {
                    return Err(ChemError::new("Dangling bond before ')' in SMILES"));
                }
                let Some(prev) = branch_stack.pop() else {
                    return Err(ChemError::new("Unmatched ')' in SMILES"));
                };
                cur_atom = prev;
                pending_bond = PendingBondKind::None;
                pos += 1;
            }
            b'.' => {
                if cur_atom.is_none() {
                    return Err(ChemError::new("Empty component '.' in SMILES"));
                }
                if pending_bond != PendingBondKind::None {
                    return Err(ChemError::new("Dangling bond before '.' in SMILES"));
                }
                if bytes.get(pos + 1).is_none_or(|&c| c == b')' || c == b'.') {
                    return Err(ChemError::new("Empty component after '.' in SMILES"));
                }
                cur_atom = None;
                pending_bond = PendingBondKind::None;
                pos += 1;
            }
            b'-' => {
                set_bond(cur_atom, &mut pending_bond, PendingBondKind::Single)?;
                pos += 1;
            }
            b'=' => {
                set_bond(cur_atom, &mut pending_bond, PendingBondKind::Double)?;
                pos += 1;
            }
            b'#' => {
                set_bond(cur_atom, &mut pending_bond, PendingBondKind::Triple)?;
                pos += 1;
            }
            b':' => {
                set_bond(cur_atom, &mut pending_bond, PendingBondKind::Aromatic)?;
                pos += 1;
            }
            b'/' => {
                set_bond(cur_atom, &mut pending_bond, PendingBondKind::Up)?;
                pos += 1;
            }
            b'\\' => {
                set_bond(cur_atom, &mut pending_bond, PendingBondKind::Down)?;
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
                    let (from_at, to_at, bond_to_use) = match (rc.bond, pending_bond) {
                        (PendingBondKind::None, p) => (a, rc.atom, p),
                        (p, PendingBondKind::None) => (rc.atom, a, p),
                        (p1, p2) => {
                            if p1 != p2
                                && !matches!(
                                    (p1, p2),
                                    (PendingBondKind::Up, PendingBondKind::Down)
                                        | (PendingBondKind::Down, PendingBondKind::Up)
                                )
                            {
                                return Err(ChemError::new(
                                    "Conflicting ring-closure bond orders in SMILES",
                                ));
                            }
                            (rc.atom, a, p1)
                        }
                    };
                    add_bond_between(
                        &mut mol,
                        from_at,
                        to_at,
                        bond_to_use,
                        &mut seen_pairs,
                        &mut dir_bonds,
                        &mut explicit_arom_bonds,
                    )?;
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
                if mol.atoms.len() >= MAX_SMILES_ATOMS {
                    return Err(ChemError::new(format!(
                        "SMILES exceeds maximum atom count of {MAX_SMILES_ATOMS}"
                    )));
                }
                let (atom, chiral_opt, has_impl_h, next_pos) = parse_bracket_atom(bytes, pos)?;
                pos = next_pos;
                let idx = mol.add_atom(atom);
                if let Some(prev) = cur_atom {
                    add_bond_between(
                        &mut mol,
                        prev,
                        idx,
                        pending_bond,
                        &mut seen_pairs,
                        &mut dir_bonds,
                        &mut explicit_arom_bonds,
                    )?;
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
                        has_prev: cur_atom.is_some(),
                        slots,
                    });
                    atom_to_chiral_idx.insert(idx, ci);
                }
                cur_atom = Some(idx);
                pending_bond = PendingBondKind::None;
            }
            c => {
                if mol.atoms.len() >= MAX_SMILES_ATOMS {
                    return Err(ChemError::new(format!(
                        "SMILES exceeds maximum atom count of {MAX_SMILES_ATOMS}"
                    )));
                }
                let (atom, consumed) = parse_organic_atom(&bytes[pos..], c)?;
                pos += consumed;
                let idx = mol.add_atom(atom);
                if let Some(prev) = cur_atom {
                    add_bond_between(
                        &mut mol,
                        prev,
                        idx,
                        pending_bond,
                        &mut seen_pairs,
                        &mut dir_bonds,
                        &mut explicit_arom_bonds,
                    )?;
                    if let Some(&ci) = atom_to_chiral_idx.get(&prev) {
                        chiral_records[ci].slots.push(ChiralSlot::Atom(idx));
                    }
                }
                cur_atom = Some(idx);
                pending_bond = PendingBondKind::None;
            }
        }
    }

    if pending_bond != PendingBondKind::None {
        return Err(ChemError::new("Trailing dangling bond in SMILES"));
    }
    if !branch_stack.is_empty() {
        return Err(ChemError::new("Unclosed '(' branch in SMILES"));
    }
    if !open_rings.is_empty() {
        return Err(ChemError::new("Unclosed ring closure digit in SMILES"));
    }

    // Validate aromaticity:
    // - An unwritten bond between two aromatic atoms outside a ring is a single bond (biaryls,
    //   e.g. `c1ccccc1c1ccccc1`, `c1ccc(cc1)c1ccc[nH]1`, tetraphenylporphyrin).
    // - Explicit `:` aromatic bonds outside rings, non-ring aromatic atoms (`cc`), and
    //   unkekulizable aromatic rings (`c1cccc1`, `n1cccc1`) are still rejected.
    if mol.bonds.iter().any(|b| b.kind == BondKind::Aromatic)
        || mol.atoms.iter().any(|a| a.aromatic)
    {
        let ring_bonds = super::stereo::perceive_ring_bonds(&mol);
        let mut ring_atoms = vec![false; mol.atoms.len()];
        for (bi, b) in mol.bonds.iter().enumerate() {
            if ring_bonds[bi] {
                ring_atoms[b.a] = true;
                ring_atoms[b.b] = true;
            }
        }
        for (bi, b) in mol.bonds.iter_mut().enumerate() {
            if b.kind == BondKind::Aromatic && !ring_bonds[bi] {
                if explicit_arom_bonds.contains(&bi) {
                    return Err(ChemError::new("Aromatic bond outside ring in SMILES"));
                }
                b.kind = BondKind::Single;
            }
        }
        if mol
            .atoms
            .iter()
            .enumerate()
            .any(|(i, a)| a.aromatic && !ring_atoms[i])
        {
            return Err(ChemError::new(
                "Invalid aromatic atom outside ring in SMILES",
            ));
        }
        if mol.bonds.iter().any(|b| b.kind == BondKind::Aromatic) {
            let mut test = mol.clone();
            kekulize(&mut test)?;
            // Re-normalize aromatic flags from the kekulized form so all-aromatic inputs (e.g.
            // porphine) and Kekulé inputs share the exact same aromatic atoms, aromatic bonds,
            // and exocyclic/outer Double bonds (preventing Kekulé vs aromatic drift).
            let norm_h: Vec<u8> = (0..mol.atoms.len())
                .map(|i| mol.implicit_hydrogens(i))
                .collect();
            for (i, a) in test.atoms.iter_mut().enumerate() {
                a.aromatic = false;
                if a.explicit_hydrogens.is_none() {
                    a.explicit_hydrogens = Some(norm_h[i]);
                }
            }
            let norm_arom = perceive_aromaticity(&test);
            for (i, &is_ar) in norm_arom.aromatic_atoms.iter().enumerate() {
                mol.atoms[i].aromatic = is_ar;
            }
            for (bi, &is_ar) in norm_arom.aromatic_bonds.iter().enumerate() {
                mol.bonds[bi].kind = if is_ar {
                    BondKind::Aromatic
                } else {
                    test.bonds[bi].kind
                };
            }
        } else {
            let arom_ring_bonds = perceive_aromaticity(&mol);
            if mol
                .atoms
                .iter()
                .enumerate()
                .any(|(i, a)| a.aromatic && !arom_ring_bonds.aromatic_atoms[i])
            {
                return Err(ChemError::new("Invalid unkekulizable aromatic SMILES"));
            }
        }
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
            // In OpenSMILES, a lone pair on a trivalent chiral center sits in the implicit H slot:
            // index 1 if preceded by a parent atom, index 0 if the center is the component root.
            let lp_slot = usize::from(rec.has_prev);
            let neighbors = if lp_slot == 1 {
                [resolved[0], usize::MAX - 1, resolved[1], resolved[2]]
            } else {
                [usize::MAX - 1, resolved[0], resolved[1], resolved[2]]
            };
            mol.atoms[rec.atom].parity = Some(TetrahedralParity {
                neighbors,
                clockwise: rec.clockwise,
            });
        }
    }

    // Finalize E/Z double-bond geometry from directional `/` and `\` bonds.
    // Only stereogenic double bonds without directional marks are flagged `Either` so parser-generated
    // 2D coordinates never invent spurious E/Z stereochemistry; carbonyls, terminal alkenes, symmetric
    // alkenes, and small-ring alkenes remain `Auto`.
    for bi in 0..mol.bonds.len() {
        if mol.bonds[bi].kind != BondKind::Double {
            continue;
        }
        let a = mol.bonds[bi].a;
        let b = mol.bonds[bi].b;
        let find_dir = |end: usize, other: usize| -> Option<(usize, bool)> {
            for &(from, to, is_up) in &dir_bonds {
                if from == end && to != other {
                    return Some((to, is_up));
                }
                if to == end && from != other {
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
        } else if super::stereo::is_double_bond_stereogenic(&mol, bi) {
            mol.bonds[bi].double_geometry = DoubleBondGeometry::Either;
        } else {
            mol.bonds[bi].double_geometry = DoubleBondGeometry::Auto;
        }
    }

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

    // Formal charge with strict overflow checking (`-15..=15`).
    if pos < bytes.len() && (bytes[pos] == b'+' || bytes[pos] == b'-') {
        let sign: i16 = if bytes[pos] == b'+' { 1 } else { -1 };
        let chg_ch = bytes[pos];
        pos += 1;
        let c_start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        let mag: i16 = if pos > c_start {
            let s = std::str::from_utf8(&bytes[c_start..pos])
                .map_err(|_| ChemError::new("Invalid charge UTF-8"))?;
            s.parse::<i16>()
                .map_err(|_| ChemError::new("Formal charge out of range in SMILES"))?
        } else {
            let mut count = 1i16;
            while pos < bytes.len() && bytes[pos] == chg_ch {
                count = count
                    .checked_add(1)
                    .ok_or_else(|| ChemError::new("Formal charge overflow in SMILES"))?;
                if count > 15 {
                    return Err(ChemError::new(
                        "Formal charge magnitude exceeds 15 in SMILES",
                    ));
                }
                pos += 1;
            }
            count
        };
        if mag > 15 {
            return Err(ChemError::new(
                "Formal charge magnitude exceeds 15 in SMILES",
            ));
        }
        atom.formal_charge = (sign * mag) as i8;
    }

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

/// Compute organic-subset default implicit hydrogen count for atom `u` (assuming unbracketed neutral atom).
fn organic_default_implicit_h(
    mol: &Molecule,
    adj: &[Vec<(usize, usize)>],
    u: usize,
    is_arom: bool,
) -> u8 {
    let a = &mol.atoms[u];
    let mut order_sum: u8 = 0;
    let mut arom_bonds: u8 = 0;
    let mut has_dbl = false;
    let mut has_trp = false;
    for &(_, bi) in &adj[u] {
        let b = &mol.bonds[bi];
        if b.kind == BondKind::Aromatic
            || (is_arom && mol.atoms[b.a].aromatic && mol.atoms[b.b].aromatic)
        {
            order_sum = order_sum.saturating_add(1);
            arom_bonds = arom_bonds.saturating_add(1);
        } else if b.kind == BondKind::Double {
            order_sum = order_sum.saturating_add(2);
            has_dbl = true;
        } else if b.kind == BondKind::Triple {
            order_sum = order_sum.saturating_add(3);
            has_trp = true;
        } else {
            order_sum = order_sum.saturating_add(b.kind.order_u8());
        }
    }
    if is_arom && arom_bonds >= 2 && !has_dbl && !has_trp {
        return match a.z {
            6 => 3u8.saturating_sub(order_sum),
            7 | 8 | 16 => 0,
            15 => 3u8.saturating_sub(order_sum),
            _ => 0,
        };
    }
    let target: &[u8] = match a.z {
        5 => &[3],
        6 => &[4],
        7 => &[3],
        8 => &[2],
        15 => &[3, 5],
        16 => &[2, 4, 6],
        9 | 17 | 35 | 53 => &[1],
        _ => return 0,
    };
    for &v in target {
        if v >= order_sum {
            return v - order_sum;
        }
    }
    0
}

/// Compute canonical symmetry-aware atom ranks using iterative 1-WL invariant refinement (`O(N+M)` adj).
///
/// Uses strictly isomorphism-invariant ring features (`is_in_ring` and `smallest_ring_size`),
/// never a non-unique SSSR's `ring_cnt`, so bridged rings (e.g. norbornane / borneol) are
/// 100% atom-order invariant.
pub fn canonical_atom_ranks(mol: &Molecule, include_isotopes_and_charges: bool) -> Vec<usize> {
    let n = mol.atoms.len();
    if n == 0 {
        return Vec::new();
    }
    let adj = build_adj(mol);
    let arom = perceive_aromaticity(mol);
    let ring_sig = canonical_ring_signatures(&adj, n);
    canonical_atom_ranks_with_adj(
        mol,
        &adj,
        &arom.aromatic_atoms,
        &ring_sig,
        include_isotopes_and_charges,
    )
}

/// Strictly canonical, permutation-invariant per-atom ring signature `(in_ring, smallest_ring_size, ring_edge_count)`.
fn canonical_ring_signatures(adj: &[Vec<(usize, usize)>], n: usize) -> Vec<(bool, usize, usize)> {
    if n > 400 {
        return vec![(false, 0, 0); n];
    }
    // Find shortest cycle passing through each edge (u, v) via BFS excluding that edge.
    let mut best_atom_ring = vec![0usize; n];
    let mut ring_deg = vec![0usize; n];
    let mut seen_edges = BTreeSet::new();
    let mut dist = vec![usize::MAX; n];
    let mut q = std::collections::VecDeque::new();

    for u in 0..n {
        for &(v, bi) in &adj[u] {
            if !seen_edges.insert(bi) {
                continue;
            }
            dist.fill(usize::MAX);
            q.clear();
            dist[u] = 0;
            q.push_back(u);
            let mut found = 0usize;
            while let Some(x) = q.pop_front() {
                let d = dist[x];
                if found != 0 && d >= found {
                    break;
                }
                for &(y, ebi) in &adj[x] {
                    if ebi == bi {
                        continue;
                    }
                    if y == v {
                        found = d + 2;
                        break;
                    }
                    if dist[y] == usize::MAX {
                        dist[y] = d + 1;
                        q.push_back(y);
                    }
                }
                if found != 0 {
                    break;
                }
            }
            if found > 0 {
                ring_deg[u] += 1;
                ring_deg[v] += 1;
                if best_atom_ring[u] == 0 || found < best_atom_ring[u] {
                    best_atom_ring[u] = found;
                }
                if best_atom_ring[v] == 0 || found < best_atom_ring[v] {
                    best_atom_ring[v] = found;
                }
            }
        }
    }
    (0..n)
        .map(|i| (ring_deg[i] > 0, best_atom_ring[i], ring_deg[i]))
        .collect()
}

fn canonical_atom_ranks_with_adj(
    mol: &Molecule,
    adj: &[Vec<(usize, usize)>],
    arom_atoms: &[bool],
    ring_sig: &[(bool, usize, usize)],
    include_isotopes_and_charges: bool,
) -> Vec<usize> {
    let n = mol.atoms.len();
    type AtomInv = (u8, usize, u8, bool, (bool, usize, usize), u32, i8, u16, u8);
    let mut inv: Vec<AtomInv> = Vec::with_capacity(n);
    for (i, a) in mol.atoms.iter().enumerate() {
        let deg = adj[i].len();
        let bond_sum: u32 = adj[i]
            .iter()
            .map(|&(_, bi)| match mol.bonds[bi].kind {
                BondKind::Aromatic => 15,
                other => other.order_u8() as u32 * 10,
            })
            .sum();
        let is_arom = a.aromatic || arom_atoms[i];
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
            mol.implicit_hydrogens(i),
            is_arom,
            ring_sig[i],
            bond_sum,
            chg,
            iso,
            rad,
        ));
    }

    let mut colors = compress_ranks(&inv);
    refine_wl(mol, adj, arom_atoms, &mut colors);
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

fn refine_wl(
    mol: &Molecule,
    adj: &[Vec<(usize, usize)>],
    arom_atoms: &[bool],
    colors: &mut Vec<usize>,
) {
    let n = mol.atoms.len();
    let mut num_classes = colors.iter().copied().max().map(|m| m + 1).unwrap_or(0);
    let max_iters = if n > 400 { 16 } else { n };
    for _ in 0..=max_iters {
        let mut sigs: Vec<(usize, Vec<(u8, usize)>)> = Vec::with_capacity(n);
        for u in 0..n {
            let mut nbs: Vec<(u8, usize)> = adj[u]
                .iter()
                .map(|&(v, bi)| {
                    let b = &mol.bonds[bi];
                    let bk = if b.kind == BondKind::Aromatic || (arom_atoms[u] && arom_atoms[v]) {
                        4
                    } else if b.kind == BondKind::Double {
                        2
                    } else if b.kind == BondKind::Triple {
                        3
                    } else {
                        1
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

/// Produce a canonical OpenSMILES string for `mol` (Kekulé-invariant, permutation-invariant,
/// stereo-preserving, iterative and fast on 1,000+ atom chains).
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

fn write_component_canonical_smiles(orig: &Molecule) -> String {
    let n = orig.atoms.len();
    if n == 0 {
        return String::new();
    }

    // Normalize aromaticity so Kekulé input (`C1=CC=CC=C1`) and aromatic input (`c1ccccc1`)
    // share the exact same internal aromatic representation (including macrocycles like porphine
    // where some outer pyrrole C=C bonds are non-aromatic).
    // Snapshot implicit H counts before kekulizing/re-perceiving so pyrrole-like neutral
    // `N`/`P`/`As` keep their 1 H (emitting `[nH]`, not `n`).
    let pre_arom_h: Vec<u8> = (0..n).map(|i| orig.implicit_hydrogens(i)).collect();
    let mut mol = orig.clone();
    for (i, a) in mol.atoms.iter_mut().enumerate() {
        if a.explicit_hydrogens.is_none() {
            a.explicit_hydrogens = Some(pre_arom_h[i]);
        }
    }
    let kek_ok = if mol.bonds.iter().any(|b| b.kind == BondKind::Aromatic) {
        kekulize(&mut mol).is_ok()
    } else {
        true
    };
    if kek_ok {
        for a in &mut mol.atoms {
            a.aromatic = false;
        }
    }
    let arom = perceive_aromaticity(&mol);
    for (i, &is_ar) in arom.aromatic_atoms.iter().enumerate() {
        mol.atoms[i].aromatic = is_ar;
    }
    for (bi, &is_ar) in arom.aromatic_bonds.iter().enumerate() {
        if is_ar {
            mol.bonds[bi].kind = BondKind::Aromatic;
        }
    }

    let adj = build_adj(&mol);
    let ring_sig = canonical_ring_signatures(&adj, n);

    let base_ranks =
        canonical_atom_ranks_with_adj(&mol, &adj, &arom.aromatic_atoms, &ring_sig, true);
    let cip = perceive_cip(&mol);

    // Precompute oriented tetrahedral pyramids for every center with stereo cues
    // (3D coords, 2D wedges, OR stored parity — including sulfoxides & pseudoasymmetric ring centers!).
    let mut pyramids: Vec<Option<[usize; 4]>> = vec![None; n];
    if mol.has_3d_coords()
        || mol.atoms.iter().any(|a| a.parity.is_some())
        || mol.bonds.iter().any(|b| b.kind.is_stereo_display())
    {
        for (i, pyr_slot) in pyramids.iter_mut().enumerate() {
            *pyr_slot = pyramid_for_smiles(&mol, &adj, i);
        }
    }

    // Individualize candidates from the minimum-rank class; when ties remain, pick the
    // lexicographically smallest canonical SMILES string across individualized roots/ties.
    let min_rank = *base_ranks.iter().min().unwrap_or(&0);
    let root_cap = if n <= 64 { n } else { 8 };
    let roots: Vec<usize> = (0..n)
        .filter(|&i| base_ranks[i] == min_rank)
        .take(root_cap)
        .collect();

    let mut best: Option<String> = None;
    for root in roots {
        let mut r = base_ranks.iter().map(|&x| x * 2 + 1).collect::<Vec<_>>();
        r[root] -= 1;
        refine_wl(&mol, &adj, &arom.aromatic_atoms, &mut r);

        if n <= 40 {
            let mut budget = 256usize;
            explore_canonical_ties(
                &mol,
                &adj,
                &arom.aromatic_atoms,
                &pyramids,
                &cip,
                root,
                r,
                &mut budget,
                &mut best,
            );
        } else {
            let final_ranks = break_ties_greedily(&mol, &adj, &arom.aromatic_atoms, r);
            let cand = serialize_iterative(
                &mol,
                &adj,
                &final_ranks,
                root,
                &pyramids,
                &cip,
                &arom.aromatic_atoms,
            );
            if best.as_ref().is_none_or(|b| cand < *b) {
                best = Some(cand);
            }
        }
    }
    best.unwrap_or_default()
}

/// Compute oriented tetrahedral pyramid `[a0, a1, a2, a3]` (clockwise looking toward `a3`)
/// from 3D coords, 2D wedges (narrow end `b.a == center`), or stored `TetrahedralParity`.
fn pyramid_for_smiles(
    mol: &Molecule,
    adj: &[Vec<(usize, usize)>],
    center: usize,
) -> Option<[usize; 4]> {
    let atom = &mol.atoms[center];
    for &(_, bi) in &adj[center] {
        if mol.bonds[bi].kind == BondKind::Wavy {
            return None;
        }
    }
    let ih = mol.implicit_hydrogens(center);
    let build_list = || -> Option<[usize; 4]> {
        if adj[center].len() + ih as usize == 4 && adj[center].len() >= 3 {
            let mut list = [usize::MAX; 4];
            for (i, &(nb, _)) in adj[center].iter().enumerate() {
                list[i] = nb;
            }
            Some(list)
        } else if adj[center].len() == 3
            && ih == 0
            && (matches!((atom.z, atom.formal_charge), (16, 0) | (34, 0) | (15, 0))
                || (atom.z == 7 && atom.formal_charge == 0 && atom.parity.is_some()))
        {
            Some([
                adj[center][0].0,
                adj[center][1].0,
                adj[center][2].0,
                usize::MAX - 1,
            ])
        } else {
            None
        }
    };

    let signed_vol = |p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], p3: [f64; 3]| -> f64 {
        let a = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let b = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let c = [p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]];
        a[0] * (b[1] * c[2] - b[2] * c[1])
            + a[1] * (b[2] * c[0] - b[0] * c[2])
            + a[2] * (b[0] * c[1] - b[1] * c[0])
    };

    // 1. 3D coordinates.
    if mol.has_3d_coords() {
        if let Some(mut list) = build_list() {
            if !super::stereo::has_unusable_neighbor_coords(mol, center, &list, true) {
                let mut vecs = [[0.0; 3]; 4];
                let mut sum = [0.0; 3];
                let mut sent = None;
                let mut ok = true;
                for (i, &nb) in list.iter().enumerate() {
                    if nb == usize::MAX || nb == usize::MAX - 1 {
                        sent = Some(i);
                    } else if let (Some(cz), Some(nz)) = (atom.z_coord, mol.atoms[nb].z_coord) {
                        let v = [mol.atoms[nb].x - atom.x, mol.atoms[nb].y - atom.y, nz - cz];
                        vecs[i] = v;
                        sum[0] += v[0];
                        sum[1] += v[1];
                        sum[2] += v[2];
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    if let Some(sp) = sent {
                        vecs[sp] = [-sum[0], -sum[1], -sum[2]];
                    }
                    let det = signed_vol(vecs[0], vecs[1], vecs[2], vecs[3]);
                    if det.abs() > 1e-6 {
                        if det < 0.0 {
                            list.swap(1, 2);
                        }
                        return Some(list);
                    }
                }
            }
        }
    }

    // 2. 2D wedges (narrow end b.a == center only).
    if let Some(mut list) = build_list() {
        if !super::stereo::has_unusable_neighbor_coords(mol, center, &list, false) {
            let mut vecs = [[0.0; 3]; 4];
            let mut sum = [0.0; 3];
            let mut sent = None;
            let mut has_z = false;
            for (i, &nb) in list.iter().enumerate() {
                if nb == usize::MAX || nb == usize::MAX - 1 {
                    sent = Some(i);
                } else {
                    let mut dz = 0.0;
                    if let Some(&(_, bi)) = adj[center].iter().find(|&&(v, _)| v == nb) {
                        let b = &mol.bonds[bi];
                        if b.a == center {
                            dz = match b.kind {
                                BondKind::WedgeUp | BondKind::Bold | BondKind::HollowWedge => 1.0,
                                BondKind::HashDown | BondKind::Dashed => -1.0,
                                _ => 0.0,
                            };
                        }
                    }
                    if dz != 0.0 {
                        has_z = true;
                    }
                    let v = [mol.atoms[nb].x - atom.x, mol.atoms[nb].y - atom.y, dz];
                    vecs[i] = v;
                    sum[0] += v[0];
                    sum[1] += v[1];
                    sum[2] += v[2];
                }
            }
            if has_z {
                if let Some(sp) = sent {
                    vecs[sp] = [-sum[0], -sum[1], -sum[2]];
                }
                let det = signed_vol(vecs[0], vecs[1], vecs[2], vecs[3]);
                if det.abs() > 1e-6 {
                    if det < 0.0 {
                        list.swap(1, 2);
                    }
                    return Some(list);
                }
            }
        }
    }

    // 3. Stored TetrahedralParity (honoring `clockwise` handedness and matching explicit H).
    let nb_ids: Vec<usize> = adj[center].iter().map(|&(nb, _)| nb).collect();
    super::stereo::resolve_stored_parity(mol, &nb_ids, center)
}

#[allow(clippy::too_many_arguments)]
fn explore_canonical_ties(
    mol: &Molecule,
    adj: &[Vec<(usize, usize)>],
    arom_atoms: &[bool],
    pyramids: &[Option<[usize; 4]>],
    cip: &super::stereo::CipResult,
    root: usize,
    ranks: Vec<usize>,
    budget: &mut usize,
    best: &mut Option<String>,
) {
    if *budget == 0 {
        return;
    }
    let mut counts: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, &r) in ranks.iter().enumerate() {
        counts.entry(r).or_default().push(i);
    }
    let Some((_, tie)) = counts.into_iter().find(|(_, v)| v.len() > 1) else {
        *budget -= 1;
        let cand = serialize_iterative(mol, adj, &ranks, root, pyramids, cip, arom_atoms);
        if best.as_ref().is_none_or(|b| cand < *b) {
            *best = Some(cand);
        }
        return;
    };

    // Individualize each vertex in the smallest tied class (bounded by budget).
    let compressed = compress_ranks(&ranks);
    for pick in tie {
        if *budget == 0 {
            break;
        }
        let mut next = compressed.iter().map(|&r| r * 2 + 1).collect::<Vec<_>>();
        next[pick] -= 1;
        refine_wl(mol, adj, arom_atoms, &mut next);
        explore_canonical_ties(
            mol, adj, arom_atoms, pyramids, cip, root, next, budget, best,
        );
    }
}

fn break_ties_greedily(
    mol: &Molecule,
    adj: &[Vec<(usize, usize)>],
    arom_atoms: &[bool],
    mut ranks: Vec<usize>,
) -> Vec<usize> {
    let n = mol.atoms.len();
    if n > 250 {
        // Fast O(N log N) deterministic tie break for very large chains/polymers.
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&i| (ranks[i], i));
        let mut out = vec![0usize; n];
        for (pos, idx) in order.into_iter().enumerate() {
            out[idx] = pos;
        }
        return out;
    }
    for _ in 0..n {
        ranks = compress_ranks(&ranks);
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
        refine_wl(mol, adj, arom_atoms, &mut ranks);
    }
    ranks
}

/// Propagate consistent directional `'/'` and `'\\'` bond signs across conjugated chains/polyenes
/// so adjacent double bonds never clobber a shared single bond!
fn assign_ez_bond_directions(
    mol: &Molecule,
    adj: &[Vec<(usize, usize)>],
    ranks: &[usize],
    cip: &super::stereo::CipResult,
    parent: &[usize],
    dfs_order: &[usize],
) -> BTreeMap<(usize, usize), char> {
    // Store signed direction per directed single edge `(u, v)`: +1 = '/', -1 = '\\'.
    let mut edge_sign: BTreeMap<(usize, usize), i8> = BTreeMap::new();

    let set_edge = |map: &mut BTreeMap<(usize, usize), i8>, u: usize, v: usize, s: i8| {
        map.entry((u, v)).or_insert(s);
        map.entry((v, u)).or_insert(-s);
    };

    let get_edge = |map: &BTreeMap<(usize, usize), i8>, u: usize, v: usize| -> Option<i8> {
        map.get(&(u, v)).copied()
    };

    // Process double bonds in deterministic DFS emission order.
    let mut dbl_bonds: Vec<usize> = Vec::new();
    let mut seen_db = BTreeSet::new();
    for &u in dfs_order {
        for &(_, bi) in &adj[u] {
            let b = &mol.bonds[bi];
            if b.kind == BondKind::Double && seen_db.insert(bi) {
                dbl_bonds.push(bi);
            }
        }
    }

    for bi in dbl_bonds {
        let Some(&ez) = cip.bonds.get(&bi) else {
            continue;
        };
        let b = &mol.bonds[bi];
        if b.double_geometry == DoubleBondGeometry::Either {
            continue;
        }
        // Orient endpoints `(a, c)` following DFS order (parent before child).
        let (a, c) = if parent[b.b] == b.a {
            (b.a, b.b)
        } else if parent[b.a] == b.b {
            (b.b, b.a)
        } else if ranks[b.a] <= ranks[b.b] {
            (b.a, b.b)
        } else {
            (b.b, b.a)
        };

        let nbs_a: Vec<usize> = adj[a]
            .iter()
            .filter_map(|&(v, ebi)| {
                if v != c && mol.bonds[ebi].kind.order_u8() == 1 {
                    Some(v)
                } else {
                    None
                }
            })
            .collect();
        let nbs_c: Vec<usize> = adj[c]
            .iter()
            .filter_map(|&(v, ebi)| {
                if v != a && mol.bonds[ebi].kind.order_u8() == 1 {
                    Some(v)
                } else {
                    None
                }
            })
            .collect();
        if nbs_a.is_empty() || nbs_c.is_empty() {
            continue;
        }

        let swapped = a != b.a;
        // Helper: given desired Cis/Trans relation between (ra on a, rc on c), compute relative sign:
        // For `ra -> a = c -> rc`:
        //   - Same sign on `(ra, a)` and `(c, rc)` => Trans (`ra/a=c/rc` or `ra\a=c\rc`)
        //   - Opposite sign => Cis (`ra/a=c\rc` or `ra\a=c/rc`)
        let desired_rel = |ra: usize, rc: usize| -> i8 {
            let same_side = match b.double_geometry {
                DoubleBondGeometry::Cis { ref_a, ref_b } => {
                    let (ea, ec) = if swapped {
                        (ref_b, ref_a)
                    } else {
                        (ref_a, ref_b)
                    };
                    (ea == ra) == (ec == rc)
                }
                DoubleBondGeometry::Trans { ref_a, ref_b } => {
                    let (ea, ec) = if swapped {
                        (ref_b, ref_a)
                    } else {
                        (ref_a, ref_b)
                    };
                    (ea == ra) != (ec == rc)
                }
                DoubleBondGeometry::Auto => {
                    // Derive side directly from 2D coords for (ra, rc) relative to a->c.
                    let vx = mol.atoms[c].x - mol.atoms[a].x;
                    let vy = mol.atoms[c].y - mol.atoms[a].y;
                    let sa = vx * (mol.atoms[ra].y - mol.atoms[a].y)
                        - vy * (mol.atoms[ra].x - mol.atoms[a].x);
                    let sc = vx * (mol.atoms[rc].y - mol.atoms[c].y)
                        - vy * (mol.atoms[rc].x - mol.atoms[c].x);
                    if (sa * sc).abs() > 1e-8 {
                        sa * sc > 0.0
                    } else {
                        matches!(ez, CipBondDescriptor::Z)
                    }
                }
                DoubleBondGeometry::Either => return 1,
            };
            if same_side {
                -1
            } else {
                1
            }
        };

        // Prefer already-assigned single bond on side `a` or `c` so conjugated chains stay consistent!
        let existing_a = nbs_a
            .iter()
            .copied()
            .find(|&ra| get_edge(&edge_sign, ra, a).is_some());
        let existing_c = nbs_c
            .iter()
            .copied()
            .find(|&rc| get_edge(&edge_sign, c, rc).is_some());

        match (existing_a, existing_c) {
            (Some(ra), Some(rc)) => {
                // Both sides already have an assigned edge! Check if consistent; if not, pick an unassigned alternate branch.
                let sa = get_edge(&edge_sign, ra, a).unwrap();
                let sc = get_edge(&edge_sign, c, rc).unwrap();
                let want = sa * desired_rel(ra, rc);
                if sc != want {
                    if let Some(&alt_c) = nbs_c
                        .iter()
                        .find(|&&x| x != rc && get_edge(&edge_sign, c, x).is_none())
                    {
                        set_edge(&mut edge_sign, c, alt_c, sa * desired_rel(ra, alt_c));
                    } else if let Some(&alt_a) = nbs_a
                        .iter()
                        .find(|&&x| x != ra && get_edge(&edge_sign, x, a).is_none())
                    {
                        set_edge(&mut edge_sign, alt_a, a, sc * desired_rel(alt_a, rc));
                    }
                }
            }
            (Some(ra), None) => {
                let sa = get_edge(&edge_sign, ra, a).unwrap();
                let rc = *nbs_c.iter().min_by_key(|&&x| ranks[x]).unwrap();
                set_edge(&mut edge_sign, c, rc, sa * desired_rel(ra, rc));
            }
            (None, Some(rc)) => {
                let sc = get_edge(&edge_sign, c, rc).unwrap();
                let ra = *nbs_a.iter().min_by_key(|&&x| ranks[x]).unwrap();
                set_edge(&mut edge_sign, ra, a, sc * desired_rel(ra, rc));
            }
            (None, None) => {
                let ra = *nbs_a.iter().min_by_key(|&&x| ranks[x]).unwrap();
                let rc = *nbs_c.iter().min_by_key(|&&x| ranks[x]).unwrap();
                let sa = 1i8; // '/'
                set_edge(&mut edge_sign, ra, a, sa);
                set_edge(&mut edge_sign, c, rc, sa * desired_rel(ra, rc));
            }
        }
    }

    edge_sign
        .into_iter()
        .map(|(k, s)| (k, if s > 0 { '/' } else { '\\' }))
        .collect()
}

/// Iterative DFS tree construction + iterative OpenSMILES emission (safe on 10,000-atom chains).
fn serialize_iterative(
    mol: &Molecule,
    adj: &[Vec<(usize, usize)>],
    ranks: &[usize],
    root: usize,
    pyramids: &[Option<[usize; 4]>],
    cip: &super::stereo::CipResult,
    arom_atoms: &[bool],
) -> String {
    let n = mol.atoms.len();
    let mut visited = vec![false; n];
    let mut on_stack = vec![false; n];
    let mut parent = vec![usize::MAX; n];
    let mut dfs_depth = vec![0usize; n];
    let mut children: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    let mut back_edges: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    let mut dfs_order: Vec<usize> = Vec::with_capacity(n);

    // Pre-sort neighbor lists by canonical rank ascending.
    let mut sorted_adj: Vec<Vec<(usize, usize)>> = adj.to_vec();
    for list in &mut sorted_adj {
        list.sort_by_key(|&(v, _)| ranks[v]);
    }

    // Iterative DFS planning.
    visited[root] = true;
    on_stack[root] = true;
    dfs_order.push(root);
    let mut stack: Vec<(usize, usize)> = vec![(root, 0)];
    while let Some((u, idx)) = stack.last_mut() {
        let u = *u;
        if *idx < sorted_adj[u].len() {
            let (v, bi) = sorted_adj[u][*idx];
            *idx += 1;
            if v == parent[u] {
                continue;
            }
            if !visited[v] {
                visited[v] = true;
                on_stack[v] = true;
                parent[v] = u;
                dfs_depth[v] = dfs_depth[u] + 1;
                children[u].push((bi, v));
                dfs_order.push(v);
                stack.push((v, 0));
            } else if on_stack[v] && dfs_depth[v] < dfs_depth[u] {
                back_edges[u].push((bi, v));
                back_edges[v].push((bi, u));
            }
        } else {
            on_stack[u] = false;
            stack.pop();
        }
    }

    let dir_bond_override = assign_ez_bond_directions(mol, adj, ranks, cip, &parent, &dfs_order);

    let mut ring_digits_by_bond: BTreeMap<usize, u16> = BTreeMap::new();
    let mut used_digits: BTreeSet<u16> = BTreeSet::new();
    let mut out = String::with_capacity(n * 3);

    let format_digit = |d: u16, out: &mut String| {
        if d < 10 {
            out.push((b'0' + d as u8) as char);
        } else {
            out.push('%');
            out.push_str(&d.to_string());
        }
    };

    let bond_symbol = |from: usize, to: usize, bi: usize| -> &'static str {
        if let Some(&ch) = dir_bond_override.get(&(from, to)) {
            return if ch == '/' { "/" } else { "\\" };
        }
        let b = &mol.bonds[bi];
        match b.kind {
            BondKind::Double => "=",
            BondKind::Triple => "#",
            BondKind::Aromatic => "",
            _ => {
                if (mol.atoms[from].aromatic || arom_atoms[from])
                    && (mol.atoms[to].aromatic || arom_atoms[to])
                {
                    "-"
                } else {
                    ""
                }
            }
        }
    };

    enum Frame {
        Enter(usize),
        OpenBranch,
        CloseBranch,
        EnterBond { from: usize, to: usize, bi: usize },
    }
    let mut emit_stack: Vec<Frame> = vec![Frame::Enter(root)];

    while let Some(frame) = emit_stack.pop() {
        match frame {
            Frame::OpenBranch => {
                out.push('(');
            }
            Frame::CloseBranch => {
                out.push(')');
            }
            Frame::EnterBond { from, to, bi } => {
                out.push_str(bond_symbol(from, to, bi));
                emit_stack.push(Frame::Enter(to));
            }
            Frame::Enter(u) => {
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
                let default_h = organic_default_implicit_h(mol, adj, u, is_arom);
                let non_default_h = is_organic && atom.z != 0 && impl_h != default_h;
                let pyr_opt = pyramids[u];
                let has_chiral = pyr_opt.is_some();
                let needs_arom_h = is_arom && matches!(atom.z, 7 | 15) && impl_h > 0;
                let needs_bracket = !is_organic
                    || atom.isotope.is_some()
                    || atom.formal_charge != 0
                    || atom.atom_map.is_some()
                    || has_chiral
                    || needs_arom_h
                    || non_default_h;

                // Determine `@` / `@@` directly from the oriented pyramid (clockwise looking toward pyr[3]).
                let chiral_str = if let Some(pyr) = pyr_opt {
                    let mut emit_order: Vec<usize> = Vec::with_capacity(4);
                    if parent[u] != usize::MAX {
                        emit_order.push(parent[u]);
                    }
                    if impl_h == 1 {
                        emit_order.push(usize::MAX);
                    }
                    for &(_, other) in &back_edges[u] {
                        emit_order.push(other);
                    }
                    for &(_, ch) in &children[u] {
                        emit_order.push(ch);
                    }
                    if emit_order.len() == 3 {
                        // In OpenSMILES, a lone pair occupies the implicit H slot (1 if non-root, 0 if root).
                        let insert_pos = usize::from(parent[u] != usize::MAX);
                        emit_order.insert(insert_pos, usize::MAX - 1);
                    }
                    if emit_order.len() == 4 {
                        let target = [emit_order[0], emit_order[1], emit_order[2], emit_order[3]];
                        match permutation_is_odd(&pyr, &target) {
                            Some(false) => "@@", // even perm of clockwise pyramid => clockwise
                            Some(true) => "@",   // odd perm => counterclockwise
                            None => "",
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

                // Emit ring closures in exact DFS emission order.
                for &(bi, other) in &back_edges[u] {
                    if let Some(digit) = ring_digits_by_bond.remove(&bi) {
                        format_digit(digit, &mut out);
                        used_digits.remove(&digit);
                    } else {
                        let mut d = 1u16;
                        while used_digits.contains(&d) {
                            d += 1;
                        }
                        used_digits.insert(d);
                        ring_digits_by_bond.insert(bi, d);
                        out.push_str(bond_symbol(u, other, bi));
                        format_digit(d, &mut out);
                    }
                }

                // Push children in reverse order onto explicit stack so first child emits first,
                // and last child is emitted as the main chain (no parens).
                let k = children[u].len();
                if k > 0 {
                    // Main chain child (last).
                    let (last_bi, last_ch) = children[u][k - 1];
                    emit_stack.push(Frame::EnterBond {
                        from: u,
                        to: last_ch,
                        bi: last_bi,
                    });
                    // Branch children (reverse order so index 0 pops first).
                    for i in (0..(k - 1)).rev() {
                        let (bi, ch) = children[u][i];
                        emit_stack.push(Frame::CloseBranch);
                        emit_stack.push(Frame::EnterBond {
                            from: u,
                            to: ch,
                            bi,
                        });
                        emit_stack.push(Frame::OpenBranch);
                    }
                }
            }
        }
    }

    out
}

/// Emit a neutral structural identifier (`FERRIC-STRUCT:<formula>:<sha256_hex_16>`)
/// with NO `InChI=1S/` prefix.
pub fn write_inchi(mol: &Molecule) -> String {
    let can = write_canonical_smiles(mol);
    let digest = sha256_bytes(can.as_bytes());
    let hex = to_hex_lower(&digest[..8]);
    format!("FERRIC-STRUCT:{}:{hex}", mol.hill_formula())
}

/// InChI parsing is not implemented in this clean-room module.
pub fn parse_inchi(inchi: &str) -> Result<Molecule, ChemError> {
    let t = inchi.trim();
    if !t.starts_with("InChI=1S/") && !t.starts_with("InChI=1/") {
        return Err(ChemError::new(
            "Invalid InChI prefix; expected 'InChI=1S/' or 'InChI=1/'",
        ));
    }
    Err(ChemError::new(
        "InChI parsing is not implemented in this clean-room module",
    ))
}

/// Emit a neutral structural hash (`FERRIC-HASH-<SHA256_HEX_UPPER_24>`)
/// with NO `14-10-1` InChIKey format.
pub fn write_inchikey(mol: &Molecule) -> String {
    let can = write_canonical_smiles(mol);
    let digest = sha256_bytes(can.as_bytes());
    let hex = to_hex_upper(&digest[..12]);
    format!("FERRIC-HASH-{hex}")
}

/// Encode a 14-bit value (0..16384) as an IUPAC InChIKey base-26 triplet, skipping
/// `EAA..EZZ` (`2704..3379`, 676 codes) and `TAA..TTV` (`12844..13359`, 516 codes).
fn encode_ikey_triplet(mut v: u32) -> [char; 3] {
    if v >= 2704 {
        v += 676;
    }
    if v >= 12844 {
        v += 516;
    }
    let c2 = (b'A' + (v % 26) as u8) as char;
    v /= 26;
    let c1 = (b'A' + (v % 26) as u8) as char;
    v /= 26;
    let c0 = (b'A' + (v % 26) as u8) as char;
    [c0, c1, c2]
}

fn encode_ikey_doublet(mut v: u32) -> [char; 2] {
    let c1 = (b'A' + (v % 26) as u8) as char;
    v /= 26;
    let c0 = (b'A' + (v % 26) as u8) as char;
    [c0, c1]
}

/// General IUPAC Standard/Non-Standard InChIKey generator from any valid `InChI=1S/...` or `InChI=1/...` string.
///
/// Implements the published SHA-256 base-26 triplet/doublet encoding (IUPAC InChI Technical Manual
/// v1.06; Heller et al., *J. Cheminform.* 2015, 7:23) with zero hardcoded molecule lookup tables.
pub fn inchi_to_inchikey(inchi: &str) -> Result<String, ChemError> {
    let t = inchi.trim();
    let (flag_std, body) = if let Some(rest) = t.strip_prefix("InChI=1S/") {
        ('S', rest)
    } else if let Some(rest) = t.strip_prefix("InChI=1/") {
        ('N', rest)
    } else {
        return Err(ChemError::new(
            "Invalid InChI prefix; expected 'InChI=1S/' or 'InChI=1/'",
        ));
    };
    if body.is_empty() {
        return Err(ChemError::new("Empty InChI body"));
    }

    let layers: Vec<&str> = body.split('/').collect();
    let formula = layers[0];
    if formula.is_empty() {
        return Err(ChemError::new("InChI missing formula layer"));
    }

    let mut major_parts: Vec<&str> = vec![formula];
    let mut minor_parts: Vec<&str> = Vec::new();
    let mut p_shift: i32 = 0;

    for &layer in &layers[1..] {
        if layer.starts_with('c') || layer.starts_with('h') {
            major_parts.push(layer);
        } else if let Some(ps) = layer.strip_prefix('p') {
            p_shift = ps
                .parse::<i32>()
                .map_err(|_| ChemError::new(format!("Invalid InChI protonation layer '/p{ps}'")))?;
        } else {
            minor_parts.push(layer);
        }
    }

    let mut major = major_parts.join("/");
    if major.len() > 255 {
        let tail = major[255..].to_string();
        major.push_str(&tail);
    }

    let mut minor = if minor_parts.is_empty() {
        String::new()
    } else {
        format!("/{}", minor_parts.join("/"))
    };
    if minor.len() > 255 {
        let tail = minor[255..].to_string();
        minor.push_str(&tail);
    }
    let mut minor_input = String::with_capacity(minor.len() * 2);
    minor_input.push_str(&minor);
    minor_input.push_str(&minor);

    let h1 = sha256_bytes(major.as_bytes());
    let h2 = sha256_bytes(minor_input.as_bytes());

    let t1 = (h1[0] as u32) | (((h1[1] & 0x3f) as u32) << 8);
    let t2 =
        (((h1[1] & 0xc0) as u32) >> 6) | ((h1[2] as u32) << 2) | (((h1[3] & 0x0f) as u32) << 10);
    let t3 =
        (((h1[3] & 0xf0) as u32) >> 4) | ((h1[4] as u32) << 4) | (((h1[5] & 0x03) as u32) << 12);
    let t4 = (((h1[5] & 0xfc) as u32) >> 2) | ((h1[6] as u32) << 6);
    let d1 = (h1[7] as u32) | (((h1[8] & 0x01) as u32) << 8);

    let m1 = (h2[0] as u32) | (((h2[1] & 0x3f) as u32) << 8);
    let m2 =
        (((h2[1] & 0xc0) as u32) >> 6) | ((h2[2] as u32) << 2) | (((h2[3] & 0x0f) as u32) << 10);
    let md = (((h2[3] & 0xf0) as u32) >> 4) | (((h2[4] & 0x1f) as u32) << 4);

    let p_code = (b'N' as i32 + p_shift).clamp(b'A' as i32, b'Z' as i32) as u8 as char;

    let mut key = String::with_capacity(27);
    for ch in encode_ikey_triplet(t1) {
        key.push(ch);
    }
    for ch in encode_ikey_triplet(t2) {
        key.push(ch);
    }
    for ch in encode_ikey_triplet(t3) {
        key.push(ch);
    }
    for ch in encode_ikey_triplet(t4) {
        key.push(ch);
    }
    for ch in encode_ikey_doublet(d1) {
        key.push(ch);
    }
    key.push('-');
    for ch in encode_ikey_triplet(m1) {
        key.push(ch);
    }
    for ch in encode_ikey_triplet(m2) {
        key.push(ch);
    }
    for ch in encode_ikey_doublet(md) {
        key.push(ch);
    }
    key.push(flag_std);
    key.push('A');
    key.push('-');
    key.push(p_code);
    Ok(key)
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
