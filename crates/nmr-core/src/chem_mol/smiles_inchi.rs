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
    atomic_number_from_symbol, is_metal, symbol_from_atomic_number, Atom, BondKind, ChemDocument,
    ChemError, DoubleBondGeometry, Molecule, Radical, ReactionArrow, ReactionArrowKind,
    TetrahedralParity, DEFAULT_MASS_NUMBERS,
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
                            if matches!(
                                (p1, p2),
                                (PendingBondKind::Up, PendingBondKind::Up)
                                    | (PendingBondKind::Down, PendingBondKind::Down)
                            ) {
                                return Err(ChemError::new(
                                    "Conflicting ring-closure directional stereo tags in SMILES",
                                ));
                            }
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

    normalize_pentavalent_nitro_mol(&mut mol);
    validate_standard_neutral_valence_mol(&mol)?;

    clean_2d(&mut mol);
    Ok(mol)
}

/// Returns `true` for boron and metallic elements whose neutral donor bonds from `N`/`O`/`C`
/// (e.g., `N(C)(C)(C)B`, `O(C)(C)B(F)(F)F`, `CN(C)(C)[Pd]Cl`, `[Fe](C#O)5`) are dative/coordinate.
fn is_metal_or_boron_z(z: u8) -> bool {
    matches!(
        z,
        3 | 4
            | 5
            | 11..=13
            | 19..=31
            | 37..=50
            | 55..=83
            | 87..=112
    )
}

/// Returns `true` if `o_idx` is a neutral terminal carbonyl oxygen in a metal-carbonyl ligand
/// (`M-C#O`, written without formal `[C-]#[O+]` charges).
fn is_metal_carbonyl_oxygen(mol: &Molecule, o_idx: usize) -> bool {
    let nbs = mol.covalent_neighbors(o_idx);
    if nbs.len() != 1 {
        return false;
    }
    let (c_idx, bi) = nbs[0];
    if mol.bonds[bi].kind != BondKind::Triple || mol.atoms[c_idx].z != 6 {
        return false;
    }
    mol.covalent_neighbors(c_idx)
        .iter()
        .any(|&(m_idx, _)| is_metal_or_boron_z(mol.atoms[m_idx].z))
}

/// Normalize pentavalent neutral nitrogen groups (`R-N(=O)=O` -> `R-[N+](=O)[O-]`,
/// `R3N=O` -> `R3[N+][O-]`, azides `R-N=N#N` -> `R-N=[N+]=[N-]`, and diazo `C=N#N` -> `C=[N+]=[N-]`)
/// before standard-valence checking.
fn normalize_pentavalent_nitro_mol(mol: &mut Molecule) {
    let n = mol.atoms.len();
    let mut updates: Vec<(usize, usize, usize, BondKind)> = Vec::new();
    for idx in 0..n {
        let atom = &mol.atoms[idx];
        if atom.z != 7 || atom.formal_charge != 0 || mol.implicit_hydrogens(idx) != 0 {
            continue;
        }
        let nbs = mol.covalent_neighbors(idx);
        let bo_sum: u16 = nbs
            .iter()
            .map(|&(_, bi)| u16::from(mol.bonds[bi].kind.valence_order()))
            .sum();
        if bo_sum != 5 {
            continue;
        }
        // Nitro (`R-N(=O)=O`) or N-oxide (`R3N=O`): convert a terminal `=O` to `-[O-]`.
        let mut double_ox: Vec<(usize, usize)> = Vec::new();
        let mut triple_term_n: Vec<(usize, usize)> = Vec::new();
        for &(nb, bi) in &nbs {
            let b = &mol.bonds[bi];
            let nb_atom = &mol.atoms[nb];
            if b.kind == BondKind::Double
                && nb_atom.z == 8
                && nb_atom.formal_charge == 0
                && mol.covalent_neighbors(nb).len() == 1
                && mol.implicit_hydrogens(nb) == 0
            {
                double_ox.push((nb, bi));
            } else if b.kind == BondKind::Triple
                && nb_atom.z == 7
                && nb_atom.formal_charge == 0
                && mol.covalent_neighbors(nb).len() == 1
                && mol.implicit_hydrogens(nb) == 0
            {
                triple_term_n.push((nb, bi));
            }
        }
        if !double_ox.is_empty() {
            double_ox.sort_by_key(|&(o_idx, _)| (mol.atoms[o_idx].isotope, o_idx));
            let (o_neg_idx, o_neg_bi) = double_ox[0];
            updates.push((idx, o_neg_idx, o_neg_bi, BondKind::Single));
        } else if !triple_term_n.is_empty() {
            // Azide (`R-N=N#N`) and diazo (`C=N#N`) -> `=[N+]=[N-]`.
            triple_term_n.sort_by_key(|&(n_idx, _)| (mol.atoms[n_idx].isotope, n_idx));
            let (n_neg_idx, n_neg_bi) = triple_term_n[0];
            updates.push((idx, n_neg_idx, n_neg_bi, BondKind::Double));
        }
    }
    for (n_idx, neg_idx, neg_bi, new_kind) in updates {
        mol.atoms[n_idx].formal_charge = 1;
        mol.atoms[n_idx].explicit_hydrogens = Some(0);
        mol.atoms[neg_idx].formal_charge = -1;
        mol.atoms[neg_idx].explicit_hydrogens = Some(0);
        mol.bonds[neg_bi].kind = new_kind;
    }
}

/// Fail closed on neutral closed-shell organic hypervalence (`C > 4`, `N > 3`, `O > 2`),
/// while permitting charged species (e.g. `[NH4+]`, `[O-]`), normalized pentavalent N
/// (nitro, N-oxide, azide, diazo), hypervalent `P`/`S`/`I`/`Xe`, boron/metal donor
/// complexes, and metal carbonyl ligands (`M-C#O`).
fn validate_standard_neutral_valence_mol(mol: &Molecule) -> Result<(), ChemError> {
    for (idx, atom) in mol.atoms.iter().enumerate() {
        if atom.formal_charge != 0 || atom.superatom_label.is_some() {
            continue;
        }
        let max_neutral = match atom.z {
            6 => 4u16,
            7 => 3u16,
            8 => 2u16,
            _ => continue,
        };
        if atom.z == 8 && is_metal_carbonyl_oxygen(mol, idx) {
            continue;
        }
        let mut bo_sum = 0u16;
        let mut arom_deg = 0u16;
        for b in &mol.bonds {
            let Some(nb) = b.other(idx) else {
                continue;
            };
            if matches!(
                b.kind,
                BondKind::Dative | BondKind::Hydrogen | BondKind::Ionic
            ) {
                continue;
            }
            // Exempt dative/coordinate bonds from neutral N/O/C donors to metals or boron.
            if is_metal_or_boron_z(mol.atoms[nb].z) {
                continue;
            }
            if b.kind == BondKind::Aromatic {
                arom_deg += 1;
                bo_sum += 1;
            } else {
                bo_sum += u16::from(b.kind.valence_order());
            }
        }
        let ih = u16::from(mol.implicit_hydrogens(idx));
        let total = bo_sum + ih;
        // For neutral aromatic carbon without any exocyclic double bond (to C, P, N, O, S, etc.),
        // the Kekulé pi bond adds 1 to the bonding valence.
        let has_exo_double = mol
            .covalent_neighbors(idx)
            .iter()
            .any(|&(_, bi)| mol.bonds[bi].kind == BondKind::Double);
        let eff_total = if atom.z == 6 && atom.aromatic && arom_deg >= 2 && !has_exo_double {
            total + 1
        } else {
            total
        };
        if bo_sum > max_neutral || eff_total > max_neutral {
            return Err(ChemError::new(format!(
                "Standard-valence violation on neutral {} (atom {idx}): bond order sum {bo_sum}, total valence {eff_total} > {max_neutral}",
                atom.symbol
            )));
        }
    }
    Ok(())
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
                    let has_3d = mol.atoms.iter().any(|at| at.z_coord.is_some());
                    if has_3d {
                        let pa_pos = [
                            mol.atoms[a].x,
                            mol.atoms[a].y,
                            mol.atoms[a].z_coord.unwrap_or(0.0),
                        ];
                        let pc_pos = [
                            mol.atoms[c].x,
                            mol.atoms[c].y,
                            mol.atoms[c].z_coord.unwrap_or(0.0),
                        ];
                        let pr_a = [
                            mol.atoms[ra].x,
                            mol.atoms[ra].y,
                            mol.atoms[ra].z_coord.unwrap_or(0.0),
                        ];
                        let pr_c = [
                            mol.atoms[rc].x,
                            mol.atoms[rc].y,
                            mol.atoms[rc].z_coord.unwrap_or(0.0),
                        ];
                        let v2 = [
                            pc_pos[0] - pa_pos[0],
                            pc_pos[1] - pa_pos[1],
                            pc_pos[2] - pa_pos[2],
                        ];
                        let v2_len = (v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2]).sqrt();
                        if v2_len > 1e-6 {
                            let bh = [v2[0] / v2_len, v2[1] / v2_len, v2[2] / v2_len];
                            let v1 = [
                                pr_a[0] - pa_pos[0],
                                pr_a[1] - pa_pos[1],
                                pr_a[2] - pa_pos[2],
                            ];
                            let v3 = [
                                pr_c[0] - pc_pos[0],
                                pr_c[1] - pc_pos[1],
                                pr_c[2] - pc_pos[2],
                            ];
                            let p1 = v1[0] * bh[0] + v1[1] * bh[1] + v1[2] * bh[2];
                            let p3 = v3[0] * bh[0] + v3[1] * bh[1] + v3[2] * bh[2];
                            let u1 = [v1[0] - p1 * bh[0], v1[1] - p1 * bh[1], v1[2] - p1 * bh[2]];
                            let u3 = [v3[0] - p3 * bh[0], v3[1] - p3 * bh[1], v3[2] - p3 * bh[2]];
                            let dot = u1[0] * u3[0] + u1[1] * u3[1] + u1[2] * u3[2];
                            if dot.abs() > 1e-8 {
                                dot > 0.0
                            } else {
                                matches!(ez, CipBondDescriptor::Z)
                            }
                        } else {
                            matches!(ez, CipBondDescriptor::Z)
                        }
                    } else {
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
                }
                DoubleBondGeometry::Either => return 1,
            };
            if same_side {
                -1
            } else {
                1
            }
        };

        // Prefer heavy-atom flanking single bonds over explicit `[H]` bonds so emitted '/' and '\'
        // stay intact under downstream `RemoveHs` (e.g. RDKit on ring alkenes exported with H).
        let pick_pref = |nbs: &[usize]| -> usize {
            *nbs.iter()
                .min_by_key(|&&x| (usize::from(mol.atoms[x].z == 1), ranks[x]))
                .unwrap()
        };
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
                let rc = pick_pref(&nbs_c);
                set_edge(&mut edge_sign, c, rc, sa * desired_rel(ra, rc));
            }
            (None, Some(rc)) => {
                let sc = get_edge(&edge_sign, c, rc).unwrap();
                let ra = pick_pref(&nbs_a);
                set_edge(&mut edge_sign, ra, a, sc * desired_rel(ra, rc));
            }
            (None, None) => {
                let ra = pick_pref(&nbs_a);
                let rc = pick_pref(&nbs_c);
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

/// Parse a Standard or Non-Standard IUPAC InChI (`InChI=1S/...` or `InChI=1/...`) string into a
/// `Molecule` with fail-closed validation and generated 2D coordinates.
///
/// Provenance:
/// - IUPAC InChI Technical Manual v1.06 (Heller, McNaught, Pletnev, Stein & Tchekhovskoi,
///   *J. Cheminform.* 2015, 7:23): Hill formula layer, `/c` connection table, `/h` fixed and
///   mobile hydrogens, `/q` and `/p` charge/protonation layers, `/b` double-bond `(E)/(Z)` parity,
///   `/t`+`/m`+`/s` absolute tetrahedral parity, `/i` isotopic layer (including isotopic `/h`,
///   `/b`, `/t`, `/m`, `/s`), and `/f` fixed-H section.
/// - Bond-order reconstruction: original clean-room unit-propagating backtracking CSP solver
///   against standard main-group and noble-gas valences.
/// - Mobile-H tautomer selection: deterministic chemical-preference ranking (preferring `C=O`,
///   `C=S`, `S=O`, `P=O` double bonds, exocyclic `NH2`, and aromatic azole/purine `NH` with
///   lowest-canonical-index tie-breaking).
///
/// Fail-closed behavior: returns `Err(ChemError)` (suggesting SMILES paste) on unsupported layers
/// (`/r`, etc.), duplicate layers within a section, atomic hydrogen radical (`InChI=1S/H`),
/// relative/racemic stereo (`/s2`, `/s3`), metal coordination or ambiguous transition-metal
/// oxidation state, malformed/out-of-range `/i` or `/f` layers, ambiguous charge/protonation
/// placement, or unsatisfiable valences.
pub fn parse_inchi(inchi: &str) -> Result<Molecule, ChemError> {
    parse_inchi_inner(inchi).map_err(|mut e| {
        if !e.message.contains("SMILES") {
            e.message.push_str(" — paste SMILES instead");
        }
        e
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InchiSection {
    Main,
    Isotopic,
    FixedH,
}

#[derive(Clone, Debug, Default)]
struct InchiCompIsotopes {
    /// Explicit mass number override for heavy atom `i` (or H atom `i` when `n_heavy == 0`).
    heavy_iso: BTreeMap<usize, u16>,
    /// Explicit deuterium counts attached to heavy atom `i`.
    d_counts: BTreeMap<usize, u8>,
    /// Explicit tritium counts attached to heavy atom `i`.
    t_counts: BTreeMap<usize, u8>,
    /// Optional explicit protium counts validated on heavy atom `i`.
    h_counts: BTreeMap<usize, u8>,
    /// Exchangeable deuterium count from isotopic `/h` sublayer.
    exch_d: u8,
    /// Exchangeable tritium count from isotopic `/h` sublayer.
    exch_t: u8,
}

impl InchiCompIsotopes {
    fn is_empty(&self) -> bool {
        self.heavy_iso.is_empty()
            && self.d_counts.is_empty()
            && self.t_counts.is_empty()
            && self.h_counts.is_empty()
            && self.exch_d == 0
            && self.exch_t == 0
    }
}

/// IUPAC InChI Technical Manual v1.06 rounded average atomic weights for `/i` relative shifts.
fn inchi_standard_mass(z: u8) -> u16 {
    match z {
        1 => 1,
        2 => 4,
        3 => 7,
        4 => 9,
        5 => 11,
        6 => 12,
        7 => 14,
        8 => 16,
        9 => 19,
        10 => 20,
        11 => 23,
        12 => 24,
        13 => 27,
        14 => 28,
        15 => 31,
        16 => 32,
        17 => 35,
        18 => 40,
        19 => 39,
        20 => 40,
        32 => 73,
        33 => 75,
        34 => 79,
        35 => 80,
        36 => 84,
        50 => 119,
        51 => 122,
        52 => 128,
        53 => 127,
        54 => 131,
        82 => 207,
        _ => DEFAULT_MASS_NUMBERS.get(z as usize).copied().unwrap_or(0),
    }
}

/// Post-transition Group 14 main-group metals allowed covalently with standard valence 4.
fn is_main_group_covalent_metal(z: u8) -> bool {
    matches!(z, 50 | 82)
}

fn validate_inchi_s_layer(sv: &str, ctx: &str) -> Result<(), ChemError> {
    match sv {
        "1" => Ok(()),
        "2" => Err(ChemError::new(format!(
            "Relative stereochemistry (/s2) in {ctx} is not supported in fail-closed InChI parser"
        ))),
        "3" => Err(ChemError::new(format!(
            "Racemic stereochemistry (/s3) in {ctx} is not supported in fail-closed InChI parser"
        ))),
        _ => Err(ChemError::new(format!(
            "Invalid or unsupported InChI stereo type layer '/s{sv}' in {ctx}"
        ))),
    }
}

fn parse_inchi_inner(inchi: &str) -> Result<Molecule, ChemError> {
    let t = inchi.trim();
    let body = if let Some(rest) = t.strip_prefix("InChI=1S/") {
        rest
    } else if let Some(rest) = t.strip_prefix("InChI=1/") {
        rest
    } else {
        return Err(ChemError::new(
            "Invalid InChI prefix; expected 'InChI=1S/' or 'InChI=1/'",
        ));
    };
    if body.is_empty() {
        return Err(ChemError::new("Empty InChI body"));
    }
    if body
        .bytes()
        .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
    {
        return Err(ChemError::new(
            "Unexpected whitespace or control character in InChI",
        ));
    }

    let raw_layers: Vec<&str> = body.split('/').collect();
    let formula_str = raw_layers[0];
    if formula_str.is_empty() {
        return Err(ChemError::new("InChI missing formula layer"));
    }

    // Main section layers
    let mut c_layer: Option<&str> = None;
    let mut h_layer: Option<&str> = None;
    let mut q_layer: Option<&str> = None;
    let mut p_layer: Option<&str> = None;
    let mut b_layer: Option<&str> = None;
    let mut t_layer: Option<&str> = None;
    let mut m_layer: Option<&str> = None;
    let mut s_layer: Option<&str> = None;

    // Isotopic section layers (`/i` and its sublayers `/h`, `/b`, `/t`, `/m`, `/s`)
    let mut i_layer: Option<&str> = None;
    let mut i_h_layer: Option<&str> = None;
    let mut i_b_layer: Option<&str> = None;
    let mut i_t_layer: Option<&str> = None;
    let mut i_m_layer: Option<&str> = None;
    let mut i_s_layer: Option<&str> = None;

    // Fixed-H section layers (`/f` and its sublayers `/h`, `/q`, `/b`, `/t`, `/m`, `/s`, `/i`)
    let mut f_layer: Option<&str> = None;
    let mut f_h_layer: Option<&str> = None;
    let mut f_q_layer: Option<&str> = None;
    let mut f_b_layer: Option<&str> = None;
    let mut f_t_layer: Option<&str> = None;
    let mut f_m_layer: Option<&str> = None;
    let mut f_s_layer: Option<&str> = None;
    let mut f_i_layer: Option<&str> = None;
    let mut f_i_h_layer: Option<&str> = None;
    let mut f_in_iso = false;

    let mut section = InchiSection::Main;

    for &layer in &raw_layers[1..] {
        if layer.is_empty() {
            return Err(ChemError::new("Empty layer segment in InChI"));
        }
        let tag = layer.as_bytes()[0];
        let val = &layer[1..];

        // Section transitions: `/f` enters FixedH; `/i` enters Isotopic (or FixedH-isotopic).
        if tag == b'f' {
            if f_layer.is_some() {
                return Err(ChemError::new("Duplicate InChI layer '/f'"));
            }
            f_layer = Some(val);
            section = InchiSection::FixedH;
            f_in_iso = false;
            continue;
        }
        if tag == b'r' {
            return Err(ChemError::new(format!(
                "Unsupported reconnected InChI layer '/{layer}'"
            )));
        }
        if tag == b'i' {
            match section {
                InchiSection::Main => {
                    if i_layer.is_some() {
                        return Err(ChemError::new("Duplicate InChI layer '/i'"));
                    }
                    i_layer = Some(val);
                    section = InchiSection::Isotopic;
                }
                InchiSection::Isotopic => {
                    return Err(ChemError::new("Duplicate InChI layer '/i'"));
                }
                InchiSection::FixedH => {
                    if f_i_layer.is_some() {
                        return Err(ChemError::new("Duplicate InChI fixed-H layer '/i'"));
                    }
                    f_i_layer = Some(val);
                    f_in_iso = true;
                }
            }
            continue;
        }

        let (slot, ctx_name) = match section {
            InchiSection::Main => match tag {
                b'c' => (&mut c_layer, "main"),
                b'h' => (&mut h_layer, "main"),
                b'q' => (&mut q_layer, "main"),
                b'p' => (&mut p_layer, "main"),
                b'b' => (&mut b_layer, "main"),
                b't' => (&mut t_layer, "main"),
                b'm' => (&mut m_layer, "main"),
                b's' => (&mut s_layer, "main"),
                _ => {
                    return Err(ChemError::new(format!(
                        "Unsupported InChI layer '/{layer}'"
                    )));
                }
            },
            InchiSection::Isotopic => match tag {
                b'h' => (&mut i_h_layer, "isotopic"),
                b'b' => (&mut i_b_layer, "isotopic"),
                b't' => (&mut i_t_layer, "isotopic"),
                b'm' => (&mut i_m_layer, "isotopic"),
                b's' => (&mut i_s_layer, "isotopic"),
                _ => {
                    return Err(ChemError::new(format!(
                        "Unsupported InChI isotopic layer '/{layer}'"
                    )));
                }
            },
            InchiSection::FixedH => match tag {
                b'h' if f_in_iso => (&mut f_i_h_layer, "fixed-H isotopic"),
                b'h' => (&mut f_h_layer, "fixed-H"),
                b'q' => (&mut f_q_layer, "fixed-H"),
                b'b' => (&mut f_b_layer, "fixed-H"),
                b't' => (&mut f_t_layer, "fixed-H"),
                b'm' => (&mut f_m_layer, "fixed-H"),
                b's' => (&mut f_s_layer, "fixed-H"),
                _ => {
                    return Err(ChemError::new(format!(
                        "Unsupported InChI fixed-H layer '/{layer}'"
                    )));
                }
            },
        };
        if slot.is_some() {
            return Err(ChemError::new(format!(
                "Duplicate InChI {ctx_name} layer '/{}'",
                tag as char
            )));
        }
        *slot = Some(val);
    }

    // Validate stereo type layers `/s`.
    if let Some(sv) = s_layer {
        validate_inchi_s_layer(sv, "main layer")?;
    }
    if let Some(sv) = i_s_layer {
        validate_inchi_s_layer(sv, "isotopic layer")?;
    }
    if let Some(sv) = f_s_layer {
        validate_inchi_s_layer(sv, "fixed-H layer")?;
    }

    let comps = parse_inchi_formula(formula_str)?;
    let n_comp = comps.len();

    let c_parts = split_inchi_components(c_layer.unwrap_or(""), n_comp, "/c")?;
    let h_parts = split_inchi_components(h_layer.unwrap_or(""), n_comp, "/h")?;
    let q_parts = split_inchi_components(q_layer.unwrap_or(""), n_comp, "/q")?;
    let b_parts = split_inchi_components(b_layer.unwrap_or(""), n_comp, "/b")?;
    let t_parts = split_inchi_components(t_layer.unwrap_or(""), n_comp, "/t")?;

    let p_shift: i32 = match p_layer {
        None => 0,
        Some(ps) => {
            if ps.is_empty() {
                return Err(ChemError::new("Empty InChI protonation layer '/p'"));
            }
            let p = ps
                .parse::<i32>()
                .map_err(|_| ChemError::new(format!("Invalid InChI protonation layer '/p{ps}'")))?;
            if p.abs() > 15 {
                return Err(ChemError::new(format!(
                    "InChI protonation '/p{ps}' out of supported range -15..=15"
                )));
            }
            p
        }
    };

    // Parse per-component charges from `/q`.
    let mut comp_charges: Vec<i32> = Vec::with_capacity(n_comp);
    for (ci, qs) in q_parts.iter().enumerate() {
        if qs.is_empty() {
            comp_charges.push(0);
        } else {
            if qs.contains(';') {
                return Err(ChemError::new("Unexpected ';' in component charge"));
            }
            let q = qs.parse::<i32>().map_err(|_| {
                ChemError::new(format!(
                    "Invalid InChI charge '{qs}' for component {}",
                    ci + 1
                ))
            })?;
            if q.abs() > 15 {
                return Err(ChemError::new(format!(
                    "InChI charge '{qs}' out of supported range -15..=15"
                )));
            }
            comp_charges.push(q);
        }
    }

    // Parse connectivity and hydrogens for each component.
    let mut parsed_comps: Vec<InchiComponentData> = Vec::with_capacity(n_comp);
    for ci in 0..n_comp {
        let fc = &comps[ci];
        let n_heavy = fc.heavy_z.len();
        let edges = parse_inchi_connections(c_parts[ci], n_heavy, &fc.heavy_z, ci)?;
        let (fixed_h, mobile_groups) = parse_inchi_hydrogens(h_parts[ci], n_heavy, fc.h_count, ci)?;
        let double_stereo = parse_inchi_b_layer(b_parts[ci], n_heavy, ci)?;
        let tet_stereo = parse_inchi_t_layer(t_parts[ci], n_heavy, ci)?;

        // Fail-closed check for metal coordination or unsupported single-atom metals.
        if n_heavy >= 2 {
            for &z in &fc.heavy_z {
                if is_metal(z) && !is_main_group_covalent_metal(z) {
                    return Err(ChemError::new(format!(
                        "Metal coordination involving '{}' is not supported in InChI parser",
                        symbol_from_atomic_number(z)
                    )));
                }
            }
        } else if n_heavy == 1
            && is_metal(fc.heavy_z[0])
            && !is_main_group_covalent_metal(fc.heavy_z[0])
        {
            let z = fc.heavy_z[0];
            let expected_q = match z {
                3 | 11 | 19 | 37 | 55 => Some(1), // alkali metals
                4 | 12 | 20 | 38 | 56 => Some(2), // alkaline-earth metals
                _ => None,
            };
            match expected_q {
                Some(eq) if comp_charges[ci] == eq && fc.h_count == 0 => {}
                _ => {
                    return Err(ChemError::new(format!(
                        "Metal ion '{}' with charge {} is not supported or ambiguous in InChI parser",
                        symbol_from_atomic_number(z),
                        comp_charges[ci]
                    )));
                }
            }
        }

        parsed_comps.push(InchiComponentData {
            heavy_z: fc.heavy_z.clone(),
            formula_h: fc.h_count,
            edges,
            fixed_h,
            mobile_groups,
            charge: comp_charges[ci],
            double_stereo,
            tet_stereo,
            isotopes: InchiCompIsotopes::default(),
            iso_double_stereo: Vec::new(),
            iso_tet_stereo: Vec::new(),
            iso_invert_tet: false,
            has_fixed_h_override: false,
        });
    }

    // Parse `/m` enantiomer inversion flags for main layer.
    let mut m_flags = parse_inchi_m_layer(m_layer, &parsed_comps)?;

    // Parse main-section isotopic layer `/i` (and its `/h`, `/b`, `/t`, `/m` sublayers).
    if let Some(is) = i_layer {
        if is.is_empty() && i_h_layer.is_none() {
            return Err(ChemError::new("Empty InChI isotope layer '/i'"));
        }
        let i_parts = split_inchi_components(is, n_comp, "/i")?;
        let ih_parts = split_inchi_components(i_h_layer.unwrap_or(""), n_comp, "/i/h")?;
        let ib_parts = split_inchi_components(i_b_layer.unwrap_or(""), n_comp, "/i/b")?;
        let it_parts = split_inchi_components(i_t_layer.unwrap_or(""), n_comp, "/i/t")?;
        for ci in 0..n_comp {
            let n_heavy = parsed_comps[ci].heavy_z.len();
            parsed_comps[ci].isotopes = parse_inchi_comp_isotopes(
                i_parts[ci],
                ih_parts[ci],
                &parsed_comps[ci].heavy_z,
                parsed_comps[ci].formula_h,
                ci,
            )?;
            if !ib_parts[ci].is_empty() {
                let max_idx = if n_heavy == 0 {
                    parsed_comps[ci].formula_h
                } else {
                    n_heavy
                };
                parsed_comps[ci].iso_double_stereo =
                    parse_inchi_b_layer(ib_parts[ci], max_idx, ci)?;
            }
            if !it_parts[ci].is_empty() {
                let max_idx = if n_heavy == 0 {
                    parsed_comps[ci].formula_h
                } else {
                    n_heavy
                };
                parsed_comps[ci].iso_tet_stereo = parse_inchi_t_layer(it_parts[ci], max_idx, ci)?;
            }
        }
        if let Some(im) = i_m_layer {
            let iso_m_flags = parse_inchi_m_layer_for_tet(im, &parsed_comps, true)?;
            for (ci, flag) in iso_m_flags.into_iter().enumerate() {
                parsed_comps[ci].iso_invert_tet = flag;
            }
        }
    } else if i_h_layer.is_some()
        || i_b_layer.is_some()
        || i_t_layer.is_some()
        || i_m_layer.is_some()
    {
        return Err(ChemError::new(
            "Isotopic sublayer present without '/i' layer in InChI",
        ));
    }

    // Apply fixed-H section (`/f`) overrides cleanly before solving components.
    let mut skip_p_shift = false;
    if let Some(f_formula) = f_layer {
        apply_inchi_fixed_h_section(
            &mut parsed_comps,
            &mut m_flags,
            &mut skip_p_shift,
            f_formula,
            f_h_layer,
            f_q_layer,
            f_b_layer,
            f_t_layer,
            f_m_layer,
            f_i_layer,
            f_i_h_layer,
        )?;
    }

    // Resolve unambiguous protonation `/p` across components before solving individual molecules.
    let mut comp_p_deltas = vec![0i32; n_comp];
    if p_shift != 0 && !skip_p_shift {
        assign_inchi_protonation(&mut parsed_comps, &mut comp_p_deltas, p_shift)?;
    }

    // Build full Molecule by solving each component cleanly.
    let mut mol = Molecule::new();
    for (ci, comp) in parsed_comps.iter().enumerate() {
        let comp_mol = solve_inchi_component(comp, m_flags[ci], ci)?;
        mol.append_molecule(&comp_mol);
    }

    if mol.atoms.is_empty() {
        return Err(ChemError::new("InChI produced empty molecule"));
    }

    clean_2d(&mut mol);
    Ok(mol)
}

#[derive(Clone, Debug)]
struct InchiFormulaComponent {
    heavy_z: Vec<u8>,
    h_count: usize,
}

#[derive(Clone, Debug)]
struct InchiMobileGroup {
    h_count: u8,
    atoms: Vec<usize>, // 0-based local heavy-atom indices
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InchiParity {
    Plus,
    Minus,
    Unknown,
}

#[derive(Clone, Debug)]
struct InchiComponentData {
    heavy_z: Vec<u8>,
    formula_h: usize,
    edges: Vec<(usize, usize)>, // 0-based (u, v) with u < v
    fixed_h: Vec<u8>,
    mobile_groups: Vec<InchiMobileGroup>,
    charge: i32,
    double_stereo: Vec<(usize, usize, InchiParity)>,
    tet_stereo: Vec<(usize, InchiParity)>,
    isotopes: InchiCompIsotopes,
    iso_double_stereo: Vec<(usize, usize, InchiParity)>,
    iso_tet_stereo: Vec<(usize, InchiParity)>,
    iso_invert_tet: bool,
    has_fixed_h_override: bool,
}

fn parse_inchi_formula(formula: &str) -> Result<Vec<InchiFormulaComponent>, ChemError> {
    let mut out = Vec::new();
    let mut total_atoms = 0usize;

    for seg in formula.split('.') {
        if seg.is_empty() {
            return Err(ChemError::new("Empty component in InChI formula layer"));
        }
        let bytes = seg.as_bytes();
        let mut pos = 0usize;

        // Optional leading stoichiometric multiplier (e.g., `2C2H6O`).
        let mult_start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        let mult: usize = if pos > mult_start {
            let s = &seg[mult_start..pos];
            let m = s
                .parse::<usize>()
                .map_err(|_| ChemError::new(format!("Invalid formula multiplier '{s}'")))?;
            if m == 0 {
                return Err(ChemError::new(
                    "Zero stoichiometric multiplier in InChI formula",
                ));
            }
            m
        } else {
            1
        };

        if pos >= bytes.len() {
            return Err(ChemError::new(format!(
                "InChI formula component '{seg}' missing element symbols"
            )));
        }

        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        while pos < bytes.len() {
            if !bytes[pos].is_ascii_uppercase() {
                return Err(ChemError::new(format!(
                    "Invalid character '{}' in InChI formula '{seg}'",
                    bytes[pos] as char
                )));
            }
            let sym_start = pos;
            pos += 1;
            if pos < bytes.len() && bytes[pos].is_ascii_lowercase() {
                pos += 1;
            }
            let sym = &seg[sym_start..pos];
            let Some(z) = atomic_number_from_symbol(sym) else {
                return Err(ChemError::new(format!(
                    "Unknown element '{sym}' in InChI formula"
                )));
            };
            if z == 0 {
                return Err(ChemError::new(
                    "Dummy atom '*' is not valid in InChI formula",
                ));
            }
            let cnt_start = pos;
            while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                pos += 1;
            }
            let cnt: usize = if pos > cnt_start {
                let cs = &seg[cnt_start..pos];
                let v = cs.parse::<usize>().map_err(|_| {
                    ChemError::new(format!("Invalid element count '{cs}' in InChI"))
                })?;
                if v == 0 {
                    return Err(ChemError::new(format!(
                        "Zero element count for '{sym}' in InChI formula"
                    )));
                }
                v
            } else {
                1
            };
            if counts.contains_key(sym) {
                return Err(ChemError::new(format!(
                    "Duplicate element '{sym}' in InChI formula component '{seg}'"
                )));
            }
            counts.insert(sym.to_string(), cnt);
        }

        let h_count = counts.remove("H").unwrap_or(0);
        // Canonical InChI heavy-atom order: C first, then all other elements alphabetically.
        let mut heavy_z = Vec::new();
        if let Some(c_cnt) = counts.remove("C") {
            heavy_z.extend(std::iter::repeat_n(6u8, c_cnt));
        }
        for (sym, cnt) in counts {
            let z = atomic_number_from_symbol(&sym).ok_or_else(|| {
                ChemError::new(format!("Unknown element '{sym}' in InChI formula"))
            })?;
            heavy_z.extend(std::iter::repeat_n(z, cnt));
        }

        let comp_atoms = heavy_z.len().max(h_count.min(2));
        total_atoms = total_atoms
            .checked_add(
                mult.checked_mul(comp_atoms)
                    .ok_or_else(|| ChemError::new("InChI atom count overflow"))?,
            )
            .ok_or_else(|| ChemError::new("InChI atom count overflow"))?;
        if total_atoms > MAX_SMILES_ATOMS {
            return Err(ChemError::new(format!(
                "InChI exceeds maximum atom count of {MAX_SMILES_ATOMS}"
            )));
        }

        for _ in 0..mult {
            out.push(InchiFormulaComponent {
                heavy_z: heavy_z.clone(),
                h_count,
            });
        }
    }

    if out.is_empty() {
        return Err(ChemError::new("InChI formula contains no components"));
    }
    Ok(out)
}

fn split_inchi_components<'a>(
    s: &'a str,
    n_comp: usize,
    layer_name: &str,
) -> Result<Vec<&'a str>, ChemError> {
    if s.is_empty() {
        return Ok(vec![""; n_comp]);
    }
    let mut out = Vec::with_capacity(n_comp);
    for raw in s.split(';') {
        if let Some(star) = raw.find('*') {
            let prefix = &raw[..star];
            let rest = &raw[star + 1..];
            if !prefix.is_empty() && prefix.bytes().all(|b| b.is_ascii_digit()) {
                let k = prefix.parse::<usize>().map_err(|_| {
                    ChemError::new(format!(
                        "Invalid component multiplier '{prefix}*' in {layer_name}"
                    ))
                })?;
                if k == 0 {
                    return Err(ChemError::new(format!(
                        "Zero component multiplier in {layer_name}"
                    )));
                }
                if out.len().saturating_add(k) > n_comp {
                    return Err(ChemError::new(format!(
                        "Too many components in InChI layer {layer_name} (expected {n_comp})"
                    )));
                }
                for _ in 0..k {
                    out.push(rest);
                }
                continue;
            }
        }
        out.push(raw);
    }
    if out.len() > n_comp {
        return Err(ChemError::new(format!(
            "Too many components in InChI layer {layer_name} (got {}, expected {n_comp})",
            out.len()
        )));
    }
    while out.len() < n_comp {
        out.push("");
    }
    Ok(out)
}

fn parse_inchi_connections(
    s: &str,
    n_heavy: usize,
    _heavy_z: &[u8],
    comp_idx: usize,
) -> Result<Vec<(usize, usize)>, ChemError> {
    if n_heavy <= 1 {
        if !s.is_empty() {
            return Err(ChemError::new(format!(
                "Unexpected connectivity '/c{s}' for {n_heavy}-heavy-atom component {}",
                comp_idx + 1
            )));
        }
        return Ok(Vec::new());
    }
    if s.is_empty() {
        return Err(ChemError::new(format!(
            "Missing connectivity '/c' for {n_heavy}-heavy-atom component {}",
            comp_idx + 1
        )));
    }

    let bytes = s.as_bytes();
    let mut pos = 0usize;
    let mut cur: Option<usize> = None;
    let mut stack: Vec<usize> = Vec::new();
    let mut edges: Vec<(usize, usize)> = Vec::new();
    let mut seen: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut expect_atom = true;

    let mut add_edge = |u: usize, v: usize| -> Result<(), ChemError> {
        if u == v {
            return Err(ChemError::new(format!(
                "Self-loop on atom {} in InChI '/c' layer",
                u + 1
            )));
        }
        let pair = (u.min(v), u.max(v));
        if !seen.insert(pair) {
            return Err(ChemError::new(format!(
                "Duplicate bond ({}-{}) in InChI '/c' layer",
                pair.0 + 1,
                pair.1 + 1
            )));
        }
        edges.push(pair);
        Ok(())
    };

    while pos < bytes.len() {
        match bytes[pos] {
            b'0'..=b'9' => {
                let start = pos;
                while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                    pos += 1;
                }
                let id_str = &s[start..pos];
                let id = id_str
                    .parse::<usize>()
                    .map_err(|_| ChemError::new(format!("Invalid atom index '{id_str}' in /c")))?;
                if id == 0 || id > n_heavy {
                    return Err(ChemError::new(format!(
                        "Atom index {id} out of range 1..={n_heavy} in InChI /c layer"
                    )));
                }
                let u = id - 1;
                if let Some(prev) = cur {
                    add_edge(prev, u)?;
                }
                cur = Some(u);
                expect_atom = false;
            }
            b'-' => {
                if cur.is_none() || expect_atom {
                    return Err(ChemError::new("Unexpected '-' in InChI /c layer"));
                }
                expect_atom = true;
                pos += 1;
            }
            b'(' => {
                let Some(parent) = cur else {
                    return Err(ChemError::new(
                        "Branch '(' without preceding atom in InChI /c",
                    ));
                };
                if expect_atom {
                    return Err(ChemError::new("Unexpected '(' after separator in InChI /c"));
                }
                stack.push(parent);
                expect_atom = true;
                pos += 1;
            }
            b',' => {
                let Some(&parent) = stack.last() else {
                    return Err(ChemError::new(
                        "Unexpected ',' outside branch parentheses in InChI /c",
                    ));
                };
                if expect_atom {
                    return Err(ChemError::new(
                        "Empty branch element before ',' in InChI /c",
                    ));
                }
                cur = Some(parent);
                expect_atom = true;
                pos += 1;
            }
            b')' => {
                let Some(parent) = stack.pop() else {
                    return Err(ChemError::new("Unmatched ')' in InChI /c layer"));
                };
                if expect_atom {
                    return Err(ChemError::new("Dangling separator before ')' in InChI /c"));
                }
                cur = Some(parent);
                expect_atom = false;
                pos += 1;
            }
            ch => {
                return Err(ChemError::new(format!(
                    "Unexpected character '{}' in InChI /c layer",
                    ch as char
                )));
            }
        }
    }

    if expect_atom {
        return Err(ChemError::new("Truncated InChI /c layer"));
    }
    if !stack.is_empty() {
        return Err(ChemError::new("Unclosed '(' in InChI /c layer"));
    }

    // Verify all heavy atoms form a single connected component.
    let mut adj = vec![Vec::new(); n_heavy];
    for &(u, v) in &edges {
        adj[u].push(v);
        adj[v].push(u);
    }
    let mut visited = vec![false; n_heavy];
    let mut q = std::collections::VecDeque::new();
    visited[0] = true;
    q.push_back(0);
    let mut count = 0usize;
    while let Some(u) = q.pop_front() {
        count += 1;
        for &v in &adj[u] {
            if !visited[v] {
                visited[v] = true;
                q.push_back(v);
            }
        }
    }
    if count != n_heavy {
        return Err(ChemError::new(format!(
            "Disconnected atoms in InChI /c layer for component {} ({count}/{n_heavy} reachable)",
            comp_idx + 1
        )));
    }

    Ok(edges)
}

fn parse_atom_or_range(tok: &str, n_heavy: usize, layer: &str) -> Result<Vec<usize>, ChemError> {
    if tok.is_empty() {
        return Err(ChemError::new(format!(
            "Empty atom reference in InChI {layer}"
        )));
    }
    if let Some((a_s, b_s)) = tok.split_once('-') {
        let a = a_s
            .parse::<usize>()
            .map_err(|_| ChemError::new(format!("Invalid range start '{a_s}' in {layer}")))?;
        let b = b_s
            .parse::<usize>()
            .map_err(|_| ChemError::new(format!("Invalid range end '{b_s}' in {layer}")))?;
        if a == 0 || b == 0 || a > b || b > n_heavy {
            return Err(ChemError::new(format!(
                "Invalid atom range '{tok}' (bounds 1..={n_heavy}) in InChI {layer}"
            )));
        }
        Ok((a - 1..b).collect())
    } else {
        let a = tok
            .parse::<usize>()
            .map_err(|_| ChemError::new(format!("Invalid atom index '{tok}' in {layer}")))?;
        if a == 0 || a > n_heavy {
            return Err(ChemError::new(format!(
                "Atom index {a} out of range 1..={n_heavy} in InChI {layer}"
            )));
        }
        Ok(vec![a - 1])
    }
}

fn parse_inchi_hydrogens(
    s: &str,
    n_heavy: usize,
    formula_h: usize,
    comp_idx: usize,
) -> Result<(Vec<u8>, Vec<InchiMobileGroup>), ChemError> {
    if n_heavy == 0 {
        // Pure hydrogen component (H2 or H+/H-).
        if formula_h == 2 && (s.is_empty() || s == "1H") {
            return Ok((Vec::new(), Vec::new()));
        }
        if formula_h == 1 && (s.is_empty() || s == "1H") {
            return Ok((Vec::new(), Vec::new()));
        }
        return Err(ChemError::new(format!(
            "Unsupported pure-hydrogen component (H{formula_h}, '/h{s}') in InChI"
        )));
    }

    if s.is_empty() {
        if formula_h != 0 {
            return Err(ChemError::new(format!(
                "Missing '/h' layer for component {} with {formula_h} hydrogens",
                comp_idx + 1
            )));
        }
        return Ok((vec![0; n_heavy], Vec::new()));
    }

    // Split top-level comma-separated tokens, keeping parenthesized mobile-H groups intact.
    // IUPAC InChI omits the comma between consecutive mobile-H groups, e.g. `(H,7,8)(H,9,10)`.
    let mut tokens: Vec<&str> = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'(' => {
                if depth == 0 && i > start {
                    tokens.push(&s[start..i]);
                    start = i;
                }
                depth += 1;
            }
            b')' => {
                if depth == 0 {
                    return Err(ChemError::new("Unmatched ')' in InChI /h layer"));
                }
                depth -= 1;
                if depth == 0 {
                    tokens.push(&s[start..=i]);
                    start = i + 1;
                    if bytes.get(i + 1) == Some(&b',') {
                        i += 1;
                        start = i + 1;
                    }
                }
            }
            b',' if depth == 0 => {
                tokens.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    if depth != 0 {
        return Err(ChemError::new("Unclosed '(' in InChI /h layer"));
    }
    if start < s.len() {
        tokens.push(&s[start..]);
    } else if s.ends_with(',') {
        return Err(ChemError::new("Trailing ',' in InChI /h layer"));
    }

    let mut fixed_h: Vec<Option<u8>> = vec![None; n_heavy];
    let mut mobile_groups: Vec<InchiMobileGroup> = Vec::new();
    let mut pending_atoms: Vec<usize> = Vec::new();

    for tok in tokens {
        if tok.is_empty() {
            return Err(ChemError::new("Empty token in InChI /h layer"));
        }
        if tok.starts_with('(') {
            if !pending_atoms.is_empty() {
                return Err(ChemError::new(
                    "Fixed-H atom list missing trailing 'H' before mobile-H group in InChI /h",
                ));
            }
            if !tok.ends_with(')') {
                return Err(ChemError::new("Malformed mobile-H group in InChI /h layer"));
            }
            let inner = &tok[1..tok.len() - 1];
            let parts: Vec<&str> = inner.split(',').collect();
            if parts.len() < 2 {
                return Err(ChemError::new(format!(
                    "Malformed mobile-H group '{tok}' in InChI /h layer"
                )));
            }
            let h_tok = parts[0];
            let Some(h_rest) = h_tok.strip_prefix('H') else {
                return Err(ChemError::new(format!(
                    "Unsupported mobile-H specifier '{h_tok}' in InChI /h group '{tok}'"
                )));
            };
            if h_rest.contains('+') || h_rest.contains('-') {
                return Err(ChemError::new(format!(
                    "Charged mobile-H group '{tok}' is not supported in fail-closed InChI parser"
                )));
            }
            let h_count: u8 = if h_rest.is_empty() {
                1
            } else {
                h_rest.parse::<u8>().map_err(|_| {
                    ChemError::new(format!("Invalid mobile-H count '{h_rest}' in '{tok}'"))
                })?
            };
            if h_count == 0 {
                return Err(ChemError::new(format!(
                    "Zero hydrogen count in mobile-H group '{tok}'"
                )));
            }
            let mut atoms = Vec::new();
            let mut seen_grp = BTreeSet::new();
            for &p in &parts[1..] {
                for idx in parse_atom_or_range(p, n_heavy, "/h")? {
                    if !seen_grp.insert(idx) {
                        return Err(ChemError::new(format!(
                            "Duplicate atom {} in mobile-H group '{tok}'",
                            idx + 1
                        )));
                    }
                    atoms.push(idx);
                }
            }
            mobile_groups.push(InchiMobileGroup { h_count, atoms });
        } else if let Some((atom_part, h_part)) = tok.split_once('H') {
            if atom_part.is_empty() {
                return Err(ChemError::new(format!(
                    "Missing atom index before 'H' in InChI /h token '{tok}'"
                )));
            }
            pending_atoms.extend(parse_atom_or_range(atom_part, n_heavy, "/h")?);
            let h_count: u8 = if h_part.is_empty() {
                1
            } else {
                h_part.parse::<u8>().map_err(|_| {
                    ChemError::new(format!("Invalid fixed-H count '{h_part}' in '{tok}'"))
                })?
            };
            for idx in pending_atoms.drain(..) {
                if let Some(prev) = fixed_h[idx] {
                    if prev != h_count {
                        return Err(ChemError::new(format!(
                            "Conflicting fixed-H counts for atom {} in InChI /h layer",
                            idx + 1
                        )));
                    }
                }
                fixed_h[idx] = Some(h_count);
            }
        } else {
            pending_atoms.extend(parse_atom_or_range(tok, n_heavy, "/h")?);
        }
    }

    if !pending_atoms.is_empty() {
        return Err(ChemError::new(
            "Fixed-H atom list missing trailing 'H' in InChI /h layer",
        ));
    }

    let fixed_vec: Vec<u8> = fixed_h.into_iter().map(|x| x.unwrap_or(0)).collect();
    let total_fixed: usize = fixed_vec.iter().map(|&h| h as usize).sum();
    let total_mobile: usize = mobile_groups.iter().map(|g| g.h_count as usize).sum();
    if total_fixed + total_mobile != formula_h {
        return Err(ChemError::new(format!(
            "Hydrogen count mismatch in component {}: formula has {formula_h}, /h specifies {} fixed + {} mobile",
            comp_idx + 1,
            total_fixed,
            total_mobile
        )));
    }

    Ok((fixed_vec, mobile_groups))
}

fn parse_inchi_b_layer(
    s: &str,
    n_heavy: usize,
    _comp_idx: usize,
) -> Result<Vec<(usize, usize, InchiParity)>, ChemError> {
    if s.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for tok in s.split(',') {
        if tok.is_empty() {
            return Err(ChemError::new("Empty token in InChI /b layer"));
        }
        let last = tok.as_bytes()[tok.len() - 1];
        let parity = match last {
            b'+' => InchiParity::Plus,
            b'-' => InchiParity::Minus,
            b'?' | b'u' => InchiParity::Unknown,
            _ => {
                return Err(ChemError::new(format!(
                    "Invalid parity in InChI /b token '{tok}'"
                )));
            }
        };
        let pair_s = &tok[..tok.len() - 1];
        let Some((a_s, b_s)) = pair_s.split_once('-') else {
            return Err(ChemError::new(format!(
                "Invalid atom pair in InChI /b token '{tok}'"
            )));
        };
        let a = a_s
            .parse::<usize>()
            .map_err(|_| ChemError::new(format!("Invalid atom '{a_s}' in InChI /b")))?;
        let b = b_s
            .parse::<usize>()
            .map_err(|_| ChemError::new(format!("Invalid atom '{b_s}' in InChI /b")))?;
        if a == 0 || b == 0 || a > n_heavy || b > n_heavy || a == b {
            return Err(ChemError::new(format!(
                "Out-of-range bond pair in InChI /b token '{tok}'"
            )));
        }
        out.push((a - 1, b - 1, parity));
    }
    Ok(out)
}

fn parse_inchi_t_layer(
    s: &str,
    n_heavy: usize,
    _comp_idx: usize,
) -> Result<Vec<(usize, InchiParity)>, ChemError> {
    if s.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for tok in s.split(',') {
        if tok.is_empty() {
            return Err(ChemError::new("Empty token in InChI /t layer"));
        }
        let last = tok.as_bytes()[tok.len() - 1];
        let parity = match last {
            b'+' => InchiParity::Plus,
            b'-' => InchiParity::Minus,
            b'?' | b'u' => InchiParity::Unknown,
            _ => {
                return Err(ChemError::new(format!(
                    "Invalid parity in InChI /t token '{tok}'"
                )));
            }
        };
        let id_s = &tok[..tok.len() - 1];
        let id = id_s
            .parse::<usize>()
            .map_err(|_| ChemError::new(format!("Invalid atom index '{id_s}' in InChI /t")))?;
        if id == 0 || id > n_heavy {
            return Err(ChemError::new(format!(
                "Atom index {id} out of range 1..={n_heavy} in InChI /t"
            )));
        }
        out.push((id - 1, parity));
    }
    Ok(out)
}

fn parse_inchi_m_layer(
    m_layer: Option<&str>,
    comps: &[InchiComponentData],
) -> Result<Vec<bool>, ChemError> {
    let Some(ms) = m_layer else {
        return Ok(vec![false; comps.len()]);
    };
    parse_inchi_m_layer_for_tet(ms, comps, false)
}

fn parse_inchi_m_layer_for_tet(
    ms: &str,
    comps: &[InchiComponentData],
    use_iso: bool,
) -> Result<Vec<bool>, ChemError> {
    let mut invert = vec![false; comps.len()];
    if ms.is_empty() {
        return Err(ChemError::new("Empty InChI /m layer"));
    }
    let chars: Vec<char> = ms.chars().collect();
    for &c in &chars {
        if c != '0' && c != '1' && c != '.' {
            return Err(ChemError::new(format!(
                "Invalid character '{c}' in InChI /m layer"
            )));
        }
    }

    // Collect components that have definite (+ or -) tetrahedral centers.
    let chiral_comps: Vec<usize> = comps
        .iter()
        .enumerate()
        .filter(|(_, c)| {
            let tet = if use_iso {
                &c.iso_tet_stereo
            } else {
                &c.tet_stereo
            };
            tet.iter()
                .any(|&(_, p)| matches!(p, InchiParity::Plus | InchiParity::Minus))
        })
        .map(|(i, _)| i)
        .collect();

    if chars.len() == chiral_comps.len() {
        for (&ci, &flag) in chiral_comps.iter().zip(chars.iter()) {
            invert[ci] = flag == '1';
        }
        Ok(invert)
    } else if chars.len() == comps.len() {
        for (ci, &flag) in chars.iter().enumerate() {
            invert[ci] = flag == '1';
        }
        Ok(invert)
    } else {
        Err(ChemError::new(format!(
            "InChI /m layer length ({}) does not match chiral component count ({})",
            chars.len(),
            chiral_comps.len()
        )))
    }
}

/// Parse one component's `/i` isotope specification and optional isotopic `/h` exchangeable H.
fn parse_inchi_comp_isotopes(
    s: &str,
    exch_h_s: &str,
    heavy_z: &[u8],
    formula_h: usize,
    comp_idx: usize,
) -> Result<InchiCompIsotopes, ChemError> {
    let mut iso = InchiCompIsotopes::default();
    let n_heavy = heavy_z.len();
    let max_idx = if n_heavy == 0 { formula_h } else { n_heavy };

    if !s.is_empty() {
        for tok in s.split(',') {
            if tok.is_empty() {
                return Err(ChemError::new(format!(
                    "Empty token in InChI /i layer for component {}",
                    comp_idx + 1
                )));
            }
            // Handle rare inline exchangeable H token `hD`, `hD2`, `hT` inside `/i`.
            if let Some(rest) = tok.strip_prefix('h') {
                parse_exch_h_iso_str(rest, &mut iso, comp_idx)?;
                continue;
            }
            let bytes = tok.as_bytes();
            let mut pos = 0usize;
            while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                pos += 1;
            }
            if pos == 0 {
                return Err(ChemError::new(format!(
                    "Missing atom index in InChI /i token '{tok}'"
                )));
            }
            let id_str = &tok[..pos];
            let id = id_str
                .parse::<usize>()
                .map_err(|_| ChemError::new(format!("Invalid atom index '{id_str}' in /i")))?;
            if id == 0 || id > max_idx {
                return Err(ChemError::new(format!(
                    "Atom index {id} out of range 1..={max_idx} in InChI /i layer"
                )));
            }
            let ai = id - 1;
            let mut saw_spec = false;

            // Optional relative signed mass shift `+k` / `-k`.
            if pos < bytes.len() && (bytes[pos] == b'+' || bytes[pos] == b'-') {
                let sign: i32 = if bytes[pos] == b'+' { 1 } else { -1 };
                pos += 1;
                let sh_start = pos;
                while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                    pos += 1;
                }
                if pos == sh_start {
                    return Err(ChemError::new(format!(
                        "Missing mass shift value in InChI /i token '{tok}'"
                    )));
                }
                let mag: i32 = tok[sh_start..pos].parse::<i32>().map_err(|_| {
                    ChemError::new(format!("Invalid mass shift in InChI /i token '{tok}'"))
                })?;
                if mag > 50 {
                    return Err(ChemError::new(format!(
                        "Isotope mass shift '{tok}' out of valid range in InChI /i layer"
                    )));
                }
                let z = if n_heavy == 0 { 1 } else { heavy_z[ai] };
                let base = inchi_standard_mass(z) as i32;
                let mass = base + sign * mag;
                let min_mass = z as i32;
                let max_mass = if z == 1 { 3 } else { (z as i32) * 3 + 20 }.min(300);
                if mass < min_mass || mass > max_mass {
                    return Err(ChemError::new(format!(
                        "Isotope mass {mass} out of range ({min_mass}..={max_mass}) for '{}' in InChI /i",
                        symbol_from_atomic_number(z)
                    )));
                }
                if iso.heavy_iso.insert(ai, mass as u16).is_some() {
                    return Err(ChemError::new(format!(
                        "Duplicate isotope shift for atom {id} in InChI /i layer"
                    )));
                }
                saw_spec = true;
            }

            // Optional attached hydrogen isotope specifiers: `D`, `D2`, `D3`, `T`, `T2`, `H`, `H2`, ...
            while pos < bytes.len() {
                let h_tag = bytes[pos];
                if !matches!(h_tag, b'D' | b'T' | b'H') {
                    return Err(ChemError::new(format!(
                        "Unexpected character '{}' in InChI /i token '{tok}'",
                        h_tag as char
                    )));
                }
                pos += 1;
                let cnt_start = pos;
                while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                    pos += 1;
                }
                let cnt: u8 = if pos > cnt_start {
                    let c = tok[cnt_start..pos].parse::<u8>().map_err(|_| {
                        ChemError::new(format!("Invalid isotope H count in '{tok}'"))
                    })?;
                    if c == 0 {
                        return Err(ChemError::new(format!(
                            "Zero isotope H count in InChI /i token '{tok}'"
                        )));
                    }
                    c
                } else {
                    1
                };
                match h_tag {
                    b'D' => {
                        let slot = iso.d_counts.entry(ai).or_insert(0);
                        *slot = slot.checked_add(cnt).ok_or_else(|| {
                            ChemError::new("Deuterium count overflow in InChI /i layer")
                        })?;
                    }
                    b'T' => {
                        let slot = iso.t_counts.entry(ai).or_insert(0);
                        *slot = slot.checked_add(cnt).ok_or_else(|| {
                            ChemError::new("Tritium count overflow in InChI /i layer")
                        })?;
                    }
                    b'H' => {
                        let slot = iso.h_counts.entry(ai).or_insert(0);
                        *slot = slot.checked_add(cnt).ok_or_else(|| {
                            ChemError::new("Protium count overflow in InChI /i layer")
                        })?;
                    }
                    _ => unreachable!(),
                }
                saw_spec = true;
            }

            if !saw_spec {
                return Err(ChemError::new(format!(
                    "Missing isotope specifier in InChI /i token '{tok}'"
                )));
            }
        }
    }

    if !exch_h_s.is_empty() {
        parse_exch_h_iso_str(exch_h_s, &mut iso, comp_idx)?;
    }

    Ok(iso)
}

fn parse_exch_h_iso_str(
    s: &str,
    iso: &mut InchiCompIsotopes,
    comp_idx: usize,
) -> Result<(), ChemError> {
    if s.is_empty() {
        return Err(ChemError::new(format!(
            "Empty isotopic exchangeable-H sublayer in component {}",
            comp_idx + 1
        )));
    }
    let bytes = s.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() {
        let tag = bytes[pos];
        if !matches!(tag, b'D' | b'T' | b'H') {
            return Err(ChemError::new(format!(
                "Invalid character '{}' in isotopic exchangeable-H layer '{s}'",
                tag as char
            )));
        }
        pos += 1;
        let cnt_start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        let cnt: u8 = if pos > cnt_start {
            let c = s[cnt_start..pos].parse::<u8>().map_err(|_| {
                ChemError::new(format!("Invalid exchangeable isotope H count in '{s}'"))
            })?;
            if c == 0 {
                return Err(ChemError::new(format!(
                    "Zero exchangeable isotope H count in '{s}'"
                )));
            }
            c
        } else {
            1
        };
        match tag {
            b'D' => {
                iso.exch_d = iso.exch_d.checked_add(cnt).ok_or_else(|| {
                    ChemError::new("Exchangeable deuterium count overflow in InChI")
                })?;
            }
            b'T' => {
                iso.exch_t = iso.exch_t.checked_add(cnt).ok_or_else(|| {
                    ChemError::new("Exchangeable tritium count overflow in InChI")
                })?;
            }
            b'H' => {}
            _ => unreachable!(),
        }
    }
    Ok(())
}

/// Apply fixed-H section (`/f`) formula, hydrogen, charge, stereo, and isotope overrides.
#[allow(clippy::too_many_arguments)]
fn apply_inchi_fixed_h_section(
    parsed_comps: &mut [InchiComponentData],
    m_flags: &mut [bool],
    skip_p_shift: &mut bool,
    f_formula: &str,
    f_h_layer: Option<&str>,
    f_q_layer: Option<&str>,
    f_b_layer: Option<&str>,
    f_t_layer: Option<&str>,
    f_m_layer: Option<&str>,
    f_i_layer: Option<&str>,
    f_i_h_layer: Option<&str>,
) -> Result<(), ChemError> {
    let n_comp = parsed_comps.len();

    // Optional formula override in `/f<formula>`.
    let mut f_formula_h: Vec<Option<usize>> = vec![None; n_comp];
    if !f_formula.is_empty() {
        let f_comps = parse_inchi_formula(f_formula)?;
        if f_comps.len() != n_comp {
            return Err(ChemError::new(format!(
                "Fixed-H '/f' formula component count ({}) does not match main formula ({n_comp})",
                f_comps.len()
            )));
        }
        for (ci, fc) in f_comps.iter().enumerate() {
            if fc.heavy_z != parsed_comps[ci].heavy_z {
                return Err(ChemError::new(format!(
                    "Fixed-H '/f' heavy atoms do not match main formula in component {}",
                    ci + 1
                )));
            }
            f_formula_h[ci] = Some(fc.h_count);
        }
        // Formula override supersedes main-layer protonation shift `/p`.
        *skip_p_shift = true;
    }

    // Optional fixed-H `/q` override.
    if let Some(fq) = f_q_layer {
        if fq.is_empty() {
            return Err(ChemError::new("Empty fixed-H charge layer '/q'"));
        }
        let fq_parts = split_inchi_components(fq, n_comp, "/f/q")?;
        for (ci, qs) in fq_parts.iter().enumerate() {
            if qs.is_empty() {
                continue;
            }
            let q = qs.parse::<i32>().map_err(|_| {
                ChemError::new(format!(
                    "Invalid fixed-H charge '{qs}' for component {}",
                    ci + 1
                ))
            })?;
            if q.abs() > 15 {
                return Err(ChemError::new(format!(
                    "Fixed-H charge '{qs}' out of supported range -15..=15"
                )));
            }
            parsed_comps[ci].charge = q;
            parsed_comps[ci].has_fixed_h_override = true;
        }
        *skip_p_shift = true;
    }

    // Optional fixed-H `/h` override.
    if let Some(fh) = f_h_layer {
        if fh.is_empty() {
            return Err(ChemError::new("Empty fixed-H hydrogen layer '/h'"));
        }
        let fh_parts = split_inchi_components(fh, n_comp, "/f/h")?;
        for (ci, hs) in fh_parts.iter().enumerate() {
            if hs.is_empty() {
                // If formula override changed H count to match main fixed_h, drop mobile groups.
                if let Some(target_h) = f_formula_h[ci] {
                    let main_fixed_sum: usize =
                        parsed_comps[ci].fixed_h.iter().map(|&x| x as usize).sum();
                    if main_fixed_sum == target_h {
                        parsed_comps[ci].mobile_groups.clear();
                        parsed_comps[ci].formula_h = target_h;
                        parsed_comps[ci].has_fixed_h_override = true;
                    } else if parsed_comps[ci].heavy_z.len() == 1
                        && target_h == 0
                        && parsed_comps[ci].fixed_h[0] > 0
                        && parsed_comps[ci].charge < 0
                    {
                        // Deprotonated single-heavy-atom acid (e.g., ClH -> Cl /q-1).
                        parsed_comps[ci].fixed_h[0] = 0;
                        parsed_comps[ci].mobile_groups.clear();
                        parsed_comps[ci].formula_h = 0;
                        parsed_comps[ci].has_fixed_h_override = true;
                    } else if parsed_comps[ci].formula_h != target_h {
                        return Err(ChemError::new(format!(
                            "Fixed-H formula H count ({target_h}) mismatch in component {}",
                            ci + 1
                        )));
                    }
                }
                continue;
            }
            let n_heavy = parsed_comps[ci].heavy_z.len();
            if n_heavy == 0 {
                return Err(ChemError::new(format!(
                    "Unexpected fixed-H '/h{hs}' for pure-hydrogen component {}",
                    ci + 1
                )));
            }
            let (fh_vec, fh_mobile) = parse_inchi_fixed_h_tokens(hs, n_heavy, ci)?;
            if !fh_mobile.is_empty() {
                return Err(ChemError::new(format!(
                    "Mobile-H group not allowed inside fixed-H '/f/h{hs}' for component {}",
                    ci + 1
                )));
            }
            let fh_sum: usize = fh_vec.iter().map(|&x| x as usize).sum();
            let main_fixed_sum: usize = parsed_comps[ci].fixed_h.iter().map(|&x| x as usize).sum();
            let main_mobile_sum: usize = parsed_comps[ci]
                .mobile_groups
                .iter()
                .map(|g| g.h_count as usize)
                .sum();

            if let Some(target_h) = f_formula_h[ci] {
                if main_fixed_sum + fh_sum == target_h {
                    for (dst, &add) in parsed_comps[ci].fixed_h.iter_mut().zip(fh_vec.iter()) {
                        *dst = dst.checked_add(add).ok_or_else(|| {
                            ChemError::new("Hydrogen count overflow in fixed-H '/f/h'")
                        })?;
                    }
                    parsed_comps[ci].mobile_groups.clear();
                    parsed_comps[ci].formula_h = target_h;
                    parsed_comps[ci].has_fixed_h_override = true;
                } else if fh_sum == target_h {
                    parsed_comps[ci].fixed_h = fh_vec;
                    parsed_comps[ci].mobile_groups.clear();
                    parsed_comps[ci].formula_h = target_h;
                    parsed_comps[ci].has_fixed_h_override = true;
                } else {
                    return Err(ChemError::new(format!(
                        "Fixed-H '/f/h{hs}' count ({fh_sum}) does not reconcile with formula H count ({target_h}) in component {}",
                        ci + 1
                    )));
                }
            } else if fh_sum == main_mobile_sum {
                // Standard IUPAC fixed-H rule: `/f/h` fixes the main-layer mobile H onto specific atoms.
                for (dst, &add) in parsed_comps[ci].fixed_h.iter_mut().zip(fh_vec.iter()) {
                    *dst = dst.checked_add(add).ok_or_else(|| {
                        ChemError::new("Hydrogen count overflow in fixed-H '/f/h'")
                    })?;
                }
                parsed_comps[ci].mobile_groups.clear();
                parsed_comps[ci].has_fixed_h_override = true;
            } else if fh_sum == main_fixed_sum + main_mobile_sum {
                // Full per-atom fixed-H specification.
                parsed_comps[ci].fixed_h = fh_vec;
                parsed_comps[ci].mobile_groups.clear();
                parsed_comps[ci].has_fixed_h_override = true;
            } else {
                return Err(ChemError::new(format!(
                    "Fixed-H '/f/h{hs}' count ({fh_sum}) does not match mobile H ({main_mobile_sum}) or total H ({}) in component {}",
                    main_fixed_sum + main_mobile_sum,
                    ci + 1
                )));
            }
        }
    } else if f_formula_h.iter().any(|x| x.is_some()) {
        // Formula override without `/f/h` (e.g. acetate `/fC2H3O2/q-1`).
        for (ci, target_opt) in f_formula_h.iter().enumerate() {
            if let Some(target_h) = *target_opt {
                let main_fixed_sum: usize =
                    parsed_comps[ci].fixed_h.iter().map(|&x| x as usize).sum();
                if main_fixed_sum == target_h {
                    parsed_comps[ci].mobile_groups.clear();
                    parsed_comps[ci].formula_h = target_h;
                    parsed_comps[ci].has_fixed_h_override = true;
                } else if parsed_comps[ci].formula_h != target_h {
                    return Err(ChemError::new(format!(
                        "Fixed-H formula H count ({target_h}) requires '/f/h' in component {}",
                        ci + 1
                    )));
                }
            }
        }
    }

    // Optional fixed-H stereo overrides.
    if let Some(fb) = f_b_layer {
        let fb_parts = split_inchi_components(fb, n_comp, "/f/b")?;
        for (ci, bs) in fb_parts.iter().enumerate() {
            if !bs.is_empty() {
                parsed_comps[ci].double_stereo =
                    parse_inchi_b_layer(bs, parsed_comps[ci].heavy_z.len(), ci)?;
            }
        }
    }
    if let Some(ft) = f_t_layer {
        let ft_parts = split_inchi_components(ft, n_comp, "/f/t")?;
        for (ci, ts) in ft_parts.iter().enumerate() {
            if !ts.is_empty() {
                parsed_comps[ci].tet_stereo =
                    parse_inchi_t_layer(ts, parsed_comps[ci].heavy_z.len(), ci)?;
            }
        }
    }
    if let Some(fm) = f_m_layer {
        let fm_flags = parse_inchi_m_layer_for_tet(fm, parsed_comps, false)?;
        m_flags.copy_from_slice(&fm_flags);
    }

    // Optional fixed-H isotopic layer override.
    if let Some(fi) = f_i_layer {
        let fi_parts = split_inchi_components(fi, n_comp, "/f/i")?;
        let fih_parts = split_inchi_components(f_i_h_layer.unwrap_or(""), n_comp, "/f/i/h")?;
        for ci in 0..n_comp {
            if !fi_parts[ci].is_empty() || !fih_parts[ci].is_empty() {
                let parsed_iso = parse_inchi_comp_isotopes(
                    fi_parts[ci],
                    fih_parts[ci],
                    &parsed_comps[ci].heavy_z,
                    parsed_comps[ci].formula_h,
                    ci,
                )?;
                if parsed_comps[ci].isotopes.is_empty() {
                    parsed_comps[ci].isotopes = parsed_iso;
                }
            }
        }
    }

    Ok(())
}

/// Parse fixed-H `/f/h` tokens without enforcing total-formula match (caller reconciles delta vs total).
fn parse_inchi_fixed_h_tokens(
    s: &str,
    n_heavy: usize,
    comp_idx: usize,
) -> Result<(Vec<u8>, Vec<InchiMobileGroup>), ChemError> {
    let mut fixed_h: Vec<Option<u8>> = vec![None; n_heavy];
    let mut pending_atoms: Vec<usize> = Vec::new();
    if s.ends_with(',') {
        return Err(ChemError::new(format!(
            "Trailing ',' in fixed-H '/f/h{s}' for component {}",
            comp_idx + 1
        )));
    }
    for tok in s.split(',') {
        if tok.is_empty() {
            return Err(ChemError::new("Empty token in InChI /f/h layer"));
        }
        if tok.contains('(') || tok.contains(')') {
            return Err(ChemError::new(format!(
                "Mobile-H group '{tok}' is not valid in fixed-H '/f/h' layer"
            )));
        }
        if let Some((atom_part, h_part)) = tok.split_once('H') {
            if atom_part.is_empty() {
                return Err(ChemError::new(format!(
                    "Missing atom index before 'H' in InChI /f/h token '{tok}'"
                )));
            }
            pending_atoms.extend(parse_atom_or_range(atom_part, n_heavy, "/f/h")?);
            let h_count: u8 = if h_part.is_empty() {
                1
            } else {
                h_part.parse::<u8>().map_err(|_| {
                    ChemError::new(format!("Invalid fixed-H count '{h_part}' in '{tok}'"))
                })?
            };
            for idx in pending_atoms.drain(..) {
                if let Some(prev) = fixed_h[idx] {
                    if prev != h_count {
                        return Err(ChemError::new(format!(
                            "Conflicting fixed-H counts for atom {} in InChI /f/h layer",
                            idx + 1
                        )));
                    }
                }
                fixed_h[idx] = Some(h_count);
            }
        } else {
            pending_atoms.extend(parse_atom_or_range(tok, n_heavy, "/f/h")?);
        }
    }
    if !pending_atoms.is_empty() {
        return Err(ChemError::new(
            "Fixed-H atom list missing trailing 'H' in InChI /f/h layer",
        ));
    }
    Ok((
        fixed_h.into_iter().map(|x| x.unwrap_or(0)).collect(),
        Vec::new(),
    ))
}

/// Check if an atom is a terminal (`deg == 1`) heavy atom attached to `parent` with no fixed H.
fn is_symmetric_terminal_mobile_group(comp: &InchiComponentData, grp: &InchiMobileGroup) -> bool {
    if grp.atoms.len() < 2 {
        return false;
    }
    let mut deg = vec![0usize; comp.heavy_z.len()];
    let mut nbr = vec![usize::MAX; comp.heavy_z.len()];
    for &(u, v) in &comp.edges {
        deg[u] += 1;
        deg[v] += 1;
        nbr[u] = v;
        nbr[v] = u;
    }
    let first = grp.atoms[0];
    if deg[first] != 1 {
        return false;
    }
    let parent = nbr[first];
    let z0 = comp.heavy_z[first];
    let fh0 = comp.fixed_h[first];
    grp.atoms.iter().all(|&a| {
        deg[a] == 1 && nbr[a] == parent && comp.heavy_z[a] == z0 && comp.fixed_h[a] == fh0
    })
}

/// Check whether a mobile-H group of `O` atoms is a deprotonatable oxoacid (carboxylic, sulfonic,
/// phosphonic/phosphoric, etc.).
fn is_deprotonatable_oxo_mobile_group(comp: &InchiComponentData, grp: &InchiMobileGroup) -> bool {
    grp.h_count >= 1
        && is_symmetric_terminal_mobile_group(comp, grp)
        && comp.heavy_z[grp.atoms[0]] == 8
}

/// Assign unambiguous `/p` protonation changes across components.
fn assign_inchi_protonation(
    comps: &mut [InchiComponentData],
    _comp_p_deltas: &mut [i32],
    p_shift: i32,
) -> Result<(), ChemError> {
    if p_shift < 0 {
        let mut remaining = (-p_shift) as usize;
        // Pass 1: deprotonate symmetric oxoacid mobile-H groups (e.g., carboxylic/sulfonic acids)
        // or single-atom mineral acids (HCl, HBr, HF, HI) when the total count matches unambiguously.
        let mut oxo_sites: Vec<(usize, usize, usize)> = Vec::new(); // (comp_idx, grp_idx, h_avail)
        let mut acid_halides: Vec<usize> = Vec::new();
        for (ci, c) in comps.iter().enumerate() {
            if c.heavy_z.len() == 1
                && matches!(c.heavy_z[0], 9 | 17 | 35 | 53)
                && c.fixed_h[0] == 1
                && c.charge == 0
            {
                acid_halides.push(ci);
            }
            for (gi, g) in c.mobile_groups.iter().enumerate() {
                if is_deprotonatable_oxo_mobile_group(c, g) {
                    oxo_sites.push((ci, gi, g.h_count as usize));
                }
            }
        }
        let total_oxo_h: usize = oxo_sites.iter().map(|&(_, _, h)| h).sum();
        if total_oxo_h + acid_halides.len() == remaining {
            for (ci, gi, h) in oxo_sites {
                comps[ci].mobile_groups[gi].h_count = 0;
                comps[ci].charge -= h as i32;
                remaining -= h;
            }
            for ci in acid_halides {
                comps[ci].fixed_h[0] = 0;
                comps[ci].charge -= 1;
                remaining -= 1;
            }
            // Drop emptied mobile groups.
            for c in comps.iter_mut() {
                c.mobile_groups.retain(|g| g.h_count > 0);
            }
        } else if acid_halides.is_empty() && oxo_sites.len() == 1 && total_oxo_h >= remaining {
            let (ci, gi, _) = oxo_sites[0];
            comps[ci].mobile_groups[gi].h_count -= remaining as u8;
            comps[ci].charge -= remaining as i32;
            remaining = 0;
            for c in comps.iter_mut() {
                c.mobile_groups.retain(|g| g.h_count > 0);
            }
        } else if oxo_sites.is_empty() && acid_halides.len() == remaining {
            for ci in acid_halides {
                comps[ci].fixed_h[0] = 0;
                comps[ci].charge -= 1;
                remaining -= 1;
            }
        } else if remaining == 1 && oxo_sites.is_empty() && acid_halides.is_empty() {
            // Check if there is a single unambiguous neutral OH/SH/NH/PH acid site across all components.
            let mut single_sites: Vec<(usize, usize)> = Vec::new();
            for (ci, c) in comps.iter().enumerate() {
                if c.charge != 0 || !c.mobile_groups.is_empty() {
                    continue;
                }
                for (ai, (&z, &h)) in c.heavy_z.iter().zip(c.fixed_h.iter()).enumerate() {
                    if matches!(z, 8 | 16) && h >= 1 {
                        single_sites.push((ci, ai));
                    }
                }
            }
            if single_sites.len() == 1 {
                let (ci, ai) = single_sites[0];
                comps[ci].fixed_h[ai] -= 1;
                comps[ci].charge -= 1;
                remaining = 0;
            }
        }
        if remaining != 0 {
            return Err(ChemError::new(format!(
                "Ambiguous or unsupported deprotonation '/p{p_shift}' in InChI"
            )));
        }
        Ok(())
    } else {
        let mut remaining = p_shift as usize;
        // Pass 1: symmetric guanidine-like mobile-H groups `(H5, N, N, N)` with p=+1 -> each N gets 2H, +1 charge!
        if comps.len() == 1 && comps[0].mobile_groups.len() == 1 && comps[0].charge == 0 {
            let grp = comps[0].mobile_groups[0].clone();
            if is_symmetric_terminal_mobile_group(&comps[0], &grp)
                && comps[0].heavy_z[grp.atoms[0]] == 7
                && grp.atoms.len() == 3
                && grp.h_count == 5
                && remaining == 1
            {
                comps[0].mobile_groups[0].h_count = 6;
                comps[0].charge += 1;
                return Ok(());
            }
        }

        // Pass 2: unambiguous neutral basic N (or P) sites where `deg + fixed_h == 3`.
        let mut basic_sites: Vec<(usize, usize)> = Vec::new();
        for (ci, c) in comps.iter().enumerate() {
            if c.charge != 0 || !c.mobile_groups.is_empty() {
                continue;
            }
            let mut deg = vec![0usize; c.heavy_z.len()];
            for &(u, v) in &c.edges {
                deg[u] += 1;
                deg[v] += 1;
            }
            for (ai, (&z, &h)) in c.heavy_z.iter().zip(c.fixed_h.iter()).enumerate() {
                if z == 7 && deg[ai] + h as usize == 3 {
                    basic_sites.push((ci, ai));
                }
            }
        }
        if basic_sites.len() == remaining {
            for (ci, ai) in basic_sites {
                comps[ci].fixed_h[ai] += 1;
                comps[ci].charge += 1;
                remaining -= 1;
            }
        }
        if remaining != 0 {
            return Err(ChemError::new(format!(
                "Ambiguous or unsupported protonation '/p+{p_shift}' in InChI"
            )));
        }
        Ok(())
    }
}

/// Standard valence targets for `(z, formal_charge)` across main-group and noble-gas elements.
fn inchi_base_valences(z: u8, charge: i8) -> &'static [u8] {
    match z {
        1 => match charge {
            0 => &[1],
            -1 | 1 => &[0],
            _ => &[],
        },
        2 | 10 | 18 | 86 => match charge {
            0 => &[0],
            _ => &[],
        },
        36 | 54 => match charge {
            0 => &[0],
            _ => &[],
        },
        5 => match charge {
            -1 => &[4],
            0 => &[3],
            1 => &[2],
            _ => &[],
        },
        6 => match charge {
            -1 | 1 => &[3],
            0 => &[4],
            _ => &[],
        },
        7 => match charge {
            -1 => &[2],
            0 => &[3],
            1 => &[4],
            _ => &[],
        },
        8 => match charge {
            -1 => &[1],
            0 => &[2],
            1 => &[3],
            _ => &[],
        },
        9 => match charge {
            -1 => &[0],
            0 => &[1],
            _ => &[],
        },
        14 | 32 | 50 | 82 => match charge {
            -1 | 1 => &[3],
            0 => &[4],
            _ => &[],
        },
        15 | 33 | 51 => match charge {
            -1 => &[2, 4],
            0 => &[3, 5],
            1 => &[4],
            _ => &[],
        },
        16 | 34 | 52 => match charge {
            -1 => &[1, 3, 5],
            0 => &[2, 4, 6],
            1 => &[3, 5],
            _ => &[],
        },
        17 | 35 | 53 | 85 => match charge {
            -1 => &[0],
            0 => &[1],
            1 => &[2],
            _ => &[],
        },
        _ => &[],
    }
}

/// Build allowed valence list for each atom with tiered escalation:
/// - `allow_hypervalent = false`: strictly lowest standard neutral valence (`S/Se/Te=2, P/As/Sb=3, Cl/Br/I/At=1, N=3, Xe/Kr=0`).
/// - `allow_hypervalent = true`: permits hypervalent `S/Se/Te (4,6)`, `P/As/Sb (5)`, `Cl/Br/I/At (3,5,7)`,
///   and `Xe/Kr` oxides/fluorides ONLY when bonded to electronegative heteroatoms (`O, F, N, Cl, S`).
/// - `allow_pent_n = true`: additionally permits pentavalent neutral `N=5` ONLY when bonded to a
///   terminal uncharged `O` or in an `N-N-N` azide motif (normalized to `[N+]-[O-]`/`[N+]=[N-]`).
fn build_allowed_valences_tiered(
    heavy_z: &[u8],
    charges: &[i8],
    edges: &[(usize, usize)],
    h_counts: &[u8],
    allow_hypervalent: bool,
    allow_pent_n: bool,
) -> Result<Vec<Vec<u8>>, ChemError> {
    let n = heavy_z.len();
    let mut adj = vec![Vec::new(); n];
    for &(u, v) in edges {
        adj[u].push(v);
        adj[v].push(u);
    }

    let mut allowed: Vec<Vec<u8>> = Vec::with_capacity(n);

    for i in 0..n {
        let z = heavy_z[i];
        let q = charges[i];
        let base = inchi_base_valences(z, q);
        if base.is_empty() {
            return Err(ChemError::new(format!(
                "Unsupported element '{}' (charge {q}) in InChI bond-order solver",
                symbol_from_atomic_number(z)
            )));
        }
        let mut vals = if !allow_hypervalent
            && q == 0
            && matches!(z, 15 | 16 | 33 | 34 | 51 | 52 | 17 | 35 | 53 | 85)
        {
            vec![base[0]]
        } else if q == 0 && matches!(z, 15 | 16 | 33 | 34 | 51 | 52) {
            let has_het = adj[i]
                .iter()
                .any(|&nb| matches!(heavy_z[nb], 7 | 8 | 9 | 16 | 17 | 35 | 53));
            if has_het {
                base.to_vec()
            } else {
                vec![base[0]]
            }
        } else {
            base.to_vec()
        };

        if allow_hypervalent && q == 0 && matches!(z, 36 | 54) {
            let has_ox_f = adj[i].iter().any(|&nb| matches!(heavy_z[nb], 8 | 9));
            if has_ox_f {
                if z == 54 {
                    vals.extend_from_slice(&[2, 4, 6, 8]);
                } else {
                    vals.push(2);
                }
            }
        }

        if allow_pent_n && z == 7 && q == 0 {
            let has_term_o = adj[i].iter().any(|&nb| {
                heavy_z[nb] == 8 && charges[nb] == 0 && adj[nb].len() == 1 && h_counts[nb] == 0
            });
            let is_azide_mid = adj[i].len() == 2
                && h_counts[i] == 0
                && adj[i].iter().all(|&nb| heavy_z[nb] == 7)
                && adj[i]
                    .iter()
                    .any(|&nb| adj[nb].len() == 1 && h_counts[nb] == 0);
            if has_term_o || is_azide_mid {
                vals.push(5);
            }
        } else if allow_hypervalent && matches!(z, 17 | 35 | 53 | 85) && q == 0 {
            let has_ox_f = adj[i].iter().any(|&nb| matches!(heavy_z[nb], 8 | 9));
            if has_ox_f && adj[i].len() + h_counts[i] as usize > 1 {
                vals.extend_from_slice(&[3, 5, 7]);
            }
        }

        // Keep only targets >= min required degree + H count.
        let min_v = (adj[i].len() + h_counts[i] as usize) as u8;
        vals.retain(|&v| v >= min_v);
        if vals.is_empty() {
            return Err(ChemError::new(format!(
                "Unsatisfiable valence on atom {} ({}) with degree {} and {} H",
                i + 1,
                symbol_from_atomic_number(z),
                adj[i].len(),
                h_counts[i]
            )));
        }
        allowed.push(vals);
    }

    Ok(allowed)
}

/// Exact unit-propagating CSP solver for extra bond orders `x[e] ∈ {0, 1, 2}` on all edges.
fn solve_bond_orders(
    heavy_z: &[u8],
    charges: &[i8],
    edges: &[(usize, usize)],
    h_counts: &[u8],
) -> Result<(Vec<u8>, Vec<i8>), ChemError> {
    let n = heavy_z.len();
    let m = edges.len();
    if m == 0 {
        // Validate single atom valence.
        let allowed =
            build_allowed_valences_tiered(heavy_z, charges, edges, h_counts, false, false)?;
        let req = h_counts[0];
        if !allowed[0].contains(&req) {
            return Err(ChemError::new(format!(
                "Unsatisfiable valence on single atom ({}) with charge {} and {} H",
                symbol_from_atomic_number(heavy_z[0]),
                charges[0],
                req
            )));
        }
        return Ok((Vec::new(), charges.to_vec()));
    }

    let mut adj = vec![Vec::new(); n];
    for (ei, &(u, v)) in edges.iter().enumerate() {
        adj[u].push((v, ei));
        adj[v].push((u, ei));
    }

    // Track base ordersum = deg + h.
    let base_sum: Vec<u8> = (0..n)
        .map(|i| (adj[i].len() + h_counts[i] as usize) as u8)
        .collect();

    // Tiered escalation:
    // 0: strictly lowest standard valence (prevents hypervalent S=4 in thiophene!)
    // 1: allow hypervalent S/Se/P/As/halogens bonded to heteroatoms
    // 2: also allow pentavalent neutral N (nitro, N-oxide, azide)
    let tiers = [(false, false), (true, false), (true, true)];
    for (allow_hyp, allow_pent_n) in tiers {
        let Ok(cur_allowed) = build_allowed_valences_tiered(
            heavy_z,
            charges,
            edges,
            h_counts,
            allow_hyp,
            allow_pent_n,
        ) else {
            continue;
        };

        // Check quick parity feasibility: if every atom has a single target valence, their deficit sum must be even.
        if cur_allowed.iter().all(|vs| vs.len() == 1) {
            let def_sum: usize = (0..n)
                .map(|i| (cur_allowed[i][0] - base_sum[i]) as usize)
                .sum();
            if !def_sum.is_multiple_of(2) {
                continue;
            }
        }

        let mut extra: Vec<i8> = vec![-1; m]; // -1 = unassigned, else 0..=2
        let mut nodes = 0usize;
        const NODE_LIMIT: usize = 50_000;

        if csp_solve_edges(
            heavy_z,
            &cur_allowed,
            &base_sum,
            edges,
            &adj,
            &mut extra,
            &mut nodes,
            NODE_LIMIT,
        ) {
            let mut orders: Vec<u8> = extra.into_iter().map(|x| (x as u8) + 1).collect();
            let mut norm_charges = charges.to_vec();
            normalize_pentavalent_nitrogen(
                heavy_z,
                h_counts,
                edges,
                &adj,
                &mut orders,
                &mut norm_charges,
            );
            return Ok((orders, norm_charges));
        }
    }

    Err(ChemError::new(
        "Unsatisfiable standard-valence bond orders for InChI connectivity and hydrogens",
    ))
}

#[allow(clippy::too_many_arguments)]
fn csp_solve_edges(
    heavy_z: &[u8],
    allowed: &[Vec<u8>],
    base_sum: &[u8],
    edges: &[(usize, usize)],
    adj: &[Vec<(usize, usize)>],
    extra: &mut [i8],
    nodes: &mut usize,
    node_limit: usize,
) -> bool {
    *nodes += 1;
    if *nodes > node_limit {
        return false;
    }

    // Trail of forced assignments for backtracking undo.
    let mut trail: Vec<usize> = Vec::new();
    let ok = csp_propagate(allowed, base_sum, edges, adj, extra, &mut trail);
    if !ok {
        for ei in trail {
            extra[ei] = -1;
        }
        return false;
    }

    // Pick next unassigned atom/edge with minimum remaining capacity (MRV).
    let mut best_edge: Option<usize> = None;
    let mut best_score: (usize, usize) = (usize::MAX, usize::MAX);
    let n = allowed.len();
    for u in 0..n {
        let mut assigned_extra = 0u8;
        let mut unassigned = Vec::new();
        for &(_, ei) in &adj[u] {
            if extra[ei] >= 0 {
                assigned_extra += extra[ei] as u8;
            } else {
                unassigned.push(ei);
            }
        }
        if unassigned.is_empty() {
            continue;
        }
        let used = base_sum[u] + assigned_extra;
        let rem_def_min = allowed[u]
            .iter()
            .copied()
            .find(|&v| v >= used)
            .map(|v| (v - used) as usize)
            .unwrap_or(0);
        // Prefer atoms with fewer unassigned edges and positive remaining deficit.
        let score = (unassigned.len(), usize::from(rem_def_min == 0));
        if score < best_score {
            best_score = score;
            // Among unassigned edges on u, prefer edges to electronegative atoms (O, N, S) first.
            best_edge = unassigned.into_iter().min_by_key(|&ei| {
                let (a, b) = edges[ei];
                let other = if a == u { b } else { a };
                let z_prio = match heavy_z[other] {
                    8 => 0,
                    7 => 1,
                    16 => 2,
                    6 => 3,
                    _ => 4,
                };
                (z_prio, ei)
            });
        }
    }

    let Some(ei) = best_edge else {
        // All edges assigned — verify every atom matches an allowed valence.
        let valid = (0..n).all(|u| {
            let sum: u8 = adj[u].iter().map(|&(_, e)| extra[e] as u8).sum();
            allowed[u].contains(&(base_sum[u] + sum))
        });
        if !valid {
            for t in trail {
                extra[t] = -1;
            }
        }
        return valid;
    };

    // Order trial values: prefer double bond (1) before single (0) before triple (2)
    // when both endpoints still need extra order; otherwise prefer 0 -> 1 -> 2.
    let (u, v) = edges[ei];
    let try_vals = {
        let need_u = atom_min_rem_def(u, allowed, base_sum, adj, extra);
        let need_v = atom_min_rem_def(v, allowed, base_sum, adj, extra);
        if need_u == 0 || need_v == 0 {
            [0i8, 1, 2]
        } else if need_u >= 1 && need_v >= 1 {
            [1i8, 0, 2]
        } else {
            [0i8, 1, 2]
        }
    };

    for val in try_vals {
        if !edge_val_feasible(u, val, allowed, base_sum, adj, extra)
            || !edge_val_feasible(v, val, allowed, base_sum, adj, extra)
        {
            continue;
        }
        extra[ei] = val;
        if csp_solve_edges(
            heavy_z, allowed, base_sum, edges, adj, extra, nodes, node_limit,
        ) {
            return true;
        }
        extra[ei] = -1;
    }

    for t in trail {
        extra[t] = -1;
    }
    false
}

fn atom_min_rem_def(
    u: usize,
    allowed: &[Vec<u8>],
    base_sum: &[u8],
    adj: &[Vec<(usize, usize)>],
    extra: &[i8],
) -> u8 {
    let mut assigned = 0u8;
    for &(_, ei) in &adj[u] {
        if extra[ei] >= 0 {
            assigned += extra[ei] as u8;
        }
    }
    let used = base_sum[u] + assigned;
    allowed[u]
        .iter()
        .copied()
        .find(|&v| v >= used)
        .map(|v| v - used)
        .unwrap_or(0)
}

fn edge_val_feasible(
    u: usize,
    val: i8,
    allowed: &[Vec<u8>],
    base_sum: &[u8],
    adj: &[Vec<(usize, usize)>],
    extra: &[i8],
) -> bool {
    let mut assigned = val as u8;
    let mut rem_unassigned = 0u8;
    for &(_, ei) in &adj[u] {
        if extra[ei] >= 0 {
            assigned += extra[ei] as u8;
        } else {
            rem_unassigned += 1;
        }
    }
    // Subtract 1 for the edge being tested.
    rem_unassigned = rem_unassigned.saturating_sub(1);
    let min_possible = base_sum[u] + assigned;
    let max_possible = min_possible + rem_unassigned.saturating_mul(2);
    allowed[u]
        .iter()
        .any(|&v| v >= min_possible && v <= max_possible)
}

fn csp_propagate(
    allowed: &[Vec<u8>],
    base_sum: &[u8],
    edges: &[(usize, usize)],
    adj: &[Vec<(usize, usize)>],
    extra: &mut [i8],
    trail: &mut Vec<usize>,
) -> bool {
    let n = allowed.len();
    let mut changed = true;
    while changed {
        changed = false;
        for u in 0..n {
            let mut assigned = 0u8;
            let mut unass: Vec<usize> = Vec::new();
            for &(_, ei) in &adj[u] {
                if extra[ei] >= 0 {
                    assigned += extra[ei] as u8;
                } else {
                    unass.push(ei);
                }
            }
            let min_pos = base_sum[u] + assigned;
            let max_pos = min_pos + (unass.len() as u8).saturating_mul(2);
            let feasible: Vec<u8> = allowed[u]
                .iter()
                .copied()
                .filter(|&v| v >= min_pos && v <= max_pos)
                .collect();
            if feasible.is_empty() {
                return false;
            }
            if unass.is_empty() {
                continue;
            }
            if feasible.len() == 1 {
                let rem_def = feasible[0] - min_pos;
                if rem_def == 0 {
                    for ei in unass {
                        let (a, b) = edges[ei];
                        if !edge_val_feasible(a, 0, allowed, base_sum, adj, extra)
                            || !edge_val_feasible(b, 0, allowed, base_sum, adj, extra)
                        {
                            return false;
                        }
                        extra[ei] = 0;
                        trail.push(ei);
                        changed = true;
                    }
                } else if rem_def == (unass.len() as u8) * 2 {
                    for ei in unass {
                        let (a, b) = edges[ei];
                        if !edge_val_feasible(a, 2, allowed, base_sum, adj, extra)
                            || !edge_val_feasible(b, 2, allowed, base_sum, adj, extra)
                        {
                            return false;
                        }
                        extra[ei] = 2;
                        trail.push(ei);
                        changed = true;
                    }
                } else if unass.len() == 1 {
                    let val = rem_def as i8;
                    if val > 2 {
                        return false;
                    }
                    let ei = unass[0];
                    let (a, b) = edges[ei];
                    if !edge_val_feasible(a, val, allowed, base_sum, adj, extra)
                        || !edge_val_feasible(b, val, allowed, base_sum, adj, extra)
                    {
                        return false;
                    }
                    extra[ei] = val;
                    trail.push(ei);
                    changed = true;
                }
            }
        }
    }
    true
}

/// Normalize pentavalent neutral nitrogen (`R-N(=O)(=O)` -> `R-[N+](=O)[O-]`,
/// `R3N=O` -> `R3[N+][O-]`, and `R-N=N#N` -> `R-N=[N+]=[N-]`).
fn normalize_pentavalent_nitrogen(
    heavy_z: &[u8],
    h_counts: &[u8],
    edges: &[(usize, usize)],
    adj: &[Vec<(usize, usize)>],
    orders: &mut [u8],
    charges: &mut [i8],
) {
    let n = heavy_z.len();
    for i in 0..n {
        if heavy_z[i] != 7 || charges[i] != 0 {
            continue;
        }
        let total: u8 = adj[i].iter().map(|&(_, ei)| orders[ei]).sum::<u8>() + h_counts[i];
        if total != 5 {
            continue;
        }
        // Prefer converting a double bond to a terminal uncharged O into a zwitterionic single bond.
        let mut done = false;
        for &(nb, ei) in &adj[i] {
            if heavy_z[nb] == 8
                && charges[nb] == 0
                && adj[nb].len() == 1
                && h_counts[nb] == 0
                && orders[ei] == 2
            {
                orders[ei] = 1;
                charges[i] += 1;
                charges[nb] -= 1;
                done = true;
                break;
            }
        }
        if !done {
            // Azide: R-N=N#N -> R-N=[N+]=[N-].
            for &(nb, ei) in &adj[i] {
                if heavy_z[nb] == 7
                    && charges[nb] == 0
                    && adj[nb].len() == 1
                    && h_counts[nb] == 0
                    && orders[ei] == 3
                {
                    orders[ei] = 2;
                    charges[i] += 1;
                    charges[nb] -= 1;
                    break;
                }
            }
        }
    }
    let _ = edges;
}

/// Resolve per-atom `(h_counts, charges, bond_orders)` for a single InChI component, using
/// deterministic canonical chemical-preference selection for mobile-H tautomers and failing closed
/// on atomic hydrogen, unsatisfiable valence, or invalid isotope/stereo specifications.
fn solve_inchi_component(
    comp: &InchiComponentData,
    invert_tet: bool,
    comp_idx: usize,
) -> Result<Molecule, ChemError> {
    let n = comp.heavy_z.len();

    // Pure-hydrogen component (`H2` or `H+` / `H-`). Reject neutral atomic hydrogen radical `H`.
    if n == 0 {
        if comp.formula_h == 1 && comp.charge == 0 {
            return Err(ChemError::new(
                "Atomic hydrogen radical ('H') cannot be imported as a neutral closed-shell molecule — paste SMILES '[H]' instead",
            ));
        }
        let mut m = Molecule::new();
        if comp.formula_h == 2 && comp.charge == 0 {
            let mut h1 = Atom::new("H");
            h1.explicit_hydrogens = Some(0);
            let mut h2 = Atom::new("H");
            h2.explicit_hydrogens = Some(0);
            // Apply isotopic overrides for H2 (e.g., `1D`, `1D2`, `1D,2D`, `1+1`, `1+1D`, `1+1,2+1`).
            if let Some(&iso0) = comp.isotopes.heavy_iso.get(&0) {
                h1.isotope = Some(iso0);
            }
            if let Some(&iso1) = comp.isotopes.heavy_iso.get(&1) {
                h2.isotope = Some(iso1);
            }
            let d_total: usize = comp.isotopes.d_counts.values().map(|&c| c as usize).sum();
            let t_total: usize = comp.isotopes.t_counts.values().map(|&c| c as usize).sum();
            if d_total + t_total > 2 {
                return Err(ChemError::new(
                    "Too many deuterium/tritium atoms specified for H2 in InChI /i layer",
                ));
            }
            let mut slots = [h1.isotope, h2.isotope];
            // Place explicit atom-indexed D/T first.
            for (&ai, &dc) in &comp.isotopes.d_counts {
                if dc == 1 && ai < 2 && slots[ai].is_none() {
                    slots[ai] = Some(2);
                } else {
                    let mut rem = dc;
                    for slot in &mut slots {
                        if rem > 0 && slot.is_none() {
                            *slot = Some(2);
                            rem -= 1;
                        }
                    }
                    if rem > 0 {
                        return Err(ChemError::new(
                            "Conflicting deuterium counts for H2 in InChI /i layer",
                        ));
                    }
                }
            }
            for (&ai, &tc) in &comp.isotopes.t_counts {
                if tc == 1 && ai < 2 && slots[ai].is_none() {
                    slots[ai] = Some(3);
                } else {
                    let mut rem = tc;
                    for slot in &mut slots {
                        if rem > 0 && slot.is_none() {
                            *slot = Some(3);
                            rem -= 1;
                        }
                    }
                    if rem > 0 {
                        return Err(ChemError::new(
                            "Conflicting tritium counts for H2 in InChI /i layer",
                        ));
                    }
                }
            }
            h1.isotope = slots[0];
            h2.isotope = slots[1];
            let a = m.add_atom(h1);
            let b = m.add_atom(h2);
            m.add_bond(a, b, BondKind::Single);
            return Ok(m);
        }
        if comp.formula_h == 1 && comp.charge.abs() == 1 {
            let mut h1 = Atom::new("H");
            h1.explicit_hydrogens = Some(0);
            h1.formal_charge = comp.charge as i8;
            if let Some(&iso0) = comp.isotopes.heavy_iso.get(&0) {
                h1.isotope = Some(iso0);
            } else if comp.isotopes.d_counts.get(&0).copied().unwrap_or(0) == 1 {
                h1.isotope = Some(2);
            } else if comp.isotopes.t_counts.get(&0).copied().unwrap_or(0) == 1 {
                h1.isotope = Some(3);
            } else if !comp.isotopes.d_counts.is_empty() || !comp.isotopes.t_counts.is_empty() {
                return Err(ChemError::new(
                    "Invalid isotope count for monatomic hydrogen ion in InChI /i layer",
                ));
            }
            m.add_atom(h1);
            return Ok(m);
        }
        return Err(ChemError::new(format!(
            "Unsupported pure-hydrogen component {} (H{}, q={})",
            comp_idx + 1,
            comp.formula_h,
            comp.charge
        )));
    }

    // Single heavy-atom component.
    if n == 1 {
        let mut m = Molecule::new();
        let mut atom = Atom::new(symbol_from_atomic_number(comp.heavy_z[0]));
        atom.formal_charge = comp.charge as i8;
        if let Some(&iso0) = comp.isotopes.heavy_iso.get(&0) {
            atom.isotope = Some(iso0);
        }
        let total_h = comp.fixed_h[0] + comp.mobile_groups.iter().map(|g| g.h_count).sum::<u8>();
        // Validate standard valence for non-metal single atoms (and main-group covalent metals).
        if !is_metal(comp.heavy_z[0]) || is_main_group_covalent_metal(comp.heavy_z[0]) {
            let _ = solve_bond_orders(&comp.heavy_z, &[atom.formal_charge], &[], &[total_h])?;
        }
        let d_cnt = comp.isotopes.d_counts.get(&0).copied().unwrap_or(0) + comp.isotopes.exch_d;
        let t_cnt = comp.isotopes.t_counts.get(&0).copied().unwrap_or(0) + comp.isotopes.exch_t;
        if d_cnt.saturating_add(t_cnt) > total_h {
            return Err(ChemError::new(format!(
                "Isotope D/T count ({}) exceeds available hydrogens ({total_h}) on atom 1",
                d_cnt.saturating_add(t_cnt)
            )));
        }
        if let Some(&hc) = comp.isotopes.h_counts.get(&0) {
            if hc + d_cnt + t_cnt > total_h {
                return Err(ChemError::new(
                    "Isotope H/D/T count exceeds available hydrogens on atom 1",
                ));
            }
        }
        atom.explicit_hydrogens = Some(total_h - d_cnt - t_cnt);
        let center_idx = m.add_atom(atom);
        for _ in 0..d_cnt {
            let mut d = Atom::new("H");
            d.isotope = Some(2);
            d.explicit_hydrogens = Some(0);
            let di = m.add_atom(d);
            m.add_bond(center_idx, di, BondKind::Single);
        }
        for _ in 0..t_cnt {
            let mut tr = Atom::new("H");
            tr.isotope = Some(3);
            tr.explicit_hydrogens = Some(0);
            let ti = m.add_atom(tr);
            m.add_bond(center_idx, ti, BondKind::Single);
        }
        return Ok(m);
    }

    // Generate candidate formal-charge vectors for `comp.charge`.
    let mut charge_cands = candidate_charge_vectors(comp)?;

    // Generate heuristic-ranked candidate H distributions for all mobile-H groups.
    let h_cands = candidate_h_vectors_ranked(comp)?;

    type InchiSolvedCand = (TautomerScore, Vec<u8>, Vec<i8>, Vec<u8>);
    let mut best_sol: Option<InchiSolvedCand> = None;
    let mut valid_sols_seen = 0usize;
    const MAX_VALID_SOLS: usize = 32;

    // For neutral molecules with no neutral solution (e.g., fixed-H zwitterions like glycine),
    // prepare zwitterionic charge candidates as fallback.
    let zwitter_fallback = if comp.charge == 0 && comp.has_fixed_h_override {
        candidate_zwitterion_charge_vectors(comp)
    } else {
        Vec::new()
    };

    let mut tried_zwitter = false;
    loop {
        'search: for base_charges in &charge_cands {
            for h_vec in &h_cands {
                if let Ok((orders, norm_charges)) =
                    solve_bond_orders(&comp.heavy_z, base_charges, &comp.edges, h_vec)
                {
                    // Fast path when there is no mobile-H tautomer choice and only 1 charge candidate.
                    if comp.mobile_groups.is_empty() && charge_cands.len() == 1 {
                        best_sol = Some((
                            TautomerScore::default(),
                            h_vec.clone(),
                            norm_charges,
                            orders,
                        ));
                        break 'search;
                    }

                    // Reject distinct charge placements when there are NO mobile-H groups and
                    // multiple non-isomorphic charge placements are equally valid.
                    if comp.mobile_groups.is_empty() && charge_cands.len() > 1 {
                        let sig = candidate_solution_signature(comp, h_vec, &norm_charges, &orders);
                        if let Some((_, ref prev_h, ref prev_q, ref prev_o)) = best_sol {
                            let prev_sig =
                                candidate_solution_signature(comp, prev_h, prev_q, prev_o);
                            if sig != prev_sig {
                                return Err(ChemError::new(format!(
                                    "Ambiguous charge placement in component {}",
                                    comp_idx + 1
                                )));
                            }
                            continue;
                        }
                        best_sol = Some((
                            TautomerScore::default(),
                            h_vec.clone(),
                            norm_charges,
                            orders,
                        ));
                        continue;
                    }

                    let score = tautomer_preference_score(comp, h_vec, &norm_charges, &orders);
                    let take = match best_sol {
                        None => true,
                        Some((ref best_s, _, _, _)) => score < *best_s,
                    };
                    if take {
                        best_sol = Some((score, h_vec.clone(), norm_charges, orders));
                    }
                    valid_sols_seen += 1;
                    if valid_sols_seen >= MAX_VALID_SOLS {
                        break 'search;
                    }
                }
            }
        }
        if best_sol.is_some() || tried_zwitter || zwitter_fallback.is_empty() {
            break;
        }
        tried_zwitter = true;
        charge_cands = zwitter_fallback.clone();
    }

    let Some((_, mut h_vec, norm_charges, orders)) = best_sol else {
        return Err(ChemError::new(format!(
            "Unsatisfiable standard valence for component {} in InChI",
            comp_idx + 1
        )));
    };

    // Assemble Molecule keeping InChI canonical index order (0..n).
    let mut mol = Molecule::new();
    for i in 0..n {
        let mut atom = Atom::new(symbol_from_atomic_number(comp.heavy_z[i]));
        atom.formal_charge = norm_charges[i];
        if let Some(&iso_mass) = comp.isotopes.heavy_iso.get(&i) {
            atom.isotope = Some(iso_mass);
        }
        atom.explicit_hydrogens = Some(h_vec[i]);
        mol.add_atom(atom);
    }
    for (ei, &(u, v)) in comp.edges.iter().enumerate() {
        let kind = match orders[ei] {
            1 => BondKind::Single,
            2 => BondKind::Double,
            3 => BondKind::Triple,
            _ => {
                return Err(ChemError::new(format!(
                    "Invalid solved bond order {}",
                    orders[ei]
                )));
            }
        };
        mol.add_bond(u, v, kind);
    }

    // Attach explicit deuterium / tritium atoms from `/i` (preserving exact protium count).
    let mut explicit_d_by_heavy: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut explicit_t_by_heavy: Vec<Vec<usize>> = vec![Vec::new(); n];
    if !comp.isotopes.is_empty() {
        // Atom-specific D/T counts first.
        for i in 0..n {
            let dc = comp.isotopes.d_counts.get(&i).copied().unwrap_or(0);
            let tc = comp.isotopes.t_counts.get(&i).copied().unwrap_or(0);
            let need = dc
                .checked_add(tc)
                .ok_or_else(|| ChemError::new("Isotope D+T count overflow in InChI /i layer"))?;
            if need > h_vec[i] {
                return Err(ChemError::new(format!(
                    "Atom {} has {} H, cannot attach {dc} D and {tc} T from InChI /i layer",
                    i + 1,
                    h_vec[i]
                )));
            }
            if let Some(&hc) = comp.isotopes.h_counts.get(&i) {
                if hc.saturating_add(need) > h_vec[i] {
                    return Err(ChemError::new(format!(
                        "Atom {} has {} H, incompatible with explicit H/D/T in InChI /i layer",
                        i + 1,
                        h_vec[i]
                    )));
                }
            }
            if need > 0 {
                h_vec[i] -= need;
                mol.atoms[i].explicit_hydrogens = Some(h_vec[i]);
                for _ in 0..dc {
                    let mut d = Atom::new("H");
                    d.isotope = Some(2);
                    d.explicit_hydrogens = Some(0);
                    let di = mol.add_atom(d);
                    mol.add_bond(i, di, BondKind::Single);
                    explicit_d_by_heavy[i].push(di);
                }
                for _ in 0..tc {
                    let mut tr = Atom::new("H");
                    tr.isotope = Some(3);
                    tr.explicit_hydrogens = Some(0);
                    let ti = mol.add_atom(tr);
                    mol.add_bond(i, ti, BondKind::Single);
                    explicit_t_by_heavy[i].push(ti);
                }
            }
        }

        // Exchangeable isotopic H (`/i.../hD`, `/i.../hT`): place on mobile-H atoms first,
        // falling back to heteroatoms (O, N, S) if no mobile-H group exists.
        let mut exch_d_rem = comp.isotopes.exch_d;
        let mut exch_t_rem = comp.isotopes.exch_t;
        if exch_d_rem > 0 || exch_t_rem > 0 {
            let mut exch_sites: Vec<usize> = Vec::new();
            for grp in &comp.mobile_groups {
                for &ai in &grp.atoms {
                    if !exch_sites.contains(&ai) {
                        exch_sites.push(ai);
                    }
                }
            }
            if exch_sites.is_empty() {
                for (i, &hc) in h_vec.iter().enumerate().take(n) {
                    if matches!(comp.heavy_z[i], 7 | 8 | 16) && hc > 0 {
                        exch_sites.push(i);
                    }
                }
            }
            for ai in exch_sites {
                while exch_d_rem > 0 && h_vec[ai] > 0 {
                    h_vec[ai] -= 1;
                    mol.atoms[ai].explicit_hydrogens = Some(h_vec[ai]);
                    let mut d = Atom::new("H");
                    d.isotope = Some(2);
                    d.explicit_hydrogens = Some(0);
                    let di = mol.add_atom(d);
                    mol.add_bond(ai, di, BondKind::Single);
                    explicit_d_by_heavy[ai].push(di);
                    exch_d_rem -= 1;
                }
                while exch_t_rem > 0 && h_vec[ai] > 0 {
                    h_vec[ai] -= 1;
                    mol.atoms[ai].explicit_hydrogens = Some(h_vec[ai]);
                    let mut tr = Atom::new("H");
                    tr.isotope = Some(3);
                    tr.explicit_hydrogens = Some(0);
                    let ti = mol.add_atom(tr);
                    mol.add_bond(ai, ti, BondKind::Single);
                    explicit_t_by_heavy[ai].push(ti);
                    exch_t_rem -= 1;
                }
            }
            if exch_d_rem > 0 || exch_t_rem > 0 {
                return Err(ChemError::new(format!(
                    "Insufficient exchangeable hydrogens for isotopic '/i/h' in component {}",
                    comp_idx + 1
                )));
            }
        }
    }

    // Build heavy-atom adjacency list for stereo reference selection.
    let mut adj = vec![Vec::new(); n];
    for &(u, v) in &comp.edges {
        adj[u].push(v);
        adj[v].push(u);
    }

    // Apply `/b` double-bond stereochemistry (IUPAC InChI Technical Manual §IV.2.3).
    // Apply isotopic `/i/b` after main `/b` so isotopic stereochemistry refines/overrides.
    for &(a, b, parity) in comp
        .double_stereo
        .iter()
        .chain(comp.iso_double_stereo.iter())
    {
        let Some(bi) = mol.find_bond(a, b) else {
            return Err(ChemError::new(format!(
                "InChI /b bond {}-{} not found in connectivity layer",
                a + 1,
                b + 1
            )));
        };
        if mol.bonds[bi].kind != BondKind::Double {
            return Err(ChemError::new(format!(
                "InChI /b bond {}-{} is not a double bond",
                a + 1,
                b + 1
            )));
        }
        if parity == InchiParity::Unknown {
            mol.bonds[bi].double_geometry = DoubleBondGeometry::Either;
            continue;
        }
        // Highest-numbered heavy substituent on each end; if none (e.g., CHD=CHD), fall back to T > D.
        let pick_ref = |end: usize, other: usize| -> Option<usize> {
            adj[end]
                .iter()
                .copied()
                .filter(|&x| x != other)
                .max()
                .or_else(|| explicit_t_by_heavy[end].last().copied())
                .or_else(|| explicit_d_by_heavy[end].last().copied())
        };
        let (Some(ra), Some(rb)) = (pick_ref(a, b), pick_ref(b, a)) else {
            return Err(ChemError::new(format!(
                "InChI /b bond {}-{} lacks reference substituents",
                a + 1,
                b + 1
            )));
        };
        let (bond_a, bond_b) = (mol.bonds[bi].a, mol.bonds[bi].b);
        let (ea, eb) = if bond_a == a && bond_b == b {
            (ra, rb)
        } else {
            (rb, ra)
        };
        mol.bonds[bi].double_geometry = match parity {
            InchiParity::Plus => DoubleBondGeometry::Trans {
                ref_a: ea,
                ref_b: eb,
            },
            InchiParity::Minus => DoubleBondGeometry::Cis {
                ref_a: ea,
                ref_b: eb,
            },
            InchiParity::Unknown => DoubleBondGeometry::Either,
        };
    }

    // Apply `/t` + `/m` tetrahedral stereochemistry (IUPAC InChI Technical Manual §IV.2.4).
    // Canonical neighbor order: protium H (usize::MAX) < D < T < heavy atoms (ascending index).
    // Effective parity `-` (after inverting when `m == 1`) means n1->n2->n3 is clockwise when n0 points away.
    let mut apply_tet =
        |tet_list: &[(usize, InchiParity)], inv_flag: bool| -> Result<(), ChemError> {
            for &(center, parity) in tet_list {
                if parity == InchiParity::Unknown {
                    mol.atoms[center].parity = None;
                    continue;
                }
                let mut heavy_nbs = adj[center].clone();
                heavy_nbs.sort_unstable();
                let h_cnt = h_vec[center] as usize;
                let mut sorted_nbs: Vec<usize> = Vec::with_capacity(4);
                if h_cnt == 1 {
                    sorted_nbs.push(usize::MAX); // implicit protium H has lowest canonical slot
                } else if h_cnt > 1 {
                    return Err(ChemError::new(format!(
                        "InChI /t stereocenter {} has {} hydrogens",
                        center + 1,
                        h_cnt
                    )));
                }
                sorted_nbs.extend_from_slice(&explicit_d_by_heavy[center]);
                sorted_nbs.extend_from_slice(&explicit_t_by_heavy[center]);
                sorted_nbs.extend(heavy_nbs);
                if sorted_nbs.len() == 3 {
                    // Trivalent chiral center (e.g., sulfoxide) with lone pair in lowest slot.
                    sorted_nbs.insert(0, usize::MAX - 1);
                }
                if sorted_nbs.len() != 4 {
                    return Err(ChemError::new(format!(
                        "InChI /t stereocenter {} has {} substituents (expected 3 or 4)",
                        center + 1,
                        sorted_nbs.len()
                    )));
                }
                let eff_minus = match parity {
                    InchiParity::Minus => !inv_flag,
                    InchiParity::Plus => inv_flag,
                    InchiParity::Unknown => unreachable!(),
                };
                mol.atoms[center].parity = Some(TetrahedralParity {
                    neighbors: [sorted_nbs[1], sorted_nbs[2], sorted_nbs[3], sorted_nbs[0]],
                    clockwise: eff_minus,
                });
            }
            Ok(())
        };
    apply_tet(&comp.tet_stereo, invert_tet)?;
    apply_tet(&comp.iso_tet_stereo, comp.iso_invert_tet)?;

    // Mirror `parse_smiles`: mark any stereogenic double bond omitted from `/b` as `Either`
    // so layout-generated 2D coordinates never invent spurious `/` or `\` stereochemistry.
    for bi in 0..mol.bonds.len() {
        if mol.bonds[bi].kind == BondKind::Double
            && mol.bonds[bi].double_geometry == DoubleBondGeometry::Auto
            && super::stereo::is_double_bond_stereogenic(&mol, bi)
        {
            mol.bonds[bi].double_geometry = DoubleBondGeometry::Either;
        }
    }

    Ok(mol)
}

/// Deterministic chemical-preference tautomer ranking tuple (smaller = more preferred).
/// 1. Minimize formal charge separation (`sum |q|`).
/// 2. Maximize `C=O`, `S=O`, `P=O` double bonds (amides, ureas, lactams, imides, sulfonamides,
///    2-/4-pyridones, nucleobases, keto preference).
/// 3. Maximize `C=S`, `P=S` double bonds (thioamides, thioureas, thiocarbanilide).
/// 4. Maximize aromaticity (favoring aromatic azoles/indazole/purine/adenine over quinonoids).
/// 5. Maximize exocyclic `-NH2` (favoring amino tautomers over imino tautomers).
/// 6. Prefer `H` on 5-membered ring `N` over 6-membered ring `N` (purines/adenine).
/// 7. Deterministic lowest-canonical-index tie-breaker (`h_vec` descending on lowest index).
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
struct TautomerScore {
    charge_sep: u32,
    neg_co_so_po: i32,
    neg_cs_ps: i32,
    neg_arom_atoms: i32,
    neg_benzenoid_rings: i32,
    neg_exo_nh2: i32,
    neg_ring5_nh: i32,
    neg_n_h_total: i32,
    /// Prefer placing H on lower canonical InChI indices (negated for descending order on low idx).
    h_tiebreak: Vec<i16>,
}

fn tautomer_preference_score(
    comp: &InchiComponentData,
    h_vec: &[u8],
    charges: &[i8],
    orders: &[u8],
) -> TautomerScore {
    let n = comp.heavy_z.len();
    let charge_sep: u32 = charges.iter().map(|&q| q.unsigned_abs() as u32).sum();

    let mut co_so_po = 0i32;
    let mut cs_ps = 0i32;
    for (ei, &(u, v)) in comp.edges.iter().enumerate() {
        if orders[ei] == 2 {
            let (zu, zv) = (comp.heavy_z[u], comp.heavy_z[v]);
            if (matches!(zu, 6 | 15 | 16) && zv == 8) || (zu == 8 && matches!(zv, 6 | 15 | 16)) {
                co_so_po += 1;
            } else if (matches!(zu, 6 | 15) && zv == 16) || (zu == 16 && matches!(zv, 6 | 15)) {
                cs_ps += 1;
            }
        }
    }

    // Build lightweight Molecule for aromaticity & ring-size perception.
    let mut mol = Molecule::new();
    let mut deg = vec![0usize; n];
    for i in 0..n {
        let mut a = Atom::new(symbol_from_atomic_number(comp.heavy_z[i]));
        a.formal_charge = charges[i];
        a.explicit_hydrogens = Some(h_vec[i]);
        mol.add_atom(a);
    }
    for (ei, &(u, v)) in comp.edges.iter().enumerate() {
        deg[u] += 1;
        deg[v] += 1;
        let k = match orders[ei] {
            1 => BondKind::Single,
            2 => BondKind::Double,
            3 => BondKind::Triple,
            _ => BondKind::Single,
        };
        mol.add_bond(u, v, k);
    }

    let arom = perceive_aromaticity(&mol);
    let arom_atoms: i32 = arom.aromatic_atoms.iter().filter(|&&x| x).count() as i32;
    let sssr = super::stereo::perceive_sssr(&mol);
    let mut in_ring5 = vec![false; n];
    let mut benzenoid_rings = 0i32;
    for ring in &sssr {
        if ring.len() == 5 {
            for &ai in ring {
                in_ring5[ai] = true;
            }
        } else if ring.len() == 6 {
            // Count 6-membered rings with 3 Kekulé double bonds inside the ring (prefers 1H-indazole over 2H-indazole).
            let mut dbl = 0usize;
            for idx in 0..6 {
                let u = ring[idx];
                let v = ring[(idx + 1) % 6];
                if let Some(bi) = mol.find_bond(u, v) {
                    if mol.bonds[bi].kind == BondKind::Double {
                        dbl += 1;
                    }
                }
            }
            if dbl == 3 {
                benzenoid_rings += 1;
            }
        }
    }

    let mut exo_nh2 = 0i32;
    let mut ring5_nh = 0i32;
    let mut n_h_total = 0i32;
    for i in 0..n {
        if comp.heavy_z[i] == 7 {
            n_h_total += h_vec[i] as i32;
            if deg[i] == 1 && h_vec[i] == 2 {
                exo_nh2 += 1;
            }
            if in_ring5[i] && h_vec[i] >= 1 {
                ring5_nh += 1;
            }
        }
    }

    let h_tiebreak: Vec<i16> = h_vec.iter().map(|&h| -(h as i16)).collect();

    TautomerScore {
        charge_sep,
        neg_co_so_po: -co_so_po,
        neg_cs_ps: -cs_ps,
        neg_arom_atoms: -arom_atoms,
        neg_benzenoid_rings: -benzenoid_rings,
        neg_exo_nh2: -exo_nh2,
        neg_ring5_nh: -ring5_nh,
        neg_n_h_total: -n_h_total,
        h_tiebreak,
    }
}

/// Generate candidate zwitterionic charge vectors for fixed-H neutral molecules
/// (e.g. glycine zwitterion `[NH3+]CC(=O)[O-]`).
fn candidate_zwitterion_charge_vectors(comp: &InchiComponentData) -> Vec<Vec<i8>> {
    let n = comp.heavy_z.len();
    let mut deg = vec![0usize; n];
    for &(u, v) in &comp.edges {
        deg[u] += 1;
        deg[v] += 1;
    }
    let mut pos_sites = Vec::new();
    let mut neg_sites = Vec::new();
    for (i, &deg_i) in deg.iter().enumerate().take(n) {
        let z = comp.heavy_z[i];
        let min_req = (deg_i + comp.fixed_h[i] as usize) as u8;
        let neutral_ok = inchi_base_valences(z, 0).iter().any(|&v| v >= min_req);
        let pos_ok = inchi_base_valences(z, 1).iter().any(|&v| v >= min_req);
        if !neutral_ok && pos_ok {
            pos_sites.push(i);
        } else if matches!(z, 8 | 16) && deg_i == 1 && comp.fixed_h[i] == 0 {
            neg_sites.push(i);
        }
    }
    if pos_sites.is_empty() || neg_sites.len() < pos_sites.len() {
        return Vec::new();
    }
    let mut out = Vec::new();
    if pos_sites.len() == 1 {
        for &ni in &neg_sites {
            let mut v = vec![0i8; n];
            v[pos_sites[0]] = 1;
            v[ni] = -1;
            out.push(v);
        }
    }
    out
}

/// Enumerate candidate formal-charge vectors for a multi-atom component with total charge `comp.charge`.
fn candidate_charge_vectors(comp: &InchiComponentData) -> Result<Vec<Vec<i8>>, ChemError> {
    let n = comp.heavy_z.len();
    if comp.charge == 0 {
        return Ok(vec![vec![0i8; n]]);
    }

    let mut deg = vec![0usize; n];
    let mut nbrs = vec![Vec::new(); n];
    for &(u, v) in &comp.edges {
        deg[u] += 1;
        deg[v] += 1;
        nbrs[u].push(v);
        nbrs[v].push(u);
    }

    // For simple unit charge (+1 or -1), propose chemically sound sites whose valence changes validly.
    if comp.charge.abs() == 1 {
        let q = comp.charge as i8;
        // Prefer atoms where neutral valence CANNOT satisfy `deg + fixed_h` (e.g. quaternary N+).
        let mut forced: Vec<usize> = Vec::new();
        let mut optional: Vec<usize> = Vec::new();
        for (i, &deg_i) in deg.iter().enumerate().take(n) {
            let z = comp.heavy_z[i];
            let base_neutral = inchi_base_valences(z, 0);
            let base_charged = inchi_base_valences(z, q);
            if base_charged.is_empty() {
                continue;
            }
            let min_req = (deg_i + comp.fixed_h[i] as usize) as u8;
            let neutral_ok = base_neutral.iter().any(|&v| v >= min_req);
            let charged_ok = base_charged.iter().any(|&v| v >= min_req);
            if !charged_ok {
                continue;
            }
            if !neutral_ok {
                forced.push(i);
            } else if (q < 0
                && deg_i == 1
                && ((matches!(z, 8 | 16) && comp.fixed_h[i] == 0)
                    || (matches!(z, 6 | 7) && comp.fixed_h[i] <= 1)))
                || (q > 0 && matches!(z, 7 | 8 | 15 | 16))
            {
                optional.push(i);
            }
        }
        let chosen = if !forced.is_empty() { forced } else { optional };
        if chosen.is_empty() {
            return Err(ChemError::new(format!(
                "No valid charge placement site for /q{} in InChI component",
                comp.charge
            )));
        }
        let mut cands = Vec::with_capacity(chosen.len());
        for idx in chosen {
            let mut v = vec![0i8; n];
            v[idx] = q;
            cands.push(v);
        }
        return Ok(cands);
    }

    // For multi-charge (|q| > 1): only allow unambiguous forced sites (e.g., multiple quaternary N+).
    let sign = comp.charge.signum() as i8;
    let mag = comp.charge.unsigned_abs() as usize;
    let mut forced: Vec<usize> = Vec::new();
    for (i, &deg_i) in deg.iter().enumerate().take(n) {
        let z = comp.heavy_z[i];
        let min_req = (deg_i + comp.fixed_h[i] as usize) as u8;
        let neutral_ok = inchi_base_valences(z, 0).iter().any(|&v| v >= min_req);
        let charged_ok = inchi_base_valences(z, sign).iter().any(|&v| v >= min_req);
        if !neutral_ok && charged_ok {
            forced.push(i);
        }
    }
    if forced.len() == mag {
        let mut v = vec![0i8; n];
        for idx in forced {
            v[idx] = sign;
        }
        return Ok(vec![v]);
    }

    Err(ChemError::new(format!(
        "Ambiguous multi-charge placement '/q{}' in InChI component",
        comp.charge
    )))
}

/// Enumerate heuristic-ranked candidate H-count vectors across all mobile-H groups,
/// using per-group chemical-preference sorting and beam combination to avoid exponential blowup.
fn candidate_h_vectors_ranked(comp: &InchiComponentData) -> Result<Vec<Vec<u8>>, ChemError> {
    if comp.mobile_groups.is_empty() {
        return Ok(vec![comp.fixed_h.clone()]);
    }

    let n = comp.heavy_z.len();
    let mut deg = vec![0usize; n];
    let mut adj = vec![Vec::new(); n];
    for &(u, v) in &comp.edges {
        deg[u] += 1;
        deg[v] += 1;
        adj[u].push(v);
        adj[v].push(u);
    }

    // Minimum H requested on each atom by explicit atom-indexed `/i` D/T/H specifiers.
    let mut iso_h_req = vec![0u8; n];
    for (&ai, &dc) in &comp.isotopes.d_counts {
        iso_h_req[ai] = iso_h_req[ai].saturating_add(dc);
    }
    for (&ai, &tc) in &comp.isotopes.t_counts {
        iso_h_req[ai] = iso_h_req[ai].saturating_add(tc);
    }
    for (&ai, &hc) in &comp.isotopes.h_counts {
        iso_h_req[ai] = iso_h_req[ai].saturating_add(hc);
    }

    // Local heuristic cost for adding the k-th mobile H (1-based) to atom `ai` (lower = more eager).
    let local_h_cost = |ai: usize, cur_total_h: u8| -> i32 {
        let z = comp.heavy_z[ai];
        // Strongly reward satisfying explicit atom-indexed isotope D/T/H requirements.
        let iso_bonus = if cur_total_h <= iso_h_req[ai] {
            -100
        } else {
            0
        };
        let base = match z {
            7 => {
                if deg[ai] == 1 {
                    if cur_total_h <= 2 {
                        0
                    } else {
                        100
                    }
                } else if cur_total_h <= 1 {
                    1
                } else {
                    40
                }
            }
            8 => {
                let bonded_to_sp = adj[ai]
                    .iter()
                    .any(|&nb| matches!(comp.heavy_z[nb], 15 | 16));
                let step = if bonded_to_sp { 8 } else { 6 };
                if cur_total_h <= 1 {
                    step
                } else {
                    step + 24
                }
            }
            16 => {
                if cur_total_h <= 1 {
                    7
                } else {
                    31
                }
            }
            6 => {
                if cur_total_h <= 3 {
                    4
                } else {
                    50
                }
            }
            _ => 5 + (cur_total_h as i32) * 10,
        };
        base + iso_bonus
    };

    const MAX_PER_GROUP: usize = 64;
    const MAX_BEAM: usize = 64;
    const MAX_RAW_ENUM: usize = 2048;

    let mut beam: Vec<(i32, Vec<u8>)> = vec![(0, comp.fixed_h.clone())];

    for grp in &comp.mobile_groups {
        let grp_has_iso = grp.atoms.iter().any(|&ai| iso_h_req[ai] > 0);
        // Fast symmetry reduction for symmetric terminal groups without atom-specific `/i` labels.
        if !grp_has_iso && is_symmetric_terminal_mobile_group(comp, grp) {
            let z = comp.heavy_z[grp.atoms[0]];
            let max_v = match z {
                8 | 16 => 2usize,
                7 => 3usize,
                _ => 1usize,
            };
            let max_add = max_v.saturating_sub(1); // deg == 1
            let mut rem = grp.h_count as usize;
            let mut d = vec![0u8; grp.atoms.len()];
            for slot in &mut d {
                let take = rem.min(max_add);
                *slot = take as u8;
                rem -= take;
            }
            if rem != 0 {
                return Err(ChemError::new(
                    "Cannot distribute mobile H onto symmetric terminal group",
                ));
            }
            for (_, vec_h) in &mut beam {
                for (&ai, &dh) in grp.atoms.iter().zip(d.iter()) {
                    vec_h[ai] += dh;
                }
            }
            continue;
        }

        // Order atoms in this group by lowest single-H cost first so best distributions are found
        // immediately even for large mobile-H groups!
        let mut atom_order: Vec<usize> = (0..grp.atoms.len()).collect();
        atom_order.sort_by_key(|&pos| {
            let ai = grp.atoms[pos];
            (local_h_cost(ai, comp.fixed_h[ai] + 1), ai)
        });
        let ordered_atoms: Vec<usize> = atom_order.iter().map(|&pos| grp.atoms[pos]).collect();
        let max_adds: Vec<u8> = ordered_atoms
            .iter()
            .map(|&ai| {
                let max_v: u8 = match comp.heavy_z[ai] {
                    6 => 4,
                    7 => 4,
                    8 => 3,
                    14 | 32 | 50 | 82 => 4,
                    15 | 33 | 51 => 5,
                    16 | 34 | 52 => 6,
                    9 | 17 | 35 | 53 | 85 => 1,
                    2 | 10 | 18 | 36 | 54 | 86 => 0,
                    _ => 2,
                };
                max_v.saturating_sub((deg[ai] + comp.fixed_h[ai] as usize) as u8)
            })
            .collect();

        let mut group_dists: Vec<Vec<u8>> = Vec::new();
        let mut cur_d = vec![0u8; ordered_atoms.len()];
        enumerate_h_dist_preferred(
            0,
            grp.h_count,
            &max_adds,
            &mut cur_d,
            &mut group_dists,
            MAX_RAW_ENUM,
        );
        if group_dists.is_empty() {
            return Err(ChemError::new(
                "Cannot distribute mobile H within allowed atom valences",
            ));
        }

        let mut scored_dists: Vec<(i32, Vec<u8>)> = group_dists
            .into_iter()
            .map(|d| {
                let mut cost = 0i32;
                for (&ai, &dh) in ordered_atoms.iter().zip(d.iter()) {
                    for k in 1..=dh {
                        cost += local_h_cost(ai, comp.fixed_h[ai] + k);
                    }
                }
                (cost, d)
            })
            .collect();
        scored_dists.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
        scored_dists.truncate(MAX_PER_GROUP);

        let mut next_beam: Vec<(i32, Vec<u8>)> = Vec::with_capacity(beam.len().min(MAX_BEAM));
        for (b_cost, cur) in &beam {
            for (d_cost, d) in &scored_dists {
                let mut nv = cur.clone();
                for (&ai, &dh) in ordered_atoms.iter().zip(d.iter()) {
                    nv[ai] += dh;
                }
                next_beam.push((b_cost + d_cost, nv));
            }
        }
        next_beam.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
        next_beam.truncate(MAX_BEAM);
        beam = next_beam;
    }

    Ok(beam.into_iter().map(|(_, v)| v).collect())
}

fn enumerate_h_dist_preferred(
    idx: usize,
    rem: u8,
    max_adds: &[u8],
    cur: &mut [u8],
    out: &mut Vec<Vec<u8>>,
    cap: usize,
) {
    if out.len() >= cap {
        return;
    }
    if idx == max_adds.len() {
        if rem == 0 {
            out.push(cur.to_vec());
        }
        return;
    }
    let hi = rem.min(max_adds[idx]);
    // Try higher counts on earlier (higher-preference) atoms first!
    for take in (0..=hi).rev() {
        cur[idx] = take;
        enumerate_h_dist_preferred(idx + 1, rem - take, max_adds, cur, out, cap);
        if out.len() >= cap {
            return;
        }
    }
}

/// Compute a canonical symmetry signature (via `write_canonical_smiles`) to test whether two valid
/// mobile-H / charge solutions represent the exact same molecule (isomorphic) or distinct tautomers.
fn candidate_solution_signature(
    comp: &InchiComponentData,
    h_vec: &[u8],
    charges: &[i8],
    orders: &[u8],
) -> String {
    let mut mol = Molecule::new();
    for i in 0..comp.heavy_z.len() {
        let mut a = Atom::new(symbol_from_atomic_number(comp.heavy_z[i]));
        a.formal_charge = charges[i];
        a.explicit_hydrogens = Some(h_vec[i]);
        mol.add_atom(a);
    }
    for (ei, &(u, v)) in comp.edges.iter().enumerate() {
        let k = match orders[ei] {
            1 => BondKind::Single,
            2 => BondKind::Double,
            3 => BondKind::Triple,
            _ => BondKind::Single,
        };
        mol.add_bond(u, v, k);
    }
    write_canonical_smiles(&mol)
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
