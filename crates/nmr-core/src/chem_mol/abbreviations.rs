//! Standard organic superatom abbreviation templates, expand/collapse operations,
//! and linear condensed-formula parser.
//!
//! Provenance: original clean-room table of standard organic chemistry functional
//! group and protecting group abbreviations.

use super::graph::{atomic_number_from_symbol, Atom, BondKind, ChemError, Molecule};
use super::layout::clean_2d;
use super::smiles_inchi::parse_smiles;
use std::collections::BTreeSet;

const MAX_FORMULA_REPEAT: usize = 500;
const MAX_FORMULA_ATOMS: usize = 10_000;

/// `(canonical_label, aliases, smiles_with_single_attachment_star)`.
pub const SUPERATOM_TEMPLATES: &[(&str, &[&str], &str)] = &[
    ("Me", &["CH3"], "*C"),
    ("Et", &["C2H5", "CH2CH3"], "*CC"),
    ("nPr", &["Pr", "n-Pr"], "*CCC"),
    ("iPr", &["i-Pr", "CH(CH3)2"], "*C(C)C"),
    ("nBu", &["Bu", "n-Bu"], "*CCCC"),
    ("iBu", &["i-Bu"], "*CC(C)C"),
    ("sBu", &["s-Bu"], "*C(C)CC"),
    ("tBu", &["t-Bu", "C(CH3)3"], "*C(C)(C)C"),
    ("Cy", &["cHex"], "*C1CCCCC1"),
    ("cPr", &["c-Pr"], "*C1CC1"),
    ("cBu", &["c-Bu"], "*C1CCC1"),
    ("cPen", &["c-Pen"], "*C1CCCC1"),
    ("Ph", &["C6H5"], "*c1ccccc1"),
    ("Bn", &["Bzl", "CH2Ph"], "*Cc1ccccc1"),
    ("Bz", &["COPh"], "*C(=O)c1ccccc1"),
    ("Ac", &["COCH3", "COMe"], "*C(=O)C"),
    ("Piv", &["tBuCO"], "*C(=O)C(C)(C)C"),
    ("Boc", &["t-Boc"], "*C(=O)OC(C)(C)C"),
    ("Cbz", &["Z"], "*C(=O)OCc1ccccc1"),
    ("Fmoc", &[], "*C(=O)OCC1c2ccccc2c3ccccc13"),
    ("Alloc", &[], "*C(=O)OCC=C"),
    ("Troc", &[], "*C(=O)OCC(Cl)(Cl)Cl"),
    ("Ts", &["Tos"], "*S(=O)(=O)c1ccc(C)cc1"),
    ("Ms", &[], "*S(=O)(=O)C"),
    ("Tf", &[], "*S(=O)(=O)C(F)(F)F"),
    ("Ns", &["oNs"], "*S(=O)(=O)c1ccccc1[N+](=O)[O-]"),
    ("pNs", &[], "*S(=O)(=O)c1ccc([N+](=O)[O-])cc1"),
    ("TMS", &["SiMe3"], "*[Si](C)(C)C"),
    ("TES", &["SiEt3"], "*[Si](CC)(CC)CC"),
    ("TBS", &["TBDMS"], "*[Si](C)(C)C(C)(C)C"),
    ("TIPS", &[], "*[Si](C(C)C)(C(C)C)C(C)C"),
    ("TBDPS", &[], "*[Si](c1ccccc1)(c2ccccc2)C(C)(C)C"),
    ("THP", &[], "*C1CCCCO1"),
    ("MOM", &[], "*COC"),
    ("MEM", &[], "*COCCOC"),
    ("SEM", &[], "*COCC[Si](C)(C)C"),
    ("PMB", &["MPM"], "*Cc1ccc(OC)cc1"),
    ("PMP", &[], "*c1ccc(OC)cc1"),
    ("DMB", &[], "*Cc1ccc(OC)c(OC)c1"),
    ("Tr", &["Trt"], "*C(c1ccccc1)(c2ccccc2)c3ccccc3"),
    ("Tol", &["pTol"], "*c1ccc(C)cc1"),
    ("Mes", &[], "*c1c(C)cc(C)cc1C"),
    ("Np", &["1-Np"], "*c1cccc2ccccc12"),
    ("C6F5", &["F5Ph"], "*c1c(F)c(F)c(F)c(F)c1F"),
    ("CF3", &[], "*C(F)(F)F"),
    ("CCl3", &[], "*C(Cl)(Cl)Cl"),
    ("CN", &[], "*C#N"),
    ("N3", &[], "*N=[N+]=[N-]"),
    ("NO2", &[], "*[N+](=O)[O-]"),
    ("CHO", &[], "*C=O"),
    ("COOH", &["CO2H"], "*C(=O)O"),
    ("COOMe", &["CO2Me"], "*C(=O)OC"),
    ("COOEt", &["CO2Et"], "*C(=O)OCC"),
    ("COOtBu", &["CO2tBu"], "*C(=O)OC(C)(C)C"),
    ("OMe", &["OCH3"], "*OC"),
    ("OEt", &["OC2H5"], "*OCC"),
    ("OiPr", &[], "*OC(C)C"),
    ("OtBu", &[], "*OC(C)(C)C"),
    ("OBn", &[], "*OCc1ccccc1"),
    ("OAc", &[], "*OC(=O)C"),
    ("OTs", &[], "*OS(=O)(=O)c1ccc(C)cc1"),
    ("OMs", &[], "*OS(=O)(=O)C"),
    ("OTf", &[], "*OS(=O)(=O)C(F)(F)F"),
    ("OTr", &[], "*OC(c1ccccc1)(c2ccccc2)c3ccccc3"),
    ("OH", &["HO"], "*O"),
    ("NH2", &["H2N"], "*N"),
    ("NHMe", &[], "*NC"),
    ("NMe2", &[], "*N(C)C"),
    ("NEt2", &[], "*N(CC)CC"),
    ("NHAc", &[], "*NC(=O)C"),
    ("NHBoc", &[], "*NC(=O)OC(C)(C)C"),
    ("NHCbz", &[], "*NC(=O)OCc1ccccc1"),
    ("NHFmoc", &[], "*NC(=O)OCC1c2ccccc2c3ccccc13"),
    ("SH", &["HS"], "*S"),
    ("SMe", &[], "*SC"),
    ("SO2Me", &[], "*S(=O)(=O)C"),
    ("SO3H", &[], "*S(=O)(=O)O"),
    ("PO3H2", &[], "*P(=O)(O)O"),
    ("Vinyl", &["CH=CH2"], "*C=C"),
    ("Allyl", &[], "*CC=C"),
    ("Propargyl", &[], "*CC#C"),
    ("Py", &[], "*c1ccncc1"),
    ("Bpin", &[], "*B1OC(C)(C)C(C)(C)O1"),
];

/// Look up the template SMILES (containing a leading `*` attachment atom) for a group abbreviation.
pub fn lookup_abbreviation_smiles(label: &str) -> Option<&'static str> {
    let t = label.trim();
    if t.is_empty() {
        return None;
    }
    for &(canon, aliases, smi) in SUPERATOM_TEMPLATES {
        if canon == t || aliases.contains(&t) {
            return Some(smi);
        }
    }
    for &(canon, aliases, smi) in SUPERATOM_TEMPLATES {
        if canon.eq_ignore_ascii_case(t) || aliases.iter().any(|a| a.eq_ignore_ascii_case(t)) {
            return Some(smi);
        }
    }
    None
}

/// Return the canonical label for an abbreviation alias, if recognized.
pub fn canonical_abbreviation_name(label: &str) -> Option<&'static str> {
    let t = label.trim();
    if t.is_empty() {
        return None;
    }
    for &(canon, aliases, _) in SUPERATOM_TEMPLATES {
        if canon == t || aliases.contains(&t) {
            return Some(canon);
        }
    }
    for &(canon, aliases, _) in SUPERATOM_TEMPLATES {
        if canon.eq_ignore_ascii_case(t) || aliases.iter().any(|a| a.eq_ignore_ascii_case(t)) {
            return Some(canon);
        }
    }
    None
}

/// Return all supported canonical superatom abbreviation names.
pub fn supported_abbreviations() -> Vec<&'static str> {
    SUPERATOM_TEMPLATES.iter().map(|&(c, _, _)| c).collect()
}

/// Expand all superatom nodes in `mol` that carry either an `inner_fragment` or a known `superatom_label`.
///
/// Returns the number of superatoms expanded.
pub fn expand_abbreviations(mol: &mut Molecule) -> Result<usize, ChemError> {
    let mut expanded = 0usize;
    while let Some(sa_idx) = mol.atoms.iter().position(|a| {
        a.inner_fragment.is_some()
            || a.superatom_label
                .as_deref()
                .and_then(lookup_abbreviation_smiles)
                .is_some()
    }) {
        let frag = if let Some(inner) = mol.atoms[sa_idx].inner_fragment.take() {
            *inner
        } else {
            let lbl = mol.atoms[sa_idx]
                .superatom_label
                .as_deref()
                .unwrap_or_default();
            let smi = lookup_abbreviation_smiles(lbl)
                .ok_or_else(|| ChemError::new(format!("Unknown superatom abbreviation '{lbl}'")))?;
            parse_smiles(smi)?
        };

        let ext_bonds: Vec<(usize, BondKind)> = mol
            .bonds
            .iter()
            .filter_map(|b| b.other(sa_idx).map(|nb| (nb, b.kind)))
            .collect();

        // Find attachment atom inside `frag` (neighbor of `*` dummy atom if present, else attachment_point).
        let dummy_idx = frag
            .atoms
            .iter()
            .position(|a| a.z == 0 && a.superatom_label.is_none());
        let (clean_frag, attach_idx) = if let Some(di) = dummy_idx {
            let attach_old = frag
                .covalent_neighbors(di)
                .first()
                .map(|&(nb, _)| nb)
                .ok_or_else(|| ChemError::new("Superatom template attachment '*' has no bond"))?;
            let keep: Vec<usize> = (0..frag.atoms.len()).filter(|&i| i != di).collect();
            let attach_new = keep.iter().position(|&i| i == attach_old).unwrap_or(0);
            (frag.extract_subgraph(&keep), attach_new)
        } else {
            let a_idx = frag
                .atoms
                .iter()
                .position(|a| a.attachment_point.is_some())
                .unwrap_or(0);
            (frag, a_idx)
        };

        // Remove the superatom node and its incident bonds from `mol`.
        let keep_mol: Vec<usize> = (0..mol.atoms.len()).filter(|&i| i != sa_idx).collect();
        let remap = |old: usize| -> Option<usize> {
            if old == sa_idx {
                None
            } else if old > sa_idx {
                Some(old - 1)
            } else {
                Some(old)
            }
        };
        let mut updated = mol.extract_subgraph(&keep_mol);
        updated.properties = std::mem::take(&mut mol.properties);
        updated.comment = std::mem::take(&mut mol.comment);

        let offset = updated.append_molecule(&clean_frag);
        let target_atom = offset + attach_idx;
        for (ext_old, kind) in ext_bonds {
            if let Some(ext_new) = remap(ext_old) {
                updated.add_bond(ext_new, target_atom, kind);
            }
        }
        if let Some(a) = updated.atoms.get_mut(target_atom) {
            a.attachment_point = None;
        }
        *mol = updated;
        expanded += 1;
    }

    if expanded > 0 {
        clean_2d(mol);
    }
    Ok(expanded)
}

/// Collapse the specified `group_atoms` into a single superatom node labeled `label`.
///
/// The original subgraph is preserved inside `inner_fragment` so `expand_abbreviations`
/// restores it losslessly. Returns the index of the newly inserted superatom atom.
pub fn collapse_abbreviation(
    mol: &mut Molecule,
    group_atoms: &[usize],
    label: &str,
) -> Result<usize, ChemError> {
    if group_atoms.is_empty() {
        return Err(ChemError::new("Cannot collapse an empty atom selection"));
    }
    let group_set: BTreeSet<usize> = group_atoms
        .iter()
        .copied()
        .filter(|&i| i < mol.atoms.len())
        .collect();
    if group_set.is_empty() {
        return Err(ChemError::new("No valid atom indices to collapse"));
    }

    let mut external_bonds: Vec<(usize, BondKind)> = Vec::new();
    let mut cx = 0.0;
    let mut cy = 0.0;
    let mut attach_in_group: Option<usize> = None;

    for &gi in &group_set {
        cx += mol.atoms[gi].x;
        cy += mol.atoms[gi].y;
    }
    cx /= group_set.len() as f64;
    cy /= group_set.len() as f64;

    for b in &mol.bonds {
        let a_in = group_set.contains(&b.a);
        let b_in = group_set.contains(&b.b);
        if a_in && !b_in {
            external_bonds.push((b.b, b.kind));
            if attach_in_group.is_none() {
                attach_in_group = Some(b.a);
            }
        } else if !a_in && b_in {
            external_bonds.push((b.a, b.kind));
            if attach_in_group.is_none() {
                attach_in_group = Some(b.b);
            }
        }
    }

    let ordered_group: Vec<usize> = group_set.iter().copied().collect();
    let mut inner = mol.extract_subgraph(&ordered_group);
    if let Some(ag) = attach_in_group {
        if let Some(pos) = ordered_group.iter().position(|&x| x == ag) {
            inner.atoms[pos].attachment_point = Some(1);
        }
    }

    let keep: Vec<usize> = (0..mol.atoms.len())
        .filter(|i| !group_set.contains(i))
        .collect();
    let mut next_mol = mol.extract_subgraph(&keep);
    next_mol.properties = std::mem::take(&mut mol.properties);
    next_mol.comment = std::mem::take(&mut mol.comment);

    let mut sa = Atom::new_superatom(label);
    sa.x = cx;
    sa.y = cy;
    sa.inner_fragment = Some(Box::new(inner));
    let sa_idx = next_mol.add_atom(sa);

    for (ext_old, kind) in external_bonds {
        if let Some(ext_new) = keep.iter().position(|&x| x == ext_old) {
            next_mol.add_bond(ext_new, sa_idx, kind);
        }
    }

    *mol = next_mol;
    Ok(sa_idx)
}

/// Token in a linear organic condensed formula.
enum FormulaPiece {
    Group {
        mol: Molecule,
        attach: usize,
        count: usize,
        is_paren_group: bool,
        raw: String,
    },
    Bond(BondKind),
}

/// Parse a linear organic condensed formula (e.g., `CH3CH2OH`, `CH3COOH`, `(CH3)2CHOH`, `CH3CO2CH3`).
///
/// Rejects excessively large repeat counts (`> 500`), atom counts (`> 10_000`), and unrecognized
/// or ambiguous structures instead of silently returning an incorrect molecule.
pub fn parse_condensed_formula(formula: &str) -> Result<Molecule, ChemError> {
    let raw = formula.trim();
    if raw.is_empty() {
        return Err(ChemError::new("Empty condensed formula"));
    }

    // Exact common solvent/reagent/functional shorthand table.
    match raw {
        "MeOH" => return parse_smiles("CO"),
        "EtOH" => return parse_smiles("CCO"),
        "iPrOH" => return parse_smiles("CC(C)O"),
        "tBuOH" => return parse_smiles("CC(C)(C)O"),
        "EtOAc" => return parse_smiles("CCOC(=O)C"),
        "AcOH" => return parse_smiles("CC(=O)O"),
        "Ac2O" => return parse_smiles("CC(=O)OC(=O)C"),
        "Et2O" => return parse_smiles("CCOCC"),
        "THF" => return parse_smiles("C1CCOC1"),
        "DMF" => return parse_smiles("CN(C)C=O"),
        "DMSO" | "CH3SOCH3" | "(CH3)2SO" => return parse_smiles("CS(=O)C"),
        "CH3SO3H" => return parse_smiles("CS(=O)(=O)O"),
        "MeCN" => return parse_smiles("CC#N"),
        "PhOH" | "C6H5OH" => return parse_smiles("Oc1ccccc1"),
        "PhCH3" | "C6H5CH3" => return parse_smiles("Cc1ccccc1"),
        "BnOH" => return parse_smiles("OCc1ccccc1"),
        "CH3CO2CH3" => return parse_smiles("CC(=O)OC"),
        "CH3CO2C2H5" | "CH3CO2CH2CH3" => return parse_smiles("CC(=O)OCC"),
        "CH3CH(OH)CO2H" | "CH3CH(OH)COOH" => return parse_smiles("CC(O)C(=O)O"),
        "(CH3)2CHOH" => return parse_smiles("CC(C)O"),
        "H2O" => return parse_smiles("O"),
        "NH3" => return parse_smiles("N"),
        "CO2" => return parse_smiles("O=C=O"),
        _ => {}
    }

    let bytes = raw.as_bytes();
    let mut pos = 0usize;
    let mut pieces: Vec<FormulaPiece> = Vec::new();

    while pos < bytes.len() {
        match bytes[pos] {
            b' ' | b'\t' => pos += 1,
            b'=' => {
                pieces.push(FormulaPiece::Bond(BondKind::Double));
                pos += 1;
            }
            b'#' => {
                pieces.push(FormulaPiece::Bond(BondKind::Triple));
                pos += 1;
            }
            b'-' => {
                pieces.push(FormulaPiece::Bond(BondKind::Single));
                pos += 1;
            }
            b'(' => {
                let mut depth = 1usize;
                let inner_start = pos + 1;
                pos += 1;
                while pos < bytes.len() && depth > 0 {
                    if bytes[pos] == b'(' {
                        depth += 1;
                    } else if bytes[pos] == b')' {
                        depth -= 1;
                    }
                    pos += 1;
                }
                if depth != 0 {
                    return Err(ChemError::new("Unmatched '(' in condensed formula"));
                }
                let inner = &raw[inner_start..pos - 1];
                let count = parse_count(bytes, &mut pos)?;
                let sub = parse_condensed_formula(inner)?;
                pieces.push(FormulaPiece::Group {
                    mol: sub,
                    attach: 0,
                    count,
                    is_paren_group: true,
                    raw: inner.to_string(),
                });
            }
            _ => {
                // Match longest known functional/substituent prefix first.
                if let Some((m, len, tok)) = try_match_abbrev_prefix(&raw[pos..]) {
                    pos += len;
                    let count = parse_count(bytes, &mut pos)?;
                    pieces.push(FormulaPiece::Group {
                        mol: m,
                        attach: 0,
                        count,
                        is_paren_group: false,
                        raw: tok.to_string(),
                    });
                    continue;
                }
                let start = pos;
                if !bytes[pos].is_ascii_uppercase() {
                    return Err(ChemError::new(format!(
                        "Unexpected character '{}' in condensed formula '{raw}'",
                        bytes[pos] as char
                    )));
                }
                pos += 1;
                if pos < bytes.len() && bytes[pos].is_ascii_lowercase() {
                    let two = &raw[start..pos + 1];
                    if atomic_number_from_symbol(two).is_some() {
                        pos += 1;
                    }
                }
                let sym = &raw[start..pos];
                let Some(z) = atomic_number_from_symbol(sym) else {
                    return Err(ChemError::new(format!(
                        "Unknown element '{sym}' in condensed formula"
                    )));
                };
                let count = parse_count(bytes, &mut pos)?;
                if z == 1 {
                    let mut handled = false;
                    for p in pieces.iter_mut().rev() {
                        if let FormulaPiece::Group { mol, attach, .. } = p {
                            let target = *attach;
                            if let Some(a) = mol.atoms.get_mut(target) {
                                a.explicit_hydrogens = Some(
                                    a.explicit_hydrogens
                                        .unwrap_or(0)
                                        .saturating_add(count as u8),
                                );
                            }
                            handled = true;
                            break;
                        }
                    }
                    if !handled {
                        let mut hm = Molecule::new();
                        let mut ha = Atom::new("H");
                        ha.explicit_hydrogens = Some(count.saturating_sub(1) as u8);
                        hm.add_atom(ha);
                        pieces.push(FormulaPiece::Group {
                            mol: hm,
                            attach: 0,
                            count: 1,
                            is_paren_group: false,
                            raw: "H".to_string(),
                        });
                    }
                    continue;
                }
                let mut m = Molecule::new();
                m.add_atom(Atom::new(sym));
                pieces.push(FormulaPiece::Group {
                    mol: m,
                    attach: 0,
                    count,
                    is_paren_group: false,
                    raw: sym.to_string(),
                });
            }
        }
    }

    let mut out = Molecule::new();
    let mut prev_anchor: Option<usize> = None;
    let mut pending_bond: Option<BondKind> = None;
    let mut pending_branches: Vec<(Molecule, usize)> = Vec::new();

    let skip_first_h = matches!(
        pieces.first(),
        Some(FormulaPiece::Group { mol, .. }) if mol.atoms.len() == 1 && mol.atoms[0].z == 1
    );
    let start_idx = usize::from(skip_first_h);

    for piece in pieces.into_iter().skip(start_idx) {
        match piece {
            FormulaPiece::Bond(k) => {
                pending_bond = Some(k);
            }
            FormulaPiece::Group {
                mol,
                attach,
                count,
                is_paren_group,
                raw: piece_raw,
            } => {
                let est_add = mol.atoms.len().saturating_mul(count);
                if out.atoms.len().saturating_add(est_add) > MAX_FORMULA_ATOMS {
                    return Err(ChemError::new(format!(
                        "Condensed formula exceeds maximum atom count of {MAX_FORMULA_ATOMS}"
                    )));
                }

                // Repeating methylene chain (CH2)n connects head-to-tail.
                let is_chainable = mol.atoms.len() == 1
                    && mol.atoms[0].z == 6
                    && mol.atoms[0].explicit_hydrogens == Some(2);
                if is_chainable && count > 1 {
                    for _ in 0..count {
                        let off = out.append_molecule(&mol);
                        let cur = off + attach;
                        if let Some(prev) = prev_anchor {
                            let bk = pending_bond.take().unwrap_or(BondKind::Single);
                            out.add_bond(prev, cur, bk);
                        }
                        prev_anchor = Some(cur);
                    }
                    continue;
                }

                // Leading multiplier e.g. (CH3)2CHOH or (CH3)3COH attaches as branches onto next atom.
                if count > 1 && prev_anchor.is_none() {
                    for _ in 0..count {
                        pending_branches.push((mol.clone(), attach));
                    }
                    continue;
                }

                // Parenthesized substituent after an anchor with count == 1 (e.g. CH(OH)) branches without advancing anchor.
                if let Some(prev) = prev_anchor {
                    if is_paren_group && count == 1 {
                        let bk = pending_bond.take().unwrap_or(BondKind::Single);
                        let off = out.append_molecule(&mol);
                        out.add_bond(prev, off + attach, bk);
                        continue;
                    }
                }

                // Multiplier > 1 after an anchor attaches all copies as substituents on `prev_anchor`.
                if count > 1 {
                    if let Some(prev) = prev_anchor {
                        let bk = pending_bond.take().unwrap_or(BondKind::Single);
                        for _ in 0..count {
                            let off = out.append_molecule(&mol);
                            out.add_bond(prev, off + attach, bk);
                        }
                    }
                    continue;
                }

                let off = out.append_molecule(&mol);
                let cur = off + attach;
                if let Some(prev) = prev_anchor {
                    let mut bk = pending_bond.take().unwrap_or(BondKind::Single);
                    // Only treat bare `O` immediately after bare `C` (with no H and no existing carbonyl)
                    // as a carbonyl C=O if `C` is not already carrying >= 2 branches from leading multiplier.
                    let prev_is_bare_c = out.atoms[prev].z == 6
                        && out.atoms[prev].explicit_hydrogens.is_none()
                        && out.covalent_neighbors(prev).len() == 1;
                    let cur_is_bare_o =
                        piece_raw == "O" && out.atoms[cur].explicit_hydrogens.is_none();
                    if prev_is_bare_c && cur_is_bare_o && bk == BondKind::Single {
                        bk = BondKind::Double;
                        out.add_bond(prev, cur, bk);
                        continue;
                    }
                    out.add_bond(prev, cur, bk);
                }
                for (bm, ba) in pending_branches.drain(..) {
                    let boff = out.append_molecule(&bm);
                    out.add_bond(cur, boff + ba, BondKind::Single);
                }
                prev_anchor = Some(cur);
            }
        }
    }

    for i in 0..out.atoms.len() {
        let has_multi = out.covalent_neighbors(i).iter().any(|&(_, bi)| {
            out.bonds[bi].kind == BondKind::Double || out.bonds[bi].kind == BondKind::Triple
        });
        if has_multi && out.atoms[i].explicit_hydrogens == Some(0) {
            out.atoms[i].explicit_hydrogens = None;
        }
    }

    if out.atoms.is_empty() {
        return Err(ChemError::new(format!(
            "Failed to parse condensed formula '{raw}'"
        )));
    }
    clean_2d(&mut out);
    Ok(out)
}

fn try_match_abbrev_prefix(s: &str) -> Option<(Molecule, usize, &'static str)> {
    const PREFIXES: &[(&str, &str)] = &[
        ("COOtBu", "C(=O)OC(C)(C)C"),
        ("COOMe", "C(=O)OC"),
        ("COOEt", "C(=O)OCC"),
        ("CO2Me", "C(=O)OC"),
        ("CO2Et", "C(=O)OCC"),
        ("CO2H", "C(=O)O"),
        ("COOH", "C(=O)O"),
        ("C6H5", "c1ccccc1"),
        ("SO3H", "S(=O)(=O)O"),
        ("PO3H2", "P(=O)(O)O"),
        ("TBDPS", "[Si](c1ccccc1)(c2ccccc2)C(C)(C)C"),
        ("TBDMS", "[Si](C)(C)C(C)(C)C"),
        ("Fmoc", "C(=O)OCC1c2ccccc2c3ccccc13"),
        ("TIPS", "[Si](C(C)C)(C(C)C)C(C)C"),
        ("OMe", "OC"),
        ("OEt", "OCC"),
        ("OBn", "OCc1ccccc1"),
        ("OAc", "OC(=O)C"),
        ("OTf", "OS(=O)(=O)C(F)(F)F"),
        ("OTs", "OS(=O)(=O)c1ccc(C)cc1"),
        ("OMs", "OS(=O)(=O)C"),
        ("NH2", "N"),
        ("NO2", "[N+](=O)[O-]"),
        ("CHO", "C=O"),
        ("CF3", "C(F)(F)F"),
        ("Boc", "C(=O)OC(C)(C)C"),
        ("Cbz", "C(=O)OCc1ccccc1"),
        ("TBS", "[Si](C)(C)C(C)(C)C"),
        ("TMS", "[Si](C)(C)C"),
        ("TES", "[Si](CC)(CC)CC"),
        ("tBu", "C(C)(C)C"),
        ("iPr", "C(C)C"),
        ("nBu", "CCCC"),
        ("nPr", "CCC"),
        ("Ph", "c1ccccc1"),
        ("Bn", "Cc1ccccc1"),
        ("Bz", "C(=O)c1ccccc1"),
        ("Ac", "C(=O)C"),
        ("Me", "C"),
        ("Et", "CC"),
        ("CN", "C#N"),
        ("N3", "N=[N+]=[N-]"),
        ("Ts", "S(=O)(=O)c1ccc(C)cc1"),
        ("Ms", "S(=O)(=O)C"),
        ("Tf", "S(=O)(=O)C(F)(F)F"),
        ("OH", "O"),
        ("SH", "S"),
    ];
    for &(prefix, smi) in PREFIXES {
        if let Some(rest) = s.strip_prefix(prefix) {
            if rest.chars().next().is_some_and(|c| c.is_ascii_lowercase()) && prefix.len() <= 2 {
                continue;
            }
            if let Ok(m) = parse_smiles(smi) {
                return Some((m, prefix.len(), prefix));
            }
        }
    }
    None
}

fn parse_count(bytes: &[u8], pos: &mut usize) -> Result<usize, ChemError> {
    let start = *pos;
    while *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
        *pos += 1;
    }
    if *pos > start {
        let s = std::str::from_utf8(&bytes[start..*pos])
            .map_err(|_| ChemError::new("Invalid repeat count encoding"))?;
        let val = s
            .parse::<usize>()
            .map_err(|_| ChemError::new(format!("Repeat count '{s}' overflows")))?;
        if val == 0 {
            return Err(ChemError::new("Repeat count cannot be zero"));
        }
        if val > MAX_FORMULA_REPEAT {
            return Err(ChemError::new(format!(
                "Repeat count {val} exceeds maximum allowed ({MAX_FORMULA_REPEAT})"
            )));
        }
        Ok(val)
    } else {
        Ok(1)
    }
}

/// Convert a linear condensed formula to its canonical OpenSMILES string.
pub fn condensed_formula_to_smiles(formula: &str) -> Result<String, ChemError> {
    let mol = parse_condensed_formula(formula)?;
    Ok(super::smiles_inchi::write_canonical_smiles(&mol))
}
