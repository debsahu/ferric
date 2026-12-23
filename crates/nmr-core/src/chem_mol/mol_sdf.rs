//! CTfile V2000/V3000 `MOL` and `SDF` reader and writer.
//!
//! Provenance: public CTfile Formats Specification, Dalby et al.,
//! *J. Chem. Inf. Comput. Sci.* 1992, 32, 244–255.

use super::graph::{
    atomic_number_from_symbol, symbol_from_atomic_number, Atom, BondKind, ChemError,
    DoubleBondGeometry, Molecule, Radical,
};
use super::stereo::{is_double_bond_stereogenic, kekulize};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// A single structure-data record inside an SDF file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SdfRecord {
    pub molecule: Molecule,
    pub properties: BTreeMap<String, String>,
}

impl SdfRecord {
    pub fn new(mut molecule: Molecule, properties: BTreeMap<String, String>) -> Self {
        for (k, v) in &properties {
            molecule.properties.insert(k.clone(), v.clone());
        }
        Self {
            molecule,
            properties,
        }
    }
}

/// Locate the counts line index in a MOL block, tolerating:
/// - standard 3-line header (counts on line 3),
/// - 1 leading blank line before the header (counts on line 4),
/// - 2-line CDK-style header (counts on line 2).
fn locate_counts_line(lines: &[&str]) -> Result<(usize, String, String), ChemError> {
    if lines.len() < 3 {
        return Err(ChemError::new(
            "MOL block has fewer than 3 header/counts lines",
        ));
    }
    // First check standard index 3, then 4 (leading blank line), then 2 (2-line header).
    for &idx in &[3usize, 4usize, 2usize] {
        if let Some(&line) = lines.get(idx) {
            if line.contains("V3000") || line.contains("V2000") {
                let name = if idx == 4 && lines[0].trim().is_empty() {
                    lines[1].trim().to_string()
                } else if idx >= 1 {
                    lines[0].trim().to_string()
                } else {
                    String::new()
                };
                let comment = if idx >= 2 {
                    lines[idx - 1].trim().to_string()
                } else {
                    String::new()
                };
                return Ok((idx, name, comment));
            }
        }
    }
    // Fallback: line 3 if it parses as two integer counts.
    if let Some(&line) = lines.get(3) {
        if parse_fixed_usize(line, 0, 3).is_some() && parse_fixed_usize(line, 3, 6).is_some() {
            return Ok((3, lines[0].trim().to_string(), lines[2].trim().to_string()));
        }
    }
    Err(ChemError::new(
        "Could not locate valid V2000/V3000 counts line",
    ))
}

/// Parse a CTfile V2000 or V3000 MOL block into a `Molecule`.
pub fn read_mol(mol_text: &str) -> Result<Molecule, ChemError> {
    let lines: Vec<&str> = mol_text.lines().collect();
    let (counts_idx, name, comment) = locate_counts_line(&lines)?;
    let counts_line = lines[counts_idx];

    if counts_line.contains("V3000") {
        read_mol_v3000(&name, &comment, &lines[counts_idx + 1..])
    } else {
        read_mol_v2000(&name, &comment, counts_line, &lines[counts_idx + 1..])
    }
}

fn parse_fixed_usize(line: &str, start: usize, end: usize) -> Option<usize> {
    line.get(start..end)?.trim().parse::<usize>().ok()
}

fn parse_fixed_i32(line: &str, start: usize, end: usize) -> Option<i32> {
    line.get(start..end)?.trim().parse::<i32>().ok()
}

fn parse_fixed_f64(line: &str, start: usize, end: usize) -> Option<f64> {
    line.get(start..end)?.trim().parse::<f64>().ok()
}

fn validate_mol_element(sym: &str) -> Result<Atom, ChemError> {
    let s = sym.trim();
    if s == "*" || s == "R" || s == "R#" {
        return Ok(Atom::new("*"));
    }
    if s == "D" {
        return Ok(Atom::new("D"));
    }
    if s == "T" {
        return Ok(Atom::new("T"));
    }
    if atomic_number_from_symbol(s).is_some() {
        Ok(Atom::new(s))
    } else {
        Err(ChemError::new(format!(
            "Unknown or invalid element symbol '{s}' in MOL block"
        )))
    }
}

fn v2000_charge_from_code(code: i32) -> (i8, Radical) {
    match code {
        1 => (3, Radical::None),
        2 => (2, Radical::None),
        3 => (1, Radical::None),
        4 => (0, Radical::Doublet),
        5 => (-1, Radical::None),
        6 => (-2, Radical::None),
        7 => (-3, Radical::None),
        _ => (0, Radical::None),
    }
}

fn v2000_charge_to_code(charge: i8, radical: Radical) -> i32 {
    if radical == Radical::Doublet && charge == 0 {
        return 4;
    }
    match charge {
        3 => 1,
        2 => 2,
        1 => 3,
        -1 => 5,
        -2 => 6,
        -3 => 7,
        _ => 0,
    }
}

fn read_mol_v2000(
    name: &str,
    comment: &str,
    counts_line: &str,
    body: &[&str],
) -> Result<Molecule, ChemError> {
    let (n_atoms, n_bonds) = if let (Some(na), Some(nb)) = (
        parse_fixed_usize(counts_line, 0, 3),
        parse_fixed_usize(counts_line, 3, 6),
    ) {
        (na, nb)
    } else {
        let mut ws = counts_line.split_whitespace();
        let na = ws
            .next()
            .and_then(|s| s.parse::<usize>().ok())
            .ok_or_else(|| ChemError::new("Invalid V2000 atom count"))?;
        let nb = ws
            .next()
            .and_then(|s| s.parse::<usize>().ok())
            .ok_or_else(|| ChemError::new("Invalid V2000 bond count"))?;
        (na, nb)
    };

    if body.len() < n_atoms + n_bonds {
        return Err(ChemError::new("Truncated V2000 atom or bond block"));
    }

    let mut mol = Molecule::with_name(name.to_string());
    mol.comment = comment.to_string();

    for line in &body[..n_atoms] {
        let (x, y, z, sym, mass_diff, chg_code, val_code) = if line.len() >= 34 {
            let x = parse_fixed_f64(line, 0, 10)
                .ok_or_else(|| ChemError::new("Invalid V2000 atom x coordinate"))?;
            let y = parse_fixed_f64(line, 10, 20)
                .ok_or_else(|| ChemError::new("Invalid V2000 atom y coordinate"))?;
            let z = parse_fixed_f64(line, 20, 30)
                .ok_or_else(|| ChemError::new("Invalid V2000 atom z coordinate"))?;
            let sym = line.get(31..34).unwrap_or("").trim().to_string();
            let md = parse_fixed_i32(line, 34, 36).unwrap_or(0);
            let cc = parse_fixed_i32(line, 36, 39).unwrap_or(0);
            let vc = parse_fixed_i32(line, 48, 51).unwrap_or(0);
            (x, y, z, sym, md, cc, vc)
        } else {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() < 4 {
                return Err(ChemError::new("Malformed V2000 atom line"));
            }
            let x = parts[0]
                .parse::<f64>()
                .map_err(|_| ChemError::new("Invalid V2000 atom x coordinate"))?;
            let y = parts[1]
                .parse::<f64>()
                .map_err(|_| ChemError::new("Invalid V2000 atom y coordinate"))?;
            let z = parts[2]
                .parse::<f64>()
                .map_err(|_| ChemError::new("Invalid V2000 atom z coordinate"))?;
            let sym = parts[3].to_string();
            let md = parts
                .get(4)
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or(0);
            let cc = parts
                .get(5)
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or(0);
            let vc = parts
                .get(9)
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or(0);
            (x, y, z, sym, md, cc, vc)
        };

        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            return Err(ChemError::new(
                "Non-finite (NaN/inf) coordinate in V2000 MOL",
            ));
        }

        let mut atom = validate_mol_element(&sym)?;
        atom.x = x;
        atom.y = y;
        if z.abs() > 1e-6 {
            atom.z_coord = Some(z);
        }
        let (fc, rad) = v2000_charge_from_code(chg_code);
        atom.formal_charge = fc;
        atom.radical = rad;
        if val_code == 15 {
            atom.explicit_valence = Some(0);
        } else if (1..=14).contains(&val_code) {
            atom.explicit_valence = Some(val_code as u8);
        }
        if mass_diff != 0 && atom.z > 0 {
            let base = atom.mass_number() as i32;
            let iso = (base + mass_diff).max(1) as u16;
            atom.isotope = Some(iso);
        }
        mol.add_atom(atom);
    }

    let mut seen_bonds: BTreeSet<(usize, usize)> = BTreeSet::new();
    for line in &body[n_atoms..n_atoms + n_bonds] {
        let (a1, b1, btype, stereo) = if line.len() >= 9 {
            let a = parse_fixed_usize(line, 0, 3)
                .ok_or_else(|| ChemError::new("Invalid V2000 bond first atom"))?;
            let b = parse_fixed_usize(line, 3, 6)
                .ok_or_else(|| ChemError::new("Invalid V2000 bond second atom"))?;
            let t = parse_fixed_i32(line, 6, 9)
                .ok_or_else(|| ChemError::new("Invalid V2000 bond type"))?;
            let st = parse_fixed_i32(line, 9, 12).unwrap_or(0);
            (a, b, t, st)
        } else {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() < 3 {
                return Err(ChemError::new("Malformed V2000 bond line"));
            }
            let a = parts[0]
                .parse::<usize>()
                .map_err(|_| ChemError::new("Invalid V2000 bond first atom"))?;
            let b = parts[1]
                .parse::<usize>()
                .map_err(|_| ChemError::new("Invalid V2000 bond second atom"))?;
            let t = parts[2]
                .parse::<i32>()
                .map_err(|_| ChemError::new("Invalid V2000 bond type"))?;
            let st = parts
                .get(3)
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or(0);
            (a, b, t, st)
        };
        if a1 == 0 || b1 == 0 || a1 > mol.atoms.len() || b1 > mol.atoms.len() {
            return Err(ChemError::new("V2000 bond atom index out of bounds"));
        }
        if a1 == b1 {
            return Err(ChemError::new("V2000 self-bond is invalid"));
        }
        let u = a1 - 1;
        let v = b1 - 1;
        if !seen_bonds.insert((u.min(v), u.max(v))) {
            return Err(ChemError::new(format!(
                "Duplicate V2000 bond between atoms {a1} and {b1}"
            )));
        }
        let mut kind = match btype {
            1 => BondKind::Single,
            2 => BondKind::Double,
            3 => BondKind::Triple,
            4 => BondKind::Aromatic,
            9 => BondKind::Dative,
            other => {
                return Err(ChemError::new(format!(
                    "Unsupported V2000 bond type {other}"
                )));
            }
        };
        let mut geom = DoubleBondGeometry::Auto;
        match (kind, stereo) {
            (BondKind::Single, 1) => kind = BondKind::WedgeUp,
            (BondKind::Single, 4) => kind = BondKind::Wavy,
            (BondKind::Single, 6) => kind = BondKind::HashDown,
            (BondKind::Double, 3) => geom = DoubleBondGeometry::Either,
            _ => {}
        }
        if kind == BondKind::Aromatic {
            mol.atoms[u].aromatic = true;
            mol.atoms[v].aromatic = true;
        }
        let bi = mol.add_bond(u, v, kind);
        mol.bonds[bi].double_geometry = geom;
    }

    // Properties block.
    let mut has_m_chg = false;
    let mut has_m_iso = false;
    let mut has_m_rad = false;
    let mut pending_chg: Vec<(usize, i8)> = Vec::new();
    let mut pending_iso: Vec<(usize, u16)> = Vec::new();
    let mut pending_rad: Vec<(usize, Radical)> = Vec::new();
    let mut alias_atom: Option<usize> = None;

    for &line in &body[n_atoms + n_bonds..] {
        if line.starts_with("M  END") {
            break;
        }
        if let Some(prev) = alias_atom.take() {
            let label = line.trim();
            if !label.is_empty() && prev < mol.atoms.len() {
                mol.atoms[prev].superatom_label = Some(label.to_string());
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("A  ") {
            if let Ok(idx1) = rest.trim().parse::<usize>() {
                if idx1 >= 1 && idx1 <= mol.atoms.len() {
                    alias_atom = Some(idx1 - 1);
                }
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("M  CHG") {
            has_m_chg = true;
            let tokens: Vec<&str> = rest.split_whitespace().collect();
            if let Some(cnt_str) = tokens.first() {
                if let Ok(cnt) = cnt_str.parse::<usize>() {
                    for k in 0..cnt {
                        if let (Some(ai_s), Some(val_s)) =
                            (tokens.get(1 + 2 * k), tokens.get(2 + 2 * k))
                        {
                            if let (Ok(ai), Ok(val)) = (ai_s.parse::<usize>(), val_s.parse::<i8>())
                            {
                                if ai >= 1 && ai <= mol.atoms.len() {
                                    pending_chg.push((ai - 1, val));
                                }
                            }
                        }
                    }
                }
            }
        } else if let Some(rest) = line.strip_prefix("M  ISO") {
            has_m_iso = true;
            let tokens: Vec<&str> = rest.split_whitespace().collect();
            if let Some(cnt_str) = tokens.first() {
                if let Ok(cnt) = cnt_str.parse::<usize>() {
                    for k in 0..cnt {
                        if let (Some(ai_s), Some(val_s)) =
                            (tokens.get(1 + 2 * k), tokens.get(2 + 2 * k))
                        {
                            if let (Ok(ai), Ok(val)) = (ai_s.parse::<usize>(), val_s.parse::<u16>())
                            {
                                if ai >= 1 && ai <= mol.atoms.len() {
                                    pending_iso.push((ai - 1, val));
                                }
                            }
                        }
                    }
                }
            }
        } else if let Some(rest) = line.strip_prefix("M  RAD") {
            has_m_rad = true;
            let tokens: Vec<&str> = rest.split_whitespace().collect();
            if let Some(cnt_str) = tokens.first() {
                if let Ok(cnt) = cnt_str.parse::<usize>() {
                    for k in 0..cnt {
                        if let (Some(ai_s), Some(val_s)) =
                            (tokens.get(1 + 2 * k), tokens.get(2 + 2 * k))
                        {
                            if let (Ok(ai), Ok(val)) = (ai_s.parse::<usize>(), val_s.parse::<u8>())
                            {
                                if ai >= 1 && ai <= mol.atoms.len() {
                                    let rad = match val {
                                        1 => Radical::Singlet,
                                        2 => Radical::Doublet,
                                        3 => Radical::Triplet,
                                        _ => Radical::None,
                                    };
                                    pending_rad.push((ai - 1, rad));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if has_m_chg {
        for a in &mut mol.atoms {
            a.formal_charge = 0;
        }
        for (idx, c) in pending_chg {
            mol.atoms[idx].formal_charge = c;
        }
    }
    if has_m_iso {
        for a in &mut mol.atoms {
            a.isotope = None;
        }
        for (idx, iso) in pending_iso {
            if iso > 0 {
                mol.atoms[idx].isotope = Some(iso);
            }
        }
    }
    if has_m_rad {
        for a in &mut mol.atoms {
            a.radical = Radical::None;
        }
        for (idx, rad) in pending_rad {
            mol.atoms[idx].radical = rad;
        }
    }

    Ok(mol)
}

/// Join V3000 continuation lines ending in `-`.
fn join_v3000_lines(body: &[&str]) -> Vec<String> {
    let mut joined = Vec::new();
    let mut cur = String::new();
    for &line in body {
        let Some(rest) = line.strip_prefix("M  V30 ") else {
            if line.starts_with("M  END") {
                break;
            }
            continue;
        };
        let trimmed = rest.trim_end();
        if let Some(without_dash) = trimmed.strip_suffix('-') {
            cur.push_str(without_dash);
        } else {
            cur.push_str(trimmed);
            joined.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        joined.push(cur);
    }
    joined
}

/// Parse a parenthesized integer list such as `ENDPTS=(5 1 2 3 4 5)` or `ATOMS=(1 3)`.
fn parse_v3000_int_list(line: &str, key: &str) -> Option<Vec<usize>> {
    let needle = format!("{key}=(");
    let start = line.find(&needle)? + needle.len();
    let end = line[start..].find(')')?;
    let mut nums = Vec::new();
    for tok in line[start..start + end].split_whitespace() {
        nums.push(tok.parse::<usize>().ok()?);
    }
    if nums.is_empty() {
        return None;
    }
    let count = nums[0];
    if nums.len() > count {
        Some(nums[1..1 + count].to_vec())
    } else {
        Some(nums[1..].to_vec())
    }
}

/// Parse `LABEL=value` or `LABEL="quoted value"` from a V3000 SGROUP line.
fn parse_v3000_label(line: &str) -> Option<String> {
    let start = line.find("LABEL=")? + "LABEL=".len();
    let rest = &line[start..];
    if let Some(after_q) = rest.strip_prefix('"') {
        let end = after_q.find('"')?;
        Some(after_q[..end].to_string())
    } else {
        Some(rest.split_whitespace().next()?.to_string())
    }
}

fn read_mol_v3000(name: &str, comment: &str, body: &[&str]) -> Result<Molecule, ChemError> {
    let lines = join_v3000_lines(body);
    let mut mol = Molecule::with_name(name.to_string());
    mol.comment = comment.to_string();

    let mut in_atom = false;
    let mut in_bond = false;
    let mut in_sgroup = false;
    let mut id_to_idx: BTreeMap<usize, usize> = BTreeMap::new();
    let mut seen_bonds: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut saw_ctab = false;

    for line in lines {
        let t = line.trim();
        if t == "BEGIN CTAB" {
            saw_ctab = true;
            continue;
        }
        if t == "END CTAB" {
            break;
        }
        if t == "BEGIN ATOM" {
            in_atom = true;
            continue;
        }
        if t == "END ATOM" {
            in_atom = false;
            continue;
        }
        if t == "BEGIN BOND" {
            in_bond = true;
            continue;
        }
        if t == "END BOND" {
            in_bond = false;
            continue;
        }
        if t == "BEGIN SGROUP" {
            in_sgroup = true;
            continue;
        }
        if t == "END SGROUP" {
            in_sgroup = false;
            continue;
        }
        if in_atom {
            let parts: Vec<&str> = t.split_whitespace().collect();
            if parts.len() < 5 {
                return Err(ChemError::new("Malformed V3000 ATOM line"));
            }
            let atom_id = parts[0]
                .parse::<usize>()
                .map_err(|_| ChemError::new("Invalid V3000 atom id"))?;
            let sym = parts[1];
            let x = parts[2]
                .parse::<f64>()
                .map_err(|_| ChemError::new("Invalid V3000 atom x coordinate"))?;
            let y = parts[3]
                .parse::<f64>()
                .map_err(|_| ChemError::new("Invalid V3000 atom y coordinate"))?;
            let z = parts[4]
                .parse::<f64>()
                .map_err(|_| ChemError::new("Invalid V3000 atom z coordinate"))?;
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err(ChemError::new(
                    "Non-finite (NaN/inf) coordinate in V3000 MOL",
                ));
            }
            let mut atom = validate_mol_element(sym)?;
            atom.x = x;
            atom.y = y;
            if z.abs() > 1e-6 {
                atom.z_coord = Some(z);
            }
            for &kv in &parts[5..] {
                if let Some(v) = kv.strip_prefix("CHG=") {
                    if let Ok(c) = v.parse::<i8>() {
                        atom.formal_charge = c;
                    }
                } else if let Some(v) = kv.strip_prefix("MASS=") {
                    if let Ok(m) = v.parse::<u16>() {
                        if m > 0 {
                            atom.isotope = Some(m);
                        }
                    }
                } else if let Some(v) = kv.strip_prefix("RAD=") {
                    atom.radical = match v {
                        "1" => Radical::Singlet,
                        "2" => Radical::Doublet,
                        "3" => Radical::Triplet,
                        _ => Radical::None,
                    };
                } else if let Some(v) = kv.strip_prefix("HCOUNT=") {
                    if let Ok(h) = v.parse::<u8>() {
                        atom.explicit_hydrogens = Some(h);
                    }
                } else if let Some(v) = kv.strip_prefix("VAL=") {
                    if let Ok(val) = v.parse::<i32>() {
                        if val == -1 {
                            atom.explicit_valence = Some(0);
                        } else if val > 0 {
                            atom.explicit_valence = Some(val as u8);
                        }
                    }
                } else if let Some(v) = kv.strip_prefix("MAP=") {
                    if let Ok(m) = v.parse::<u16>() {
                        if m > 0 {
                            atom.atom_map = Some(m);
                        }
                    }
                }
            }
            let idx = mol.add_atom(atom);
            id_to_idx.insert(atom_id, idx);
        } else if in_bond {
            let parts: Vec<&str> = t.split_whitespace().collect();
            if parts.len() < 4 {
                return Err(ChemError::new("Malformed V3000 BOND line"));
            }
            let btype = parts[1]
                .parse::<i32>()
                .map_err(|_| ChemError::new("Invalid V3000 bond type"))?;
            let a_id = parts[2]
                .parse::<usize>()
                .map_err(|_| ChemError::new("Invalid V3000 bond atom a"))?;
            let b_id = parts[3]
                .parse::<usize>()
                .map_err(|_| ChemError::new("Invalid V3000 bond atom b"))?;
            let (Some(&a), Some(&b)) = (id_to_idx.get(&a_id), id_to_idx.get(&b_id)) else {
                return Err(ChemError::new("V3000 bond references unknown atom id"));
            };
            if a == b {
                return Err(ChemError::new("V3000 self-bond is invalid"));
            }
            if !seen_bonds.insert((a.min(b), a.max(b))) {
                return Err(ChemError::new(format!(
                    "Duplicate V3000 bond between atoms {a_id} and {b_id}"
                )));
            }
            let mut kind = match btype {
                1 => BondKind::Single,
                2 => BondKind::Double,
                3 => BondKind::Triple,
                4 => BondKind::Aromatic,
                9 => BondKind::Dative,
                other => {
                    return Err(ChemError::new(format!(
                        "Unsupported V3000 bond type {other}"
                    )));
                }
            };
            let mut geom = DoubleBondGeometry::Auto;
            for &kv in &parts[4..] {
                if let Some(v) = kv.strip_prefix("CFG=") {
                    match (kind, v) {
                        (BondKind::Single, "1") => kind = BondKind::WedgeUp,
                        (BondKind::Single, "2") => kind = BondKind::Wavy,
                        (BondKind::Single, "3") => kind = BondKind::HashDown,
                        (BondKind::Double, "2") => geom = DoubleBondGeometry::Either,
                        _ => {}
                    }
                }
            }
            if let Some(endpts) = parse_v3000_int_list(t, "ENDPTS") {
                let mapped: Vec<usize> = endpts
                    .into_iter()
                    .filter_map(|aid| id_to_idx.get(&aid).copied())
                    .collect();
                if !mapped.is_empty() {
                    if mol.atoms[a].z == 0 {
                        mol.atoms[a].multi_center_atoms = mapped;
                    } else if mol.atoms[b].z == 0 {
                        mol.atoms[b].multi_center_atoms = mapped;
                    } else {
                        mol.atoms[a].multi_center_atoms = mapped;
                    }
                }
            }
            if kind == BondKind::Aromatic {
                mol.atoms[a].aromatic = true;
                mol.atoms[b].aromatic = true;
            }
            let bi = mol.add_bond(a, b, kind);
            mol.bonds[bi].double_geometry = geom;
        } else if in_sgroup {
            let parts: Vec<&str> = t.split_whitespace().collect();
            if parts.len() >= 2 && parts[1] == "SUP" {
                let label = parse_v3000_label(t);
                if let (Some(lbl), Some(atom_ids)) = (label, parse_v3000_int_list(t, "ATOMS")) {
                    if let Some(&first_id) = atom_ids.first() {
                        if let Some(&ai) = id_to_idx.get(&first_id) {
                            mol.atoms[ai].superatom_label = Some(lbl);
                        }
                    }
                }
            }
        }
    }

    if !saw_ctab {
        return Err(ChemError::new("Missing V3000 BEGIN CTAB block"));
    }
    Ok(mol)
}

/// Write a `Molecule` in CTfile V2000 MOL format (fails if atom or bond count exceeds 999).
pub fn write_mol_v2000(mol: &Molecule) -> Result<String, ChemError> {
    if mol.atoms.len() > 999 || mol.bonds.len() > 999 {
        return Err(ChemError::new(
            "V2000 format supports at most 999 atoms and 999 bonds; use V3000",
        ));
    }

    let mut work = mol.clone();
    if work.bonds.iter().any(|b| b.kind == BondKind::Aromatic) {
        let _ = kekulize(&mut work);
    }

    let mut out = String::new();
    out.push_str(&work.name);
    out.push('\n');
    out.push_str("  FERRIC  2D\n");
    out.push_str(&work.comment);
    out.push('\n');
    out.push_str(&format!(
        "{:>3}{:>3}  0  0  0  0  0  0  0  0999 V2000\n",
        work.atoms.len(),
        work.bonds.len()
    ));

    let mut charges: Vec<(usize, i8)> = Vec::new();
    let mut isotopes: Vec<(usize, u16)> = Vec::new();
    let mut radicals: Vec<(usize, u8)> = Vec::new();

    for (i, atom) in work.atoms.iter().enumerate() {
        let sym = if atom.z == 0 {
            if atom.superatom_label.is_some() {
                "*"
            } else {
                &atom.symbol
            }
        } else {
            symbol_from_atomic_number(atom.z)
        };
        let zc = atom.z_coord.unwrap_or(0.0);
        let cc = v2000_charge_to_code(atom.formal_charge, atom.radical);
        let map_num = atom.atom_map.unwrap_or(0);
        let mut eff_rad = atom.radical;
        let val_code: u8 = if let Some(ev) = atom.explicit_valence {
            if ev == 0 {
                15
            } else {
                ev
            }
        } else if let Some(eh) = atom.explicit_hydrogens {
            let order_sum: u8 = work
                .bonds
                .iter()
                .filter(|b| {
                    b.other(i).is_some() && !matches!(b.kind, BondKind::Hydrogen | BondKind::Ionic)
                })
                .map(|b| b.kind.order_u8())
                .sum();
            let target_val = order_sum.saturating_add(eh);
            let default_v = match (atom.z, atom.formal_charge) {
                (6, 0) => Some(4),
                (7, 0) => Some(3),
                (8, 0) => Some(2),
                (16, 0) => Some(2),
                _ => None,
            };
            if let Some(dv) = default_v {
                if target_val < dv && !atom.aromatic {
                    let deficit = dv - target_val;
                    if eff_rad == Radical::None {
                        eff_rad = if deficit == 1 {
                            Radical::Doublet
                        } else if deficit == 2 {
                            Radical::Singlet
                        } else {
                            Radical::None
                        };
                    }
                    if target_val == 0 {
                        15
                    } else {
                        target_val
                    }
                } else {
                    0
                }
            } else {
                0
            }
        } else {
            0
        };
        out.push_str(&format!(
            "{:>10.4}{:>10.4}{:>10.4} {:<3} 0{:>3}  0  0  0{:>3}  0  0  0{:>3}  0  0\n",
            atom.x, atom.y, zc, sym, cc, val_code, map_num
        ));
        if atom.formal_charge != 0 {
            charges.push((i + 1, atom.formal_charge));
        }
        if let Some(iso) = atom.isotope {
            isotopes.push((i + 1, iso));
        }
        let rcode = match eff_rad {
            Radical::None => 0,
            Radical::Singlet => 1,
            Radical::Doublet => 2,
            Radical::Triplet => 3,
        };
        if rcode != 0 {
            radicals.push((i + 1, rcode));
        }
    }

    for (bi, b) in work.bonds.iter().enumerate() {
        let (btype, stereo) = match b.kind {
            BondKind::Single => (1, 0),
            BondKind::Double => {
                let st = if b.double_geometry == DoubleBondGeometry::Either
                    && is_double_bond_stereogenic(&work, bi)
                {
                    3
                } else {
                    0
                };
                (2, st)
            }
            BondKind::Triple => (3, 0),
            BondKind::Aromatic => (4, 0),
            BondKind::WedgeUp | BondKind::Bold | BondKind::HollowWedge => (1, 1),
            BondKind::HashDown | BondKind::Dashed => (1, 6),
            BondKind::Wavy => (1, 4),
            BondKind::Dative => (9, 0),
            BondKind::Hydrogen | BondKind::Ionic => (1, 0),
        };
        out.push_str(&format!(
            "{:>3}{:>3}{:>3}{:>3}  0  0  0\n",
            b.a + 1,
            b.b + 1,
            btype,
            stereo
        ));
    }

    for chunk in charges.chunks(8) {
        out.push_str(&format!("M  CHG{:>3}", chunk.len()));
        for &(ai, chg) in chunk {
            out.push_str(&format!(" {:>3} {:>3}", ai, chg));
        }
        out.push('\n');
    }
    for chunk in isotopes.chunks(8) {
        out.push_str(&format!("M  ISO{:>3}", chunk.len()));
        for &(ai, iso) in chunk {
            out.push_str(&format!(" {:>3} {:>3}", ai, iso));
        }
        out.push('\n');
    }
    for chunk in radicals.chunks(8) {
        out.push_str(&format!("M  RAD{:>3}", chunk.len()));
        for &(ai, rc) in chunk {
            out.push_str(&format!(" {:>3} {:>3}", ai, rc));
        }
        out.push('\n');
    }
    out.push_str("M  END\n");
    Ok(out)
}

/// Write a `Molecule` in CTfile V3000 MOL format (kekulizes aromatic bonds, writes `SUP` S-groups
/// and multi-center `ENDPTS=(...)` attributes).
pub fn write_mol_v3000(mol: &Molecule) -> String {
    let mut work = mol.clone();
    if work.bonds.iter().any(|b| b.kind == BondKind::Aromatic) {
        let _ = kekulize(&mut work);
    }

    let sgroups: Vec<(usize, &str)> = work
        .atoms
        .iter()
        .enumerate()
        .filter_map(|(i, a)| a.superatom_label.as_deref().map(|lbl| (i, lbl)))
        .collect();

    let mut out = String::new();
    out.push_str(&work.name);
    out.push('\n');
    out.push_str("  FERRIC  2D\n");
    out.push_str(&work.comment);
    out.push('\n');
    out.push_str("  0  0  0     0  0            999 V3000\n");
    out.push_str("M  V30 BEGIN CTAB\n");
    out.push_str(&format!(
        "M  V30 COUNTS {} {} {} 0 0\n",
        work.atoms.len(),
        work.bonds.len(),
        sgroups.len()
    ));
    out.push_str("M  V30 BEGIN ATOM\n");
    for (i, atom) in work.atoms.iter().enumerate() {
        let sym = if atom.z == 0 {
            "*"
        } else {
            symbol_from_atomic_number(atom.z)
        };
        let zc = atom.z_coord.unwrap_or(0.0);
        out.push_str(&format!(
            "M  V30 {} {} {:.4} {:.4} {:.4} 0",
            i + 1,
            sym,
            atom.x,
            atom.y,
            zc
        ));
        if atom.formal_charge != 0 {
            out.push_str(&format!(" CHG={}", atom.formal_charge));
        }
        if let Some(iso) = atom.isotope {
            out.push_str(&format!(" MASS={iso}"));
        }
        let mut eff_rad = atom.radical;
        let mut eff_val = atom.explicit_valence;
        if eff_val.is_none() {
            if let Some(eh) = atom.explicit_hydrogens {
                let order_sum: u8 = work
                    .bonds
                    .iter()
                    .filter(|b| {
                        b.other(i).is_some()
                            && !matches!(b.kind, BondKind::Hydrogen | BondKind::Ionic)
                    })
                    .map(|b| b.kind.order_u8())
                    .sum();
                let target_val = order_sum.saturating_add(eh);
                let default_v = match (atom.z, atom.formal_charge) {
                    (6, 0) => Some(4),
                    (7, 0) => Some(3),
                    (8, 0) => Some(2),
                    _ => None,
                };
                if let Some(dv) = default_v {
                    if target_val < dv && !atom.aromatic {
                        eff_val = Some(target_val);
                        if eff_rad == Radical::None && dv - target_val == 1 {
                            eff_rad = Radical::Doublet;
                        } else if eff_rad == Radical::None && dv - target_val == 2 {
                            eff_rad = Radical::Singlet;
                        }
                    }
                }
            }
        }
        match eff_rad {
            Radical::None => {}
            Radical::Singlet => out.push_str(" RAD=1"),
            Radical::Doublet => out.push_str(" RAD=2"),
            Radical::Triplet => out.push_str(" RAD=3"),
        }
        if let Some(h) = atom.explicit_hydrogens {
            out.push_str(&format!(" HCOUNT={h}"));
        }
        if let Some(v) = eff_val {
            if v == 0 {
                out.push_str(" VAL=-1");
            } else {
                out.push_str(&format!(" VAL={v}"));
            }
        }
        if let Some(m) = atom.atom_map {
            out.push_str(&format!(" MAP={m}"));
        }
        out.push('\n');
    }
    out.push_str("M  V30 END ATOM\n");
    out.push_str("M  V30 BEGIN BOND\n");
    for (i, b) in work.bonds.iter().enumerate() {
        let (btype, cfg) = match b.kind {
            BondKind::Single => (1, 0),
            BondKind::Double => (
                2,
                if b.double_geometry == DoubleBondGeometry::Either
                    && is_double_bond_stereogenic(&work, i)
                {
                    2
                } else {
                    0
                },
            ),
            BondKind::Triple => (3, 0),
            BondKind::Aromatic => (4, 0),
            BondKind::WedgeUp | BondKind::Bold | BondKind::HollowWedge => (1, 1),
            BondKind::HashDown | BondKind::Dashed => (1, 3),
            BondKind::Wavy => (1, 2),
            BondKind::Dative => (9, 0),
            BondKind::Hydrogen | BondKind::Ionic => (1, 0),
        };
        out.push_str(&format!(
            "M  V30 {} {} {} {}",
            i + 1,
            btype,
            b.a + 1,
            b.b + 1
        ));
        if cfg != 0 {
            out.push_str(&format!(" CFG={cfg}"));
        }
        let mc = if !work.atoms[b.a].multi_center_atoms.is_empty() {
            &work.atoms[b.a].multi_center_atoms
        } else if !work.atoms[b.b].multi_center_atoms.is_empty() {
            &work.atoms[b.b].multi_center_atoms
        } else {
            &[][..]
        };
        if !mc.is_empty() {
            let ids: Vec<String> = mc.iter().map(|&idx| (idx + 1).to_string()).collect();
            out.push_str(&format!(
                " ENDPTS=({} {}) ATTACH=ALL",
                mc.len(),
                ids.join(" ")
            ));
        }
        out.push('\n');
    }
    out.push_str("M  V30 END BOND\n");
    if !sgroups.is_empty() {
        out.push_str("M  V30 BEGIN SGROUP\n");
        for (si, &(ai, lbl)) in sgroups.iter().enumerate() {
            let escaped = lbl.replace('"', "");
            if escaped.contains(' ') {
                out.push_str(&format!(
                    "M  V30 {} SUP 0 ATOMS=(1 {}) LABEL=\"{escaped}\"\n",
                    si + 1,
                    ai + 1
                ));
            } else {
                out.push_str(&format!(
                    "M  V30 {} SUP 0 ATOMS=(1 {}) LABEL={escaped}\n",
                    si + 1,
                    ai + 1
                ));
            }
        }
        out.push_str("M  V30 END SGROUP\n");
    }
    out.push_str("M  V30 END CTAB\n");
    out.push_str("M  END\n");
    out
}

/// Sanitize an SDF property value so embedded `$$$$`, blank lines, or lines starting with `>`
/// cannot terminate a record or inject extra fields. Bijective with `unescape_sdf_property_line`.
fn sanitize_sdf_property_value(val: &str) -> String {
    val.lines()
        .map(|line| {
            let t = line.trim();
            if t.is_empty() {
                "\\".to_string()
            } else if t == "$$$$" || t.starts_with('>') || line.starts_with('\\') {
                format!("\\{line}")
            } else {
                line.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Undo `sanitize_sdf_property_value` escaping on a single SDF property value line.
fn unescape_sdf_property_line(line: &str) -> &str {
    if line == "\\" {
        ""
    } else if let Some(rest) = line.strip_prefix('\\') {
        let rt = rest.trim();
        if rt == "$$$$" || rt.starts_with('>') || rest.starts_with('\\') || rt.is_empty() {
            rest
        } else {
            line
        }
    } else {
        line
    }
}

/// Parse a multi-record SDF file into a vector of `SdfRecord` entries.
///
/// Splits on `$$$$` only when it appears alone on a line, and tolerates leading blank lines
/// and 2-line CDK-style headers.
pub fn read_sdf(sdf_text: &str) -> Result<Vec<SdfRecord>, ChemError> {
    let mut records = Vec::new();
    let mut cur_lines: Vec<&str> = Vec::new();

    let flush = |lines: &mut Vec<&str>, records: &mut Vec<SdfRecord>| -> Result<(), ChemError> {
        if lines.iter().all(|l| l.trim().is_empty()) {
            lines.clear();
            return Ok(());
        }
        let chunk = lines.join("\n");
        lines.clear();

        let end_pos = chunk
            .find("M  END")
            .ok_or_else(|| ChemError::new("SDF record missing M  END terminator"))?;
        let mol_end = end_pos + "M  END".len();
        let mol_part = &chunk[..mol_end];
        let tail = &chunk[mol_end..];
        let mol = read_mol(mol_part)?;

        let mut props: BTreeMap<String, String> = BTreeMap::new();
        let mut tlines = tail.lines().peekable();
        while let Some(line) = tlines.next() {
            let t = line.trim();
            if let Some(after_gt) = t.strip_prefix('>') {
                if let (Some(l), Some(r)) = (after_gt.find('<'), after_gt.rfind('>')) {
                    if r > l + 1 {
                        let key = after_gt[l + 1..r].to_string();
                        let mut val_lines = Vec::new();
                        for vline in tlines.by_ref() {
                            if vline.trim().is_empty() {
                                break;
                            }
                            val_lines.push(unescape_sdf_property_line(vline));
                        }
                        props.insert(key, val_lines.join("\n"));
                    }
                }
            }
        }
        records.push(SdfRecord::new(mol, props));
        Ok(())
    };

    for line in sdf_text.lines() {
        if line.trim_end() == "$$$$" {
            flush(&mut cur_lines, &mut records)?;
        } else {
            cur_lines.push(line);
        }
    }
    flush(&mut cur_lines, &mut records)?;
    Ok(records)
}

/// Serialize a slice of `SdfRecord` entries to SDF text (uses V3000 automatically when >999 atoms/bonds).
pub fn write_sdf(records: &[SdfRecord]) -> String {
    let mut out = String::new();
    for rec in records {
        let mol_str = if rec.molecule.atoms.len() > 999 || rec.molecule.bonds.len() > 999 {
            write_mol_v3000(&rec.molecule)
        } else {
            write_mol_v2000(&rec.molecule).unwrap_or_else(|_| write_mol_v3000(&rec.molecule))
        };
        out.push_str(&mol_str);
        if !mol_str.ends_with('\n') {
            out.push('\n');
        }
        for (k, v) in &rec.properties {
            let safe_val = sanitize_sdf_property_value(v);
            out.push_str(&format!("> <{k}>\n{safe_val}\n\n"));
        }
        out.push_str("$$$$\n");
    }
    out
}
