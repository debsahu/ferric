//! CTfile V2000/V3000 `MOL` and `SDF` reader and writer.
//!
//! Provenance: public CTfile Formats Specification, Dalby et al.,
//! *J. Chem. Inf. Comput. Sci.* 1992, 32, 244–255.

use super::graph::{
    symbol_from_atomic_number, Atom, BondKind, ChemError, DoubleBondGeometry, Molecule, Radical,
};
use super::stereo::kekulize;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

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

/// Parse a CTfile V2000 or V3000 MOL block into a `Molecule`.
pub fn read_mol(mol_text: &str) -> Result<Molecule, ChemError> {
    let lines: Vec<&str> = mol_text.lines().collect();
    if lines.len() < 4 {
        return Err(ChemError::new(
            "MOL block has fewer than 4 header/counts lines",
        ));
    }
    let name = lines[0].trim().to_string();
    let comment = lines[2].trim().to_string();
    let counts_line = lines[3];

    if counts_line.contains("V3000") {
        read_mol_v3000(&name, &comment, &lines[4..])
    } else {
        read_mol_v2000(&name, &comment, counts_line, &lines[4..])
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
        let (x, y, z, sym, mass_diff, chg_code) = if line.len() >= 34 {
            let x = parse_fixed_f64(line, 0, 10)
                .ok_or_else(|| ChemError::new("Invalid V2000 atom x coordinate"))?;
            let y = parse_fixed_f64(line, 10, 20)
                .ok_or_else(|| ChemError::new("Invalid V2000 atom y coordinate"))?;
            let z = parse_fixed_f64(line, 20, 30)
                .ok_or_else(|| ChemError::new("Invalid V2000 atom z coordinate"))?;
            let sym = line.get(31..34).unwrap_or("C").trim().to_string();
            let md = parse_fixed_i32(line, 34, 36).unwrap_or(0);
            let cc = parse_fixed_i32(line, 36, 39).unwrap_or(0);
            (x, y, z, sym, md, cc)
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
            (x, y, z, sym, md, cc)
        };

        let mut atom = Atom::new(&sym);
        atom.x = x;
        atom.y = y;
        if z.abs() > 1e-6 {
            atom.z_coord = Some(z);
        }
        let (fc, rad) = v2000_charge_from_code(chg_code);
        atom.formal_charge = fc;
        atom.radical = rad;
        if mass_diff != 0 && atom.z > 0 {
            let base = atom.mass_number() as i32;
            let iso = (base + mass_diff).max(1) as u16;
            atom.isotope = Some(iso);
        }
        mol.add_atom(atom);
    }

    for line in &body[n_atoms..n_atoms + n_bonds] {
        let (a1, b1, btype, stereo) = if line.len() >= 9 {
            let a = parse_fixed_usize(line, 0, 3)
                .ok_or_else(|| ChemError::new("Invalid V2000 bond first atom"))?;
            let b = parse_fixed_usize(line, 3, 6)
                .ok_or_else(|| ChemError::new("Invalid V2000 bond second atom"))?;
            let t = parse_fixed_i32(line, 6, 9).unwrap_or(1);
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
            let t = parts[2].parse::<i32>().unwrap_or(1);
            let st = parts
                .get(3)
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or(0);
            (a, b, t, st)
        };
        if a1 == 0 || b1 == 0 || a1 > mol.atoms.len() || b1 > mol.atoms.len() {
            return Err(ChemError::new("V2000 bond atom index out of bounds"));
        }
        let mut kind = match btype {
            2 => BondKind::Double,
            3 => BondKind::Triple,
            4 => BondKind::Aromatic,
            9 => BondKind::Dative,
            _ => BondKind::Single,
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
            mol.atoms[a1 - 1].aromatic = true;
            mol.atoms[b1 - 1].aromatic = true;
        }
        let bi = mol.add_bond(a1 - 1, b1 - 1, kind);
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

fn read_mol_v3000(name: &str, comment: &str, body: &[&str]) -> Result<Molecule, ChemError> {
    let lines = join_v3000_lines(body);
    let mut mol = Molecule::with_name(name.to_string());
    mol.comment = comment.to_string();

    let mut in_atom = false;
    let mut in_bond = false;
    let mut id_to_idx: BTreeMap<usize, usize> = BTreeMap::new();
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
            let mut atom = Atom::new(sym);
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
                        if val > 0 {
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
            let mut kind = match btype {
                2 => BondKind::Double,
                3 => BondKind::Triple,
                4 => BondKind::Aromatic,
                9 => BondKind::Dative,
                _ => BondKind::Single,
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
            if kind == BondKind::Aromatic {
                mol.atoms[a].aromatic = true;
                mol.atoms[b].aromatic = true;
            }
            let bi = mol.add_bond(a, b, kind);
            mol.bonds[bi].double_geometry = geom;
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
        out.push_str(&format!(
            "{:>10.4}{:>10.4}{:>10.4} {:<3} 0{:>3}  0  0  0  0  0  0  0{:>3}  0  0\n",
            atom.x, atom.y, zc, sym, cc, map_num
        ));
        if atom.formal_charge != 0 {
            charges.push((i + 1, atom.formal_charge));
        }
        if let Some(iso) = atom.isotope {
            isotopes.push((i + 1, iso));
        }
        let rcode = match atom.radical {
            Radical::None => 0,
            Radical::Singlet => 1,
            Radical::Doublet => 2,
            Radical::Triplet => 3,
        };
        if rcode != 0 {
            radicals.push((i + 1, rcode));
        }
    }

    for b in &work.bonds {
        let (btype, stereo) = match b.kind {
            BondKind::Single => (1, 0),
            BondKind::Double => {
                let st = if b.double_geometry == DoubleBondGeometry::Either {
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

/// Write a `Molecule` in CTfile V3000 MOL format.
pub fn write_mol_v3000(mol: &Molecule) -> String {
    let mut out = String::new();
    out.push_str(&mol.name);
    out.push('\n');
    out.push_str("  FERRIC  2D\n");
    out.push_str(&mol.comment);
    out.push('\n');
    out.push_str("  0  0  0     0  0            999 V3000\n");
    out.push_str("M  V30 BEGIN CTAB\n");
    out.push_str(&format!(
        "M  V30 COUNTS {} {} 0 0 0\n",
        mol.atoms.len(),
        mol.bonds.len()
    ));
    out.push_str("M  V30 BEGIN ATOM\n");
    for (i, atom) in mol.atoms.iter().enumerate() {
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
        match atom.radical {
            Radical::None => {}
            Radical::Singlet => out.push_str(" RAD=1"),
            Radical::Doublet => out.push_str(" RAD=2"),
            Radical::Triplet => out.push_str(" RAD=3"),
        }
        if let Some(h) = atom.explicit_hydrogens {
            out.push_str(&format!(" HCOUNT={h}"));
        }
        if let Some(v) = atom.explicit_valence {
            out.push_str(&format!(" VAL={v}"));
        }
        if let Some(m) = atom.atom_map {
            out.push_str(&format!(" MAP={m}"));
        }
        out.push('\n');
    }
    out.push_str("M  V30 END ATOM\n");
    out.push_str("M  V30 BEGIN BOND\n");
    for (i, b) in mol.bonds.iter().enumerate() {
        let (btype, cfg) = match b.kind {
            BondKind::Single => (1, 0),
            BondKind::Double => (
                2,
                if b.double_geometry == DoubleBondGeometry::Either {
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
        out.push('\n');
    }
    out.push_str("M  V30 END BOND\n");
    out.push_str("M  V30 END CTAB\n");
    out.push_str("M  END\n");
    out
}

/// Parse a multi-record SDF file into a vector of `SdfRecord` entries.
pub fn read_sdf(sdf_text: &str) -> Result<Vec<SdfRecord>, ChemError> {
    let mut records = Vec::new();
    for (ci, chunk) in sdf_text.split("$$$$").enumerate() {
        let mut chunk_trimmed = chunk;
        // Strip only the single newline immediately following a preceding `$$$$` delimiter
        // so an intentionally blank MOL title line (line 0) of record 0 is preserved.
        if ci > 0 {
            if let Some(rest) = chunk_trimmed
                .strip_prefix("\r\n")
                .or_else(|| chunk_trimmed.strip_prefix('\n'))
            {
                chunk_trimmed = rest;
            }
        }
        if chunk_trimmed.trim().is_empty() {
            continue;
        }
        let end_pos = chunk_trimmed
            .find("M  END")
            .ok_or_else(|| ChemError::new("SDF record missing M  END terminator"))?;
        let mol_end = end_pos + "M  END".len();
        let mol_part = &chunk_trimmed[..mol_end];
        let tail = &chunk_trimmed[mol_end..];
        let mol = read_mol(mol_part)?;

        let mut props: BTreeMap<String, String> = BTreeMap::new();
        let mut lines = tail.lines().peekable();
        while let Some(line) = lines.next() {
            let t = line.trim();
            if let Some(after_gt) = t.strip_prefix('>') {
                if let (Some(l), Some(r)) = (after_gt.find('<'), after_gt.rfind('>')) {
                    if r > l + 1 {
                        let key = after_gt[l + 1..r].to_string();
                        let mut val_lines = Vec::new();
                        for vline in lines.by_ref() {
                            if vline.trim().is_empty() {
                                break;
                            }
                            val_lines.push(vline);
                        }
                        props.insert(key, val_lines.join("\n"));
                    }
                }
            }
        }
        records.push(SdfRecord::new(mol, props));
    }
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
            out.push_str(&format!("> <{k}>\n{v}\n\n"));
        }
        out.push_str("$$$$\n");
    }
    out
}
