//! Read-only CDXML XML subset importer with strict DoS and XXE guards.
//!
//! Provenance: original clean-room XML subset reader written from the publicly
//! documented CDXML XML schema (`CDXML`, `page`, `fragment`, `n`, `b` elements).
//! Rejects binary `.cdx` payloads (`VjCD0100`), DTD/entity declarations (`<!DOCTYPE`,
//! `<!ENTITY`), payloads exceeding 8 MiB, nesting depth exceeding 64, and documents
//! with more than 100,000 elements. Zero export support.

use super::graph::{
    symbol_from_atomic_number, Atom, BondKind, ChemError, DoubleBondGeometry, Molecule, Radical,
};
use std::collections::BTreeMap;

const MAX_XML_BYTES: usize = 8 * 1024 * 1024;
const MAX_DEPTH: usize = 64;
const MAX_ELEMENTS: usize = 100_000;
const CDXML_PT_PER_BOND: f64 = 14.4;

/// Parse a read-only CDXML XML document into a `Molecule`.
///
/// Refuses binary `.cdx` files, DTD/XXE declarations, oversized documents (`> 8 MiB`),
/// deeply nested trees (`> 64`), and excessive element counts (`> 100_000`).
pub fn read_cdxml_xml(xml: &str) -> Result<Molecule, ChemError> {
    if xml.len() > MAX_XML_BYTES {
        return Err(ChemError::new(format!(
            "CDXML payload exceeds maximum allowed size of {} bytes",
            MAX_XML_BYTES
        )));
    }
    let bytes = xml.as_bytes();
    if bytes.starts_with(b"VjCD0100") {
        return Err(ChemError::new(
            "Binary CDX format (VjCD0100) is not supported; provide plain-text CDXML XML",
        ));
    }
    let trimmed = xml.trim_start_matches('\u{feff}').trim();
    if trimmed.is_empty() {
        return Err(ChemError::new("Empty CDXML input"));
    }
    if trimmed.as_bytes().starts_with(b"VjCD0100") {
        return Err(ChemError::new(
            "Binary CDX format (VjCD0100) is not supported; provide plain-text CDXML XML",
        ));
    }

    // Refuse DTD and entity declarations before parsing to prevent XXE and entity expansion.
    let upper = trimmed.to_ascii_uppercase();
    if upper.contains("<!DOCTYPE") || upper.contains("<!ENTITY") {
        return Err(ChemError::new(
            "CDXML DTD and ENTITY declarations are forbidden",
        ));
    }

    let mut parser = XmlCursor::new(trimmed);
    let mut mol = Molecule::new();
    let mut id_to_atom: BTreeMap<String, usize> = BTreeMap::new();
    let mut ext_conn_points: Vec<(String, usize)> = Vec::new(); // (ecp_xml_id, atom_idx)
    let mut outer_frag_nodes: BTreeMap<String, usize> = BTreeMap::new(); // outer <n NodeType="Fragment"> id -> placeholder atom idx
    let mut pending_bonds: Vec<PendingBond> = Vec::new();
    let mut stack: Vec<(String, Option<String>)> = Vec::new(); // (tag_name, optional_owner_frag_node_id)
    let mut frag_node_to_ecp_atoms: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut saw_cdxml_root = false;
    let mut element_count: usize = 0;

    while let Some(ev) = parser.next_event()? {
        match ev {
            XmlEvent::Start {
                name,
                attrs,
                self_closing,
            } => {
                element_count += 1;
                if element_count > MAX_ELEMENTS {
                    return Err(ChemError::new(format!(
                        "CDXML document exceeds maximum element count of {}",
                        MAX_ELEMENTS
                    )));
                }
                let next_depth = stack.len() + 1;
                if next_depth > MAX_DEPTH {
                    return Err(ChemError::new(format!(
                        "CDXML document exceeds maximum nesting depth of {}",
                        MAX_DEPTH
                    )));
                }

                let local = local_name(&name);
                let current_owner = stack.last().and_then(|(_, o)| o.clone());
                let mut child_owner = current_owner.clone();

                if local == "CDXML" {
                    saw_cdxml_root = true;
                    if let Some(title) = attr_value(&attrs, "Name") {
                        mol.name = title;
                    }
                } else if local == "n" {
                    let node_type = attr_value(&attrs, "NodeType").unwrap_or_default();
                    let node_id = attr_value(&attrs, "id");
                    if node_type == "Fragment" {
                        // Nested fragment nickname: push its id as owner for inner <fragment> elements.
                        let mut atom = Atom::new_superatom("Grp");
                        if let Some(pos) = attr_value(&attrs, "p") {
                            let (x, y) = parse_cdxml_pos(&pos)?;
                            atom.x = x;
                            atom.y = y;
                        }
                        let idx = mol.add_atom(atom);
                        if let Some(ref id) = node_id {
                            id_to_atom.insert(id.clone(), idx);
                            outer_frag_nodes.insert(id.clone(), idx);
                            if !self_closing {
                                child_owner = Some(id.clone());
                            }
                        }
                    } else if node_type == "ExternalConnectionPoint" {
                        let mut atom = Atom::new("*");
                        atom.attachment_point = Some(1);
                        let idx = mol.add_atom(atom);
                        if let Some(id) = node_id {
                            id_to_atom.insert(id.clone(), idx);
                            ext_conn_points.push((id, idx));
                        }
                        if let Some(ref owner) = current_owner {
                            frag_node_to_ecp_atoms
                                .entry(owner.clone())
                                .or_default()
                                .push(idx);
                        }
                    } else {
                        let elem_z = if let Some(ev) = attr_value(&attrs, "Element") {
                            let z = ev.parse::<u8>().map_err(|_| {
                                ChemError::new(format!("Invalid CDXML Element value '{ev}'"))
                            })?;
                            if z > 118 {
                                return Err(ChemError::new(format!(
                                    "CDXML atom element number out of range: {z}"
                                )));
                            }
                            z
                        } else {
                            6
                        };
                        let mut atom = Atom::new(symbol_from_atomic_number(elem_z));
                        if let Some(pos) = attr_value(&attrs, "p") {
                            let (x, y) = parse_cdxml_pos(&pos)?;
                            atom.x = x;
                            atom.y = y;
                        }
                        if let Some(chg) = attr_value(&attrs, "Charge") {
                            let c = chg.parse::<i16>().map_err(|_| {
                                ChemError::new(format!("Invalid CDXML Charge value '{chg}'"))
                            })?;
                            if !(-15..=15).contains(&c) {
                                return Err(ChemError::new(format!(
                                    "CDXML Charge out of range: {c}"
                                )));
                            }
                            atom.formal_charge = c as i8;
                        }
                        if let Some(iso) = attr_value(&attrs, "Isotope") {
                            let m = iso.parse::<u16>().map_err(|_| {
                                ChemError::new(format!("Invalid CDXML Isotope value '{iso}'"))
                            })?;
                            if m > 0 {
                                atom.isotope = Some(m);
                            }
                        }
                        if let Some(rad) = attr_value(&attrs, "Radical") {
                            atom.radical = match rad.as_str() {
                                "Singlet" => Radical::Singlet,
                                "Doublet" => Radical::Doublet,
                                "Triplet" => Radical::Triplet,
                                _ => Radical::None,
                            };
                        }
                        if let Some(nh) = attr_value(&attrs, "NumHydrogens") {
                            if let Ok(h) = nh.parse::<u8>() {
                                atom.explicit_hydrogens = Some(h);
                            }
                        }
                        let idx = mol.add_atom(atom);
                        if let Some(id) = node_id {
                            id_to_atom.insert(id, idx);
                        }
                    }
                } else if local == "b" {
                    let b_id = attr_value(&attrs, "B")
                        .ok_or_else(|| ChemError::new("CDXML bond missing B attribute"))?;
                    let e_id = attr_value(&attrs, "E")
                        .ok_or_else(|| ChemError::new("CDXML bond missing E attribute"))?;
                    let order = attr_value(&attrs, "Order").unwrap_or_else(|| "1".to_string());
                    let display = attr_value(&attrs, "Display").unwrap_or_default();
                    let double_pos = attr_value(&attrs, "BS").unwrap_or_default();
                    pending_bonds.push(PendingBond {
                        b_id,
                        e_id,
                        order,
                        display,
                        double_pos,
                    });
                }

                if !self_closing {
                    stack.push((name, child_owner));
                }
            }
            XmlEvent::End { name } => {
                let Some((expected, _)) = stack.pop() else {
                    return Err(ChemError::new(format!(
                        "Unexpected closing XML tag </{name}>"
                    )));
                };
                if expected != name {
                    return Err(ChemError::new(format!(
                        "Mismatched closing XML tag </{name}>, expected </{expected}>"
                    )));
                }
            }
        }
    }

    if !stack.is_empty() {
        return Err(ChemError::new(format!(
            "Unclosed XML element <{}>",
            stack.last().unwrap().0
        )));
    }
    if !saw_cdxml_root {
        return Err(ChemError::new("Missing <CDXML> root element"));
    }

    // Add all bonds, rejecting dangling atom IDs.
    for pb in pending_bonds {
        let &a_init = id_to_atom.get(&pb.b_id).ok_or_else(|| {
            ChemError::new(format!("CDXML bond references unknown B id '{}'", pb.b_id))
        })?;
        let &b_init = id_to_atom.get(&pb.e_id).ok_or_else(|| {
            ChemError::new(format!("CDXML bond references unknown E id '{}'", pb.e_id))
        })?;
        if a_init == b_init {
            return Err(ChemError::new("CDXML self-bond is invalid"));
        }
        let mut kind = match pb.order.as_str() {
            "2" => BondKind::Double,
            "3" => BondKind::Triple,
            "1.5" => BondKind::Aromatic,
            "dative" => BondKind::Dative,
            "hydrogen" => BondKind::Hydrogen,
            "ionic" => BondKind::Ionic,
            "1" => BondKind::Single,
            other => {
                return Err(ChemError::new(format!(
                    "Unsupported CDXML bond Order '{other}'"
                )));
            }
        };
        let mut a = a_init;
        let mut b = b_init;
        let mut geom = DoubleBondGeometry::Auto;
        match pb.display.as_str() {
            "WedgeBegin" => {
                if kind == BondKind::Single {
                    kind = BondKind::WedgeUp;
                }
            }
            "WedgeEnd" => {
                if kind == BondKind::Single {
                    std::mem::swap(&mut a, &mut b);
                    kind = BondKind::WedgeUp;
                }
            }
            "WedgedHashBegin" | "Hash" => {
                if kind == BondKind::Single {
                    kind = BondKind::HashDown;
                }
            }
            "WedgedHashEnd" => {
                if kind == BondKind::Single {
                    std::mem::swap(&mut a, &mut b);
                    kind = BondKind::HashDown;
                }
            }
            "HollowWedgeBegin" => {
                if kind == BondKind::Single {
                    kind = BondKind::HollowWedge;
                }
            }
            "HollowWedgeEnd" => {
                if kind == BondKind::Single {
                    std::mem::swap(&mut a, &mut b);
                    kind = BondKind::HollowWedge;
                }
            }
            "Wavy" => {
                if kind == BondKind::Double {
                    geom = DoubleBondGeometry::Either;
                } else if kind == BondKind::Single {
                    kind = BondKind::Wavy;
                }
            }
            "Bold" if kind == BondKind::Single => {
                kind = BondKind::Bold;
            }
            "Dash" if kind == BondKind::Single => {
                kind = BondKind::Dashed;
            }
            _ => {}
        }
        if kind == BondKind::Double && pb.double_pos == "Either" {
            geom = DoubleBondGeometry::Either;
        }
        if kind == BondKind::Aromatic {
            mol.atoms[a].aromatic = true;
            mol.atoms[b].aromatic = true;
        }
        let bi = mol.add_bond(a, b, kind);
        mol.bonds[bi].double_geometry = geom;
    }

    // Resolve nested fragment nicknames by connecting external bonds through ExternalConnectionPoints.
    if !frag_node_to_ecp_atoms.is_empty() {
        let mut to_remove = std::collections::BTreeSet::new();
        for (frag_xml_id, ecp_list) in &frag_node_to_ecp_atoms {
            let Some(&placeholder_idx) = outer_frag_nodes.get(frag_xml_id) else {
                continue;
            };
            let Some(&ecp_idx) = ecp_list.first() else {
                continue;
            };
            // Internal atom bonded to the ExternalConnectionPoint.
            let internal_nbs: Vec<(usize, usize)> = mol.neighbors(ecp_idx);
            let Some((internal_atom, _)) = internal_nbs.first().copied() else {
                continue;
            };
            // External bonds attached to the outer Fragment placeholder node.
            let ext_bonds: Vec<(usize, BondKind)> = mol
                .bonds
                .iter()
                .filter_map(|b| b.other(placeholder_idx).map(|nb| (nb, b.kind)))
                .collect();
            for (ext_atom, ext_kind) in ext_bonds {
                if ext_atom != internal_atom && ext_atom != ecp_idx {
                    mol.add_bond(ext_atom, internal_atom, ext_kind);
                }
            }
            to_remove.insert(placeholder_idx);
            for &ei in ecp_list {
                to_remove.insert(ei);
            }
        }
        if !to_remove.is_empty() {
            let keep: Vec<usize> = (0..mol.atoms.len())
                .filter(|i| !to_remove.contains(i))
                .collect();
            let mut cleaned = mol.extract_subgraph(&keep);
            cleaned.name = mol.name;
            cleaned.comment = mol.comment;
            cleaned.properties = mol.properties;
            mol = cleaned;
        }
    }
    let _ = ext_conn_points;

    Ok(mol)
}

fn parse_cdxml_pos(pos: &str) -> Result<(f64, f64), ChemError> {
    let mut parts = pos.split_whitespace();
    let (Some(xs), Some(ys)) = (parts.next(), parts.next()) else {
        return Err(ChemError::new(format!("Invalid CDXML position '{pos}'")));
    };
    let x = xs
        .parse::<f64>()
        .map_err(|_| ChemError::new("Invalid CDXML x coordinate"))?;
    let y = ys
        .parse::<f64>()
        .map_err(|_| ChemError::new("Invalid CDXML y coordinate"))?;
    if !x.is_finite() || !y.is_finite() {
        return Err(ChemError::new("Non-finite CDXML coordinate"));
    }
    // CDXML screen coordinates have +y downward; flip to Cartesian +y upward.
    Ok((x / CDXML_PT_PER_BOND, -y / CDXML_PT_PER_BOND))
}

struct PendingBond {
    b_id: String,
    e_id: String,
    order: String,
    display: String,
    double_pos: String,
}

fn local_name(name: &str) -> &str {
    name.rsplit(':').next().unwrap_or(name)
}

fn attr_value(attrs: &[(String, String)], key: &str) -> Option<String> {
    attrs.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())
}

enum XmlEvent {
    Start {
        name: String,
        attrs: Vec<(String, String)>,
        self_closing: bool,
    },
    End {
        name: String,
    },
}

struct XmlCursor<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> XmlCursor<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            src: s.as_bytes(),
            pos: 0,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn starts_with(&self, pat: &[u8]) -> bool {
        self.src[self.pos..].starts_with(pat)
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn next_event(&mut self) -> Result<Option<XmlEvent>, ChemError> {
        loop {
            let Some(lt_rel) = self.src[self.pos..].iter().position(|&b| b == b'<') else {
                return Ok(None);
            };
            self.pos += lt_rel;
            if self.starts_with(b"<!--") {
                self.pos += 4;
                let Some(end_rel) = find_bytes(&self.src[self.pos..], b"-->") else {
                    return Err(ChemError::new("Unterminated XML comment"));
                };
                self.pos += end_rel + 3;
                continue;
            }
            if self.starts_with(b"<?") {
                self.pos += 2;
                let Some(end_rel) = find_bytes(&self.src[self.pos..], b"?>") else {
                    return Err(ChemError::new("Unterminated XML processing instruction"));
                };
                self.pos += end_rel + 2;
                continue;
            }
            if self.starts_with(b"<![CDATA[") {
                self.pos += 9;
                let Some(end_rel) = find_bytes(&self.src[self.pos..], b"]]>") else {
                    return Err(ChemError::new("Unterminated CDATA section"));
                };
                self.pos += end_rel + 3;
                continue;
            }
            if self.starts_with(b"<!") {
                return Err(ChemError::new(
                    "Forbidden XML declaration (DTD/ENTITY not allowed)",
                ));
            }
            if self.starts_with(b"</") {
                self.pos += 2;
                self.skip_ws();
                let name = self.read_name()?;
                self.skip_ws();
                if self.peek() != Some(b'>') {
                    return Err(ChemError::new("Expected '>' in closing XML tag"));
                }
                self.pos += 1;
                return Ok(Some(XmlEvent::End { name }));
            }

            // Start or self-closing tag.
            self.pos += 1;
            let name = self.read_name()?;
            let mut attrs = Vec::new();
            let self_closing = loop {
                self.skip_ws();
                match self.peek() {
                    Some(b'/') => {
                        self.pos += 1;
                        if self.peek() != Some(b'>') {
                            return Err(ChemError::new("Expected '>' after '/' in XML tag"));
                        }
                        self.pos += 1;
                        break true;
                    }
                    Some(b'>') => {
                        self.pos += 1;
                        break false;
                    }
                    Some(_) => {
                        let key = self.read_name()?;
                        self.skip_ws();
                        if self.peek() != Some(b'=') {
                            return Err(ChemError::new("Expected '=' after XML attribute name"));
                        }
                        self.pos += 1;
                        self.skip_ws();
                        let val = self.read_attr_value()?;
                        attrs.push((key, val));
                    }
                    None => {
                        return Err(ChemError::new("Unexpected end of input in XML tag"));
                    }
                }
            };
            return Ok(Some(XmlEvent::Start {
                name,
                attrs,
                self_closing,
            }));
        }
    }

    fn read_name(&mut self) -> Result<String, ChemError> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b':' | b'.') {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(ChemError::new("Expected XML element or attribute name"));
        }
        let s = std::str::from_utf8(&self.src[start..self.pos])
            .map_err(|_| ChemError::new("Invalid UTF-8 in XML name"))?;
        Ok(s.to_string())
    }

    fn read_attr_value(&mut self) -> Result<String, ChemError> {
        let quote = match self.peek() {
            Some(q @ (b'"' | b'\'')) => {
                self.pos += 1;
                q
            }
            _ => return Err(ChemError::new("Expected quoted XML attribute value")),
        };
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b == quote {
                let raw = std::str::from_utf8(&self.src[start..self.pos])
                    .map_err(|_| ChemError::new("Invalid UTF-8 in XML attribute value"))?;
                self.pos += 1;
                return decode_xml_entities(raw);
            }
            self.pos += 1;
        }
        Err(ChemError::new("Unterminated XML attribute value"))
    }
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn decode_xml_entities(raw: &str) -> Result<String, ChemError> {
    if !raw.contains('&') {
        return Ok(raw.to_string());
    }
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        let Some(semi) = after.find(';') else {
            return Err(ChemError::new("Unterminated XML entity reference"));
        };
        let entity = &after[..semi];
        match entity {
            "lt" => out.push('<'),
            "gt" => out.push('>'),
            "amp" => out.push('&'),
            "quot" => out.push('"'),
            "apos" => out.push('\''),
            s if s.starts_with("#x") || s.starts_with("#X") => {
                let code = u32::from_str_radix(&s[2..], 16)
                    .map_err(|_| ChemError::new("Invalid hex character reference"))?;
                let ch = char::from_u32(code)
                    .ok_or_else(|| ChemError::new("Invalid Unicode scalar in XML reference"))?;
                out.push(ch);
            }
            s if s.starts_with('#') => {
                let code = s[1..]
                    .parse::<u32>()
                    .map_err(|_| ChemError::new("Invalid decimal character reference"))?;
                let ch = char::from_u32(code)
                    .ok_or_else(|| ChemError::new("Invalid Unicode scalar in XML reference"))?;
                out.push(ch);
            }
            _ => {
                return Err(ChemError::new(format!(
                    "Unsupported or forbidden XML entity '&{entity};'"
                )));
            }
        }
        rest = &after[semi + 1..];
    }
    out.push_str(rest);
    Ok(out)
}
