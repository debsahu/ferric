//! Biopolymer sequence builders for L-peptides and DNA/RNA oligonucleotides.
//!
//! Provenance: original clean-room IUPAC-IUBMB amino acid and nucleic acid
//! monomer connectivity tables with verified natural L-amino acid and
//! β-D-(deoxy)ribofuranoside stereochemistry.

use super::graph::{ChemError, Molecule};
use super::layout::clean_2d;
use super::smiles_inchi::parse_smiles;

/// Standard proteinogenic L-amino acids: `(one_letter, three_letter, n_to_c_repeat_smiles)`.
pub const AMINO_ACIDS: &[(char, &str, &str)] = &[
    ('G', "Gly", "NCC(=O)"),
    ('A', "Ala", "N[C@@H](C)C(=O)"),
    ('V', "Val", "N[C@@H](C(C)C)C(=O)"),
    ('L', "Leu", "N[C@@H](CC(C)C)C(=O)"),
    ('I', "Ile", "N[C@@H]([C@@H](C)CC)C(=O)"),
    ('M', "Met", "N[C@@H](CCSC)C(=O)"),
    ('P', "Pro", "N1CCC[C@H]1C(=O)"),
    ('F', "Phe", "N[C@@H](Cc1ccccc1)C(=O)"),
    ('W', "Trp", "N[C@@H](Cc1c[nH]c2ccccc12)C(=O)"),
    ('S', "Ser", "N[C@@H](CO)C(=O)"),
    ('T', "Thr", "N[C@@H]([C@H](O)C)C(=O)"),
    ('C', "Cys", "N[C@@H](CS)C(=O)"),
    ('Y', "Tyr", "N[C@@H](Cc1ccc(O)cc1)C(=O)"),
    ('N', "Asn", "N[C@@H](CC(=O)N)C(=O)"),
    ('Q', "Gln", "N[C@@H](CCC(=O)N)C(=O)"),
    ('D', "Asp", "N[C@@H](CC(=O)O)C(=O)"),
    ('E', "Glu", "N[C@@H](CCC(=O)O)C(=O)"),
    ('K', "Lys", "N[C@@H](CCCCN)C(=O)"),
    ('R', "Arg", "N[C@@H](CCCNC(=N)N)C(=O)"),
    ('H', "His", "N[C@@H](Cc1cnc[nH]1)C(=O)"),
];

fn lookup_aa(one: char) -> Option<&'static str> {
    let up = one.to_ascii_uppercase();
    AMINO_ACIDS
        .iter()
        .find(|&&(c, _, _)| c == up)
        .map(|&(_, _, smi)| smi)
}

fn lookup_aa_three(three: &str) -> Option<&'static str> {
    AMINO_ACIDS
        .iter()
        .find(|&&(_, t, _)| t.eq_ignore_ascii_case(three))
        .map(|&(_, _, smi)| smi)
}

/// Convert a 1-letter (`ACDEF...`) or hyphenated 3-letter (`Ala-Gly-Ser`) peptide sequence into SMILES.
///
/// Supports optional N-terminal caps (`H-`, `Ac-`) and C-terminal caps (`-OH`, `-NH2`).
pub fn peptide_to_smiles(seq: &str) -> Result<String, ChemError> {
    let mut s = seq.trim();
    if s.is_empty() {
        return Err(ChemError::new("Empty peptide sequence"));
    }

    let mut n_cap = "";
    if let Some(stripped) = s.strip_prefix("Ac-").or_else(|| s.strip_prefix("ac-")) {
        n_cap = "CC(=O)";
        s = stripped;
    } else if let Some(stripped) = s.strip_prefix("H-").or_else(|| s.strip_prefix("h-")) {
        s = stripped;
    }

    let mut c_cap = "O";
    if let Some(stripped) = s.strip_suffix("-NH2").or_else(|| s.strip_suffix("-nh2")) {
        c_cap = "N";
        s = stripped;
    } else if let Some(stripped) = s.strip_suffix("-OH").or_else(|| s.strip_suffix("-oh")) {
        c_cap = "O";
        s = stripped;
    }

    let mut units: Vec<&'static str> = Vec::new();
    if s.contains('-') || s.contains(' ') {
        for tok in s.split(['-', ' ', '\t']).filter(|t| !t.is_empty()) {
            let smi = lookup_aa_three(tok).or_else(|| {
                if tok.len() == 1 {
                    tok.chars().next().and_then(lookup_aa)
                } else {
                    None
                }
            });
            let Some(u) = smi else {
                return Err(ChemError::new(format!("Unknown amino acid code '{tok}'")));
            };
            units.push(u);
        }
    } else {
        for ch in s.chars() {
            if ch.is_whitespace() {
                continue;
            }
            let Some(u) = lookup_aa(ch) else {
                return Err(ChemError::new(format!("Unknown amino acid letter '{ch}'")));
            };
            units.push(u);
        }
    }

    if units.is_empty() {
        return Err(ChemError::new("No residues found in peptide sequence"));
    }

    let mut out = String::from(n_cap);
    let mut next_ring = 1u16;
    for unit in units {
        let (rewritten, used_max) = offset_ring_digits(unit, next_ring);
        out.push_str(&rewritten);
        next_ring = used_max + 1;
    }
    out.push_str(c_cap);
    Ok(out)
}

/// Shift single-digit ring closures in a monomer SMILES starting from `base_digit` (`1..`).
fn offset_ring_digits(smi: &str, base_digit: u16) -> (String, u16) {
    let mut out = String::with_capacity(smi.len() + 8);
    let mut max_used = base_digit.saturating_sub(1);
    let bytes = smi.as_bytes();
    let mut i = 0;
    let mut in_bracket = false;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'[' {
            in_bracket = true;
            out.push('[');
            i += 1;
        } else if b == b']' {
            in_bracket = false;
            out.push(']');
            i += 1;
        } else if !in_bracket && b.is_ascii_digit() {
            let d = (b - b'0') as u16;
            let mapped = base_digit + d - 1;
            if mapped > max_used {
                max_used = mapped;
            }
            if mapped < 10 {
                out.push((b'0' + mapped as u8) as char);
            } else {
                out.push('%');
                out.push_str(&mapped.to_string());
            }
            i += 1;
        } else {
            out.push(b as char);
            i += 1;
        }
    }
    (out, max_used)
}

/// Build a 2D `Molecule` from a peptide sequence.
pub fn build_peptide_2d(seq: &str) -> Result<Molecule, ChemError> {
    let smi = peptide_to_smiles(seq)?;
    let mut mol = parse_smiles(&smi)?;
    mol.name = seq.trim().to_string();
    clean_2d(&mut mol);
    Ok(mol)
}

fn nucleobase_smiles(base: char, is_dna: bool) -> Result<&'static str, ChemError> {
    match (base.to_ascii_uppercase(), is_dna) {
        ('A', _) => Ok("n1cnc2c(N)ncnc12"),
        ('G', _) => Ok("n1cnc2c(=O)[nH]c(N)nc12"),
        ('C', _) => Ok("n1ccc(N)nc1=O"),
        ('T', true) => Ok("n1cc(C)c(=O)[nH]c1=O"),
        ('U', false) => Ok("n1ccc(=O)[nH]c1=O"),
        ('T', false) => Ok("n1cc(C)c(=O)[nH]c1=O"),
        ('U', true) => Ok("n1ccc(=O)[nH]c1=O"),
        (other, _) => Err(ChemError::new(format!("Unknown nucleobase '{other}'"))),
    }
}

/// Convert a 5'->3' DNA (`A, C, G, T`) or RNA (`A, C, G, U`) sequence into SMILES.
///
/// Accepts optional `5'-`, `-3'`, and 5'-phosphate `p` prefix (e.g., `5'-pATGC-3'`).
/// Uses natural β-D-2'-deoxyribofuranose (`1'R, 3'S, 4'R`) for DNA and
/// β-D-ribofuranose (`1'R, 2'R, 3'S, 4'R`) for RNA.
pub fn oligonucleotide_to_smiles(seq: &str, is_dna: bool) -> Result<String, ChemError> {
    let mut s = seq.trim();
    if let Some(rest) = s.strip_prefix("5'-").or_else(|| s.strip_prefix("5'")) {
        s = rest;
    }
    if let Some(rest) = s.strip_suffix("-3'").or_else(|| s.strip_suffix("3'")) {
        s = rest;
    }
    let has_5p_phosphate = s.starts_with('p') || s.starts_with('P');
    if has_5p_phosphate {
        s = &s[1..];
    }

    let letters: Vec<char> = s
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '-' && *c != '\'')
        .collect();
    if letters.is_empty() {
        return Err(ChemError::new("Empty oligonucleotide sequence"));
    }

    let mut out = if has_5p_phosphate {
        String::from("O=P(O)(O)OC")
    } else {
        String::from("OC")
    };
    let mut next_ring = 1u16;
    for (idx, base) in letters.iter().enumerate() {
        let base_smi = nucleobase_smiles(*base, is_dna)?;
        let (base_rw, used_b) = offset_ring_digits(base_smi, next_ring);
        next_ring = used_b + 1;
        let sr = next_ring;
        next_ring += 1;
        let ring_tok = if sr < 10 {
            sr.to_string()
        } else {
            format!("%{sr}")
        };
        // Verified natural β-D furanose stereochemistry (5'-C5' -> C4' -> O4' -> C1'(base) -> C2' -> C3'-3'O):
        // - DNA 2'-deoxyadenosine: Nc1ncnc2c1ncn2[C@H]1C[C@H](O)[C@@H](CO)O1  (1'R, 3'S, 4'R)
        // - RNA adenosine:         Nc1ncnc2c1ncn2[C@@H]1O[C@H](CO)[C@@H](O)[C@H]1O  (1'R, 2'R, 3'S, 4'R)
        let sugar = if is_dna {
            format!("[C@H]{ring_tok}O[C@@H]({base_rw})C[C@@H]{ring_tok}")
        } else {
            format!("[C@H]{ring_tok}O[C@@H]({base_rw})[C@H](O)[C@@H]{ring_tok}")
        };
        out.push_str(&sugar);
        if idx + 1 < letters.len() {
            out.push_str("OP(=O)(O)OC");
        } else {
            out.push('O');
        }
    }
    Ok(out)
}

/// Build a 2D `Molecule` from a DNA or RNA oligonucleotide sequence.
pub fn build_oligonucleotide_2d(seq: &str, is_dna: bool) -> Result<Molecule, ChemError> {
    let smi = oligonucleotide_to_smiles(seq, is_dna)?;
    let mut mol = parse_smiles(&smi)?;
    mol.name = seq.trim().to_string();
    clean_2d(&mut mol);
    Ok(mol)
}

/// Parse a peptide, DNA, or RNA biopolymer sequence into a 2D `Molecule`.
///
/// Accepts explicit prefixes (`PEPTIDE:`, `DNA:`, `RNA:`) or infers the type from the alphabet.
pub fn parse_biopolymer_sequence(text: &str) -> Result<Molecule, ChemError> {
    let t = text.trim();
    if t.is_empty() {
        return Err(ChemError::new("Empty biopolymer sequence"));
    }
    if let Some(rest) = t.strip_prefix("DNA:").or_else(|| t.strip_prefix("dna:")) {
        return build_oligonucleotide_2d(rest, true);
    }
    if let Some(rest) = t.strip_prefix("RNA:").or_else(|| t.strip_prefix("rna:")) {
        return build_oligonucleotide_2d(rest, false);
    }
    if let Some(rest) = t
        .strip_prefix("PEPTIDE:")
        .or_else(|| t.strip_prefix("peptide:"))
    {
        return build_peptide_2d(rest);
    }
    if t.starts_with("5'") || t.ends_with("3'") {
        let is_rna = t.contains('U') || t.contains('u');
        return build_oligonucleotide_2d(t, !is_rna);
    }
    if t.contains('-') || t.contains(' ') {
        return build_peptide_2d(t);
    }
    let upper: Vec<char> = t.chars().map(|c| c.to_ascii_uppercase()).collect();
    let all_rna = upper.iter().all(|c| matches!(c, 'A' | 'C' | 'G' | 'U'));
    let all_dna = upper.iter().all(|c| matches!(c, 'A' | 'C' | 'G' | 'T'));
    if all_rna && upper.contains(&'U') {
        build_oligonucleotide_2d(t, false)
    } else if all_dna && upper.len() >= 4 && upper.contains(&'T') {
        build_oligonucleotide_2d(t, true)
    } else {
        build_peptide_2d(t)
    }
}
