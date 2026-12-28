//! Clean-room analytical chemistry molecular graph, SMILES I/O, SSSR rings,
//! Hückel aromaticity, CIP stereochemistry, and 2D coordinate layout.
//!
//! Provenance (open specifications and peer-reviewed literature):
//! - OpenSMILES Specification v1.0 (Craig A. James et al.).
//! - Horton (1987) *SIAM J. Comput.* 16(2), 358–366 & Hanser, Jauffret, Kaufmann
//!   (1996) *J. Chem. Inf. Comput. Sci.* 36(6), 1146–1152 (SSSR / minimum cycle basis).
//! - Hückel (1931) `4n + 2` π-electron aromaticity rules.
//! - IUPAC Recommendations 2013 P-92 Cahn–Ingold–Prelog `(R)/(S)` and `(E)/(Z)`
//!   priority rules; Hanson et al. (2018) *J. Chem. Inf. Model.* 58(9), 1755–1765.
//! - Regular-polygon ring & BFS substituent 2D layout (original clean-room design).

pub mod conformer_gen;
pub mod conformer_gnn_3d;
pub mod conformer_shifts;
pub mod elucidation;
pub mod familiarity;
pub mod heteronuclei_nmrexp;
pub mod isomer_search;
pub mod iupac_naming;
pub mod jcamp_spec1d;
pub mod mass_props;
pub mod nmr_gnn;
pub mod nmr_predict;
pub mod stoichiometry;
pub mod structure_gen;
pub mod structure_gen_guided;

use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum AtomStereoTag {
    #[default]
    None,
    TetrahedralCcw,
    TetrahedralCw,
    R,
    S,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum BondStereoTag {
    #[default]
    None,
    Up,
    Down,
    Either,
    Cis,
    Trans,
    Slash,
    Backslash,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalytAtom {
    pub element: String,
    pub isotope: Option<u16>,
    pub formal_charge: i8,
    pub implicit_h: Option<u8>,
    pub x: f64,
    pub y: f64,
    pub stereo_tag: AtomStereoTag,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub smiles_neighbor_order: Vec<usize>,
}

impl AnalytAtom {
    pub fn new(element: &str) -> Self {
        Self {
            element: normalize_element_symbol(element),
            isotope: None,
            formal_charge: 0,
            implicit_h: None,
            x: 0.0,
            y: 0.0,
            stereo_tag: AtomStereoTag::None,
            smiles_neighbor_order: Vec::new(),
        }
    }

    pub fn with_coords(mut self, x: f64, y: f64) -> Self {
        self.x = x;
        self.y = y;
        self
    }

    pub fn with_charge(mut self, charge: i8) -> Self {
        self.formal_charge = charge;
        self
    }

    pub fn with_isotope(mut self, isotope: u16) -> Self {
        self.isotope = Some(isotope);
        self
    }

    pub fn with_implicit_h(mut self, h: u8) -> Self {
        self.implicit_h = Some(h);
        self
    }

    pub fn with_stereo(mut self, stereo: AtomStereoTag) -> Self {
        self.stereo_tag = stereo;
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnalytBond {
    pub a: usize,
    pub b: usize,
    pub order: u8,
    pub aromatic: bool,
    pub stereo: BondStereoTag,
}

impl AnalytBond {
    pub fn new(a: usize, b: usize, order: u8) -> Self {
        Self {
            a,
            b,
            order,
            aromatic: false,
            stereo: BondStereoTag::None,
        }
    }

    pub fn single(a: usize, b: usize) -> Self {
        Self::new(a, b, 1)
    }

    pub fn double(a: usize, b: usize) -> Self {
        Self::new(a, b, 2)
    }

    pub fn triple(a: usize, b: usize) -> Self {
        Self::new(a, b, 3)
    }

    pub fn aromatic_bond(a: usize, b: usize, kekule_order: u8) -> Self {
        Self {
            a,
            b,
            order: kekule_order.clamp(1, 2),
            aromatic: true,
            stereo: BondStereoTag::None,
        }
    }

    pub fn with_stereo(mut self, stereo: BondStereoTag) -> Self {
        self.stereo = stereo;
        self
    }

    pub fn other(&self, idx: usize) -> Option<usize> {
        if self.a == idx {
            Some(self.b)
        } else if self.b == idx {
            Some(self.a)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AnalytMol {
    pub atoms: Vec<AnalytAtom>,
    pub bonds: Vec<AnalytBond>,
    pub name: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PerceivedStereo {
    pub atom_rs: HashMap<usize, char>,
    pub bond_ez: HashMap<usize, char>,
}

pub const SMILES_BRACKET_H_SENTINEL: usize = usize::MAX;
const SMILES_RING_SLOT_SENTINEL: usize = usize::MAX - 1;
pub(crate) const SMILES_LONE_PAIR_SENTINEL: usize = usize::MAX - 2;

pub fn normalize_element_symbol(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed == "*" {
        return "*".to_string();
    }
    let letters: String = trimmed
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .collect();
    if letters.is_empty() {
        return trimmed.to_string();
    }
    let mut chars = letters.chars();
    let first = chars.next().unwrap().to_ascii_uppercase();
    let mut out = String::with_capacity(letters.len());
    out.push(first);
    for c in chars {
        out.push(c.to_ascii_lowercase());
    }
    out
}

pub fn atomic_number(el: &str) -> u8 {
    match normalize_element_symbol(el).as_str() {
        "H" | "D" | "T" => 1,
        "He" => 2,
        "Li" => 3,
        "Be" => 4,
        "B" => 5,
        "C" => 6,
        "N" => 7,
        "O" => 8,
        "F" => 9,
        "Ne" => 10,
        "Na" => 11,
        "Mg" => 12,
        "Al" => 13,
        "Si" => 14,
        "P" => 15,
        "S" => 16,
        "Cl" => 17,
        "Ar" => 18,
        "K" => 19,
        "Ca" => 20,
        "Sc" => 21,
        "Ti" => 22,
        "V" => 23,
        "Cr" => 24,
        "Mn" => 25,
        "Fe" => 26,
        "Co" => 27,
        "Ni" => 28,
        "Cu" => 29,
        "Zn" => 30,
        "Ga" => 31,
        "Ge" => 32,
        "As" => 33,
        "Se" => 34,
        "Br" => 35,
        "Kr" => 36,
        "Rb" => 37,
        "Sr" => 38,
        "Y" => 39,
        "Zr" => 40,
        "Nb" => 41,
        "Mo" => 42,
        "Tc" => 43,
        "Ru" => 44,
        "Rh" => 45,
        "Pd" => 46,
        "Ag" => 47,
        "Cd" => 48,
        "In" => 49,
        "Sn" => 50,
        "Sb" => 51,
        "Te" => 52,
        "I" => 53,
        "Xe" => 54,
        "Cs" => 55,
        "Ba" => 56,
        "La" => 57,
        "Ce" => 58,
        "Pr" => 59,
        "Nd" => 60,
        "Pm" => 61,
        "Sm" => 62,
        "Eu" => 63,
        "Gd" => 64,
        "Tb" => 65,
        "Dy" => 66,
        "Ho" => 67,
        "Er" => 68,
        "Tm" => 69,
        "Yb" => 70,
        "Lu" => 71,
        "Hf" => 72,
        "Ta" => 73,
        "W" => 74,
        "Re" => 75,
        "Os" => 76,
        "Ir" => 77,
        "Pt" => 78,
        "Au" => 79,
        "Hg" => 80,
        "Tl" => 81,
        "Pb" => 82,
        "Bi" => 83,
        "Po" => 84,
        "At" => 85,
        "Rn" => 86,
        "Fr" => 87,
        "Ra" => 88,
        "Ac" => 89,
        "Th" => 90,
        "Pa" => 91,
        "U" => 92,
        "Np" => 93,
        "Pu" => 94,
        "Am" => 95,
        "Cm" => 96,
        "Bk" => 97,
        "Cf" => 98,
        "Es" => 99,
        "Fm" => 100,
        "Md" => 101,
        "No" => 102,
        "Lr" => 103,
        "Rf" => 104,
        "Db" => 105,
        "Sg" => 106,
        "Bh" => 107,
        "Hs" => 108,
        "Mt" => 109,
        "Ds" => 110,
        "Rg" => 111,
        "Cn" => 112,
        "Nh" => 113,
        "Fl" => 114,
        "Mc" => 115,
        "Lv" => 116,
        "Ts" => 117,
        "Og" => 118,
        _ => 0,
    }
}

pub fn is_metal_element(el: &str) -> bool {
    let z = atomic_number(el);
    matches!(
        z,
        3..=4 | 11..=13 | 19..=31 | 37..=50 | 55..=84 | 87..=116
    )
}

pub fn standard_valences(el: &str, charge: i8) -> &'static [u8] {
    match normalize_element_symbol(el).as_str() {
        "H" | "D" | "T" => match charge {
            0 => &[1],
            _ => &[0],
        },
        "B" => match charge {
            -1 => &[4],
            1 => &[2],
            _ => &[3],
        },
        "C" => match charge {
            -1 | 1 => &[3],
            _ => &[4],
        },
        "N" => match charge {
            -1 => &[2],
            1 => &[4],
            _ => &[3],
        },
        "O" => match charge {
            -1 => &[1],
            1 => &[3],
            _ => &[2],
        },
        "F" => match charge {
            -1 => &[0],
            1 => &[2],
            _ => &[1],
        },
        "Si" => match charge {
            -1 | 1 => &[3],
            _ => &[4],
        },
        "P" => match charge {
            -1 => &[2, 4],
            1 => &[4],
            _ => &[3, 5],
        },
        "S" => match charge {
            -1 => &[1, 3, 5],
            1 => &[3, 5],
            _ => &[2, 4, 6],
        },
        "Cl" | "Br" | "I" => match charge {
            -1 => &[0],
            1 => &[2],
            _ => &[1],
        },
        "Se" => match charge {
            -1 => &[1],
            1 => &[3],
            _ => &[2, 4, 6],
        },
        "Te" => match charge {
            -1 => &[1],
            _ => &[2, 4, 6],
        },
        "As" | "Sb" => match charge {
            1 => &[4],
            _ => &[3, 5],
        },
        "Ge" | "Sn" => &[4],
        "Li" | "Na" | "K" | "Rb" | "Cs" => match charge {
            1 => &[0],
            _ => &[1],
        },
        "Be" | "Mg" | "Ca" | "Sr" | "Ba" => match charge {
            2 => &[0],
            _ => &[2],
        },
        "Al" | "Ga" | "In" => match charge {
            3 => &[0],
            _ => &[3],
        },
        _ => &[],
    }
}

fn is_metal_or_boron_symbol(el: &str) -> bool {
    matches!(
        atomic_number(el),
        3 | 4 | 5 | 11..=13 | 19..=31 | 37..=50 | 55..=83 | 87..=112
    )
}

fn is_metal_carbonyl_oxygen_analyt(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    o_idx: usize,
) -> bool {
    if adj[o_idx].len() != 1 {
        return false;
    }
    let (c_idx, bi) = adj[o_idx][0];
    if mol.bonds[bi].order != 3 || mol.atoms[c_idx].element != "C" {
        return false;
    }
    adj[c_idx]
        .iter()
        .any(|&(m_idx, _)| is_metal_or_boron_symbol(&mol.atoms[m_idx].element))
}

/// Normalize pentavalent neutral nitrogen groups (`R-N(=O)=O` -> `R-[N+](=O)[O-]`,
/// `R3N=O` -> `R3[N+][O-]`, azides `R-N=N#N` -> `R-N=[N+]=[N-]`, and diazo `C=N#N` -> `C=[N+]=[N-]`).
pub(crate) fn normalize_pentavalent_nitro_analyt(mol: &mut AnalytMol) {
    let adj = mol.adjacency();
    let mut updates: Vec<(usize, usize, usize, u8)> = Vec::new();
    for (idx, atom) in mol.atoms.iter().enumerate() {
        if atom.element != "N" || atom.formal_charge != 0 || mol.implicit_h_count(idx) != 0 {
            continue;
        }
        if mol.bond_order_sum(idx) != 5 {
            continue;
        }
        let mut double_ox: Vec<(usize, usize)> = Vec::new();
        let mut triple_term_n: Vec<(usize, usize)> = Vec::new();
        for &(nb, bi) in &adj[idx] {
            let bond = &mol.bonds[bi];
            let nb_atom = &mol.atoms[nb];
            if !bond.aromatic
                && bond.order == 2
                && nb_atom.element == "O"
                && nb_atom.formal_charge == 0
                && adj[nb].len() == 1
                && mol.implicit_h_count(nb) == 0
            {
                double_ox.push((nb, bi));
            } else if !bond.aromatic
                && bond.order == 3
                && nb_atom.element == "N"
                && nb_atom.formal_charge == 0
                && adj[nb].len() == 1
                && mol.implicit_h_count(nb) == 0
            {
                triple_term_n.push((nb, bi));
            }
        }
        if !double_ox.is_empty() {
            double_ox.sort_by_key(|&(o_idx, _)| (mol.atoms[o_idx].isotope, o_idx));
            let (o_neg_idx, o_neg_bi) = double_ox[0];
            updates.push((idx, o_neg_idx, o_neg_bi, 1));
        } else if !triple_term_n.is_empty() {
            triple_term_n.sort_by_key(|&(n_idx, _)| (mol.atoms[n_idx].isotope, n_idx));
            let (n_neg_idx, n_neg_bi) = triple_term_n[0];
            updates.push((idx, n_neg_idx, n_neg_bi, 2));
        }
    }
    for (n_idx, neg_idx, neg_bi, new_order) in updates {
        mol.atoms[n_idx].formal_charge = 1;
        mol.atoms[n_idx].implicit_h = Some(0);
        mol.atoms[neg_idx].formal_charge = -1;
        mol.atoms[neg_idx].implicit_h = Some(0);
        mol.bonds[neg_bi].order = new_order;
        mol.bonds[neg_bi].aromatic = false;
    }
}

/// Fail closed on neutral closed-shell organic hypervalence (`C > 4`, `N > 3`, `O > 2`),
/// while permitting charged species (e.g. `[NH4+]`, `[O-]`), normalized pentavalent N
/// (nitro, N-oxide, azide, diazo), hypervalent `P`/`S`/`I`/`Xe`, boron/metal donor
/// complexes, and metal carbonyl ligands (`M-C#O`).
pub(crate) fn validate_standard_neutral_valence_analyt(mol: &AnalytMol) -> Result<(), String> {
    let adj = mol.adjacency();
    for (idx, atom) in mol.atoms.iter().enumerate() {
        if atom.formal_charge != 0 {
            continue;
        }
        let max_neutral = match atom.element.as_str() {
            "C" => 4u16,
            "N" => 3u16,
            "O" => 2u16,
            _ => continue,
        };
        if atom.element == "O" && is_metal_carbonyl_oxygen_analyt(mol, &adj, idx) {
            continue;
        }
        let has_donor_bond = adj[idx]
            .iter()
            .any(|&(nb, _)| is_metal_or_boron_symbol(&mol.atoms[nb].element));
        let bos: u16 = adj[idx]
            .iter()
            .filter(|&&(nb, _)| !is_metal_or_boron_symbol(&mol.atoms[nb].element))
            .map(|&(_, bi)| u16::from(mol.bonds[bi].order))
            .sum();
        let ih = if has_donor_bond && u16::from(mol.bond_order_sum(idx)) > max_neutral {
            0
        } else {
            u16::from(mol.implicit_h_count(idx))
        };
        let total = bos.saturating_add(ih);
        if bos > max_neutral || total > max_neutral {
            return Err(format!(
                "standard-valence violation on neutral {} (atom {idx}): bond order sum {bos}, total valence {total} > {max_neutral}",
                atom.element
            ));
        }
    }
    Ok(())
}

/// Returns true if `idx` is a 3-coordinate pyramidal stereogenic heteroatom bearing a
/// non-bonding lone pair (e.g., sulfoxides `R-S(=O)-R'`, sulfonium ions, pyramidal phosphines).
pub(crate) fn is_pyramidal_lone_pair_center(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    idx: usize,
) -> bool {
    let Some(atom) = mol.atoms.get(idx) else {
        return false;
    };
    if !matches!(atom.element.as_str(), "S" | "Se" | "Te" | "P" | "As") {
        return false;
    }
    if adj[idx].len() != 3 || mol.implicit_h_count(idx) != 0 {
        return false;
    }
    !adj[idx].iter().any(|&(_, bi)| mol.bonds[bi].aromatic)
}

/// Returns true if `idx` is a doubly bonded nitrogen with one single-bonded substituent and
/// no implicit hydrogen (oxime `C=N-OH`, imine `C=N-R`, hydrazone), where a lone pair acts as
/// the lowest-priority (`Z = 0`) CIP substituent.
pub(crate) fn is_double_bond_lone_pair_n(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    idx: usize,
) -> bool {
    let Some(atom) = mol.atoms.get(idx) else {
        return false;
    };
    atom.element == "N" && adj[idx].len() == 2 && mol.implicit_h_count(idx) == 0
}

/// Return the neighbor indices of tetrahedral (4-coord) or pyramidal lone-pair (3-coord S/P/Se/Te/As)
/// atom `center`, ordered from highest CIP priority (`index 0`) to lowest (`index 3`).
///
/// Implicit hydrogen is represented by [`SMILES_BRACKET_H_SENTINEL`] and a pyramidal lone pair by
/// [`SMILES_LONE_PAIR_SENTINEL`]. Returns `None` if `center` is not a supported stereocenter or
/// has an unresolvable CIP tie.
pub(crate) fn cip_ranked_neighbors(
    mol: &AnalytMol,
    center: usize,
    perceived: &PerceivedStereo,
) -> Option<Vec<usize>> {
    if center >= mol.atoms.len() {
        return None;
    }
    let adj = mol.adjacency();
    let nbs: Vec<usize> = adj[center].iter().map(|&(v, _)| v).collect();
    let ih = mol.implicit_h_count(center) as usize;
    let mut ligand_ids: Vec<usize> = if nbs.len() + ih == 4 && (nbs.len() == 3 || nbs.len() == 4) {
        let mut l = nbs;
        if l.len() == 3 {
            l.push(SMILES_BRACKET_H_SENTINEL);
        }
        l
    } else if is_pyramidal_lone_pair_center(mol, &adj, center) {
        let mut l = nbs;
        l.push(SMILES_LONE_PAIR_SENTINEL);
        l
    } else {
        return None;
    };
    let (prios, _) = rank_cip_ligands_full(mol, &adj, center, &ligand_ids, perceived, true)?;
    let mut ordered = vec![0usize; ligand_ids.len()];
    for (i, &rank) in prios.iter().enumerate() {
        ordered[rank] = ligand_ids[i];
    }
    let _ = &mut ligand_ids;
    Some(ordered)
}

/// Return the highest-CIP-priority substituent `(u_hi, v_hi)` on each end of non-aromatic double
/// bond `bond_idx` (supporting alkenes, tetrasubstituted alkenes, imines, and oximes `C=N-OH`).
///
/// Implicit hydrogen is represented by [`SMILES_BRACKET_H_SENTINEL`]. A nitrogen lone pair on an
/// oxime/imine is modeled as `Z = 0` so the real substituent is always selected. Returns `None`
/// if either end has a CIP tie or invalid valence.
pub(crate) fn cip_top_double_bond_substituents(
    mol: &AnalytMol,
    bond_idx: usize,
    perceived: &PerceivedStereo,
) -> Option<(usize, usize)> {
    let b = mol.bonds.get(bond_idx)?;
    if b.order != 2 || b.aromatic {
        return None;
    }
    let adj = mol.adjacency();
    let u = b.a;
    let v = b.b;
    let mut u_ligs: Vec<usize> = adj[u].iter().map(|&(x, _)| x).filter(|&x| x != v).collect();
    let mut v_ligs: Vec<usize> = adj[v].iter().map(|&(x, _)| x).filter(|&x| x != u).collect();
    if u_ligs.len() == 1 {
        if mol.implicit_h_count(u) > 0 {
            u_ligs.push(SMILES_BRACKET_H_SENTINEL);
        } else if is_double_bond_lone_pair_n(mol, &adj, u) {
            u_ligs.push(SMILES_LONE_PAIR_SENTINEL);
        }
    }
    if v_ligs.len() == 1 {
        if mol.implicit_h_count(v) > 0 {
            v_ligs.push(SMILES_BRACKET_H_SENTINEL);
        } else if is_double_bond_lone_pair_n(mol, &adj, v) {
            v_ligs.push(SMILES_LONE_PAIR_SENTINEL);
        }
    }
    if u_ligs.len() != 2 || v_ligs.len() != 2 {
        return None;
    }
    let (u_prios, _) = rank_cip_ligands_full(mol, &adj, u, &u_ligs, perceived, true)?;
    let (v_prios, _) = rank_cip_ligands_full(mol, &adj, v, &v_ligs, perceived, true)?;
    let u_hi = u_ligs[u_prios.iter().position(|&p| p == 0)?];
    let v_hi = v_ligs[v_prios.iter().position(|&p| p == 0)?];
    Some((u_hi, v_hi))
}

fn is_protium_atom(atom: &AnalytAtom) -> bool {
    atom.element == "H" && atom.isotope.is_none_or(|iso| iso == 1)
}

fn is_organic_subset(el: &str) -> bool {
    matches!(
        el,
        "B" | "C" | "N" | "O" | "P" | "S" | "F" | "Cl" | "Br" | "I"
    )
}

fn default_organic_valences(el: &str) -> &'static [u8] {
    match el {
        "B" => &[3],
        "C" => &[4],
        "N" => &[3, 5],
        "O" => &[2],
        "P" => &[3, 5],
        "S" => &[2, 4, 6],
        "F" | "Cl" | "Br" | "I" => &[1],
        _ => &[],
    }
}

impl AnalytMol {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_atom(&mut self, atom: AnalytAtom) -> usize {
        let idx = self.atoms.len();
        self.atoms.push(atom);
        idx
    }

    pub fn add_bond(&mut self, bond: AnalytBond) -> usize {
        let idx = self.bonds.len();
        self.bonds.push(bond);
        idx
    }

    pub fn adjacency(&self) -> Vec<Vec<(usize, usize)>> {
        let mut adj = vec![Vec::new(); self.atoms.len()];
        for (bi, b) in self.bonds.iter().enumerate() {
            if b.a < self.atoms.len() && b.b < self.atoms.len() && b.a != b.b {
                adj[b.a].push((b.b, bi));
                adj[b.b].push((b.a, bi));
            }
        }
        adj
    }

    pub fn bond_between(&self, u: usize, v: usize) -> Option<usize> {
        self.bonds
            .iter()
            .position(|b| (b.a == u && b.b == v) || (b.a == v && b.b == u))
    }

    pub fn bond_order_sum(&self, idx: usize) -> u8 {
        let mut sum: u16 = 0;
        for b in &self.bonds {
            if b.a == idx || b.b == idx {
                sum += u16::from(b.order);
            }
        }
        sum.min(u16::from(u8::MAX)) as u8
    }

    pub fn implicit_h_count(&self, idx: usize) -> u8 {
        let Some(atom) = self.atoms.get(idx) else {
            return 0;
        };
        if let Some(h) = atom.implicit_h {
            return h;
        }
        if atom.element == "H" || atom.element == "D" || atom.element == "T" || atom.element == "*"
        {
            return 0;
        }
        if is_metal_element(&atom.element) {
            return 0;
        }
        let bos = self.bond_order_sum(idx);
        let vals = standard_valences(&atom.element, atom.formal_charge);
        for &v in vals {
            if v >= bos {
                return v - bos;
            }
        }
        0
    }

    pub fn explicit_protium_neighbors(&self, idx: usize) -> usize {
        let mut count = 0usize;
        for b in &self.bonds {
            if let Some(nb) = b.other(idx) {
                if self.atoms.get(nb).is_some_and(is_protium_atom) {
                    count += 1;
                }
            }
        }
        count
    }

    pub fn total_h_count(&self, idx: usize) -> u8 {
        let Some(atom) = self.atoms.get(idx) else {
            return 0;
        };
        if atom.element == "H" || atom.element == "D" || atom.element == "T" {
            return 0;
        }
        self.implicit_h_count(idx)
            .saturating_add(self.explicit_protium_neighbors(idx).min(u8::MAX as usize) as u8)
    }

    /// Computes a Smallest Set of Smallest Rings (SSSR) using Horton's shortest-path
    /// candidate generation and GF(2) Gaussian elimination on edge-incidence vectors.
    pub fn sssr_rings(&self) -> Vec<Vec<usize>> {
        let n = self.atoms.len();
        let m = self.bonds.len();
        if n < 3 || m < 3 {
            return Vec::new();
        }
        let adj = self.adjacency();

        // Count connected components for cyclomatic number.
        let mut seen = vec![false; n];
        let mut comps = 0usize;
        for start in 0..n {
            if seen[start] {
                continue;
            }
            comps += 1;
            let mut q = VecDeque::new();
            q.push_back(start);
            seen[start] = true;
            while let Some(u) = q.pop_front() {
                for &(v, _) in &adj[u] {
                    if !seen[v] {
                        seen[v] = true;
                        q.push_back(v);
                    }
                }
            }
        }
        let target_rank = (m + comps).saturating_sub(n);
        if target_rank == 0 {
            return Vec::new();
        }

        // Generate candidate cycles: for each edge (u, v), shortest path u -> v excluding edge.
        let mut candidates: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
        let mut seen_edge_sets: HashSet<Vec<usize>> = HashSet::new();

        for root in 0..n {
            // BFS tree from root to build Horton candidates (v, e) for each non-tree edge.
            let mut dist = vec![usize::MAX; n];
            let mut parent = vec![usize::MAX; n];
            let mut parent_edge = vec![usize::MAX; n];
            let mut q = VecDeque::new();
            dist[root] = 0;
            q.push_back(root);
            while let Some(u) = q.pop_front() {
                for &(v, bi) in &adj[u] {
                    if dist[v] == usize::MAX {
                        dist[v] = dist[u] + 1;
                        parent[v] = u;
                        parent_edge[v] = bi;
                        q.push_back(v);
                    }
                }
            }
            for (bi, b) in self.bonds.iter().enumerate() {
                if dist[b.a] == usize::MAX || dist[b.b] == usize::MAX {
                    continue;
                }
                if parent_edge[b.a] == bi || parent_edge[b.b] == bi {
                    continue;
                }
                // Trace paths to root.
                let mut pa = Vec::new();
                let mut ea = Vec::new();
                let mut cur = b.a;
                while cur != root {
                    pa.push(cur);
                    ea.push(parent_edge[cur]);
                    cur = parent[cur];
                }
                pa.push(root);
                let mut pb = Vec::new();
                let mut eb = Vec::new();
                cur = b.b;
                while cur != root {
                    pb.push(cur);
                    eb.push(parent_edge[cur]);
                    cur = parent[cur];
                }
                pb.push(root);
                // Must share only `root` to be an elementary cycle.
                let pa_set: HashSet<usize> = pa[..pa.len() - 1].iter().copied().collect();
                if pb[..pb.len() - 1].iter().any(|x| pa_set.contains(x)) {
                    continue;
                }
                let mut ring_atoms = Vec::with_capacity(pa.len() + pb.len() - 1);
                ring_atoms.extend_from_slice(&pa);
                for &x in pb[..pb.len() - 1].iter().rev() {
                    ring_atoms.push(x);
                }
                let mut ring_edges = Vec::with_capacity(ea.len() + eb.len() + 1);
                ring_edges.extend_from_slice(&ea);
                ring_edges.extend_from_slice(&eb);
                ring_edges.push(bi);
                ring_edges.sort_unstable();
                if seen_edge_sets.insert(ring_edges.clone()) {
                    candidates.push((ring_atoms, ring_edges));
                }
            }
        }

        // Sort candidates by ring size, then canonical atom sequence for determinism.
        candidates.sort_by(|a, b| a.1.len().cmp(&b.1.len()).then_with(|| a.1.cmp(&b.1)));

        // GF(2) Gaussian elimination over sparse/word bitvectors.
        let words = m.div_ceil(64);
        let mut basis: Vec<(usize, Vec<u64>)> = Vec::with_capacity(target_rank);
        let mut result: Vec<Vec<usize>> = Vec::with_capacity(target_rank);

        for (ring_atoms, ring_edges) in candidates {
            let mut vec = vec![0u64; words];
            for &ei in &ring_edges {
                vec[ei / 64] |= 1u64 << (ei % 64);
            }
            for (piv, bvec) in &basis {
                if (vec[piv / 64] >> (piv % 64)) & 1 == 1 {
                    for (w, &bw) in vec.iter_mut().zip(bvec.iter()) {
                        *w ^= bw;
                    }
                }
            }
            if let Some(piv) = find_first_set_bit(&vec) {
                basis.push((piv, vec));
                result.push(ring_atoms);
                if result.len() == target_rank {
                    break;
                }
            }
        }

        result
    }

    /// Perceives Hückel `4n + 2` aromaticity flags by delegating block/cycle
    /// enumeration to `crate::chem_mol::stereo::perceive_huckel_graph_aromaticity`
    /// with the exact pi-electron contribution rules in Spec 26 §3.3.
    pub fn perceive_aromaticity_flags(&self) -> (Vec<bool>, Vec<bool>) {
        let n = self.atoms.len();
        let m = self.bonds.len();
        if n == 0 || m == 0 {
            return (vec![false; n], vec![false; m]);
        }
        let adj = self.adjacency();
        let cov_edges: Vec<(usize, usize, usize)> = self
            .bonds
            .iter()
            .enumerate()
            .filter(|(_, b)| {
                b.order > 0
                    && b.a < n
                    && b.b < n
                    && b.a != b.b
                    && !is_protium_atom(&self.atoms[b.a])
                    && !is_protium_atom(&self.atoms[b.b])
            })
            .map(|(bi, b)| (b.a, b.b, bi))
            .collect();

        let pi_contrib_in_block = |atom_idx: usize,
                                   block_bonds: &BTreeSet<usize>|
         -> Option<usize> {
            let atom = &self.atoms[atom_idx];
            let el = atom.element.as_str();
            if !matches!(el, "C" | "N" | "O" | "S" | "Se" | "Te" | "B" | "P" | "As") {
                return None;
            }
            let block_unkekulized = {
                let mut any_arom = false;
                let mut any_dbl = false;
                for &bi in block_bonds {
                    if let Some(b) = self.bonds.get(bi) {
                        if b.aromatic {
                            any_arom = true;
                        }
                        if b.order == 2 {
                            any_dbl = true;
                        }
                    }
                }
                any_arom && !any_dbl
            };

            let mut total_heavy_deg = 0usize;
            let mut endo_block_double = 0usize;
            let mut endo_block_arom = 0usize;
            let mut exo_double_hetero = false;

            for &(nb, bi) in &adj[atom_idx] {
                let b = &self.bonds[bi];
                if b.order == 0 || is_protium_atom(&self.atoms[nb]) {
                    continue;
                }
                if b.order >= 3 {
                    return None;
                }
                total_heavy_deg += 1;
                if block_bonds.contains(&bi) {
                    if b.order == 2 {
                        endo_block_double += 1;
                    }
                    if b.aromatic {
                        endo_block_arom += 1;
                    }
                } else if b.order == 2 {
                    let nb_el = self.atoms[nb].element.as_str();
                    if matches!(nb_el, "O" | "S" | "Se" | "Te" | "N") {
                        exo_double_hetero = true;
                    } else {
                        return None;
                    }
                }
            }

            let total_deg = total_heavy_deg + usize::from(self.total_h_count(atom_idx));
            let q = atom.formal_charge;
            if endo_block_double > 1 {
                return None;
            }
            if total_deg >= 4 && !(el == "P" && q == 0 && total_deg == 4) {
                return None;
            }

            let has_unkek_arom = block_unkekulized && endo_block_arom > 0;
            match (el, q) {
                ("C", 0) => {
                    if exo_double_hetero && endo_block_double == 0 && total_deg == 3 {
                        Some(0)
                    } else if !exo_double_hetero
                        && (endo_block_double == 1 || has_unkek_arom)
                        && total_deg == 3
                    {
                        Some(1)
                    } else {
                        None
                    }
                }
                ("C", -1) if endo_block_double == 0 && !exo_double_hetero && total_deg <= 3 => {
                    Some(2)
                }
                ("C", 1) if endo_block_double == 0 && !exo_double_hetero && total_deg <= 3 => {
                    Some(0)
                }
                ("N" | "P" | "As", 0) => {
                    if !exo_double_hetero
                        && (endo_block_double == 1 || (has_unkek_arom && endo_block_double == 0))
                        && (total_deg == 2 || (el == "P" && total_deg == 4))
                    {
                        Some(1)
                    } else if !exo_double_hetero && endo_block_double == 0 && total_deg == 3 {
                        Some(2)
                    } else {
                        None
                    }
                }
                ("N", 1)
                    if !exo_double_hetero
                        && (endo_block_double == 1 || has_unkek_arom)
                        && total_deg == 3 =>
                {
                    Some(1)
                }
                ("N", -1) if !exo_double_hetero && endo_block_double == 0 && total_deg == 2 => {
                    Some(2)
                }
                ("O" | "S" | "Se" | "Te", 0)
                    if !exo_double_hetero && endo_block_double == 0 && total_deg == 2 =>
                {
                    Some(2)
                }
                ("O" | "S" | "Se" | "Te", 1)
                    if !exo_double_hetero
                        && (endo_block_double == 1 || has_unkek_arom)
                        && total_deg == 2 =>
                {
                    Some(1)
                }
                ("B", 0) if !exo_double_hetero && endo_block_double == 0 && total_deg == 3 => {
                    Some(0)
                }
                ("B", -1)
                    if !exo_double_hetero
                        && (endo_block_double == 1 || has_unkek_arom)
                        && total_deg == 3 =>
                {
                    Some(1)
                }
                _ => None,
            }
        };

        crate::chem_mol::stereo::perceive_huckel_graph_aromaticity(
            n,
            &cov_edges,
            m,
            pi_contrib_in_block,
        )
    }

    pub fn aromatic_atoms(&self) -> Vec<bool> {
        self.perceive_aromaticity_flags().0
    }

    pub fn perceive_aromaticity(&mut self) {
        let (_arom_atoms, arom_bonds) = self.perceive_aromaticity_flags();
        for (bi, is_arom) in arom_bonds.into_iter().enumerate() {
            self.bonds[bi].aromatic = is_arom;
        }
    }

    pub fn kekulize(&mut self, arom_atom_flags: &[bool]) -> Result<(), String> {
        let n = self.atoms.len();
        if arom_atom_flags.len() != n {
            return Err("arom_atom_flags length mismatch".to_string());
        }
        let arom_bond_indices: Vec<usize> = self
            .bonds
            .iter()
            .enumerate()
            .filter(|(_, b)| b.aromatic && arom_atom_flags[b.a] && arom_atom_flags[b.b])
            .map(|(i, _)| i)
            .collect();
        if arom_bond_indices.is_empty() {
            return Ok(());
        }

        // Determine which aromatic atoms need exactly one double bond inside the aromatic subgraph.
        let mut adj_arom: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
        for &bi in &arom_bond_indices {
            let b = &self.bonds[bi];
            adj_arom[b.a].push((b.b, bi));
            adj_arom[b.b].push((b.a, bi));
        }

        let mut needs_double = vec![false; n];
        for a in 0..n {
            if !arom_atom_flags[a] || adj_arom[a].is_empty() {
                continue;
            }
            let atom = &self.atoms[a];
            let mut non_arom_bos: u16 = 0;
            for b in &self.bonds {
                if (b.a == a || b.b == a) && !b.aromatic {
                    non_arom_bos += u16::from(b.order);
                }
            }
            let implicit_h = u16::from(atom.implicit_h.unwrap_or_else(|| {
                if atom.element == "C" && atom.formal_charge == 0 {
                    let deg = self.bonds.iter().filter(|b| b.a == a || b.b == a).count() as u16;
                    // For aromatic carbon parsed with implicit H, degree 2 -> 1 H, degree 3 -> 0 H.
                    3u16.saturating_sub(deg) as u8
                } else {
                    0
                }
            }));
            let arom_deg = adj_arom[a].len() as u16;
            let base_used = non_arom_bos + arom_deg + implicit_h;

            let target = match (atom.element.as_str(), atom.formal_charge) {
                ("C", 0) => 4u16,
                ("C", -1) | ("C", 1) => 3u16,
                ("N", 0) => {
                    // Pyridine-like N (deg 2, 0 H) needs a double bond; pyrrole-like [nH]/deg 3 does not.
                    if base_used < 3 {
                        3
                    } else {
                        base_used
                    }
                }
                ("N", 1) => {
                    if base_used < 4 {
                        4
                    } else {
                        base_used
                    }
                }
                ("N", -1) => 2u16,
                ("O", 1) | ("S", 1) | ("Se", 1) | ("Te", 1) => {
                    if base_used < 3 {
                        3
                    } else {
                        base_used
                    }
                }
                ("O", 0) | ("S", 0) | ("Se", 0) | ("Te", 0) => 2u16,
                ("P", 0) | ("As", 0) => {
                    if base_used < 3 {
                        3
                    } else {
                        base_used
                    }
                }
                ("P", 1) | ("As", 1) => {
                    if base_used < 4 {
                        4
                    } else {
                        base_used
                    }
                }
                ("B", -1) => 4u16,
                ("B", _) => 3u16,
                _ => base_used,
            };
            needs_double[a] = target > base_used;
        }

        // First reset all aromatic bonds to order 1.
        for &bi in &arom_bond_indices {
            self.bonds[bi].order = 1;
        }

        // Find a maximum matching on vertices with needs_double == true.
        let mut active: Vec<usize> = (0..n).filter(|&a| needs_double[a]).collect();
        if active.is_empty() {
            return Ok(());
        }

        // For hypervalent/charged heteroatom aromatic rings (e.g., C[te+]1ccccc1),
        // an odd count may require promoting a charged S/Se/Te/P/As/B atom to take a double bond.
        let has_charged_or_heavy_het = self.atoms.iter().enumerate().any(|(i, a)| {
            arom_atom_flags[i]
                && (a.formal_charge != 0
                    || matches!(a.element.as_str(), "B" | "P" | "As" | "S" | "Se" | "Te"))
        });

        if !active.len().is_multiple_of(2) {
            let promoted = active.iter().copied().find(|_| false).or_else(|| {
                (0..n).find(|&a| {
                    arom_atom_flags[a]
                        && !needs_double[a]
                        && !adj_arom[a].is_empty()
                        && matches!(
                            (self.atoms[a].element.as_str(), self.atoms[a].formal_charge),
                            ("S" | "Se" | "Te", 1) | ("P" | "As", 0) | ("B", -1)
                        )
                })
            });
            if let Some(pa) = promoted {
                needs_double[pa] = true;
                active.push(pa);
                active.sort_unstable();
            } else if !has_charged_or_heavy_het {
                return Err(
                    "kekulization failed: odd number of unsaturated aromatic atoms".to_string(),
                );
            }
        }

        let mut matched: Vec<Option<usize>> = vec![None; n];
        let mut active_adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
        for &bi in &arom_bond_indices {
            let b = &self.bonds[bi];
            if needs_double[b.a] && needs_double[b.b] {
                active_adj[b.a].push((b.b, bi));
                active_adj[b.b].push((b.a, bi));
            }
        }

        if !active.len().is_multiple_of(2)
            || !backtrack_perfect_matching(&active, &active_adj, &mut matched)
        {
            if has_charged_or_heavy_het {
                // Best-effort greedy maximum matching for non-classical charged/heteroatom rings.
                matched.fill(None);
                for &u in &active {
                    if matched[u].is_some() {
                        continue;
                    }
                    if let Some(&(_, bi)) =
                        active_adj[u].iter().find(|&&(v, _)| matched[v].is_none())
                    {
                        let b = &self.bonds[bi];
                        matched[b.a] = Some(bi);
                        matched[b.b] = Some(bi);
                    }
                }
            } else {
                return Err("kekulization failed: no valid Kekule matching found".to_string());
            }
        }

        for &a in &active {
            if let Some(bi) = matched[a] {
                self.bonds[bi].order = 2;
            }
        }
        Ok(())
    }

    pub fn from_smiles(smiles: &str) -> Result<Self, String> {
        let mut mol = Self::from_smiles_raw(smiles)?;
        normalize_pentavalent_nitro_analyt(&mut mol);
        validate_standard_neutral_valence_analyt(&mol)?;
        Ok(mol)
    }

    /// Internal SMILES parser that defers standard-valence checking to callers that
    /// emit structured per-atom valence diagnostics (e.g., `elucidation::validate_candidate_smiles`).
    pub(crate) fn from_smiles_raw(smiles: &str) -> Result<Self, String> {
        let trimmed = smiles.trim();
        if trimmed.is_empty() {
            return Err("empty SMILES string".to_string());
        }
        let mut parts = trimmed.splitn(2, char::is_whitespace);
        let smi = parts.next().unwrap();
        let name = parts
            .next()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);

        let bytes = smi.as_bytes();
        let mut pos = 0usize;
        let mut mol = AnalytMol::new();
        mol.name = name;

        let mut stack: Vec<Option<usize>> = Vec::new();
        let mut prev_atom: Option<usize> = None;
        type BondSpec = (Option<u8>, bool, BondStereoTag);
        let mut pending_bond: Option<BondSpec> = None;
        let mut ring_closures: HashMap<usize, (usize, usize, Option<BondSpec>)> = HashMap::new();
        let mut atom_is_aromatic_input: Vec<bool> = Vec::new();
        let mut explicit_h_flag: Vec<bool> = Vec::new();

        while pos < bytes.len() {
            let c = bytes[pos] as char;
            match c {
                '(' => {
                    stack.push(prev_atom);
                    pos += 1;
                }
                ')' => {
                    prev_atom = stack
                        .pop()
                        .ok_or_else(|| format!("unmatched ')' at index {pos}"))?;
                    pending_bond = None;
                    pos += 1;
                }
                '.' => {
                    prev_atom = None;
                    pending_bond = None;
                    pos += 1;
                }
                '-' => {
                    pending_bond = Some((Some(1), false, BondStereoTag::None));
                    pos += 1;
                }
                '=' => {
                    pending_bond = Some((Some(2), false, BondStereoTag::None));
                    pos += 1;
                }
                '#' => {
                    pending_bond = Some((Some(3), false, BondStereoTag::None));
                    pos += 1;
                }
                '$' => {
                    pending_bond = Some((Some(4), false, BondStereoTag::None));
                    pos += 1;
                }
                ':' => {
                    pending_bond = Some((Some(1), true, BondStereoTag::None));
                    pos += 1;
                }
                '/' => {
                    pending_bond = Some((Some(1), false, BondStereoTag::Slash));
                    pos += 1;
                }
                '\\' => {
                    pending_bond = Some((Some(1), false, BondStereoTag::Backslash));
                    pos += 1;
                }
                '%' | '0'..='9' => {
                    let ring_num = parse_ring_number(bytes, &mut pos)?;
                    let cur = prev_atom
                        .ok_or_else(|| format!("ring closure {ring_num} with no preceding atom"))?;
                    if let Some((other, other_slot, other_bond)) = ring_closures.remove(&ring_num) {
                        if other == cur {
                            return Err(format!("self-loop ring closure {ring_num}"));
                        }
                        // Closing-digit directional stereo tags run `cur -> other`, which is the
                        // reverse of the stored bond orientation `(a: other, b: cur)`. Flip the
                        // closing side's Slash/Backslash tag before merging with `other_bond`.
                        let closing_bond = pending_bond
                            .take()
                            .map(|(ord, ar, st)| (ord, ar, flip_bond_stereo(st)));
                        if let (Some((_, _, os)), Some((_, _, cs))) = (other_bond, closing_bond) {
                            let os_dir =
                                matches!(os, BondStereoTag::Slash | BondStereoTag::Backslash);
                            let cs_dir =
                                matches!(cs, BondStereoTag::Slash | BondStereoTag::Backslash);
                            if os_dir && cs_dir && os != cs {
                                return Err(format!(
                                    "conflicting directional stereo tags on ring closure {ring_num}"
                                ));
                            }
                        }
                        let (order, arom, stereo) = resolve_smiles_bond(
                            other_bond,
                            closing_bond,
                            atom_is_aromatic_input[other],
                            atom_is_aromatic_input[cur],
                        );
                        mol.add_bond(AnalytBond {
                            a: other,
                            b: cur,
                            order,
                            aromatic: arom,
                            stereo,
                        });
                        // OpenSMILES §4.1: fill the reserved lexical slot at ring-opening atom.
                        if other_slot < mol.atoms[other].smiles_neighbor_order.len() {
                            mol.atoms[other].smiles_neighbor_order[other_slot] = cur;
                        } else {
                            mol.atoms[other].smiles_neighbor_order.push(cur);
                        }
                        mol.atoms[cur].smiles_neighbor_order.push(other);
                    } else {
                        // Reserve placeholder slot at exact lexical position of ring-opening digit.
                        let slot = mol.atoms[cur].smiles_neighbor_order.len();
                        mol.atoms[cur]
                            .smiles_neighbor_order
                            .push(SMILES_RING_SLOT_SENTINEL);
                        ring_closures.insert(ring_num, (cur, slot, pending_bond.take()));
                    }
                }
                '[' => {
                    let (atom, is_arom, has_bracket_h) = parse_bracket_atom(bytes, &mut pos)?;
                    let idx = mol.add_atom(atom);
                    atom_is_aromatic_input.push(is_arom);
                    explicit_h_flag.push(true);
                    if let Some(prev) = prev_atom {
                        let (order, arom, stereo) = resolve_smiles_bond(
                            pending_bond.take(),
                            None,
                            atom_is_aromatic_input[prev],
                            is_arom,
                        );
                        mol.add_bond(AnalytBond {
                            a: prev,
                            b: idx,
                            order,
                            aromatic: arom,
                            stereo,
                        });
                        mol.atoms[prev].smiles_neighbor_order.push(idx);
                        mol.atoms[idx].smiles_neighbor_order.push(prev);
                    }
                    if has_bracket_h {
                        mol.atoms[idx]
                            .smiles_neighbor_order
                            .push(SMILES_BRACKET_H_SENTINEL);
                    }
                    prev_atom = Some(idx);
                }
                _ => {
                    let (el, is_arom) = parse_organic_atom(bytes, &mut pos)?;
                    let idx = mol.add_atom(AnalytAtom::new(&el));
                    atom_is_aromatic_input.push(is_arom);
                    explicit_h_flag.push(false);
                    if let Some(prev) = prev_atom {
                        let (order, arom, stereo) = resolve_smiles_bond(
                            pending_bond.take(),
                            None,
                            atom_is_aromatic_input[prev],
                            is_arom,
                        );
                        mol.add_bond(AnalytBond {
                            a: prev,
                            b: idx,
                            order,
                            aromatic: arom,
                            stereo,
                        });
                        mol.atoms[prev].smiles_neighbor_order.push(idx);
                        mol.atoms[idx].smiles_neighbor_order.push(prev);
                    }
                    prev_atom = Some(idx);
                }
            }
        }

        if !stack.is_empty() {
            return Err("unclosed '(' in SMILES string".to_string());
        }
        if !ring_closures.is_empty() {
            let mut open: Vec<usize> = ring_closures.keys().copied().collect();
            open.sort_unstable();
            return Err(format!("unclosed ring closure(s): {open:?}"));
        }

        // Kekulize aromatic input before computing implicit hydrogens.
        if atom_is_aromatic_input.iter().any(|&a| a) {
            mol.kekulize(&atom_is_aromatic_input)?;
        }

        // Compute implicit H for non-bracket organic subset atoms.
        let n = mol.atoms.len();
        for i in 0..n {
            if explicit_h_flag[i] {
                if mol.atoms[i].implicit_h.is_none() {
                    mol.atoms[i].implicit_h = Some(0);
                }
                continue;
            }
            let bos = mol.bond_order_sum(i);
            let el = mol.atoms[i].element.as_str();
            let h = if atom_is_aromatic_input[i] {
                match el {
                    "C" => {
                        let used = bos;
                        4u8.saturating_sub(used)
                    }
                    "N" | "P" | "As" => 0,
                    "O" | "S" | "Se" => 0,
                    "B" => 3u8.saturating_sub(bos),
                    _ => 0,
                }
            } else {
                let mut found = 0u8;
                for &v in default_organic_valences(el) {
                    if v >= bos {
                        found = v - bos;
                        break;
                    }
                }
                found
            };
            mol.atoms[i].implicit_h = Some(h);
        }

        // Mark unspecified stereogenic double bonds with BondStereoTag::Either.
        let adj = mol.adjacency();
        let small_ring_bonds: HashSet<usize> = {
            let mut set = HashSet::new();
            for ring in mol.sssr_rings() {
                if ring.len() <= 7 {
                    for w in 0..ring.len() {
                        if let Some(bi) = mol.bond_between(ring[w], ring[(w + 1) % ring.len()]) {
                            set.insert(bi);
                        }
                    }
                }
            }
            set
        };
        let mut mark_either = Vec::new();
        for (bi, b) in mol.bonds.iter().enumerate() {
            if b.order != 2 || b.aromatic || b.stereo != BondStereoTag::None {
                continue;
            }
            if small_ring_bonds.contains(&bi) {
                continue;
            }
            let u = b.a;
            let v = b.b;
            let has_dir = |atom: usize, other: usize| -> bool {
                adj[atom].iter().any(|&(nb, nbi)| {
                    nb != other
                        && matches!(
                            mol.bonds[nbi].stereo,
                            BondStereoTag::Slash | BondStereoTag::Backslash
                        )
                })
            };
            if has_dir(u, v) && has_dir(v, u) {
                continue;
            }
            let mut u_ligs: Vec<usize> =
                adj[u].iter().map(|&(x, _)| x).filter(|&x| x != v).collect();
            if u_ligs.len() == 1 && mol.implicit_h_count(u) > 0 {
                u_ligs.push(SMILES_BRACKET_H_SENTINEL);
            }
            let mut v_ligs: Vec<usize> =
                adj[v].iter().map(|&(x, _)| x).filter(|&x| x != u).collect();
            if v_ligs.len() == 1 && mol.implicit_h_count(v) > 0 {
                v_ligs.push(SMILES_BRACKET_H_SENTINEL);
            }
            if u_ligs.len() == 2
                && v_ligs.len() == 2
                && rank_cip_ligands(&mol, &adj, u, &u_ligs).is_some()
                && rank_cip_ligands(&mol, &adj, v, &v_ligs).is_some()
            {
                mark_either.push(bi);
            }
        }
        for bi in mark_either {
            mol.bonds[bi].stereo = BondStereoTag::Either;
        }

        Ok(mol)
    }

    pub fn generate_2d_coords_if_missing(&mut self) {
        let n = self.atoms.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            return;
        }
        let has_coords = self
            .atoms
            .iter()
            .any(|a| a.x.abs() > 1e-6 || a.y.abs() > 1e-6);
        if has_coords {
            return;
        }

        let bond_len = 1.5_f64;
        let adj = self.adjacency();
        let rings = self.sssr_rings();
        let mut placed = vec![false; n];
        let mut comp_x_offset = 0.0_f64;

        // Connected components.
        let mut comp_seen = vec![false; n];
        for start in 0..n {
            if comp_seen[start] {
                continue;
            }
            let mut comp_atoms = Vec::new();
            let mut q = VecDeque::new();
            comp_seen[start] = true;
            q.push_back(start);
            while let Some(u) = q.pop_front() {
                comp_atoms.push(u);
                for &(v, _) in &adj[u] {
                    if !comp_seen[v] {
                        comp_seen[v] = true;
                        q.push_back(v);
                    }
                }
            }
            let comp_set: HashSet<usize> = comp_atoms.iter().copied().collect();
            let comp_rings: Vec<&Vec<usize>> = rings
                .iter()
                .filter(|r| r.iter().all(|a| comp_set.contains(a)))
                .collect();

            // Place the largest ring first if any, else start atom at origin.
            if let Some(first_ring) = comp_rings.iter().max_by_key(|r| r.len()) {
                place_regular_polygon(&mut self.atoms, first_ring, (0.0, 0.0), bond_len, 0.0);
                for &a in *first_ring {
                    placed[a] = true;
                }
                // Place fused / spiro rings connected to already-placed atoms.
                let mut progress = true;
                while progress {
                    progress = false;
                    for ring in &comp_rings {
                        if ring.iter().all(|&a| placed[a]) {
                            continue;
                        }
                        let shared: Vec<usize> =
                            ring.iter().copied().filter(|&a| placed[a]).collect();
                        if shared.len() == 2 {
                            // Fused ring sharing an edge.
                            if let Some((u, v, pos_u, pos_v)) = find_ring_edge(ring, &placed) {
                                place_fused_ring(
                                    &mut self.atoms,
                                    ring,
                                    u,
                                    v,
                                    pos_u,
                                    pos_v,
                                    bond_len,
                                    &placed,
                                );
                                for &a in *ring {
                                    placed[a] = true;
                                }
                                progress = true;
                            }
                        } else if shared.len() == 1 {
                            let s = shared[0];
                            let sx = self.atoms[s].x;
                            let sy = self.atoms[s].y;
                            let mut avg_dx = 0.0;
                            let mut avg_dy = 0.0;
                            for &(nb, _) in &adj[s] {
                                if placed[nb] {
                                    avg_dx += self.atoms[nb].x - sx;
                                    avg_dy += self.atoms[nb].y - sy;
                                }
                            }
                            let dir = (-avg_dy).atan2(-avg_dx);
                            let angle = if avg_dx.abs() + avg_dy.abs() < 1e-6 {
                                0.0
                            } else {
                                (-avg_dy).atan2(-avg_dx)
                            };
                            let _ = dir;
                            let k = ring.len() as f64;
                            let radius = bond_len / (2.0 * (std::f64::consts::PI / k).sin());
                            let cx = sx + radius * angle.cos();
                            let cy = sy + radius * angle.sin();
                            let s_pos = ring.iter().position(|&a| a == s).unwrap_or(0);
                            let base_ang = (sy - cy).atan2(sx - cx);
                            let step = 2.0 * std::f64::consts::PI / k;
                            for (idx_in_ring, &a) in ring.iter().enumerate() {
                                if !placed[a] {
                                    let delta = (idx_in_ring as isize - s_pos as isize) as f64;
                                    let th = base_ang + delta * step;
                                    self.atoms[a].x = cx + radius * th.cos();
                                    self.atoms[a].y = cy + radius * th.sin();
                                    placed[a] = true;
                                }
                            }
                            progress = true;
                        }
                    }
                }
            } else {
                self.atoms[comp_atoms[0]].x = 0.0;
                self.atoms[comp_atoms[0]].y = 0.0;
                placed[comp_atoms[0]] = true;
            }

            // BFS growth for remaining acyclic substituents.
            let mut bfs = VecDeque::new();
            for &a in &comp_atoms {
                if placed[a] {
                    bfs.push_back(a);
                }
            }
            while let Some(u) = bfs.pop_front() {
                let unplaced: Vec<(usize, usize)> = adj[u]
                    .iter()
                    .copied()
                    .filter(|&(v, _)| !placed[v])
                    .collect();
                if unplaced.is_empty() {
                    continue;
                }
                let ux = self.atoms[u].x;
                let uy = self.atoms[u].y;
                let placed_nbs: Vec<(usize, usize)> =
                    adj[u].iter().copied().filter(|&(v, _)| placed[v]).collect();
                let angles = choose_substituent_angles(
                    &self.atoms,
                    &self.bonds,
                    u,
                    &placed_nbs,
                    unplaced.len(),
                );
                for ((v, _), ang) in unplaced.into_iter().zip(angles) {
                    self.atoms[v].x = ux + bond_len * ang.cos();
                    self.atoms[v].y = uy + bond_len * ang.sin();
                    placed[v] = true;
                    bfs.push_back(v);
                }
            }

            // Mild repulsion pass to separate any closely overlapping non-bonded atoms.
            relax_overlaps(&mut self.atoms, &comp_atoms, bond_len * 0.72);

            // Shift component right so components do not overlap.
            let mut min_x = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            for &a in &comp_atoms {
                min_x = min_x.min(self.atoms[a].x);
                max_x = max_x.max(self.atoms[a].x);
            }
            let shift_x = comp_x_offset - min_x;
            for &a in &comp_atoms {
                self.atoms[a].x += shift_x;
            }
            comp_x_offset += (max_x - min_x) + bond_len * 2.5;
        }
    }

    pub fn to_smiles(&self) -> String {
        self.to_smiles_impl(true)
    }

    /// Emits a Kekulé SMILES string with explicit uppercase element symbols and
    /// single/double/triple bond orders (avoids ambiguity on strained bridged/chorded
    /// aromatic systems such as `Cc1cc2[nH]c1-2`).
    pub fn to_kekule_smiles(&self) -> String {
        self.to_smiles_impl(false)
    }

    fn to_smiles_impl(&self, emit_aromatic: bool) -> String {
        let n = self.atoms.len();
        if n == 0 {
            return String::new();
        }
        let adj = self.adjacency();
        let (arom_atoms, arom_bonds) = if emit_aromatic {
            self.perceive_aromaticity_flags()
        } else {
            (vec![false; n], vec![false; self.bonds.len()])
        };
        let perceived_stereo = self.perceive_cip_stereo();
        let ranks = canonical_atom_ranks(self, &adj, &arom_atoms);

        // Precompute consistent directional '/' and '\' overrides for Cis/Trans/E/Z double bonds.
        let dir_overrides = build_ez_direction_overrides(self, &adj, &perceived_stereo);

        // Build DFS spanning tree per connected component starting from min-rank atom.
        let mut visited = vec![false; n];
        let mut comp_strings = Vec::new();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&a| (ranks[a], a));

        for start in order {
            if visited[start] {
                continue;
            }
            let mut ring_nums: HashMap<usize, usize> = HashMap::new();
            let mut next_ring = 1usize;
            let mut parent: Vec<Option<usize>> = vec![None; n];
            let mut ring_opens: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
            let mut ring_closes: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
            let mut tree_children: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];

            // DFS pass to assign tree edges & ring closures deterministically.
            let mut dfs_stack: Vec<(usize, usize)> = Vec::new();
            visited[start] = true;
            let mut nbs = adj[start].clone();
            nbs.sort_by_key(|&(v, _)| (ranks[v], v));
            for (v, bi) in nbs.into_iter().rev() {
                dfs_stack.push((v, bi));
            }
            let mut state = vec![0u8; n]; // 0=unseen, 1=visiting, 2=done
            state[start] = 1;
            let _ = dfs_stack;
            assign_dfs_tree(
                start,
                &adj,
                &ranks,
                &mut visited,
                &mut state,
                &mut parent,
                &mut tree_children,
                &mut ring_opens,
                &mut ring_closes,
                &mut ring_nums,
                &mut next_ring,
            );

            let mut out = String::new();
            emit_smiles_dfs(
                start,
                self,
                &adj,
                &arom_atoms,
                &arom_bonds,
                &perceived_stereo,
                &dir_overrides,
                &parent,
                &tree_children,
                &ring_opens,
                &ring_closes,
                &mut out,
            );
            comp_strings.push(out);
        }

        comp_strings.join(".")
    }

    pub fn perceive_cip_stereo(&self) -> PerceivedStereo {
        let mut stereo = PerceivedStereo::default();
        let n = self.atoms.len();
        let adj = self.adjacency();

        // Explicit R/S and Cis/Trans seeds.
        for center in 0..n {
            match self.atoms[center].stereo_tag {
                AtomStereoTag::R => {
                    stereo.atom_rs.insert(center, 'R');
                }
                AtomStereoTag::S => {
                    stereo.atom_rs.insert(center, 'S');
                }
                _ => {}
            }
        }
        for (bi, b) in self.bonds.iter().enumerate() {
            if b.order != 2 || b.aromatic {
                continue;
            }
            match b.stereo {
                BondStereoTag::Cis => {
                    stereo.bond_ez.insert(bi, 'Z');
                }
                BondStereoTag::Trans => {
                    stereo.bond_ez.insert(bi, 'E');
                }
                _ => {}
            }
        }

        // Iteratively perceive tetrahedral (R/S/r/s) and double-bond (E/Z) stereocenters
        // using IUPAC 2013 P-92.1.4 Rules 1a, 1b, 2, 3, 4a, 4b, and 5 (Hanson et al., JCIM 2018).
        for pass in 0..4 {
            let allow_rule45 = pass >= 1;
            let mut changed = false;

            // 1. Tetrahedral stereocenters and 3-coordinate pyramidal S/P/Se/Te/As centers.
            for center in 0..n {
                if stereo.atom_rs.contains_key(&center) {
                    continue;
                }
                let atom = &self.atoms[center];
                let nbs: Vec<usize> = adj[center].iter().map(|&(v, _)| v).collect();
                let ih = self.implicit_h_count(center) as usize;
                let (has_implicit_h, has_lone_pair) =
                    if nbs.len() + ih == 4 && (nbs.len() == 3 || nbs.len() == 4) {
                        (nbs.len() == 3, false)
                    } else if is_pyramidal_lone_pair_center(self, &adj, center) {
                        (false, true)
                    } else {
                        continue;
                    };
                let mut ligand_ids: Vec<usize> = nbs;
                if has_implicit_h {
                    ligand_ids.push(SMILES_BRACKET_H_SENTINEL);
                } else if has_lone_pair {
                    ligand_ids.push(SMILES_LONE_PAIR_SENTINEL);
                }
                let Some((prios, is_pseudo)) =
                    rank_cip_ligands_full(self, &adj, center, &ligand_ids, &stereo, allow_rule45)
                else {
                    continue;
                };
                let rs = match atom.stereo_tag {
                    AtomStereoTag::TetrahedralCw | AtomStereoTag::TetrahedralCcw
                        if !atom.smiles_neighbor_order.is_empty() =>
                    {
                        let mut ordered = atom.smiles_neighbor_order.clone();
                        if has_implicit_h && !ordered.contains(&SMILES_BRACKET_H_SENTINEL) {
                            ordered.push(SMILES_BRACKET_H_SENTINEL);
                        } else if has_lone_pair && !ordered.contains(&SMILES_LONE_PAIR_SENTINEL) {
                            ordered.push(SMILES_LONE_PAIR_SENTINEL);
                        }
                        ordered.retain(|x| ligand_ids.contains(x));
                        if ordered.len() != 4 {
                            None
                        } else {
                            let mut rank_of = HashMap::new();
                            for (i, &lid) in ligand_ids.iter().enumerate() {
                                rank_of.insert(lid, prios[i]);
                            }
                            let seq: Vec<usize> = ordered.iter().map(|x| rank_of[x]).collect();
                            let parity = permutation_parity(&seq);
                            let cw = atom.stereo_tag == AtomStereoTag::TetrahedralCw;
                            let is_r = cw ^ parity;
                            Some(match (is_r, is_pseudo) {
                                (true, false) => 'R',
                                (false, false) => 'S',
                                (true, true) => 'r',
                                (false, true) => 's',
                            })
                        }
                    }
                    _ => perceive_rs_from_2d_wedges(self, &adj, center, &ligand_ids, &prios)
                        .map(|c| if is_pseudo { c.to_ascii_lowercase() } else { c }),
                };
                if let Some(ch) = rs {
                    stereo.atom_rs.insert(center, ch);
                    changed = true;
                }
            }

            // 2. Double-bond (E)/(Z) stereochemistry (including oximes/imines C=N-X).
            for (bi, b) in self.bonds.iter().enumerate() {
                if stereo.bond_ez.contains_key(&bi) || b.order != 2 || b.aromatic {
                    continue;
                }
                if b.stereo == BondStereoTag::Either {
                    continue;
                }
                let u = b.a;
                let v = b.b;
                let u_nbs: Vec<usize> =
                    adj[u].iter().map(|&(x, _)| x).filter(|&x| x != v).collect();
                let v_nbs: Vec<usize> =
                    adj[v].iter().map(|&(x, _)| x).filter(|&x| x != u).collect();
                if u_nbs.is_empty() || v_nbs.is_empty() || u_nbs.len() > 2 || v_nbs.len() > 2 {
                    continue;
                }
                let mut u_ligs = u_nbs;
                if u_ligs.len() == 1 {
                    if self.implicit_h_count(u) > 0 {
                        u_ligs.push(SMILES_BRACKET_H_SENTINEL);
                    } else if is_double_bond_lone_pair_n(self, &adj, u) {
                        u_ligs.push(SMILES_LONE_PAIR_SENTINEL);
                    }
                }
                let mut v_ligs = v_nbs;
                if v_ligs.len() == 1 {
                    if self.implicit_h_count(v) > 0 {
                        v_ligs.push(SMILES_BRACKET_H_SENTINEL);
                    } else if is_double_bond_lone_pair_n(self, &adj, v) {
                        v_ligs.push(SMILES_LONE_PAIR_SENTINEL);
                    }
                }
                if u_ligs.len() != 2 || v_ligs.len() != 2 {
                    continue;
                }
                let Some((u_prios, _)) =
                    rank_cip_ligands_full(self, &adj, u, &u_ligs, &stereo, allow_rule45)
                else {
                    continue;
                };
                let Some((v_prios, _)) =
                    rank_cip_ligands_full(self, &adj, v, &v_ligs, &stereo, allow_rule45)
                else {
                    continue;
                };
                let u_hi = u_ligs[u_prios.iter().position(|&p| p == 0).unwrap()];
                let v_hi = v_ligs[v_prios.iter().position(|&p| p == 0).unwrap()];

                let ez_smiles = perceive_ez_from_smiles_dir(self, &adj, u, v, u_hi, v_hi);
                if let Some(ch) = ez_smiles {
                    stereo.bond_ez.insert(bi, ch);
                    changed = true;
                    continue;
                }
                if u_hi != SMILES_BRACKET_H_SENTINEL && v_hi != SMILES_BRACKET_H_SENTINEL {
                    let ax = self.atoms[u].x;
                    let ay = self.atoms[u].y;
                    let bx = self.atoms[v].x;
                    let by = self.atoms[v].y;
                    let dx = bx - ax;
                    let dy = by - ay;
                    if dx * dx + dy * dy > 1e-8 {
                        let s1 = dx * (self.atoms[u_hi].y - ay) - dy * (self.atoms[u_hi].x - ax);
                        let s2 = dx * (self.atoms[v_hi].y - ay) - dy * (self.atoms[v_hi].x - ax);
                        if s1.abs() > 1e-6 && s2.abs() > 1e-6 {
                            stereo
                                .bond_ez
                                .insert(bi, if s1 * s2 > 0.0 { 'Z' } else { 'E' });
                            changed = true;
                        }
                    }
                }
            }

            if !changed && allow_rule45 {
                break;
            }
        }

        stereo
    }
}

fn find_first_set_bit(words: &[u64]) -> Option<usize> {
    for (wi, &w) in words.iter().enumerate() {
        if w != 0 {
            return Some(wi * 64 + w.trailing_zeros() as usize);
        }
    }
    None
}

fn backtrack_perfect_matching(
    active: &[usize],
    adj: &[Vec<(usize, usize)>],
    matched: &mut [Option<usize>],
) -> bool {
    // Pick unmatched active vertex with minimum remaining unmatched degree (MRV heuristic).
    let mut best: Option<(usize, usize)> = None;
    for &u in active {
        if matched[u].is_some() {
            continue;
        }
        let avail = adj[u]
            .iter()
            .filter(|&&(v, _)| matched[v].is_none())
            .count();
        if avail == 0 {
            return false;
        }
        if best.is_none_or(|(_, ba)| avail < ba) {
            best = Some((u, avail));
            if avail == 1 {
                break;
            }
        }
    }
    let Some((u, _)) = best else {
        return true;
    };
    for &(v, bi) in &adj[u] {
        if matched[v].is_some() {
            continue;
        }
        matched[u] = Some(bi);
        matched[v] = Some(bi);
        if backtrack_perfect_matching(active, adj, matched) {
            return true;
        }
        matched[u] = None;
        matched[v] = None;
    }
    false
}

fn parse_ring_number(bytes: &[u8], pos: &mut usize) -> Result<usize, String> {
    if bytes[*pos] == b'%' {
        *pos += 1;
        if *pos < bytes.len() && bytes[*pos] == b'(' {
            *pos += 1;
            let start = *pos;
            while *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
                *pos += 1;
            }
            if *pos >= bytes.len() || bytes[*pos] != b')' {
                return Err("unclosed '%(' ring closure".to_string());
            }
            let num: usize = std::str::from_utf8(&bytes[start..*pos])
                .map_err(|e| e.to_string())?
                .parse()
                .map_err(|_| "invalid '%(' ring closure".to_string())?;
            *pos += 1;
            Ok(num)
        } else {
            if *pos + 2 > bytes.len()
                || !bytes[*pos].is_ascii_digit()
                || !bytes[*pos + 1].is_ascii_digit()
            {
                return Err("expected two digits after '%'".to_string());
            }
            let d1 = (bytes[*pos] - b'0') as usize;
            let d2 = (bytes[*pos + 1] - b'0') as usize;
            *pos += 2;
            Ok(d1 * 10 + d2)
        }
    } else {
        let d = (bytes[*pos] - b'0') as usize;
        *pos += 1;
        Ok(d)
    }
}

fn parse_organic_atom(bytes: &[u8], pos: &mut usize) -> Result<(String, bool), String> {
    let b = bytes[*pos];
    let rest = &bytes[*pos..];
    // Two-letter organic/aromatic atoms first.
    if rest.len() >= 2 {
        match (b, rest[1]) {
            (b'C', b'l') => {
                *pos += 2;
                return Ok(("Cl".to_string(), false));
            }
            (b'B', b'r') => {
                *pos += 2;
                return Ok(("Br".to_string(), false));
            }
            (b's', b'e') => {
                *pos += 2;
                return Ok(("Se".to_string(), true));
            }
            (b'a', b's') => {
                *pos += 2;
                return Ok(("As".to_string(), true));
            }
            _ => {}
        }
    }
    *pos += 1;
    match b {
        b'B' => Ok(("B".to_string(), false)),
        b'C' => Ok(("C".to_string(), false)),
        b'N' => Ok(("N".to_string(), false)),
        b'O' => Ok(("O".to_string(), false)),
        b'P' => Ok(("P".to_string(), false)),
        b'S' => Ok(("S".to_string(), false)),
        b'F' => Ok(("F".to_string(), false)),
        b'I' => Ok(("I".to_string(), false)),
        b'*' => Ok(("*".to_string(), false)),
        b'b' => Ok(("B".to_string(), true)),
        b'c' => Ok(("C".to_string(), true)),
        b'n' => Ok(("N".to_string(), true)),
        b'o' => Ok(("O".to_string(), true)),
        b'p' => Ok(("P".to_string(), true)),
        b's' => Ok(("S".to_string(), true)),
        _ => Err(format!(
            "unexpected character '{}' in SMILES at index {}",
            b as char,
            *pos - 1
        )),
    }
}

fn parse_bracket_atom(bytes: &[u8], pos: &mut usize) -> Result<(AnalytAtom, bool, bool), String> {
    debug_assert_eq!(bytes[*pos], b'[');
    *pos += 1;
    // Isotope.
    let iso_start = *pos;
    while *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
        *pos += 1;
    }
    let isotope = if *pos > iso_start {
        Some(
            std::str::from_utf8(&bytes[iso_start..*pos])
                .map_err(|e| e.to_string())?
                .parse::<u16>()
                .map_err(|_| "invalid isotope number".to_string())?,
        )
    } else {
        None
    };

    // Element symbol.
    if *pos >= bytes.len() {
        return Err("unclosed '[' in SMILES".to_string());
    }
    let (element, is_arom) = if bytes[*pos] == b'*' {
        *pos += 1;
        ("*".to_string(), false)
    } else {
        let first = bytes[*pos];
        if !first.is_ascii_alphabetic() {
            return Err(format!(
                "invalid element start '{}' in bracket atom",
                first as char
            ));
        }
        let arom = first.is_ascii_lowercase();
        *pos += 1;
        let mut sym = String::new();
        sym.push((first as char).to_ascii_uppercase());
        if *pos < bytes.len() && bytes[*pos].is_ascii_lowercase() {
            // Do not consume 'h' if this is an aromatic atom like [cH] or [nH]? Wait: 'H' is uppercase.
            // Two-letter lowercase aromatic symbols: se, as, te, etc.
            let next = bytes[*pos];
            let cand = format!("{}{}", sym, next as char);
            if atomic_number(&cand) > 0 {
                sym.push(next as char);
                *pos += 1;
            }
        }
        (sym, arom)
    };

    // Chirality.
    let mut stereo_tag = AtomStereoTag::None;
    if *pos < bytes.len() && bytes[*pos] == b'@' {
        *pos += 1;
        if *pos < bytes.len() && bytes[*pos] == b'@' {
            *pos += 1;
            stereo_tag = AtomStereoTag::TetrahedralCw;
        } else {
            stereo_tag = AtomStereoTag::TetrahedralCcw;
        }
    }

    // Hydrogen count.
    let mut implicit_h = 0u8;
    let mut has_bracket_h = false;
    if *pos < bytes.len() && bytes[*pos] == b'H' {
        *pos += 1;
        let h_start = *pos;
        while *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
            *pos += 1;
        }
        if *pos > h_start {
            implicit_h = std::str::from_utf8(&bytes[h_start..*pos])
                .map_err(|e| e.to_string())?
                .parse::<u8>()
                .map_err(|_| "invalid H count in bracket atom".to_string())?;
        } else {
            implicit_h = 1;
        }
        if implicit_h > 0 {
            has_bracket_h = true;
        }
    }

    // Formal charge.
    let mut charge: i8 = 0;
    if *pos < bytes.len() && (bytes[*pos] == b'+' || bytes[*pos] == b'-') {
        let sign = if bytes[*pos] == b'+' { 1i8 } else { -1i8 };
        *pos += 1;
        if *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
            let c_start = *pos;
            while *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
                *pos += 1;
            }
            let mag = std::str::from_utf8(&bytes[c_start..*pos])
                .map_err(|e| e.to_string())?
                .parse::<i8>()
                .map_err(|_| "invalid charge magnitude in bracket atom".to_string())?;
            charge = sign.saturating_mul(mag);
        } else {
            let mut count = 1i8;
            while *pos < bytes.len() && bytes[*pos] == if sign > 0 { b'+' } else { b'-' } {
                count = count.saturating_add(1);
                *pos += 1;
            }
            charge = sign.saturating_mul(count);
        }
    }

    // Optional atom class :num.
    if *pos < bytes.len() && bytes[*pos] == b':' {
        *pos += 1;
        while *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
            *pos += 1;
        }
    }

    if *pos >= bytes.len() || bytes[*pos] != b']' {
        return Err("unclosed '[' in SMILES".to_string());
    }
    *pos += 1;

    let mut atom = AnalytAtom::new(&element)
        .with_charge(charge)
        .with_implicit_h(implicit_h)
        .with_stereo(stereo_tag);
    atom.isotope = isotope;
    Ok((atom, is_arom, has_bracket_h))
}

fn flip_bond_stereo(s: BondStereoTag) -> BondStereoTag {
    match s {
        BondStereoTag::Slash => BondStereoTag::Backslash,
        BondStereoTag::Backslash => BondStereoTag::Slash,
        other => other,
    }
}

fn resolve_smiles_bond(
    a: Option<(Option<u8>, bool, BondStereoTag)>,
    b: Option<(Option<u8>, bool, BondStereoTag)>,
    arom_u: bool,
    arom_v: bool,
) -> (u8, bool, BondStereoTag) {
    match (a, b) {
        (Some((ord_a, ar_a, st_a)), Some((ord_b, ar_b, st_b))) => {
            let st = if matches!(st_a, BondStereoTag::Slash | BondStereoTag::Backslash) {
                st_a
            } else {
                st_b
            };
            (ord_a.or(ord_b).unwrap_or(1), ar_a || ar_b, st)
        }
        (Some((order, arom, stereo)), None) | (None, Some((order, arom, stereo))) => {
            (order.unwrap_or(1), arom, stereo)
        }
        (None, None) => {
            if arom_u && arom_v {
                (1, true, BondStereoTag::None)
            } else {
                (1, false, BondStereoTag::None)
            }
        }
    }
}

fn place_regular_polygon(
    atoms: &mut [AnalytAtom],
    ring: &[usize],
    center: (f64, f64),
    bond_len: f64,
    start_angle: f64,
) {
    let k = ring.len() as f64;
    let radius = bond_len / (2.0 * (std::f64::consts::PI / k).sin());
    let step = 2.0 * std::f64::consts::PI / k;
    for (i, &a) in ring.iter().enumerate() {
        let th = start_angle + i as f64 * step;
        atoms[a].x = center.0 + radius * th.cos();
        atoms[a].y = center.1 + radius * th.sin();
    }
}

fn find_ring_edge(ring: &[usize], placed: &[bool]) -> Option<(usize, usize, usize, usize)> {
    let k = ring.len();
    for i in 0..k {
        let j = (i + 1) % k;
        if placed[ring[i]] && placed[ring[j]] {
            return Some((ring[i], ring[j], i, j));
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn place_fused_ring(
    atoms: &mut [AnalytAtom],
    ring: &[usize],
    u: usize,
    v: usize,
    pos_u: usize,
    _pos_v: usize,
    bond_len: f64,
    placed: &[bool],
) {
    let k = ring.len() as f64;
    let ux = atoms[u].x;
    let uy = atoms[u].y;
    let vx = atoms[v].x;
    let vy = atoms[v].y;
    let mx = 0.5 * (ux + vx);
    let my = 0.5 * (uy + vy);
    let dx = vx - ux;
    let dy = vy - uy;
    let edge_len = (dx * dx + dy * dy).sqrt().max(1e-6);
    let apothem = (edge_len * 0.5) / (std::f64::consts::PI / k).tan();
    let nx = -dy / edge_len;
    let ny = dx / edge_len;

    // Pick normal pointing away from centroid of already-placed atoms.
    let mut cx_sum = 0.0;
    let mut cy_sum = 0.0;
    let mut count = 0usize;
    for (idx, a) in atoms.iter().enumerate() {
        if placed[idx] && idx != u && idx != v {
            cx_sum += a.x;
            cy_sum += a.y;
            count += 1;
        }
    }
    let sign = if count > 0 {
        let ox = cx_sum / count as f64 - mx;
        let oy = cy_sum / count as f64 - my;
        if ox * nx + oy * ny > 0.0 {
            -1.0
        } else {
            1.0
        }
    } else {
        1.0
    };
    let cx = mx + sign * apothem * nx;
    let cy = my + sign * apothem * ny;
    let radius = (ux - cx).hypot(uy - cy).max(bond_len * 0.5);
    let ang_u = (uy - cy).atan2(ux - cx);
    let ang_v = (vy - cy).atan2(vx - cx);
    let mut diff = ang_v - ang_u;
    while diff > std::f64::consts::PI {
        diff -= 2.0 * std::f64::consts::PI;
    }
    while diff < -std::f64::consts::PI {
        diff += 2.0 * std::f64::consts::PI;
    }
    let step = if diff > 0.0 {
        2.0 * std::f64::consts::PI / k
    } else {
        -2.0 * std::f64::consts::PI / k
    };

    for (i, &a) in ring.iter().enumerate() {
        if !placed[a] {
            let delta = (i as isize - pos_u as isize) as f64;
            let th = ang_u + delta * step;
            atoms[a].x = cx + radius * th.cos();
            atoms[a].y = cy + radius * th.sin();
        }
    }
}

fn choose_substituent_angles(
    atoms: &[AnalytAtom],
    bonds: &[AnalytBond],
    u: usize,
    placed_nbs: &[(usize, usize)],
    k: usize,
) -> Vec<f64> {
    let ux = atoms[u].x;
    let uy = atoms[u].y;
    if placed_nbs.is_empty() {
        return (0..k)
            .map(|i| i as f64 * (2.0 * std::f64::consts::PI / k.max(1) as f64))
            .collect();
    }
    if placed_nbs.len() == 1 {
        let (p, bi) = placed_nbs[0];
        let base = (uy - atoms[p].y).atan2(ux - atoms[p].x);
        if k == 1 {
            if bonds[bi].order == 3 {
                return vec![base];
            }
            let zig = if u.is_multiple_of(2) {
                std::f64::consts::FRAC_PI_3
            } else {
                -std::f64::consts::FRAC_PI_3
            };
            return vec![base + zig];
        }
        if k == 2 {
            return vec![
                base + std::f64::consts::FRAC_PI_3,
                base - std::f64::consts::FRAC_PI_3,
            ];
        }
        let step = 2.0 * std::f64::consts::PI / (k + 1) as f64;
        return (1..=k)
            .map(|i| base + std::f64::consts::PI + i as f64 * step)
            .collect();
    }
    // Find largest angular gap among placed neighbors.
    let mut angs: Vec<f64> = placed_nbs
        .iter()
        .map(|&(p, _)| (atoms[p].y - uy).atan2(atoms[p].x - ux))
        .collect();
    angs.sort_by(f64::total_cmp);
    let mut best_start = angs[0];
    let mut best_gap = -1.0;
    for i in 0..angs.len() {
        let a0 = angs[i];
        let a1 = if i + 1 < angs.len() {
            angs[i + 1]
        } else {
            angs[0] + 2.0 * std::f64::consts::PI
        };
        let gap = a1 - a0;
        if gap > best_gap {
            best_gap = gap;
            best_start = a0;
        }
    }
    (1..=k)
        .map(|i| best_start + best_gap * (i as f64 / (k + 1) as f64))
        .collect()
}

fn relax_overlaps(atoms: &mut [AnalytAtom], comp: &[usize], min_dist: f64) {
    let min_sq = min_dist * min_dist;
    for _ in 0..16 {
        let mut moved = false;
        for i in 0..comp.len() {
            for j in (i + 1)..comp.len() {
                let a = comp[i];
                let b = comp[j];
                let dx = atoms[b].x - atoms[a].x;
                let dy = atoms[b].y - atoms[a].y;
                let d2 = dx * dx + dy * dy;
                if d2 < min_sq {
                    let d = d2.sqrt().max(1e-4);
                    let push = 0.25 * (min_dist - d);
                    let ux = if d2 < 1e-8 { 1.0 } else { dx / d };
                    let uy = if d2 < 1e-8 { 0.0 } else { dy / d };
                    atoms[a].x -= ux * push;
                    atoms[a].y -= uy * push;
                    atoms[b].x += ux * push;
                    atoms[b].y += uy * push;
                    moved = true;
                }
            }
        }
        if !moved {
            break;
        }
    }
}

fn canonical_atom_ranks(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    arom_atoms: &[bool],
) -> Vec<usize> {
    let n = mol.atoms.len();
    let mut keys: Vec<(u8, u8, i8, bool, u8, u16)> = (0..n)
        .map(|i| {
            let a = &mol.atoms[i];
            (
                adj[i].len() as u8,
                atomic_number(&a.element),
                a.formal_charge,
                arom_atoms[i],
                mol.total_h_count(i),
                a.isotope.unwrap_or(0),
            )
        })
        .collect();
    let mut ranks = assign_ranks(&keys);
    for _ in 0..n.min(8) {
        let next_keys: Vec<(usize, Vec<(u8, usize)>)> = (0..n)
            .map(|i| {
                let mut nb_sig: Vec<(u8, usize)> = adj[i]
                    .iter()
                    .map(|&(v, bi)| (mol.bonds[bi].order, ranks[v]))
                    .collect();
                nb_sig.sort_unstable();
                (ranks[i], nb_sig)
            })
            .collect();
        let next_ranks = assign_ranks(&next_keys);
        if next_ranks == ranks {
            break;
        }
        ranks = next_ranks;
    }
    keys.clear();
    ranks
}

fn assign_ranks<T: Ord>(items: &[T]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..items.len()).collect();
    idx.sort_by(|&a, &b| items[a].cmp(&items[b]));
    let mut ranks = vec![0usize; items.len()];
    let mut r = 0usize;
    for w in 0..idx.len() {
        if w > 0 && items[idx[w]] != items[idx[w - 1]] {
            r += 1;
        }
        ranks[idx[w]] = r;
    }
    ranks
}

#[allow(clippy::too_many_arguments)]
fn assign_dfs_tree(
    u: usize,
    adj: &[Vec<(usize, usize)>],
    ranks: &[usize],
    visited: &mut [bool],
    state: &mut [u8],
    parent: &mut [Option<usize>],
    tree_children: &mut [Vec<(usize, usize)>],
    ring_opens: &mut [Vec<(usize, usize)>],
    ring_closes: &mut [Vec<(usize, usize)>],
    ring_nums: &mut HashMap<usize, usize>,
    next_ring: &mut usize,
) {
    visited[u] = true;
    state[u] = 1;
    let mut nbs = adj[u].clone();
    nbs.sort_by_key(|&(v, _)| (ranks[v], v));
    for (v, bi) in nbs {
        if parent[u] == Some(v) {
            continue;
        }
        if !visited[v] {
            parent[v] = Some(u);
            tree_children[u].push((v, bi));
            assign_dfs_tree(
                v,
                adj,
                ranks,
                visited,
                state,
                parent,
                tree_children,
                ring_opens,
                ring_closes,
                ring_nums,
                next_ring,
            );
        } else if state[v] == 1 {
            // Back edge u -> v: open at ancestor v, close at u.
            if let std::collections::hash_map::Entry::Vacant(e) = ring_nums.entry(bi) {
                let num = *next_ring;
                *next_ring += 1;
                e.insert(num);
                ring_opens[v].push((num, bi));
                ring_closes[u].push((num, bi));
            }
        }
    }
    state[u] = 2;
}

#[allow(clippy::too_many_arguments)]
fn emit_smiles_dfs(
    u: usize,
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    arom_atoms: &[bool],
    arom_bonds: &[bool],
    perceived_stereo: &PerceivedStereo,
    dir_overrides: &HashMap<usize, BondStereoTag>,
    parent: &[Option<usize>],
    tree_children: &[Vec<(usize, usize)>],
    ring_opens: &[Vec<(usize, usize)>],
    ring_closes: &[Vec<(usize, usize)>],
    out: &mut String,
) {
    let emitted_tag = emitted_stereo_tag_for_atom(
        mol,
        adj,
        u,
        perceived_stereo,
        parent[u],
        &ring_opens[u],
        &ring_closes[u],
        &tree_children[u],
    );
    out.push_str(&format_smiles_atom(mol, u, arom_atoms[u], emitted_tag));
    for &(rnum, _bi) in &ring_opens[u] {
        write_ring_num(rnum, out);
    }
    for &(rnum, bi) in &ring_closes[u] {
        let other = if mol.bonds[bi].a == u {
            mol.bonds[bi].b
        } else {
            mol.bonds[bi].a
        };
        let _ = other;
        write_bond_symbol(
            &mol.bonds[bi],
            u,
            arom_bonds[bi],
            dir_overrides.get(&bi).copied(),
            out,
        );
        write_ring_num(rnum, out);
    }
    let children = &tree_children[u];
    for (i, &(v, bi)) in children.iter().enumerate() {
        let is_last = i + 1 == children.len();
        if !is_last {
            out.push('(');
        }
        write_bond_symbol(
            &mol.bonds[bi],
            u,
            arom_bonds[bi],
            dir_overrides.get(&bi).copied(),
            out,
        );
        emit_smiles_dfs(
            v,
            mol,
            adj,
            arom_atoms,
            arom_bonds,
            perceived_stereo,
            dir_overrides,
            parent,
            tree_children,
            ring_opens,
            ring_closes,
            out,
        );
        if !is_last {
            out.push(')');
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emitted_stereo_tag_for_atom(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    u: usize,
    perceived_stereo: &PerceivedStereo,
    parent_u: Option<usize>,
    ring_opens_u: &[(usize, usize)],
    ring_closes_u: &[(usize, usize)],
    children_u: &[(usize, usize)],
) -> AtomStereoTag {
    let orig_tag = mol.atoms[u].stereo_tag;
    if orig_tag == AtomStereoTag::None && !perceived_stereo.atom_rs.contains_key(&u) {
        return AtomStereoTag::None;
    }
    let mut emitted: Vec<usize> = Vec::with_capacity(4);
    if let Some(p) = parent_u {
        emitted.push(p);
    }
    let h = mol.implicit_h_count(u);
    if h == 1 {
        emitted.push(SMILES_BRACKET_H_SENTINEL);
    }
    for &(_, bi) in ring_opens_u {
        let b = &mol.bonds[bi];
        emitted.push(if b.a == u { b.b } else { b.a });
    }
    for &(_, bi) in ring_closes_u {
        let b = &mol.bonds[bi];
        emitted.push(if b.a == u { b.b } else { b.a });
    }
    for &(v, _) in children_u {
        emitted.push(v);
    }
    let has_lp = is_pyramidal_lone_pair_center(mol, adj, u);
    if has_lp && emitted.len() == 3 {
        emitted.push(SMILES_LONE_PAIR_SENTINEL);
    }
    if emitted.len() != 4 {
        return AtomStereoTag::None;
    }
    // Path 1: convert stored @ / @@ neighbor order to emitted DFS neighbor order via permutation parity.
    if matches!(
        orig_tag,
        AtomStereoTag::TetrahedralCw | AtomStereoTag::TetrahedralCcw
    ) && !mol.atoms[u].smiles_neighbor_order.is_empty()
    {
        let mut orig = mol.atoms[u].smiles_neighbor_order.clone();
        if h == 1 && !orig.contains(&SMILES_BRACKET_H_SENTINEL) {
            orig.push(SMILES_BRACKET_H_SENTINEL);
        } else if has_lp && !orig.contains(&SMILES_LONE_PAIR_SENTINEL) {
            orig.push(SMILES_LONE_PAIR_SENTINEL);
        }
        orig.retain(|x| emitted.contains(x));
        if orig.len() == 4 {
            let mut pos_of = HashMap::with_capacity(4);
            for (i, &lid) in orig.iter().enumerate() {
                pos_of.insert(lid, i);
            }
            let seq: Vec<usize> = emitted.iter().map(|x| pos_of[x]).collect();
            let flip = permutation_parity(&seq);
            let orig_cw = orig_tag == AtomStereoTag::TetrahedralCw;
            return if orig_cw ^ flip {
                AtomStereoTag::TetrahedralCw
            } else {
                AtomStereoTag::TetrahedralCcw
            };
        }
    }
    // Path 2: derive @ / @@ directly from perceived/explicit CIP R/S configuration.
    if let Some(&rs) = perceived_stereo.atom_rs.get(&u) {
        if let Some((prios, _)) =
            rank_cip_ligands_full(mol, adj, u, &emitted, perceived_stereo, true)
        {
            let parity = permutation_parity(&prios);
            let is_r = matches!(rs, 'R' | 'r');
            let cw = is_r ^ parity;
            return if cw {
                AtomStereoTag::TetrahedralCw
            } else {
                AtomStereoTag::TetrahedralCcw
            };
        }
    }
    AtomStereoTag::None
}

fn build_ez_direction_overrides(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    perceived: &PerceivedStereo,
) -> HashMap<usize, BondStereoTag> {
    let mut overrides: HashMap<usize, BondStereoTag> = HashMap::new();
    for (bi, b) in mol.bonds.iter().enumerate() {
        if b.order != 2 || b.aromatic {
            continue;
        }
        let Some(&ez) = perceived.bond_ez.get(&bi) else {
            continue;
        };
        let u = b.a;
        let v = b.b;
        let mut u_ligs: Vec<usize> = adj[u].iter().map(|&(x, _)| x).filter(|&x| x != v).collect();
        let mut v_ligs: Vec<usize> = adj[v].iter().map(|&(x, _)| x).filter(|&x| x != u).collect();
        if u_ligs.len() == 1 && mol.implicit_h_count(u) > 0 {
            u_ligs.push(SMILES_BRACKET_H_SENTINEL);
        }
        if v_ligs.len() == 1 && mol.implicit_h_count(v) > 0 {
            v_ligs.push(SMILES_BRACKET_H_SENTINEL);
        }
        if u_ligs.len() != 2 || v_ligs.len() != 2 {
            continue;
        }
        // Check if flanking bonds already have explicit Slash/Backslash markers.
        let u_has = directional_sign_from_atom(mol, adj, u, v).is_some();
        let v_has = directional_sign_from_atom(mol, adj, v, u).is_some();
        if u_has && v_has {
            continue;
        }
        let (Some(up), Some(vp)) = (
            rank_cip_ligands(mol, adj, u, &u_ligs),
            rank_cip_ligands(mol, adj, v, &v_ligs),
        ) else {
            continue;
        };
        let u_hi = u_ligs[up.iter().position(|&p| p == 0).unwrap()];
        let v_hi = v_ligs[vp.iter().position(|&p| p == 0).unwrap()];
        if u_hi == SMILES_BRACKET_H_SENTINEL || v_hi == SMILES_BRACKET_H_SENTINEL {
            continue;
        }
        if let (Some(bu), Some(bv)) = (mol.bond_between(u, u_hi), mol.bond_between(v, v_hi)) {
            if mol.bonds[bu].order == 1 && mol.bonds[bv].order == 1 {
                // Store '/' relative to u -> u_hi, and '/' (Z) or '\' (E) relative to v -> v_hi.
                let tag_u = if mol.bonds[bu].a == u {
                    BondStereoTag::Slash
                } else {
                    BondStereoTag::Backslash
                };
                let want_v_slash = ez == 'Z';
                let tag_v = if (mol.bonds[bv].a == v) == want_v_slash {
                    BondStereoTag::Slash
                } else {
                    BondStereoTag::Backslash
                };
                overrides.entry(bu).or_insert(tag_u);
                overrides.entry(bv).or_insert(tag_v);
            }
        }
    }
    overrides
}

fn format_smiles_atom(
    mol: &AnalytMol,
    idx: usize,
    is_arom: bool,
    emitted_tag: AtomStereoTag,
) -> String {
    let a = &mol.atoms[idx];
    let el = a.element.as_str();
    let stereo_str = match emitted_tag {
        AtomStereoTag::TetrahedralCcw => "@",
        AtomStereoTag::TetrahedralCw => "@@",
        _ => "",
    };
    let h = mol.implicit_h_count(idx);
    let need_bracket = a.isotope.is_some()
        || a.formal_charge != 0
        || !stereo_str.is_empty()
        || (!is_organic_subset(el) && el != "*")
        || (is_arom && !matches!(el, "B" | "C" | "N" | "O" | "P" | "S"))
        || (is_arom && matches!(el, "N" | "P") && h > 0);
    if !need_bracket {
        if is_arom {
            return el.to_ascii_lowercase();
        }
        return el.to_string();
    }
    let mut s = String::from("[");
    if let Some(iso) = a.isotope {
        s.push_str(&iso.to_string());
    }
    if is_arom {
        s.push_str(&el.to_ascii_lowercase());
    } else {
        s.push_str(el);
    }
    s.push_str(stereo_str);
    if h == 1 {
        s.push('H');
    } else if h > 1 {
        s.push('H');
        s.push_str(&h.to_string());
    }
    if a.formal_charge > 0 {
        s.push('+');
        if a.formal_charge > 1 {
            s.push_str(&a.formal_charge.to_string());
        }
    } else if a.formal_charge < 0 {
        s.push('-');
        if a.formal_charge < -1 {
            s.push_str(&(-a.formal_charge).to_string());
        }
    }
    s.push(']');
    s
}

fn write_bond_symbol(
    b: &AnalytBond,
    from_atom: usize,
    is_arom: bool,
    override_stereo: Option<BondStereoTag>,
    out: &mut String,
) {
    if is_arom {
        return;
    }
    match b.order {
        2 => out.push('='),
        3 => out.push('#'),
        4 => out.push('$'),
        _ => {
            let st = override_stereo.unwrap_or(b.stereo);
            match st {
                BondStereoTag::Slash => {
                    out.push(if b.a == from_atom { '/' } else { '\\' });
                }
                BondStereoTag::Backslash => {
                    out.push(if b.a == from_atom { '\\' } else { '/' });
                }
                _ => {}
            }
        }
    }
}

fn write_ring_num(num: usize, out: &mut String) {
    if num < 10 {
        out.push((b'0' + num as u8) as char);
    } else if num < 100 {
        out.push('%');
        out.push_str(&num.to_string());
    } else {
        out.push_str(&format!("%({num})"));
    }
}

const MAX_CIP_NODES: usize = 4096;

#[derive(Clone)]
struct DigraphNode {
    orig_atom: Option<usize>,
    z: u8,
    mass: u16,
    root_dist: usize,
    is_dup: bool,
    children: Vec<DigraphNode>,
}

fn nominal_cip_mass(atom: &AnalytAtom) -> u16 {
    if let Some(iso) = atom.isotope {
        return iso;
    }
    match atom.element.as_str() {
        "H" => 1,
        "D" => 2,
        "T" => 3,
        "B" => 11,
        "C" => 12,
        "N" => 14,
        "O" => 16,
        "F" => 19,
        "Si" => 28,
        "P" => 31,
        "S" => 32,
        "Cl" => 35,
        "As" => 75,
        "Se" => 79,
        "Br" => 80,
        "I" => 127,
        _ => u16::from(atomic_number(&atom.element)) * 2,
    }
}

fn make_dup_leaf(mol: &AnalytMol, atom_idx: usize, root_dist: usize) -> DigraphNode {
    let a = &mol.atoms[atom_idx];
    let phantoms = (0..3)
        .map(|_| DigraphNode {
            orig_atom: None,
            z: 0,
            mass: 0,
            root_dist: root_dist + 1,
            is_dup: true,
            children: Vec::new(),
        })
        .collect();
    DigraphNode {
        orig_atom: Some(atom_idx),
        z: atomic_number(&a.element),
        mass: nominal_cip_mass(a),
        root_dist,
        is_dup: true,
        children: phantoms,
    }
}

fn make_h_leaf(root_dist: usize) -> DigraphNode {
    DigraphNode {
        orig_atom: None,
        z: 1,
        mass: 1,
        root_dist,
        is_dup: false,
        children: Vec::new(),
    }
}

fn make_lone_pair_leaf(root_dist: usize) -> DigraphNode {
    DigraphNode {
        orig_atom: None,
        z: 0,
        mass: 0,
        root_dist,
        is_dup: false,
        children: Vec::new(),
    }
}

fn build_cip_digraph(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    u: usize,
    prev: usize,
    entry_order: u8,
    path: &mut Vec<usize>,
    budget: &mut usize,
) -> DigraphNode {
    let a = &mol.atoms[u];
    let depth = path.len() - 1;
    let mut children = Vec::new();
    if *budget > 0 {
        *budget -= 1;
        // Back-duplicate atoms for multiple bond entered from prev (P-92.1.4.2.2).
        for _ in 1..entry_order.max(1) {
            children.push(make_dup_leaf(mol, prev, depth.saturating_sub(1)));
        }
        for &(nb, bi) in &adj[u] {
            if nb == prev || *budget == 0 {
                continue;
            }
            let order = mol.bonds[bi].order.max(1);
            if let Some(anc_pos) = path.iter().position(|&x| x == nb) {
                for _ in 0..order {
                    children.push(make_dup_leaf(mol, nb, anc_pos));
                }
            } else {
                path.push(nb);
                let child = build_cip_digraph(mol, adj, nb, u, order, path, budget);
                path.pop();
                children.push(child);
                for _ in 1..order {
                    children.push(make_dup_leaf(mol, nb, depth + 1));
                }
            }
        }
        let ih = mol.implicit_h_count(u);
        for _ in 0..ih {
            children.push(make_h_leaf(depth + 1));
        }
    }
    DigraphNode {
        orig_atom: Some(u),
        z: atomic_number(&a.element),
        mass: nominal_cip_mass(a),
        root_dist: depth,
        is_dup: false,
        children,
    }
}

/// Compare two CIP digraph trees using a breadth-first hierarchical group queue
/// (Hanson et al., JCIM 2018, 58, 1755–1765; IUPAC 2013 P-92.1.4.2).
fn compare_digraph_bfs(
    a: &DigraphNode,
    b: &DigraphNode,
    key_fn: impl Fn(&DigraphNode) -> (u8, usize, u16) + Copy,
) -> std::cmp::Ordering {
    let mut qa: Vec<Vec<&DigraphNode>> = vec![vec![a]];
    let mut qb: Vec<Vec<&DigraphNode>> = vec![vec![b]];
    while !qa.is_empty() || !qb.is_empty() {
        let mut next_a: Vec<Vec<&DigraphNode>> = Vec::new();
        let mut next_b: Vec<Vec<&DigraphNode>> = Vec::new();
        let max_g = qa.len().max(qb.len());
        for g in 0..max_g {
            let ga = qa.get(g).map(Vec::as_slice).unwrap_or(&[]);
            let gb = qb.get(g).map(Vec::as_slice).unwrap_or(&[]);
            let mut sa: Vec<&DigraphNode> = ga.to_vec();
            let mut sb: Vec<&DigraphNode> = gb.to_vec();
            sa.sort_by_key(|nd| std::cmp::Reverse(key_fn(nd)));
            sb.sort_by_key(|nd| std::cmp::Reverse(key_fn(nd)));
            let max_i = sa.len().max(sb.len());
            for i in 0..max_i {
                let ka = sa.get(i).map(|nd| key_fn(nd));
                let kb = sb.get(i).map(|nd| key_fn(nd));
                let ord = kb.cmp(&ka);
                if ord != std::cmp::Ordering::Equal {
                    return ord;
                }
            }
            let mut ia = 0usize;
            let mut ib = 0usize;
            while ia < sa.len() || ib < sb.len() {
                let k_cur = key_fn(sa[ia]);
                let mut ca: Vec<&DigraphNode> = Vec::new();
                while ia < sa.len() && key_fn(sa[ia]) == k_cur {
                    ca.extend(sa[ia].children.iter());
                    ia += 1;
                }
                let mut cb: Vec<&DigraphNode> = Vec::new();
                while ib < sb.len() && key_fn(sb[ib]) == k_cur {
                    cb.extend(sb[ib].children.iter());
                    ib += 1;
                }
                if !ca.is_empty() || !cb.is_empty() {
                    next_a.push(ca);
                    next_b.push(cb);
                }
            }
        }
        qa = next_a;
        qb = next_b;
    }
    std::cmp::Ordering::Equal
}

fn compare_rule_1a(a: &DigraphNode, b: &DigraphNode) -> std::cmp::Ordering {
    compare_digraph_bfs(a, b, |nd| (nd.z, 0, 0))
}

fn compare_rule_1b(a: &DigraphNode, b: &DigraphNode) -> std::cmp::Ordering {
    compare_digraph_bfs(a, b, |nd| {
        if nd.is_dup {
            (nd.z, usize::MAX - nd.root_dist, 0)
        } else {
            (nd.z, 0, 0)
        }
    })
}

fn compare_rule_2(a: &DigraphNode, b: &DigraphNode) -> std::cmp::Ordering {
    compare_digraph_bfs(a, b, |nd| (nd.z, 0, nd.mass))
}

fn collect_ez_seq(mol: &AnalytMol, nd: &DigraphNode, stereo: &PerceivedStereo, out: &mut Vec<u8>) {
    for ch in &nd.children {
        if let (Some(u), Some(v)) = (nd.orig_atom, ch.orig_atom) {
            if !ch.is_dup {
                if let Some(bi) = mol.bond_between(u, v) {
                    if let Some(&ez) = stereo.bond_ez.get(&bi) {
                        out.push(if ez == 'Z' { 2 } else { 1 });
                    }
                }
            }
        }
        collect_ez_seq(mol, ch, stereo, out);
    }
}

fn compare_rule_3(
    mol: &AnalytMol,
    a: &DigraphNode,
    b: &DigraphNode,
    stereo: &PerceivedStereo,
) -> std::cmp::Ordering {
    let mut ea = Vec::new();
    let mut eb = Vec::new();
    collect_ez_seq(mol, a, stereo, &mut ea);
    collect_ez_seq(mol, b, stereo, &mut eb);
    eb.cmp(&ea)
}

fn collect_stereo_descs(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    nd: &DigraphNode,
    stereo: &PerceivedStereo,
    parent_atom: Option<usize>,
    out: &mut Vec<(usize, Option<char>)>,
) {
    if let Some(u) = nd.orig_atom {
        if !nd.is_dup && adj[u].len() + mol.implicit_h_count(u) as usize == 4 {
            let desc = stereo
                .atom_rs
                .get(&u)
                .copied()
                .filter(|c| c.is_ascii_uppercase())
                .or_else(|| compute_aux_rs(mol, adj, u, parent_atom, stereo));
            if desc.is_some() {
                out.push((nd.root_dist, desc));
            }
        }
    }
    let mut sorted_children: Vec<&DigraphNode> = nd.children.iter().collect();
    sorted_children.sort_by(|a, b| {
        compare_rule_1a(a, b)
            .then_with(|| compare_rule_1b(a, b))
            .then_with(|| compare_rule_2(a, b))
    });
    for ch in sorted_children {
        collect_stereo_descs(mol, adj, ch, stereo, nd.orig_atom, out);
    }
}

fn compute_aux_rs(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    u: usize,
    anchor_parent: Option<usize>,
    stereo: &PerceivedStereo,
) -> Option<char> {
    let atom = &mol.atoms[u];
    let nbs: Vec<usize> = adj[u].iter().map(|&(v, _)| v).collect();
    if nbs.len() < 3 || nbs.len() > 4 {
        return None;
    }
    let has_implicit_h = nbs.len() == 3;
    let mut ligs = nbs;
    if has_implicit_h {
        ligs.push(SMILES_BRACKET_H_SENTINEL);
    }
    let trees: Vec<DigraphNode> = ligs
        .iter()
        .map(|&lid| {
            if lid == SMILES_BRACKET_H_SENTINEL {
                make_h_leaf(1)
            } else if lid == SMILES_LONE_PAIR_SENTINEL {
                make_lone_pair_leaf(1)
            } else {
                let mut budget = 256usize;
                let mut path = vec![u, lid];
                let entry_ord = mol
                    .bond_between(u, lid)
                    .map_or(1, |bi| mol.bonds[bi].order.max(1));
                build_cip_digraph(mol, adj, lid, u, entry_ord, &mut path, &mut budget)
            }
        })
        .collect();
    let cmp_aux = |i: usize, j: usize| -> std::cmp::Ordering {
        let ai = ligs[i] == anchor_parent.unwrap_or(usize::MAX - 3);
        let aj = ligs[j] == anchor_parent.unwrap_or(usize::MAX - 3);
        if ai != aj {
            return aj.cmp(&ai);
        }
        compare_rule_1a(&trees[i], &trees[j])
            .then_with(|| compare_rule_1b(&trees[i], &trees[j]))
            .then_with(|| compare_rule_2(&trees[i], &trees[j]))
            .then_with(|| compare_rule_3(mol, &trees[i], &trees[j], stereo))
    };
    let mut order: Vec<usize> = (0..ligs.len()).collect();
    order.sort_by(|&a, &b| cmp_aux(a, b));
    for w in 1..order.len() {
        if cmp_aux(order[w - 1], order[w]) == std::cmp::Ordering::Equal {
            return None;
        }
    }
    let mut prios = vec![0usize; ligs.len()];
    for (r, &idx) in order.iter().enumerate() {
        prios[idx] = r;
    }
    match atom.stereo_tag {
        AtomStereoTag::TetrahedralCw | AtomStereoTag::TetrahedralCcw
            if !atom.smiles_neighbor_order.is_empty() =>
        {
            let mut ordered = atom.smiles_neighbor_order.clone();
            if has_implicit_h && !ordered.contains(&SMILES_BRACKET_H_SENTINEL) {
                ordered.push(SMILES_BRACKET_H_SENTINEL);
            }
            ordered.retain(|x| ligs.contains(x));
            if ordered.len() != 4 {
                return None;
            }
            let mut rank_of = HashMap::new();
            for (i, &lid) in ligs.iter().enumerate() {
                rank_of.insert(lid, prios[i]);
            }
            let seq: Vec<usize> = ordered.iter().map(|x| rank_of[x]).collect();
            let parity = permutation_parity(&seq);
            let cw = atom.stereo_tag == AtomStereoTag::TetrahedralCw;
            Some(if cw ^ parity { 'R' } else { 'S' })
        }
        _ => perceive_rs_from_2d_wedges(mol, adj, u, &ligs, &prios),
    }
}

fn compare_rules_4_5(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    a: &DigraphNode,
    b: &DigraphNode,
    stereo: &PerceivedStereo,
    center: usize,
) -> (std::cmp::Ordering, bool) {
    let mut da = Vec::new();
    let mut db = Vec::new();
    collect_stereo_descs(mol, adj, a, stereo, Some(center), &mut da);
    collect_stereo_descs(mol, adj, b, stereo, Some(center), &mut db);
    let va: Vec<char> = da.iter().filter_map(|&(_, d)| d).collect();
    let vb: Vec<char> = db.iter().filter_map(|&(_, d)| d).collect();
    if va.is_empty() && vb.is_empty() {
        return (std::cmp::Ordering::Equal, false);
    }
    if va.is_empty() != vb.is_empty() {
        return (vb.len().cmp(&va.len()), false);
    }
    let min_len = va.len().min(vb.len());
    let all_flipped = va.len() == vb.len()
        && va
            .iter()
            .zip(vb.iter())
            .all(|(&x, &y)| x != y && matches!((x, y), ('R', 'S') | ('S', 'R')));
    if all_flipped {
        // IUPAC 2013 Rule 5: R (ASCII 82) > S (ASCII 83), so smaller ASCII sorts first!
        return (va[0].cmp(&vb[0]), true);
    }
    let ref_a = va[0];
    let ref_b = vb[0];
    let like_a: Vec<u8> = va[..min_len]
        .iter()
        .map(|&c| if c == ref_a { 1 } else { 0 })
        .collect();
    let like_b: Vec<u8> = vb[..min_len]
        .iter()
        .map(|&c| if c == ref_b { 1 } else { 0 })
        .collect();
    let ord_4b = like_b.cmp(&like_a);
    if ord_4b != std::cmp::Ordering::Equal {
        return (ord_4b, false);
    }
    for i in 0..min_len {
        if va[i] != vb[i] {
            return (va[i].cmp(&vb[i]), false);
        }
    }
    (vb.len().cmp(&va.len()), false)
}

fn rank_cip_ligands_full(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    center: usize,
    ligands: &[usize],
    stereo: &PerceivedStereo,
    allow_rule45: bool,
) -> Option<(Vec<usize>, bool)> {
    let k = ligands.len();
    let trees: Vec<DigraphNode> = ligands
        .iter()
        .map(|&lid| {
            if lid == SMILES_BRACKET_H_SENTINEL {
                make_h_leaf(1)
            } else if lid == SMILES_LONE_PAIR_SENTINEL {
                make_lone_pair_leaf(1)
            } else {
                let mut budget = MAX_CIP_NODES;
                let mut path = vec![center, lid];
                let entry_ord = mol
                    .bond_between(center, lid)
                    .map_or(1, |bi| mol.bonds[bi].order.max(1));
                build_cip_digraph(mol, adj, lid, center, entry_ord, &mut path, &mut budget)
            }
        })
        .collect();

    let mut used_rule5 = false;
    let cmp_pair = |i: usize, j: usize| -> (std::cmp::Ordering, bool) {
        let o1a = compare_rule_1a(&trees[i], &trees[j]);
        if o1a != std::cmp::Ordering::Equal {
            return (o1a, false);
        }
        let o1b = compare_rule_1b(&trees[i], &trees[j]);
        if o1b != std::cmp::Ordering::Equal {
            return (o1b, false);
        }
        let o2 = compare_rule_2(&trees[i], &trees[j]);
        if o2 != std::cmp::Ordering::Equal {
            return (o2, false);
        }
        let o3 = compare_rule_3(mol, &trees[i], &trees[j], stereo);
        if o3 != std::cmp::Ordering::Equal {
            return (o3, false);
        }
        if allow_rule45 {
            return compare_rules_4_5(mol, adj, &trees[i], &trees[j], stereo, center);
        }
        (std::cmp::Ordering::Equal, false)
    };

    let mut sorted: Vec<usize> = (0..k).collect();
    sorted.sort_by(|&a, &b| cmp_pair(a, b).0);
    for w in 1..k {
        let (ord, r5) = cmp_pair(sorted[w - 1], sorted[w]);
        if ord == std::cmp::Ordering::Equal {
            return None;
        }
        used_rule5 |= r5;
    }
    let mut prios = vec![0usize; k];
    for (rank, &idx) in sorted.iter().enumerate() {
        prios[idx] = rank;
    }
    Some((prios, used_rule5))
}

#[allow(dead_code)]
fn rank_cip_ligands(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    center: usize,
    ligands: &[usize],
) -> Option<Vec<usize>> {
    rank_cip_ligands_full(
        mol,
        adj,
        center,
        ligands,
        &PerceivedStereo::default(),
        false,
    )
    .map(|(p, _)| p)
}

fn permutation_parity(seq: &[usize]) -> bool {
    let mut inv = 0usize;
    for i in 0..seq.len() {
        for j in (i + 1)..seq.len() {
            if seq[i] > seq[j] {
                inv += 1;
            }
        }
    }
    inv % 2 == 1
}

fn perceive_rs_from_2d_wedges(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    center: usize,
    ligands: &[usize],
    prios: &[usize],
) -> Option<char> {
    // Identify a wedge (Up) or hash (Down) bond attached to this center.
    let mut wedge_lig = None;
    let mut is_up = false;
    for &(nb, bi) in &adj[center] {
        let b = &mol.bonds[bi];
        if b.a == center && matches!(b.stereo, BondStereoTag::Up | BondStereoTag::Down) {
            wedge_lig = Some(nb);
            is_up = b.stereo == BondStereoTag::Up;
            break;
        }
    }
    let wlig = wedge_lig?;
    let cx = mol.atoms[center].x;
    let cy = mol.atoms[center].y;

    // Collect the other 3 ligands with valid 2D coordinates.
    let mut plane: Vec<(usize, f64)> = Vec::with_capacity(3);
    let mut w_rank = 0usize;
    for (i, &lid) in ligands.iter().enumerate() {
        if lid == wlig {
            w_rank = prios[i];
        } else if lid != SMILES_BRACKET_H_SENTINEL && lid != SMILES_LONE_PAIR_SENTINEL {
            let ang = (mol.atoms[lid].y - cy).atan2(mol.atoms[lid].x - cx);
            plane.push((prios[i], ang));
        }
    }
    let ghost_sentinel = if ligands.contains(&SMILES_BRACKET_H_SENTINEL) {
        Some(SMILES_BRACKET_H_SENTINEL)
    } else if ligands.contains(&SMILES_LONE_PAIR_SENTINEL) {
        Some(SMILES_LONE_PAIR_SENTINEL)
    } else {
        None
    };
    if plane.len() == 2 {
        if let Some(gs) = ghost_sentinel {
            // Place implicit H or lone pair opposite the bisector of the two planar ligands.
            let g_rank = prios[ligands.iter().position(|&x| x == gs).unwrap()];
            let mut mx = 0.0;
            let mut my = 0.0;
            for &lid in ligands {
                if lid != wlig && lid != gs {
                    mx += mol.atoms[lid].x - cx;
                    my += mol.atoms[lid].y - cy;
                }
            }
            plane.push((g_rank, (-my).atan2(-mx)));
        }
    }
    if plane.len() != 3 {
        return None;
    }

    // Build 3D vectors (wedge has z=+1 for Up, z=-1 for Down) and check signed volume.
    let mut vecs: [(f64, f64, f64); 4] = [(0.0, 0.0, 0.0); 4];
    for (i, &lid) in ligands.iter().enumerate() {
        let r = prios[i];
        let v = if lid == wlig {
            let dx = mol.atoms[lid].x - cx;
            let dy = mol.atoms[lid].y - cy;
            let l = dx.hypot(dy).max(1e-6);
            (dx / l, dy / l, if is_up { 0.8 } else { -0.8 })
        } else if lid == SMILES_BRACKET_H_SENTINEL || lid == SMILES_LONE_PAIR_SENTINEL {
            let p_ang = plane.iter().find(|&&(pr, _)| pr == r).unwrap().1;
            (p_ang.cos(), p_ang.sin(), 0.0)
        } else {
            let dx = mol.atoms[lid].x - cx;
            let dy = mol.atoms[lid].y - cy;
            let l = dx.hypot(dy).max(1e-6);
            (dx / l, dy / l, 0.0)
        };
        vecs[r] = v;
    }
    let _ = w_rank;
    // Signed volume of (v0-v3, v1-v3, v2-v3). Looking down C->v3:
    // CW (R) has negative cross(v0-v3, v1-v3) dot (v2-v3) in right-handed coords.
    let a = (
        vecs[0].0 - vecs[3].0,
        vecs[0].1 - vecs[3].1,
        vecs[0].2 - vecs[3].2,
    );
    let b = (
        vecs[1].0 - vecs[3].0,
        vecs[1].1 - vecs[3].1,
        vecs[1].2 - vecs[3].2,
    );
    let c = (
        vecs[2].0 - vecs[3].0,
        vecs[2].1 - vecs[3].1,
        vecs[2].2 - vecs[3].2,
    );
    let det = a.0 * (b.1 * c.2 - b.2 * c.1) - a.1 * (b.0 * c.2 - b.2 * c.0)
        + a.2 * (b.0 * c.1 - b.1 * c.0);
    if det.abs() < 1e-6 {
        return None;
    }
    Some(if det < 0.0 { 'R' } else { 'S' })
}

fn perceive_ez_from_smiles_dir(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    u: usize,
    v: usize,
    u_hi: usize,
    v_hi: usize,
) -> Option<char> {
    let dir_u = directional_sign_from_atom(mol, adj, u, v)?;
    let dir_v = directional_sign_from_atom(mol, adj, v, u)?;
    // `dir_u` is +1 if the *reference* ligand at u points UP relative to u->v.
    let (u_ref, u_sign) = dir_u;
    let (v_ref, v_sign) = dir_v;
    let u_hi_sign = if u_hi == u_ref { u_sign } else { -u_sign };
    let v_hi_sign = if v_hi == v_ref { v_sign } else { -v_sign };
    Some(if u_hi_sign == v_hi_sign { 'Z' } else { 'E' })
}

fn directional_sign_from_atom(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    center: usize,
    other_end: usize,
) -> Option<(usize, i8)> {
    for &(nb, bi) in &adj[center] {
        if nb == other_end {
            continue;
        }
        let b = &mol.bonds[bi];
        let raw = match b.stereo {
            BondStereoTag::Slash => 1i8,
            BondStereoTag::Backslash => -1i8,
            _ => continue,
        };
        // Stored direction runs a -> b. Flip sign if center == b.
        let sign = if b.a == center { raw } else { -raw };
        return Some((nb, sign));
    }
    None
}
