//! Core molecular graph, periodic table constants, and chemical document model.
//!
//! Provenance: original clean-room design. Element symbols and standard atomic mass
//! numbers follow IUPAC standard periodic table data; single-bond covalent radii
//! follow Pyykkö & Atsumi, *Chem. Eur. J.* 2009, 15, 186–197. Hill formula ordering
//! follows Hill, *J. Am. Chem. Soc.* 1900, 22, 478–494.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::fmt;

/// Error returned by molecular parsing, formatting, and perception routines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChemError {
    pub message: String,
}

impl ChemError {
    pub fn new(msg: impl Into<String>) -> Self {
        Self {
            message: msg.into(),
        }
    }
}

impl fmt::Display for ChemError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ChemError {}

/// IUPAC element symbols indexed by atomic number (`0` = dummy `"*"`, `1..=118` = `"H"`..`"Og"`).
pub const ELEMENT_SYMBOLS: [&str; 119] = [
    "*", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S",
    "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
    "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
    "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm",
    "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn",
    "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
];

/// Most-abundant / standard integer mass numbers indexed by atomic number (`0` = `0`).
pub const DEFAULT_MASS_NUMBERS: [u16; 119] = [
    0, 1, 4, 7, 9, 11, 12, 14, 16, 19, 20, 23, 24, 27, 28, 31, 32, 35, 40, 39, 40, 45, 48, 51, 52,
    55, 56, 59, 58, 63, 64, 69, 74, 75, 80, 79, 84, 85, 88, 89, 90, 93, 98, 98, 102, 103, 106, 107,
    114, 115, 120, 121, 130, 127, 132, 133, 138, 139, 140, 141, 142, 145, 152, 153, 158, 159, 164,
    165, 166, 169, 174, 175, 180, 181, 184, 187, 192, 193, 195, 197, 202, 205, 208, 209, 209, 210,
    222, 223, 226, 227, 232, 231, 238, 237, 244, 243, 247, 247, 251, 252, 257, 258, 259, 266, 267,
    268, 269, 270, 277, 278, 281, 282, 285, 286, 289, 290, 293, 294, 294,
];

/// Single-bond covalent radii (Ångström), Pyykkö & Atsumi (2009).
const COVALENT_RADII: [f64; 119] = [
    0.75, 0.32, 0.46, 1.33, 1.02, 0.85, 0.75, 0.71, 0.63, 0.64, 0.67, 1.55, 1.39, 1.26, 1.16, 1.11,
    1.03, 0.99, 0.96, 1.96, 1.71, 1.48, 1.36, 1.34, 1.22, 1.19, 1.16, 1.11, 1.10, 1.12, 1.18, 1.24,
    1.21, 1.21, 1.16, 1.14, 1.17, 2.10, 1.85, 1.63, 1.54, 1.47, 1.38, 1.28, 1.25, 1.25, 1.20, 1.28,
    1.36, 1.42, 1.40, 1.40, 1.36, 1.33, 1.31, 2.32, 1.96, 1.80, 1.63, 1.76, 1.74, 1.73, 1.72, 1.68,
    1.69, 1.68, 1.67, 1.66, 1.65, 1.64, 1.70, 1.62, 1.52, 1.46, 1.37, 1.31, 1.29, 1.22, 1.23, 1.24,
    1.33, 1.44, 1.44, 1.51, 1.45, 1.47, 1.42, 2.23, 2.01, 1.86, 1.75, 1.69, 1.70, 1.71, 1.72, 1.66,
    1.66, 1.68, 1.68, 1.65, 1.67, 1.73, 1.76, 1.61, 1.57, 1.49, 1.43, 1.41, 1.34, 1.29, 1.28, 1.21,
    1.22, 1.36, 1.43, 1.62, 1.75, 1.65, 1.57,
];

/// Lookup atomic number from an element symbol (case-insensitive; `"*"` maps to `0`).
pub fn atomic_number_from_symbol(sym: &str) -> Option<u8> {
    let s = sym.trim();
    if s == "*" {
        return Some(0);
    }
    ELEMENT_SYMBOLS
        .iter()
        .enumerate()
        .skip(1)
        .find(|(_, &el)| el.eq_ignore_ascii_case(s))
        .map(|(z, _)| z as u8)
}

/// Return the IUPAC element symbol for atomic number `z` (`"*"` if `0` or out of range).
pub fn symbol_from_atomic_number(z: u8) -> &'static str {
    ELEMENT_SYMBOLS.get(z as usize).copied().unwrap_or("*")
}

/// Return the Pyykkö & Atsumi single-bond covalent radius in Ångström.
pub fn covalent_radius(z: u8) -> f64 {
    COVALENT_RADII.get(z as usize).copied().unwrap_or(0.75)
}

/// Return `true` for alkali, alkaline earth, transition, lanthanide, actinide, and post-transition metals.
pub fn is_metal(z: u8) -> bool {
    matches!(
        z,
        3 | 4
            | 11..=13
            | 19..=31
            | 37..=50
            | 55..=84
            | 87..=116
    )
}

/// Spin multiplicity / radical state of an atom.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum Radical {
    #[default]
    None,
    Singlet,
    Doublet,
    Triplet,
}

impl Radical {
    /// Number of bonding valence slots consumed by unpaired/non-bonding radical electrons.
    pub fn valence_deficit(self) -> u8 {
        match self {
            Radical::None => 0,
            Radical::Singlet => 2,
            Radical::Doublet => 1,
            Radical::Triplet => 2,
        }
    }
}

/// Tetrahedral stereo parity defined by an ordered list of 4 neighbor atom indices.
///
/// Sentinel values: `usize::MAX` denotes an implicit hydrogen; `usize::MAX - 1` denotes a lone pair.
/// `clockwise == true` means looking from `neighbors[0]` toward the center,
/// `neighbors[1] -> neighbors[2] -> neighbors[3]` progresses clockwise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TetrahedralParity {
    pub neighbors: [usize; 4],
    pub clockwise: bool,
}

/// Bond order and 2D stereochemical display style.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum BondKind {
    #[default]
    Single,
    Double,
    Triple,
    Aromatic,
    WedgeUp,
    HashDown,
    HollowWedge,
    Wavy,
    Bold,
    Dashed,
    Dative,
    Hydrogen,
    Ionic,
}

impl BondKind {
    /// Integer bond order contribution to atom valence.
    pub fn valence_order(self) -> u8 {
        self.order_u8()
    }

    /// Integer bond order (`1` for single/stereo-display/aromatic, `2` for double, `3` for triple, `0` for non-covalent/dative).
    pub fn order_u8(self) -> u8 {
        match self {
            BondKind::Single
            | BondKind::WedgeUp
            | BondKind::HashDown
            | BondKind::HollowWedge
            | BondKind::Wavy
            | BondKind::Bold
            | BondKind::Dashed
            | BondKind::Aromatic => 1,
            BondKind::Double => 2,
            BondKind::Triple => 3,
            BondKind::Dative | BondKind::Hydrogen | BondKind::Ionic => 0,
        }
    }

    /// Returns `true` if this bond variant carries 2D stereochemical wedge/hash/wavy styling.
    pub fn is_stereo_display(self) -> bool {
        matches!(
            self,
            BondKind::WedgeUp
                | BondKind::HashDown
                | BondKind::HollowWedge
                | BondKind::Wavy
                | BondKind::Bold
                | BondKind::Dashed
        )
    }
}

/// Explicit double-bond configuration relative to reference substituents on each endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum DoubleBondGeometry {
    #[default]
    Auto,
    Cis {
        ref_a: usize,
        ref_b: usize,
    },
    Trans {
        ref_a: usize,
        ref_b: usize,
    },
    Either,
}

/// An atom (or superatom / dummy node) in a molecular graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Atom {
    pub z: u8,
    pub symbol: String,
    pub isotope: Option<u16>,
    pub formal_charge: i8,
    pub radical: Radical,
    pub explicit_valence: Option<u8>,
    pub explicit_hydrogens: Option<u8>,
    pub aromatic: bool,
    pub x: f64,
    pub y: f64,
    pub z_coord: Option<f64>,
    pub superatom_label: Option<String>,
    pub inner_fragment: Option<Box<Molecule>>,
    pub atom_number: Option<String>,
    pub atom_map: Option<u16>,
    pub attachment_point: Option<u8>,
    pub multi_center_atoms: Vec<usize>,
    pub parity: Option<TetrahedralParity>,
}

impl Atom {
    /// Construct an atom from an element symbol, deuterium/tritium (`"D"`/`"T"`), or known
    /// abbreviation label (e.g., `"Boc"`, `"Ph"`). Falls back to `z = 0` for unknown labels.
    pub fn new(symbol: &str) -> Self {
        let trimmed = symbol.trim();
        let (z, normalized, isotope, superatom_label) = if trimmed == "D" {
            (1, "H".to_string(), Some(2), None)
        } else if trimmed == "T" {
            (1, "H".to_string(), Some(3), None)
        } else if let Some(z) = atomic_number_from_symbol(trimmed) {
            (z, symbol_from_atomic_number(z).to_string(), None, None)
        } else if let Some(canon) = super::abbreviations::canonical_abbreviation_name(trimmed) {
            (0, "*".to_string(), None, Some(canon.to_string()))
        } else {
            (0, trimmed.to_string(), None, None)
        };
        Self {
            z,
            symbol: normalized,
            isotope,
            formal_charge: 0,
            radical: Radical::None,
            explicit_valence: None,
            explicit_hydrogens: None,
            aromatic: false,
            x: 0.0,
            y: 0.0,
            z_coord: None,
            superatom_label,
            inner_fragment: None,
            atom_number: None,
            atom_map: None,
            attachment_point: None,
            multi_center_atoms: Vec::new(),
            parity: None,
        }
    }

    /// Construct a collapsed superatom node with the given abbreviation label.
    pub fn new_superatom(label: &str) -> Self {
        let mut atom = Self::new("*");
        atom.superatom_label = Some(label.to_string());
        atom
    }

    /// Construct an atom from atomic number and 2D coordinates.
    pub fn from_z_xy(z: u8, x: f64, y: f64) -> Self {
        let mut atom = Self::new(symbol_from_atomic_number(z));
        atom.z = z;
        atom.x = x;
        atom.y = y;
        atom
    }

    /// Return the explicit isotope mass number, or the standard mass number if unspecified.
    pub fn mass_number(&self) -> u16 {
        self.isotope.unwrap_or_else(|| {
            DEFAULT_MASS_NUMBERS
                .get(self.z as usize)
                .copied()
                .unwrap_or(0)
        })
    }
}

/// An undirected bond between two atom indices with optional double-bond geometry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bond {
    pub a: usize,
    pub b: usize,
    pub kind: BondKind,
    pub double_geometry: DoubleBondGeometry,
}

impl Bond {
    pub fn new(a: usize, b: usize, kind: BondKind) -> Self {
        Self {
            a,
            b,
            kind,
            double_geometry: DoubleBondGeometry::Auto,
        }
    }

    /// Given one endpoint index, return the opposite endpoint index.
    pub fn other(&self, atom: usize) -> Option<usize> {
        if self.a == atom {
            Some(self.b)
        } else if self.b == atom {
            Some(self.a)
        } else {
            None
        }
    }

    pub fn is_aromatic(&self) -> bool {
        self.kind == BondKind::Aromatic
    }
}

/// A chemical structure graph with optional 2D/3D coordinates and metadata properties.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct Molecule {
    pub name: String,
    pub comment: String,
    pub atoms: Vec<Atom>,
    pub bonds: Vec<Bond>,
    pub properties: BTreeMap<String, String>,
}

/// Default neutral valence ladders for common main-group elements.
fn default_valences(z: u8, charge: i8) -> &'static [u8] {
    match z {
        1 => match charge {
            0 => &[1],
            _ => &[0],
        },
        5 => match charge {
            -1 => &[4],
            1 => &[2],
            _ => &[3],
        },
        6 => match charge {
            -1 | 1 => &[3],
            -2 | 2 => &[2],
            _ => &[4],
        },
        7 => match charge {
            -1 => &[2],
            -2 => &[1],
            1 => &[4],
            _ => &[3],
        },
        8 => match charge {
            -1 => &[1],
            1 => &[3],
            _ => &[2],
        },
        9 | 17 | 35 | 53 => match charge {
            -1 => &[0],
            1 => &[2],
            _ => match z {
                9 => &[1],
                _ => &[1, 3, 5, 7],
            },
        },
        14 => match charge {
            -1 | 1 => &[3],
            _ => &[4],
        },
        15 => match charge {
            -1 => &[2, 4],
            1 => &[4],
            _ => &[3, 5],
        },
        16 | 34 => match charge {
            -1 => &[1, 3, 5],
            1 => &[3, 5],
            _ => &[2, 4, 6],
        },
        _ => &[],
    }
}

fn remap_neighbor_idx(idx: usize, map: &BTreeMap<usize, usize>) -> Option<usize> {
    if idx == usize::MAX || idx == usize::MAX - 1 {
        Some(idx)
    } else {
        map.get(&idx).copied()
    }
}

fn offset_neighbor_idx(idx: usize, offset: usize) -> usize {
    if idx == usize::MAX || idx == usize::MAX - 1 {
        idx
    } else {
        idx + offset
    }
}

impl Molecule {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_name(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ..Self::default()
        }
    }

    pub fn add_atom(&mut self, atom: Atom) -> usize {
        let idx = self.atoms.len();
        self.atoms.push(atom);
        idx
    }

    pub fn add_bond(&mut self, a: usize, b: usize, kind: BondKind) -> usize {
        let idx = self.bonds.len();
        self.bonds.push(Bond::new(a, b, kind));
        idx
    }

    pub fn find_bond(&self, u: usize, v: usize) -> Option<usize> {
        self.bonds
            .iter()
            .position(|b| (b.a == u && b.b == v) || (b.a == v && b.b == u))
    }

    /// Return `(neighbor_atom_index, bond_index)` excluding `Hydrogen` and `Ionic` bonds.
    pub fn neighbors(&self, atom: usize) -> Vec<(usize, usize)> {
        self.bonds
            .iter()
            .enumerate()
            .filter(|(_, b)| !matches!(b.kind, BondKind::Hydrogen | BondKind::Ionic))
            .filter_map(|(bi, b)| b.other(atom).map(|nb| (nb, bi)))
            .collect()
    }

    /// Return `(neighbor_atom_index, bond_index)` for covalent bonds (excluding `Dative`, `Hydrogen`, and `Ionic`).
    pub fn covalent_neighbors(&self, atom: usize) -> Vec<(usize, usize)> {
        self.bonds
            .iter()
            .enumerate()
            .filter(|(_, b)| {
                !matches!(
                    b.kind,
                    BondKind::Dative | BondKind::Hydrogen | BondKind::Ionic
                )
            })
            .filter_map(|(bi, b)| b.other(atom).map(|nb| (nb, bi)))
            .collect()
    }

    /// Compute the implicit hydrogen count on atom `idx`.
    pub fn implicit_hydrogens(&self, idx: usize) -> u8 {
        let Some(atom) = self.atoms.get(idx) else {
            return 0;
        };
        if let Some(h) = atom.explicit_hydrogens {
            return h;
        }
        if atom.z == 0 || atom.superatom_label.is_some() {
            return 0;
        }

        let mut order_sum: u8 = 0;
        let mut arom_bonds: u8 = 0;
        let mut has_double = false;
        let mut has_triple = false;
        for b in &self.bonds {
            if b.other(idx).is_none() {
                continue;
            }
            if matches!(b.kind, BondKind::Hydrogen | BondKind::Ionic) {
                continue;
            }
            match b.kind {
                BondKind::Aromatic => {
                    order_sum = order_sum.saturating_add(1);
                    arom_bonds = arom_bonds.saturating_add(1);
                }
                BondKind::Double => {
                    order_sum = order_sum.saturating_add(2);
                    has_double = true;
                }
                BondKind::Triple => {
                    order_sum = order_sum.saturating_add(3);
                    has_triple = true;
                }
                _ => {
                    order_sum = order_sum.saturating_add(b.kind.valence_order());
                }
            }
        }

        let rad_def = atom.radical.valence_deficit();
        if let Some(ev) = atom.explicit_valence {
            // CTfile V2000/V3000 valence already fixes total bonding valence (bonds + implicit H);
            // do not subtract radical valence deficit a second time.
            return ev.saturating_sub(order_sum);
        }

        let eff_order = if arom_bonds >= 2 && !has_double && !has_triple {
            match (atom.z, atom.formal_charge) {
                (6, 0) | (14, 0) => order_sum.saturating_add(1),
                (7, 1) => order_sum.saturating_add(1),
                (7, 0) => {
                    // Without explicit H, aromatic neutral N (e.g. pyridine) carries no implicit H.
                    return 0;
                }
                (8, 0) | (16, 0) | (34, 0) => return 0,
                (15, 0) => order_sum.saturating_add(1),
                _ => order_sum.saturating_add(1),
            }
        } else if arom_bonds == 1 && atom.aromatic && !has_double && !has_triple {
            // Partially kekulized or exocyclic aromatic bond: leave bond sum as-is.
            order_sum
        } else {
            order_sum
        };

        let valences = default_valences(atom.z, atom.formal_charge);
        if valences.is_empty() {
            return 0;
        }
        let used = eff_order.saturating_add(rad_def);
        if atom.z == 16 && atom.formal_charge == 0 && atom.aromatic && arom_bonds >= 2 {
            return 0;
        }
        for &v in valences {
            if v >= used {
                return v - used;
            }
        }
        0
    }

    /// Return implicit hydrogens plus explicitly bonded hydrogen atoms on `idx`.
    pub fn total_hydrogens(&self, idx: usize) -> u8 {
        let mut h = self.implicit_hydrogens(idx);
        for (nb, _) in self.covalent_neighbors(idx) {
            if self.atoms.get(nb).is_some_and(|a| a.z == 1) {
                h = h.saturating_add(1);
            }
        }
        h
    }

    /// Returns `true` if 2D coordinates are missing, non-finite, or collapsed to a single point.
    pub fn needs_2d_coords(&self) -> bool {
        if self.atoms.len() <= 1 {
            return self
                .atoms
                .iter()
                .any(|a| !a.x.is_finite() || !a.y.is_finite());
        }
        if self
            .atoms
            .iter()
            .any(|a| !a.x.is_finite() || !a.y.is_finite())
        {
            return true;
        }
        let (min_x, min_y, max_x, max_y) = self.bounds_2d().unwrap_or((0.0, 0.0, 0.0, 0.0));
        (max_x - min_x).hypot(max_y - min_y) < 1e-6
    }

    /// Returns `true` if every atom carries a finite `z_coord` (even when all values are `0.0`).
    pub fn has_3d_coords(&self) -> bool {
        !self.atoms.is_empty()
            && self
                .atoms
                .iter()
                .all(|a| a.z_coord.is_some_and(|z| z.is_finite()))
    }

    /// Return connected components as sorted vectors of atom indices.
    pub fn connected_components(&self) -> Vec<Vec<usize>> {
        let n = self.atoms.len();
        let mut adj = vec![Vec::new(); n];
        for b in &self.bonds {
            if b.a < n && b.b < n {
                adj[b.a].push(b.b);
                adj[b.b].push(b.a);
            }
        }
        let mut visited = vec![false; n];
        let mut comps = Vec::new();
        for start in 0..n {
            if visited[start] {
                continue;
            }
            visited[start] = true;
            let mut q = VecDeque::new();
            q.push_back(start);
            let mut comp = Vec::new();
            while let Some(u) = q.pop_front() {
                comp.push(u);
                for &v in &adj[u] {
                    if !visited[v] {
                        visited[v] = true;
                        q.push_back(v);
                    }
                }
            }
            comp.sort_unstable();
            comps.push(comp);
        }
        comps
    }

    /// Split this molecule into one independent `Molecule` per connected component.
    pub fn split_fragments(&self) -> Vec<Molecule> {
        self.connected_components()
            .into_iter()
            .map(|comp| self.extract_subgraph(&comp))
            .collect()
    }

    /// Extract the induced subgraph over `atom_indices`, remapping parity and double-bond references.
    pub fn extract_subgraph(&self, atom_indices: &[usize]) -> Molecule {
        let mut mol = Molecule::with_name(self.name.clone());
        let mut index_map = BTreeMap::new();
        for &old_i in atom_indices {
            if old_i >= self.atoms.len() || index_map.contains_key(&old_i) {
                continue;
            }
            let new_i = mol.atoms.len();
            index_map.insert(old_i, new_i);
            mol.atoms.push(self.atoms[old_i].clone());
        }
        for atom in &mut mol.atoms {
            if let Some(p) = atom.parity {
                let mapped = [
                    remap_neighbor_idx(p.neighbors[0], &index_map),
                    remap_neighbor_idx(p.neighbors[1], &index_map),
                    remap_neighbor_idx(p.neighbors[2], &index_map),
                    remap_neighbor_idx(p.neighbors[3], &index_map),
                ];
                if let [Some(a), Some(b), Some(c), Some(d)] = mapped {
                    atom.parity = Some(TetrahedralParity {
                        neighbors: [a, b, c, d],
                        clockwise: p.clockwise,
                    });
                } else {
                    atom.parity = None;
                }
            }
            atom.multi_center_atoms = atom
                .multi_center_atoms
                .iter()
                .filter_map(|&i| index_map.get(&i).copied())
                .collect();
        }
        for b in &self.bonds {
            if let (Some(&na), Some(&nb)) = (index_map.get(&b.a), index_map.get(&b.b)) {
                let geom = match b.double_geometry {
                    DoubleBondGeometry::Cis { ref_a, ref_b } => {
                        match (index_map.get(&ref_a), index_map.get(&ref_b)) {
                            (Some(&ra), Some(&rb)) => DoubleBondGeometry::Cis {
                                ref_a: ra,
                                ref_b: rb,
                            },
                            _ => DoubleBondGeometry::Auto,
                        }
                    }
                    DoubleBondGeometry::Trans { ref_a, ref_b } => {
                        match (index_map.get(&ref_a), index_map.get(&ref_b)) {
                            (Some(&ra), Some(&rb)) => DoubleBondGeometry::Trans {
                                ref_a: ra,
                                ref_b: rb,
                            },
                            _ => DoubleBondGeometry::Auto,
                        }
                    }
                    other => other,
                };
                mol.bonds.push(Bond {
                    a: na,
                    b: nb,
                    kind: b.kind,
                    double_geometry: geom,
                });
            }
        }
        mol
    }

    /// Append all atoms and bonds from `other` into `self`, returning the atom index offset.
    pub fn append_molecule(&mut self, other: &Molecule) -> usize {
        let offset = self.atoms.len();
        for mut atom in other.atoms.iter().cloned() {
            if let Some(p) = &mut atom.parity {
                p.neighbors = p.neighbors.map(|idx| offset_neighbor_idx(idx, offset));
            }
            atom.multi_center_atoms = atom
                .multi_center_atoms
                .into_iter()
                .map(|idx| idx + offset)
                .collect();
            self.atoms.push(atom);
        }
        for b in &other.bonds {
            let geom = match b.double_geometry {
                DoubleBondGeometry::Cis { ref_a, ref_b } => DoubleBondGeometry::Cis {
                    ref_a: ref_a + offset,
                    ref_b: ref_b + offset,
                },
                DoubleBondGeometry::Trans { ref_a, ref_b } => DoubleBondGeometry::Trans {
                    ref_a: ref_a + offset,
                    ref_b: ref_b + offset,
                },
                other_geom => other_geom,
            };
            self.bonds.push(Bond {
                a: b.a + offset,
                b: b.b + offset,
                kind: b.kind,
                double_geometry: geom,
            });
        }
        offset
    }

    /// Compute the Hill-system molecular formula including implicit hydrogens and isotopes.
    ///
    /// Hydrogen-2 and hydrogen-3 are written as `D` and `T`; all other explicit isotopes are
    /// bracketed (`[13C]`, `[15N]`, etc.) and sorted by base element symbol with unlabeled atoms
    /// immediately preceding labeled ones.
    pub fn hill_formula(&self) -> String {
        let mut counts: BTreeMap<(&str, Option<u16>), usize> = BTreeMap::new();
        for (i, atom) in self.atoms.iter().enumerate() {
            if atom.z == 0 || atom.superatom_label.is_some() {
                continue;
            }
            let key = match (atom.z, atom.isotope) {
                (1, Some(2)) => ("D", None),
                (1, Some(3)) => ("T", None),
                (z, iso) => (symbol_from_atomic_number(z), iso),
            };
            *counts.entry(key).or_insert(0) += 1;
            let ih = self.implicit_hydrogens(i) as usize;
            if ih > 0 {
                *counts.entry(("H", None)).or_insert(0) += ih;
            }
        }
        let has_c = counts.keys().any(|&(sym, _)| sym == "C");
        let mut entries: Vec<(&str, Option<u16>, usize)> = counts
            .into_iter()
            .filter(|&(_, cnt)| cnt > 0)
            .map(|((sym, iso), cnt)| (sym, iso, cnt))
            .collect();
        fn rank(has_c: bool, sym: &str, iso: Option<u16>) -> (u8, &str, u8, u16) {
            if has_c {
                match sym {
                    "C" => (0, sym, u8::from(iso.is_some()), iso.unwrap_or(0)),
                    "H" => (1, sym, u8::from(iso.is_some()), iso.unwrap_or(0)),
                    "D" | "T" => (2, sym, 0, 0),
                    _ => (3, sym, u8::from(iso.is_some()), iso.unwrap_or(0)),
                }
            } else {
                (0, sym, u8::from(iso.is_some()), iso.unwrap_or(0))
            }
        }
        entries.sort_by(|a, b| rank(has_c, a.0, a.1).cmp(&rank(has_c, b.0, b.1)));
        let mut out = String::new();
        for (sym, iso, count) in entries {
            if let Some(a) = iso {
                out.push('[');
                out.push_str(&a.to_string());
                out.push_str(sym);
                out.push(']');
            } else {
                out.push_str(sym);
            }
            if count > 1 {
                out.push_str(&count.to_string());
            }
        }
        out
    }

    /// Sum of formal charges over all atoms.
    pub fn total_charge(&self) -> i32 {
        self.atoms.iter().map(|a| a.formal_charge as i32).sum()
    }

    /// Return `(min_x, min_y, max_x, max_y)` over all atoms, or `None` if empty.
    pub fn bounds_2d(&self) -> Option<(f64, f64, f64, f64)> {
        let first = self.atoms.first()?;
        let (mut min_x, mut max_x) = (first.x, first.x);
        let (mut min_y, mut max_y) = (first.y, first.y);
        for a in &self.atoms[1..] {
            if a.x < min_x {
                min_x = a.x;
            }
            if a.x > max_x {
                max_x = a.x;
            }
            if a.y < min_y {
                min_y = a.y;
            }
            if a.y > max_y {
                max_y = a.y;
            }
        }
        Some((min_x, min_y, max_x, max_y))
    }
}

/// Visual style of a reaction arrow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ReactionArrowKind {
    #[default]
    Solid,
    Equilibrium,
    UnbalancedEquilibrium,
    Resonance,
    Retrosynthetic,
    NoGoCross,
    NoGoHash,
    Dashed,
}

/// A reaction scheme arrow with optional condition annotations above/below.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReactionArrow {
    pub kind: ReactionArrowKind,
    pub tail: (f64, f64),
    pub head: (f64, f64),
    pub above_text: Option<String>,
    pub below_text: Option<String>,
}

/// Attachment target for a curved electron-pushing arrow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MechanismAnchor {
    Atom { mol: usize, atom: usize },
    Bond { mol: usize, bond: usize },
}

/// Curved mechanism arrow (`electrons = 2` full head, `1` fishhook).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CurvedArrow {
    pub electrons: u8,
    pub start: (f64, f64),
    pub control: (f64, f64),
    pub end: (f64, f64),
    pub source_anchor: Option<MechanismAnchor>,
    pub target_anchor: Option<MechanismAnchor>,
}

/// Delimiter shape for polymer/group brackets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum BracketStyle {
    #[default]
    Square,
    Round,
    Brace,
}

/// Semantic meaning of a bracketed region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum BracketUsage {
    #[default]
    Sru,
    MultipleGroup,
    Copolymer,
    CopolymerAlternating,
    CopolymerBlock,
    CopolymerRandom,
    Monomer,
    Mixture,
    Generic,
}

/// Bracket annotation surrounding a region or set of atoms.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bracket {
    pub style: BracketStyle,
    pub usage: BracketUsage,
    pub bounds: (f64, f64, f64, f64),
    pub subscript: String,
    pub superscript: Option<String>,
    pub enclosed_atoms: Vec<(usize, usize)>,
}

/// Atomic or hybrid orbital graphic type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum OrbitalKind {
    #[default]
    S,
    P,
    Sp3,
    Dz2,
    Dxy,
}

/// Shading phase of an orbital lobe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum OrbitalPhase {
    #[default]
    FilledPlus,
    ShadedMinus,
    Hollow,
}

/// Orbital drawing element optionally anchored to an atom.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Orbital {
    pub kind: OrbitalKind,
    pub phase: OrbitalPhase,
    pub center: (f64, f64),
    pub axis_end: (f64, f64),
    pub atom_anchor: Option<(usize, usize)>,
}

/// Rendering style for a TLC plate spot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum TlcSpotStyle {
    #[default]
    Solid,
    Hollow,
    Shaded,
    UvActive,
}

/// A single spot on a thin-layer chromatography plate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TlcSpot {
    pub lane: usize,
    pub rf: f64,
    pub style: TlcSpotStyle,
    pub label: Option<String>,
}

/// Thin-layer chromatography plate annotation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TlcPlate {
    pub bounds: (f64, f64, f64, f64),
    pub origin_fraction: f64,
    pub solvent_front_fraction: f64,
    pub lane_labels: Vec<String>,
    pub spots: Vec<TlcSpot>,
}

/// Styled run within a rich text annotation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextSpan {
    pub text: String,
    pub bold: bool,
    pub italic: bool,
    pub subscript: bool,
    pub superscript: bool,
    pub font_size_pt: Option<f64>,
    pub color_rgb: Option<(u8, u8, u8)>,
}

impl TextSpan {
    pub fn plain(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            bold: false,
            italic: false,
            subscript: false,
            superscript: false,
            font_size_pt: None,
            color_rgb: None,
        }
    }
}

/// Positioned rich-text label on a chemical document canvas.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RichTextBox {
    pub position: (f64, f64),
    pub spans: Vec<TextSpan>,
}

impl RichTextBox {
    pub fn plain(x: f64, y: f64, text: impl Into<String>) -> Self {
        Self {
            position: (x, y),
            spans: vec![TextSpan::plain(text)],
        }
    }

    pub fn plain_text(&self) -> String {
        let mut s = String::new();
        for span in &self.spans {
            s.push_str(&span.text);
        }
        s
    }
}

/// Geometric annotation primitive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ShapeKind {
    #[default]
    Rectangle,
    RoundedRectangle,
    Oval,
    Circle,
    Line,
}

/// A decorative vector shape on a chemical document canvas.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanvasShape {
    pub kind: ShapeKind,
    pub bounds: (f64, f64, f64, f64),
    pub dashed: bool,
    pub filled: bool,
}

/// Multi-molecule chemical drawing document including scheme annotations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ChemDocument {
    pub title: String,
    pub molecules: Vec<Molecule>,
    pub reaction_arrows: Vec<ReactionArrow>,
    pub curved_arrows: Vec<CurvedArrow>,
    pub brackets: Vec<Bracket>,
    pub orbitals: Vec<Orbital>,
    pub tlc_plates: Vec<TlcPlate>,
    pub text_boxes: Vec<RichTextBox>,
    pub shapes: Vec<CanvasShape>,
}

impl ChemDocument {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_molecule(mol: Molecule) -> Self {
        Self {
            title: mol.name.clone(),
            molecules: vec![mol],
            ..Self::default()
        }
    }

    /// Merge all molecules in this document into a single disconnected `Molecule`.
    pub fn merged_molecule(&self) -> Molecule {
        let mut merged = Molecule::with_name(self.title.clone());
        for mol in &self.molecules {
            merged.append_molecule(mol);
        }
        merged
    }
}
