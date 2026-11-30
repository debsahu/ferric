//! Clean-room pure-Rust GINE/MPNN ¹H and ¹³C NMR chemical shift predictor & `FERRIC_NMRGNN_V1`
//! compact quantized binary codec.
//!
//! Provenance & References:
//! - Jonas, E.; Kuhn, S. *J. Cheminform.* **2019**, 11, 50 ("Rapid prediction of NMR spectral
//!   properties with quantified uncertainty").
//! - Hu, W.; Liu, B.; Gomes, J.; Zitnik, M.; Liang, P.; Pande, V.; Leskovec, J. *ICLR* **2020**
//!   ("Strategies for Pre-training Graph Neural Networks", GINE convolution with edge features).
//! - Xu, K.; Hu, W.; Leskovec, J.; Jegelka, S. *ICLR* **2019** ("How Powerful are Graph Neural
//!   Networks?", GIN / Jumping Knowledge readout).
//! - Ba, J. L.; Kiros, J. R.; Hinton, G. E. *arXiv:1607.06450* **2016** (Layer Normalization).
//! - Ramachandran, P.; Zoph, B.; Le, Q. V. *arXiv:1710.05941* **2017** (SiLU / Swish activation).
//! - Nix, D. A.; Weigend, A. S. *IEEE ICNN* **1994** & Lakshminarayanan, B.; Pritzel, A.;
//!   Blundell, C. *NeurIPS* **2017** (Heteroscedastic dual-head `(mu, sigma)` Deep Ensembles).

use crate::octet_analyt::{is_metal_element, AnalytMol, BondStereoTag};
use crate::torsion_db::sha256_hex;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;

/// Input node feature width per heavy atom.
pub const NODE_FEAT_DIM: usize = 44;
/// Input edge feature width per directed heavy-atom bond.
pub const EDGE_FEAT_DIM: usize = 14;
/// Solvent conditioning one-hot width.
pub const SOLVENT_DIM: usize = 7;

/// Security / DoS safety bounds for graph inference and model deserialization.
pub const MAX_ATOMS: usize = 512;
pub const MAX_BONDS: usize = 2048;
pub const MAX_BUNDLE_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_LAYERS: usize = 16;
pub const MAX_HIDDEN_DIM: usize = 512;
pub const MAX_ENSEMBLE_MEMBERS: usize = 16;
pub const MAX_METADATA_BYTES: usize = 1024 * 1024;

/// Layer normalization numerical stability epsilon.
pub const LAYER_NORM_EPS: f32 = 1e-5;
/// Minimum positive standard deviation floor (ppm) for softplus readout.
pub const SIGMA_FLOOR: f32 = 1e-3;

/// Compact quantized model bundle magic header and format version.
pub const FERRIC_NMRGNN_MAGIC: &[u8; 8] = b"FNMRGN01";
pub const FERRIC_NMRGNN_VERSION: u32 = 1;
const HEADER_BYTES: usize = 52;
const FLAG_WEIGHTS_TRAINED: u32 = 1;

/// Canonical solvent class names indexed `0..SOLVENT_DIM`.
pub const SOLVENT_NAMES: [&str; SOLVENT_DIM] = [
    "CDCl3",
    "DMSO-d6",
    "CD3OD",
    "D2O",
    "Acetone-d6",
    "C6D6",
    "Other",
];

/// Map a solvent string to one of the 7 canonical solvent class indices.
///
/// Indices:
/// `0 = CDCl3`, `1 = DMSO-d6`, `2 = CD3OD`, `3 = D2O`, `4 = Acetone-d6`, `5 = C6D6`, `6 = Other`.
pub fn solvent_to_index(solvent: Option<&str>) -> usize {
    let Some(raw) = solvent else {
        return 6;
    };
    let s = raw
        .trim()
        .to_ascii_lowercase()
        .replace('₃', "3")
        .replace('₂', "2")
        .replace('₆', "6");
    if s.is_empty() {
        return 6;
    }
    // Mixed solvent systems (e.g. "CDCl3 + C6D6" or "Methanol-D4/D2O") map to Other (6),
    // except standard aqueous H2O/D2O which maps to D2O (3).
    let is_h2o_d2o = s.contains("h2o/d2o") || s.contains("d2o/h2o");
    if !is_h2o_d2o && (s.contains('+') || (s.contains('/') && !s.contains("cd3od/d4"))) {
        return 6;
    }
    if s.contains("cdcl3") || s.contains("chloroform") || s.contains("trichloromethane") {
        0
    } else if s.contains("dmso")
        || s.contains("dimethylsulfoxide")
        || s.contains("dimethylsulphoxide")
        || s.contains("dimethyl sulfoxide")
        || s.contains("dimethyl sulphoxide")
        || s.contains("(cd3)2so")
    {
        1
    } else if s.contains("cd3od")
        || s.contains("meod")
        || s.contains("methanol")
        || s.contains("cd3oh")
    {
        2
    } else if s.contains("d2o")
        || s.contains("deuterium oxide")
        || s.contains("deuteriumoxide")
        || s == "water"
        || s.contains("water-d2")
        || is_h2o_d2o
    {
        3
    } else if s.contains("acetone") || s.contains("(cd3)2co") || s.contains("cd3cocd3") {
        4
    } else if s.contains("c6d6") || s.contains("benzene") {
        5
    } else {
        6
    }
}

/// Canonical solvent label for a `solvent_idx` (`0..SOLVENT_DIM`).
pub fn solvent_name_from_index(idx: usize) -> &'static str {
    SOLVENT_NAMES.get(idx).copied().unwrap_or("Other")
}

/// Errors returned by `nmr_gnn` feature extraction, codec parsing, and inference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NmrGnnError {
    /// Fail-closed guard: bundle is marked untrained and test opt-in was not enabled.
    UntrainedWeights,
    /// Nucleus ensemble contains zero members.
    EmptyEnsemble(&'static str),
    /// Molecule exceeds `MAX_ATOMS`.
    TooManyAtoms { count: usize, max: usize },
    /// Molecule exceeds `MAX_BONDS`.
    TooManyBonds { count: usize, max: usize },
    /// Bundle exceeds `MAX_BUNDLE_BYTES`.
    BundleTooLarge { bytes: usize, max: usize },
    /// Malformed header, truncated buffer, or out-of-range hyperparameters.
    InvalidFormat(String),
    /// SHA-256 payload digest verification failed.
    ChecksumMismatch { expected: String, actual: String },
    /// Tensor dimension mismatch.
    DimensionMismatch(String),
}

impl fmt::Display for NmrGnnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UntrainedWeights => {
                write!(
                    f,
                    "GNN model weights are marked untrained (fail-closed refusal)"
                )
            }
            Self::EmptyEnsemble(nuc) => write!(f, "GNN ensemble for {nuc} has zero members"),
            Self::TooManyAtoms { count, max } => {
                write!(f, "Molecule atom count {count} exceeds MAX_ATOMS ({max})")
            }
            Self::TooManyBonds { count, max } => {
                write!(f, "Molecule bond count {count} exceeds MAX_BONDS ({max})")
            }
            Self::BundleTooLarge { bytes, max } => {
                write!(
                    f,
                    "GNN bundle size {bytes} exceeds MAX_BUNDLE_BYTES ({max})"
                )
            }
            Self::InvalidFormat(msg) => write!(f, "Invalid FERRIC_NMRGNN_V1 bundle: {msg}"),
            Self::ChecksumMismatch { expected, actual } => write!(
                f,
                "FERRIC_NMRGNN_V1 SHA-256 checksum mismatch: expected {expected}, got {actual}"
            ),
            Self::DimensionMismatch(msg) => write!(f, "GNN dimension mismatch: {msg}"),
        }
    }
}

impl std::error::Error for NmrGnnError {}

/// Deterministic heavy-atom molecular graph and solvent features for GINE shift inference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NmrGraphFeatures {
    pub num_atoms: usize,
    pub num_edges: usize,
    /// Row-major `[num_atoms * NODE_FEAT_DIM]` node feature matrix (`f32`).
    pub x_node: Vec<f32>,
    /// Directed edge pairs `[src, dst]` in `0..num_atoms` (two directed edges per heavy bond).
    pub edge_index: Vec<[usize; 2]>,
    /// Row-major `[num_edges * EDGE_FEAT_DIM]` edge feature matrix (`f32`).
    pub edge_attr: Vec<f32>,
    /// Canonical solvent index in `0..SOLVENT_DIM`.
    pub solvent_idx: usize,
    /// One-hot solvent vector of length `SOLVENT_DIM`.
    pub solvent_onehot: [f32; SOLVENT_DIM],
    /// Mapping `heavy_idx -> original AnalytMol atom index`.
    pub from_mol: Vec<usize>,
    /// Reverse mapping `original AnalytMol atom index -> Some(heavy_idx)` (or `None` for protium `1H`).
    pub to_heavy: Vec<Option<usize>>,
    /// Element symbol for each heavy atom (`0..num_atoms`).
    pub heavy_elements: Vec<String>,
    /// Total attached protium (`1H`) count for each heavy atom (`0..num_atoms`).
    pub heavy_total_h: Vec<u8>,
}

#[derive(Debug, Clone)]
struct HeavyAtomInfo {
    el: String,
    charge: i8,
    total_h: u8,
    orig_idx: usize,
}

#[derive(Debug, Clone)]
struct HeavyBondInfo {
    a: usize,
    b: usize,
    order: u8,
    aromatic: bool,
    stereo: BondStereoTag,
    orig_bond_idx: usize,
}

fn is_metal_like(el: &str) -> bool {
    el == "*" || is_metal_element(el)
}

fn detect_hapto(atoms: &[HeavyAtomInfo], bonds: &[HeavyBondInfo]) -> Vec<Option<usize>> {
    let n = atoms.len();
    let mut out = vec![None; n];
    let mut metal_of: HashMap<usize, Vec<usize>> = HashMap::new();
    for b in bonds {
        for &(m, x) in &[(b.a, b.b), (b.b, b.a)] {
            if is_metal_like(&atoms[m].el) && !is_metal_like(&atoms[x].el) && atoms[x].el != "H" {
                metal_of.entry(x).or_default().push(m);
            }
        }
    }
    if metal_of.is_empty() {
        return out;
    }
    for b in bonds {
        if let (Some(ma), Some(mb)) = (metal_of.get(&b.a), metal_of.get(&b.b)) {
            if let Some(&shared) = ma.iter().find(|m| mb.contains(m)) {
                out[b.a] = Some(shared);
                out[b.b] = Some(shared);
            }
        }
    }
    out
}

fn heavy_sssr_rings(
    n: usize,
    bonds: &[HeavyBondInfo],
    adj: &[Vec<(usize, usize)>],
) -> Vec<Vec<usize>> {
    if n == 0 {
        return Vec::new();
    }
    let mut rings: Vec<Vec<usize>> = Vec::new();
    let mut seen_sets: Vec<HashSet<usize>> = Vec::new();
    for (bi, bond) in bonds.iter().enumerate() {
        if bond.order == 0 || bond.a >= n || bond.b >= n {
            continue;
        }
        let u = bond.a;
        let v = bond.b;
        let mut dist = vec![usize::MAX; n];
        let mut parent = vec![usize::MAX; n];
        let mut q = VecDeque::new();
        dist[u] = 0;
        q.push_back(u);
        while let Some(cur) = q.pop_front() {
            if cur == v {
                break;
            }
            if dist[cur] >= 14 {
                continue;
            }
            for &(nxt, e_idx) in &adj[cur] {
                if e_idx == bi || bonds[e_idx].order == 0 {
                    continue;
                }
                if dist[nxt] == usize::MAX {
                    dist[nxt] = dist[cur] + 1;
                    parent[nxt] = cur;
                    q.push_back(nxt);
                }
            }
        }
        if dist[v] != usize::MAX {
            let mut cycle = Vec::with_capacity(dist[v] + 1);
            let mut cur = v;
            while cur != usize::MAX {
                cycle.push(cur);
                if cur == u {
                    break;
                }
                cur = parent[cur];
            }
            if cycle.len() >= 3 {
                let set: HashSet<usize> = cycle.iter().copied().collect();
                if !seen_sets.iter().any(|s| s == &set) {
                    seen_sets.push(set);
                    rings.push(cycle);
                }
            }
        }
    }
    rings.sort_by_key(|r| r.len());
    rings
}

fn smallest_bond_cycle_len(
    n: usize,
    bonds: &[HeavyBondInfo],
    adj: &[Vec<(usize, usize)>],
    bi: usize,
) -> Option<usize> {
    let bond = &bonds[bi];
    if bond.order == 0 || bond.a >= n || bond.b >= n || bond.a == bond.b {
        return None;
    }
    let u = bond.a;
    let v = bond.b;
    let mut dist = vec![usize::MAX; n];
    let mut q = VecDeque::new();
    dist[u] = 0;
    q.push_back(u);
    while let Some(cur) = q.pop_front() {
        if cur == v {
            return Some(dist[v] + 1);
        }
        if dist[cur] >= 24 {
            continue;
        }
        for &(nxt, e_idx) in &adj[cur] {
            if e_idx == bi || bonds[e_idx].order == 0 {
                continue;
            }
            if dist[nxt] == usize::MAX {
                dist[nxt] = dist[cur] + 1;
                q.push_back(nxt);
            }
        }
    }
    None
}

fn element_feature_idx(el: &str) -> usize {
    match el {
        "C" => 0,
        "N" => 1,
        "O" => 2,
        "F" => 3,
        "P" => 4,
        "S" => 5,
        "Cl" => 6,
        "Br" => 7,
        "I" => 8,
        "Si" => 9,
        "B" => 10,
        _ => 11,
    }
}

/// Extract deterministic GINE graph and solvent features from an [`AnalytMol`] (fallible DoS-checked).
///
/// Only non-protium (heavy) atoms are kept as graph nodes; [`NmrGraphFeatures::from_mol`] and
/// [`NmrGraphFeatures::to_heavy`] maintain an exact bidirectional mapping back to `mol.atoms`.
pub fn try_extract_nmr_graph_features(
    mol: &AnalytMol,
    solvent: Option<&str>,
) -> Result<NmrGraphFeatures, NmrGnnError> {
    if mol.atoms.len() > MAX_ATOMS {
        return Err(NmrGnnError::TooManyAtoms {
            count: mol.atoms.len(),
            max: MAX_ATOMS,
        });
    }
    if mol.bonds.len() > MAX_BONDS {
        return Err(NmrGnnError::TooManyBonds {
            count: mol.bonds.len(),
            max: MAX_BONDS,
        });
    }

    let n_orig = mol.atoms.len();
    let mut to_heavy = vec![None; n_orig];
    let mut from_mol = Vec::new();
    let mut atoms = Vec::new();

    for (orig_idx, a) in mol.atoms.iter().enumerate() {
        let is_protium = a.element == "H" && a.isotope.unwrap_or(1) == 1;
        if !is_protium {
            let h_idx = atoms.len();
            to_heavy[orig_idx] = Some(h_idx);
            from_mol.push(orig_idx);
            atoms.push(HeavyAtomInfo {
                el: a.element.clone(),
                charge: a.formal_charge,
                total_h: mol.total_h_count(orig_idx),
                orig_idx,
            });
        }
    }

    let n = atoms.len();
    let mut bonds = Vec::new();
    for (orig_bond_idx, b) in mol.bonds.iter().enumerate() {
        if b.a < n_orig && b.b < n_orig {
            if let (Some(ha), Some(hb)) = (to_heavy[b.a], to_heavy[b.b]) {
                if ha != hb {
                    bonds.push(HeavyBondInfo {
                        a: ha,
                        b: hb,
                        order: b.order,
                        aromatic: b.aromatic,
                        stereo: b.stereo,
                        orig_bond_idx,
                    });
                }
            }
        }
    }

    let eta = detect_hapto(&atoms, &bonds);
    if eta.iter().any(|m| m.is_some()) {
        for i in 0..n {
            let Some(metal_idx) = eta[i] else {
                continue;
            };
            atoms[i].charge = 0;
            if atoms[i].el != "C" {
                continue;
            }
            let mut used: u8 = 1;
            for b in &bonds {
                let other = if b.a == i {
                    Some(b.b)
                } else if b.b == i {
                    Some(b.a)
                } else {
                    None
                };
                if let Some(o) = other {
                    if !is_metal_like(&atoms[o].el) {
                        used = used.saturating_add(if eta[o] == Some(metal_idx) {
                            1
                        } else {
                            b.order
                        });
                    }
                }
            }
            atoms[i].total_h = 4u8.saturating_sub(used);
        }
    }

    let mut adj = vec![Vec::new(); n];
    for (bi, b) in bonds.iter().enumerate() {
        adj[b.a].push((b.b, bi));
        adj[b.b].push((b.a, bi));
    }

    let mol_arom = mol.aromatic_atoms();
    let aromatic: Vec<bool> = (0..n)
        .map(|i| mol_arom.get(atoms[i].orig_idx).copied().unwrap_or(false) && eta[i].is_none())
        .collect();

    let rings = heavy_sssr_rings(n, &bonds, &adj);
    let mut atom_ring_sizes: Vec<Vec<usize>> = vec![Vec::new(); n];
    for r in &rings {
        let len = r.len();
        for &v in r {
            atom_ring_sizes[v].push(len);
        }
    }

    let mut bond_min_ring: Vec<Option<usize>> = Vec::with_capacity(bonds.len());
    for bi in 0..bonds.len() {
        bond_min_ring.push(smallest_bond_cycle_len(n, &bonds, &adj, bi));
    }

    // Pi-system and conjugation perception across heavy bonds.
    let mut has_double_or_triple = vec![false; n];
    let mut has_triple = vec![false; n];
    let mut num_double = vec![0usize; n];
    let mut pi_count = vec![0usize; n];
    for b in &bonds {
        if b.order >= 2 || b.aromatic || (aromatic[b.a] && aromatic[b.b]) {
            pi_count[b.a] += 1;
            pi_count[b.b] += 1;
        }
        if b.order >= 2 {
            has_double_or_triple[b.a] = true;
            has_double_or_triple[b.b] = true;
        }
        if b.order == 3 {
            has_triple[b.a] = true;
            has_triple[b.b] = true;
        }
        if b.order == 2 && !b.aromatic {
            num_double[b.a] += 1;
            num_double[b.b] += 1;
        }
    }

    let pi_capable: Vec<bool> = (0..n)
        .map(|i| aromatic[i] || has_double_or_triple[i])
        .collect();
    let lone_pair_hetero: Vec<bool> = (0..n)
        .map(|i| {
            matches!(atoms[i].el.as_str(), "N" | "O" | "S")
                && atoms[i].charge <= 0
                && !has_double_or_triple[i]
        })
        .collect();

    let mut bond_conjugated = vec![false; bonds.len()];
    let mut atom_conjugated = vec![false; n];
    for (bi, b) in bonds.iter().enumerate() {
        let is_arom_bond =
            b.aromatic || (aromatic[b.a] && aromatic[b.b] && bond_min_ring[bi].is_some());
        let is_conj = if b.order == 0 {
            false
        } else if is_arom_bond {
            true
        } else if b.order == 1 {
            (pi_capable[b.a] && (pi_capable[b.b] || lone_pair_hetero[b.b]))
                || (pi_capable[b.b] && (pi_capable[b.a] || lone_pair_hetero[b.a]))
        } else {
            // Multiple bond (`order >= 2`): conjugated if either endpoint participates in another
            // pi bond or connects to a pi-capable / lone-pair conjugating neighbor.
            let end_has_other_conj = |u: usize, other: usize| -> bool {
                if pi_count[u] >= 2 {
                    return true;
                }
                adj[u]
                    .iter()
                    .any(|&(nb, _)| nb != other && (pi_capable[nb] || lone_pair_hetero[nb]))
            };
            end_has_other_conj(b.a, b.b) || end_has_other_conj(b.b, b.a)
        };
        bond_conjugated[bi] = is_conj;
        if is_conj {
            atom_conjugated[b.a] = true;
            atom_conjugated[b.b] = true;
        }
    }

    // Motifs precomputation.
    let mut is_carbonyl_c = vec![false; n];
    let mut is_acid_ester_amide_c = vec![false; n];
    for i in 0..n {
        if atoms[i].el == "C" && !aromatic[i] {
            let has_c_eq_o = adj[i].iter().any(|&(nb, bi)| {
                !bonds[bi].aromatic && bonds[bi].order == 2 && atoms[nb].el == "O"
            });
            if has_c_eq_o {
                is_carbonyl_c[i] = true;
                let has_hetero_single = adj[i].iter().any(|&(nb, bi)| {
                    bonds[bi].order == 1 && matches!(atoms[nb].el.as_str(), "O" | "N" | "S")
                });
                if has_hetero_single {
                    is_acid_ester_amide_c[i] = true;
                }
            }
        }
    }

    // Build [N, NODE_FEAT_DIM] node feature matrix.
    let mut x_node = vec![0.0f32; n * NODE_FEAT_DIM];
    for i in 0..n {
        let row = &mut x_node[i * NODE_FEAT_DIM..(i + 1) * NODE_FEAT_DIM];
        let el = atoms[i].el.as_str();
        let h = atoms[i].total_h;
        let heavy_deg = adj[i].len();
        let q = atoms[i].charge;

        // [0..12] element one-hot
        row[element_feature_idx(el)] = 1.0;

        // [12..17] total H count (0, 1, 2, 3, >=4)
        row[12 + (h as usize).min(4)] = 1.0;

        // [17..22] heavy degree (0, 1, 2, 3, >=4)
        row[17 + heavy_deg.min(4)] = 1.0;

        // [22..25] formal charge (<0, 0, >0)
        if q < 0 {
            row[22] = 1.0;
        } else if q == 0 {
            row[23] = 1.0;
        } else {
            row[24] = 1.0;
        }

        // [25..29] hybridization (sp, sp2, sp3, other)
        let total_neighbors = heavy_deg + h as usize;
        let hyb_idx = if is_metal_like(el) || el == "*" || total_neighbors > 4 {
            28
        } else if (has_triple[i] || num_double[i] >= 2) && total_neighbors <= 2 {
            25
        } else if aromatic[i]
            || (num_double[i] == 1 && total_neighbors <= 3)
            || (el == "B" && q == 0 && total_neighbors == 3)
            || (el == "C" && q == 1 && total_neighbors == 3)
        {
            26
        } else if matches!(
            el,
            "C" | "N" | "O" | "S" | "P" | "Si" | "B" | "F" | "Cl" | "Br" | "I" | "Se" | "As"
        ) {
            27
        } else {
            28
        };
        row[hyb_idx] = 1.0;

        // [29] aromatic
        if aromatic[i] {
            row[29] = 1.0;
        }

        // [30..36] ring membership (any, 3, 4, 5, 6, 7+)
        if !atom_ring_sizes[i].is_empty() {
            row[30] = 1.0;
            for &rlen in &atom_ring_sizes[i] {
                match rlen {
                    3 => row[31] = 1.0,
                    4 => row[32] = 1.0,
                    5 => row[33] = 1.0,
                    6 => row[34] = 1.0,
                    l if l >= 7 => row[35] = 1.0,
                    _ => {}
                }
            }
        }

        // [36] ring_fusion (>=2 rings of size<=7)
        let small_ring_count = atom_ring_sizes[i].iter().filter(|&&l| l <= 7).count();
        if small_ring_count >= 2 {
            row[36] = 1.0;
        }

        // [37] conjugated
        if atom_conjugated[i] {
            row[37] = 1.0;
        }

        // [38..44] motifs (carbonyl_c, acid_ester_amide_c, adj_carbonyl, adj_aromatic, adj_o_n_f, hapto_or_metal)
        if is_carbonyl_c[i] {
            row[38] = 1.0;
        }
        if is_acid_ester_amide_c[i] {
            row[39] = 1.0;
        }
        if adj[i].iter().any(|&(nb, _)| is_carbonyl_c[nb]) {
            row[40] = 1.0;
        }
        if adj[i].iter().any(|&(nb, _)| aromatic[nb]) {
            row[41] = 1.0;
        }
        if adj[i]
            .iter()
            .any(|&(nb, _)| matches!(atoms[nb].el.as_str(), "O" | "N" | "F"))
        {
            row[42] = 1.0;
        }
        if is_metal_like(el) || eta[i].is_some() {
            row[43] = 1.0;
        }
    }

    // E/Z bond perception for edge stereo features.
    let stereo = mol.perceive_cip_stereo();
    let num_edges = bonds.len() * 2;
    let mut edge_index = Vec::with_capacity(num_edges);
    let mut edge_attr = vec![0.0f32; num_edges * EDGE_FEAT_DIM];

    for (bi, b) in bonds.iter().enumerate() {
        let mut feat = [0.0f32; EDGE_FEAT_DIM];

        // [0..4] bond order (1, 2, 3, arom)
        if b.aromatic || (aromatic[b.a] && aromatic[b.b] && bond_min_ring[bi].is_some()) {
            feat[3] = 1.0;
        } else {
            match b.order {
                1 => feat[0] = 1.0,
                2 => feat[1] = 1.0,
                3 => feat[2] = 1.0,
                _ => {}
            }
        }

        // [4] in_ring, [5..10] smallest bond ring size (3, 4, 5, 6, 7+)
        if let Some(rlen) = bond_min_ring[bi] {
            feat[4] = 1.0;
            match rlen {
                3 => feat[5] = 1.0,
                4 => feat[6] = 1.0,
                5 => feat[7] = 1.0,
                6 => feat[8] = 1.0,
                l if l >= 7 => feat[9] = 1.0,
                _ => {}
            }
        }

        // [10] conjugated_bond
        if bond_conjugated[bi] {
            feat[10] = 1.0;
        }

        // [11..14] stereo (none, E/trans, Z/cis)
        let ez = match b.stereo {
            BondStereoTag::Trans => Some('E'),
            BondStereoTag::Cis => Some('Z'),
            BondStereoTag::Either => None,
            _ => stereo.bond_ez.get(&b.orig_bond_idx).copied(),
        };
        match ez {
            Some('E') => feat[12] = 1.0,
            Some('Z') => feat[13] = 1.0,
            _ => feat[11] = 1.0,
        }

        for &(src, dst) in &[(b.a, b.b), (b.b, b.a)] {
            let e_idx = edge_index.len();
            edge_index.push([src, dst]);
            edge_attr[e_idx * EDGE_FEAT_DIM..(e_idx + 1) * EDGE_FEAT_DIM].copy_from_slice(&feat);
        }
    }

    let solvent_idx = solvent_to_index(solvent);
    let mut solvent_onehot = [0.0f32; SOLVENT_DIM];
    solvent_onehot[solvent_idx] = 1.0;

    let heavy_elements = atoms.iter().map(|a| a.el.clone()).collect();
    let heavy_total_h = atoms.iter().map(|a| a.total_h).collect();

    Ok(NmrGraphFeatures {
        num_atoms: n,
        num_edges,
        x_node,
        edge_index,
        edge_attr,
        solvent_idx,
        solvent_onehot,
        from_mol,
        to_heavy,
        heavy_elements,
        heavy_total_h,
    })
}

/// Deterministic heavy-atom graph and solvent feature extractor for `mol`.
///
/// Panics only if `mol` exceeds [`MAX_ATOMS`] or [`MAX_BONDS`]; prefer
/// [`try_extract_nmr_graph_features`] on untrusted inputs.
pub fn extract_nmr_graph_features(mol: &AnalytMol, solvent: Option<&str>) -> NmrGraphFeatures {
    try_extract_nmr_graph_features(mol, solvent)
        .expect("AnalytMol exceeds MAX_ATOMS/MAX_BONDS safety limit")
}

// ============================================================================
// Quantized Linear Layers, LayerNorm, GINE Layers & Ensembles
// ============================================================================

/// Per-row symmetric `int8` quantized linear layer (`y = (W_q * scale) x + bias`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantLinear {
    pub out_dim: usize,
    pub in_dim: usize,
    pub weights_i8: Vec<i8>,
    pub scales: Vec<f32>,
    pub bias: Vec<f32>,
}

impl QuantLinear {
    /// Quantize an `f32` row-major weight matrix `[out_dim * in_dim]` and `bias [out_dim]`.
    pub fn quantize_from_f32(
        out_dim: usize,
        in_dim: usize,
        weights: &[f32],
        bias: &[f32],
    ) -> Result<Self, NmrGnnError> {
        if weights.len() != out_dim * in_dim {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "QuantLinear weight length {} != {} * {}",
                weights.len(),
                out_dim,
                in_dim
            )));
        }
        if bias.len() != out_dim {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "QuantLinear bias length {} != {}",
                bias.len(),
                out_dim
            )));
        }
        let mut weights_i8 = vec![0i8; out_dim * in_dim];
        let mut scales = vec![1.0f32; out_dim];

        for r in 0..out_dim {
            let row = &weights[r * in_dim..(r + 1) * in_dim];
            let max_abs = row.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            scales[r] = scale;
            let dst = &mut weights_i8[r * in_dim..(r + 1) * in_dim];
            for c in 0..in_dim {
                let q = (row[c] / scale).round().clamp(-127.0, 127.0) as i8;
                dst[c] = q;
            }
        }

        Ok(Self {
            out_dim,
            in_dim,
            weights_i8,
            scales,
            bias: bias.to_vec(),
        })
    }

    /// Construct a zero-weight layer (useful for tests).
    pub fn zeros(out_dim: usize, in_dim: usize) -> Self {
        Self {
            out_dim,
            in_dim,
            weights_i8: vec![0i8; out_dim * in_dim],
            scales: vec![1.0f32; out_dim],
            bias: vec![0.0f32; out_dim],
        }
    }

    /// Dequantize weights back to `f32` `[out_dim * in_dim]`.
    pub fn dequantize_weights(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.out_dim * self.in_dim];
        for r in 0..self.out_dim {
            let s = self.scales[r];
            let src = &self.weights_i8[r * self.in_dim..(r + 1) * self.in_dim];
            let dst = &mut out[r * self.in_dim..(r + 1) * self.in_dim];
            for c in 0..self.in_dim {
                dst[c] = (src[c] as f32) * s;
            }
        }
        out
    }

    /// Compute `out = W x + bias` where `input.len() == self.in_dim` and `out.len() == self.out_dim`.
    pub fn forward_into(&self, input: &[f32], out: &mut [f32]) {
        debug_assert_eq!(input.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim);
        for r in 0..self.out_dim {
            let row = &self.weights_i8[r * self.in_dim..(r + 1) * self.in_dim];
            let mut acc = 0.0f32;
            for c in 0..self.in_dim {
                acc += (row[c] as f32) * input[c];
            }
            out[r] = acc * self.scales[r] + self.bias[r];
        }
    }
}

/// Affine LayerNorm parameters (`eps = 1e-5` population variance matching `torch.nn.LayerNorm`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerNormParams {
    pub dim: usize,
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
}

impl LayerNormParams {
    pub fn identity(dim: usize) -> Self {
        Self {
            dim,
            gamma: vec![1.0f32; dim],
            beta: vec![0.0f32; dim],
        }
    }

    pub fn forward_inplace(&self, x: &mut [f32]) {
        debug_assert_eq!(x.len(), self.dim);
        let n = self.dim as f32;
        let mean = x.iter().copied().sum::<f32>() / n;
        let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let inv_std = 1.0f32 / (var + LAYER_NORM_EPS).sqrt();
        for i in 0..self.dim {
            x[i] = (x[i] - mean) * inv_std * self.gamma[i] + self.beta[i];
        }
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0f32 + (-x).exp())
}

#[inline]
fn softplus_sigma(raw: f32) -> f32 {
    let sp = if raw > 20.0 {
        raw
    } else if raw < -20.0 {
        raw.exp()
    } else {
        (1.0f32 + raw.exp()).ln()
    };
    sp + SIGMA_FLOOR
}

/// Single residual GINE message-passing layer (Hu et al. *ICLR* **2020**).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GineLayer {
    pub eps: f32,
    pub edge_enc: QuantLinear,
    pub mlp1: QuantLinear,
    pub norm1: LayerNormParams,
    pub mlp2: QuantLinear,
    pub norm2: LayerNormParams,
}

impl GineLayer {
    pub fn zeros(hidden_dim: usize) -> Self {
        Self {
            eps: 0.0,
            edge_enc: QuantLinear::zeros(hidden_dim, EDGE_FEAT_DIM),
            mlp1: QuantLinear::zeros(hidden_dim, hidden_dim),
            norm1: LayerNormParams::identity(hidden_dim),
            mlp2: QuantLinear::zeros(hidden_dim, hidden_dim),
            norm2: LayerNormParams::identity(hidden_dim),
        }
    }
}

/// Single GINE member network with Jumping-Knowledge `[h_L || h_2 || solvent_onehot]` dual readout.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GineMember {
    pub hidden_dim: usize,
    pub node_enc: QuantLinear,
    pub node_norm: LayerNormParams,
    pub layers: Vec<GineLayer>,
    pub head_fc1: QuantLinear,
    pub head_norm: LayerNormParams,
    pub head_fc2: QuantLinear,
}

impl GineMember {
    pub fn zeros(hidden_dim: usize, num_layers: usize) -> Result<Self, NmrGnnError> {
        if hidden_dim == 0 || hidden_dim > MAX_HIDDEN_DIM {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "hidden_dim {hidden_dim} out of 1..={MAX_HIDDEN_DIM}"
            )));
        }
        if num_layers == 0 || num_layers > MAX_LAYERS {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "num_layers {num_layers} out of 1..={MAX_LAYERS}"
            )));
        }
        let jk_dim = 2 * hidden_dim + SOLVENT_DIM;
        Ok(Self {
            hidden_dim,
            node_enc: QuantLinear::zeros(hidden_dim, NODE_FEAT_DIM),
            node_norm: LayerNormParams::identity(hidden_dim),
            layers: (0..num_layers)
                .map(|_| GineLayer::zeros(hidden_dim))
                .collect(),
            head_fc1: QuantLinear::zeros(hidden_dim, jk_dim),
            head_norm: LayerNormParams::identity(hidden_dim),
            head_fc2: QuantLinear::zeros(2, hidden_dim),
        })
    }

    /// Run a forward pass on `features`, returning `(mu_ppm, sigma_ppm)` for every heavy atom.
    pub fn forward(&self, features: &NmrGraphFeatures) -> Result<Vec<(f64, f64)>, NmrGnnError> {
        let n = features.num_atoms;
        let d = self.hidden_dim;
        if n == 0 {
            return Ok(Vec::new());
        }
        if features.x_node.len() != n * NODE_FEAT_DIM {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "x_node len {} != {} * {NODE_FEAT_DIM}",
                features.x_node.len(),
                n
            )));
        }
        if features.edge_attr.len() != features.num_edges * EDGE_FEAT_DIM {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "edge_attr len {} != {} * {EDGE_FEAT_DIM}",
                features.edge_attr.len(),
                features.num_edges
            )));
        }

        let mut h = vec![0.0f32; n * d];
        for i in 0..n {
            let x_row = &features.x_node[i * NODE_FEAT_DIM..(i + 1) * NODE_FEAT_DIM];
            let h_row = &mut h[i * d..(i + 1) * d];
            self.node_enc.forward_into(x_row, h_row);
            self.node_norm.forward_inplace(h_row);
            for v in h_row.iter_mut() {
                *v = silu(*v);
            }
        }

        let mut h_2 = vec![0.0f32; n * d];
        let mut agg = vec![0.0f32; n * d];
        let mut edge_buf = vec![0.0f32; d];
        let mut combined = vec![0.0f32; d];
        let mut z1 = vec![0.0f32; d];
        let mut z2 = vec![0.0f32; d];
        let mut h_next = vec![0.0f32; n * d];

        let jk_tap_idx = if self.layers.len() >= 2 { 1 } else { 0 };

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            agg.fill(0.0);
            for e_idx in 0..features.num_edges {
                let [src, dst] = features.edge_index[e_idx];
                if src >= n || dst >= n {
                    return Err(NmrGnnError::DimensionMismatch(format!(
                        "Edge index [{src}, {dst}] out of bounds for {n} atoms"
                    )));
                }
                let e_row = &features.edge_attr[e_idx * EDGE_FEAT_DIM..(e_idx + 1) * EDGE_FEAT_DIM];
                layer.edge_enc.forward_into(e_row, &mut edge_buf);
                let h_src = &h[src * d..(src + 1) * d];
                let agg_dst = &mut agg[dst * d..(dst + 1) * d];
                for c in 0..d {
                    let msg = (h_src[c] + edge_buf[c]).max(0.0f32);
                    agg_dst[c] += msg;
                }
            }

            let self_w = 1.0f32 + layer.eps;
            for i in 0..n {
                let h_row = &h[i * d..(i + 1) * d];
                let agg_row = &agg[i * d..(i + 1) * d];
                for c in 0..d {
                    combined[c] = self_w * h_row[c] + agg_row[c];
                }
                layer.mlp1.forward_into(&combined, &mut z1);
                layer.norm1.forward_inplace(&mut z1);
                for v in z1.iter_mut() {
                    *v = silu(*v);
                }
                layer.mlp2.forward_into(&z1, &mut z2);
                layer.norm2.forward_inplace(&mut z2);

                let out_row = &mut h_next[i * d..(i + 1) * d];
                for c in 0..d {
                    out_row[c] = h_row[c] + z2[c];
                }
            }
            h.copy_from_slice(&h_next);
            if layer_idx == jk_tap_idx {
                h_2.copy_from_slice(&h);
            }
        }

        let mut jk_in = vec![0.0f32; 2 * d + SOLVENT_DIM];
        let mut head_h = vec![0.0f32; d];
        let mut head_out = [0.0f32; 2];
        let mut preds = Vec::with_capacity(n);

        for i in 0..n {
            jk_in[..d].copy_from_slice(&h[i * d..(i + 1) * d]);
            jk_in[d..2 * d].copy_from_slice(&h_2[i * d..(i + 1) * d]);
            jk_in[2 * d..2 * d + SOLVENT_DIM].copy_from_slice(&features.solvent_onehot);

            self.head_fc1.forward_into(&jk_in, &mut head_h);
            self.head_norm.forward_inplace(&mut head_h);
            for v in head_h.iter_mut() {
                *v = silu(*v);
            }
            self.head_fc2.forward_into(&head_h, &mut head_out);

            let mu = head_out[0] as f64;
            let sigma = softplus_sigma(head_out[1]) as f64;
            preds.push((mu, sigma));
        }

        Ok(preds)
    }
}

/// Deep Ensemble of GINE members for a single NMR nucleus (`13C` or `1H`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GineEnsemble {
    pub hidden_dim: usize,
    pub num_layers: usize,
    pub sigma_scale: f32,
    pub members: Vec<GineMember>,
}

impl GineEnsemble {
    pub fn empty(hidden_dim: usize, num_layers: usize) -> Self {
        Self {
            hidden_dim,
            num_layers,
            sigma_scale: 1.0,
            members: Vec::new(),
        }
    }
}

/// Metadata stored inside the `FERRIC_NMRGNN_V1` payload (covered by SHA-256).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GnnBundleMetadata {
    pub format: String,
    pub provenance: String,
    pub created_utc: String,
    pub train_records: u64,
    pub val_mae_c13: Option<f32>,
    pub val_mae_h1: Option<f32>,
    pub solvent_names: Vec<String>,
}

impl Default for GnnBundleMetadata {
    fn default() -> Self {
        Self {
            format: "FERRIC_NMRGNN_V1".to_string(),
            provenance: "Clean-room GINE (Jonas & Kuhn 2019; Hu et al. ICLR 2020)".to_string(),
            created_utc: String::new(),
            train_records: 0,
            val_mae_c13: None,
            val_mae_h1: None,
            solvent_names: SOLVENT_NAMES.iter().map(|s| (*s).to_string()).collect(),
        }
    }
}

/// Per-heavy-atom chemical shift prediction with decomposed aleatoric & epistemic uncertainty.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AtomShiftPrediction {
    pub heavy_idx: usize,
    pub mol_atom_idx: usize,
    pub element: String,
    pub total_h: u8,
    pub mu_ppm: f64,
    pub sd_ppm: f64,
    pub aleatoric_sd_ppm: f64,
    pub epistemic_sd_ppm: f64,
    pub member_mus: Vec<f64>,
    pub member_sigmas: Vec<f64>,
}

/// Combined quantized `13C` + `1H` GINE ensemble bundle (`FERRIC_NMRGNN_V1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NmrGnnBundle {
    pub version: u32,
    pub weights_trained: bool,
    pub metadata: GnnBundleMetadata,
    pub c13: GineEnsemble,
    pub h1: GineEnsemble,
}

impl NmrGnnBundle {
    /// Construct an untrained bundle (fail-closed during normal inference).
    pub fn new_untrained(c13: GineEnsemble, h1: GineEnsemble, metadata: GnnBundleMetadata) -> Self {
        Self {
            version: FERRIC_NMRGNN_VERSION,
            weights_trained: false,
            metadata,
            c13,
            h1,
        }
    }

    /// Construct a trained bundle ready for `FERRIC_NMRGNN_V1` serialization and inference.
    pub fn new_trained(c13: GineEnsemble, h1: GineEnsemble, metadata: GnnBundleMetadata) -> Self {
        Self {
            version: FERRIC_NMRGNN_VERSION,
            weights_trained: true,
            metadata,
            c13,
            h1,
        }
    }

    /// Predict ¹³C chemical shifts for all carbon heavy atoms in `mol`.
    /// Fails closed with [`NmrGnnError::UntrainedWeights`] if `!self.weights_trained`.
    pub fn predict_c13(
        &self,
        mol: &AnalytMol,
        solvent: Option<&str>,
    ) -> Result<Vec<AtomShiftPrediction>, NmrGnnError> {
        self.predict_c13_with_options(mol, solvent, false)
    }

    /// Predict ¹H chemical shifts for all proton-bearing heavy atoms (`total_h > 0`) in `mol`.
    /// Fails closed with [`NmrGnnError::UntrainedWeights`] if `!self.weights_trained`.
    pub fn predict_h1(
        &self,
        mol: &AnalytMol,
        solvent: Option<&str>,
    ) -> Result<Vec<AtomShiftPrediction>, NmrGnnError> {
        self.predict_h1_with_options(mol, solvent, false)
    }

    /// Predict ¹³C chemical shifts with explicit opt-in for untrained weights (tests only).
    pub fn predict_c13_with_options(
        &self,
        mol: &AnalytMol,
        solvent: Option<&str>,
        allow_untrained: bool,
    ) -> Result<Vec<AtomShiftPrediction>, NmrGnnError> {
        let features = try_extract_nmr_graph_features(mol, solvent)?;
        let all = self.forward_all_heavy_atoms(&features, true, allow_untrained)?;
        Ok(all.into_iter().filter(|p| p.element == "C").collect())
    }

    /// Predict ¹H chemical shifts with explicit opt-in for untrained weights (tests only).
    pub fn predict_h1_with_options(
        &self,
        mol: &AnalytMol,
        solvent: Option<&str>,
        allow_untrained: bool,
    ) -> Result<Vec<AtomShiftPrediction>, NmrGnnError> {
        let features = try_extract_nmr_graph_features(mol, solvent)?;
        let all = self.forward_all_heavy_atoms(&features, false, allow_untrained)?;
        Ok(all.into_iter().filter(|p| p.total_h > 0).collect())
    }

    /// Run ensemble inference for every heavy atom `0..features.num_atoms`.
    pub fn forward_all_heavy_atoms(
        &self,
        features: &NmrGraphFeatures,
        is_c13: bool,
        allow_untrained: bool,
    ) -> Result<Vec<AtomShiftPrediction>, NmrGnnError> {
        if !self.weights_trained && !allow_untrained {
            return Err(NmrGnnError::UntrainedWeights);
        }
        let (ens, nuc_name) = if is_c13 {
            (&self.c13, "13C")
        } else {
            (&self.h1, "1H")
        };
        if ens.members.is_empty() {
            return Err(NmrGnnError::EmptyEnsemble(nuc_name));
        }

        let k_members = ens.members.len();
        let mut member_outputs = Vec::with_capacity(k_members);
        for member in &ens.members {
            member_outputs.push(member.forward(features)?);
        }

        let n = features.num_atoms;
        let sigma_scale = if ens.sigma_scale.is_finite() && ens.sigma_scale > 0.0 {
            ens.sigma_scale as f64
        } else {
            1.0
        };
        let mut out = Vec::with_capacity(n);

        for i in 0..n {
            let mut mus = Vec::with_capacity(k_members);
            let mut sigmas = Vec::with_capacity(k_members);
            for m in &member_outputs {
                let (mu, sig) = m[i];
                mus.push(mu);
                sigmas.push(sig * sigma_scale);
            }
            let kf = k_members as f64;
            let mu_ens = mus.iter().sum::<f64>() / kf;
            let aleatoric_var = sigmas.iter().map(|&s| s * s).sum::<f64>() / kf;
            let epistemic_var = mus
                .iter()
                .map(|&m| {
                    let d = m - mu_ens;
                    d * d
                })
                .sum::<f64>()
                / kf;
            let sd_ens = (aleatoric_var + epistemic_var).sqrt();

            out.push(AtomShiftPrediction {
                heavy_idx: i,
                mol_atom_idx: features.from_mol[i],
                element: features.heavy_elements[i].clone(),
                total_h: features.heavy_total_h[i],
                mu_ppm: mu_ens,
                sd_ppm: sd_ens,
                aleatoric_sd_ppm: aleatoric_var.sqrt(),
                epistemic_sd_ppm: epistemic_var.sqrt(),
                member_mus: mus,
                member_sigmas: sigmas,
            });
        }

        Ok(out)
    }

    /// Serialize bundle to the compact `FERRIC_NMRGNN_V1` binary format with SHA-256 digest.
    pub fn to_bytes(&self) -> Result<Vec<u8>, NmrGnnError> {
        let mut payload = Vec::new();
        let meta_json = serde_json::to_vec(&self.metadata)
            .map_err(|e| NmrGnnError::InvalidFormat(format!("metadata JSON encode error: {e}")))?;
        if meta_json.len() > MAX_METADATA_BYTES {
            return Err(NmrGnnError::InvalidFormat(format!(
                "metadata JSON length {} exceeds {MAX_METADATA_BYTES}",
                meta_json.len()
            )));
        }
        payload.extend_from_slice(&(meta_json.len() as u32).to_le_bytes());
        payload.extend_from_slice(&meta_json);

        write_ensemble(&self.c13, &mut payload)?;
        write_ensemble(&self.h1, &mut payload)?;

        let total_len = HEADER_BYTES + payload.len();
        if total_len > MAX_BUNDLE_BYTES {
            return Err(NmrGnnError::BundleTooLarge {
                bytes: total_len,
                max: MAX_BUNDLE_BYTES,
            });
        }

        let digest_hex = sha256_hex(&payload);
        let digest_bytes = decode_hex32(&digest_hex)?;

        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(FERRIC_NMRGNN_MAGIC);
        out.extend_from_slice(&FERRIC_NMRGNN_VERSION.to_le_bytes());
        let flags = if self.weights_trained {
            FLAG_WEIGHTS_TRAINED
        } else {
            0u32
        };
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&digest_bytes);
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Parse and SHA-256 verify a `FERRIC_NMRGNN_V1` binary buffer.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, NmrGnnError> {
        if bytes.len() > MAX_BUNDLE_BYTES {
            return Err(NmrGnnError::BundleTooLarge {
                bytes: bytes.len(),
                max: MAX_BUNDLE_BYTES,
            });
        }
        if bytes.len() < HEADER_BYTES {
            return Err(NmrGnnError::InvalidFormat(
                "truncated FERRIC_NMRGNN_V1 header".to_string(),
            ));
        }
        if &bytes[0..8] != FERRIC_NMRGNN_MAGIC {
            return Err(NmrGnnError::InvalidFormat(
                "invalid FERRIC_NMRGNN_V1 magic bytes".to_string(),
            ));
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if version != FERRIC_NMRGNN_VERSION {
            return Err(NmrGnnError::InvalidFormat(format!(
                "unsupported version {version}"
            )));
        }
        let flags = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
        let weights_trained = (flags & FLAG_WEIGHTS_TRAINED) != 0;
        let payload_len = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        if HEADER_BYTES.saturating_add(payload_len) != bytes.len() {
            return Err(NmrGnnError::InvalidFormat(format!(
                "payload length mismatch: header declares {payload_len} bytes, buffer has {}",
                bytes.len() - HEADER_BYTES
            )));
        }

        let expected_hex = encode_hex(&bytes[20..52]);
        let payload = &bytes[HEADER_BYTES..];
        let actual_hex = sha256_hex(payload);
        if actual_hex != expected_hex {
            return Err(NmrGnnError::ChecksumMismatch {
                expected: expected_hex,
                actual: actual_hex,
            });
        }

        let mut cursor = ByteCursor::new(payload);
        let meta_len = cursor.read_u32()? as usize;
        if meta_len > MAX_METADATA_BYTES {
            return Err(NmrGnnError::InvalidFormat(format!(
                "metadata length {meta_len} exceeds {MAX_METADATA_BYTES}"
            )));
        }
        let meta_bytes = cursor.read_bytes(meta_len)?;
        let metadata: GnnBundleMetadata = serde_json::from_slice(meta_bytes)
            .map_err(|e| NmrGnnError::InvalidFormat(format!("invalid metadata JSON: {e}")))?;

        let c13 = read_ensemble(&mut cursor)?;
        let h1 = read_ensemble(&mut cursor)?;
        if cursor.remaining() != 0 {
            return Err(NmrGnnError::InvalidFormat(format!(
                "{} trailing bytes inside payload",
                cursor.remaining()
            )));
        }

        Ok(Self {
            version,
            weights_trained,
            metadata,
            c13,
            h1,
        })
    }
}

// ============================================================================
// Binary Codec Helpers
// ============================================================================

fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

fn decode_hex32(hex: &str) -> Result<[u8; 32], NmrGnnError> {
    if hex.len() != 64 {
        return Err(NmrGnnError::InvalidFormat(
            "SHA-256 hex digest must be 64 chars".to_string(),
        ));
    }
    let mut out = [0u8; 32];
    let raw = hex.as_bytes();
    for i in 0..32 {
        let hi = hex_val(raw[2 * i])?;
        let lo = hex_val(raw[2 * i + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

fn hex_val(c: u8) -> Result<u8, NmrGnnError> {
    match c {
        b'0'..=b'9' => Ok(c - b'0'),
        b'a'..=b'f' => Ok(c - b'a' + 10),
        b'A'..=b'F' => Ok(c - b'A' + 10),
        _ => Err(NmrGnnError::InvalidFormat(
            "invalid hex character in SHA-256".to_string(),
        )),
    }
}

struct ByteCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], NmrGnnError> {
        if self.remaining() < len {
            return Err(NmrGnnError::InvalidFormat(
                "unexpected EOF in payload".to_string(),
            ));
        }
        let slice = &self.buf[self.pos..self.pos + len];
        self.pos += len;
        Ok(slice)
    }

    fn read_u16(&mut self) -> Result<u16, NmrGnnError> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, NmrGnnError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32(&mut self) -> Result<f32, NmrGnnError> {
        let b = self.read_bytes(4)?;
        let val = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        if !val.is_finite() {
            return Err(NmrGnnError::InvalidFormat(
                "non-finite f32 weight/bias/scale in bundle".to_string(),
            ));
        }
        Ok(val)
    }
}

fn write_quant_linear(q: &QuantLinear, out: &mut Vec<u8>) -> Result<(), NmrGnnError> {
    if q.weights_i8.len() != q.out_dim * q.in_dim
        || q.scales.len() != q.out_dim
        || q.bias.len() != q.out_dim
    {
        return Err(NmrGnnError::DimensionMismatch(
            "QuantLinear internal buffer mismatch".to_string(),
        ));
    }
    out.extend_from_slice(&(q.out_dim as u16).to_le_bytes());
    out.extend_from_slice(&(q.in_dim as u16).to_le_bytes());
    for &w in &q.weights_i8 {
        out.push(w as u8);
    }
    for &s in &q.scales {
        out.extend_from_slice(&s.to_le_bytes());
    }
    for &b in &q.bias {
        out.extend_from_slice(&b.to_le_bytes());
    }
    Ok(())
}

fn read_quant_linear(
    cursor: &mut ByteCursor<'_>,
    expected_out: usize,
    expected_in: usize,
) -> Result<QuantLinear, NmrGnnError> {
    let out_dim = cursor.read_u16()? as usize;
    let in_dim = cursor.read_u16()? as usize;
    if out_dim != expected_out || in_dim != expected_in {
        return Err(NmrGnnError::DimensionMismatch(format!(
            "QuantLinear dims ({out_dim}x{in_dim}) != expected ({expected_out}x{expected_in})"
        )));
    }
    let w_bytes = cursor.read_bytes(out_dim * in_dim)?;
    let weights_i8: Vec<i8> = w_bytes.iter().map(|&u| u as i8).collect();
    let mut scales = Vec::with_capacity(out_dim);
    for _ in 0..out_dim {
        scales.push(cursor.read_f32()?);
    }
    let mut bias = Vec::with_capacity(out_dim);
    for _ in 0..out_dim {
        bias.push(cursor.read_f32()?);
    }
    Ok(QuantLinear {
        out_dim,
        in_dim,
        weights_i8,
        scales,
        bias,
    })
}

fn write_layer_norm(ln: &LayerNormParams, out: &mut Vec<u8>) -> Result<(), NmrGnnError> {
    if ln.gamma.len() != ln.dim || ln.beta.len() != ln.dim {
        return Err(NmrGnnError::DimensionMismatch(
            "LayerNorm internal buffer mismatch".to_string(),
        ));
    }
    out.extend_from_slice(&(ln.dim as u16).to_le_bytes());
    for &g in &ln.gamma {
        out.extend_from_slice(&g.to_le_bytes());
    }
    for &b in &ln.beta {
        out.extend_from_slice(&b.to_le_bytes());
    }
    Ok(())
}

fn read_layer_norm(
    cursor: &mut ByteCursor<'_>,
    expected_dim: usize,
) -> Result<LayerNormParams, NmrGnnError> {
    let dim = cursor.read_u16()? as usize;
    if dim != expected_dim {
        return Err(NmrGnnError::DimensionMismatch(format!(
            "LayerNorm dim {dim} != expected {expected_dim}"
        )));
    }
    let mut gamma = Vec::with_capacity(dim);
    for _ in 0..dim {
        gamma.push(cursor.read_f32()?);
    }
    let mut beta = Vec::with_capacity(dim);
    for _ in 0..dim {
        beta.push(cursor.read_f32()?);
    }
    Ok(LayerNormParams { dim, gamma, beta })
}

fn write_ensemble(ens: &GineEnsemble, out: &mut Vec<u8>) -> Result<(), NmrGnnError> {
    if ens.members.len() > MAX_ENSEMBLE_MEMBERS {
        return Err(NmrGnnError::InvalidFormat(format!(
            "ensemble member count {} > {MAX_ENSEMBLE_MEMBERS}",
            ens.members.len()
        )));
    }
    if ens.hidden_dim == 0 || ens.hidden_dim > MAX_HIDDEN_DIM {
        return Err(NmrGnnError::DimensionMismatch(format!(
            "hidden_dim {} out of bounds",
            ens.hidden_dim
        )));
    }
    if ens.num_layers == 0 || ens.num_layers > MAX_LAYERS {
        return Err(NmrGnnError::DimensionMismatch(format!(
            "num_layers {} out of bounds",
            ens.num_layers
        )));
    }
    out.extend_from_slice(&(ens.members.len() as u16).to_le_bytes());
    out.extend_from_slice(&(ens.hidden_dim as u16).to_le_bytes());
    out.extend_from_slice(&(ens.num_layers as u16).to_le_bytes());
    out.extend_from_slice(&ens.sigma_scale.to_le_bytes());

    for m in &ens.members {
        if m.hidden_dim != ens.hidden_dim || m.layers.len() != ens.num_layers {
            return Err(NmrGnnError::DimensionMismatch(
                "member dims do not match ensemble header".to_string(),
            ));
        }
        write_quant_linear(&m.node_enc, out)?;
        write_layer_norm(&m.node_norm, out)?;
        for l in &m.layers {
            out.extend_from_slice(&l.eps.to_le_bytes());
            write_quant_linear(&l.edge_enc, out)?;
            write_quant_linear(&l.mlp1, out)?;
            write_layer_norm(&l.norm1, out)?;
            write_quant_linear(&l.mlp2, out)?;
            write_layer_norm(&l.norm2, out)?;
        }
        write_quant_linear(&m.head_fc1, out)?;
        write_layer_norm(&m.head_norm, out)?;
        write_quant_linear(&m.head_fc2, out)?;
    }
    Ok(())
}

fn read_ensemble(cursor: &mut ByteCursor<'_>) -> Result<GineEnsemble, NmrGnnError> {
    let n_members = cursor.read_u16()? as usize;
    let hidden_dim = cursor.read_u16()? as usize;
    let num_layers = cursor.read_u16()? as usize;
    let sigma_scale = cursor.read_f32()?;

    if n_members > MAX_ENSEMBLE_MEMBERS {
        return Err(NmrGnnError::InvalidFormat(format!(
            "n_members {n_members} > MAX_ENSEMBLE_MEMBERS ({MAX_ENSEMBLE_MEMBERS})"
        )));
    }
    if hidden_dim == 0 || hidden_dim > MAX_HIDDEN_DIM {
        return Err(NmrGnnError::InvalidFormat(format!(
            "hidden_dim {hidden_dim} out of 1..={MAX_HIDDEN_DIM}"
        )));
    }
    if num_layers == 0 || num_layers > MAX_LAYERS {
        return Err(NmrGnnError::InvalidFormat(format!(
            "num_layers {num_layers} out of 1..={MAX_LAYERS}"
        )));
    }

    let jk_dim = 2 * hidden_dim + SOLVENT_DIM;
    let mut members = Vec::with_capacity(n_members);
    for _ in 0..n_members {
        let node_enc = read_quant_linear(cursor, hidden_dim, NODE_FEAT_DIM)?;
        let node_norm = read_layer_norm(cursor, hidden_dim)?;
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let eps = cursor.read_f32()?;
            let edge_enc = read_quant_linear(cursor, hidden_dim, EDGE_FEAT_DIM)?;
            let mlp1 = read_quant_linear(cursor, hidden_dim, hidden_dim)?;
            let norm1 = read_layer_norm(cursor, hidden_dim)?;
            let mlp2 = read_quant_linear(cursor, hidden_dim, hidden_dim)?;
            let norm2 = read_layer_norm(cursor, hidden_dim)?;
            layers.push(GineLayer {
                eps,
                edge_enc,
                mlp1,
                norm1,
                mlp2,
                norm2,
            });
        }
        let head_fc1 = read_quant_linear(cursor, hidden_dim, jk_dim)?;
        let head_norm = read_layer_norm(cursor, hidden_dim)?;
        let head_fc2 = read_quant_linear(cursor, 2, hidden_dim)?;
        members.push(GineMember {
            hidden_dim,
            node_enc,
            node_norm,
            layers,
            head_fc1,
            head_norm,
            head_fc2,
        });
    }

    Ok(GineEnsemble {
        hidden_dim,
        num_layers,
        sigma_scale,
        members,
    })
}
