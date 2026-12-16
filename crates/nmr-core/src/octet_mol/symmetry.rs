//! Molecular & Generic Weighted Graph Symmetry Perception (`T30.9` / `T30.10`).
//!
//! Computes exact chemical-shift vertex equivalence orbits and unordered vertex-pair
//! (scalar-coupling) equivalence orbits via 1-dimensional Weisfeiler-Leman (`1-WL`) color
//! refinement combined with exact individualization-refinement DFS backtracking automorphism
//! verification (`<= 128` atoms).
//!
//! # Clean-Room Provenance & Literature Citations
//! Original pure-Rust implementation derived strictly from peer-reviewed literature:
//! - Weisfeiler, B. Ju.; Leman, A. A. "Reduction of a graph to a canonical form and an algebra
//!   arising during this reduction", *Nauchno-Tekhnicheskaya Informatsiya*, Ser. 2, **1968**,
//!   No. 9, 12–16 (1-WL iterative color refinement / equitable partition stabilization).
//! - McKay, B. D.; Piperno, A. "Practical graph isomorphism, II", *J. Symbolic Comput.* **2014**,
//!   60, 94–112 (`nauty`/`Traces` individualization-refinement search tree, quotient-invariant
//!   pruning, and stabilizer-chain coset generation for exact graph automorphism groups).
//! - Pople, J. A.; Schneider, W. G.; Bernstein, H. J. *High-Resolution Nuclear Magnetic
//!   Resonance*, McGraw-Hill, New York, **1959**, Ch. 6 (chemical-shift vs magnetic equivalence
//!   in `AA'BB'`, `AA'XX'`, and `AA'AA''BB'BB''` spin topologies).

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use super::graph::{BondKind, ChemDocument, ChemError, Molecule};
use super::stereo::{
    find_kekule_variable_bonds, perceive_aromaticity, perceive_cip, CipBondDescriptor,
};

/// Tuple returned by molecule symmetry-graph builders:
/// `(graph, graph_to_mol_atom, mol_to_graph_node)`.
pub type MoleculeSymmetryGraphBuild = (WeightedSymmetryGraph, Vec<usize>, Vec<Option<usize>>);

/// Maximum number of graph vertices supported by exact automorphism orbit verification.
pub const MAX_SYMMETRY_ATOMS: usize = 128;

/// Generic undirected vertex- and edge-weighted graph for symmetry perception.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightedSymmetryGraph {
    /// Number of vertices (`0..=MAX_SYMMETRY_ATOMS`).
    pub num_nodes: usize,
    /// Discrete initial vertex invariant / color key per vertex.
    pub node_labels: Vec<u64>,
    /// Undirected weighted edges `(u, v, weight)` with `u < v` and `u != v`.
    pub edges: Vec<(usize, usize, u64)>,
}

impl WeightedSymmetryGraph {
    /// Construct and validate a generic weighted undirected graph (`<= MAX_SYMMETRY_ATOMS` nodes).
    pub fn new(node_labels: Vec<u64>, edges: Vec<(usize, usize, u64)>) -> Result<Self, ChemError> {
        let num_nodes = node_labels.len();
        if num_nodes > MAX_SYMMETRY_ATOMS {
            return Err(ChemError::new(format!(
                "symmetry graph exceeds MAX_SYMMETRY_ATOMS ({MAX_SYMMETRY_ATOMS}): got {num_nodes}"
            )));
        }
        let mut canon_edges = Vec::with_capacity(edges.len());
        for (u, v, w) in edges {
            if u >= num_nodes || v >= num_nodes {
                return Err(ChemError::new(format!(
                    "edge ({u}, {v}) out of bounds for {num_nodes} nodes"
                )));
            }
            if u == v {
                return Err(ChemError::new(format!(
                    "self-loop on node {u} is not allowed in symmetry graph"
                )));
            }
            if u < v {
                canon_edges.push((u, v, w));
            } else {
                canon_edges.push((v, u, w));
            }
        }
        canon_edges.sort_unstable();
        Ok(Self {
            num_nodes,
            node_labels,
            edges: canon_edges,
        })
    }

    /// Convenience constructor for unweighted undirected graphs with uniform node/edge labels.
    pub fn unweighted(num_nodes: usize, edges: &[(usize, usize)]) -> Result<Self, ChemError> {
        let node_labels = vec![0u64; num_nodes];
        let weighted_edges = edges.iter().map(|&(u, v)| (u, v, 1u64)).collect();
        Self::new(node_labels, weighted_edges)
    }

    /// Build a symmetry graph over heavy atoms of `mol` (or all atoms if `mol` contains only `Z == 1`),
    /// returning `(graph, graph_to_mol_atom, mol_to_graph_node)`.
    ///
    /// Aromaticity (`perceive_aromaticity`), Kekulé resonance equivalence (`find_kekule_variable_bonds`),
    /// and `(E)/(Z)` double-bond stereochemistry (`perceive_cip`) are canonicalized into node/edge labels
    /// so arbitrary Kekulé resonance drawings produce identical exact symmetries.
    pub fn from_molecule_heavy_atoms(
        mol: &Molecule,
    ) -> Result<MoleculeSymmetryGraphBuild, ChemError> {
        build_mol_symmetry_graph(mol, true)
    }

    /// Build a symmetry graph over all explicit atoms in `mol` (including explicit `Z == 1` hydrogens).
    pub fn from_molecule_all_atoms(
        mol: &Molecule,
    ) -> Result<MoleculeSymmetryGraphBuild, ChemError> {
        build_mol_symmetry_graph(mol, false)
    }
}

/// Exact automorphism orbit decomposition for vertices and unordered vertex pairs of a graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphSymmetryOrbits {
    /// Number of vertices in the analyzed graph.
    pub num_nodes: usize,
    /// Stabilized 1-WL color class per vertex (`0..num_wl_classes`).
    pub wl_classes: Vec<usize>,
    /// Exact `Aut(G)` orbit ID per vertex (`0..node_orbits.len()`).
    pub node_orbit_ids: Vec<usize>,
    /// Vertex indices grouped by exact `Aut(G)` orbit (canonically sorted).
    pub node_orbits: Vec<Vec<usize>>,
    /// Exact `Aut(G)` orbit ID per unordered pair `(u, v)` (`u < v`), indexed by `pair_index`.
    pub pair_orbit_ids: Vec<usize>,
    /// Unordered pairs `(u, v)` (`u < v`) grouped by exact `Aut(G)` pair orbit.
    pub pair_orbits: Vec<Vec<(usize, usize)>>,
    /// Verified generating permutations of `Aut(G)` found by DFS individualization-refinement.
    pub generators: Vec<Vec<usize>>,
    /// `true` if 1-WL color classes already equal the exact `Aut(G)` vertex orbits.
    pub wl_exact: bool,
}

impl GraphSymmetryOrbits {
    /// Exact `Aut(G)` orbit ID of vertex `u`.
    pub fn node_orbit(&self, u: usize) -> Option<usize> {
        self.node_orbit_ids.get(u).copied()
    }

    /// All vertices symmetry-equivalent to `u` under `Aut(G)`.
    pub fn node_peers(&self, u: usize) -> &[usize] {
        self.node_orbit(u)
            .and_then(|oid| self.node_orbits.get(oid))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Exact `Aut(G)` orbit ID of unordered vertex pair `{u, v}` (`u != v`).
    pub fn pair_orbit(&self, u: usize, v: usize) -> Option<usize> {
        if u >= self.num_nodes || v >= self.num_nodes || u == v {
            return None;
        }
        let idx = pair_index(self.num_nodes, u, v);
        self.pair_orbit_ids.get(idx).copied()
    }

    /// All unordered pairs `{a, b}` (`a < b`) equivalent to `{u, v}` under `Aut(G)`.
    pub fn pair_peers(&self, u: usize, v: usize) -> &[(usize, usize)] {
        self.pair_orbit(u, v)
            .and_then(|pid| self.pair_orbits.get(pid))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }
}

/// Molecular symmetry constraint map tying equivalent chemical shifts and scalar coupling pairs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymmetryConstraintMap {
    /// Number of atoms in the source `Molecule` (or merged `ChemDocument`).
    pub num_mol_atoms: usize,
    /// Mapping from symmetry-graph vertex `0..orbits.num_nodes` to source `Molecule` atom index.
    pub graph_to_mol_atom: Vec<usize>,
    /// Mapping from source `Molecule` atom index to symmetry-graph vertex (`None` if stripped explicit `H`).
    pub mol_to_graph_node: Vec<Option<usize>>,
    /// Exact vertex and unordered-pair automorphism orbits on the molecular symmetry graph.
    pub orbits: GraphSymmetryOrbits,
    /// Chemical-shift equivalence orbit ID indexed by source `Molecule` atom index.
    pub atom_shift_orbit: Vec<Option<usize>>,
    /// Chemical-shift equivalence orbits expressed in source `Molecule` atom indices.
    pub shift_orbits: Vec<Vec<usize>>,
    /// Unordered atom-pair coupling equivalence orbits expressed in source `Molecule` atom indices.
    pub coupling_pair_orbits: Vec<Vec<(usize, usize)>>,
}

impl SymmetryConstraintMap {
    /// Construct a heavy-atom `SymmetryConstraintMap` from a [`Molecule`].
    pub fn from_molecule(mol: &Molecule) -> Result<Self, ChemError> {
        build_symmetry_constraint_map(mol)
    }

    /// Construct a heavy-atom `SymmetryConstraintMap` from a [`ChemDocument`].
    pub fn from_chem_document(doc: &ChemDocument) -> Result<Self, ChemError> {
        build_chem_doc_symmetry_constraint_map(doc)
    }

    /// Return the chemical-shift equivalence orbit ID for source atom `mol_atom`.
    pub fn shift_group_for_atom(&self, mol_atom: usize) -> Option<usize> {
        self.atom_shift_orbit.get(mol_atom).and_then(|&x| x)
    }

    /// Return all source molecule atoms symmetry-equivalent to `mol_atom`.
    pub fn shift_peers_for_atom(&self, mol_atom: usize) -> Vec<usize> {
        self.shift_group_for_atom(mol_atom)
            .and_then(|gid| self.shift_orbits.get(gid))
            .cloned()
            .unwrap_or_default()
    }

    /// Return the unordered pair/coupling equivalence orbit ID for source atoms `(mol_a, mol_b)`.
    pub fn coupling_group_for_pair(&self, mol_a: usize, mol_b: usize) -> Option<usize> {
        let ga = *self.mol_to_graph_node.get(mol_a)?;
        let gb = *self.mol_to_graph_node.get(mol_b)?;
        let (Some(u), Some(v)) = (ga, gb) else {
            return None;
        };
        self.orbits.pair_orbit(u, v)
    }

    /// Return all source-molecule unordered atom pairs symmetry-equivalent to `{mol_a, mol_b}`.
    pub fn coupling_peers_for_pair(&self, mol_a: usize, mol_b: usize) -> Vec<(usize, usize)> {
        let Some(pid) = self.coupling_group_for_pair(mol_a, mol_b) else {
            return Vec::new();
        };
        self.coupling_pair_orbits
            .get(pid)
            .cloned()
            .unwrap_or_default()
    }
}

/// Canonical index into upper-triangular pair storage for `0 <= min(u, v) < max(u, v) < n`.
#[inline]
pub fn pair_index(n: usize, u: usize, v: usize) -> usize {
    let (a, b) = if u < v { (u, v) } else { (v, u) };
    a * n - (a * (a + 1)) / 2 + (b - a - 1)
}

/// Compute heavy-atom chemical-shift and unordered-pair coupling symmetry orbits for a [`Molecule`].
pub fn build_symmetry_constraint_map(mol: &Molecule) -> Result<SymmetryConstraintMap, ChemError> {
    let (graph, graph_to_mol_atom, mol_to_graph_node) =
        WeightedSymmetryGraph::from_molecule_heavy_atoms(mol)?;
    constraint_map_from_graph(
        mol.atoms.len(),
        &graph,
        graph_to_mol_atom,
        mol_to_graph_node,
    )
}

/// Compute all-atom (including explicit hydrogens) symmetry orbits for a [`Molecule`].
pub fn build_all_atom_symmetry_constraint_map(
    mol: &Molecule,
) -> Result<SymmetryConstraintMap, ChemError> {
    let (graph, graph_to_mol_atom, mol_to_graph_node) =
        WeightedSymmetryGraph::from_molecule_all_atoms(mol)?;
    constraint_map_from_graph(
        mol.atoms.len(),
        &graph,
        graph_to_mol_atom,
        mol_to_graph_node,
    )
}

/// Compute heavy-atom symmetry orbits for a [`ChemDocument`] (merged molecule graph).
pub fn build_chem_doc_symmetry_constraint_map(
    doc: &ChemDocument,
) -> Result<SymmetryConstraintMap, ChemError> {
    let merged = doc.merged_molecule();
    build_symmetry_constraint_map(&merged)
}

fn constraint_map_from_graph(
    num_mol_atoms: usize,
    graph: &WeightedSymmetryGraph,
    graph_to_mol_atom: Vec<usize>,
    mol_to_graph_node: Vec<Option<usize>>,
) -> Result<SymmetryConstraintMap, ChemError> {
    let orbits = compute_graph_symmetry_orbits(graph)?;

    let mut atom_shift_orbit = vec![None; num_mol_atoms];
    for (g_idx, &m_idx) in graph_to_mol_atom.iter().enumerate() {
        if m_idx < num_mol_atoms {
            atom_shift_orbit[m_idx] = Some(orbits.node_orbit_ids[g_idx]);
        }
    }

    let shift_orbits: Vec<Vec<usize>> = orbits
        .node_orbits
        .iter()
        .map(|orb| {
            let mut mapped: Vec<usize> = orb.iter().map(|&g| graph_to_mol_atom[g]).collect();
            mapped.sort_unstable();
            mapped
        })
        .collect();

    let coupling_pair_orbits: Vec<Vec<(usize, usize)>> = orbits
        .pair_orbits
        .iter()
        .map(|orb| {
            let mut mapped: Vec<(usize, usize)> = orb
                .iter()
                .map(|&(ga, gb)| {
                    let ma = graph_to_mol_atom[ga];
                    let mb = graph_to_mol_atom[gb];
                    if ma <= mb {
                        (ma, mb)
                    } else {
                        (mb, ma)
                    }
                })
                .collect();
            mapped.sort_unstable();
            mapped
        })
        .collect();

    Ok(SymmetryConstraintMap {
        num_mol_atoms,
        graph_to_mol_atom,
        mol_to_graph_node,
        orbits,
        atom_shift_orbit,
        shift_orbits,
        coupling_pair_orbits,
    })
}

/// FNV-1a 64-bit deterministic hash helper for packing discrete atom invariants cleanly.
#[inline]
fn hash_mix_u64(mut h: u64, val: u64) -> u64 {
    h ^= val;
    h = h.wrapping_mul(0x1000_0000_01b3);
    h
}

fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        h = hash_mix_u64(h, b as u64);
    }
    h
}

fn build_mol_symmetry_graph(
    mol: &Molecule,
    heavy_only: bool,
) -> Result<MoleculeSymmetryGraphBuild, ChemError> {
    let n_mol = mol.atoms.len();
    if n_mol == 0 {
        return Ok((
            WeightedSymmetryGraph::new(Vec::new(), Vec::new())?,
            Vec::new(),
            Vec::new(),
        ));
    }

    let arom = perceive_aromaticity(mol);
    let cip = perceive_cip(mol);

    // Detect Kekulé-variable bonds on non-aromatic alternating resonance rings so Kekulé
    // single/double bond choices never break symmetry.
    let cov_edges_kv: Vec<(usize, usize, usize)> = mol
        .bonds
        .iter()
        .enumerate()
        .filter_map(|(bi, b)| {
            let cov = !matches!(
                b.kind,
                BondKind::Dative | BondKind::Hydrogen | BondKind::Ionic
            );
            (cov && b.a < n_mol && b.b < n_mol && b.a != b.b).then_some((b.a, b.b, bi))
        })
        .collect();
    let bond_orders_kv: Vec<u8> = mol.bonds.iter().map(|b| b.kind.order_u8()).collect();
    let kekule_variable = find_kekule_variable_bonds(n_mol, &cov_edges_kv, &bond_orders_kv);

    let has_heavy = mol.atoms.iter().any(|a| a.z != 1);
    let use_heavy = heavy_only && has_heavy;

    let mut graph_to_mol_atom = Vec::with_capacity(n_mol);
    let mut mol_to_graph_node = vec![None; n_mol];
    for (i, a) in mol.atoms.iter().enumerate() {
        let is_protium = a.z == 1 && a.isotope.is_none();
        if use_heavy && is_protium {
            continue;
        }
        let g_idx = graph_to_mol_atom.len();
        mol_to_graph_node[i] = Some(g_idx);
        graph_to_mol_atom.push(i);
    }

    if graph_to_mol_atom.len() > MAX_SYMMETRY_ATOMS {
        return Err(ChemError::new(format!(
            "molecule exceeds MAX_SYMMETRY_ATOMS ({MAX_SYMMETRY_ATOMS}): got {} nodes",
            graph_to_mol_atom.len()
        )));
    }

    let mut node_labels = Vec::with_capacity(graph_to_mol_atom.len());
    for &mol_idx in &graph_to_mol_atom {
        let atom = &mol.atoms[mol_idx];
        let mut protium_h = if use_heavy {
            mol.implicit_hydrogens(mol_idx)
        } else {
            // When explicit H are nodes themselves, only count remaining implicit Hs on atom.
            mol.implicit_hydrogens(mol_idx)
        };
        let mut explicit_d = 0u8;
        let mut explicit_t = 0u8;
        if use_heavy {
            for &(nb, _) in &mol.covalent_neighbors(mol_idx) {
                let nb_atom = &mol.atoms[nb];
                if nb_atom.z == 1 {
                    match nb_atom.isotope {
                        None | Some(1) => protium_h = protium_h.saturating_add(1),
                        Some(2) => explicit_d = explicit_d.saturating_add(1),
                        Some(3) => explicit_t = explicit_t.saturating_add(1),
                        Some(_) => protium_h = protium_h.saturating_add(1),
                    }
                }
            }
        }
        let is_arom = arom.aromatic_atoms.get(mol_idx).copied().unwrap_or(false) || atom.aromatic;
        let rad_code: u64 = match atom.radical {
            super::graph::Radical::None => 0,
            super::graph::Radical::Singlet => 1,
            super::graph::Radical::Doublet => 2,
            super::graph::Radical::Triplet => 3,
        };
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        h = hash_mix_u64(h, atom.z as u64);
        h = hash_mix_u64(h, atom.isotope.unwrap_or(0) as u64);
        h = hash_mix_u64(h, (atom.formal_charge as i64 + 128) as u64);
        h = hash_mix_u64(h, rad_code);
        h = hash_mix_u64(h, is_arom as u64);
        h = hash_mix_u64(h, protium_h as u64);
        h = hash_mix_u64(h, explicit_d as u64);
        h = hash_mix_u64(h, explicit_t as u64);
        if let Some(lbl) = &atom.superatom_label {
            h = hash_mix_u64(h, 1);
            h = hash_mix_u64(h, hash_bytes(lbl.as_bytes()));
        } else {
            h = hash_mix_u64(h, 0);
        }
        node_labels.push(h);
    }

    let mut edges = Vec::new();
    for (bi, b) in mol.bonds.iter().enumerate() {
        if b.a >= n_mol || b.b >= n_mol || b.a == b.b {
            continue;
        }
        let (Some(ga), Some(gb)) = (mol_to_graph_node[b.a], mol_to_graph_node[b.b]) else {
            continue;
        };
        let is_arom_bond =
            arom.aromatic_bonds.get(bi).copied().unwrap_or(false) || b.kind == BondKind::Aromatic;
        let is_kekule_var = kekule_variable.get(bi).copied().unwrap_or(false);
        let ew: u64 = if is_arom_bond {
            400
        } else if is_kekule_var {
            450
        } else {
            match b.kind {
                BondKind::Double => match cip.bonds.get(&bi) {
                    Some(CipBondDescriptor::E) => 201,
                    Some(CipBondDescriptor::Z) => 202,
                    None => 200,
                },
                BondKind::Triple => 300,
                BondKind::Dative => 500,
                BondKind::Hydrogen => 600,
                BondKind::Ionic => 700,
                BondKind::Aromatic => 400,
                BondKind::Single
                | BondKind::WedgeUp
                | BondKind::HashDown
                | BondKind::HollowWedge
                | BondKind::Wavy
                | BondKind::Bold
                | BondKind::Dashed => 100,
            }
        };
        edges.push((ga, gb, ew));
    }

    let graph = WeightedSymmetryGraph::new(node_labels, edges)?;
    Ok((graph, graph_to_mol_atom, mol_to_graph_node))
}

// ============================================================================
// 1-WL Color Refinement + Exact Individualization-Refinement Automorphism DFS
// ============================================================================

#[derive(Clone, PartialEq, Eq)]
struct PartitionTrace {
    cell_sizes: Vec<usize>,
    quotient_sigs: Vec<Vec<(u64, usize)>>,
}

#[derive(Clone)]
struct OrderedPartition {
    cells: Vec<Vec<usize>>,
    cell_of: Vec<usize>,
}

impl OrderedPartition {
    fn from_initial_labels(labels: &[u64]) -> Self {
        let n = labels.len();
        let mut by_label: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        for (u, &lbl) in labels.iter().enumerate() {
            by_label.entry(lbl).or_default().push(u);
        }
        let cells: Vec<Vec<usize>> = by_label.into_values().collect();
        let mut cell_of = vec![0usize; n];
        for (cid, cell) in cells.iter().enumerate() {
            for &u in cell {
                cell_of[u] = cid;
            }
        }
        Self { cells, cell_of }
    }

    fn is_discrete(&self, n: usize) -> bool {
        self.cells.len() == n
    }

    /// Deterministically pick the smallest non-singleton cell (tie-broken by first cell index).
    fn target_cell(&self) -> Option<usize> {
        let mut best: Option<(usize, usize)> = None;
        for (cid, cell) in self.cells.iter().enumerate() {
            if cell.len() > 1 {
                match best {
                    None => best = Some((cid, cell.len())),
                    Some((_, best_len)) if cell.len() < best_len => best = Some((cid, cell.len())),
                    _ => {}
                }
            }
        }
        best.map(|(cid, _)| cid)
    }

    fn individualize(&self, target_cid: usize, vertex: usize) -> Self {
        let n = self.cell_of.len();
        let mut next_cells = Vec::with_capacity(self.cells.len() + 1);
        for (cid, cell) in self.cells.iter().enumerate() {
            if cid == target_cid {
                next_cells.push(vec![vertex]);
                let rest: Vec<usize> = cell.iter().copied().filter(|&v| v != vertex).collect();
                if !rest.is_empty() {
                    next_cells.push(rest);
                }
            } else {
                next_cells.push(cell.clone());
            }
        }
        let mut cell_of = vec![0usize; n];
        for (cid, cell) in next_cells.iter().enumerate() {
            for &u in cell {
                cell_of[u] = cid;
            }
        }
        Self {
            cells: next_cells,
            cell_of,
        }
    }
}

fn refine_1wl(adj: &[Vec<(usize, u64)>], part: &mut OrderedPartition) -> PartitionTrace {
    let n = part.cell_of.len();
    loop {
        let mut changed = false;
        let mut next_cells: Vec<Vec<usize>> = Vec::with_capacity(part.cells.len());
        for cell in &part.cells {
            if cell.len() <= 1 {
                next_cells.push(cell.clone());
                continue;
            }
            let mut sig_groups: BTreeMap<Vec<(u64, usize)>, Vec<usize>> = BTreeMap::new();
            for &u in cell {
                let mut sig: Vec<(u64, usize)> = adj[u]
                    .iter()
                    .map(|&(nb, ew)| (ew, part.cell_of[nb]))
                    .collect();
                sig.sort_unstable();
                sig_groups.entry(sig).or_default().push(u);
            }
            if sig_groups.len() > 1 {
                changed = true;
            }
            for (_sig, mut sub) in sig_groups {
                sub.sort_unstable();
                next_cells.push(sub);
            }
        }
        part.cells = next_cells;
        for (cid, cell) in part.cells.iter().enumerate() {
            for &u in cell {
                part.cell_of[u] = cid;
            }
        }
        if !changed {
            break;
        }
    }

    let cell_sizes: Vec<usize> = part.cells.iter().map(Vec::len).collect();
    let mut quotient_sigs = Vec::with_capacity(part.cells.len());
    for cell in &part.cells {
        let rep = cell[0];
        let mut sig: Vec<(u64, usize)> = adj[rep]
            .iter()
            .map(|&(nb, ew)| (ew, part.cell_of[nb]))
            .collect();
        sig.sort_unstable();
        quotient_sigs.push(sig);
    }
    debug_assert_eq!(part.cell_of.len(), n);
    PartitionTrace {
        cell_sizes,
        quotient_sigs,
    }
}

fn is_valid_automorphism(
    adj_sorted: &[Vec<(usize, u64)>],
    node_labels: &[u64],
    perm: &[usize],
) -> bool {
    let n = node_labels.len();
    if perm.len() != n {
        return false;
    }
    let mut seen = vec![false; n];
    for (u, &pu) in perm.iter().enumerate() {
        if pu >= n || seen[pu] || node_labels[pu] != node_labels[u] {
            return false;
        }
        seen[pu] = true;
    }
    let mut mapped = Vec::new();
    for u in 0..n {
        let pu = perm[u];
        if adj_sorted[u].len() != adj_sorted[pu].len() {
            return false;
        }
        mapped.clear();
        mapped.extend(adj_sorted[u].iter().map(|&(v, ew)| (perm[v], ew)));
        mapped.sort_unstable();
        if mapped != adj_sorted[pu] {
            return false;
        }
    }
    true
}

struct SpineStep {
    part_before: OrderedPartition,
    target_cid: usize,
    chosen_v: usize,
}

fn mark_orbit_bfs(start: usize, gens: &[Vec<usize>], visited: &mut [bool]) {
    if visited[start] {
        return;
    }
    visited[start] = true;
    let mut q = VecDeque::new();
    q.push_back(start);
    while let Some(u) = q.pop_front() {
        for g in gens {
            let v = g[u];
            if !visited[v] {
                visited[v] = true;
                q.push_back(v);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn find_coset_representative(
    depth: usize,
    mut part: OrderedPartition,
    adj_sorted: &[Vec<(usize, u64)>],
    node_labels: &[u64],
    spine_traces: &[PartitionTrace],
    first_leaf: &[usize],
    node_budget: &mut usize,
) -> Option<Vec<usize>> {
    if *node_budget == 0 {
        return None;
    }
    *node_budget -= 1;

    let n = node_labels.len();
    let trace = refine_1wl(adj_sorted, &mut part);
    if trace != spine_traces[depth] {
        return None;
    }

    if part.is_discrete(n) {
        let leaf: Vec<usize> = part.cells.iter().map(|c| c[0]).collect();
        let mut perm = vec![0usize; n];
        for pos in 0..n {
            perm[first_leaf[pos]] = leaf[pos];
        }
        return is_valid_automorphism(adj_sorted, node_labels, &perm).then_some(perm);
    }

    let next_depth = depth + 1;
    if next_depth >= spine_traces.len() {
        return None;
    }
    let target_cid = part.target_cell()?;
    let candidates = part.cells[target_cid].clone();
    for cand in candidates {
        let child = part.individualize(target_cid, cand);
        if let Some(perm) = find_coset_representative(
            next_depth,
            child,
            adj_sorted,
            node_labels,
            spine_traces,
            first_leaf,
            node_budget,
        ) {
            return Some(perm);
        }
    }
    None
}

struct Dsu {
    parent: Vec<usize>,
}

impl Dsu {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            if ra < rb {
                self.parent[rb] = ra;
            } else {
                self.parent[ra] = rb;
            }
        }
    }
}

/// Compute exact vertex orbits and unordered pair orbits via 1-WL color refinement +
/// individualization-refinement DFS backtracking automorphism group verification.
pub fn compute_graph_symmetry_orbits(
    graph: &WeightedSymmetryGraph,
) -> Result<GraphSymmetryOrbits, ChemError> {
    let n = graph.num_nodes;
    if n > MAX_SYMMETRY_ATOMS {
        return Err(ChemError::new(format!(
            "symmetry graph exceeds MAX_SYMMETRY_ATOMS ({MAX_SYMMETRY_ATOMS}): got {n}"
        )));
    }
    if graph.node_labels.len() != n {
        return Err(ChemError::new(format!(
            "node_labels length ({}) != num_nodes ({n})",
            graph.node_labels.len()
        )));
    }
    if n == 0 {
        return Ok(GraphSymmetryOrbits {
            num_nodes: 0,
            wl_classes: Vec::new(),
            node_orbit_ids: Vec::new(),
            node_orbits: Vec::new(),
            pair_orbit_ids: Vec::new(),
            pair_orbits: Vec::new(),
            generators: Vec::new(),
            wl_exact: true,
        });
    }

    let mut adj_sorted: Vec<Vec<(usize, u64)>> = vec![Vec::new(); n];
    for &(u, v, ew) in &graph.edges {
        if u >= n || v >= n || u == v {
            return Err(ChemError::new(format!(
                "invalid edge ({u}, {v}) for {n} nodes"
            )));
        }
        adj_sorted[u].push((v, ew));
        adj_sorted[v].push((u, ew));
    }
    for list in &mut adj_sorted {
        list.sort_unstable();
    }

    // 1. Initial 1-WL color refinement.
    let mut root_part = OrderedPartition::from_initial_labels(&graph.node_labels);
    let _root_trace = refine_1wl(&adj_sorted, &mut root_part);
    let wl_classes = root_part.cell_of.clone();

    let mut generators: Vec<Vec<usize>> = Vec::new();
    if !root_part.is_discrete(n) {
        // 2. Walk leftmost spine down to `first_leaf`.
        let mut cur = root_part.clone();
        let mut spine: Vec<SpineStep> = Vec::new();
        let mut spine_traces: Vec<PartitionTrace> = Vec::new();
        while !cur.is_discrete(n) {
            let target_cid = cur.target_cell().expect("non-discrete must have cell >= 2");
            let chosen_v = cur.cells[target_cid][0];
            let mut next = cur.individualize(target_cid, chosen_v);
            let next_trace = refine_1wl(&adj_sorted, &mut next);
            spine.push(SpineStep {
                part_before: cur,
                target_cid,
                chosen_v,
            });
            spine_traces.push(next_trace);
            cur = next;
        }
        let first_leaf: Vec<usize> = cur.cells.iter().map(|c| c[0]).collect();

        // 3. Stabilizer-chain coset search bottom-up along the spine.
        let mut budget = 250_000usize;
        for depth in (0..spine.len()).rev() {
            let stab_gens = generators.clone();
            let step = &spine[depth];
            let candidates = &step.part_before.cells[step.target_cid];
            let mut orbit_of_vk = vec![false; n];
            mark_orbit_bfs(step.chosen_v, &generators, &mut orbit_of_vk);
            let mut failed = vec![false; n];

            for &w in candidates {
                if w == step.chosen_v || orbit_of_vk[w] || failed[w] {
                    continue;
                }
                let child = step.part_before.individualize(step.target_cid, w);
                if let Some(perm) = find_coset_representative(
                    depth,
                    child,
                    &adj_sorted,
                    &graph.node_labels,
                    &spine_traces,
                    &first_leaf,
                    &mut budget,
                ) {
                    generators.push(perm);
                    orbit_of_vk.fill(false);
                    mark_orbit_bfs(step.chosen_v, &generators, &mut orbit_of_vk);
                } else {
                    mark_orbit_bfs(w, &stab_gens, &mut failed);
                }
            }
        }
    }

    // 4. Build exact vertex orbits from verified generators.
    let mut node_dsu = Dsu::new(n);
    for g in &generators {
        for (u, &gu) in g.iter().enumerate() {
            node_dsu.union(u, gu);
        }
    }
    let mut root_to_oid: BTreeMap<usize, usize> = BTreeMap::new();
    let mut node_orbits: Vec<Vec<usize>> = Vec::new();
    let mut node_orbit_ids = vec![0usize; n];
    for (u, oid_slot) in node_orbit_ids.iter_mut().enumerate() {
        let r = node_dsu.find(u);
        let oid = match root_to_oid.get(&r) {
            Some(&id) => id,
            None => {
                let id = node_orbits.len();
                root_to_oid.insert(r, id);
                node_orbits.push(Vec::new());
                id
            }
        };
        *oid_slot = oid;
        node_orbits[oid].push(u);
    }

    // Check if 1-WL color partition matched exact vertex orbits.
    let mut wl_groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (u, &wc) in wl_classes.iter().enumerate() {
        wl_groups.entry(wc).or_default().push(u);
    }
    let mut wl_sorted: Vec<Vec<usize>> = wl_groups.into_values().collect();
    wl_sorted.sort_by_key(|v| v[0]);
    let wl_exact = wl_sorted == node_orbits;

    // 5. Build exact unordered pair orbits from verified generators.
    let num_pairs = (n * n.saturating_sub(1)) / 2;
    let mut pair_dsu = Dsu::new(num_pairs);
    for u in 0..n {
        for v in (u + 1)..n {
            let p0 = pair_index(n, u, v);
            for g in &generators {
                let gu = g[u];
                let gv = g[v];
                let p1 = pair_index(n, gu, gv);
                pair_dsu.union(p0, p1);
            }
        }
    }

    let mut p_root_to_oid: BTreeMap<usize, usize> = BTreeMap::new();
    let mut pair_orbits: Vec<Vec<(usize, usize)>> = Vec::new();
    let mut pair_orbit_ids = vec![0usize; num_pairs];
    for u in 0..n {
        for v in (u + 1)..n {
            let p0 = pair_index(n, u, v);
            let r = pair_dsu.find(p0);
            let pid = match p_root_to_oid.get(&r) {
                Some(&id) => id,
                None => {
                    let id = pair_orbits.len();
                    p_root_to_oid.insert(r, id);
                    pair_orbits.push(Vec::new());
                    id
                }
            };
            pair_orbit_ids[p0] = pid;
            pair_orbits[pid].push((u, v));
        }
    }

    Ok(GraphSymmetryOrbits {
        num_nodes: n,
        wl_classes,
        node_orbit_ids,
        node_orbits,
        pair_orbit_ids,
        pair_orbits,
        generators,
        wl_exact,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::octet_mol::{parse_smiles, BondKind};

    #[test]
    fn test_symmetry_max_atoms_guard_and_empty_graph() {
        let empty = WeightedSymmetryGraph::unweighted(0, &[]).expect("empty");
        let orb_empty = compute_graph_symmetry_orbits(&empty).expect("empty orbits");
        assert_eq!(orb_empty.num_nodes, 0);
        assert!(orb_empty.node_orbits.is_empty());

        let exact_limit = WeightedSymmetryGraph::unweighted(MAX_SYMMETRY_ATOMS, &[]).expect("128");
        assert_eq!(
            compute_graph_symmetry_orbits(&exact_limit)
                .expect("128 orbits")
                .node_orbits
                .len(),
            1
        );

        assert!(WeightedSymmetryGraph::unweighted(MAX_SYMMETRY_ATOMS + 1, &[]).is_err());
    }

    #[test]
    fn test_frucht_3_regular_graph_breaks_1wl_via_exact_automorphism() {
        // Frucht's graph: 12 vertices, 3-regular, trivial automorphism group (|Aut| = 1).
        // 1-WL color refinement sees every vertex as degree-3 indistinguishable (1 single class),
        // while exact DFS backtracking verification proves all 12 vertex orbits are singletons!
        let edges = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (4, 5),
            (5, 6),
            (6, 0),
            (0, 7),
            (1, 7),
            (2, 8),
            (3, 8),
            (4, 9),
            (5, 10),
            (6, 10),
            (7, 11),
            (8, 9),
            (9, 11),
            (10, 11),
        ];
        let g = WeightedSymmetryGraph::unweighted(12, &edges).expect("frucht");
        let orb = compute_graph_symmetry_orbits(&g).expect("orbits");
        assert!(
            !orb.wl_exact,
            "1-WL alone cannot split 3-regular Frucht graph"
        );
        assert_eq!(
            orb.node_orbits.len(),
            12,
            "exact automorphism verifier must split Frucht graph into 12 singleton orbits"
        );
        assert!(orb.generators.is_empty());
    }

    #[test]
    fn test_para_benzene_kekule_invariance_and_pair_orbits() {
        let mol_arom = parse_smiles("Brc1ccc(Cl)cc1").expect("smiles");
        let map_arom = build_symmetry_constraint_map(&mol_arom).expect("sym map");

        // Also build explicit Kekulé single/double bond form without lowercase aromatic flags.
        let mut mol_kek = Molecule::new();
        for _ in 0..6 {
            mol_kek.add_atom(crate::octet_mol::Atom::new("C"));
        }
        let br = mol_kek.add_atom(crate::octet_mol::Atom::new("Br"));
        let cl = mol_kek.add_atom(crate::octet_mol::Atom::new("Cl"));
        for i in 0..6 {
            let kind = if i % 2 == 0 {
                BondKind::Double
            } else {
                BondKind::Single
            };
            mol_kek.add_bond(i, (i + 1) % 6, kind);
        }
        mol_kek.add_bond(0, br, BondKind::Single);
        mol_kek.add_bond(3, cl, BondKind::Single);
        let map_kek = build_symmetry_constraint_map(&mol_kek).expect("kekule map");

        // In mol_kek: C1(1) & C5(5) are ortho to Br; C2(2) & C4(4) are ortho to Cl.
        assert_eq!(map_kek.shift_peers_for_atom(1), vec![1, 5]);
        assert_eq!(map_kek.shift_peers_for_atom(2), vec![2, 4]);
        // Magnetic non-equivalence: ^3J(1,2)==^3J(5,4) != ^5J(1,4)==^5J(5,2)!
        assert_eq!(
            map_kek.coupling_group_for_pair(1, 2),
            map_kek.coupling_group_for_pair(5, 4)
        );
        assert_eq!(
            map_kek.coupling_group_for_pair(1, 4),
            map_kek.coupling_group_for_pair(5, 2)
        );
        assert_ne!(
            map_kek.coupling_group_for_pair(1, 2),
            map_kek.coupling_group_for_pair(1, 4)
        );

        // Aromatic SMILES version has identical orbit counts & group structure.
        assert_eq!(map_arom.shift_orbits.len(), map_kek.shift_orbits.len());
        assert_eq!(
            map_arom.coupling_pair_orbits.len(),
            map_kek.coupling_pair_orbits.len()
        );
    }

    #[test]
    fn test_ez_double_bond_and_chemdoc_symmetry() {
        // (2E,4Z)-hexa-2,4-diene breaks symmetry between the two halves, whereas (2E,4E) keeps it!
        let m_ee = parse_smiles("C/C=C/C=C/C").expect("2E,4E");
        let m_ez = parse_smiles(r"C/C=C/C=C\C").expect("2E,4Z");
        let sym_ee = build_symmetry_constraint_map(&m_ee).expect("ee sym");
        let sym_ez = build_symmetry_constraint_map(&m_ez).expect("ez sym");
        assert_eq!(
            sym_ee.shift_orbits.len(),
            3,
            "2E,4E has 3 C orbits (C1/6, C2/5, C3/4)"
        );
        assert_eq!(
            sym_ez.shift_orbits.len(),
            6,
            "2E,4Z breaks symmetry across all 6 carbons"
        );

        let doc = ChemDocument::from_molecule(m_ee);
        let sym_doc = build_chem_doc_symmetry_constraint_map(&doc).expect("doc sym");
        assert_eq!(sym_doc.shift_orbits, sym_ee.shift_orbits);
    }
}
