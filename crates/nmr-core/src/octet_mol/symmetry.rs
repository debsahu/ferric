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

use super::graph::{BondKind, ChemDocument, ChemError, Molecule, TetrahedralParity};
use super::stereo::{
    find_kekule_variable_bonds, perceive_aromaticity, perceive_cip, perceive_sssr,
    CipAtomDescriptor, CipBondDescriptor, CipResult,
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
    /// tetrahedral chirality (`R`/`S`/`r`/`s`), and `(E)/(Z)` double-bond stereochemistry (`perceive_cip`)
    /// are canonicalized into node/edge labels so arbitrary Kekulé resonance drawings produce
    /// identical exact symmetries while preserving stereochemical handedness.
    pub fn from_molecule_heavy_atoms(
        mol: &Molecule,
    ) -> Result<MoleculeSymmetryGraphBuild, ChemError> {
        let (resolved, cip) = resolve_cip_with_explicit_hs(mol);
        build_mol_symmetry_graph_raw(&resolved, true, &cip, false, None)
    }

    /// Build a symmetry graph over all explicit atoms in `mol` (including explicit `Z == 1` hydrogens).
    /// Diastereotopic geminal protons on `CH2` / `(E)/(Z)` `=CH2` carbons receive distinct tags so they
    /// are never falsely tied into a single NMR chemical-shift or coupling orbit.
    pub fn from_molecule_all_atoms(
        mol: &Molecule,
    ) -> Result<MoleculeSymmetryGraphBuild, ChemError> {
        let (resolved, cip) = resolve_cip_with_explicit_hs(mol);
        let equiv = perceive_geminal_proton_equivalence(&resolved, &cip)?;
        build_mol_symmetry_graph_raw(&resolved, false, &cip, false, Some(&equiv))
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
    /// Per-atom flag (`0..num_mol_atoms`): `true` if geminal protons on this atom are NMR-equivalent
    /// (homotopic or enantiotopic); `false` if they are diastereotopic or alkene-cis/trans distinct.
    pub equivalent_geminal_protons: Vec<bool>,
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

    /// True if geminal protons attached to `mol_atom` are chemically equivalent
    /// (homotopic or enantiotopic); `false` when they are diastereotopic or `(E)/(Z)`-distinct `=CH2`.
    pub fn has_equivalent_geminal_protons(&self, mol_atom: usize) -> bool {
        self.equivalent_geminal_protons
            .get(mol_atom)
            .copied()
            .unwrap_or(true)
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
    let (resolved, cip) = resolve_cip_with_explicit_hs(mol);
    let equiv = perceive_geminal_proton_equivalence(&resolved, &cip)?;
    let (graph, graph_to_mol_atom, mol_to_graph_node) =
        build_mol_symmetry_graph_raw(&resolved, true, &cip, false, Some(&equiv))?;
    constraint_map_from_graph(
        mol.atoms.len(),
        &graph,
        graph_to_mol_atom,
        mol_to_graph_node,
        equiv,
    )
}

/// Compute all-atom (including explicit hydrogens) symmetry orbits for a [`Molecule`].
pub fn build_all_atom_symmetry_constraint_map(
    mol: &Molecule,
) -> Result<SymmetryConstraintMap, ChemError> {
    let (resolved, cip) = resolve_cip_with_explicit_hs(mol);
    let equiv = perceive_geminal_proton_equivalence(&resolved, &cip)?;
    let (graph, graph_to_mol_atom, mol_to_graph_node) =
        build_mol_symmetry_graph_raw(&resolved, false, &cip, false, Some(&equiv))?;
    constraint_map_from_graph(
        mol.atoms.len(),
        &graph,
        graph_to_mol_atom,
        mol_to_graph_node,
        equiv,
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
    equivalent_geminal_protons: Vec<bool>,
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
        equivalent_geminal_protons,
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

fn resolve_cip_with_explicit_hs(mol: &Molecule) -> (Molecule, CipResult) {
    let mut needs_fix = false;
    for (i, a) in mol.atoms.iter().enumerate() {
        if let Some(p) = a.parity {
            if p.neighbors.contains(&usize::MAX) {
                let has_unmapped_explicit_h = mol.covalent_neighbors(i).iter().any(|&(nb, _)| {
                    mol.atoms[nb].z == 1
                        && mol.atoms[nb].isotope.is_none()
                        && !p.neighbors.contains(&nb)
                });
                if has_unmapped_explicit_h {
                    needs_fix = true;
                    break;
                }
            }
        }
    }
    if !needs_fix {
        let cip = perceive_cip(mol);
        return (mol.clone(), cip);
    }

    let mut working = mol.clone();
    for i in 0..working.atoms.len() {
        if let Some(mut p) = working.atoms[i].parity {
            if p.neighbors.contains(&usize::MAX) {
                let extra_hs: Vec<usize> = working
                    .covalent_neighbors(i)
                    .into_iter()
                    .map(|(nb, _)| nb)
                    .filter(|&nb| {
                        working.atoms[nb].z == 1
                            && working.atoms[nb].isotope.is_none()
                            && !p.neighbors.contains(&nb)
                    })
                    .collect();
                if extra_hs.len() == 1 {
                    for slot in &mut p.neighbors {
                        if *slot == usize::MAX {
                            *slot = extra_hs[0];
                        }
                    }
                    working.atoms[i].parity = Some(p);
                    if working.atoms[i].explicit_hydrogens == Some(1) {
                        working.atoms[i].explicit_hydrogens = Some(0);
                    }
                }
            }
        }
    }
    let cip = perceive_cip(&working);
    (working, cip)
}

fn build_mol_symmetry_graph_raw(
    mol: &Molecule,
    heavy_only: bool,
    cip: &CipResult,
    invert_enantiomer: bool,
    geminal_equiv: Option<&[bool]>,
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

    // For all-atom graphs (`!use_heavy`), collect explicit protium indices attached to any
    // carbon whose geminal protons are diastereotopic / non-equivalent so they receive distinct
    // vertex invariants and never collapse into one symmetry orbit.
    let mut geminal_h_tag: Vec<Option<(usize, usize)>> = vec![None; n_mol];
    if !use_heavy {
        if let Some(eq_flags) = geminal_equiv {
            for (c_idx, &is_eq) in eq_flags.iter().enumerate().take(n_mol) {
                if is_eq {
                    continue;
                }
                let mut slot = 0usize;
                for (nb, _) in mol.covalent_neighbors(c_idx) {
                    if mol.atoms[nb].z == 1 && mol.atoms[nb].isotope.is_none() {
                        geminal_h_tag[nb] = Some((c_idx, slot));
                        slot += 1;
                    }
                }
            }
        }
    }

    let mut node_labels = Vec::with_capacity(graph_to_mol_atom.len());
    for &mol_idx in &graph_to_mol_atom {
        let atom = &mol.atoms[mol_idx];
        let mut protium_h = mol.implicit_hydrogens(mol_idx);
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
        let cip_code: u64 = match (cip.atoms.get(&mol_idx), invert_enantiomer) {
            (None, _) => 0,
            (Some(CipAtomDescriptor::R), false) => 1,
            (Some(CipAtomDescriptor::S), false) => 2,
            (Some(CipAtomDescriptor::R), true) => 2,
            (Some(CipAtomDescriptor::S), true) => 1,
            // Pseudoasymmetric (r)/(s) descriptors stay invariant under global reflection.
            (Some(CipAtomDescriptor::PseudoR), _) => 3,
            (Some(CipAtomDescriptor::PseudoS), _) => 4,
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
        h = hash_mix_u64(h, cip_code);
        if let Some((parent_c, slot)) = geminal_h_tag[mol_idx] {
            h = hash_mix_u64(h, 0x517c_c1b7_2722_0a95);
            h = hash_mix_u64(h, parent_c as u64);
            h = hash_mix_u64(h, slot as u64);
        } else {
            h = hash_mix_u64(h, 0);
        }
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

fn are_graphs_isomorphic(g_a: &WeightedSymmetryGraph, g_b: &WeightedSymmetryGraph) -> bool {
    let n = g_a.num_nodes;
    if n != g_b.num_nodes || g_a.edges.len() != g_b.edges.len() {
        return false;
    }
    if n == 0 {
        return true;
    }
    let mut labels_a = g_a.node_labels.clone();
    let mut labels_b = g_b.node_labels.clone();
    labels_a.sort_unstable();
    labels_b.sort_unstable();
    if labels_a != labels_b {
        return false;
    }
    let mut ew_a: Vec<u64> = g_a.edges.iter().map(|e| e.2).collect();
    let mut ew_b: Vec<u64> = g_b.edges.iter().map(|e| e.2).collect();
    ew_a.sort_unstable();
    ew_b.sort_unstable();
    if ew_a != ew_b {
        return false;
    }

    let mut combined_labels = Vec::with_capacity(2 * n);
    combined_labels.extend_from_slice(&g_a.node_labels);
    combined_labels.extend_from_slice(&g_b.node_labels);
    let mut combined_edges = Vec::with_capacity(g_a.edges.len() + g_b.edges.len());
    combined_edges.extend_from_slice(&g_a.edges);
    for &(u, v, w) in &g_b.edges {
        combined_edges.push((u + n, v + n, w));
    }
    combined_edges.sort_unstable();
    let combined = WeightedSymmetryGraph {
        num_nodes: 2 * n,
        node_labels: combined_labels,
        edges: combined_edges,
    };
    let Ok(orbits) =
        compute_graph_symmetry_orbits_with_limit(&combined, MAX_SYMMETRY_ATOMS * 2 + 4)
    else {
        return false;
    };
    for orb in &orbits.node_orbits {
        let count_a = orb.iter().filter(|&&v| v < n).count();
        let count_b = orb.len() - count_a;
        if count_a != count_b {
            return false;
        }
    }
    true
}

/// Extract the induced sub-molecule containing connected component `comp_atoms` so geminal
/// topicity perception is strictly per-molecule even on multi-component `ChemDocument` graphs.
fn extract_component_submolecule(
    mol: &Molecule,
    comp_atoms: &[usize],
) -> (Molecule, Vec<Option<usize>>) {
    let n_mol = mol.atoms.len();
    let mut old_to_new = vec![None; n_mol];
    let mut sub = Molecule::new();
    for (new_idx, &old_idx) in comp_atoms.iter().enumerate() {
        old_to_new[old_idx] = Some(new_idx);
        let mut atom = mol.atoms[old_idx].clone();
        if let Some(mut p) = atom.parity {
            let mut valid = true;
            for slot in &mut p.neighbors {
                if *slot != usize::MAX {
                    if let Some(mapped) = old_to_new.get(*slot).and_then(|&x| x) {
                        *slot = mapped;
                    } else if comp_atoms.contains(slot) {
                        // Remapped below in second pass.
                    } else {
                        valid = false;
                    }
                }
            }
            if !valid {
                atom.parity = None;
            }
        }
        atom.multi_center_atoms.clear();
        sub.add_atom(atom);
    }
    // Second pass to remap `parity.neighbors` completely once `old_to_new` is full.
    for &old_idx in comp_atoms {
        let new_idx = old_to_new[old_idx].unwrap();
        if let Some(mut p) = mol.atoms[old_idx].parity {
            let mut valid = true;
            for slot in &mut p.neighbors {
                if *slot != usize::MAX {
                    if let Some(mapped) = old_to_new[*slot] {
                        *slot = mapped;
                    } else {
                        valid = false;
                    }
                }
            }
            sub.atoms[new_idx].parity = if valid { Some(p) } else { None };
        }
    }
    for b in &mol.bonds {
        if let (Some(na), Some(nb)) = (
            old_to_new.get(b.a).and_then(|&x| x),
            old_to_new.get(b.b).and_then(|&x| x),
        ) {
            let mut nbond = b.clone();
            nbond.a = na;
            nbond.b = nb;
            nbond.double_geometry = match b.double_geometry {
                super::graph::DoubleBondGeometry::Cis { ref_a, ref_b } => {
                    match (
                        old_to_new.get(ref_a).and_then(|&x| x),
                        old_to_new.get(ref_b).and_then(|&x| x),
                    ) {
                        (Some(ra), Some(rb)) => super::graph::DoubleBondGeometry::Cis {
                            ref_a: ra,
                            ref_b: rb,
                        },
                        _ => super::graph::DoubleBondGeometry::Auto,
                    }
                }
                super::graph::DoubleBondGeometry::Trans { ref_a, ref_b } => {
                    match (
                        old_to_new.get(ref_a).and_then(|&x| x),
                        old_to_new.get(ref_b).and_then(|&x| x),
                    ) {
                        (Some(ra), Some(rb)) => super::graph::DoubleBondGeometry::Trans {
                            ref_a: ra,
                            ref_b: rb,
                        },
                        _ => super::graph::DoubleBondGeometry::Auto,
                    }
                }
                other => other,
            };
            sub.bonds.push(nbond);
        }
    }
    (sub, old_to_new)
}

/// Return `(explicit_protiums, heavy_neighbors, implicit_protiums, has_lone_pair_fourth)` if
/// atom `u` matches `stereo::perceive_center_pyramid`'s tetrahedral, sulfoxide/sulfonium, or
/// phosphine stereocenter table (excluding aromatic atoms and atoms with triple/aromatic bonds).
fn stereocenter_ligand_partition(
    mol: &Molecule,
    u: usize,
) -> Option<(Vec<usize>, Vec<usize>, usize, bool)> {
    let a = &mol.atoms[u];
    if a.aromatic || !matches!(a.z, 5 | 6 | 7 | 14 | 15 | 16) {
        return None;
    }
    let cov = mol.covalent_neighbors(u);
    if !(3..=4).contains(&cov.len()) {
        return None;
    }
    let mut double_count = 0usize;
    let mut exp_prot = Vec::new();
    let mut heavy_nbs = Vec::new();
    for (nb, bi) in cov {
        match mol.bonds[bi].kind {
            BondKind::Triple | BondKind::Aromatic => return None,
            BondKind::Double => double_count += 1,
            _ => {}
        }
        let na = &mol.atoms[nb];
        if na.z == 1 && na.isotope.is_none() {
            exp_prot.push(nb);
        } else {
            heavy_nbs.push(nb);
        }
    }
    let ih = mol.implicit_hydrogens(u);
    let total_cov = exp_prot.len() + heavy_nbs.len();
    let has_lone_pair_fourth = match (a.z, a.formal_charge, total_cov, double_count, ih) {
        (6, 0, 4, 0, 0) | (6, 0, 3, 0, 1) => false,
        (14, 0, 4, 0, 0) | (14, 0, 3, 0, 1) => false,
        (7, 1, 4, 0, 0) | (7, 1, 3, 0, 1) => false,
        (7, 0, 4, 1, 0) => false,
        (5, -1, 4, 0, 0) => false,
        (15, 1, 4, 0, 0) | (15, 0, 4, 1, 0) => false,
        (15, 0, 3, 0, 0) => true,
        (16, 0, 4, 2, 0) | (16, 1, 4, 1, 0) => false,
        (16, 0, 3, 1, 0) | (16, 1, 3, 0, 0) => true,
        _ => return None,
    };
    Some((exp_prot, heavy_nbs, ih as usize, has_lone_pair_fourth))
}

/// Return `true` if covalent bond `skip_bi` between `u` and `w` lies on at least one cycle.
fn is_cycle_bond(mol: &Molecule, u: usize, w: usize, skip_bi: usize) -> bool {
    let n = mol.atoms.len();
    let mut visited = vec![false; n];
    let mut queue = std::collections::VecDeque::new();
    visited[u] = true;
    queue.push_back(u);
    while let Some(cur) = queue.pop_front() {
        if cur == w {
            return true;
        }
        for (nb, bi) in mol.covalent_neighbors(cur) {
            if bi == skip_bi || visited[nb] {
                continue;
            }
            visited[nb] = true;
            queue.push_back(nb);
        }
    }
    false
}

/// Return `true` if there is an even-orbit graph automorphism fixing `c` and both of `c`'s
/// heavy neighbors (corresponding to a mirror plane `sigma_v` containing the `n1-c-n2` plane)
/// that maps rigid bridgehead `v` to a distinct mirror-image partner `g(v) != v` in another ring.
fn is_swapped_across_c_plane(
    mol: &Molecule,
    heavy_graph: &WeightedSymmetryGraph,
    m2g: &[Option<usize>],
    orbs_c: Option<&GraphSymmetryOrbits>,
    c: usize,
    v: usize,
) -> bool {
    let (Some(gc), Some(gv)) = (m2g[c], m2g[v]) else {
        return false;
    };
    if let Some(oc) = orbs_c {
        if !oc.node_peers(gv).len().is_multiple_of(2) {
            return false;
        }
    }
    let heavy_nbs: Vec<usize> = mol
        .covalent_neighbors(c)
        .into_iter()
        .filter_map(|(nb, _)| (mol.atoms[nb].z != 1).then_some(nb))
        .collect();
    if heavy_nbs.len() != 2 {
        return false;
    }
    let (Some(gn1), Some(gn2)) = (m2g[heavy_nbs[0]], m2g[heavy_nbs[1]]) else {
        return false;
    };
    let mut pinned = heavy_graph.clone();
    pinned.node_labels[gc] = hash_mix_u64(pinned.node_labels[gc], 0x9e37_79b9_7f4a_7c15);
    pinned.node_labels[gn1] = hash_mix_u64(pinned.node_labels[gn1], 0xbf58_476d_1ce4_e5b9);
    pinned.node_labels[gn2] = hash_mix_u64(pinned.node_labels[gn2], 0x94d0_49bb_1331_11eb);
    let Ok(orbs_plane) = compute_graph_symmetry_orbits(&pinned) else {
        return false;
    };
    let peers = orbs_plane.node_peers(gv).len();
    peers >= 2 && peers.is_multiple_of(2)
}

/// Return `true` if ring atom `v` in `R` is an un-annotated tetrahedral/pyramidal stereogenic ring
/// site with two non-equivalent exocyclic substituents `(e1 != e2)` (e.g. `CH(Me)` in
/// methylcyclohexane, `CH(CH2OH)` in 1,3-dioxolane-4-methanol, or ring `S(=O)`/`P(R)`/`[N+](R1)(R2)`)
/// breaking ring-plane symmetry, while preserving symmetric bridged cage bridgeheads (norbornane C7,
/// bicyclo[2.2.2]octane, bicyclo[1.1.1]pentane, adamantane, and bridgehead-substituted symmetric
/// cages such as 1-methylnorbornane C7, bicyclo[2.2.2]octan-1-ol, and adamantan-1-ol proximal CH2).
fn ring_atom_has_inequivalent_exocyclic_faces(
    mol: &Molecule,
    heavy_graph: &WeightedSymmetryGraph,
    m2g: &[Option<usize>],
    orbs_c: &GraphSymmetryOrbits,
    ring_atoms: &[usize],
    c: usize,
    v: usize,
) -> bool {
    let a = &mol.atoms[v];
    if a.parity.is_some()
        || mol.bonds.iter().any(|b| {
            (b.a == v || b.b == v) && b.kind.is_stereo_display() && b.kind != BondKind::Wavy
        })
    {
        return false;
    }
    let Some(gv) = m2g[v] else {
        return false;
    };
    let Some((exp_prot, _heavy_nbs, impl_h, has_lone_pair_fourth)) =
        stereocenter_ligand_partition(mol, v)
    else {
        return false;
    };

    let mut ring_nbs: Vec<usize> = Vec::with_capacity(2);
    let mut exo_heavy: Vec<(usize, usize, u8)> = Vec::new();
    for (nb, bi) in mol.covalent_neighbors(v) {
        let ord = mol.bonds[bi].kind.order_u8();
        if ring_atoms.contains(&nb) {
            if ord != 1 {
                return false;
            }
            ring_nbs.push(nb);
            continue;
        }
        let na = &mol.atoms[nb];
        if !(na.z == 1 && na.isotope.is_none()) {
            exo_heavy.push((nb, bi, ord));
        }
    }
    if ring_nbs.len() != 2 {
        return false;
    }
    let tot_prot = exp_prot.len() + impl_h;
    let tot_exo = exo_heavy.len() + tot_prot + usize::from(has_lone_pair_fourth);
    if tot_exo != 2 {
        return false;
    }
    if (exo_heavy.len() == 1 && has_lone_pair_fourth && tot_prot == 0)
        || (exo_heavy.is_empty() && tot_prot == 1 && has_lone_pair_fourth)
    {
        // Ring sulfoxide `S(=O)` (=O vs lone pair), ring sulfonium `[S+](R)`, or ring phosphine
        // `P(R)`/`P(H)` has topologically distinct exocyclic faces.
        return true;
    }
    if exo_heavy.len() == 1 && tot_prot == 1 && !has_lone_pair_fourth {
        let (exo, bi_exo, _ord) = exo_heavy[0];
        if let (Some(g_exo), Some(g_r1), Some(g_r2)) =
            (m2g[exo], m2g[ring_nbs[0]], m2g[ring_nbs[1]])
        {
            let o_exo = orbs_c.node_orbit(g_exo);
            let o_r1 = orbs_c.node_orbit(g_r1);
            let o_r2 = orbs_c.node_orbit(g_r2);
            // Symmetric bridged polycyclic junction (e.g. norbornane C7, bicyclo[2.2.2]octane,
            // bicyclo[1.1.1]pentane): the exocyclic ring bridge lies in the same `orbs_c` orbit
            // as one of `v`'s arms in `R`.
            if o_exo.is_some() && (o_exo == o_r1 || o_exo == o_r2) {
                return false;
            }
            // Symmetric distant bridgehead in a bridged cage (e.g. adamantane `C_2`/`C_s` mirror,
            // or adamantan-1-ol C7/C5 swapped across the `sigma_v` plane containing `n1-c-n2`):
            // `(v, exo)` is itself a cycle bond (no acyclic substituent) and `v` sits in an even
            // bridgehead orbit swapped across `R`.
            if is_cycle_bond(mol, v, exo, bi_exo)
                && ((o_r1.is_some()
                    && o_r1 == o_r2
                    && orbs_c.node_peers(gv).len().is_multiple_of(2))
                    || is_swapped_across_c_plane(mol, heavy_graph, m2g, Some(orbs_c), c, v))
            {
                return false;
            }
        }
        return true;
    }
    if exo_heavy.len() == 2 && tot_prot == 0 && !has_lone_pair_fourth {
        if exo_heavy[0].2 != exo_heavy[1].2 {
            return true;
        }
        let (e1, bi1, _ord1) = exo_heavy[0];
        let (e2, bi2, _ord2) = exo_heavy[1];
        let cyc1 = is_cycle_bond(mol, v, e1, bi1);
        let cyc2 = is_cycle_bond(mol, v, e2, bi2);
        if cyc1 != cyc2 {
            // Bridgehead-substituted cage site (1 cyclic cage bridge + 1 acyclic substituent,
            // e.g. 1-methylnorbornane C7, 1,4-dimethylnorbornane C7, norbornan-1-ol C7,
            // bicyclo[2.2.2]octan-1-ol CH2, adamantan-1-ol proximal CH2, adamantane-1,3-diol C6):
            // the acyclic substituent lies on the cage's radial symmetry direction and does not
            // break face equivalence when the cyclic bridge shares an `orbs_c` orbit with one of
            // `v`'s arms in `R`, or when `v` is swapped across the `n1-c-n2` mirror plane.
            let exo_cyc = if cyc1 { e1 } else { e2 };
            if let (Some(g_exo), Some(g_r1), Some(g_r2)) =
                (m2g[exo_cyc], m2g[ring_nbs[0]], m2g[ring_nbs[1]])
            {
                let o_exo = orbs_c.node_orbit(g_exo);
                let o_r1 = orbs_c.node_orbit(g_r1);
                let o_r2 = orbs_c.node_orbit(g_r2);
                if (o_exo.is_some() && (o_exo == o_r1 || o_exo == o_r2))
                    || is_swapped_across_c_plane(mol, heavy_graph, m2g, Some(orbs_c), c, v)
                {
                    return false;
                }
            }
        }
        let mut pinned = heavy_graph.clone();
        pinned.node_labels[gv] = hash_mix_u64(pinned.node_labels[gv], 0x3c6e_f372_fe94_f82b);
        if let Ok(p_orb) = compute_graph_symmetry_orbits(&pinned) {
            if let (Some(g1), Some(g2)) = (m2g[e1], m2g[e2]) {
                return p_orb.node_orbit(g1) != p_orb.node_orbit(g2);
            }
        }
        return true;
    }
    false
}

/// Detect whether CH2 carbon `c` sits in a ring whose un-annotated exocyclic substituents
/// (`e1 != e2`, e.g. `C4` vs `C1(CH-Me)` in methylcyclohexane or `C2/C5` in 1,3-dioxolane-4-methanol)
/// break ring-face equivalence so `H_cis` and `H_trans` on `c` are diastereotopic.
fn ring_cis_trans_breaks_ch2_equivalence(
    mol: &Molecule,
    heavy_graph: &WeightedSymmetryGraph,
    m2g: &[Option<usize>],
    sssr: &[Vec<usize>],
    c: usize,
) -> bool {
    let Some(gc) = m2g[c] else {
        return false;
    };
    let mut pinned_c = heavy_graph.clone();
    pinned_c.node_labels[gc] = hash_mix_u64(pinned_c.node_labels[gc], 0x9e37_79b9_7f4a_7c15);
    let Ok(orbs_c) = compute_graph_symmetry_orbits(&pinned_c) else {
        return false;
    };
    for ring in sssr {
        if !ring.contains(&c) {
            continue;
        }
        for &v in ring {
            if v == c {
                continue;
            }
            if ring_atom_has_inequivalent_exocyclic_faces(
                mol,
                heavy_graph,
                m2g,
                &orbs_c,
                ring,
                c,
                v,
            ) {
                return true;
            }
        }
    }
    false
}

/// Populate fixed physical tetrahedral parities on every un-annotated `sp3` / pyramidal atom
/// `u != c` (including `N+`, `B-`, `P=O`, phosphine `P`, sulfoxide `S=O`, sulfonium `S+`) that
/// becomes stereogenic (all ligands in distinct symmetry orbits) once `h_a -> D` is introduced,
/// ensuring prochiral centers (diethyl sulfoxide, glycerol, citric acid) and chiral/ring centers
/// keep constant 3D geometry across `mol_a` (`h_a -> D`) and `mol_b` (`h_b -> D`).
fn attach_latent_stereocenter_parities(
    mol_a: &mut Molecule,
    mol_b: &mut Molecule,
    c: usize,
) -> Result<(), ChemError> {
    let empty_cip = CipResult::default();
    let (g_a_base, _g2m, m2g_a) =
        build_mol_symmetry_graph_raw(mol_a, true, &empty_cip, false, None)?;
    let n = mol_a.atoms.len();
    for u in 0..n {
        if u == c || mol_a.atoms[u].parity.is_some() {
            continue;
        }
        if mol_a
            .bonds
            .iter()
            .any(|b| (b.a == u || b.b == u) && b.kind.is_stereo_display())
        {
            continue;
        }
        let Some(gu) = m2g_a[u] else {
            continue;
        };
        let Some((exp_prot, heavy_nbs, impl_h, has_lone_pair_fourth)) =
            stereocenter_ligand_partition(mol_a, u)
        else {
            continue;
        };
        let total_prot = exp_prot.len() + impl_h;
        if total_prot > 1 {
            continue;
        }

        // Check in `mol_a` (with `u` pinned) whether all non-protium neighbors of `u` lie in
        // strictly distinct symmetry orbits -> `u` is stereogenic in `mol_a` (`H_a -> D`)!
        let mut pinned = g_a_base.clone();
        pinned.node_labels[gu] = hash_mix_u64(pinned.node_labels[gu], 0x243f_6a88_85a3_08d3);
        let Ok(p_orb) = compute_graph_symmetry_orbits(&pinned) else {
            continue;
        };
        let mut lig_classes: Vec<usize> = heavy_nbs
            .iter()
            .filter_map(|&nb| m2g_a[nb].and_then(|gn| p_orb.node_orbit(gn)))
            .collect();
        lig_classes.sort_unstable();
        lig_classes.dedup();
        if lig_classes.len() != heavy_nbs.len() {
            continue;
        }
        // Rigid cage bridgeheads (3+ cycle bonds, e.g. C5/C7 in adamantan-1-ol or C1/C3 in
        // adamantane-1,3-diol) paired across the `sigma_v` plane containing `n1-c-n2` are locked
        // mirror images `(R, S)`. Assigning arbitrary numbering-dependent `clockwise: true`
        // parities to both breaks atom-order invariance and falsely splits enantiotopic `CH2`.
        let cycle_heavy_count = mol_a
            .covalent_neighbors(u)
            .into_iter()
            .filter(|&(nb, bi)| mol_a.atoms[nb].z != 1 && is_cycle_bond(mol_a, u, nb, bi))
            .count();
        if cycle_heavy_count >= 3 && is_swapped_across_c_plane(mol_a, &g_a_base, &m2g_a, None, c, u)
        {
            continue;
        }

        // Fix a consistent 4-neighbor pyramid `[n0, n1, n2, n3_or_H_or_lp]` across BOTH `mol_a` and `mol_b`.
        let mut nbs4 = heavy_nbs;
        if total_prot == 1 {
            if let Some(&eh) = exp_prot.first() {
                nbs4.push(eh);
            } else {
                nbs4.push(usize::MAX);
            }
        }
        if has_lone_pair_fourth {
            nbs4.push(usize::MAX - 1);
        }
        if nbs4.len() == 4 {
            nbs4.sort_unstable();
            let parity = TetrahedralParity {
                neighbors: [nbs4[0], nbs4[1], nbs4[2], nbs4[3]],
                clockwise: true,
            };
            mol_a.atoms[u].z_coord = None;
            mol_b.atoms[u].z_coord = None;
            mol_a.atoms[u].parity = Some(parity);
            mol_b.atoms[u].parity = Some(parity);
        }
    }
    Ok(())
}

/// Perceive per-atom geminal proton NMR equivalence (homotopic/enantiotopic = `true`,
/// diastereotopic or asymmetric `=CH2` = `false`) via unconditional Mislow-Raban isotopic
/// substitution (`H_a -> D` vs `H_b -> D` under proper rotation `Aut^+(M)` and global
/// reflection), including latent prochiral centers and ring `cis/trans` face asymmetry.
fn perceive_geminal_proton_equivalence(
    mol: &Molecule,
    cip: &CipResult,
) -> Result<Vec<bool>, ChemError> {
    let n_mol = mol.atoms.len();
    let mut equiv = vec![true; n_mol];
    if n_mol == 0 {
        return Ok(equiv);
    }

    let comps = mol.connected_components();
    for comp_atoms in comps {
        let (comp_mol, _old_to_new, comp_cip);
        let (cmol, ccip, map_back): (&Molecule, &CipResult, Vec<usize>) =
            if comp_atoms.len() == n_mol {
                (mol, cip, (0..n_mol).collect())
            } else {
                let (sub, o2n) = extract_component_submolecule(mol, &comp_atoms);
                comp_mol = sub;
                _old_to_new = o2n;
                comp_cip = perceive_cip(&comp_mol);
                (&comp_mol, &comp_cip, comp_atoms.clone())
            };

        let comp_eq = perceive_component_geminal_equivalence(cmol, ccip)?;
        for (local_i, &orig_i) in map_back.iter().enumerate() {
            equiv[orig_i] = comp_eq[local_i];
        }
    }

    Ok(equiv)
}

fn perceive_component_geminal_equivalence(
    mol: &Molecule,
    cip: &CipResult,
) -> Result<Vec<bool>, ChemError> {
    let n_mol = mol.atoms.len();
    let mut equiv = vec![true; n_mol];
    if n_mol == 0 {
        return Ok(equiv);
    }

    let (heavy_graph, _g2m, m2g) = build_mol_symmetry_graph_raw(mol, true, cip, false, None)?;
    let heavy_orbits = compute_graph_symmetry_orbits(&heavy_graph)?;
    let sssr = perceive_sssr(mol);

    let arom = perceive_aromaticity(mol);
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
    let kekule_var = find_kekule_variable_bonds(n_mol, &cov_edges_kv, &bond_orders_kv);

    let tag_iso: u16 = if mol.atoms.iter().any(|a| a.z == 1 && a.isotope == Some(2)) {
        3
    } else {
        2
    };

    let mut orbit_cache: BTreeMap<usize, bool> = BTreeMap::new();

    for c in 0..n_mol {
        if mol.atoms[c].z != 6 {
            continue;
        }
        let Some(gc) = m2g[c] else {
            continue;
        };
        let heavy_oid = heavy_orbits.node_orbit_ids[gc];

        let mut explicit_protiums = Vec::new();
        let mut other_nbs = Vec::new();
        for (nb, bi) in mol.covalent_neighbors(c) {
            let na = &mol.atoms[nb];
            if na.z == 1 && na.isotope.is_none() {
                explicit_protiums.push((nb, bi));
            } else {
                other_nbs.push((nb, bi));
            }
        }
        let total_protiums = explicit_protiums.len() + (mol.implicit_hydrogens(c) as usize);
        if total_protiums != 2 {
            continue;
        }
        if let Some(&cached) = orbit_cache.get(&heavy_oid) {
            equiv[c] = cached;
            continue;
        }

        let is_eq = if other_nbs.len() == 1 {
            // Terminal alkene `=CH2`.
            let (x, bi_cx) = other_nbs[0];
            let is_dbl = mol.bonds[bi_cx].kind == BondKind::Double
                && !arom.aromatic_bonds.get(bi_cx).copied().unwrap_or(false)
                && !kekule_var.get(bi_cx).copied().unwrap_or(false);
            if !is_dbl {
                true
            } else {
                let mut x_protiums = mol.implicit_hydrogens(x) as usize;
                let mut x_other = Vec::new();
                for (nb, bi_xn) in mol.covalent_neighbors(x) {
                    if nb == c {
                        continue;
                    }
                    let na = &mol.atoms[nb];
                    if na.z == 1 && na.isotope.is_none() {
                        x_protiums += 1;
                    } else {
                        x_other.push((nb, bi_xn));
                    }
                }
                if x_other.is_empty() && x_protiums == 2 {
                    true
                } else if x_other.len() == 2 && x_protiums == 0 {
                    if let (Some(gx), Some(gy1), Some(gy2)) =
                        (m2g[x], m2g[x_other[0].0], m2g[x_other[1].0])
                    {
                        let mut pinned = heavy_graph.clone();
                        pinned.node_labels[gc] =
                            hash_mix_u64(pinned.node_labels[gc], 0x9e37_79b9_7f4a_7c15);
                        pinned.node_labels[gx] =
                            hash_mix_u64(pinned.node_labels[gx], 0xbf58_476d_1ce4_e5b9);
                        let p_orb = compute_graph_symmetry_orbits(&pinned)?;
                        let bw1 = mol.bonds[x_other[0].1].kind.order_u8();
                        let bw2 = mol.bonds[x_other[1].1].kind.order_u8();
                        bw1 == bw2 && p_orb.node_orbit(gy1) == p_orb.node_orbit(gy2)
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
        } else if other_nbs.len() == 2
            && !mol.atoms[c].aromatic
            && other_nbs
                .iter()
                .all(|&(_, bi)| mol.bonds[bi].kind.order_u8() == 1)
        {
            if ring_cis_trans_breaks_ch2_equivalence(mol, &heavy_graph, &m2g, &sssr, c) {
                false
            } else {
                // Unconditional Mislow-Raban isotopic probe (`h_a -> D` vs `h_b -> D`):
                // test every `-CH2-` whether or not explicit/constitutional stereocenters exist.
                let mut mol_probe = mol.clone();
                let (h_a, h_b) = if explicit_protiums.len() == 2 {
                    (explicit_protiums[0].0, explicit_protiums[1].0)
                } else if explicit_protiums.len() == 1 {
                    let ha = explicit_protiums[0].0;
                    let mut h_atom = super::graph::Atom::new("H");
                    h_atom.explicit_hydrogens = Some(0);
                    let hb = mol_probe.add_atom(h_atom);
                    mol_probe.add_bond(c, hb, BondKind::Single);
                    (ha, hb)
                } else {
                    let mut h1 = super::graph::Atom::new("H");
                    h1.explicit_hydrogens = Some(0);
                    let mut h2 = super::graph::Atom::new("H");
                    h2.explicit_hydrogens = Some(0);
                    let ha = mol_probe.add_atom(h1);
                    let hb = mol_probe.add_atom(h2);
                    mol_probe.add_bond(c, ha, BondKind::Single);
                    mol_probe.add_bond(c, hb, BondKind::Single);
                    (ha, hb)
                };
                mol_probe.atoms[c].explicit_hydrogens = Some(0);
                mol_probe.atoms[c].z_coord = None;
                mol_probe.atoms[h_a].explicit_hydrogens = Some(0);
                mol_probe.atoms[h_b].explicit_hydrogens = Some(0);
                for b in &mut mol_probe.bonds {
                    if (b.a == c || b.b == c) && b.kind.is_stereo_display() {
                        b.kind = BondKind::Single;
                    }
                }
                mol_probe.atoms[c].parity = Some(TetrahedralParity {
                    neighbors: [other_nbs[0].0, other_nbs[1].0, h_a, h_b],
                    clockwise: true,
                });

                let mut mol_a = mol_probe.clone();
                mol_a.atoms[h_a].isotope = Some(tag_iso);
                let mut mol_b = mol_probe;
                mol_b.atoms[h_b].isotope = Some(tag_iso);

                // Attach fixed physical tetrahedral parities to any un-annotated sp3 centers
                // `u != c` that become 4-distinct-ligand stereogenic under `h_a -> D` (prochiral
                // glycerol / citric acid, racemic centers, substituted cycloalkanes).
                attach_latent_stereocenter_parities(&mut mol_a, &mut mol_b, c)?;

                let cip_a = perceive_cip(&mol_a);
                let cip_b = perceive_cip(&mol_b);

                let (g_a, _, _) = build_mol_symmetry_graph_raw(&mol_a, true, &cip_a, false, None)?;
                let (g_bp, _, _) = build_mol_symmetry_graph_raw(&mol_b, true, &cip_b, false, None)?;
                let (g_be, _, _) = build_mol_symmetry_graph_raw(&mol_b, true, &cip_b, true, None)?;
                are_graphs_isomorphic(&g_a, &g_bp) || are_graphs_isomorphic(&g_a, &g_be)
            }
        } else {
            true
        };

        equiv[c] = is_eq;
        orbit_cache.insert(heavy_oid, is_eq);
    }

    Ok(equiv)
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
    compute_graph_symmetry_orbits_with_limit(graph, MAX_SYMMETRY_ATOMS)
}

fn compute_graph_symmetry_orbits_with_limit(
    graph: &WeightedSymmetryGraph,
    max_nodes: usize,
) -> Result<GraphSymmetryOrbits, ChemError> {
    let n = graph.num_nodes;
    if n > max_nodes {
        return Err(ChemError::new(format!(
            "symmetry graph exceeds max nodes ({max_nodes}): got {n}"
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

    fn expand_all_explicit_hs(mol: &Molecule) -> Molecule {
        let mut out = mol.clone();
        for c in 0..mol.atoms.len() {
            let nh = mol.implicit_hydrogens(c);
            for _ in 0..nh {
                let mut h = crate::octet_mol::Atom::new("H");
                h.explicit_hydrogens = Some(0);
                let hi = out.add_atom(h);
                out.add_bond(c, hi, BondKind::Single);
            }
            if out.atoms[c].explicit_hydrogens.is_some() {
                out.atoms[c].explicit_hydrogens = Some(0);
            }
        }
        out
    }

    #[test]
    fn test_geminal_topicity_diastereotopic_chiral_vs_achiral_ch2() {
        // 1. (S)-2-butanol: `CC[C@H](O)C` (atom 1 is CH2) -> diastereotopic!
        let mol_but = parse_smiles("CC[C@H](O)C").expect("2-butanol");
        let sym_but_h = build_symmetry_constraint_map(&mol_but).expect("heavy 2-butanol");
        assert!(
            !sym_but_h.has_equivalent_geminal_protons(1),
            "(S)-2-butanol CH2 (atom 1) must be marked diastereotopic"
        );
        let mol_but_all = expand_all_explicit_hs(&mol_but);
        let sym_but_all =
            build_all_atom_symmetry_constraint_map(&mol_but_all).expect("all-atom 2-butanol");
        let but_ch2_hs: Vec<usize> = mol_but_all
            .covalent_neighbors(1)
            .into_iter()
            .filter_map(|(nb, _)| (mol_but_all.atoms[nb].z == 1).then_some(nb))
            .collect();
        assert_eq!(but_ch2_hs.len(), 2);
        assert_ne!(
            sym_but_all.shift_group_for_atom(but_ch2_hs[0]),
            sym_but_all.shift_group_for_atom(but_ch2_hs[1]),
            "(S)-2-butanol CH2 explicit protons must be in distinct shift orbits"
        );
        let h_chiral = mol_but_all
            .covalent_neighbors(2)
            .into_iter()
            .find_map(|(nb, _)| (mol_but_all.atoms[nb].z == 1).then_some(nb))
            .expect("C2 methine H");
        assert_ne!(
            sym_but_all.coupling_group_for_pair(but_ch2_hs[0], h_chiral),
            sym_but_all.coupling_group_for_pair(but_ch2_hs[1], h_chiral),
            "(S)-2-butanol CH2-CH couplings must be in distinct pair orbits"
        );

        // 2. (L)-Phenylalanine: `N[C@@H](Cc1ccccc1)C(=O)O` (atom 2 is beta-CH2) -> diastereotopic!
        let mol_phe = parse_smiles("N[C@@H](Cc1ccccc1)C(=O)O").expect("L-Phe");
        let sym_phe_h = build_symmetry_constraint_map(&mol_phe).expect("heavy L-Phe");
        assert!(
            !sym_phe_h.has_equivalent_geminal_protons(2),
            "(L)-Phe beta-CH2 (atom 2) must be marked diastereotopic"
        );
        let mol_phe_all = expand_all_explicit_hs(&mol_phe);
        let sym_phe_all =
            build_all_atom_symmetry_constraint_map(&mol_phe_all).expect("all-atom L-Phe");
        let phe_ch2_hs: Vec<usize> = mol_phe_all
            .covalent_neighbors(2)
            .into_iter()
            .filter_map(|(nb, _)| (mol_phe_all.atoms[nb].z == 1).then_some(nb))
            .collect();
        assert_eq!(phe_ch2_hs.len(), 2);
        let phe_alpha_h = mol_phe_all
            .covalent_neighbors(1)
            .into_iter()
            .find_map(|(nb, _)| (mol_phe_all.atoms[nb].z == 1).then_some(nb))
            .expect("alpha H");
        assert_ne!(
            sym_phe_all.shift_group_for_atom(phe_ch2_hs[0]),
            sym_phe_all.shift_group_for_atom(phe_ch2_hs[1]),
        );
        assert_ne!(
            sym_phe_all.coupling_group_for_pair(phe_ch2_hs[0], phe_alpha_h),
            sym_phe_all.coupling_group_for_pair(phe_ch2_hs[1], phe_alpha_h),
        );

        // 3. Achiral ethanol (`CCO`, atom 1) & propane (`CCC`, atom 1): CH2 protons STAY TIED!
        let mol_et = parse_smiles("CCO").expect("ethanol");
        let sym_et = build_symmetry_constraint_map(&mol_et).expect("heavy ethanol");
        assert!(sym_et.has_equivalent_geminal_protons(1));
        let mol_et_all = expand_all_explicit_hs(&mol_et);
        let sym_et_all = build_all_atom_symmetry_constraint_map(&mol_et_all).expect("all ethanol");
        let et_ch2_hs: Vec<usize> = mol_et_all
            .covalent_neighbors(1)
            .into_iter()
            .filter_map(|(nb, _)| (mol_et_all.atoms[nb].z == 1).then_some(nb))
            .collect();
        assert_eq!(et_ch2_hs.len(), 2);
        assert_eq!(
            sym_et_all.shift_group_for_atom(et_ch2_hs[0]),
            sym_et_all.shift_group_for_atom(et_ch2_hs[1]),
            "achiral ethanol CH2 protons must stay tied"
        );

        let mol_pr = parse_smiles("CCC").expect("propane");
        let sym_pr = build_symmetry_constraint_map(&mol_pr).expect("heavy propane");
        assert!(sym_pr.has_equivalent_geminal_protons(1));
        let mol_pr_all = expand_all_explicit_hs(&mol_pr);
        let sym_pr_all = build_all_atom_symmetry_constraint_map(&mol_pr_all).expect("all propane");
        let pr_ch2_hs: Vec<usize> = mol_pr_all
            .covalent_neighbors(1)
            .into_iter()
            .filter_map(|(nb, _)| (mol_pr_all.atoms[nb].z == 1).then_some(nb))
            .collect();
        assert_eq!(pr_ch2_hs.len(), 2);
        assert_eq!(
            sym_pr_all.shift_group_for_atom(pr_ch2_hs[0]),
            sym_pr_all.shift_group_for_atom(pr_ch2_hs[1]),
            "achiral propane CH2 protons must stay tied"
        );
    }

    #[test]
    fn test_w1r_prochiral_ring_cis_trans_and_enantiotopic_edge_cases() {
        let check_ch2_equiv = |smiles: &str, expected_eq: bool| {
            let mol = parse_smiles(smiles).expect(smiles);
            let sym_h = build_symmetry_constraint_map(&mol).expect(smiles);
            let mol_all = expand_all_explicit_hs(&mol);
            let sym_a = build_all_atom_symmetry_constraint_map(&mol_all).expect(smiles);
            let mut ch2_count = 0usize;
            for c in 0..mol.atoms.len() {
                if mol.atoms[c].z != 6 || mol.total_hydrogens(c) != 2 {
                    continue;
                }
                ch2_count += 1;
                assert_eq!(
                    sym_h.has_equivalent_geminal_protons(c),
                    expected_eq,
                    "heavy-atom CH2 equivalence mismatch on {smiles} atom {c}"
                );
                let hs: Vec<usize> = mol_all
                    .covalent_neighbors(c)
                    .into_iter()
                    .filter_map(|(nb, _)| (mol_all.atoms[nb].z == 1).then_some(nb))
                    .collect();
                assert_eq!(hs.len(), 2);
                if expected_eq {
                    assert_eq!(
                        sym_a.shift_group_for_atom(hs[0]),
                        sym_a.shift_group_for_atom(hs[1]),
                        "{smiles} atom {c} CH2 must be tied in all-atom orbits"
                    );
                } else {
                    assert_ne!(
                        sym_a.shift_group_for_atom(hs[0]),
                        sym_a.shift_group_for_atom(hs[1]),
                        "{smiles} atom {c} CH2 must be split in all-atom orbits"
                    );
                }
            }
            assert!(ch2_count > 0, "expected >= 1 CH2 in {smiles}");
        };

        // Required diastereotopic cases (W1r verdict §5):
        check_ch2_equiv("OCC(O)CO", false); // glycerol (prochiral C2)
        check_ch2_equiv("CC1CC1", false); // methylcyclopropane ring CH2
        check_ch2_equiv("CC1CCCCC1", false); // methylcyclohexane ring CH2 (C2/C6, C3/C5, C4)
        check_ch2_equiv("OC(=O)CC(O)(CC(=O)O)C(=O)O", false); // citric acid CH2
        check_ch2_equiv("OCC1COCO1", false); // 1,3-dioxolane-4-methanol (exo + C2 + C5)
        check_ch2_equiv("CC[C@H](O)C", false); // (S)-2-butanol
        check_ch2_equiv("CCC(O)C", false); // racemic 2-butanol without @
        check_ch2_equiv("N[C@@H](Cc1ccccc1)C(=O)O", false); // (L)-Phe
        check_ch2_equiv("NC(Cc1ccccc1)C(=O)O", false); // racemic Phe without @
        check_ch2_equiv("C[C@@H](O)C[C@@H](O)C", false); // meso-(2R,4S)-pentane-2,4-diol
        check_ch2_equiv("OC1CCCCC1", false); // cyclohexanol
        check_ch2_equiv("CC(C)(C)C1CCC(O)CC1", false); // 4-tBu-cyclohexanol
        check_ch2_equiv("C[C@@H]1C[C@@H]1C", false); // cis-1,2-dimethylcyclopropane

        // W1h heteroatom stereocenters & prochiral sulfoxides (R6 release blocker):
        check_ch2_equiv("CCS(=O)C", false); // ethyl methyl sulfoxide
        check_ch2_equiv("CCS(=O)c1ccccc1", false); // ethyl phenyl sulfoxide
        check_ch2_equiv("CCS(=O)CC", false); // diethyl sulfoxide (prochiral S)
        check_ch2_equiv("CCP(=O)(C)c1ccccc1", false); // ethyl(methyl)phenylphosphine oxide
        check_ch2_equiv("CC[N+](C)(CCC)c1ccccc1", false); // chiral quaternary ammonium
        check_ch2_equiv("CC[S+]([O-])C", false); // zwitterionic ethyl methyl sulfoxide
        check_ch2_equiv("O=S1CCCC1", false); // thiolane-1-oxide ring CH2 syn/anti to S=O

        // Required equivalent (homotopic / enantiotopic) cases & W1h achiral controls:
        check_ch2_equiv("CCO", true); // ethanol
        check_ch2_equiv("CCC", true); // propane
        check_ch2_equiv("CCOCC", true); // diethyl ether
        check_ch2_equiv("CCC(C)C", true); // isopentane
        check_ch2_equiv("C1CCCCC1", true); // cyclohexane
        check_ch2_equiv("CC1(C)CCCCC1", true); // 1,1-dimethylcyclohexane
        check_ch2_equiv("C[C@@H](O)C[C@H](O)C", true); // C2-symmetric (2R,4R)-pentane-2,4-diol
        check_ch2_equiv("C[C@@H]1C[C@H]1C", true); // trans-1,2-dimethylcyclopropane
        check_ch2_equiv("CCS(=O)(=O)CC", true); // diethyl sulfone (achiral)
        check_ch2_equiv("CC[N+](C)(C)c1ccccc1", true); // achiral quaternary ammonium
        check_ch2_equiv("O=S1(=O)CCCC1", true); // sulfolane (achiral ring sulfone)
    }

    #[test]
    fn test_w1b_bridged_polycyclics_vs_asymmetric_cages() {
        let check_all_ch2 = |smiles: &str, expected_eq: bool| {
            let mol = parse_smiles(smiles).expect(smiles);
            let sym_h = build_symmetry_constraint_map(&mol).expect(smiles);
            let mol_all = expand_all_explicit_hs(&mol);
            let sym_a = build_all_atom_symmetry_constraint_map(&mol_all).expect(smiles);
            let mut ch2_count = 0usize;
            for c in 0..mol.atoms.len() {
                if mol.atoms[c].z != 6 || mol.total_hydrogens(c) != 2 {
                    continue;
                }
                ch2_count += 1;
                assert_eq!(
                    sym_h.has_equivalent_geminal_protons(c),
                    expected_eq,
                    "{smiles} atom {c} CH2 equivalence mismatch"
                );
                let hs: Vec<usize> = mol_all
                    .covalent_neighbors(c)
                    .into_iter()
                    .filter_map(|(nb, _)| (mol_all.atoms[nb].z == 1).then_some(nb))
                    .collect();
                assert_eq!(hs.len(), 2);
                if expected_eq {
                    assert_eq!(
                        sym_a.shift_group_for_atom(hs[0]),
                        sym_a.shift_group_for_atom(hs[1]),
                        "{smiles} atom {c} must be tied"
                    );
                } else {
                    assert_ne!(
                        sym_a.shift_group_for_atom(hs[0]),
                        sym_a.shift_group_for_atom(hs[1]),
                        "{smiles} atom {c} must be split"
                    );
                }
            }
            assert!(ch2_count > 0, "expected CH2 carbons in {smiles}");
        };

        // W1b symmetric bridged polycyclics: every CH2 in these cages has homotopic/enantiotopic H's.
        check_all_ch2("C1CC2CCC1CC2", true); // bicyclo[2.2.2]octane (all 6 CH2)
        check_all_ch2("C1C2CC3CC1CC(C2)C3", true); // adamantane (all 6 CH2)
        check_all_ch2("C1C2CC1C2", true); // bicyclo[1.1.1]pentane (all 3 CH2)

        // Norcamphor: asymmetric cage -> ALL CH2s including C7 are diastereotopic!
        check_all_ch2("O=C1CC2CCC1C2", false);

        // Norbornane: C7 (1-carbon bridge) has homotopic protons, whereas all 4 ethano CH2s (C2/C3/C5/C6) are diastereotopic!
        let norb = parse_smiles("C1CC2CCC1C2").expect("norbornane");
        let sym_norb_h = build_symmetry_constraint_map(&norb).expect("norb heavy");
        let norb_all = expand_all_explicit_hs(&norb);
        let sym_norb_a = build_all_atom_symmetry_constraint_map(&norb_all).expect("norb all");
        let mut c7_count = 0usize;
        let mut ethano_count = 0usize;
        for c in 0..norb.atoms.len() {
            if norb.atoms[c].z != 6 || norb.total_hydrogens(c) != 2 {
                continue;
            }
            let heavy_deg3_nbs = norb
                .covalent_neighbors(c)
                .into_iter()
                .filter(|&(nb, _)| norb.atoms[nb].z == 6 && norb.total_hydrogens(nb) == 1)
                .count();
            let hs: Vec<usize> = norb_all
                .covalent_neighbors(c)
                .into_iter()
                .filter_map(|(nb, _)| (norb_all.atoms[nb].z == 1).then_some(nb))
                .collect();
            assert_eq!(hs.len(), 2);
            if heavy_deg3_nbs == 2 {
                // C7 sits directly between both bridgeheads.
                c7_count += 1;
                assert!(
                    sym_norb_h.has_equivalent_geminal_protons(c),
                    "norbornane C7 atom {c} must be equivalent"
                );
                assert_eq!(
                    sym_norb_a.shift_group_for_atom(hs[0]),
                    sym_norb_a.shift_group_for_atom(hs[1])
                );
            } else {
                ethano_count += 1;
                assert!(
                    !sym_norb_h.has_equivalent_geminal_protons(c),
                    "norbornane ethano CH2 atom {c} (exo/endo) must be diastereotopic"
                );
                assert_ne!(
                    sym_norb_a.shift_group_for_atom(hs[0]),
                    sym_norb_a.shift_group_for_atom(hs[1])
                );
            }
        }
        assert_eq!(c7_count, 1);
        assert_eq!(ethano_count, 4);
    }

    #[test]
    fn test_r7_topicity_edge_cases() {
        // All cases from R7 topicity edge-case suite: (smiles, CH2 atom indices, expected_equivalent, name)
        let cases: &[(&str, &[usize], bool, &str)] = &[
            ("OCC(O)CO", &[1, 4], false, "glycerol CH2 (prochiral C2)"),
            ("C1CC1C", &[0, 1], false, "methylcyclopropane ring CH2"),
            ("CC1CCCCC1", &[2, 6], false, "methylcyclohexane C2/C6"),
            ("CC1CCCCC1", &[3, 5], false, "methylcyclohexane C3/C5"),
            ("CC1CCCCC1", &[4], false, "methylcyclohexane C4"),
            (
                "OC(=O)CC(O)(CC(=O)O)C(=O)O",
                &[3, 6],
                false,
                "citric acid CH2",
            ),
            (
                "OCC1COCO1",
                &[1],
                false,
                "dioxolane-4-methanol exocyclic CH2",
            ),
            ("OCC1COCO1", &[3], false, "dioxolane-4-methanol ring C5 CH2"),
            (
                "OCC1COCO1",
                &[5],
                false,
                "dioxolane-4-methanol O-CH2-O (C2)",
            ),
            (
                "C[C@@H](O)C[C@@H](O)C",
                &[3],
                false,
                "meso-2,4-pentanediol CH2",
            ),
            (
                "C[C@@H](O)C[C@H](O)C",
                &[3],
                true,
                "(2R,4R)-2,4-pentanediol CH2 (C2 axis)",
            ),
            ("CCO", &[1], true, "ethanol"),
            ("CCOCC", &[1, 3], true, "diethyl ether"),
            ("CC(C)CC", &[3], true, "isopentane CH2"),
            ("C1CCCCC1", &[0, 1, 2], true, "cyclohexane"),
            (
                "CCC(O)CC",
                &[1, 4],
                false,
                "3-pentanol CH2 (prochiral C3, no stereocentre)",
            ),
            (
                "CCC(C)CC",
                &[1, 4],
                false,
                "3-methylpentane CH2 (prochiral C3)",
            ),
            (
                "CC(OCC)OCC",
                &[3, 6],
                false,
                "acetaldehyde diethyl acetal OCH2 (textbook, no stereocentre)",
            ),
            (
                "CCS(C)=O",
                &[1],
                false,
                "ethyl methyl sulfoxide CH2 (S stereocentre)",
            ),
            (
                "CC1(C)CC1",
                &[3, 4],
                true,
                "1,1-dimethylcyclopropane ring CH2",
            ),
            ("OCC1CC1", &[1], true, "cyclopropylmethanol exocyclic CH2"),
            (
                "OCC1CC1",
                &[3, 4],
                false,
                "cyclopropylmethanol ring CH2 (cis/trans to CH2OH)",
            ),
            ("OC1CCCCC1", &[2, 3, 4], false, "cyclohexanol ring CH2"),
            (
                "CC1CCCO1",
                &[2, 3, 4],
                false,
                "2-methyltetrahydrofuran ring CH2",
            ),
            ("C1CCOC1", &[0, 1], true, "THF"),
            ("O=C1CCCC1", &[2, 3], true, "cyclopentanone"),
            ("C1CC2CCC1C2", &[6], true, "norbornane C7 bridge CH2"),
            (
                "C1CC2CCC1C2",
                &[0, 1, 3, 4],
                false,
                "norbornane C2/C3 (exo/endo)",
            ),
            ("OCc1ccccc1", &[1], true, "benzyl alcohol"),
            ("CCC(C)=O", &[1], true, "2-butanone"),
            ("C1COCCO1", &[0], true, "1,4-dioxane"),
            (
                "CC(C)(C)C1CCC(O)CC1",
                &[5, 6, 9, 10],
                false,
                "4-tBu-cyclohexanol C2 (cis/trans OH)",
            ),
            (
                "C[S@@](=O)CC",
                &[3],
                false,
                "(R/S)-ethyl methyl sulfoxide, annotated",
            ),
            ("CCS(=O)c1ccccc1", &[1], false, "ethyl phenyl sulfoxide CH2"),
            (
                "CCP(C)(=O)c1ccccc1",
                &[1],
                false,
                "ethyl(methyl)phenylphosphine oxide CH2 (P stereocentre)",
            ),
            (
                "CC[N+](C)(Cc1ccccc1)c1ccccc1",
                &[1, 4],
                false,
                "chiral quaternary ammonium CH2",
            ),
            (
                "CCS(=O)CC",
                &[1, 4],
                false,
                "diethyl sulfoxide CH2 (prochiral S: diastereotopic)",
            ),
            (
                "C1CC2CCC1CC2",
                &[0, 1, 3, 4, 6, 7],
                true,
                "bicyclo[2.2.2]octane CH2",
            ),
            (
                "C1C2CC3CC1CC(C2)C3",
                &[0, 2, 4, 6, 8, 9],
                true,
                "adamantane CH2",
            ),
            ("C1C2CC1C2", &[0, 2, 4], true, "bicyclo[1.1.1]pentane CH2"),
            (
                "C1CC2CC1C2",
                &[5],
                false,
                "bicyclo[2.1.1]hexane one-C bridge (syn/anti to C2 vs C3 bridge differ)",
            ),
            (
                "O=C1CC2CCC1C2",
                &[7],
                false,
                "norcamphor C7 (bridges now differ)",
            ),
            (
                "C[C@H]1C[C@@H]1C",
                &[2],
                true,
                "trans-1,2-dimethylcyclopropane (C2 axis)",
            ),
            (
                "C[C@H]1C[C@H]1C",
                &[2],
                false,
                "cis-1,2-dimethylcyclopropane",
            ),
            (
                "CC1CC1C",
                &[2],
                false,
                "1,2-dimethylcyclopropane, no stereo (cis/trans unknown)",
            ),
            (
                "CCP(CC)c1ccccc1",
                &[1, 3],
                false,
                "diethylphenylphosphine CH2 (prochiral pyramidal P)",
            ),
            (
                "CCP(C)c1ccccc1",
                &[1],
                false,
                "ethylmethylphenylphosphine CH2 (P stereocentre)",
            ),
            ("CCP(CC)CC", &[1, 3, 5], true, "triethylphosphine (achiral)"),
            (
                "CCP(=O)(CC)CC",
                &[1, 4, 6],
                true,
                "triethylphosphine oxide (achiral)",
            ),
            ("CCNCC", &[1, 3], true, "diethylamine (N inverts)"),
            (
                "CCN(C)c1ccccc1",
                &[1],
                true,
                "N-ethyl-N-methylaniline (amine N inverts)",
            ),
            ("CCN(CC)CC", &[1, 3, 5], true, "triethylamine"),
            (
                "CC[S+](C)c1ccccc1",
                &[1],
                false,
                "ethylmethylphenylsulfonium CH2",
            ),
            (
                "CS(=O)OCC",
                &[4],
                false,
                "ethyl methanesulfinate OCH2 (S stereocentre)",
            ),
            ("CCS(=O)(=O)CC", &[1, 5], true, "diethyl sulfone"),
            ("O=S1(=O)CCCC1", &[3, 4], true, "sulfolane"),
            ("O=S1CCCC1", &[2, 3], false, "thiolane 1-oxide ring CH2"),
            (
                "O=S1CCCCC1",
                &[2, 3, 4],
                false,
                "thiane 1-oxide ring CH2 incl. C4",
            ),
            (
                "CC[N+](C)(C)c1ccccc1",
                &[1],
                true,
                "achiral quaternary ammonium",
            ),
            ("CC[N+](CC)(CC)CC", &[1], true, "tetraethylammonium"),
            (
                "CC(O)C(=O)OCC",
                &[6],
                false,
                "ethyl lactate OCH2 (remote stereocentre)",
            ),
            ("CCOC(C)=O", &[1], true, "ethyl acetate"),
            ("CCOC(=O)CC(=O)OCC", &[1, 5, 9], true, "diethyl malonate"),
            ("C1CCC12CCC2", &[0, 1, 2], true, "spiro[3.3]heptane"),
            ("C1CC2CCCC(C1)C2", &[8], true, "bicyclo[3.3.1]nonane C9"),
            (
                "C1CC2CCCC(C1)C2",
                &[0, 1, 3, 4, 5, 7],
                false,
                "bicyclo[3.3.1]nonane 3-C bridge CH2",
            ),
            (
                "C[C@H]1CCC[C@@H](C)C1",
                &[2, 7],
                false,
                "cis-1,3-dimethylcyclohexane C2 (meso)",
            ),
            (
                "CC12CCC(CC1)C2",
                &[2, 3, 5, 6],
                false,
                "1-methylnorbornane ethano CH2 (exo/endo)",
            ),
            ("CC12CCC(CC1)C2", &[7], true, "1-methylnorbornane C7"),
            ("CC1CC2CCC1C2", &[7], false, "2-methylnorbornane C7"),
            (
                "CC12CCC(C)(CC1)C2",
                &[8],
                true,
                "1,4-dimethylnorbornane C7 (C2v)",
            ),
            ("OC12CCC(CC1)C2", &[7], true, "norbornan-1-ol C7 (Cs)"),
            (
                "OC12CCC(CC2)CC1",
                &[2, 3, 5, 6, 7, 8],
                true,
                "bicyclo[2.2.2]octan-1-ol CH2 (C3v)",
            ),
            (
                "OC12CC3CC(CC(C3)C1)C2",
                &[2, 9, 10],
                true,
                "adamantan-1-ol proximal CH2 (on sigma_v C-C-C plane)",
            ),
            (
                "OC12CC3CC(CC(C3)C1)C2",
                &[4, 6, 8],
                false,
                "adamantan-1-ol distal CH2 (AB in lit.)",
            ),
            ("CC1(C)C2CCC1(C)C(=O)C2", &[4, 5, 10], false, "camphor CH2"),
        ];

        let mut misses = Vec::new();
        for &(smi, ats, exp, name) in cases {
            let mol = parse_smiles(smi).unwrap_or_else(|e| panic!("parse {name} ({smi}): {e:?}"));
            let sym = build_symmetry_constraint_map(&mol)
                .unwrap_or_else(|e| panic!("sym {name} ({smi}): {e:?}"));
            for &at in ats {
                let got = sym.has_equivalent_geminal_protons(at);
                if got != exp {
                    misses.push(format!(
                        "{name} ({smi}) atom {at} (H={}): got={got}, expected={exp}",
                        mol.total_hydrogens(at)
                    ));
                }
            }
        }
        assert!(
            misses.is_empty(),
            "expected 0 misses across {} entries, got {}:\n{}",
            cases.len(),
            misses.len(),
            misses.join("\n")
        );
    }

    #[test]
    fn test_w1br_extra_cage_invariance_and_stereocontrols() {
        // 1. Atom-ordering permutation invariance on adamantan-1-ol (proximal true, distal false).
        let base = parse_smiles("OC12CC3CC(CC(C3)C1)C2").expect("adamantan-1-ol");
        let n = base.atoms.len();
        let perm_rev: Vec<usize> = (0..n).rev().collect();
        let mut perm_swap_dist = (0..n).collect::<Vec<_>>();
        perm_swap_dist.swap(8, 9); // odd relative swap of distal vs proximal indices
        for perm in [perm_rev, perm_swap_dist] {
            let mut reindexed = Molecule::new();
            let mut new_atoms = vec![crate::octet_mol::Atom::new("C"); n];
            for (old_i, atom) in base.atoms.iter().enumerate() {
                new_atoms[perm[old_i]] = atom.clone();
            }
            for a in new_atoms {
                reindexed.add_atom(a);
            }
            for b in &base.bonds {
                reindexed.add_bond(perm[b.a], perm[b.b], b.kind);
            }
            let sym = build_symmetry_constraint_map(&reindexed).expect("permuted adamantan-1-ol");
            for &old_p in &[2usize, 9, 10] {
                assert!(
                    sym.has_equivalent_geminal_protons(perm[old_p]),
                    "permuted adamantan-1-ol proximal CH2 {old_p} must remain equivalent"
                );
            }
            for &old_d in &[4usize, 6, 8] {
                assert!(
                    !sym.has_equivalent_geminal_protons(perm[old_d]),
                    "permuted adamantan-1-ol distal CH2 {old_d} must remain diastereotopic"
                );
            }
        }

        // 2. Asymmetric substituted cages must remain diastereotopic on C7.
        for smi in ["CC12CCC(C(=O)C1)C2", "C[C@H](Cl)C12CCC(CC1)C2"] {
            let mol = parse_smiles(smi).expect(smi);
            let sym = build_symmetry_constraint_map(&mol).expect(smi);
            let c7 = (0..mol.atoms.len())
                .find(|&c| {
                    mol.atoms[c].z == 6
                        && mol.total_hydrogens(c) == 2
                        && mol
                            .covalent_neighbors(c)
                            .iter()
                            .filter(|&&(nb, _)| {
                                mol.atoms[nb].z == 6
                                    && mol
                                        .covalent_neighbors(nb)
                                        .iter()
                                        .filter(|&&(x, _)| mol.atoms[x].z != 1)
                                        .count()
                                        >= 3
                            })
                            .count()
                            == 2
                })
                .expect("C7 bridge CH2");
            assert!(
                !sym.has_equivalent_geminal_protons(c7),
                "{smi} C7 (atom {c7}) must be diastereotopic"
            );
        }

        // 3. Adamantane-1,3-diol: C2 (between two C-OH) and C6 (between two C-H) are equivalent;
        //    the 4 cross-bridges (between C-OH and C-H) are diastereotopic.
        let adiol = parse_smiles("OC12CC3(O)CC(CC(C3)C1)C2").expect("adamantane-1,3-diol");
        let sym_adiol = build_symmetry_constraint_map(&adiol).expect("adiol sym");
        let mut c_oo = 0usize;
        let mut c_hh = 0usize;
        let mut c_oh = 0usize;
        for c in 0..adiol.atoms.len() {
            if adiol.atoms[c].z != 6 || adiol.total_hydrogens(c) != 2 {
                continue;
            }
            let oh_nbs = adiol
                .covalent_neighbors(c)
                .into_iter()
                .filter(|&(nb, _)| {
                    adiol
                        .covalent_neighbors(nb)
                        .iter()
                        .any(|&(x, _)| adiol.atoms[x].z == 8)
                })
                .count();
            let got = sym_adiol.has_equivalent_geminal_protons(c);
            match oh_nbs {
                2 => {
                    c_oo += 1;
                    assert!(got, "adamantane-1,3-diol C2 atom {c} must be equivalent");
                }
                0 => {
                    c_hh += 1;
                    assert!(got, "adamantane-1,3-diol C6 atom {c} must be equivalent");
                }
                1 => {
                    c_oh += 1;
                    assert!(
                        !got,
                        "adamantane-1,3-diol cross CH2 atom {c} must be diastereotopic"
                    );
                }
                _ => unreachable!(),
            }
        }
        assert_eq!((c_oo, c_hh, c_oh), (1, 1, 4));
    }
}
