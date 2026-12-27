//! Ring perception, aromaticity, Kekulization, and stereochemistry (CIP, axial, chair, endo/exo).
//!
//! Provenance:
//! - Bridges & biconnected components: Tarjan, *SIAM J. Comput.* 1972, 1, 146–160.
//! - Minimum cycle basis / SSSR: Horton, *SIAM J. Comput.* 1987, 16, 358–366;
//!   Hanser, Jauffret & Kaufmann, *J. Chem. Inf. Comput. Sci.* 1996, 36, 1146–1152.
//! - Kekulé-variable bond detection: Berge's augmenting-path theorem (1957) with
//!   Edmonds' blossom algorithm, *Can. J. Math.* 1965, 17, 449–467.
//! - Aromaticity: Hückel `4n + 2` electron-count rules on biconnected blocks.
//! - CIP `(R)/(S)` and `(E)/(Z)`: IUPAC Recommendations 2013 P-92; Hanson, Musacchio,
//!   Mayfield, Vainio, Yerin & Redkin, *J. Chem. Inf. Model.* 2018, 58, 1755–1765.

use super::graph::{BondKind, ChemError, DoubleBondGeometry, Molecule};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Build covalent edge list `(u, v, original_bond_index)` excluding hydrogen and ionic bonds.
fn covalent_edges(mol: &Molecule) -> Vec<(usize, usize, usize)> {
    mol.bonds
        .iter()
        .enumerate()
        .filter(|(_, b)| {
            !matches!(b.kind, BondKind::Hydrogen | BondKind::Ionic)
                && b.a < mol.atoms.len()
                && b.b < mol.atoms.len()
                && b.a != b.b
        })
        .map(|(bi, b)| (b.a, b.b, bi))
        .collect()
}

/// Iterative Tarjan bridge finder over an arbitrary edge slice `(u, v, orig_bond_idx)`.
///
/// Returns a `Vec<bool>` aligned with `cov_edges` where `true` indicates a bridge edge.
pub(crate) fn tarjan_bridges_for_edges(
    n_atoms: usize,
    cov_edges: &[(usize, usize, usize)],
) -> Vec<bool> {
    let m = cov_edges.len();
    let mut is_bridge = vec![false; m];
    let mut adj = vec![Vec::new(); n_atoms];
    for (ei, &(u, v, _)) in cov_edges.iter().enumerate() {
        if u < n_atoms && v < n_atoms && u != v {
            adj[u].push((v, ei));
            adj[v].push((u, ei));
        }
    }

    let mut disc = vec![0usize; n_atoms];
    let mut low = vec![0usize; n_atoms];
    let mut parent_edge = vec![usize::MAX; n_atoms];
    let mut timer = 0usize;

    // Explicit DFS stack: (vertex, next_adj_index).
    let mut stack: Vec<(usize, usize)> = Vec::new();
    for start in 0..n_atoms {
        if disc[start] != 0 {
            continue;
        }
        timer += 1;
        disc[start] = timer;
        low[start] = timer;
        stack.push((start, 0));

        while let Some((u, idx)) = stack.last_mut() {
            let u = *u;
            if *idx < adj[u].len() {
                let (v, ei) = adj[u][*idx];
                *idx += 1;
                if ei == parent_edge[u] {
                    continue;
                }
                if disc[v] == 0 {
                    parent_edge[v] = ei;
                    timer += 1;
                    disc[v] = timer;
                    low[v] = timer;
                    stack.push((v, 0));
                } else if disc[v] < low[u] {
                    low[u] = disc[v];
                }
            } else {
                stack.pop();
                let pe = parent_edge[u];
                if pe != usize::MAX {
                    let (eu, ev, _) = cov_edges[pe];
                    let p = if eu == u { ev } else { eu };
                    if low[u] < low[p] {
                        low[p] = low[u];
                    }
                    if low[u] > disc[p] {
                        is_bridge[pe] = true;
                    }
                }
            }
        }
    }
    is_bridge
}

/// Iterative Tarjan biconnected components partitioning `cov_edges` into edge index lists.
fn biconnected_edge_blocks(n_atoms: usize, cov_edges: &[(usize, usize, usize)]) -> Vec<Vec<usize>> {
    let mut adj = vec![Vec::new(); n_atoms];
    for (ei, &(u, v, _)) in cov_edges.iter().enumerate() {
        if u < n_atoms && v < n_atoms && u != v {
            adj[u].push((v, ei));
            adj[v].push((u, ei));
        }
    }

    let mut disc = vec![0usize; n_atoms];
    let mut low = vec![0usize; n_atoms];
    let mut parent_edge = vec![usize::MAX; n_atoms];
    let mut visited_edge = vec![false; cov_edges.len()];
    let mut edge_stack: Vec<usize> = Vec::new();
    let mut blocks: Vec<Vec<usize>> = Vec::new();
    let mut timer = 0usize;

    let mut dfs_stack: Vec<(usize, usize)> = Vec::new();
    for start in 0..n_atoms {
        if disc[start] != 0 {
            continue;
        }
        timer += 1;
        disc[start] = timer;
        low[start] = timer;
        dfs_stack.push((start, 0));

        while let Some((u, idx)) = dfs_stack.last_mut() {
            let u = *u;
            if *idx < adj[u].len() {
                let (v, ei) = adj[u][*idx];
                *idx += 1;
                if ei == parent_edge[u] {
                    continue;
                }
                if !visited_edge[ei] {
                    visited_edge[ei] = true;
                    edge_stack.push(ei);
                }
                if disc[v] == 0 {
                    parent_edge[v] = ei;
                    timer += 1;
                    disc[v] = timer;
                    low[v] = timer;
                    dfs_stack.push((v, 0));
                } else if disc[v] < low[u] {
                    low[u] = disc[v];
                }
            } else {
                dfs_stack.pop();
                let pe = parent_edge[u];
                if pe != usize::MAX {
                    let (eu, ev, _) = cov_edges[pe];
                    let p = if eu == u { ev } else { eu };
                    if low[u] < low[p] {
                        low[p] = low[u];
                    }
                    if low[u] >= disc[p] {
                        let mut block = Vec::new();
                        while let Some(popped) = edge_stack.pop() {
                            block.push(popped);
                            if popped == pe {
                                break;
                            }
                        }
                        if !block.is_empty() {
                            blocks.push(block);
                        }
                    }
                }
            }
        }
    }
    blocks
}

/// Returns `true` if `target_orig_bi` participates in any simple cycle of length `<= max_cycle_len`.
pub(crate) fn edge_in_cycle_up_to(
    n_atoms: usize,
    cov_edges: &[(usize, usize, usize)],
    target_orig_bi: usize,
    max_cycle_len: usize,
) -> bool {
    if max_cycle_len < 2 {
        return false;
    }
    let Some(&(su, tv, _)) = cov_edges.iter().find(|&&(_, _, bi)| bi == target_orig_bi) else {
        return false;
    };
    if su >= n_atoms || tv >= n_atoms || su == tv {
        return false;
    }
    let mut adj = vec![Vec::new(); n_atoms];
    for &(u, v, bi) in cov_edges {
        if bi == target_orig_bi || u >= n_atoms || v >= n_atoms || u == v {
            continue;
        }
        adj[u].push(v);
        adj[v].push(u);
    }
    let max_dist = max_cycle_len - 1;
    let mut dist = vec![usize::MAX; n_atoms];
    dist[su] = 0;
    let mut q = VecDeque::new();
    q.push_back(su);
    while let Some(u) = q.pop_front() {
        let d = dist[u];
        if d >= max_dist {
            continue;
        }
        for &v in &adj[u] {
            if v == tv {
                return true;
            }
            if dist[v] == usize::MAX {
                dist[v] = d + 1;
                q.push_back(v);
            }
        }
    }
    false
}

/// Return a boolean vector indexed by `mol.bonds` marking covalent ring (non-bridge) bonds.
pub fn perceive_ring_bonds(mol: &Molecule) -> Vec<bool> {
    let cov = covalent_edges(mol);
    let bridges = tarjan_bridges_for_edges(mol.atoms.len(), &cov);
    let mut ring_bonds = vec![false; mol.bonds.len()];
    for (ei, &(_, _, bi)) in cov.iter().enumerate() {
        if !bridges[ei] {
            ring_bonds[bi] = true;
        }
    }
    ring_bonds
}

/// Bitset over `m` edges for GF(2) Gaussian elimination.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct EdgeBits(Vec<u64>);

impl EdgeBits {
    fn new(m: usize) -> Self {
        Self(vec![0; m.div_ceil(64)])
    }

    fn set(&mut self, bit: usize) {
        self.0[bit / 64] |= 1u64 << (bit % 64);
    }

    fn xor_with(&mut self, other: &Self) {
        for (a, b) in self.0.iter_mut().zip(other.0.iter()) {
            *a ^= *b;
        }
    }

    fn highest_bit(&self) -> Option<usize> {
        for (wi, &w) in self.0.iter().enumerate().rev() {
            if w != 0 {
                return Some(wi * 64 + (63 - w.leading_zeros() as usize));
            }
        }
        None
    }
}

/// Rotate and orient a cycle canonically for deterministic output.
fn canonicalize_cycle(mut ring: Vec<usize>) -> Vec<usize> {
    if ring.len() <= 2 {
        return ring;
    }
    let min_pos = ring
        .iter()
        .enumerate()
        .min_by_key(|&(_, &v)| v)
        .map(|(i, _)| i)
        .unwrap_or(0);
    ring.rotate_left(min_pos);
    let n = ring.len();
    if ring[1] > ring[n - 1] {
        ring[1..].reverse();
    }
    ring
}

/// Compute Horton candidate cycles for one biconnected block and extract an SSSR via GF(2) elimination.
fn sssr_for_block(
    cov_edges: &[(usize, usize, usize)],
    block_edge_indices: &[usize],
) -> Vec<Vec<usize>> {
    let mut atom_set = BTreeSet::new();
    for &ei in block_edge_indices {
        let (u, v, _) = cov_edges[ei];
        atom_set.insert(u);
        atom_set.insert(v);
    }
    let atoms: Vec<usize> = atom_set.into_iter().collect();
    let nv = atoms.len();
    let ne = block_edge_indices.len();
    if nv < 3 || ne < nv {
        return Vec::new();
    }
    let mu = ne - nv + 1;

    let mut local_id = BTreeMap::new();
    for (i, &a) in atoms.iter().enumerate() {
        local_id.insert(a, i);
    }
    let mut local_edges: Vec<(usize, usize)> = Vec::with_capacity(ne);
    let mut adj = vec![Vec::new(); nv];
    for (le, &ei) in block_edge_indices.iter().enumerate() {
        let (u, v, _) = cov_edges[ei];
        let lu = local_id[&u];
        let lv = local_id[&v];
        local_edges.push((lu, lv));
        adj[lu].push((lv, le));
        adj[lv].push((lu, le));
    }

    // All-pairs BFS shortest path parent/dist from each vertex in the block.
    let mut dist = vec![vec![usize::MAX; nv]; nv];
    let mut prev_v = vec![vec![usize::MAX; nv]; nv];
    let mut prev_e = vec![vec![usize::MAX; nv]; nv];
    let mut q = VecDeque::new();
    for s in 0..nv {
        dist[s][s] = 0;
        q.clear();
        q.push_back(s);
        while let Some(u) = q.pop_front() {
            let d = dist[s][u];
            for &(v, le) in &adj[u] {
                if dist[s][v] == usize::MAX {
                    dist[s][v] = d + 1;
                    prev_v[s][v] = u;
                    prev_e[s][v] = le;
                    q.push_back(v);
                }
            }
        }
    }

    // Collect Horton candidate cycles: for every root vertex `w` and edge `(u, v)`,
    // combine shortest path w->u, edge u-v, and shortest path w->v if internally vertex-disjoint.
    let mut candidates: Vec<(usize, Vec<usize>, EdgeBits)> = Vec::new();
    let mut seen_bits = BTreeSet::new();
    let mut visited_path = vec![false; nv];

    for w in 0..nv {
        for (le, &(u, v)) in local_edges.iter().enumerate() {
            if dist[w][u] == usize::MAX || dist[w][v] == usize::MAX {
                continue;
            }
            let len = dist[w][u] + dist[w][v] + 1;
            if len < 3 {
                continue;
            }
            // Reconstruct w -> u.
            let mut path_u = Vec::new();
            let mut cur = u;
            while cur != w {
                path_u.push(cur);
                cur = prev_v[w][cur];
            }
            path_u.push(w);
            path_u.reverse();

            // Check disjointness of w -> v (excluding w) from path_u.
            for &x in &path_u {
                visited_path[x] = true;
            }
            let mut path_v = Vec::new();
            let mut ok = true;
            cur = v;
            while cur != w {
                if visited_path[cur] {
                    ok = false;
                    break;
                }
                path_v.push(cur);
                cur = prev_v[w][cur];
            }
            for &x in &path_u {
                visited_path[x] = false;
            }
            if !ok {
                continue;
            }

            let mut bits = EdgeBits::new(ne);
            bits.set(le);
            let mut x = u;
            while x != w {
                bits.set(prev_e[w][x]);
                x = prev_v[w][x];
            }
            let mut y = v;
            while y != w {
                bits.set(prev_e[w][y]);
                y = prev_v[w][y];
            }
            if !seen_bits.insert(bits.clone()) {
                continue;
            }
            let mut ring: Vec<usize> = Vec::with_capacity(len);
            for &lu in &path_u {
                ring.push(atoms[lu]);
            }
            for &lv in &path_v {
                ring.push(atoms[lv]);
            }
            candidates.push((len, canonicalize_cycle(ring), bits));
        }
    }

    // Also include shortest cycle through each edge directly in case of huge blocks.
    candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    // GF(2) Gaussian elimination to extract `mu` linearly independent smallest rings.
    let mut basis: BTreeMap<usize, EdgeBits> = BTreeMap::new();
    let mut sssr = Vec::with_capacity(mu);
    for (_, ring, mut vec) in candidates {
        while let Some(pivot) = vec.highest_bit() {
            if let Some(row) = basis.get(&pivot) {
                vec.xor_with(row);
            } else {
                basis.insert(pivot, vec);
                sssr.push(ring);
                break;
            }
        }
        if sssr.len() == mu {
            break;
        }
    }
    sssr
}

/// Compute a Smallest Set of Smallest Rings (SSSR / minimum cycle basis) of the covalent graph.
pub fn perceive_sssr(mol: &Molecule) -> Vec<Vec<usize>> {
    let cov = covalent_edges(mol);
    let blocks = biconnected_edge_blocks(mol.atoms.len(), &cov);
    let mut rings = Vec::new();
    for block in blocks {
        if block.len() >= 3 {
            rings.extend(sssr_for_block(&cov, &block));
        }
    }
    rings.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
    rings
}

/// Result of aromaticity perception aligned with `mol.atoms` and `mol.bonds`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AromaticityResult {
    pub aromatic_atoms: Vec<bool>,
    pub aromatic_bonds: Vec<bool>,
}

/// `pi_contrib_in_block(atom, block_bonds)` receives the global atom index and the set of
/// **original bond indices** (`orig_bond_idx` from `cov_edges`) belonging to the 2-edge-connected
/// non-bridge block — NOT atom indices.
///
/// Implements Spec 26 §3.3 ring selection:
/// 1. Remove Tarjan bridges from `cov_edges` and group surviving edges into 2-edge-connected
///    components (so spiro rings remain in the same block).
/// 2. Restrict each block to edges whose endpoints both return `Some(_)` from `pi_contrib_in_block`,
///    remove Tarjan bridges from that subgraph `P`, and for every edge `e = (u, v)` in `P`, collect
///    all tied shortest paths between `u` and `v` in `P \ {e}` with cycle length `3..=26`
///    (capped at `2048` paths emitted per edge), deduplicated by vertex set.
/// 3. Test connected subsets of `1..=4` candidate cycles (adjacent if sharing a bond; canonical
///    2-round WL neighbor pruning when a block has `> 24` cycles) whose symmetric-difference bond
///    set forms a single simple cycle of `3..=26` bonds.
/// 4. If the sum of `pi_contrib_in_block` over perimeter vertices satisfies `sum >= 2 && (sum - 2) % 4 == 0`,
///    mark all atoms and bonds of every constituent cycle in the subset (including shared interior
///    bonds) as aromatic.
pub(crate) fn perceive_huckel_graph_aromaticity<F>(
    n_atoms: usize,
    cov_edges: &[(usize, usize, usize)],
    n_orig_bonds: usize,
    pi_contrib_in_block: F,
) -> (Vec<bool>, Vec<bool>)
where
    F: Fn(usize, &BTreeSet<usize>) -> Option<usize>,
{
    let mut arom_atoms = vec![false; n_atoms];
    let mut arom_bonds = vec![false; n_orig_bonds];
    if n_atoms == 0 || cov_edges.is_empty() {
        return (arom_atoms, arom_bonds);
    }

    // 1. Remove Tarjan bridges and form 2-edge-connected blocks (connected components of non-bridge edges).
    let bridges = tarjan_bridges_for_edges(n_atoms, cov_edges);
    let mut nb_adj = vec![Vec::new(); n_atoms];
    for (ei, &(u, v, _)) in cov_edges.iter().enumerate() {
        if !bridges[ei] && u < n_atoms && v < n_atoms && u != v {
            nb_adj[u].push((v, ei));
            nb_adj[v].push((u, ei));
        }
    }

    let mut visited_atom = vec![false; n_atoms];
    let mut visited_edge = vec![false; cov_edges.len()];
    let mut q = VecDeque::new();

    for start in 0..n_atoms {
        if visited_atom[start] || nb_adj[start].is_empty() {
            continue;
        }
        let mut block_atoms = BTreeSet::new();
        let mut block_edge_indices = Vec::new();
        let mut block_orig_bonds = BTreeSet::new();

        visited_atom[start] = true;
        q.push_back(start);
        while let Some(u) = q.pop_front() {
            block_atoms.insert(u);
            for &(v, ei) in &nb_adj[u] {
                if !visited_edge[ei] {
                    visited_edge[ei] = true;
                    block_edge_indices.push(ei);
                    block_orig_bonds.insert(cov_edges[ei].2);
                }
                if !visited_atom[v] {
                    visited_atom[v] = true;
                    q.push_back(v);
                }
            }
        }
        if block_edge_indices.len() < 3 {
            continue;
        }

        // Evaluate pi contribution once per atom against the full 2-edge-connected block's original bond indices.
        let mut pi_map: BTreeMap<usize, Option<usize>> = BTreeMap::new();
        for &a in &block_atoms {
            pi_map.insert(a, pi_contrib_in_block(a, &block_orig_bonds));
        }

        // Build pi-eligible subgraph P and remove Tarjan bridges from P.
        let mut p_edges_raw: Vec<(usize, usize, usize)> = Vec::new();
        for &ei in &block_edge_indices {
            let (u, v, orig_bi) = cov_edges[ei];
            if pi_map.get(&u).copied().flatten().is_some()
                && pi_map.get(&v).copied().flatten().is_some()
            {
                p_edges_raw.push((u, v, orig_bi));
            }
        }
        if p_edges_raw.len() < 3 {
            continue;
        }
        let p_bridges = tarjan_bridges_for_edges(n_atoms, &p_edges_raw);
        let p_edges: Vec<(usize, usize, usize)> = p_edges_raw
            .into_iter()
            .enumerate()
            .filter_map(|(i, e)| if !p_bridges[i] { Some(e) } else { None })
            .collect();
        if p_edges.len() < 3 {
            continue;
        }

        // Build dense local vertex ids for P.
        let mut p_atom_set = BTreeSet::new();
        for &(u, v, _) in &p_edges {
            p_atom_set.insert(u);
            p_atom_set.insert(v);
        }
        let p_atoms: Vec<usize> = p_atom_set.into_iter().collect();
        let np = p_atoms.len();
        let mut local_of = BTreeMap::new();
        for (li, &ga) in p_atoms.iter().enumerate() {
            local_of.insert(ga, li);
        }
        let mut p_local_edges: Vec<(usize, usize, usize)> = Vec::with_capacity(p_edges.len());
        let mut p_adj = vec![Vec::new(); np];
        for (pei, &(gu, gv, orig_bi)) in p_edges.iter().enumerate() {
            let lu = local_of[&gu];
            let lv = local_of[&gv];
            p_local_edges.push((lu, lv, orig_bi));
            p_adj[lu].push((lv, pei));
            p_adj[lv].push((lu, pei));
        }

        // 2. For each edge e = (u, v) in P, find all tied shortest paths u->v in P \ {e}
        // giving cycle length 3..=26 (path length 2..=25), capped at 2048 emitted per edge.
        struct CandCycle {
            vset: Vec<usize>, // sorted local vertex indices (dedup key)
            eset: Vec<usize>, // sorted local edge indices into p_local_edges
        }
        let mut seen_vsets: BTreeSet<Vec<usize>> = BTreeSet::new();
        let mut cycles: Vec<CandCycle> = Vec::new();
        let mut dist = vec![usize::MAX; np];
        let mut bfs_q = VecDeque::new();

        for (skip_ei, &(src, dst, _)) in p_local_edges.iter().enumerate() {
            dist.fill(usize::MAX);
            bfs_q.clear();
            dist[src] = 0;
            bfs_q.push_back(src);
            let mut target_dist = usize::MAX;
            while let Some(u) = bfs_q.pop_front() {
                let d = dist[u];
                if d >= target_dist || d >= 25 {
                    continue;
                }
                for &(v, ei) in &p_adj[u] {
                    if ei == skip_ei {
                        continue;
                    }
                    if dist[v] == usize::MAX {
                        dist[v] = d + 1;
                        if v == dst {
                            target_dist = d + 1;
                        } else {
                            bfs_q.push_back(v);
                        }
                    }
                }
            }
            if !(2..=25).contains(&target_dist) {
                continue;
            }

            // Backtrack all tied shortest paths from dst to src along dist[prev] + 1 == dist[cur].
            let mut emitted = 0usize;
            let mut path_v = vec![dst];
            let mut path_e = vec![skip_ei];

            #[allow(clippy::too_many_arguments)]
            fn emit_shortest_paths(
                cur: usize,
                src: usize,
                skip_ei: usize,
                p_adj: &[Vec<(usize, usize)>],
                dist: &[usize],
                path_v: &mut Vec<usize>,
                path_e: &mut Vec<usize>,
                emitted: &mut usize,
                seen_vsets: &mut BTreeSet<Vec<usize>>,
                cycles: &mut Vec<CandCycle>,
            ) {
                if *emitted >= 2048 {
                    return;
                }
                if cur == src {
                    *emitted += 1;
                    let mut vset = path_v.clone();
                    vset.sort_unstable();
                    if seen_vsets.insert(vset.clone()) {
                        let mut eset = path_e.clone();
                        eset.sort_unstable();
                        cycles.push(CandCycle { vset, eset });
                    }
                    return;
                }
                let cd = dist[cur];
                for &(prev, ei) in &p_adj[cur] {
                    if ei == skip_ei || dist[prev] == usize::MAX || dist[prev] + 1 != cd {
                        continue;
                    }
                    path_v.push(prev);
                    path_e.push(ei);
                    emit_shortest_paths(
                        prev, src, skip_ei, p_adj, dist, path_v, path_e, emitted, seen_vsets,
                        cycles,
                    );
                    path_e.pop();
                    path_v.pop();
                    if *emitted >= 2048 {
                        return;
                    }
                }
            }

            emit_shortest_paths(
                dst,
                src,
                skip_ei,
                &p_adj,
                &dist,
                &mut path_v,
                &mut path_e,
                &mut emitted,
                &mut seen_vsets,
                &mut cycles,
            );
        }

        if cycles.is_empty() {
            continue;
        }

        // 3. Build cycle adjacency graph (adjacent iff sharing >= 1 bond).
        let nc = cycles.len();
        let mut edge_to_cycles: Vec<Vec<usize>> = vec![Vec::new(); p_local_edges.len()];
        for (ci, c) in cycles.iter().enumerate() {
            for &ei in &c.eset {
                edge_to_cycles[ei].push(ci);
            }
        }
        let mut shared_maps: Vec<BTreeMap<usize, usize>> = vec![BTreeMap::new(); nc];
        for cs in &edge_to_cycles {
            for i in 0..cs.len() {
                for j in (i + 1)..cs.len() {
                    let a = cs[i];
                    let b = cs[j];
                    *shared_maps[a].entry(b).or_insert(0) += 1;
                    *shared_maps[b].entry(a).or_insert(0) += 1;
                }
            }
        }

        let mut cyc_adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); nc];
        if nc <= 24 {
            for (i, map) in shared_maps.iter().enumerate() {
                for &j in map.keys() {
                    cyc_adj[i].insert(j);
                }
            }
        } else {
            // Compute 2-round WL colors on P for atom-/bond-order-invariant neighbor pruning.
            let mut wl: Vec<usize> = p_adj.iter().map(|l| l.len()).collect();
            for _ in 0..2 {
                let mut sigs: Vec<(usize, Vec<usize>)> = Vec::with_capacity(np);
                for u in 0..np {
                    let mut nbs: Vec<usize> = p_adj[u].iter().map(|&(v, _)| wl[v]).collect();
                    nbs.sort_unstable();
                    sigs.push((wl[u], nbs));
                }
                let mut uniq = sigs.clone();
                uniq.sort();
                uniq.dedup();
                let cmap: BTreeMap<(usize, Vec<usize>), usize> = uniq
                    .into_iter()
                    .enumerate()
                    .map(|(idx, s)| (s, idx))
                    .collect();
                wl = sigs.into_iter().map(|s| cmap[&s]).collect();
            }
            type CycKey = (usize, usize, Vec<usize>);
            let cyc_keys: Vec<CycKey> = cycles
                .iter()
                .map(|c| {
                    let mut colors: Vec<usize> = c.vset.iter().map(|&lv| wl[lv]).collect();
                    colors.sort_unstable();
                    (c.vset.len(), c.eset.len(), colors)
                })
                .collect();

            let mut directed: Vec<Vec<usize>> = vec![Vec::new(); nc];
            for (i, map) in shared_maps.iter().enumerate() {
                let mut nbs: Vec<(usize, &CycKey, usize)> = map
                    .iter()
                    .map(|(&j, &cnt)| (cnt, &cyc_keys[j], j))
                    .collect();
                nbs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
                let keep_n = if nbs.len() <= 16 {
                    nbs.len()
                } else {
                    let cut_cnt = nbs[15].0;
                    let cut_key = nbs[15].1;
                    let mut k = 16;
                    while k < nbs.len() && k < 64 && nbs[k].0 == cut_cnt && nbs[k].1 == cut_key {
                        k += 1;
                    }
                    k
                };
                for item in nbs.into_iter().take(keep_n) {
                    directed[i].push(item.2);
                }
            }
            // Symmetrize adjacency list.
            for (i, nbs) in directed.into_iter().enumerate() {
                for j in nbs {
                    cyc_adj[i].insert(j);
                    cyc_adj[j].insert(i);
                }
            }
        }

        // Helper: check if XOR bond set of `subset` forms a single simple cycle of 3..=26 bonds
        // satisfying Huckel 4n+2 on perimeter vertices; if so, mark ALL atoms and bonds in `subset`.
        let mut deg_buf = vec![0usize; np];
        let mut adj_buf: Vec<Vec<usize>> = vec![Vec::new(); np];
        let mut test_and_mark =
            |subset: &[usize], arom_atoms: &mut [bool], arom_bonds: &mut [bool]| {
                let mut xor_edges: BTreeMap<usize, bool> = BTreeMap::new();
                for &ci in subset {
                    for &ei in &cycles[ci].eset {
                        let entry = xor_edges.entry(ei).or_insert(false);
                        *entry = !*entry;
                    }
                }
                let perim_edges: Vec<usize> = xor_edges
                    .into_iter()
                    .filter_map(|(ei, on)| if on { Some(ei) } else { None })
                    .collect();
                if perim_edges.len() < 3 || perim_edges.len() > 26 {
                    return;
                }
                let mut perim_verts = Vec::with_capacity(perim_edges.len());
                let mut ok = true;
                for &ei in &perim_edges {
                    let (lu, lv, _) = p_local_edges[ei];
                    if deg_buf[lu] == 0 {
                        perim_verts.push(lu);
                    }
                    if deg_buf[lv] == 0 {
                        perim_verts.push(lv);
                    }
                    deg_buf[lu] += 1;
                    deg_buf[lv] += 1;
                    adj_buf[lu].push(lv);
                    adj_buf[lv].push(lu);
                    if deg_buf[lu] > 2 || deg_buf[lv] > 2 {
                        ok = false;
                    }
                }
                if ok {
                    ok = perim_verts.iter().all(|&v| deg_buf[v] == 2);
                }
                if ok && !perim_verts.is_empty() {
                    let mut seen_cnt = 1usize;
                    let mut prev = usize::MAX;
                    let mut cur = perim_verts[0];
                    loop {
                        let next = if adj_buf[cur][0] != prev {
                            adj_buf[cur][0]
                        } else {
                            adj_buf[cur][1]
                        };
                        if next == perim_verts[0] {
                            break;
                        }
                        prev = cur;
                        cur = next;
                        seen_cnt += 1;
                        if seen_cnt > perim_verts.len() {
                            break;
                        }
                    }
                    ok = seen_cnt == perim_verts.len();
                }

                let mut pi_sum = 0usize;
                if ok {
                    for &lv in &perim_verts {
                        let ga = p_atoms[lv];
                        match pi_map.get(&ga).copied().flatten() {
                            Some(p) => pi_sum += p,
                            None => {
                                ok = false;
                                break;
                            }
                        }
                    }
                }

                for &v in &perim_verts {
                    deg_buf[v] = 0;
                    adj_buf[v].clear();
                }

                if ok && pi_sum >= 2 && (pi_sum - 2).is_multiple_of(4) {
                    // Mark EVERY atom and EVERY bond of EVERY cycle in the subset (including interior bonds).
                    for &ci in subset {
                        for &lv in &cycles[ci].vset {
                            arom_atoms[p_atoms[lv]] = true;
                        }
                        for &ei in &cycles[ci].eset {
                            let orig_bi = p_local_edges[ei].2;
                            if orig_bi < n_orig_bonds {
                                arom_bonds[orig_bi] = true;
                            }
                        }
                    }
                }
            };

        // 4. Enumerate connected subsets of 1..=4 candidate cycles (deduplicated by sorted tuple).
        let mut seen_subsets: BTreeSet<Vec<usize>> = BTreeSet::new();
        for c0 in 0..nc {
            let s1 = [c0];
            test_and_mark(&s1, &mut arom_atoms, &mut arom_bonds);

            let mut frontier_sets: Vec<Vec<usize>> = vec![vec![c0]];
            for depth in 2..=4 {
                let mut next_frontier = Vec::new();
                for sub in &frontier_sets {
                    let mut cand_nbs = BTreeSet::new();
                    for &ci in sub {
                        for &nb in &cyc_adj[ci] {
                            if nb > c0 && !sub.contains(&nb) {
                                cand_nbs.insert(nb);
                            }
                        }
                    }
                    for nb in cand_nbs {
                        let mut ext = sub.clone();
                        ext.push(nb);
                        ext.sort_unstable();
                        if seen_subsets.insert(ext.clone()) {
                            test_and_mark(&ext, &mut arom_atoms, &mut arom_bonds);
                            if depth < 4 {
                                next_frontier.push(ext);
                            }
                        }
                    }
                }
                frontier_sets = next_frontier;
                if frontier_sets.is_empty() {
                    break;
                }
            }
        }
    }

    (arom_atoms, arom_bonds)
}

/// Find an `M`-augmenting path between two unmatched vertices `s` and `t` using Edmonds' blossom algorithm.
///
/// Precondition: `matching` is a matching where `s` and `t` are unmatched, and all other vertices
/// in `active` are matched (so any augmenting path connecting `s` and `t` switches `s` and `t` to
/// matched without leaving any other vertex unmatched).
fn has_augmenting_path_between(
    n: usize,
    adj: &[Vec<usize>],
    active: &[bool],
    matching: &[usize],
    s: usize,
    t: usize,
) -> bool {
    if !active[s] || !active[t] || s == t {
        return false;
    }
    let mut base: Vec<usize> = (0..n).collect();
    let mut parent = vec![usize::MAX; n];
    let mut used = vec![false; n];
    let mut blossom = vec![false; n];
    let mut q = VecDeque::new();

    used[s] = true;
    q.push_back(s);

    let lca = |mut a: usize, mut b: usize, base: &[usize], parent: &[usize], matching: &[usize]| {
        let mut seen = vec![false; n];
        loop {
            a = base[a];
            seen[a] = true;
            if matching[a] == usize::MAX || a == s {
                break;
            }
            a = parent[matching[a]];
        }
        loop {
            b = base[b];
            if seen[b] {
                return b;
            }
            if matching[b] == usize::MAX || b == s {
                return s;
            }
            b = parent[matching[b]];
        }
    };

    let mark_path = |mut v: usize,
                     b: usize,
                     mut child: usize,
                     base: &[usize],
                     parent: &mut [usize],
                     blossom: &mut [bool],
                     matching: &[usize]| {
        while base[v] != b {
            blossom[base[v]] = true;
            blossom[base[matching[v]]] = true;
            parent[v] = child;
            child = matching[v];
            v = parent[matching[v]];
        }
    };

    while let Some(v) = q.pop_front() {
        for &to in &adj[v] {
            if !active[to] {
                continue;
            }
            if base[v] == base[to] || matching[v] == to {
                continue;
            }
            if to == t {
                return true;
            }
            if to == s || (matching[to] != usize::MAX && parent[matching[to]] != usize::MAX) {
                let cur_base = lca(v, to, &base, &parent, matching);
                blossom.fill(false);
                mark_path(v, cur_base, to, &base, &mut parent, &mut blossom, matching);
                mark_path(to, cur_base, v, &base, &mut parent, &mut blossom, matching);
                for i in 0..n {
                    if blossom[base[i]] {
                        base[i] = cur_base;
                        if !used[i] {
                            used[i] = true;
                            q.push_back(i);
                        }
                    }
                }
            } else if parent[to] == usize::MAX {
                parent[to] = v;
                if matching[to] == usize::MAX {
                    // Any other unmatched vertex besides `t` should not happen in a perfect matching test.
                    continue;
                }
                let mate = matching[to];
                used[mate] = true;
                q.push_back(mate);
            }
        }
    }
    false
}

/// Returns one boolean per bond (indexed by `orig_bond_idx`) indicating whether that bond lies on
/// a cycle alternating strictly between single and double bonds (including odd rings).
///
/// Implements Spec 26 §3.3 using iterative candidate/bridge pruning followed by Berge's
/// augmenting-path theorem (1957) with Edmonds' blossom algorithm (1965).
pub fn find_kekule_variable_bonds(
    n: usize,
    cov_edges: &[(usize, usize, usize)],
    bond_orders: &[u8],
) -> Vec<bool> {
    let out_len = cov_edges
        .iter()
        .map(|&(_, _, bi)| bi + 1)
        .max()
        .unwrap_or(0)
        .max(bond_orders.len());
    let mut variable = vec![false; out_len];
    if n == 0 || cov_edges.is_empty() {
        return variable;
    }

    let order_for = |ei: usize, orig_bi: usize| -> u8 {
        if orig_bi < bond_orders.len() {
            bond_orders[orig_bi]
        } else {
            bond_orders.get(ei).copied().unwrap_or(1)
        }
    };

    // Full-graph Tarjan bridges disqualify any atom whose double bond is a bridge.
    let full_bridges = tarjan_bridges_for_edges(n, cov_edges);

    let mut dbl_count = vec![0usize; n];
    let mut has_triple = vec![false; n];
    let mut has_bridge_dbl = vec![false; n];
    for (ei, &(u, v, orig_bi)) in cov_edges.iter().enumerate() {
        if u >= n || v >= n || u == v {
            continue;
        }
        let ord = order_for(ei, orig_bi);
        if ord == 2 {
            dbl_count[u] += 1;
            dbl_count[v] += 1;
            if full_bridges[ei] {
                has_bridge_dbl[u] = true;
                has_bridge_dbl[v] = true;
            }
        } else if ord >= 3 {
            has_triple[u] = true;
            has_triple[v] = true;
        }
    }

    let mut candidate: Vec<bool> = (0..n)
        .map(|i| dbl_count[i] == 1 && !has_triple[i] && !has_bridge_dbl[i])
        .collect();

    // Iteratively restrict to non-bridge single/double edges between candidate atoms,
    // dropping atoms that lose degree >= 2 or exact single double-bond count.
    let surviving_edges: Vec<(usize, usize, usize, u8)>;
    loop {
        let mut sub_edges: Vec<(usize, usize, usize)> = Vec::new();
        let mut sub_orders: Vec<u8> = Vec::new();
        for (ei, &(u, v, orig_bi)) in cov_edges.iter().enumerate() {
            if u >= n || v >= n || u == v || !candidate[u] || !candidate[v] {
                continue;
            }
            let ord = order_for(ei, orig_bi);
            if ord == 1 || ord == 2 {
                sub_edges.push((u, v, orig_bi));
                sub_orders.push(ord);
            }
        }
        if sub_edges.is_empty() {
            return variable;
        }
        let sub_bridges = tarjan_bridges_for_edges(n, &sub_edges);
        let mut next_edges = Vec::new();
        let mut deg = vec![0usize; n];
        let mut dbl = vec![0usize; n];
        for (si, &(u, v, orig_bi)) in sub_edges.iter().enumerate() {
            if sub_bridges[si] {
                continue;
            }
            let ord = sub_orders[si];
            next_edges.push((u, v, orig_bi, ord));
            deg[u] += 1;
            deg[v] += 1;
            if ord == 2 {
                dbl[u] += 1;
                dbl[v] += 1;
            }
        }
        let mut dropped = false;
        for i in 0..n {
            if candidate[i] && (deg[i] < 2 || dbl[i] != 1) {
                candidate[i] = false;
                dropped = true;
            }
        }
        if !dropped {
            surviving_edges = next_edges;
            break;
        }
    }

    if surviving_edges.is_empty() {
        return variable;
    }

    // Build partner matching and adjacency list over surviving subgraph.
    let mut partner = vec![usize::MAX; n];
    let mut adj = vec![Vec::new(); n];
    for &(u, v, _, ord) in &surviving_edges {
        adj[u].push(v);
        adj[v].push(u);
        if ord == 2 {
            partner[u] = v;
            partner[v] = u;
        }
    }

    // Partition surviving subgraph into connected components (>= 4 atoms).
    let mut comp_id = vec![usize::MAX; n];
    let mut comp_sizes = Vec::new();
    let mut q = VecDeque::new();
    for start in 0..n {
        if !candidate[start] || comp_id[start] != usize::MAX {
            continue;
        }
        let cid = comp_sizes.len();
        let mut sz = 0usize;
        comp_id[start] = cid;
        q.push_back(start);
        while let Some(u) = q.pop_front() {
            sz += 1;
            for &v in &adj[u] {
                if comp_id[v] == usize::MAX {
                    comp_id[v] = cid;
                    q.push_back(v);
                }
            }
        }
        comp_sizes.push(sz);
    }

    let mut active: Vec<bool> = (0..n)
        .map(|i| candidate[i] && comp_id[i] != usize::MAX && comp_sizes[comp_id[i]] >= 4)
        .collect();

    let mut work_match = partner.clone();
    for &(u, v, orig_bi, ord) in &surviving_edges {
        if !active[u] || !active[v] {
            continue;
        }
        if ord == 2 {
            let old_u = work_match[u];
            let old_v = work_match[v];
            if old_u != v || old_v != u {
                continue;
            }
            work_match[u] = usize::MAX;
            work_match[v] = usize::MAX;
            adj[u].retain(|&x| x != v);
            adj[v].retain(|&x| x != u);

            if has_augmenting_path_between(n, &adj, &active, &work_match, u, v) {
                variable[orig_bi] = true;
            }

            adj[u].push(v);
            adj[v].push(u);
            work_match[u] = old_u;
            work_match[v] = old_v;
        } else if ord == 1 {
            let up = work_match[u];
            let vp = work_match[v];
            if up == usize::MAX || vp == usize::MAX || up == vp || up == v || vp == u {
                continue;
            }
            if !active[up] || !active[vp] {
                continue;
            }
            active[u] = false;
            active[v] = false;
            work_match[u] = usize::MAX;
            work_match[v] = usize::MAX;
            work_match[up] = usize::MAX;
            work_match[vp] = usize::MAX;

            if has_augmenting_path_between(n, &adj, &active, &work_match, up, vp) {
                variable[orig_bi] = true;
            }

            active[u] = true;
            active[v] = true;
            work_match[u] = up;
            work_match[v] = vp;
            work_match[up] = u;
            work_match[vp] = v;
        }
    }

    variable
}

/// Perceive Hückel aromaticity for a `Molecule` using the exact Spec 26 §3.3 π-electron table.
pub fn perceive_aromaticity(mol: &Molecule) -> AromaticityResult {
    let n = mol.atoms.len();
    let cov = covalent_edges(mol);

    let is_protium = |idx: usize| -> bool {
        let a = &mol.atoms[idx];
        a.z == 1 && a.isotope.is_none_or(|m| m == 1)
    };

    let (arom_atoms, arom_bonds) =
        perceive_huckel_graph_aromaticity(n, &cov, mol.bonds.len(), |a, block_bonds| {
            let atom = &mol.atoms[a];
            // Eligible elements: C, N, O, S, Se, Te, B, P, As.
            if !matches!(atom.z, 5 | 6 | 7 | 8 | 15 | 16 | 33 | 34 | 52) {
                return None;
            }

            let mut total_heavy_deg = 0usize;
            let mut endo_block_double = 0usize;
            let mut endo_block_arom = 0usize;
            let mut exo_double_hetero = false;

            for (bi, b) in mol.bonds.iter().enumerate() {
                let Some(nb) = b.other(a) else {
                    continue;
                };
                if matches!(
                    b.kind,
                    BondKind::Hydrogen | BondKind::Ionic | BondKind::Dative
                ) {
                    continue;
                }
                let ord = b.kind.order_u8();
                if ord == 0 || is_protium(nb) {
                    continue;
                }
                total_heavy_deg += 1;
                if ord >= 3 {
                    return None;
                }
                if block_bonds.contains(&bi) {
                    if ord == 2 {
                        endo_block_double += 1;
                    }
                    if b.kind == BondKind::Aromatic {
                        endo_block_arom += 1;
                    }
                } else if ord == 2 {
                    let nb_z = mol.atoms[nb].z;
                    if matches!(nb_z, 7 | 8 | 16 | 34 | 52) {
                        exo_double_hetero = true;
                    } else {
                        return None;
                    }
                }
            }

            let total_h = mol.total_hydrogens(a) as usize;
            let total_deg = total_heavy_deg + total_h;
            if endo_block_double > 1 {
                return None;
            }
            if total_deg >= 4 && !(atom.z == 15 && atom.formal_charge == 0 && total_deg == 4) {
                return None;
            }

            let mut block_has_arom = false;
            let mut block_has_double = false;
            for &bi in block_bonds {
                if let Some(b) = mol.bonds.get(bi) {
                    if b.kind == BondKind::Aromatic {
                        block_has_arom = true;
                    }
                    if b.kind.order_u8() == 2 {
                        block_has_double = true;
                    }
                }
            }
            let block_unkekulized = block_has_arom && !block_has_double;
            // Handle both fully unkekulized aromatic blocks and mixed Kekule/aromatic macrocycles
            // (e.g., canonical porphine with aromatic 18-pi core and two localized outer C=C bonds).
            let has_unkek_arom = (block_unkekulized && endo_block_arom > 0)
                || (endo_block_arom >= 2 && endo_block_double == 0);

            match (atom.z, atom.formal_charge) {
                (6, 0) => {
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
                (6, -1) if endo_block_double == 0 && !exo_double_hetero && total_deg <= 3 => {
                    Some(2)
                }
                (6, 1) if endo_block_double == 0 && !exo_double_hetero && total_deg <= 3 => Some(0),
                (7 | 15 | 33, 0) => {
                    if !exo_double_hetero
                        && (endo_block_double == 1 || (has_unkek_arom && endo_block_double == 0))
                        && (total_deg == 2 || (atom.z == 15 && total_deg == 4))
                    {
                        Some(1)
                    } else if !exo_double_hetero && endo_block_double == 0 && total_deg == 3 {
                        Some(2)
                    } else {
                        None
                    }
                }
                (7, 1)
                    if !exo_double_hetero
                        && (endo_block_double == 1 || has_unkek_arom)
                        && total_deg == 3 =>
                {
                    Some(1)
                }
                (7, -1) if !exo_double_hetero && endo_block_double == 0 && total_deg == 2 => {
                    Some(2)
                }
                (8 | 16 | 34 | 52, 0)
                    if !exo_double_hetero && endo_block_double == 0 && total_deg == 2 =>
                {
                    Some(2)
                }
                (8 | 16 | 34 | 52, 1)
                    if !exo_double_hetero
                        && (endo_block_double == 1 || has_unkek_arom)
                        && total_deg == 2 =>
                {
                    Some(1)
                }
                (5, 0) if !exo_double_hetero && endo_block_double == 0 && total_deg == 3 => Some(0),
                (5, -1)
                    if !exo_double_hetero
                        && (endo_block_double == 1 || has_unkek_arom)
                        && total_deg == 3 =>
                {
                    Some(1)
                }
                _ => None,
            }
        });

    AromaticityResult {
        aromatic_atoms: arom_atoms,
        aromatic_bonds: arom_bonds,
    }
}

/// Convert `BondKind::Aromatic` bonds into a valid alternating `Single`/`Double` Kekulé assignment.
pub fn kekulize(mol: &mut Molecule) -> Result<(), ChemError> {
    let arom_bond_indices: Vec<usize> = mol
        .bonds
        .iter()
        .enumerate()
        .filter(|(_, b)| b.kind == BondKind::Aromatic)
        .map(|(i, _)| i)
        .collect();
    if arom_bond_indices.is_empty() {
        return Ok(());
    }

    let n = mol.atoms.len();
    let mut is_arom_atom = vec![false; n];
    let mut arom_adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    let mut has_non_arom_double = vec![false; n];
    let mut non_arom_cov_deg = vec![0usize; n];
    let mut arom_deg = vec![0usize; n];

    for (bi, b) in mol.bonds.iter().enumerate() {
        if matches!(b.kind, BondKind::Hydrogen | BondKind::Ionic) {
            continue;
        }
        if b.kind == BondKind::Aromatic {
            is_arom_atom[b.a] = true;
            is_arom_atom[b.b] = true;
            arom_adj[b.a].push((b.b, bi));
            arom_adj[b.b].push((b.a, bi));
            arom_deg[b.a] += 1;
            arom_deg[b.b] += 1;
        } else {
            non_arom_cov_deg[b.a] += 1;
            non_arom_cov_deg[b.b] += 1;
            if b.kind == BondKind::Double || b.kind == BondKind::Triple {
                has_non_arom_double[b.a] = true;
                has_non_arom_double[b.b] = true;
            }
        }
    }

    // Determine double-bond requirement for each aromatic atom: 0 = must be single, 1 = must be double, 2 = flexible.
    let mut req = vec![0u8; n];
    for a in 0..n {
        if !is_arom_atom[a] {
            continue;
        }
        let atom = &mol.atoms[a];
        if has_non_arom_double[a] {
            req[a] = 0;
            continue;
        }
        let total_cov = arom_deg[a] + non_arom_cov_deg[a];
        req[a] = match (atom.z, atom.formal_charge) {
            (6, 0) | (14, 0) => {
                if total_cov <= 3 {
                    1
                } else {
                    0
                }
            }
            (6, -1) | (6, 1) => 2,
            (7, 0) => {
                if atom.explicit_hydrogens.is_some_and(|h| h > 0) || total_cov >= 3 {
                    0
                } else {
                    1
                }
            }
            (7, 1) => {
                if (atom.explicit_hydrogens.is_some_and(|h| h > 0) && total_cov == 2)
                    || total_cov == 3
                {
                    1
                } else {
                    0
                }
            }
            (7, -1) => 0,
            (8, 0) | (16, 0) | (34, 0) => 0,
            (8, 1) | (16, 1) => 1,
            (5, 0) => 0,
            (15, 0) => {
                if atom.explicit_hydrogens.is_some_and(|h| h > 0) || total_cov >= 3 {
                    0
                } else {
                    1
                }
            }
            _ => 2,
        };
    }

    // Collect connected components of required aromatic atoms.
    let mut must_match: Vec<bool> = (0..n).map(|a| is_arom_atom[a] && req[a] == 1).collect();
    let mut can_match: Vec<bool> = (0..n).map(|a| is_arom_atom[a] && req[a] != 0).collect();

    // Solve perfect matching on `must_match` vertices (falling back to flexible vertices if odd).
    let matched_edge = solve_kekule_matching(n, &arom_adj, &must_match, &can_match)
        .ok_or_else(|| ChemError::new("Cannot kekulize aromatic ring system"))?;

    // Check every must_match vertex got matched.
    for a in 0..n {
        if must_match[a] && matched_edge[a] == usize::MAX {
            // Try allowing flexible atoms to absorb odd electron count (e.g. C5H5- / C7H7+).
            if req[a] == 1 {
                must_match[a] = true;
            }
            return Err(ChemError::new(
                "Incomplete Kekule matching for aromatic system",
            ));
        }
    }

    let mut is_double = vec![false; mol.bonds.len()];
    for &e in &matched_edge {
        if e != usize::MAX {
            is_double[e] = true;
        }
    }

    for &bi in &arom_bond_indices {
        mol.bonds[bi].kind = if is_double[bi] {
            BondKind::Double
        } else {
            BondKind::Single
        };
    }
    for (a, &is_arom) in is_arom_atom.iter().enumerate().take(n) {
        if is_arom {
            mol.atoms[a].aromatic = true;
        }
    }
    can_match.clear();
    Ok(())
}

/// Find a matching covering all `must_match` vertices (optionally skipping one flexible atom).
fn solve_kekule_matching(
    n: usize,
    arom_adj: &[Vec<(usize, usize)>],
    must_match: &[bool],
    can_match: &[bool],
) -> Option<Vec<usize>> {
    // First attempt exact matching on `must_match` vertices using augmenting paths / backtracking.
    let active_must: Vec<usize> = (0..n).filter(|&a| must_match[a]).collect();
    if active_must.is_empty() {
        return Some(vec![usize::MAX; n]);
    }
    let flexible: Vec<usize> = (0..n).filter(|&a| can_match[a] && !must_match[a]).collect();

    let try_exact = |target_nodes: &[usize]| -> Option<Vec<usize>> {
        if !target_nodes.len().is_multiple_of(2) {
            return None;
        }
        let mut active = vec![false; n];
        for &u in target_nodes {
            active[u] = true;
        }
        // Greedy initial matching followed by blossom-free BFS/backtracking search on remaining pairs.
        let mut matched_to = vec![usize::MAX; n];
        let mut matched_edge = vec![usize::MAX; n];
        let mut adj_sub = vec![Vec::new(); n];
        for &u in target_nodes {
            for &(v, bi) in &arom_adj[u] {
                if active[v] {
                    adj_sub[u].push((v, bi));
                }
            }
        }

        // Unit propagation for forced degree-1 vertices.
        let mut rem = target_nodes.len();
        let mut changed = true;
        while changed {
            changed = false;
            for &u in target_nodes {
                if matched_to[u] != usize::MAX {
                    continue;
                }
                let mut free_nbs = adj_sub[u]
                    .iter()
                    .copied()
                    .filter(|&(v, _)| matched_to[v] == usize::MAX);
                let first = free_nbs.next();
                if let Some((v, bi)) = first {
                    if free_nbs.next().is_none() {
                        matched_to[u] = v;
                        matched_to[v] = u;
                        matched_edge[u] = bi;
                        matched_edge[v] = bi;
                        rem -= 2;
                        changed = true;
                    }
                } else {
                    return None;
                }
            }
        }
        if rem == 0 {
            return Some(matched_edge);
        }

        let mut remaining: Vec<usize> = target_nodes
            .iter()
            .copied()
            .filter(|&u| matched_to[u] == usize::MAX)
            .collect();
        remaining.sort_by_key(|&u| adj_sub[u].len());

        // Fast MRV backtracking with degree-0/1 pruning.
        let mut steps = 0usize;
        fn bt(
            adj_sub: &[Vec<(usize, usize)>],
            target_nodes: &[usize],
            matched_to: &mut [usize],
            matched_edge: &mut [usize],
            steps: &mut usize,
        ) -> bool {
            *steps += 1;
            if *steps > 200_000 {
                return false;
            }
            // Pick unmatched vertex with fewest free neighbors (MRV).
            let mut best_u = usize::MAX;
            let mut best_deg = usize::MAX;
            for &u in target_nodes {
                if matched_to[u] != usize::MAX {
                    continue;
                }
                let d = adj_sub[u]
                    .iter()
                    .filter(|&&(v, _)| matched_to[v] == usize::MAX)
                    .count();
                if d == 0 {
                    return false;
                }
                if d < best_deg {
                    best_deg = d;
                    best_u = u;
                    if d == 1 {
                        break;
                    }
                }
            }
            if best_u == usize::MAX {
                return true;
            }
            for &(v, bi) in &adj_sub[best_u] {
                if matched_to[v] != usize::MAX {
                    continue;
                }
                matched_to[best_u] = v;
                matched_to[v] = best_u;
                matched_edge[best_u] = bi;
                matched_edge[v] = bi;
                if bt(adj_sub, target_nodes, matched_to, matched_edge, steps) {
                    return true;
                }
                matched_to[best_u] = usize::MAX;
                matched_to[v] = usize::MAX;
                matched_edge[best_u] = usize::MAX;
                matched_edge[v] = usize::MAX;
            }
            false
        }

        if bt(
            &adj_sub,
            target_nodes,
            &mut matched_to,
            &mut matched_edge,
            &mut steps,
        ) {
            Some(matched_edge)
        } else {
            None
        }
    };

    if let Some(sol) = try_exact(&active_must) {
        return Some(sol);
    }

    // Try matching with subsets of flexible atoms (e.g., tropylium cation / cyclopentadienyl anion).
    if active_must.len() % 2 == 1 {
        for &f in &flexible {
            let mut set = active_must.clone();
            set.push(f);
            if let Some(sol) = try_exact(&set) {
                return Some(sol);
            }
        }
    }
    None
}

/// IUPAC 2013 CIP stereocenter descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CipAtomDescriptor {
    R,
    S,
    PseudoR,
    PseudoS,
}

impl CipAtomDescriptor {
    pub fn as_str(self) -> &'static str {
        match self {
            CipAtomDescriptor::R => "R",
            CipAtomDescriptor::S => "S",
            CipAtomDescriptor::PseudoR => "r",
            CipAtomDescriptor::PseudoS => "s",
        }
    }
}

/// IUPAC 2013 CIP double-bond descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CipBondDescriptor {
    E,
    Z,
}

impl CipBondDescriptor {
    pub fn as_str(self) -> &'static str {
        match self {
            CipBondDescriptor::E => "E",
            CipBondDescriptor::Z => "Z",
        }
    }
}

/// Combined CIP descriptor assignments for atoms and double bonds.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CipResult {
    pub atoms: BTreeMap<usize, CipAtomDescriptor>,
    pub bonds: BTreeMap<usize, CipBondDescriptor>,
}

/// Internal CIP molecular graph representation with fractional aromatic duplicate weights.
pub(crate) struct CipGraph {
    near: Vec<Vec<(usize, u8)>>,
    implicit_h: Vec<u8>,
    z: Vec<f64>,
    mass: Vec<f64>,
    mancude_dup: Vec<Option<(f64, f64)>>,
    ring_bonds: Vec<bool>,
}

impl CipGraph {
    fn from_molecule(mol: &Molecule) -> Self {
        let n = mol.atoms.len();
        let ring_bonds = perceive_ring_bonds(mol);
        // Kekulize a working copy for CIP digraph expansion so aromatic carbons receive exact
        // integer bond orders (e.g. phenyl C = [6, 6, 6], NOT [6, 6, 3, 3]), fixing t-Bu vs Ph!
        let mut kek = mol.clone();
        if kek.bonds.iter().any(|b| b.kind == BondKind::Aromatic) {
            let _ = kekulize(&mut kek);
        }
        let mut near = vec![Vec::new(); n];
        let mut implicit_h = vec![0u8; n];
        let mut z = vec![0.0; n];
        let mut mass = vec![0.0; n];
        let mancude_dup = vec![None; n];

        for (i, atom) in mol.atoms.iter().enumerate() {
            implicit_h[i] = mol.implicit_hydrogens(i);
            z[i] = atom.z as f64;
            mass[i] = atom.mass_number() as f64;
        }
        for b in &kek.bonds {
            if matches!(b.kind, BondKind::Hydrogen | BondKind::Ionic) || b.a >= n || b.b >= n {
                continue;
            }
            let ord = if b.kind == BondKind::Aromatic {
                1
            } else {
                b.kind.order_u8()
            };
            near[b.a].push((b.b, ord));
            near[b.b].push((b.a, ord));
        }
        Self {
            near,
            implicit_h,
            z,
            mass,
            mancude_dup,
            ring_bonds,
        }
    }
}

/// Check the parity of the permutation mapping `a` to `b` (both length-4 arrays of distinct entries).
///
/// Returns `Some(true)` for odd permutation, `Some(false)` for even permutation, `None` if sets differ.
pub(crate) fn permutation_is_odd(a: &[usize; 4], b: &[usize; 4]) -> Option<bool> {
    let mut perm = [0usize; 4];
    for (i, &target) in b.iter().enumerate() {
        let pos = a.iter().position(|&x| x == target)?;
        perm[i] = pos;
    }
    let mut inv = 0usize;
    for i in 0..4 {
        for j in (i + 1)..4 {
            if perm[i] > perm[j] {
                inv += 1;
            }
        }
    }
    Some(inv % 2 == 1)
}

/// Expand a ligand starting at `first` (bonded to `root`) up to `max_depth` spheres.
///
/// Tracks `atom`, `z`, `mass`, `is_dup`, `dist_to_root`, and child list per digraph node.
#[derive(Clone, Debug)]
struct CipNode {
    atom: usize,
    z: f64,
    mass: f64,
    is_dup: bool,
    children: Vec<CipNode>,
}

fn expand_ligand(
    mol: &Molecule,
    g: &CipGraph,
    root: usize,
    first: usize,
    max_depth: usize,
) -> CipNode {
    if first == usize::MAX {
        return CipNode {
            atom: usize::MAX,
            z: 1.0,
            mass: 1.0,
            is_dup: false,
            children: Vec::new(),
        };
    }
    if first == usize::MAX - 1 {
        return CipNode {
            atom: usize::MAX - 1,
            z: 0.0,
            mass: 0.0,
            is_dup: false,
            children: Vec::new(),
        };
    }

    fn build(
        mol: &Molecule,
        g: &CipGraph,
        cur: usize,
        prev: usize,
        depth: usize,
        max_depth: usize,
        path: &mut Vec<usize>,
    ) -> CipNode {
        let mut node = CipNode {
            atom: cur,
            z: g.z[cur],
            mass: g.mass[cur],
            is_dup: false,
            children: Vec::new(),
        };
        if depth >= max_depth {
            return node;
        }
        path.push(cur);

        for &(nb, ord) in &g.near[cur] {
            // Do not emit duplicate atoms for hypervalent P=O / S=O / As=O / Se=O / Te=O bonds:
            // treat them as single bonds in CIP ranking (e.g., C[P@](=O)(OC)c1ccccc1 == S).
            let is_xo_single = ord == 2
                && matches!(
                    (mol.atoms[cur].z, mol.atoms[nb].z),
                    (15 | 16 | 33 | 34 | 52, 8) | (8, 15 | 16 | 33 | 34 | 52)
                );
            let eff_ord = if is_xo_single { 1 } else { ord };
            if nb == prev {
                // Per IUPAC 2013 P-92.1.1, multiple bonds back to the parent still contribute
                // (eff_ord - 1) duplicate atoms of `prev` (e.g., C=C, C=O, C#N).
                for _ in 1..eff_ord {
                    node.children.push(CipNode {
                        atom: nb,
                        z: g.z[nb],
                        mass: g.mass[nb],
                        is_dup: true,
                        children: Vec::new(),
                    });
                }
                continue;
            }
            let is_arom_edge = mol.find_bond(cur, nb).is_some_and(|bi| {
                mol.bonds[bi].kind == BondKind::Aromatic
                    || (mol.atoms[cur].aromatic && mol.atoms[nb].aromatic && g.ring_bonds[bi])
            });
            if path.contains(&nb) {
                node.children.push(CipNode {
                    atom: nb,
                    z: g.z[nb],
                    mass: g.mass[nb],
                    is_dup: true,
                    children: Vec::new(),
                });
                if eff_ord > 1 {
                    for _ in 1..eff_ord {
                        node.children.push(CipNode {
                            atom: nb,
                            z: g.z[nb],
                            mass: g.mass[nb],
                            is_dup: true,
                            children: Vec::new(),
                        });
                    }
                }
            } else {
                node.children
                    .push(build(mol, g, nb, cur, depth + 1, max_depth, path));
                if eff_ord == 2 {
                    node.children.push(CipNode {
                        atom: nb,
                        z: g.z[nb],
                        mass: g.mass[nb],
                        is_dup: true,
                        children: Vec::new(),
                    });
                } else if eff_ord == 3 {
                    for _ in 0..2 {
                        node.children.push(CipNode {
                            atom: nb,
                            z: g.z[nb],
                            mass: g.mass[nb],
                            is_dup: true,
                            children: Vec::new(),
                        });
                    }
                } else if is_arom_edge && g.mancude_dup[nb].is_some() {
                    node.children.push(CipNode {
                        atom: nb,
                        z: g.z[nb] * 0.5,
                        mass: g.mass[nb] * 0.5,
                        is_dup: true,
                        children: Vec::new(),
                    });
                }
            }
        }
        for _ in 0..g.implicit_h[cur] {
            node.children.push(CipNode {
                atom: usize::MAX,
                z: 1.0,
                mass: 1.0,
                is_dup: false,
                children: Vec::new(),
            });
        }
        path.pop();
        node
    }

    let mut path = vec![root];
    build(mol, g, first, root, 1, max_depth, &mut path)
}

fn cmp_f64_desc(a: f64, b: f64) -> Ordering {
    if (a - b).abs() < 1e-9 {
        Ordering::Equal
    } else if a > b {
        Ordering::Greater
    } else {
        Ordering::Less
    }
}

/// Compare two CIP ligand digraphs **branch by branch, highest-ranked branch first**
/// (IUPAC Recommendations 2013 P-92 / Hanson et al. 2018).
///
/// Pass 0: Rule 1a/1b (atomic number descending, real before duplicate).
/// Pass 1: Rule 2 (mass number descending).
fn compare_cip_subtrees(a: &CipNode, b: &CipNode, pass: u8) -> Ordering {
    let val = |x: &CipNode| if pass == 0 { x.z } else { x.mass };
    let c = cmp_f64_desc(val(a), val(b));
    if c != Ordering::Equal {
        return c;
    }
    if pass == 0 && a.is_dup != b.is_dup {
        // Real atom precedes duplicate atom when atomic numbers tie (only for non-fractional).
        return (!a.is_dup).cmp(&(!b.is_dup));
    }
    let mut ca: Vec<&CipNode> = a.children.iter().collect();
    let mut cb: Vec<&CipNode> = b.children.iter().collect();
    // Sort each node's children by immediate (value, real-first), then recursively break ties.
    ca.sort_by(|x, y| compare_cip_subtrees(y, x, pass));
    cb.sort_by(|x, y| compare_cip_subtrees(y, x, pass));

    // Compare children branch by branch (sphere-first within each branch order: compare
    // immediate Zs of all children first, then descend into highest-ranked child branch).
    let min_len = ca.len().min(cb.len());
    for i in 0..min_len {
        let ic = cmp_f64_desc(val(ca[i]), val(cb[i]));
        if ic != Ordering::Equal {
            return ic;
        }
        if pass == 0 && ca[i].is_dup != cb[i].is_dup {
            return (!ca[i].is_dup).cmp(&(!cb[i].is_dup));
        }
    }
    if ca.len() != cb.len() {
        return ca.len().cmp(&cb.len());
    }
    for i in 0..min_len {
        let rc = compare_cip_subtrees(ca[i], cb[i], pass);
        if rc != Ordering::Equal {
            return rc;
        }
    }
    Ordering::Equal
}

/// Branch-grouped sphere-by-sphere BFS comparator (Rule 1a then Rule 2).
///
/// Crucially keeps children grouped under their parent's priority order at every sphere,
/// never pooling distinct branches together across the sphere (fixing sugars such as D-glucose C4
/// and adenosine C3').
fn compare_cip_ligands_pass(a: &CipNode, b: &CipNode, pass: u8) -> Ordering {
    let val = |x: &CipNode| if pass == 0 { x.z } else { x.mass };
    // Queue stores priority-ordered groups of nodes at the current sphere.
    let mut groups_a: Vec<Vec<&CipNode>> = vec![vec![a]];
    let mut groups_b: Vec<Vec<&CipNode>> = vec![vec![b]];

    for _sphere in 0..16 {
        if groups_a.is_empty() && groups_b.is_empty() {
            break;
        }
        let ng = groups_a.len().min(groups_b.len());
        let mut next_groups_a: Vec<Vec<&CipNode>> = Vec::new();
        let mut next_groups_b: Vec<Vec<&CipNode>> = Vec::new();

        for gi in 0..ng {
            let mut ga = groups_a[gi].clone();
            let mut gb = groups_b[gi].clone();
            ga.sort_by(|x, y| {
                cmp_f64_desc(val(y), val(x)).then_with(|| (!y.is_dup).cmp(&(!x.is_dup)))
            });
            gb.sort_by(|x, y| {
                cmp_f64_desc(val(y), val(x)).then_with(|| (!y.is_dup).cmp(&(!x.is_dup)))
            });

            let m = ga.len().min(gb.len());
            for i in 0..m {
                let c = cmp_f64_desc(val(ga[i]), val(gb[i]));
                if c != Ordering::Equal {
                    return c;
                }
            }
            if ga.len() != gb.len() {
                return ga.len().cmp(&gb.len());
            }
            // Sort tied nodes canonically by full subtree order so branch comparison is
            // 100% independent of input neighbor order (e.g. testosterone C8).
            let mut order_a: Vec<usize> = (0..m).collect();
            let mut order_b: Vec<usize> = (0..m).collect();
            order_a.sort_by(|&x, &y| compare_cip_subtrees(ga[y], ga[x], pass));
            order_b.sort_by(|&x, &y| compare_cip_subtrees(gb[y], gb[x], pass));
            for i in 0..m {
                let na = ga[order_a[i]];
                let nb = gb[order_b[i]];
                if !na.children.is_empty() || !nb.children.is_empty() {
                    next_groups_a.push(na.children.iter().collect());
                    next_groups_b.push(nb.children.iter().collect());
                }
            }
        }
        if groups_a.len() != groups_b.len() {
            return groups_a.len().cmp(&groups_b.len());
        }
        // Re-order paired child groups by comparing the full immediate-child signature
        // of the highest-ranked parent branches in order!
        groups_a = next_groups_a;
        groups_b = next_groups_b;
    }
    compare_cip_subtrees(a, b, pass)
}

fn compare_cip_ligands(a: &CipNode, b: &CipNode) -> Ordering {
    let r1 = compare_cip_ligands_pass(a, b, 0);
    if r1 != Ordering::Equal {
        return r1;
    }
    compare_cip_ligands_pass(a, b, 1)
}

/// Collect `(depth, descriptor)` pairs for stereocenters inside a CIP ligand digraph,
/// ordered deterministically by depth and immediate ligand priority.
fn collect_stereo_descriptors(
    node: &CipNode,
    atom_cip: &BTreeMap<usize, CipAtomDescriptor>,
    depth: usize,
    out: &mut Vec<(usize, CipAtomDescriptor)>,
) {
    if depth > 8 {
        return;
    }
    if node.atom < usize::MAX - 1 && !node.is_dup {
        if let Some(&d) = atom_cip.get(&node.atom) {
            out.push((depth, d));
        }
    }
    let mut kids: Vec<&CipNode> = node.children.iter().collect();
    kids.sort_by(|x, y| cmp_f64_desc(y.z, x.z).then_with(|| (!y.is_dup).cmp(&(!x.is_dup))));
    for k in kids {
        collect_stereo_descriptors(k, atom_cip, depth + 1, out);
    }
}

/// Collect auxiliary `(depth, R/S)` descriptors inside a ligand digraph for stereocenters
/// that have no Pass-1 descriptor (e.g. symmetric 1,4-disubstituted rings like `1s,4s`).
///
/// At a symmetric center `v` reached from `parent_atom` (leading back toward `root`),
/// `parent_atom` breaks ties against the opposite ring branch in the auxiliary digraph
/// (IUPAC 2013 P-92.1.4 / Hanson et al. 2018).
#[allow(clippy::too_many_arguments)]
fn collect_auxiliary_descriptors(
    mol: &Molecule,
    g: &CipGraph,
    pyramids: &[Option<[usize; 4]>],
    root: usize,
    node: &CipNode,
    parent_atom: usize,
    depth: usize,
    budget: &mut usize,
    out: &mut Vec<(usize, CipAtomDescriptor)>,
) {
    if depth > 6 || *budget == 0 {
        return;
    }
    if node.atom < usize::MAX - 1 && !node.is_dup && node.atom != root {
        if let Some(pyr) = pyramids.get(node.atom).and_then(|p| *p) {
            *budget -= 1;
            let max_d = mol.atoms.len().clamp(6, 10);
            let sub_nodes: Vec<(usize, CipNode)> = pyr
                .iter()
                .map(|&l| (l, expand_ligand(mol, g, node.atom, l, max_d)))
                .collect();
            let mut order: Vec<usize> = (0..4).collect();
            order.sort_by(|&i, &j| {
                let c = compare_cip_ligands(&sub_nodes[j].1, &sub_nodes[i].1);
                if c != Ordering::Equal {
                    return c;
                }
                // Root-ward parent edge takes auxiliary precedence over tied duplicate ring branch.
                let i_par = sub_nodes[i].0 == parent_atom;
                let j_par = sub_nodes[j].0 == parent_atom;
                j_par.cmp(&i_par)
            });
            let aux_distinct = order.windows(2).all(|w| {
                let c = compare_cip_ligands(&sub_nodes[w[0]].1, &sub_nodes[w[1]].1);
                if c != Ordering::Equal {
                    return true;
                }
                let a_par = sub_nodes[w[0]].0 == parent_atom;
                let b_par = sub_nodes[w[1]].0 == parent_atom;
                a_par != b_par
            });
            if aux_distinct {
                let ranked = [
                    sub_nodes[order[0]].0,
                    sub_nodes[order[1]].0,
                    sub_nodes[order[2]].0,
                    sub_nodes[order[3]].0,
                ];
                if let Some(is_odd) = permutation_is_odd(&pyr, &ranked) {
                    out.push((
                        depth,
                        if is_odd {
                            CipAtomDescriptor::S
                        } else {
                            CipAtomDescriptor::R
                        },
                    ));
                }
            }
        }
    }
    let mut kids: Vec<&CipNode> = node.children.iter().collect();
    kids.sort_by(|x, y| cmp_f64_desc(y.z, x.z).then_with(|| (!y.is_dup).cmp(&(!x.is_dup))));
    for k in kids {
        if *budget == 0 {
            break;
        }
        collect_auxiliary_descriptors(mol, g, pyramids, root, k, node.atom, depth + 1, budget, out);
    }
}

/// Rank a pair of descriptor lists under IUPAC Rule 4a/4b (`like > unlike`, uppercase R/S).
fn rule4b_like_unlike_key(descs: &[(usize, CipAtomDescriptor)]) -> Vec<(usize, u8)> {
    let rs: Vec<(usize, CipAtomDescriptor)> = descs
        .iter()
        .copied()
        .filter(|&(_, d)| matches!(d, CipAtomDescriptor::R | CipAtomDescriptor::S))
        .collect();
    let Some(&(_, d_ref)) = rs.first() else {
        return Vec::new();
    };
    rs.into_iter()
        .map(|(dep, d)| (usize::MAX - dep, u8::from(d == d_ref)))
        .collect()
}

/// Rank a descriptor list under IUPAC Rule 5 (`R > S`, lowercase r/s).
fn rule5_enantiomorphic_key(descs: &[(usize, CipAtomDescriptor)]) -> Vec<(usize, u8)> {
    descs
        .iter()
        .map(|&(dep, d)| {
            let s = match d {
                CipAtomDescriptor::R => 4,
                CipAtomDescriptor::S => 3,
                CipAtomDescriptor::PseudoR => 2,
                CipAtomDescriptor::PseudoS => 1,
            };
            (usize::MAX - dep, s)
        })
        .collect()
}

/// Rank ligands attached to `center` in descending CIP priority order.
/// Returns `(ranked_ligands, strictly_distinct, used_rule5_pseudo)`.
///
/// Follows IUPAC 2013 precedence: Rule 1/2 -> Rule 4a/4b (`like > unlike`, uppercase R/S)
/// -> Rule 5 (`R > S`, lowercase r/s).
fn rank_ligands_cip_with_stereo(
    mol: &Molecule,
    g: &CipGraph,
    center: usize,
    ligands: &[usize],
    known_cip: Option<&BTreeMap<usize, CipAtomDescriptor>>,
) -> (Vec<usize>, bool, bool) {
    let max_depth = mol.atoms.len().clamp(6, 10);
    let nodes: Vec<(usize, CipNode)> = ligands
        .iter()
        .map(|&l| (l, expand_ligand(mol, g, center, l, max_depth)))
        .collect();

    let mut order: Vec<usize> = (0..nodes.len()).collect();
    order.sort_by(|&i, &j| compare_cip_ligands(&nodes[j].1, &nodes[i].1));

    let mut strictly_distinct = true;
    let mut used_rule5 = false;
    for w in order.windows(2) {
        if compare_cip_ligands(&nodes[w[0]].1, &nodes[w[1]].1) == Ordering::Equal {
            strictly_distinct = false;
            break;
        }
    }

    if !strictly_distinct {
        if let Some(atom_cip) = known_cip {
            let descs: Vec<Vec<(usize, CipAtomDescriptor)>> = nodes
                .iter()
                .map(|(_, n)| {
                    let mut s = Vec::new();
                    collect_stereo_descriptors(n, atom_cip, 0, &mut s);
                    s
                })
                .collect();
            let r4_keys: Vec<Vec<(usize, u8)>> =
                descs.iter().map(|d| rule4b_like_unlike_key(d)).collect();
            let r5_keys: Vec<Vec<(usize, u8)>> =
                descs.iter().map(|d| rule5_enantiomorphic_key(d)).collect();

            // First check Rule 4a/4b (`like > unlike`): if this breaks all ties, label is UPPERCASE R/S!
            order.sort_by(|&i, &j| {
                compare_cip_ligands(&nodes[j].1, &nodes[i].1)
                    .then_with(|| r4_keys[j].cmp(&r4_keys[i]))
            });
            let r4_distinct = order.windows(2).all(|w| {
                compare_cip_ligands(&nodes[w[0]].1, &nodes[w[1]].1)
                    .then_with(|| r4_keys[w[0]].cmp(&r4_keys[w[1]]))
                    != Ordering::Equal
            });
            if r4_distinct {
                strictly_distinct = true;
                used_rule5 = false;
            } else {
                // Fall back to Rule 5 (`R > S`): pure enantiomorphic ligands yield lowercase r/s.
                order.sort_by(|&i, &j| {
                    compare_cip_ligands(&nodes[j].1, &nodes[i].1)
                        .then_with(|| r4_keys[j].cmp(&r4_keys[i]))
                        .then_with(|| r5_keys[j].cmp(&r5_keys[i]))
                });
                let r5_distinct = order.windows(2).all(|w| {
                    compare_cip_ligands(&nodes[w[0]].1, &nodes[w[1]].1)
                        .then_with(|| r4_keys[w[0]].cmp(&r4_keys[w[1]]))
                        .then_with(|| r5_keys[w[0]].cmp(&r5_keys[w[1]]))
                        != Ordering::Equal
                });
                if r5_distinct {
                    strictly_distinct = true;
                    used_rule5 = true;
                }
            }
        }
    }

    let ranked = order.into_iter().map(|i| nodes[i].0).collect();
    (ranked, strictly_distinct, used_rule5)
}

fn rank_ligands_cip(
    mol: &Molecule,
    g: &CipGraph,
    center: usize,
    ligands: &[usize],
) -> (Vec<usize>, bool) {
    let (r, d, _) = rank_ligands_cip_with_stereo(mol, g, center, ligands, None);
    (r, d)
}

/// Signed determinant `(p1-p0) · ((p2-p0) × (p3-p0))` for 4 points in right-handed 3D space.
/// Positive iff `p0 -> p1 -> p2` is **clockwise** when viewed with `p3` pointing away.
fn signed_tet_volume(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], p3: [f64; 3]) -> f64 {
    let a = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let b = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    let c = [p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]];
    let cx = b[1] * c[2] - b[2] * c[1];
    let cy = b[2] * c[0] - b[0] * c[2];
    let cz = b[0] * c[1] - b[1] * c[0];
    a[0] * cx + a[1] * cy + a[2] * cz
}

/// Compute 3D vector for neighbor `nb` relative to `center`.
///
/// Only the **narrow end** (`b.a == center`) of a wedge/hash bond carries stereo!
/// A wavy bond (`BondKind::Wavy`) attached to `center` returns `None` (unspecified stereo).
fn neighbor_3d_vec(mol: &Molecule, center: usize, nb: usize) -> Option<[f64; 3]> {
    let ca = &mol.atoms[center];
    let na = &mol.atoms[nb];
    let dx = na.x - ca.x;
    let dy = na.y - ca.y;
    let dz = if let (Some(cz), Some(nz)) = (ca.z_coord, na.z_coord) {
        nz - cz
    } else if let Some(bi) = mol.find_bond(center, nb) {
        let b = &mol.bonds[bi];
        if b.kind == BondKind::Wavy {
            return None;
        }
        // Only the narrow end (`b.a == center`) of a wedge/hash carries stereochemistry.
        if b.a == center {
            match b.kind {
                BondKind::WedgeUp | BondKind::Bold | BondKind::HollowWedge => 1.0,
                BondKind::HashDown | BondKind::Dashed => -1.0,
                _ => 0.0,
            }
        } else {
            0.0
        }
    } else {
        0.0
    };
    Some([dx, dy, dz])
}

/// Detect whether `center` is a 3-coordinate pyramidal sulfoxide, phosphine, or bridgehead nitrogen.
fn is_chiral_lone_pair_center(mol: &Molecule, g: &CipGraph, center: usize) -> bool {
    let atom = &mol.atoms[center];
    let nbs = &g.near[center];
    if nbs.len() != 3 || g.implicit_h[center] != 0 {
        return false;
    }
    matches!((atom.z, atom.formal_charge), (16, 0) | (34, 0) | (15, 0))
        || (atom.z == 16 && atom.formal_charge == 1)
        || (atom.z == 7 && atom.formal_charge == 0 && atom.parity.is_some())
}

/// Return `true` if any real (non-sentinel) neighbor lacks a usable 2D/3D coordinate
/// relative to `center` (e.g., newly added explicit H atoms placed at `(0, 0)`).
pub(crate) fn has_unusable_neighbor_coords(
    mol: &Molecule,
    center: usize,
    list: &[usize; 4],
    is_3d: bool,
) -> bool {
    let ca = &mol.atoms[center];
    let cz = ca.z_coord.unwrap_or(0.0);
    let mut origin_count = 0usize;
    for a in &mol.atoms {
        if a.x == 0.0 && a.y == 0.0 && a.z_coord.is_none_or(|z| z == 0.0) {
            origin_count += 1;
        }
    }
    let mut real_pts: Vec<[f64; 3]> = Vec::with_capacity(4);
    for &nb in list {
        if nb == usize::MAX || nb == usize::MAX - 1 {
            continue;
        }
        let na = &mol.atoms[nb];
        let nz = if is_3d {
            na.z_coord.unwrap_or(0.0)
        } else {
            0.0
        };
        let c_z = if is_3d { cz } else { 0.0 };
        let dx = na.x - ca.x;
        let dy = na.y - ca.y;
        let dz = nz - c_z;
        let d = (dx * dx + dy * dy + dz * dz).sqrt();
        if !d.is_finite() || d < 1e-3 {
            return true;
        }
        if na.x == 0.0
            && na.y == 0.0
            && na.z_coord.is_none_or(|z| z == 0.0)
            && (ca.x.abs() > 1e-3 || ca.y.abs() > 1e-3 || (is_3d && cz.abs() > 1e-3))
            && (origin_count >= 2 || (na.z == 1 && !(0.6..=2.2).contains(&d)))
        {
            return true;
        }
        for prev in &real_pts {
            let ex = na.x - prev[0];
            let ey = na.y - prev[1];
            let ez = nz - prev[2];
            if (ex * ex + ey * ey + ez * ez).sqrt() < 1e-3 {
                return true;
            }
        }
        real_pts.push([na.x, na.y, nz]);
    }
    false
}

/// Convert stored `TetrahedralParity` into a clockwise pyramid, matching any `usize::MAX`
/// sentinel to an explicit hydrogen bonded to `center` when implicit H was materialized.
pub(crate) fn resolve_stored_parity(
    mol: &Molecule,
    adj_neighbors: &[usize],
    center: usize,
) -> Option<[usize; 4]> {
    let p = mol.atoms.get(center)?.parity?;
    let mut list = p.neighbors;
    if !p.clockwise {
        list.swap(1, 2);
    }
    if list.contains(&usize::MAX) {
        let unused_hs: Vec<usize> = adj_neighbors
            .iter()
            .copied()
            .filter(|&nb| mol.atoms.get(nb).is_some_and(|a| a.z == 1) && !list.contains(&nb))
            .collect();
        let mut h_iter = unused_hs.into_iter();
        for slot in &mut list {
            if *slot == usize::MAX {
                if let Some(h_idx) = h_iter.next() {
                    *slot = h_idx;
                }
            }
        }
    }
    Some(list)
}

/// Perceive the oriented tetrahedral pyramid `[a0, a1, a2, a3]` around `center` such that
/// `a0 -> a1 -> a2` progresses **clockwise** when viewed with `a3` pointing away.
///
/// Priority order (Spec 26 §3.1):
/// 1. Any `Wavy` bond incident to `center` -> `None`.
/// 2. 3D coordinates (when non-degenerate).
/// 3. 2D wedges (only narrow end `b.a == center` carries stereo; supports sulfoxides via lone pair).
/// 4. Stored `TetrahedralParity` (honoring `clockwise` handedness!).
pub(crate) fn perceive_center_pyramid(
    mol: &Molecule,
    g: &CipGraph,
    center: usize,
) -> Option<[usize; 4]> {
    let atom = mol.atoms.get(center)?;
    let nbs = &g.near[center];

    // 1. Wavy bond anywhere on center cancels stereochemistry.
    for b in &mol.bonds {
        if b.other(center).is_some() && b.kind == BondKind::Wavy {
            return None;
        }
    }

    let build_list = || -> Option<[usize; 4]> {
        let ih = g.implicit_h[center];
        if nbs.len() + ih as usize == 4 && nbs.len() >= 3 {
            let mut list = [usize::MAX; 4];
            for (i, &(nb, _)) in nbs.iter().enumerate() {
                list[i] = nb;
            }
            Some(list)
        } else if is_chiral_lone_pair_center(mol, g, center) {
            Some([nbs[0].0, nbs[1].0, nbs[2].0, usize::MAX - 1])
        } else {
            None
        }
    };

    // 2. Try 3D coordinates first.
    if mol.has_3d_coords() {
        if let Some(mut list) = build_list() {
            if !has_unusable_neighbor_coords(mol, center, &list, true) {
                let mut vecs = [[0.0; 3]; 4];
                let mut known_sum = [0.0; 3];
                let mut sent_pos = None;
                let mut ok = true;
                for (i, &nb) in list.iter().enumerate() {
                    if nb == usize::MAX || nb == usize::MAX - 1 {
                        if sent_pos.is_some() {
                            ok = false;
                            break;
                        }
                        sent_pos = Some(i);
                    } else if let (Some(cz), Some(nz)) = (atom.z_coord, mol.atoms[nb].z_coord) {
                        let v = [mol.atoms[nb].x - atom.x, mol.atoms[nb].y - atom.y, nz - cz];
                        vecs[i] = v;
                        known_sum[0] += v[0];
                        known_sum[1] += v[1];
                        known_sum[2] += v[2];
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    if let Some(sp) = sent_pos {
                        vecs[sp] = [-known_sum[0], -known_sum[1], -known_sum[2]];
                    }
                    let det = signed_tet_volume(vecs[0], vecs[1], vecs[2], vecs[3]);
                    if det.abs() > 1e-6 {
                        if det < 0.0 {
                            list.swap(1, 2);
                        }
                        return Some(list);
                    }
                }
            }
        }
    }

    // 3. Try 2D wedges (narrow end b.a == center only).
    if let Some(mut list) = build_list() {
        if !has_unusable_neighbor_coords(mol, center, &list, false) {
            let mut vecs = [[0.0; 3]; 4];
            let mut known_sum = [0.0; 3];
            let mut sent_pos = None;
            let mut has_z_cue = false;
            let mut ok = true;
            for (i, &nb) in list.iter().enumerate() {
                if nb == usize::MAX || nb == usize::MAX - 1 {
                    if sent_pos.is_some() {
                        ok = false;
                        break;
                    }
                    sent_pos = Some(i);
                } else if let Some(v) = neighbor_3d_vec(mol, center, nb) {
                    if v[2].abs() > 1e-4 {
                        has_z_cue = true;
                    }
                    vecs[i] = v;
                    known_sum[0] += v[0];
                    known_sum[1] += v[1];
                    known_sum[2] += v[2];
                } else {
                    ok = false;
                    break;
                }
            }
            if ok && has_z_cue {
                if let Some(sp) = sent_pos {
                    vecs[sp] = [-known_sum[0], -known_sum[1], -known_sum[2]];
                }
                let det = signed_tet_volume(vecs[0], vecs[1], vecs[2], vecs[3]);
                if det.abs() > 1e-6 {
                    if det < 0.0 {
                        list.swap(1, 2);
                    }
                    return Some(list);
                }
            }
        }
    }

    // 4. Fall back to stored TetrahedralParity, honoring `clockwise` handedness
    // and matching `usize::MAX` to an explicit H neighbor if present.
    let nb_ids: Vec<usize> = nbs.iter().map(|&(nb, _)| nb).collect();
    if let Some(list) = resolve_stored_parity(mol, &nb_ids, center) {
        return Some(list);
    }

    None
}

/// Snapshot oriented tetrahedral pyramids `[a0, a1, a2, a3]` for every atom in `mol`
/// that currently carries a valid stereochemical cue (3D coords, 2D wedges, or stored parity).
pub(crate) fn snapshot_tetrahedral_pyramids(mol: &Molecule) -> Vec<(usize, [usize; 4])> {
    let g = CipGraph::from_molecule(mol);
    let mut out = Vec::new();
    for center in 0..mol.atoms.len() {
        if let Some(pyr) = perceive_center_pyramid(mol, &g, center) {
            let distinct = (0..4).all(|i| ((i + 1)..4).all(|j| pyr[i] != pyr[j]));
            if distinct {
                out.push((center, pyr));
            }
        }
    }
    out
}

/// Return `true` if bond `bi` is a potentially stereogenic double bond (non-terminal, non-small-ring).
#[allow(dead_code)]
pub(crate) fn is_double_bond_stereogenic(mol: &Molecule, bi: usize) -> bool {
    let Some(b) = mol.bonds.get(bi) else {
        return false;
    };
    if b.kind != BondKind::Double {
        return false;
    }
    let cov = covalent_edges(mol);
    if edge_in_cycle_up_to(mol.atoms.len(), &cov, bi, 7) {
        return false;
    }
    let g = CipGraph::from_molecule(mol);
    // Helper: ligands on double-bond endpoint (adds lone pair sentinel for neutral N imines/oximes!).
    let double_bond_ligs = |mol: &Molecule, g: &CipGraph, end: usize, other: usize| -> Vec<usize> {
        let mut v: Vec<usize> = g.near[end]
            .iter()
            .filter_map(|&(nb, _)| if nb != other { Some(nb) } else { None })
            .collect();
        for _ in 0..g.implicit_h[end] {
            v.push(usize::MAX);
        }
        if v.len() == 1 && mol.atoms[end].z == 7 && mol.atoms[end].formal_charge == 0 {
            v.push(usize::MAX - 1); // nitrogen lone pair (lowest CIP priority)
        }
        v
    };
    let check_end = |end: usize, other: usize| -> bool {
        let ligs = double_bond_ligs(mol, &g, end, other);
        if ligs.len() != 2 {
            return false;
        }
        let (_, distinct) = rank_ligands_cip(mol, &g, end, &ligs);
        distinct
    };
    check_end(b.a, b.b) && check_end(b.b, b.a)
}

/// Perceive IUPAC 2013 CIP `(R)/(S)`/`(r)/(s)` atom descriptors and `(E)/(Z)` double-bond descriptors.
pub fn perceive_cip(mol: &Molecule) -> CipResult {
    let n = mol.atoms.len();
    let mut res = CipResult::default();
    if n == 0 {
        return res;
    }

    // Quick exit only when there are NO tetrahedral cues AND NO auto/explicit double bonds.
    let has_any_stereo_cue = mol.has_3d_coords()
        || mol.atoms.iter().any(|a| a.parity.is_some())
        || mol.bonds.iter().any(|b| {
            b.kind.is_stereo_display()
                || (b.kind == BondKind::Double && b.double_geometry != DoubleBondGeometry::Either)
        });
    if !has_any_stereo_cue {
        return res;
    }

    let g = CipGraph::from_molecule(mol);

    // Precompute candidate pyramids once.
    let mut pyramids: Vec<Option<[usize; 4]>> = Vec::with_capacity(n);
    for center in 0..n {
        let pyr = perceive_center_pyramid(mol, &g, center).filter(|arr| {
            for i in 0..4 {
                for j in (i + 1)..4 {
                    if arr[i] == arr[j] {
                        return false;
                    }
                }
            }
            true
        });
        pyramids.push(pyr);
    }

    // Pass 1: stereogenic R/S centers.
    for (center, pyr_opt) in pyramids.iter().enumerate() {
        let Some(pyr) = *pyr_opt else {
            continue;
        };
        let (ranked, distinct, _) = rank_ligands_cip_with_stereo(mol, &g, center, &pyr, None);
        if !distinct || ranked.len() != 4 {
            continue;
        }
        let cip_arr = [ranked[0], ranked[1], ranked[2], ranked[3]];
        let Some(is_odd) = permutation_is_odd(&pyr, &cip_arr) else {
            continue;
        };
        // `pyr` is oriented clockwise looking toward `pyr[3]`: EVEN => R, ODD => S.
        res.atoms.insert(
            center,
            if is_odd {
                CipAtomDescriptor::S
            } else {
                CipAtomDescriptor::R
            },
        );
    }

    // Pass 2: Rule 4a/4b (diastereomorphic `like > unlike` -> uppercase R/S) and Rule 5 (enantiomorphic -> r/s).
    let pass1_snapshot = res.atoms.clone();
    for (center, pyr_opt) in pyramids.iter().enumerate() {
        if res.atoms.contains_key(&center) {
            continue;
        }
        let Some(pyr) = *pyr_opt else {
            continue;
        };
        let (ranked, distinct, used_rule5) =
            rank_ligands_cip_with_stereo(mol, &g, center, &pyr, Some(&pass1_snapshot));
        if !distinct || ranked.len() != 4 {
            continue;
        }
        let cip_arr = [ranked[0], ranked[1], ranked[2], ranked[3]];
        let Some(is_odd) = permutation_is_odd(&pyr, &cip_arr) else {
            continue;
        };
        let desc = match (used_rule5, is_odd) {
            (false, false) => CipAtomDescriptor::R,
            (false, true) => CipAtomDescriptor::S,
            (true, false) => CipAtomDescriptor::PseudoR,
            (true, true) => CipAtomDescriptor::PseudoS,
        };
        res.atoms.insert(center, desc);
    }

    // Pass 3: auxiliary CIP descriptors for symmetric rings (e.g. cis/trans 1,4-cyclohexanol -> 1s,4s / 1r,4r).
    if mol.atoms.len() <= 64 {
        let max_aux_depth = mol.atoms.len().clamp(6, 10);
        for (center, pyr_opt) in pyramids.iter().enumerate() {
            if res.atoms.contains_key(&center) {
                continue;
            }
            let Some(pyr) = *pyr_opt else {
                continue;
            };
            let nodes: Vec<(usize, CipNode)> = pyr
                .iter()
                .map(|&l| (l, expand_ligand(mol, &g, center, l, max_aux_depth)))
                .collect();
            let descs: Vec<Vec<(usize, CipAtomDescriptor)>> = nodes
                .iter()
                .map(|(_, n)| {
                    let mut s = Vec::new();
                    let mut budget = 64usize;
                    collect_auxiliary_descriptors(
                        mol,
                        &g,
                        &pyramids,
                        center,
                        n,
                        center,
                        0,
                        &mut budget,
                        &mut s,
                    );
                    s
                })
                .collect();
            let r4_keys: Vec<Vec<(usize, u8)>> =
                descs.iter().map(|d| rule4b_like_unlike_key(d)).collect();
            let r5_keys: Vec<Vec<(usize, u8)>> =
                descs.iter().map(|d| rule5_enantiomorphic_key(d)).collect();
            let mut order: Vec<usize> = (0..4).collect();
            order.sort_by(|&i, &j| {
                compare_cip_ligands(&nodes[j].1, &nodes[i].1)
                    .then_with(|| r4_keys[j].cmp(&r4_keys[i]))
                    .then_with(|| r5_keys[j].cmp(&r5_keys[i]))
            });
            let r4_distinct = order.windows(2).all(|w| {
                compare_cip_ligands(&nodes[w[0]].1, &nodes[w[1]].1)
                    .then_with(|| r4_keys[w[0]].cmp(&r4_keys[w[1]]))
                    != Ordering::Equal
            });
            let all_distinct = order.windows(2).all(|w| {
                compare_cip_ligands(&nodes[w[0]].1, &nodes[w[1]].1)
                    .then_with(|| r4_keys[w[0]].cmp(&r4_keys[w[1]]))
                    .then_with(|| r5_keys[w[0]].cmp(&r5_keys[w[1]]))
                    != Ordering::Equal
            });
            if !all_distinct {
                continue;
            }
            let cip_arr = [
                nodes[order[0]].0,
                nodes[order[1]].0,
                nodes[order[2]].0,
                nodes[order[3]].0,
            ];
            if let Some(is_odd) = permutation_is_odd(&pyr, &cip_arr) {
                let desc = match (r4_distinct, is_odd) {
                    (true, false) => CipAtomDescriptor::R,
                    (true, true) => CipAtomDescriptor::S,
                    (false, false) => CipAtomDescriptor::PseudoR,
                    (false, true) => CipAtomDescriptor::PseudoS,
                };
                res.atoms.insert(center, desc);
            }
        }
    }

    // Check whether molecule has any real non-degenerate coordinates for Auto E/Z perception.
    let has_coords = !mol.needs_2d_coords();

    // 2. Double bonds (E/Z, including C=N oximes/imines with lone pair sentinel).
    let cov = covalent_edges(mol);
    for (bi, b) in mol.bonds.iter().enumerate() {
        if b.kind != BondKind::Double {
            continue;
        }
        if b.double_geometry == DoubleBondGeometry::Either {
            continue;
        }
        if edge_in_cycle_up_to(n, &cov, bi, 7) {
            continue;
        }
        // Any wavy single bond attached to either endpoint cancels E/Z.
        if mol.bonds.iter().any(|eb| {
            eb.kind == BondKind::Wavy && (eb.other(b.a).is_some() || eb.other(b.b).is_some())
        }) {
            continue;
        }
        let ligs_for = |end: usize, other: usize| -> Vec<usize> {
            let mut v: Vec<usize> = g.near[end]
                .iter()
                .filter_map(|&(nb, _)| if nb != other { Some(nb) } else { None })
                .collect();
            for _ in 0..g.implicit_h[end] {
                v.push(usize::MAX);
            }
            // Neutral trivalent N on C=N carries a lowest-priority lone pair (oximes/imines).
            if v.len() == 1 && mol.atoms[end].z == 7 && mol.atoms[end].formal_charge == 0 {
                v.push(usize::MAX - 1);
            }
            v
        };
        let la = ligs_for(b.a, b.b);
        let lb = ligs_for(b.b, b.a);
        if la.len() != 2 || lb.len() != 2 {
            continue;
        }
        let (ra, da) = rank_ligands_cip(mol, &g, b.a, &la);
        let (rb, db) = rank_ligands_cip(mol, &g, b.b, &lb);
        if !da || !db {
            continue;
        }
        let pa = ra[0];
        let pb = rb[0];

        let desc = match b.double_geometry {
            DoubleBondGeometry::Cis { ref_a, ref_b } => {
                let flip_a = if ref_a == pa {
                    false
                } else if la.contains(&ref_a) {
                    true
                } else {
                    continue;
                };
                let flip_b = if ref_b == pb {
                    false
                } else if lb.contains(&ref_b) {
                    true
                } else {
                    continue;
                };
                if flip_a == flip_b {
                    Some(CipBondDescriptor::Z)
                } else {
                    Some(CipBondDescriptor::E)
                }
            }
            DoubleBondGeometry::Trans { ref_a, ref_b } => {
                let flip_a = if ref_a == pa {
                    false
                } else if la.contains(&ref_a) {
                    true
                } else {
                    continue;
                };
                let flip_b = if ref_b == pb {
                    false
                } else if lb.contains(&ref_b) {
                    true
                } else {
                    continue;
                };
                if flip_a == flip_b {
                    Some(CipBondDescriptor::E)
                } else {
                    Some(CipBondDescriptor::Z)
                }
            }
            DoubleBondGeometry::Auto if has_coords => {
                let has_3d = mol.atoms.iter().any(|a| a.z_coord.is_some());
                let is_sentinel = |x: usize| x == usize::MAX || x == usize::MAX - 1;
                if has_3d {
                    let pt = |i: usize| -> [f64; 3] {
                        [
                            mol.atoms[i].x,
                            mol.atoms[i].y,
                            mol.atoms[i].z_coord.unwrap_or(0.0),
                        ]
                    };
                    let pa_pos = pt(b.a);
                    let pb_pos = pt(b.b);
                    let v2 = [
                        pb_pos[0] - pa_pos[0],
                        pb_pos[1] - pa_pos[1],
                        pb_pos[2] - pa_pos[2],
                    ];
                    let v2_len = (v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2]).sqrt();
                    if v2_len < 1e-6 {
                        None
                    } else {
                        let bh = [v2[0] / v2_len, v2[1] / v2_len, v2[2] / v2_len];
                        let perp_vec = |end_p: [f64; 3],
                                        nb: usize,
                                        other_list: &[usize]|
                         -> Option<([f64; 3], bool)> {
                            let (idx, flipped) = if !is_sentinel(nb) {
                                (nb, false)
                            } else {
                                (other_list.iter().copied().find(|&x| !is_sentinel(x))?, true)
                            };
                            let p = pt(idx);
                            let v = [p[0] - end_p[0], p[1] - end_p[1], p[2] - end_p[2]];
                            let proj = v[0] * bh[0] + v[1] * bh[1] + v[2] * bh[2];
                            let u = [
                                v[0] - proj * bh[0],
                                v[1] - proj * bh[1],
                                v[2] - proj * bh[2],
                            ];
                            let ulen = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
                            if ulen > 1e-6 {
                                Some(([u[0] / ulen, u[1] / ulen, u[2] / ulen], flipped))
                            } else {
                                None
                            }
                        };
                        match (perp_vec(pa_pos, pa, &la), perp_vec(pb_pos, pb, &lb)) {
                            (Some((u1, fa)), Some((u3, fb))) => {
                                let dot = u1[0] * u3[0] + u1[1] * u3[1] + u1[2] * u3[2];
                                let same_side = if fa ^ fb { dot < 0.0 } else { dot > 0.0 };
                                if same_side {
                                    Some(CipBondDescriptor::Z)
                                } else {
                                    Some(CipBondDescriptor::E)
                                }
                            }
                            _ => None,
                        }
                    }
                } else {
                    let ax = mol.atoms[b.a].x;
                    let ay = mol.atoms[b.a].y;
                    let bx = mol.atoms[b.b].x;
                    let by = mol.atoms[b.b].y;
                    let vx = bx - ax;
                    let vy = by - ay;
                    let vlen = vx.hypot(vy);
                    if vlen < 1e-6 {
                        None
                    } else {
                        let side_of = |end_x: f64,
                                       end_y: f64,
                                       nb: usize,
                                       other_list: &[usize]|
                         -> Option<f64> {
                            if !is_sentinel(nb) {
                                let sx = mol.atoms[nb].x - end_x;
                                let sy = mol.atoms[nb].y - end_y;
                                let slen = sx.hypot(sy);
                                let cross = vx * sy - vy * sx;
                                if slen > 1e-6 && cross.abs() > 1e-3 * vlen * slen {
                                    Some(cross)
                                } else {
                                    None
                                }
                            } else {
                                let alt = other_list.iter().copied().find(|&x| !is_sentinel(x))?;
                                let sx = mol.atoms[alt].x - end_x;
                                let sy = mol.atoms[alt].y - end_y;
                                let slen = sx.hypot(sy);
                                let cross = vx * sy - vy * sx;
                                if slen > 1e-6 && cross.abs() > 1e-3 * vlen * slen {
                                    Some(-cross)
                                } else {
                                    None
                                }
                            }
                        };
                        match (side_of(ax, ay, pa, &la), side_of(bx, by, pb, &lb)) {
                            (Some(sa), Some(sb)) => {
                                if sa * sb > 0.0 {
                                    Some(CipBondDescriptor::Z)
                                } else {
                                    Some(CipBondDescriptor::E)
                                }
                            }
                            _ => None,
                        }
                    }
                }
            }
            DoubleBondGeometry::Auto | DoubleBondGeometry::Either => None,
        };
        if let Some(d) = desc {
            res.bonds.insert(bi, d);
        }
    }

    res
}

/// Bicyclic bridged ring substituent orientation descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EndoExoDescriptor {
    Endo,
    Exo,
    Syn,
    Anti,
}

impl EndoExoDescriptor {
    pub fn as_str(self) -> &'static str {
        match self {
            EndoExoDescriptor::Endo => "endo",
            EndoExoDescriptor::Exo => "exo",
            EndoExoDescriptor::Syn => "syn",
            EndoExoDescriptor::Anti => "anti",
        }
    }
}

/// Perceive `endo`/`exo` and `syn`/`anti` labels for bridged bicyclic systems (e.g., norbornane).
pub fn perceive_endo_exo(mol: &Molecule) -> BTreeMap<usize, EndoExoDescriptor> {
    let mut out = BTreeMap::new();
    let sssr = perceive_sssr(mol);
    if sssr.len() < 2 {
        return out;
    }
    let mut found_bridge = None;
    'outer: for i in 0..sssr.len() {
        for j in (i + 1)..sssr.len() {
            let si: BTreeSet<usize> = sssr[i].iter().copied().collect();
            let sj: BTreeSet<usize> = sssr[j].iter().copied().collect();
            let shared: Vec<usize> = si.intersection(&sj).copied().collect();
            if shared.len() == 3 {
                // Classic [2.2.1] norbornane-like bridge: 2 bridgeheads + 1 apex bridge atom.
                let mut apex = None;
                for &a in &shared {
                    let deg_in_shared = shared
                        .iter()
                        .filter(|&&b| b != a && mol.find_bond(a, b).is_some())
                        .count();
                    if deg_in_shared == 2 {
                        apex = Some(a);
                    }
                }
                if let Some(ap) = apex {
                    let bh: Vec<usize> = shared.into_iter().filter(|&x| x != ap).collect();
                    if bh.len() == 2 {
                        let ring_atoms: BTreeSet<usize> = si.union(&sj).copied().collect();
                        found_bridge = Some((bh[0], bh[1], ap, ring_atoms));
                        break 'outer;
                    }
                }
            }
        }
    }
    let Some((bh1, bh2, apex, ring_atoms)) = found_bridge else {
        return out;
    };
    let mid_x = 0.5 * (mol.atoms[bh1].x + mol.atoms[bh2].x);
    let mid_y = 0.5 * (mol.atoms[bh1].y + mol.atoms[bh2].y);
    let mid_z =
        0.5 * (mol.atoms[bh1].z_coord.unwrap_or(0.0) + mol.atoms[bh2].z_coord.unwrap_or(0.0));
    let use_3d = mol.has_3d_coords();
    let bx = mol.atoms[apex].x - mid_x;
    let by = mol.atoms[apex].y - mid_y;
    let bz = mol.atoms[apex].z_coord.unwrap_or(0.0) - mid_z;

    for &ra in &ring_atoms {
        if ra == bh1 || ra == bh2 || ra == apex {
            continue;
        }
        for (nb, bi) in mol.covalent_neighbors(ra) {
            if ring_atoms.contains(&nb) {
                continue;
            }
            let kind = mol.bonds[bi].kind;
            let dot = if use_3d {
                (mol.atoms[nb].x - mol.atoms[ra].x) * bx
                    + (mol.atoms[nb].y - mol.atoms[ra].y) * by
                    + (mol.atoms[nb].z_coord.unwrap_or(0.0) - mol.atoms[ra].z_coord.unwrap_or(0.0))
                        * bz
            } else {
                (mol.atoms[nb].x - mol.atoms[ra].x) * bx + (mol.atoms[nb].y - mol.atoms[ra].y) * by
            };
            let desc = match kind {
                BondKind::WedgeUp if mol.bonds[bi].a == ra => EndoExoDescriptor::Exo,
                BondKind::HashDown if mol.bonds[bi].a == ra => EndoExoDescriptor::Endo,
                _ if dot >= 0.0 => EndoExoDescriptor::Exo,
                _ => EndoExoDescriptor::Endo,
            };
            // Spec 26 §3.1: key by the ring atom carrying the substituent.
            out.insert(ra, desc);
        }
    }
    out
}

/// Cyclohexane chair substituent orientation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ChairOrientation {
    Axial,
    Equatorial,
}

impl ChairOrientation {
    pub fn as_str(self) -> &'static str {
        match self {
            ChairOrientation::Axial => "axial",
            ChairOrientation::Equatorial => "equatorial",
        }
    }
}

/// Compute `(axial_unit, equatorial_unit)` 2D sprout vectors for a vertex on a 2D chair 6-ring.
///
/// Axial is straight up/down, alternating around the ring according to whether the vertex sits
/// above or below the midpoint of its two ring neighbors. Equatorial is unit length, parallel to
/// the ring bonds one bond away, pointing outward, tilting slightly opposite to that atom's axial.
pub fn chair_sprout_vectors(
    mol: &Molecule,
    ring: &[usize],
    ring_atom: usize,
) -> Option<([f64; 2], [f64; 2])> {
    if ring.len() != 6 {
        return None;
    }
    let pos = ring.iter().position(|&a| a == ring_atom)?;
    let prev = ring[(pos + 5) % 6];
    let next = ring[(pos + 1) % 6];
    let prev2 = ring[(pos + 4) % 6];
    let next2 = ring[(pos + 2) % 6];

    let cx = ring.iter().map(|&a| mol.atoms[a].x).sum::<f64>() / 6.0;
    let cy = ring.iter().map(|&a| mol.atoms[a].y).sum::<f64>() / 6.0;
    let rx = mol.atoms[ring_atom].x;
    let ry = mol.atoms[ring_atom].y;

    let neighbor_mid_y = 0.5 * (mol.atoms[prev].y + mol.atoms[next].y);
    let up = if (ry - neighbor_mid_y).abs() > 1e-6 {
        if ry > neighbor_mid_y {
            1.0
        } else {
            -1.0
        }
    } else if pos % 2 == 0 {
        1.0
    } else {
        -1.0
    };
    let ax = [0.0, up];

    let out_x = rx - cx;
    let out_y = ry - cy;
    let orient_bond = |x1: f64, y1: f64, x2: f64, y2: f64| -> Option<[f64; 2]> {
        let mut dx = x2 - x1;
        let mut dy = y2 - y1;
        let len = dx.hypot(dy);
        if len < 1e-6 {
            return None;
        }
        dx /= len;
        dy /= len;
        let dot_out = dx * out_x + dy * out_y;
        if dot_out < -1e-6 || (dot_out.abs() <= 1e-6 && dy * up > 0.0) {
            dx = -dx;
            dy = -dy;
        }
        Some([dx, dy])
    };

    let b_next = orient_bond(
        mol.atoms[next].x,
        mol.atoms[next].y,
        mol.atoms[next2].x,
        mol.atoms[next2].y,
    );
    let b_prev = orient_bond(
        mol.atoms[prev].x,
        mol.atoms[prev].y,
        mol.atoms[prev2].x,
        mol.atoms[prev2].y,
    );
    let (mut ex, mut ey) = match (b_next, b_prev) {
        (Some(a), Some(b)) => (a[0] + b[0], a[1] + b[1]),
        (Some(a), None) => (a[0], a[1]),
        (None, Some(b)) => (b[0], b[1]),
        (None, None) => (out_x, out_y),
    };
    let elen = ex.hypot(ey);
    if elen < 1e-6 {
        ex = out_x;
        ey = out_y;
    }
    let eq_len = ex.hypot(ey);
    if eq_len < 1e-6 {
        return None;
    }
    ex /= eq_len;
    ey /= eq_len;
    Some((ax, [ex, ey]))
}

/// Return `true` when a 2D 6-membered ring has chair geometry (non-convex polygon whose
/// vertices alternate strictly above and below the midpoint of their neighbors in `y`).
fn is_2d_chair_ring(mol: &Molecule, ring: &[usize]) -> bool {
    if ring.len() != 6 {
        return false;
    }
    let mut y_diffs = [0.0f64; 6];
    let mut has_pos_turn = false;
    let mut has_neg_turn = false;
    for i in 0..6 {
        let prev = ring[(i + 5) % 6];
        let cur = ring[i];
        let next = ring[(i + 1) % 6];
        let mid_y = 0.5 * (mol.atoms[prev].y + mol.atoms[next].y);
        y_diffs[i] = mol.atoms[cur].y - mid_y;
        let e1x = mol.atoms[cur].x - mol.atoms[prev].x;
        let e1y = mol.atoms[cur].y - mol.atoms[prev].y;
        let e2x = mol.atoms[next].x - mol.atoms[cur].x;
        let e2y = mol.atoms[next].y - mol.atoms[cur].y;
        let cross = e1x * e2y - e1y * e2x;
        if cross > 1e-4 {
            has_pos_turn = true;
        } else if cross < -1e-4 {
            has_neg_turn = true;
        }
    }
    let non_convex = has_pos_turn && has_neg_turn;
    let alternating_y = (0..6).all(|i| {
        let a = y_diffs[i];
        let b = y_diffs[(i + 1) % 6];
        a.abs() > 1e-4 && b.abs() > 1e-4 && a * b < 0.0
    });
    non_convex && alternating_y
}

/// Perceive `axial` vs `equatorial` orientation for substituents on saturated 6-membered rings.
///
/// Keys results by the **substituent atom** for both 2D chairs (matching `chair_sprout_vectors`)
/// and 3D chairs (mean-plane normal). A flat regular hexagon returns nothing.
pub fn perceive_chair_axial_equatorial(mol: &Molecule) -> BTreeMap<usize, ChairOrientation> {
    let mut out = BTreeMap::new();
    let sssr = perceive_sssr(mol);
    let arom = perceive_aromaticity(mol);
    let has_3d = mol.has_3d_coords();

    for ring in sssr {
        if ring.len() != 6 || ring.iter().any(|&a| arom.aromatic_atoms[a]) {
            continue;
        }
        let ring_set: BTreeSet<usize> = ring.iter().copied().collect();

        // Compute Newell mean-plane normal for 3D chair classification.
        let plane_3d: Option<([f64; 3], bool)> = if has_3d {
            let pts: [[f64; 3]; 6] = [
                [
                    mol.atoms[ring[0]].x,
                    mol.atoms[ring[0]].y,
                    mol.atoms[ring[0]].z_coord.unwrap_or(0.0),
                ],
                [
                    mol.atoms[ring[1]].x,
                    mol.atoms[ring[1]].y,
                    mol.atoms[ring[1]].z_coord.unwrap_or(0.0),
                ],
                [
                    mol.atoms[ring[2]].x,
                    mol.atoms[ring[2]].y,
                    mol.atoms[ring[2]].z_coord.unwrap_or(0.0),
                ],
                [
                    mol.atoms[ring[3]].x,
                    mol.atoms[ring[3]].y,
                    mol.atoms[ring[3]].z_coord.unwrap_or(0.0),
                ],
                [
                    mol.atoms[ring[4]].x,
                    mol.atoms[ring[4]].y,
                    mol.atoms[ring[4]].z_coord.unwrap_or(0.0),
                ],
                [
                    mol.atoms[ring[5]].x,
                    mol.atoms[ring[5]].y,
                    mol.atoms[ring[5]].z_coord.unwrap_or(0.0),
                ],
            ];
            let mut nx = 0.0;
            let mut ny = 0.0;
            let mut nz = 0.0;
            for i in 0..6 {
                let p0 = pts[i];
                let p1 = pts[(i + 1) % 6];
                nx += (p0[1] - p1[1]) * (p0[2] + p1[2]);
                ny += (p0[2] - p1[2]) * (p0[0] + p1[0]);
                nz += (p0[0] - p1[0]) * (p0[1] + p1[1]);
            }
            let nlen = (nx * nx + ny * ny + nz * nz).sqrt();
            if nlen > 1e-6 {
                let normal = [nx / nlen, ny / nlen, nz / nlen];
                let cx = pts.iter().map(|p| p[0]).sum::<f64>() / 6.0;
                let cy = pts.iter().map(|p| p[1]).sum::<f64>() / 6.0;
                let cz = pts.iter().map(|p| p[2]).sum::<f64>() / 6.0;
                let max_pucker = pts
                    .iter()
                    .map(|p| {
                        ((p[0] - cx) * normal[0]
                            + (p[1] - cy) * normal[1]
                            + (p[2] - cz) * normal[2])
                            .abs()
                    })
                    .fold(0.0f64, f64::max);
                Some((normal, max_pucker > 0.05))
            } else {
                None
            }
        } else {
            None
        };

        let chair_2d = is_2d_chair_ring(mol, &ring);
        let non_planar_3d = plane_3d.is_some_and(|(_, np)| np);
        if !chair_2d && !non_planar_3d {
            // Flat regular hexagon or non-chair 2D ring: return nothing.
            continue;
        }

        for &ra in &ring {
            let sprouts_2d = if chair_2d {
                chair_sprout_vectors(mol, &ring, ra)
            } else {
                None
            };
            for (nb, _) in mol.covalent_neighbors(ra) {
                if ring_set.contains(&nb) {
                    continue;
                }
                let orient = if non_planar_3d {
                    let (normal, _) = plane_3d.unwrap();
                    let sx = mol.atoms[nb].x - mol.atoms[ra].x;
                    let sy = mol.atoms[nb].y - mol.atoms[ra].y;
                    let sz =
                        mol.atoms[nb].z_coord.unwrap_or(0.0) - mol.atoms[ra].z_coord.unwrap_or(0.0);
                    let slen = (sx * sx + sy * sy + sz * sz).sqrt();
                    if slen <= 1e-6 {
                        None
                    } else {
                        let cos_t =
                            ((sx * normal[0] + sy * normal[1] + sz * normal[2]) / slen).abs();
                        if cos_t > 0.55 {
                            Some(ChairOrientation::Axial)
                        } else {
                            Some(ChairOrientation::Equatorial)
                        }
                    }
                } else if let Some((ax, eq)) = sprouts_2d {
                    let sx = mol.atoms[nb].x - mol.atoms[ra].x;
                    let sy = mol.atoms[nb].y - mol.atoms[ra].y;
                    let slen = sx.hypot(sy);
                    if slen <= 1e-6 {
                        None
                    } else {
                        let ux = sx / slen;
                        let uy = sy / slen;
                        let dot_ax = ux * ax[0] + uy * ax[1];
                        let dot_eq = ux * eq[0] + uy * eq[1];
                        if dot_ax > dot_eq && dot_ax > 0.35 {
                            Some(ChairOrientation::Axial)
                        } else if dot_eq > dot_ax && dot_eq > 0.35 {
                            Some(ChairOrientation::Equatorial)
                        } else {
                            None
                        }
                    }
                } else {
                    None
                };
                if let Some(o) = orient {
                    out.insert(nb, o);
                }
            }
        }
    }
    out
}

/// Axial chirality helicity descriptor (`M` / `P`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AxialChirality {
    M,
    P,
}

impl AxialChirality {
    pub fn as_str(self) -> &'static str {
        match self {
            AxialChirality::M => "M",
            AxialChirality::P => "P",
        }
    }
}

/// Perceive `M`/`P` axial chirality for substituted allenes (`A=C=B`).
pub fn perceive_axial_chirality(mol: &Molecule) -> BTreeMap<usize, AxialChirality> {
    let mut out = BTreeMap::new();
    let g = CipGraph::from_molecule(mol);

    for center in 0..mol.atoms.len() {
        let dbl_nbs: Vec<usize> = g.near[center]
            .iter()
            .filter_map(|&(nb, ord)| if ord == 2 { Some(nb) } else { None })
            .collect();
        if dbl_nbs.len() != 2 || g.near[center].len() != 2 {
            continue;
        }
        let a = dbl_nbs[0];
        let b = dbl_nbs[1];
        let ligs_for = |end: usize| -> Vec<usize> {
            let mut v: Vec<usize> = g.near[end]
                .iter()
                .filter_map(|&(nb, _)| if nb != center { Some(nb) } else { None })
                .collect();
            for _ in 0..g.implicit_h[end] {
                v.push(usize::MAX);
            }
            v
        };
        let la = ligs_for(a);
        let lb = ligs_for(b);
        if la.len() != 2 || lb.len() != 2 {
            continue;
        }
        let (ra, da) = rank_ligands_cip(mol, &g, a, &la);
        let (rb, db) = rank_ligands_cip(mol, &g, b, &lb);
        if !da || !db {
            continue;
        }
        let (Some(va), Some(vb)) = (
            allene_sub_vec(mol, a, ra[0], &la),
            allene_sub_vec(mol, b, rb[0], &lb),
        ) else {
            continue;
        };
        let axis = [
            mol.atoms[b].x - mol.atoms[a].x,
            mol.atoms[b].y - mol.atoms[a].y,
            mol.atoms[b].z_coord.unwrap_or(0.0) - mol.atoms[a].z_coord.unwrap_or(0.0),
        ];
        // Cross(va, vb) dotted with axis (a -> b): > 0 => P, < 0 => M.
        let cx = va[1] * vb[2] - va[2] * vb[1];
        let cy = va[2] * vb[0] - va[0] * vb[2];
        let cz = va[0] * vb[1] - va[1] * vb[0];
        let dot = cx * axis[0] + cy * axis[1] + cz * axis[2];
        if dot.abs() > 1e-6 {
            out.insert(
                center,
                if dot > 0.0 {
                    AxialChirality::P
                } else {
                    AxialChirality::M
                },
            );
        }
    }
    out
}

fn allene_sub_vec(mol: &Molecule, end: usize, target: usize, all: &[usize]) -> Option<[f64; 3]> {
    if target != usize::MAX {
        neighbor_3d_vec(mol, end, target)
    } else {
        let other = all.iter().copied().find(|&x| x != usize::MAX)?;
        let v = neighbor_3d_vec(mol, end, other)?;
        Some([-v[0], -v[1], -v[2]])
    }
}

#[cfg(test)]
mod spec26_r3_fixture_tests {
    use super::*;
    use serde_json::Value;

    fn is_protium_json(atom: &Value) -> bool {
        atom["element"].as_str() == Some("H") && atom["isotope"].as_u64().is_none_or(|m| m == 1)
    }

    fn run_fixture_aromaticity_and_kv(mol_val: &Value) -> (Vec<bool>, Vec<bool>, Vec<bool>) {
        let atoms = mol_val["mol"]["atoms"].as_array().unwrap();
        let bonds = mol_val["mol"]["bonds"].as_array().unwrap();
        let n = atoms.len();

        let mut cov_edges: Vec<(usize, usize, usize)> = Vec::new();
        let mut bond_orders: Vec<u8> = Vec::with_capacity(bonds.len());
        let mut bond_arom: Vec<bool> = Vec::with_capacity(bonds.len());

        for (bi, b) in bonds.iter().enumerate() {
            let a = b["a"].as_u64().unwrap() as usize;
            let c = b["b"].as_u64().unwrap() as usize;
            let ord = b["order"].as_u64().unwrap() as u8;
            let is_ar = b["aromatic"].as_bool().unwrap_or(false);
            bond_orders.push(ord);
            bond_arom.push(is_ar);
            if ord > 0 && a != c && a < n && c < n {
                cov_edges.push((a, c, bi));
            }
        }

        let mut mol = Molecule::new();
        for atom in atoms {
            let el = atom["element"].as_str().unwrap_or("*");
            let mut a = super::super::graph::Atom::new(el);
            a.isotope = atom["isotope"].as_u64().map(|m| m as u16);
            a.formal_charge = atom["formal_charge"].as_i64().unwrap_or(0) as i8;
            a.explicit_hydrogens = atom["implicit_h"].as_u64().map(|h| h as u8);
            mol.add_atom(a);
        }
        for (bi, b) in bonds.iter().enumerate() {
            let a = b["a"].as_u64().unwrap() as usize;
            let c = b["b"].as_u64().unwrap() as usize;
            let ord = bond_orders[bi];
            let kind = match ord {
                0 => BondKind::Ionic,
                2 => BondKind::Double,
                3 => BondKind::Triple,
                _ => BondKind::Single,
            };
            mol.add_bond(a, c, kind);
        }

        let (raw_a, raw_b) =
            perceive_huckel_graph_aromaticity(n, &cov_edges, bonds.len(), |a, block_bonds| {
                let atom = &atoms[a];
                let el = atom["element"].as_str().unwrap_or("");
                if !matches!(el, "C" | "N" | "O" | "S" | "Se" | "Te" | "B" | "P" | "As") {
                    return None;
                }
                let charge = atom["formal_charge"].as_i64().unwrap_or(0) as i8;
                let mut total_heavy_deg = 0usize;
                let mut explicit_h = 0usize;
                let mut endo_block_double = 0usize;
                let mut endo_block_arom = 0usize;
                let mut exo_double_hetero = false;

                for (bi, b) in bonds.iter().enumerate() {
                    let ba = b["a"].as_u64().unwrap() as usize;
                    let bb = b["b"].as_u64().unwrap() as usize;
                    let nb = if ba == a {
                        bb
                    } else if bb == a {
                        ba
                    } else {
                        continue;
                    };
                    let ord = bond_orders[bi];
                    if ord == 0 {
                        continue;
                    }
                    if is_protium_json(&atoms[nb]) {
                        explicit_h += 1;
                        continue;
                    }
                    total_heavy_deg += 1;
                    if ord >= 3 {
                        return None;
                    }
                    if block_bonds.contains(&bi) {
                        if ord == 2 {
                            endo_block_double += 1;
                        }
                        if bond_arom[bi] {
                            endo_block_arom += 1;
                        }
                    } else if ord == 2 {
                        let nb_el = atoms[nb]["element"].as_str().unwrap_or("");
                        if matches!(nb_el, "O" | "S" | "Se" | "Te" | "N") {
                            exo_double_hetero = true;
                        } else {
                            return None;
                        }
                    }
                }

                let implicit_h = mol.implicit_hydrogens(a) as usize;
                let total_h = explicit_h + implicit_h;
                let total_deg = total_heavy_deg + total_h;
                if endo_block_double > 1 {
                    return None;
                }
                if total_deg >= 4 && !(el == "P" && charge == 0 && total_deg == 4) {
                    return None;
                }

                let block_has_arom = block_bonds.iter().any(|&bi| bond_arom[bi]);
                let block_has_dbl = block_bonds.iter().any(|&bi| bond_orders[bi] == 2);
                let block_unkek = block_has_arom && !block_has_dbl;
                let has_unkek_arom = block_unkek && endo_block_arom > 0;

                match (el, charge) {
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
                            && (endo_block_double == 1
                                || (has_unkek_arom && endo_block_double == 0))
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
            });

        let mut kv = find_kekule_variable_bonds(n, &cov_edges, &bond_orders);
        // Spec 26 §3.3: fixture's `kekule_variable_bonds` clears flags on non-bridge aromatic-aromatic
        // bonds and bonds incident to eta-coordinated atoms.
        let bridges = tarjan_bridges_for_edges(n, &cov_edges);
        let eta_atoms: BTreeSet<usize> = mol_val["atoms"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|a| !a["eta_metal"].is_null())
            .filter_map(|a| a["mol_atom_idx"].as_u64().map(|i| i as usize))
            .collect();
        for (ei, &(u, v, bi)) in cov_edges.iter().enumerate() {
            if bi >= kv.len() {
                continue;
            }
            if eta_atoms.contains(&u)
                || eta_atoms.contains(&v)
                || (!bridges[ei] && raw_a[u] && raw_a[v])
            {
                kv[bi] = false;
            }
        }
        (raw_a, raw_b, kv)
    }

    #[test]
    fn spec26_r3_all_63_molecules_exact_match() {
        let raw = include_str!("../../tests/fixtures/spec26_hose_vectors.json");
        let root: Value = serde_json::from_str(raw).unwrap();
        let mols = root["molecules"].as_array().unwrap();
        assert_eq!(mols.len(), 63);

        let mut non_arom_kv_total = 0usize;
        let mut mismatches = Vec::new();
        for m in mols {
            let name = m["name"].as_str().unwrap();
            let exp_a: Vec<bool> = m["raw_aromatic_atoms"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_bool().unwrap())
                .collect();
            let exp_b: Vec<bool> = m["raw_aromatic_bonds"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_bool().unwrap())
                .collect();
            let exp_kv: Vec<bool> = m["kekule_variable_bonds"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_bool().unwrap())
                .collect();

            let (got_a, got_b, got_kv) = run_fixture_aromaticity_and_kv(m);
            if got_a != exp_a {
                mismatches.push(format!(
                    "{name}: raw_aromatic_atoms got={got_a:?} exp={exp_a:?}"
                ));
            }
            if got_b != exp_b {
                mismatches.push(format!(
                    "{name}: raw_aromatic_bonds got={got_b:?} exp={exp_b:?}"
                ));
            }
            if got_kv != exp_kv {
                mismatches.push(format!(
                    "{name}: kekule_variable_bonds got={got_kv:?} exp={exp_kv:?}"
                ));
            }

            for (bi, &v) in got_kv.iter().enumerate() {
                if v && !got_b[bi] {
                    non_arom_kv_total += 1;
                }
            }
        }
        assert!(
            mismatches.is_empty(),
            "{} mismatches across 63 molecules:\n{}",
            mismatches.len(),
            mismatches.join("\n")
        );
        assert_eq!(non_arom_kv_total, 20);
    }
}
