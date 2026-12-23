//! Clean-room 2D and 3D molecular coordinate generation.
//!
//! Provenance: original clean-room layout engine using trigonometric regular polygons
//! for rings, BFS substituent placement along widest angular gaps, bounded
//! spring-repulsion overlap relaxation, and planar projection for aromatic rings in 3D.

use super::graph::{
    covalent_radius, is_metal, BondKind, DoubleBondGeometry, Molecule, TetrahedralParity,
};
use super::stereo::{perceive_aromaticity, perceive_sssr, snapshot_tetrahedral_pyramids};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::f64::consts::PI;

/// Standard ACS bond length in Ångström.
pub const ACS_BOND_LENGTH_ANGSTROM: f64 = 1.54;

/// Standard ACS bond length in PostScript points.
pub const ACS_BOND_LENGTH_PT: f64 = 14.4;

/// Conversion factor from Ångström to PostScript points at ACS scale.
pub const ANGSTROM_TO_PT: f64 = ACS_BOND_LENGTH_PT / ACS_BOND_LENGTH_ANGSTROM;

/// Generate clean 2D coordinates at the default ACS bond length (`1.54 Å`).
pub fn clean_2d(mol: &mut Molecule) {
    clean_2d_with_bond_length(mol, ACS_BOND_LENGTH_ANGSTROM);
}

/// Build an adjacency list `(neighbor_atom, bond_index)` excluding hydrogen/ionic bonds in `O(N + M)`.
fn build_adj(mol: &Molecule) -> Vec<Vec<(usize, usize)>> {
    let mut adj = vec![Vec::new(); mol.atoms.len()];
    for (bi, b) in mol.bonds.iter().enumerate() {
        if matches!(b.kind, BondKind::Hydrogen | BondKind::Ionic) {
            continue;
        }
        if b.a < adj.len() && b.b < adj.len() {
            adj[b.a].push((b.b, bi));
            adj[b.b].push((b.a, bi));
        }
    }
    adj
}

/// Generate clean 2D coordinates with the specified target bond length.
pub fn clean_2d_with_bond_length(mol: &mut Molecule, bond_length: f64) {
    let n = mol.atoms.len();
    if n == 0 {
        return;
    }
    let bl = if bond_length.is_finite() && bond_length > 1e-4 {
        bond_length
    } else {
        ACS_BOND_LENGTH_ANGSTROM
    };
    if n == 1 {
        mol.atoms[0].x = 0.0;
        mol.atoms[0].y = 0.0;
        return;
    }

    let adj = build_adj(mol);
    // Fast linear zig-zag path for very large acyclic chains (e.g., 1,000+ atoms).
    let sssr = if n <= 400 {
        perceive_sssr(mol)
    } else {
        Vec::new()
    };
    let comps = mol.connected_components();

    let mut atom_rings: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (ri, ring) in sssr.iter().enumerate() {
        for &a in ring {
            if a < n {
                atom_rings[a].push(ri);
            }
        }
    }

    let mut x_cursor = 0.0;
    let gap = bl * 2.2;

    for comp in comps {
        let comp_set: BTreeSet<usize> = comp.iter().copied().collect();
        let mut placed = vec![false; n];
        let mut pos = vec![(0.0f64, 0.0f64); n];

        let mut comp_rings: Vec<usize> = Vec::new();
        for (ri, ring) in sssr.iter().enumerate() {
            if ring.iter().all(|a| comp_set.contains(a)) {
                comp_rings.push(ri);
            }
        }

        let mut placed_rings = vec![false; sssr.len()];
        let mut bfs_queue = VecDeque::new();

        if let Some(&seed_ri) = comp_rings.iter().max_by_key(|&&ri| sssr[ri].len()) {
            let ring = &sssr[seed_ri];
            let k = ring.len();
            let r = bl / (2.0 * (PI / k as f64).sin());
            let phase = if k.is_multiple_of(2) {
                PI / 2.0 + PI / k as f64
            } else {
                PI / 2.0
            };
            for (i, &a) in ring.iter().enumerate() {
                let ang = phase + 2.0 * PI * (i as f64) / (k as f64);
                pos[a] = (r * ang.cos(), r * ang.sin());
                placed[a] = true;
                bfs_queue.push_back(a);
            }
            placed_rings[seed_ri] = true;

            let mut progress = true;
            while progress {
                progress = false;
                for &ri in &comp_rings {
                    if placed_rings[ri] {
                        continue;
                    }
                    let ring = &sssr[ri];
                    let placed_idx: Vec<usize> =
                        (0..ring.len()).filter(|&i| placed[ring[i]]).collect();
                    if placed_idx.is_empty() {
                        continue;
                    }
                    place_attached_ring(ring, &placed_idx, bl, &mut pos, &mut placed);
                    for &a in ring {
                        if placed[a] {
                            bfs_queue.push_back(a);
                        }
                    }
                    placed_rings[ri] = true;
                    progress = true;
                }
            }
        } else {
            let seed = comp
                .iter()
                .copied()
                .max_by_key(|&a| adj[a].len())
                .unwrap_or(comp[0]);
            pos[seed] = (0.0, 0.0);
            placed[seed] = true;
            bfs_queue.push_back(seed);
        }

        while let Some(u) = bfs_queue.pop_front() {
            let mut unplaced_nbs: Vec<(usize, usize)> = adj[u]
                .iter()
                .copied()
                .filter(|&(v, _)| comp_set.contains(&v) && !placed[v])
                .collect();
            unplaced_nbs.sort_by_key(|&(v, _)| v);
            if unplaced_nbs.is_empty() {
                continue;
            }

            let mut occupied: Vec<f64> = adj[u]
                .iter()
                .filter_map(|&(v, _)| {
                    if placed[v] {
                        Some((pos[v].1 - pos[u].1).atan2(pos[v].0 - pos[u].0))
                    } else {
                        None
                    }
                })
                .collect();

            // Incoming parent->u and grandparent->parent vectors for extended zig-zag chains.
            let zig_hint: Option<((f64, f64), (f64, f64))> = if occupied.len() == 1 {
                adj[u]
                    .iter()
                    .find(|&&(v, _)| placed[v])
                    .and_then(|&(p, _)| {
                        let ux = pos[u].0 - pos[p].0;
                        let uy = pos[u].1 - pos[p].1;
                        let gp = adj[p].iter().find(|&&(w, _)| placed[w] && w != u);
                        gp.map(|&(g, _)| ((pos[p].0 - pos[g].0, pos[p].1 - pos[g].1), (ux, uy)))
                    })
            } else {
                None
            };

            let is_linear = adj[u]
                .iter()
                .any(|&(_, bi)| mol.bonds[bi].kind == BondKind::Triple)
                || (adj[u].len() == 2
                    && adj[u]
                        .iter()
                        .all(|&(_, bi)| mol.bonds[bi].kind == BondKind::Double));

            for (v, bi) in unplaced_nbs {
                if placed[v] {
                    continue;
                }
                let ang = if is_linear && occupied.len() == 1 {
                    occupied[0] + PI
                } else {
                    choose_next_angle(&occupied, &mol.bonds[bi].kind, zig_hint)
                };
                let step = if is_metal(mol.atoms[u].z) || is_metal(mol.atoms[v].z) {
                    let rc = (covalent_radius(mol.atoms[u].z) + covalent_radius(mol.atoms[v].z))
                        .clamp(1.2, 2.8);
                    bl * (rc / 1.50).clamp(0.95, 1.5)
                } else {
                    bl
                };
                pos[v] = (pos[u].0 + step * ang.cos(), pos[u].1 + step * ang.sin());
                placed[v] = true;
                occupied.push(ang);

                for &ri in &atom_rings[v] {
                    if !placed_rings[ri] && comp_rings.contains(&ri) {
                        let ring = &sssr[ri];
                        let placed_idx: Vec<usize> =
                            (0..ring.len()).filter(|&i| placed[ring[i]]).collect();
                        place_attached_ring(ring, &placed_idx, bl, &mut pos, &mut placed);
                        placed_rings[ri] = true;
                        for &ra in ring {
                            bfs_queue.push_back(ra);
                        }
                    }
                }
                bfs_queue.push_back(v);
            }
        }

        if comp.len() <= 250 {
            enforce_double_bond_geometry(mol, &adj, &comp_set, &mut pos);
            for _round in 0..4 {
                relax_component_2d(mol, &comp, bl, &atom_rings, &mut pos);
                let flipped = enforce_double_bond_geometry(mol, &adj, &comp_set, &mut pos);
                if !flipped && min_nonbonded_dist_2d(&comp, &mol.bonds, &pos) >= bl * 0.45 {
                    break;
                }
            }
            // Final overlap check: if enforcing a Z bend introduced a close contact, run a short
            // guarded relaxation that rejects steps flipping any explicit E/Z double bond.
            if min_nonbonded_dist_2d(&comp, &mol.bonds, &pos) < bl * 0.45 {
                relax_component_2d_preserving_ez(mol, &comp, bl, &atom_rings, &mut pos);
            }
        }

        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for &a in &comp {
            min_x = min_x.min(pos[a].0);
            max_x = max_x.max(pos[a].0);
            min_y = min_y.min(pos[a].1);
            max_y = max_y.max(pos[a].1);
        }
        let cy = 0.5 * (min_y + max_y);
        let shift_x = x_cursor - min_x;
        for &a in &comp {
            mol.atoms[a].x = pos[a].0 + shift_x;
            mol.atoms[a].y = pos[a].1 - cy;
        }
        x_cursor += (max_x - min_x).max(bl * 0.5) + gap;
    }

    if n <= 400 {
        assign_wedges_from_parity(mol);
    }
}

fn choose_next_angle(
    occupied: &[f64],
    bond_kind: &BondKind,
    zig_hint: Option<((f64, f64), (f64, f64))>,
) -> f64 {
    if occupied.is_empty() {
        return PI / 6.0;
    }
    if occupied.len() == 1 {
        let base = occupied[0];
        if *bond_kind == BondKind::Triple {
            return base + PI;
        }
        let cand_plus = base + 2.0 * PI / 3.0;
        let cand_minus = base - 2.0 * PI / 3.0;
        if let Some(((gx, gy), (ux, uy))) = zig_hint {
            let prev_turn = gx * uy - gy * ux;
            if prev_turn.abs() > 1e-6 {
                let p_turn = ux * cand_plus.sin() - uy * cand_plus.cos();
                let m_turn = ux * cand_minus.sin() - uy * cand_minus.cos();
                return if (prev_turn > 0.0 && p_turn < 0.0) || (prev_turn < 0.0 && p_turn > 0.0) {
                    cand_plus
                } else if (prev_turn > 0.0 && m_turn < 0.0) || (prev_turn < 0.0 && m_turn > 0.0) {
                    cand_minus
                } else {
                    cand_plus
                };
            }
        }
        // Without a grandparent hint, prefer extending toward +x.
        return if cand_plus.cos() >= cand_minus.cos() {
            cand_plus
        } else {
            cand_minus
        };
    }
    let mut sorted: Vec<f64> = occupied.iter().map(|a| a.rem_euclid(2.0 * PI)).collect();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut best_gap = -1.0;
    let mut best_mid = 0.0;
    for i in 0..sorted.len() {
        let a = sorted[i];
        let b = if i + 1 < sorted.len() {
            sorted[i + 1]
        } else {
            sorted[0] + 2.0 * PI
        };
        let gap = b - a;
        if gap > best_gap {
            best_gap = gap;
            best_mid = a + 0.5 * gap;
        }
    }
    best_mid
}

fn place_attached_ring(
    ring: &[usize],
    placed_idx: &[usize],
    bl: f64,
    pos: &mut [(f64, f64)],
    placed: &mut [bool],
) {
    let k = ring.len();
    let r = bl / (2.0 * (PI / k as f64).sin());

    if placed_idx.len() == 1 {
        let i0 = placed_idx[0];
        let anchor = ring[i0];
        let ax = pos[anchor].0;
        let ay = pos[anchor].1;
        let mut ox = 0.0;
        let mut oy = 0.0;
        let mut cnt = 0.0;
        for (idx, &is_p) in placed.iter().enumerate() {
            if is_p && idx != anchor {
                ox += pos[idx].0 - ax;
                oy += pos[idx].1 - ay;
                cnt += 1.0;
            }
        }
        let center_ang = if cnt > 0.0 && ox.hypot(oy) > 1e-6 {
            (-oy).atan2(-ox)
        } else {
            0.0
        };
        let cx = ax + r * center_ang.cos();
        let cy = ay + r * center_ang.sin();
        let start_ang = (ay - cy).atan2(ax - cx);
        for step in 1..k {
            let idx = (i0 + step) % k;
            let a = ring[idx];
            if !placed[a] {
                let ang = start_ang + 2.0 * PI * (step as f64) / (k as f64);
                pos[a] = (cx + r * ang.cos(), cy + r * ang.sin());
                placed[a] = true;
            }
        }
        return;
    }

    if placed_idx.len() == 2 {
        let mut i1 = placed_idx[0];
        let mut i2 = placed_idx[1];
        if (i2 + 1) % k == i1 {
            std::mem::swap(&mut i1, &mut i2);
        }
        if (i1 + 1) % k == i2 {
            let a1 = ring[i1];
            let a2 = ring[i2];
            let mx = 0.5 * (pos[a1].0 + pos[a2].0);
            let my = 0.5 * (pos[a1].1 + pos[a2].1);
            let dx = pos[a2].0 - pos[a1].0;
            let dy = pos[a2].1 - pos[a1].1;
            let edge_len = dx.hypot(dy).max(1e-6);
            let nx = -dy / edge_len;
            let ny = dx / edge_len;
            let apothem = (bl / (2.0 * (PI / k as f64).tan())).max(0.1 * bl);

            let mut sum_dot = 0.0;
            for (idx, &is_p) in placed.iter().enumerate() {
                if is_p && idx != a1 && idx != a2 {
                    sum_dot += (pos[idx].0 - mx) * nx + (pos[idx].1 - my) * ny;
                }
            }
            let sign = if sum_dot <= 0.0 { 1.0 } else { -1.0 };
            let cx = mx + sign * apothem * nx;
            let cy = my + sign * apothem * ny;
            let ang1 = (pos[a1].1 - cy).atan2(pos[a1].0 - cx);
            let ang2 = (pos[a2].1 - cy).atan2(pos[a2].0 - cx);
            let d_ang_full = (ang2 - ang1).rem_euclid(2.0 * PI);
            let step_sign = if d_ang_full <= PI { 1.0 } else { -1.0 };
            let d_ang = 2.0 * PI / (k as f64);
            let base_ang = (pos[a2].1 - cy).atan2(pos[a2].0 - cx);
            for s in 1..(k - 1) {
                let idx = (i2 + s) % k;
                let a = ring[idx];
                if !placed[a] {
                    let ang = base_ang + step_sign * d_ang * (s as f64);
                    pos[a] = (cx + r * ang.cos(), cy + r * ang.sin());
                    placed[a] = true;
                }
            }
            return;
        }
    }

    let mut cx = 0.0;
    let mut cy = 0.0;
    for &pi in placed_idx {
        cx += pos[ring[pi]].0;
        cy += pos[ring[pi]].1;
    }
    cx /= placed_idx.len() as f64;
    cy /= placed_idx.len() as f64;
    for (i, &a) in ring.iter().enumerate() {
        if !placed[a] {
            let ang = 2.0 * PI * (i as f64) / (k as f64);
            pos[a] = (cx + r * 1.15 * ang.cos(), cy + r * 1.15 * ang.sin());
            placed[a] = true;
        }
    }
}

fn enforce_double_bond_geometry(
    mol: &Molecule,
    adj: &[Vec<(usize, usize)>],
    comp_set: &BTreeSet<usize>,
    pos: &mut [(f64, f64)],
) -> bool {
    let mut flipped_any = false;
    for b in &mol.bonds {
        if b.kind != BondKind::Double || !comp_set.contains(&b.a) || !comp_set.contains(&b.b) {
            continue;
        }
        let (want_cis, ref_a, ref_b) = match b.double_geometry {
            DoubleBondGeometry::Cis { ref_a, ref_b } => (true, ref_a, ref_b),
            DoubleBondGeometry::Trans { ref_a, ref_b } => (false, ref_a, ref_b),
            _ => continue,
        };
        if !comp_set.contains(&ref_a) || !comp_set.contains(&ref_b) {
            continue;
        }
        let ax = pos[b.a].0;
        let ay = pos[b.a].1;
        let bx = pos[b.b].0;
        let by = pos[b.b].1;
        let vx = bx - ax;
        let vy = by - ay;
        let vlen2 = vx * vx + vy * vy;
        if vlen2 < 1e-9 {
            continue;
        }
        let sa = vx * (pos[ref_a].1 - ay) - vy * (pos[ref_a].0 - ax);
        let sb = vx * (pos[ref_b].1 - by) - vy * (pos[ref_b].0 - bx);
        let is_cis = sa * sb > 0.0;
        if is_cis == want_cis {
            continue;
        }

        // Check if acyclic: flip smaller branch across double-bond axis.
        let mut branch = BTreeSet::new();
        let mut q = VecDeque::new();
        branch.insert(b.b);
        q.push_back(b.b);
        let mut hits_a = false;
        while let Some(u) = q.pop_front() {
            for &(v, _) in &adj[u] {
                if u == b.b && v == b.a {
                    continue;
                }
                if v == b.a {
                    hits_a = true;
                    break;
                }
                if branch.insert(v) {
                    q.push_back(v);
                }
            }
            if hits_a {
                break;
            }
        }
        if !hits_a {
            let ux = vx / vlen2.sqrt();
            let uy = vy / vlen2.sqrt();
            for &idx in &branch {
                let px = pos[idx].0 - ax;
                let py = pos[idx].1 - ay;
                let proj = px * ux + py * uy;
                pos[idx] = (ax + 2.0 * proj * ux - px, ay + 2.0 * proj * uy - py);
            }
            flipped_any = true;
        } else if !want_cis {
            // Cyclic trans double bond (e.g., (E)-cyclooctene): flip one reference neighbor outward
            // across the double bond axis so the 2D geometry reflects Trans.
            let ux = vx / vlen2.sqrt();
            let uy = vy / vlen2.sqrt();
            let px = pos[ref_b].0 - bx;
            let py = pos[ref_b].1 - by;
            let proj = px * ux + py * uy;
            pos[ref_b] = (bx + 2.0 * proj * ux - px, by + 2.0 * proj * uy - py);
            flipped_any = true;
        }
    }
    flipped_any
}

fn min_nonbonded_dist_2d(comp: &[usize], bonds: &[super::graph::Bond], pos: &[(f64, f64)]) -> f64 {
    let bonded: BTreeSet<(usize, usize)> =
        bonds.iter().map(|b| (b.a.min(b.b), b.a.max(b.b))).collect();
    let mut min_d = f64::INFINITY;
    for i in 0..comp.len() {
        let u = comp[i];
        for &v in &comp[(i + 1)..] {
            if bonded.contains(&(u.min(v), u.max(v))) {
                continue;
            }
            let d = (pos[v].0 - pos[u].0).hypot(pos[v].1 - pos[u].1);
            if d < min_d {
                min_d = d;
            }
        }
    }
    min_d
}

fn all_ez_satisfied_2d(mol: &Molecule, comp_set: &BTreeSet<usize>, pos: &[(f64, f64)]) -> bool {
    for b in &mol.bonds {
        if b.kind != BondKind::Double || !comp_set.contains(&b.a) || !comp_set.contains(&b.b) {
            continue;
        }
        let (want_cis, ref_a, ref_b) = match b.double_geometry {
            DoubleBondGeometry::Cis { ref_a, ref_b } => (true, ref_a, ref_b),
            DoubleBondGeometry::Trans { ref_a, ref_b } => (false, ref_a, ref_b),
            _ => continue,
        };
        if !comp_set.contains(&ref_a) || !comp_set.contains(&ref_b) {
            continue;
        }
        let vx = pos[b.b].0 - pos[b.a].0;
        let vy = pos[b.b].1 - pos[b.a].1;
        let sa = vx * (pos[ref_a].1 - pos[b.a].1) - vy * (pos[ref_a].0 - pos[b.a].0);
        let sb = vx * (pos[ref_b].1 - pos[b.b].1) - vy * (pos[ref_b].0 - pos[b.b].0);
        if sa * sb == 0.0 || (sa * sb > 0.0) != want_cis {
            return false;
        }
    }
    true
}

fn relax_component_2d_preserving_ez(
    mol: &Molecule,
    comp: &[usize],
    bl: f64,
    atom_rings: &[Vec<usize>],
    pos: &mut [(f64, f64)],
) {
    let comp_set: BTreeSet<usize> = comp.iter().copied().collect();
    let bonded: BTreeSet<(usize, usize)> = mol
        .bonds
        .iter()
        .map(|b| (b.a.min(b.b), b.a.max(b.b)))
        .collect();
    let min_sep = bl * 0.9;
    let mut forces: BTreeMap<usize, (f64, f64)> = BTreeMap::new();
    for _ in 0..80 {
        let mut any_overlap = false;
        forces.clear();
        for i in 0..comp.len() {
            let u = comp[i];
            for &v in &comp[(i + 1)..] {
                if bonded.contains(&(u.min(v), u.max(v))) {
                    continue;
                }
                let dx = pos[v].0 - pos[u].0;
                let dy = pos[v].1 - pos[u].1;
                let d = dx.hypot(dy);
                if d < min_sep {
                    any_overlap = true;
                    let (nx, ny) = if d > 1e-6 {
                        (dx / d, dy / d)
                    } else {
                        ((i as f64 + 1.0).cos(), (v as f64 + 1.0).sin())
                    };
                    let mag = (min_sep - d) * 0.16;
                    let fu = forces.entry(u).or_insert((0.0, 0.0));
                    fu.0 -= nx * mag;
                    fu.1 -= ny * mag;
                    let fv = forces.entry(v).or_insert((0.0, 0.0));
                    fv.0 += nx * mag;
                    fv.1 += ny * mag;
                }
            }
        }
        if !any_overlap {
            break;
        }
        for b in &mol.bonds {
            if !comp_set.contains(&b.a) || !comp_set.contains(&b.b) {
                continue;
            }
            let dx = pos[b.b].0 - pos[b.a].0;
            let dy = pos[b.b].1 - pos[b.a].1;
            let d = dx.hypot(dy).max(1e-6);
            let mag = (d - bl) * 0.08;
            let nx = dx / d;
            let ny = dy / d;
            let fa = forces.entry(b.a).or_insert((0.0, 0.0));
            fa.0 += nx * mag;
            fa.1 += ny * mag;
            let fb = forces.entry(b.b).or_insert((0.0, 0.0));
            fb.0 -= nx * mag;
            fb.1 -= ny * mag;
        }
        let backup = pos.to_vec();
        for (&u, &(fx, fy)) in &forces {
            let damp = if atom_rings[u].is_empty() { 0.8 } else { 0.2 };
            let cap = bl * 0.2;
            pos[u].0 += (fx * damp).clamp(-cap, cap);
            pos[u].1 += (fy * damp).clamp(-cap, cap);
        }
        if !all_ez_satisfied_2d(mol, &comp_set, pos) {
            pos.copy_from_slice(&backup);
            break;
        }
    }
}

fn relax_component_2d(
    mol: &Molecule,
    comp: &[usize],
    bl: f64,
    atom_rings: &[Vec<usize>],
    pos: &mut [(f64, f64)],
) {
    if comp.len() <= 2 {
        return;
    }
    let min_sep = bl * 0.85;
    let comp_set: BTreeSet<usize> = comp.iter().copied().collect();
    let bonded: BTreeSet<(usize, usize)> = mol
        .bonds
        .iter()
        .map(|b| (b.a.min(b.b), b.a.max(b.b)))
        .collect();

    let iters = if comp.len() <= 80 { 40 } else { 15 };
    let mut forces: BTreeMap<usize, (f64, f64)> = BTreeMap::new();
    for _ in 0..iters {
        let mut any_overlap = false;
        forces.clear();
        for i in 0..comp.len() {
            let u = comp[i];
            for &v in &comp[(i + 1)..] {
                if bonded.contains(&(u.min(v), u.max(v))) {
                    continue;
                }
                let dx = pos[v].0 - pos[u].0;
                let dy = pos[v].1 - pos[u].1;
                let d = dx.hypot(dy);
                if d < min_sep {
                    any_overlap = true;
                    let (nx, ny) = if d > 1e-6 {
                        (dx / d, dy / d)
                    } else {
                        ((i as f64 + 1.0).cos(), (v as f64 + 1.0).sin())
                    };
                    let mag = (min_sep - d) * 0.12;
                    let fu = forces.entry(u).or_insert((0.0, 0.0));
                    fu.0 -= nx * mag;
                    fu.1 -= ny * mag;
                    let fv = forces.entry(v).or_insert((0.0, 0.0));
                    fv.0 += nx * mag;
                    fv.1 += ny * mag;
                }
            }
        }
        if !any_overlap {
            break;
        }
        for b in &mol.bonds {
            if !comp_set.contains(&b.a) || !comp_set.contains(&b.b) {
                continue;
            }
            let dx = pos[b.b].0 - pos[b.a].0;
            let dy = pos[b.b].1 - pos[b.a].1;
            let d = dx.hypot(dy).max(1e-6);
            let mag = (d - bl) * 0.08;
            let nx = dx / d;
            let ny = dy / d;
            let fa = forces.entry(b.a).or_insert((0.0, 0.0));
            fa.0 += nx * mag;
            fa.1 += ny * mag;
            let fb = forces.entry(b.b).or_insert((0.0, 0.0));
            fb.0 -= nx * mag;
            fb.1 -= ny * mag;
        }
        for (&u, &(fx, fy)) in &forces {
            let damp = if atom_rings[u].is_empty() { 0.8 } else { 0.25 };
            let cap = bl * 0.2;
            pos[u].0 += (fx * damp).clamp(-cap, cap);
            pos[u].1 += (fy * damp).clamp(-cap, cap);
        }
    }
}

/// Compute the maximum circular angular gap among 2D neighbor directions around `center`.
fn max_circular_gap_2d(mol: &Molecule, center: usize, nbs: &[usize]) -> f64 {
    if nbs.len() < 2 {
        return 2.0 * PI;
    }
    let cx = mol.atoms[center].x;
    let cy = mol.atoms[center].y;
    let mut angs: Vec<f64> = nbs
        .iter()
        .map(|&nb| {
            (mol.atoms[nb].y - cy)
                .atan2(mol.atoms[nb].x - cx)
                .rem_euclid(2.0 * PI)
        })
        .collect();
    angs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut max_gap = 0.0f64;
    for i in 0..angs.len() {
        let a = angs[i];
        let b = if i + 1 < angs.len() {
            angs[i + 1]
        } else {
            angs[0] + 2.0 * PI
        };
        if b - a > max_gap {
            max_gap = b - a;
        }
    }
    max_gap
}

/// Compute signed tetrahedral volume for `parity.neighbors` given per-neighbor `z` offsets.
fn parity_det_with_z(
    mol: &Molecule,
    center: usize,
    parity: &TetrahedralParity,
    z_of: impl Fn(usize) -> f64,
) -> f64 {
    let cx = mol.atoms[center].x;
    let cy = mol.atoms[center].y;
    let mut vecs = [[0.0f64; 3]; 4];
    let mut sum = [0.0f64; 3];
    let mut impl_idx = None;
    for (i, &nb) in parity.neighbors.iter().enumerate() {
        if nb == usize::MAX || nb == usize::MAX - 1 {
            impl_idx = Some(i);
        } else {
            let dx = mol.atoms[nb].x - cx;
            let dy = mol.atoms[nb].y - cy;
            let dz = z_of(nb);
            vecs[i] = [dx, dy, dz];
            sum[0] += dx;
            sum[1] += dy;
            sum[2] += dz;
        }
    }
    if let Some(ip) = impl_idx {
        vecs[ip] = [-sum[0], -sum[1], -sum[2]];
    }
    let a = [
        vecs[1][0] - vecs[0][0],
        vecs[1][1] - vecs[0][1],
        vecs[1][2] - vecs[0][2],
    ];
    let b = [
        vecs[2][0] - vecs[0][0],
        vecs[2][1] - vecs[0][1],
        vecs[2][2] - vecs[0][2],
    ];
    let c = [
        vecs[3][0] - vecs[0][0],
        vecs[3][1] - vecs[0][1],
        vecs[3][2] - vecs[0][2],
    ];
    a[0] * (b[1] * c[2] - b[2] * c[1])
        + a[1] * (b[2] * c[0] - b[0] * c[2])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
}

/// Assign 2D wedge/hash bond display styles to reproduce each atom's `TetrahedralParity`.
///
/// Prefers non-ring single bonds that leave the remaining plain bonds spanning > 180° (avoiding
/// the half-plane ambiguity across chemical readers). For crowded 4-neighbor centers where every
/// single-bond choice leaves the 3 plain bonds in a half-plane, assigns a pair of adjacent
/// opposite wedges (`WedgeUp` / `HashDown`) whose individual and combined signed volumes all agree.
pub fn assign_wedges_from_parity(mol: &mut Molecule) {
    let sssr = perceive_sssr(mol);
    let mut in_ring = vec![false; mol.atoms.len()];
    for r in &sssr {
        for &a in r {
            if a < in_ring.len() {
                in_ring[a] = true;
            }
        }
    }

    for center in 0..mol.atoms.len() {
        let Some(parity): Option<TetrahedralParity> = mol.atoms[center].parity else {
            continue;
        };
        let nbs = mol.covalent_neighbors(center);
        if nbs
            .iter()
            .any(|&(_, bi)| mol.bonds[bi].a == center && mol.bonds[bi].kind.is_stereo_display())
        {
            continue;
        }
        let singles: Vec<(usize, usize)> = nbs
            .iter()
            .copied()
            .filter(|&(_, bi)| mol.bonds[bi].kind == BondKind::Single)
            .collect();
        if singles.is_empty() {
            continue;
        }

        let is_four_real = nbs.len() == 4
            && parity
                .neighbors
                .iter()
                .all(|&x| x != usize::MAX && x != usize::MAX - 1);

        // Score each candidate single bond: prefer non-half-plane plain bonds, H, non-ring, low degree.
        let half_plane_limit = PI - 1e-3;
        let scored_candidate = |nb: usize| -> (bool, bool, bool, usize, usize) {
            let others: Vec<usize> = nbs
                .iter()
                .filter_map(|&(o, _)| if o != nb { Some(o) } else { None })
                .collect();
            let in_hp =
                is_four_real && max_circular_gap_2d(mol, center, &others) > half_plane_limit;
            let is_h = mol.atoms[nb].z == 1;
            let deg = mol.covalent_neighbors(nb).len();
            (in_hp, !is_h, in_ring[nb], deg, nb)
        };

        let Some(&(cand_nb, cand_bi)) = singles.iter().min_by_key(|&&(nb, _)| scored_candidate(nb))
        else {
            continue;
        };

        let others_for_cand: Vec<usize> = nbs
            .iter()
            .filter_map(|&(o, _)| if o != cand_nb { Some(o) } else { None })
            .collect();
        let cand_is_ambiguous =
            is_four_real && max_circular_gap_2d(mol, center, &others_for_cand) > half_plane_limit;

        if cand_is_ambiguous && singles.len() >= 2 {
            // Sort all 4 neighbors by angle around `center` to find cyclic-adjacent single-bond pairs.
            let cx = mol.atoms[center].x;
            let cy = mol.atoms[center].y;
            let mut cyc: Vec<(f64, usize)> = nbs
                .iter()
                .map(|&(nb, _)| {
                    (
                        (mol.atoms[nb].y - cy)
                            .atan2(mol.atoms[nb].x - cx)
                            .rem_euclid(2.0 * PI),
                        nb,
                    )
                })
                .collect();
            cyc.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

            let mut best_pair: Option<(usize, BondKind, usize, BondKind)> = None;
            let mut best_key = (2usize, 2usize, usize::MAX);
            for i in 0..cyc.len() {
                let nb1 = cyc[i].1;
                let nb2 = cyc[(i + 1) % cyc.len()].1;
                let (Some(&(_, bi1)), Some(&(_, bi2))) = (
                    singles.iter().find(|&&(n, _)| n == nb1),
                    singles.iter().find(|&&(n, _)| n == nb2),
                ) else {
                    continue;
                };
                for (k1, z1, k2, z2) in [
                    (BondKind::WedgeUp, 1.0, BondKind::HashDown, -1.0),
                    (BondKind::HashDown, -1.0, BondKind::WedgeUp, 1.0),
                ] {
                    let det1 =
                        parity_det_with_z(
                            mol,
                            center,
                            &parity,
                            |x| {
                                if x == nb1 {
                                    z1
                                } else {
                                    0.0
                                }
                            },
                        );
                    let det2 =
                        parity_det_with_z(
                            mol,
                            center,
                            &parity,
                            |x| {
                                if x == nb2 {
                                    z2
                                } else {
                                    0.0
                                }
                            },
                        );
                    let det_both = parity_det_with_z(mol, center, &parity, |x| {
                        if x == nb1 {
                            z1
                        } else if x == nb2 {
                            z2
                        } else {
                            0.0
                        }
                    });
                    if det_both.abs() > 1e-6
                        && (det_both > 0.0) == parity.clockwise
                        && det1.abs() > 1e-6
                        && (det1 > 0.0) == parity.clockwise
                        && det2.abs() > 1e-6
                        && (det2 > 0.0) == parity.clockwise
                    {
                        let ring_cnt = usize::from(in_ring[nb1]) + usize::from(in_ring[nb2]);
                        let deg_sum =
                            mol.covalent_neighbors(nb1).len() + mol.covalent_neighbors(nb2).len();
                        let key = (ring_cnt, deg_sum, nb1.min(nb2));
                        if key < best_key {
                            best_key = key;
                            best_pair = Some((bi1, k1, bi2, k2));
                        }
                    }
                }
            }
            if let Some((bi1, k1, bi2, k2)) = best_pair {
                for (bi, kind) in [(bi1, k1), (bi2, k2)] {
                    if mol.bonds[bi].a != center {
                        let tmp = mol.bonds[bi].a;
                        mol.bonds[bi].a = mol.bonds[bi].b;
                        mol.bonds[bi].b = tmp;
                    }
                    mol.bonds[bi].kind = kind;
                }
                continue;
            }
        }

        let det = parity_det_with_z(
            mol,
            center,
            &parity,
            |x| if x == cand_nb { 1.0 } else { 0.0 },
        );
        if det.abs() > 1e-6 {
            let wedge_is_up = (det > 0.0) == parity.clockwise;
            let target_kind = if wedge_is_up {
                BondKind::WedgeUp
            } else {
                BondKind::HashDown
            };
            if mol.bonds[cand_bi].a != center {
                let tmp = mol.bonds[cand_bi].a;
                mol.bonds[cand_bi].a = mol.bonds[cand_bi].b;
                mol.bonds[cand_bi].b = tmp;
            }
            mol.bonds[cand_bi].kind = target_kind;
        }
    }
}

fn tet_det_3d(coords: &[[f64; 3]], center: usize, pyr: &[usize; 4]) -> f64 {
    let c = coords[center];
    let mut vecs = [[0.0f64; 3]; 4];
    let mut sum = [0.0f64; 3];
    let mut sent = None;
    for (i, &nb) in pyr.iter().enumerate() {
        if nb == usize::MAX || nb == usize::MAX - 1 {
            sent = Some(i);
        } else {
            let v = [
                coords[nb][0] - c[0],
                coords[nb][1] - c[1],
                coords[nb][2] - c[2],
            ];
            vecs[i] = v;
            sum[0] += v[0];
            sum[1] += v[1];
            sum[2] += v[2];
        }
    }
    if let Some(sp) = sent {
        vecs[sp] = [-sum[0], -sum[1], -sum[2]];
    }
    let a = [
        vecs[1][0] - vecs[0][0],
        vecs[1][1] - vecs[0][1],
        vecs[1][2] - vecs[0][2],
    ];
    let b = [
        vecs[2][0] - vecs[0][0],
        vecs[2][1] - vecs[0][1],
        vecs[2][2] - vecs[0][2],
    ];
    let d = [
        vecs[3][0] - vecs[0][0],
        vecs[3][1] - vecs[0][1],
        vecs[3][2] - vecs[0][2],
    ];
    a[0] * (b[1] * d[2] - b[2] * d[1])
        + a[1] * (b[2] * d[0] - b[0] * d[2])
        + a[2] * (b[0] * d[1] - b[1] * d[0])
}

/// Find the acyclic component reachable from `start` without crossing `center` (`None` if cyclic).
fn acyclic_branch_from(
    adj: &[Vec<(usize, usize)>],
    center: usize,
    start: usize,
) -> Option<Vec<usize>> {
    let mut seen = BTreeSet::new();
    let mut q = VecDeque::new();
    seen.insert(start);
    q.push_back(start);
    while let Some(u) = q.pop_front() {
        for &(v, _) in &adj[u] {
            if u == start && v == center {
                continue;
            }
            if v == center {
                return None;
            }
            if seen.insert(v) {
                q.push_back(v);
            }
        }
    }
    Some(seen.into_iter().collect())
}

fn satisfied_pyramids_count(
    coords: &[[f64; 3]],
    pyramids: &[(usize, [usize; 4])],
    min_det: f64,
) -> usize {
    pyramids
        .iter()
        .filter(|(c, pyr)| tet_det_3d(coords, *c, pyr) > min_det)
        .count()
}

/// Enforce positive tetrahedral signed volume at every snapshotted stereocenter.
fn enforce_3d_pyramids(
    coords: &mut [[f64; 3]],
    adj: &[Vec<(usize, usize)>],
    arom_atoms: &[bool],
    pyramids: &[(usize, [usize; 4])],
) {
    if pyramids.is_empty() {
        return;
    }
    // Global z-reflection helps if every center started uniformly inverted.
    let base_ok = satisfied_pyramids_count(coords, pyramids, 0.02);
    if base_ok < pyramids.len() / 2 {
        let mut flipped = coords.to_vec();
        for p in &mut flipped {
            p[2] = -p[2];
        }
        if satisfied_pyramids_count(&flipped, pyramids, 0.02) > base_ok {
            coords.copy_from_slice(&flipped);
        }
    }

    for _pass in 0..16 {
        let mut all_good = true;
        let mut improved_any = false;
        for &(center, ref pyr) in pyramids {
            if tet_det_3d(coords, center, pyr) > 0.05 {
                continue;
            }
            all_good = false;
            if arom_atoms.get(center).copied().unwrap_or(false) {
                continue;
            }
            let reals: Vec<usize> = pyr
                .iter()
                .copied()
                .filter(|&x| x != usize::MAX && x != usize::MAX - 1)
                .collect();

            if reals.len() == 3 {
                // Moving `center` across the plane of its 3 real neighbors flips the sign of `det` linearly!
                let p0 = coords[reals[0]];
                let p1 = coords[reals[1]];
                let p2 = coords[reals[2]];
                let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
                let nx = e1[1] * e2[2] - e1[2] * e2[1];
                let ny = e1[2] * e2[0] - e1[0] * e2[2];
                let nz = e1[0] * e2[1] - e1[1] * e2[0];
                let nlen = (nx * nx + ny * ny + nz * nz).sqrt();
                if nlen > 1e-6 {
                    let un = [nx / nlen, ny / nlen, nz / nlen];
                    let mx = (p0[0] + p1[0] + p2[0]) / 3.0;
                    let my = (p0[1] + p1[1] + p2[1]) / 3.0;
                    let mz = (p0[2] + p1[2] + p2[2]) / 3.0;
                    let cur_ok = satisfied_pyramids_count(coords, pyramids, 0.05);
                    let orig_c = coords[center];
                    let mut best_c = orig_c;
                    let mut best_ok = cur_ok;
                    let mut best_det = tet_det_3d(coords, center, pyr);
                    // Prefer moving only z (preserving XY) when plane is not vertical.
                    if un[2].abs() > 0.25 {
                        let c_plane_z = p0[2]
                            - (un[0] * (orig_c[0] - p0[0]) + un[1] * (orig_c[1] - p0[1])) / un[2];
                        for dz in [0.48, -0.48, 0.72, -0.72] {
                            coords[center] = [orig_c[0], orig_c[1], c_plane_z + dz];
                            let det = tet_det_3d(coords, center, pyr);
                            let ok = satisfied_pyramids_count(coords, pyramids, 0.05);
                            if det > 0.05 && (ok > best_ok || (ok == best_ok && det > best_det)) {
                                best_ok = ok;
                                best_det = det;
                                best_c = coords[center];
                            }
                        }
                    }
                    if best_det <= 0.05 {
                        for step in [0.52, -0.52, 0.85, -0.85] {
                            coords[center] =
                                [mx + step * un[0], my + step * un[1], mz + step * un[2]];
                            let det = tet_det_3d(coords, center, pyr);
                            let ok = satisfied_pyramids_count(coords, pyramids, 0.05);
                            if det > 0.05 && (ok > best_ok || (ok == best_ok && det > best_det)) {
                                best_ok = ok;
                                best_det = det;
                                best_c = coords[center];
                            }
                        }
                    }
                    coords[center] = best_c;
                    if best_c != orig_c {
                        improved_any = true;
                        continue;
                    }
                }
            }

            // General case (quaternary or fallback): try reflecting an acyclic substituent branch across center's z-plane,
            // or moving an acyclic substituent atom above/below the center plane.
            let mut branches: Vec<Vec<usize>> = reals
                .iter()
                .filter_map(|&nb| acyclic_branch_from(adj, center, nb))
                .collect();
            branches.sort_by_key(|b| b.len());

            let cur_ok = satisfied_pyramids_count(coords, pyramids, 0.05);
            let backup = coords.to_vec();
            let cz = coords[center][2];
            for br in &branches {
                // First try z-reflection of the whole branch across z = cz.
                for &idx in br {
                    coords[idx][2] = 2.0 * cz - backup[idx][2];
                }
                if tet_det_3d(coords, center, pyr) > 0.05
                    && satisfied_pyramids_count(coords, pyramids, 0.05) >= cur_ok
                {
                    improved_any = true;
                    break;
                }
                // Next try shifting the branch root up/down in z (with rigid translation for the branch).
                coords.copy_from_slice(&backup);
                let root = br[0];
                let mut found = false;
                for dz in [0.95, -0.95, 1.35, -1.35] {
                    let shift = (cz + dz) - backup[root][2];
                    for &idx in br {
                        coords[idx][2] = backup[idx][2] + shift;
                    }
                    if tet_det_3d(coords, center, pyr) > 0.05
                        && satisfied_pyramids_count(coords, pyramids, 0.05) >= cur_ok
                    {
                        found = true;
                        improved_any = true;
                        break;
                    }
                }
                if found {
                    break;
                }
                coords.copy_from_slice(&backup);
            }

            // Last resort for quaternary centers with two acyclic substituents: swap their z coordinates.
            if tet_det_3d(coords, center, pyr) <= 0.05 && branches.len() >= 2 {
                let r0 = branches[0][0];
                let r1 = branches[1][0];
                let dz0 = backup[r1][2] - backup[r0][2];
                for &idx in &branches[0] {
                    coords[idx][2] = backup[idx][2] + dz0;
                }
                for &idx in &branches[1] {
                    coords[idx][2] = backup[idx][2] - dz0;
                }
                if tet_det_3d(coords, center, pyr) > 0.05
                    && satisfied_pyramids_count(coords, pyramids, 0.05) >= cur_ok
                {
                    improved_any = true;
                } else {
                    coords.copy_from_slice(&backup);
                }
            }
        }
        if all_good || !improved_any {
            break;
        }
    }
}

/// Generate approximate 3D coordinates, keeping aromatic rings strictly planar and
/// preserving all tetrahedral stereocenters and double-bond E/Z geometry.
///
/// If a rigid cage cannot satisfy every stereocenter in 3D, the input 2D coordinates are
/// returned unchanged rather than emitting an inverted isomer.
pub fn clean_3d(mol: &mut Molecule) {
    let n = mol.atoms.len();
    if n == 0 {
        return;
    }
    if mol.needs_2d_coords() {
        clean_2d(mol);
    }

    // Snapshot original atoms and stereochemistry before modifying coordinates.
    let orig_snapshot: Vec<(f64, f64, Option<f64>)> =
        mol.atoms.iter().map(|a| (a.x, a.y, a.z_coord)).collect();
    let expected_pyramids = snapshot_tetrahedral_pyramids(mol);
    let expected_ez: Vec<(usize, usize, usize, usize, bool)> = mol
        .bonds
        .iter()
        .filter_map(|b| {
            if b.kind != BondKind::Double {
                return None;
            }
            match b.double_geometry {
                DoubleBondGeometry::Cis { ref_a, ref_b } => Some((b.a, b.b, ref_a, ref_b, true)),
                DoubleBondGeometry::Trans { ref_a, ref_b } => Some((b.a, b.b, ref_a, ref_b, false)),
                _ => None,
            }
        })
        .collect();

    let arom = perceive_aromaticity(mol);
    let sssr = perceive_sssr(mol);
    let arom_rings: Vec<Vec<usize>> = sssr
        .into_iter()
        .filter(|r| {
            r.iter()
                .all(|&a| arom.aromatic_atoms.get(a).copied().unwrap_or(false))
        })
        .collect();
    let adj = build_adj(mol);

    let mut coords: Vec<[f64; 3]> = Vec::with_capacity(n);
    for (i, a) in mol.atoms.iter().enumerate() {
        let is_arom = arom.aromatic_atoms.get(i).copied().unwrap_or(false);
        let mut z = a.z_coord.unwrap_or_else(|| {
            if is_arom {
                0.0
            } else if i % 2 == 0 {
                0.28
            } else {
                -0.28
            }
        });
        if !is_arom {
            for (_, bi) in &adj[i] {
                match mol.bonds[*bi].kind {
                    BondKind::WedgeUp | BondKind::Bold | BondKind::HollowWedge
                        if mol.bonds[*bi].b == i =>
                    {
                        z += 0.6;
                    }
                    BondKind::HashDown | BondKind::Dashed if mol.bonds[*bi].b == i => {
                        z -= 0.6;
                    }
                    _ => {}
                }
            }
        }
        coords.push([a.x, a.y, z]);
    }

    // Enforce initial stereocenter signs before relaxation.
    enforce_3d_pyramids(&mut coords, &adj, &arom.aromatic_atoms, &expected_pyramids);

    let ideal_len = |bi: usize| -> f64 {
        let b = &mol.bonds[bi];
        let r = covalent_radius(mol.atoms[b.a].z) + covalent_radius(mol.atoms[b.b].z);
        match b.kind {
            BondKind::Double => r * 0.87,
            BondKind::Triple => r * 0.78,
            BondKind::Aromatic => r * 0.92,
            _ => r,
        }
        .clamp(0.9, 2.8)
    };

    let bonded_pairs: BTreeSet<(usize, usize)> = mol
        .bonds
        .iter()
        .map(|b| (b.a.min(b.b), b.a.max(b.b)))
        .collect();

    let ez_ok = |cs: &[[f64; 3]]| -> bool {
        expected_ez.iter().all(|&(a, b, ra, rb, want_cis)| {
            let vx = cs[b][0] - cs[a][0];
            let vy = cs[b][1] - cs[a][1];
            let sa = vx * (cs[ra][1] - cs[a][1]) - vy * (cs[ra][0] - cs[a][0]);
            let sb = vx * (cs[rb][1] - cs[b][1]) - vy * (cs[rb][0] - cs[b][0]);
            (sa * sb).abs() > 1e-6 && (sa * sb > 0.0) == want_cis
        })
    };

    let mut forces = vec![[0.0f64; 3]; n];
    for _ in 0..80 {
        forces.fill([0.0; 3]);
        for (bi, b) in mol.bonds.iter().enumerate() {
            if b.a >= n || b.b >= n || b.a == b.b {
                continue;
            }
            let target = ideal_len(bi);
            let dx = coords[b.b][0] - coords[b.a][0];
            let dy = coords[b.b][1] - coords[b.a][1];
            let dz = coords[b.b][2] - coords[b.a][2];
            let d = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
            let k = 0.25 * (d - target) / d;
            forces[b.a][0] += k * dx;
            forces[b.a][1] += k * dy;
            forces[b.a][2] += k * dz;
            forces[b.b][0] -= k * dx;
            forces[b.b][1] -= k * dy;
            forces[b.b][2] -= k * dz;
        }
        if n <= 250 {
            for i in 0..n {
                for j in (i + 1)..n {
                    if bonded_pairs.contains(&(i, j)) {
                        continue;
                    }
                    let dx = coords[j][0] - coords[i][0];
                    let dy = coords[j][1] - coords[i][1];
                    let dz = coords[j][2] - coords[i][2];
                    let d2 = dx * dx + dy * dy + dz * dz;
                    let min_d = 2.1;
                    if d2 < min_d * min_d {
                        let d = d2.sqrt().max(1e-4);
                        let k = 0.08 * (min_d - d) / d;
                        forces[i][0] -= k * dx;
                        forces[i][1] -= k * dy;
                        forces[i][2] -= k * dz;
                        forces[j][0] += k * dx;
                        forces[j][1] += k * dy;
                        forces[j][2] += k * dz;
                    }
                }
            }
        }
        let backup = coords.clone();
        for i in 0..n {
            coords[i][0] += forces[i][0].clamp(-0.25, 0.25);
            coords[i][1] += forces[i][1].clamp(-0.25, 0.25);
            coords[i][2] += forces[i][2].clamp(-0.25, 0.25);
        }
        // Project every aromatic ring onto its mean plane (flatten z to ring average).
        for ring in &arom_rings {
            let z_mean: f64 = ring.iter().map(|&a| coords[a][2]).sum::<f64>() / ring.len() as f64;
            for &a in ring {
                coords[a][2] = z_mean;
            }
        }
        // Do not allow relaxation to flip an already-valid E/Z bond or chiral center.
        if !expected_ez.is_empty() && ez_ok(&backup) && !ez_ok(&coords) {
            coords = backup;
            break;
        }
    }

    // Re-enforce all tetrahedral stereocenters after relaxation.
    enforce_3d_pyramids(&mut coords, &adj, &arom.aromatic_atoms, &expected_pyramids);

    // Final strict gate: never emit an inverted stereocenter or flipped E/Z bond.
    let all_chiral_ok = expected_pyramids
        .iter()
        .all(|&(c, ref pyr)| tet_det_3d(&coords, c, pyr) > 1e-4);
    let all_ez_ok = expected_ez.is_empty() || ez_ok(&coords);

    if all_chiral_ok && all_ez_ok {
        for (i, a) in mol.atoms.iter_mut().enumerate() {
            a.x = coords[i][0];
            a.y = coords[i][1];
            a.z_coord = Some(coords[i][2]);
        }
    } else {
        // Restore original 2D coordinates unchanged rather than returning a wrong isomer.
        for (i, a) in mol.atoms.iter_mut().enumerate() {
            a.x = orig_snapshot[i].0;
            a.y = orig_snapshot[i].1;
            a.z_coord = orig_snapshot[i].2;
        }
    }
}
