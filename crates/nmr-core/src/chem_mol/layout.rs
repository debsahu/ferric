//! Clean-room 2D and 3D molecular coordinate generation.
//!
//! Provenance: original clean-room layout engine using trigonometric regular polygons
//! for rings, BFS substituent placement along widest angular gaps, and bounded
//! spring-repulsion overlap relaxation (Kamada–Kawai style bond-length preservation).

use super::graph::{
    covalent_radius, is_metal, BondKind, DoubleBondGeometry, Molecule, TetrahedralParity,
};
use super::stereo::{perceive_aromaticity, perceive_cip, perceive_sssr, permutation_is_odd};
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

    let _ = perceive_aromaticity(mol);
    let _ = perceive_cip(mol);
    let sssr = perceive_sssr(mol);
    let comps = mol.connected_components();

    // Map each atom to the list of SSSR rings containing it.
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

        // Collect rings belonging to this component.
        let mut comp_rings: Vec<usize> = Vec::new();
        for (ri, ring) in sssr.iter().enumerate() {
            if ring.iter().all(|a| comp_set.contains(a)) {
                comp_rings.push(ri);
            }
        }

        // Seed with the largest ring if present, otherwise start from the highest-degree/first atom.
        let mut placed_rings = vec![false; sssr.len()];
        let mut bfs_queue = VecDeque::new();

        if let Some(&seed_ri) = comp_rings.iter().max_by_key(|&&ri| sssr[ri].len()) {
            let ring = &sssr[seed_ri];
            let k = ring.len();
            let r = bl / (2.0 * (PI / k as f64).sin());
            let phase = if k % 2 == 0 { PI / 2.0 + PI / k as f64 } else { PI / 2.0 };
            for (i, &a) in ring.iter().enumerate() {
                let ang = phase + 2.0 * PI * (i as f64) / (k as f64);
                pos[a] = (r * ang.cos(), r * ang.sin());
                placed[a] = true;
                bfs_queue.push_back(a);
            }
            placed_rings[seed_ri] = true;

            // Place all rings connected to already-placed rings (fused / spiro / bridged).
            let mut progress = true;
            while progress {
                progress = false;
                for &ri in &comp_rings {
                    if placed_rings[ri] {
                        continue;
                    }
                    let ring = &sssr[ri];
                    let placed_idx: Vec<usize> = (0..ring.len())
                        .filter(|&i| placed[ring[i]])
                        .collect();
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
                .max_by_key(|&a| mol.covalent_neighbors(a).len())
                .unwrap_or(comp[0]);
            pos[seed] = (0.0, 0.0);
            placed[seed] = true;
            bfs_queue.push_back(seed);
        }

        // BFS growth for substituents and attached acyclic/cyclic branches.
        while let Some(u) = bfs_queue.pop_front() {
            let mut unplaced_nbs: Vec<(usize, usize)> = mol
                .neighbors(u)
                .into_iter()
                .filter(|&(_, v)| comp_set.contains(&v) && !placed[v])
                .collect();
            unplaced_nbs.sort_by_key(|&(_, v)| v);
            if unplaced_nbs.is_empty() {
                continue;
            }

            // Determine occupied neighbor angles around `u`.
            let mut occupied: Vec<f64> = mol
                .neighbors(u)
                .into_iter()
                .filter_map(|(_, v)| {
                    if placed[v] {
                        Some((pos[v].1 - pos[u].1).atan2(pos[v].0 - pos[u].0))
                    } else {
                        None
                    }
                })
                .collect();

            let is_linear = mol
                .neighbors(u)
                .iter()
                .any(|&(bi, _)| mol.bonds[bi].kind == BondKind::Triple)
                || (mol.neighbors(u).len() == 2
                    && mol
                        .neighbors(u)
                        .iter()
                        .all(|&(bi, _)| mol.bonds[bi].kind == BondKind::Double));

            for (bi, v) in unplaced_nbs {
                if placed[v] {
                    continue;
                }
                let ang = if is_linear && occupied.len() == 1 {
                    occupied[0] + PI
                } else {
                    choose_next_angle(&occupied, u, &mol.bonds[bi].kind, pos[u], bl)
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

                // If `v` belongs to an unplaced ring, place that ring outward along `u -> v`.
                for &ri in &atom_rings[v] {
                    if !placed_rings[ri] && comp_rings.contains(&ri) {
                        let ring = &sssr[ri];
                        let placed_idx: Vec<usize> = (0..ring.len())
                            .filter(|&i| placed[ring[i]])
                            .collect();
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

        // Enforce any explicit Cis/Trans double-bond geometry by flipping the smaller branch.
        enforce_double_bond_geometry(mol, &comp_set, &mut pos);

        // Bounded spring-repulsion relaxation to relieve non-bonded overlaps while keeping ring geometry.
        relax_component_2d(mol, &comp, bl, &atom_rings, &mut pos);

        // Normalize bounding box of this component and place beside previous components.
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

    assign_wedges_from_parity(mol);
}

/// Choose the next outward bond angle around an atom given already-occupied neighbor directions.
fn choose_next_angle(
    occupied: &[f64],
    _atom: usize,
    bond_kind: &BondKind,
    _origin: (f64, f64),
    _bl: f64,
) -> f64 {
    if occupied.is_empty() {
        return PI / 6.0; // Standard 30° zig-zag start.
    }
    if occupied.len() == 1 {
        let base = occupied[0];
        if *bond_kind == BondKind::Triple {
            return base + PI;
        }
        // Standard 120° zig-zag branch.
        return base + 2.0 * PI / 3.0;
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

/// Place an unplaced ring that shares 1 (spiro), 2 (fused), or more (bridged) vertices with already placed atoms.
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
        // Spiro or pendant ring anchored at one vertex.
        let i0 = placed_idx[0];
        let anchor = ring[i0];
        let ax = pos[anchor].0;
        let ay = pos[anchor].1;
        // Pick outward direction opposite the mean of already-placed coords.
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
        let dir = if cnt > 0.0 && ox.hypot(oy) > 1e-6 {
            (-oy).atan2(-ox)
        } else {
            0.0
        };
        let dir = if cnt > 0.0 && ox.hypot(oy) > 1e-6 {
            (-oy).atan2(-ox)
        } else {
            dir
        };
        // Wait: use standard atan2(-oy, -ox).
        let center_ang = if cnt > 0.0 && ox.hypot(oy) > 1e-6 {
            (-oy).atan2(-ox)
        } else {
            0.0
        };
        let _ = dir;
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

            // Pick the side away from the centroid of already-placed atoms.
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
            let mut d_ang = (ang2 - ang1).rem_euclid(2.0 * PI);
            let step_sign = if d_ang <= PI { 1.0 } else { -1.0 };
            d_ang = 2.0 * PI / (k as f64);
            // Place vertices walking from i2 onward around the ring away from i1.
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

    // Fallback for bridged/multi-shared rings: interpolate unplaced vertices outward from centroid.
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

/// Flip the smaller branch of any double bond whose 2D coordinates contradict its `Cis`/`Trans` tag.
fn enforce_double_bond_geometry(
    mol: &Molecule,
    comp_set: &BTreeSet<usize>,
    pos: &mut [(f64, f64)],
) {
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
        if is_cis == want_cis || (sa * sb).abs() < 1e-9 {
            continue;
        }
        // Only flip if b.a-b.b is acyclic (avoid distorting rings).
        let mut branch = BTreeSet::new();
        let mut q = VecDeque::new();
        branch.insert(b.b);
        q.push_back(b.b);
        let mut hits_a = false;
        while let Some(u) = q.pop_front() {
            for (_, v) in mol.neighbors(u) {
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
            // Reflect branch atoms across the line through (b.a, b.b).
            let ux = vx / vlen2.sqrt();
            let uy = vy / vlen2.sqrt();
            for &idx in &branch {
                let px = pos[idx].0 - ax;
                let py = pos[idx].1 - ay;
                let proj = px * ux + py * uy;
                let rx = 2.0 * proj * ux - px;
                let ry = 2.0 * proj * uy - py;
                pos[idx] = (ax + rx, ay + ry);
            }
        }
    }
}

/// Bounded spring-repulsion relaxation to separate overlapping non-bonded atoms.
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
            for j in (i + 1)..comp.len() {
                let v = comp[j];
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
                        ((i as f64 + 1.0).cos(), (j as f64 + 1.0).sin())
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
        // Weakly restore bonded edge lengths toward `bl`.
        for b in &mol.bonds {
            if let (Some(fu), Some(fv)) = (forces.contains_key(&b.a).then_some(0), forces.contains_key(&b.b).then_some(0)) {
                let _ = (fu, fv);
            }
            if !comp.contains(&b.a) || !comp.contains(&b.b) {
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

/// Assign 2D wedge/hash bond display styles to reproduce each atom's `TetrahedralParity`.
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
        // Skip if center already has a stereo display bond.
        let nbs = mol.covalent_neighbors(center);
        if nbs.iter().any(|&(bi, _)| mol.bonds[bi].kind.is_stereo_display()) {
            continue;
        }
        // Choose best candidate single bond to wedge/hash: prefer acyclic, non-ring, low-degree atom.
        let candidate = nbs
            .iter()
            .copied()
            .filter(|&(bi, _)| mol.bonds[bi].kind == BondKind::Single)
            .min_by_key(|&(_, nb)| {
                let is_h = mol.atoms[nb].z == 1;
                let deg = mol.covalent_neighbors(nb).len();
                (
                    !is_h,
                    in_ring[nb],
                    deg,
                    nb,
                )
            });
        let Some((cand_bi, cand_nb)) = candidate else {
            continue;
        };

        // Compute 3D positions for the 4 parity neighbors with `cand_nb` at z = +1.0 (wedge up).
        let mut vecs = [[0.0f64; 3]; 4];
        let mut sum = [0.0f64; 3];
        let mut impl_idx = None;
        let cx = mol.atoms[center].x;
        let cy = mol.atoms[center].y;
        for (i, &nb) in parity.neighbors.iter().enumerate() {
            if nb == usize::MAX || nb == usize::MAX - 1 {
                impl_idx = Some(i);
            } else {
                let dx = mol.atoms[nb].x - cx;
                let dy = mol.atoms[nb].y - cy;
                let dz = if nb == cand_nb { 1.0 } else { 0.0 };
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
        let det = a[0] * (b[1] * c[2] - b[2] * c[1])
            + a[1] * (b[2] * c[0] - b[0] * c[2])
            + a[2] * (b[0] * c[1] - b[1] * c[0]);

        let want_cw = parity.clockwise;
        let _ = permutation_is_odd(&parity.neighbors, &parity.neighbors);
        if det.abs() > 1e-6 {
            let wedge_is_up = (det > 0.0) == want_cw;
            // Ensure bond points from center -> cand_nb for correct wedge apex orientation.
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

/// Generate approximate 3D coordinates by lifting 2D layout into 3D and relaxing bond lengths/angles.
pub fn clean_3d(mol: &mut Molecule) {
    let n = mol.atoms.len();
    if n == 0 {
        return;
    }
    if mol.needs_2d_coords() {
        clean_2d(mol);
    }

    let mut coords: Vec<[f64; 3]> = Vec::with_capacity(n);
    for (i, a) in mol.atoms.iter().enumerate() {
        // Seed deterministic z perturbation from stereo bonds and index parity.
        let mut z = a.z_coord.unwrap_or_else(|| {
            if i % 2 == 0 {
                0.28
            } else {
                -0.28
            }
        });
        for (bi, _) in mol.covalent_neighbors(i) {
            match mol.bonds[bi].kind {
                BondKind::WedgeUp | BondKind::Bold | BondKind::HollowWedge => {
                    if mol.bonds[bi].b == i {
                        z += 0.6;
                    }
                }
                BondKind::HashDown | BondKind::Dashed => {
                    if mol.bonds[bi].b == i {
                        z -= 0.6;
                    }
                }
                _ => {}
            }
        }
        coords.push([a.x, a.y, z]);
    }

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

    let mut forces = vec![[0.0f64; 3]; n];
    for _ in 0..80 {
        for f in &mut forces {
            *f = [0.0; 3];
        }
        // Bond stretching springs.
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
        // Non-bonded repulsion (1-3 angle spacing and steric separation).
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
        for i in 0..n {
            coords[i][0] += forces[i][0].clamp(-0.25, 0.25);
            coords[i][1] += forces[i][1].clamp(-0.25, 0.25);
            coords[i][2] += forces[i][2].clamp(-0.25, 0.25);
        }
    }

    for (i, a) in mol.atoms.iter_mut().enumerate() {
        a.x = coords[i][0];
        a.y = coords[i][1];
        a.z_coord = Some(coords[i][2]);
    }
}
