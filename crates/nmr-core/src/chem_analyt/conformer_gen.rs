//! Clean-room pure-Rust 3D molecular conformer generation using Distance Geometry,
//! 4D metric-matrix embedding, torsion-informed optimization, UFF-inspired analytic
//! force-field minimization, and Horn (1987) quaternion Kabsch alignment.
//!
//! All algorithms are pure `f64`, deterministic for a given seed, zero external
//! dependencies beyond `serde`, and `wasm32-unknown-unknown` clean.
//!
//! # Clean-Room Literature Provenance
//! - Crippen, G. M. & Havel, T. F., *Distance Geometry and Molecular Conformation*
//!   (Research Studies Press / Wiley, 1988) (triangle bounds smoothing, 4D metric-matrix
//!   embedding, chiral signed-volume constraints).
//! - Blaney, J. M. & Dixon, J. S., *Rev. Comput. Chem.* **1994**, 5, 299–335
//!   (distance-geometry bounds matrix setup and metrization).
//! - Riniker, S. & Landrum, G. A., *J. Chem. Inf. Model.* **2015**, 55, 2562–2574
//!   (experimental torsion-angle preference concepts for small-molecule conformer search).
//! - Rappé, A. K., Casewit, C. J., Colwell, K. S., Goddard, W. A. III & Skiff, W. M.,
//!   *J. Am. Chem. Soc.* **1992**, 114, 10024–10035 (UFF-inspired bond, angle, torsion,
//!   out-of-plane, and Lennard-Jones 12-6 force-field terms).
//! - Horn, B. K. P., *J. Opt. Soc. Am. A* **1987**, 4, 629–642
//!   (closed-form 4×4 quaternion eigensystem for optimal rigid-body RMSD alignment).
//! - Conjugated torsion geometry preferences (papers establish preferred planar vs
//!   orthogonal geometries; numerical barrier heights `v_tot` in `build_expanded_mol` are
//!   empirically fitted to balance this UFF-inspired force field's non-bonded terms):
//!   Larsen, N. W., *J. Mol. Struct.* **1979**, 51, 175–190 (phenol);
//!   Seip, H. M. & Seip, R., *Acta Chem. Scand.* **1973**, 27, 4024–4027 and
//!   Vincent, M. A. & Hillier, I. H., *Chem. Phys.* **1990**, 140, 35–40 (anisole);
//!   Schweig, A. & Thon, N., *Chem. Phys. Lett.* **1976**, 38, 482–485 (thioanisole);
//!   Lister, D. G. et al., *J. Mol. Struct.* **1974**, 23, 253–264 (aniline / N,N-dimethylaniline);
//!   Domenicano, A., Schultz, G., Hargittai, I. et al., *Struct. Chem.* **1990**, 1, 107–122
//!   (nitrobenzene);
//!   Grindley, T. B., Katritzky, A. R. & Topsom, R. D., *J. Chem. Soc., Perkin Trans. 2*
//!   **1974**, 289–293 (aryl carbonyls & monosubstituted benzene rotational barriers);
//!   Wiberg, K. B. & Laidig, K. E., *J. Am. Chem. Soc.* **1987**, 109, 5935–5943
//!   (esters & thioesters);
//!   Owen, N. L. & Sheppard, N., *Trans. Faraday Soc.* **1964**, 60, 634–645
//!   (methyl vinyl ether);
//!   Hollas, J. M. & Ridley, T., *J. Mol. Spectrosc.* **1981**, 89, 232–253 (styrene);
//!   Almenningen, A. et al., *J. Mol. Struct.* **1985**, 128, 59–76 (biphenyl);
//!   Göller, A. & Grummt, U.-W., *Chem. Phys. Lett.* **2000**, 321, 399–405 (2,2'-bipyridine);
//!   Schweizer, W. B. & Dunitz, J. D., *Helv. Chim. Acta* **1982**, 65, 1547–1554 and
//!   Brameld, K. A., Kuhn, B., Reuter, D. C. & Stahl, M., *J. Chem. Inf. Model.* **2008**,
//!   48, 1–24 (aryl esters, di-ortho-substituted aryl ethers, and CSD torsion preferences).
//! - Weisfeiler, B. & Lehman, A. A., *Nauch. Tekh. Inf. Ser. 2* **1968**, 9, 12–16;
//!   McKay, B. D., *Congr. Numer.* **1981**, 30, 45–87 (1-WL color refinement and
//!   automorphism search for symmetry-aware heavy-atom RMSD deduplication).

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

use crate::chem_analyt::conformer_shifts::{
    AnisotropicGroup3D, AnisotropicGroupKind, AromaticRing3D, Atom3D, Bond3D, Conformer3D,
    ConformerEnsemble, ConformerShiftError, DEFAULT_ALKENE_ANISO_PPM_A3, DEFAULT_TEMPERATURE_K,
};
use crate::chem_analyt::{
    atomic_number, cip_ranked_neighbors, cip_top_double_bond_substituents, is_protium_atom,
    is_pyramidal_lone_pair_center, AnalytMol, AtomStereoTag, BondStereoTag,
    SMILES_BRACKET_H_SENTINEL, SMILES_LONE_PAIR_SENTINEL,
};

/// Maximum allowed explicit atom count (heavy atoms + explicit hydrogens).
pub const MAX_CONFORMER_GEN_ATOMS: usize = 256;

/// Maximum allowed number of retained conformers per generated ensemble.
pub const MAX_CONFORMER_GEN_COUNT: usize = 64;

/// Configuration parameters for [`generate_conformers`] and [`generate_conformers_from_smiles`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConformerGenConfig {
    /// Target number of deduplicated conformers to return.
    pub n_conformers: usize,
    /// Number of independent distance-geometry embedding attempts.
    pub max_attempts: usize,
    /// Deterministic PRNG seed (`SplitMix64`).
    pub seed: u64,
    /// Heavy-atom RMSD threshold (`Å`) below which higher-energy conformers are pruned.
    pub rmsd_threshold_a: f64,
    /// Maximum energy window (`kcal/mol`) above the lowest-energy conformer.
    pub energy_window_kcal_mol: f64,
    /// Maximum L-BFGS iterations during Stage 2 force-field minimization.
    pub max_ff_iters: usize,
    /// Temperature (`K`) recorded for Boltzmann context.
    pub temperature_k: f64,
}

impl Default for ConformerGenConfig {
    fn default() -> Self {
        Self {
            n_conformers: 8,
            max_attempts: 24,
            seed: 42,
            rmsd_threshold_a: 0.35,
            energy_window_kcal_mol: 5.0,
            max_ff_iters: 600,
            temperature_k: DEFAULT_TEMPERATURE_K,
        }
    }
}

/// Generated 3D conformer ensemble together with atom-index mappings between heavy atoms
/// and explicit hydrogens inside each [`Conformer3D`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GeneratedConformerEnsemble {
    pub ensemble: ConformerEnsemble,
    /// Maps each heavy-atom index `0..n_heavy` to its 3D atom index in `Conformer3D::atoms`.
    pub heavy_to_3d: Vec<usize>,
    /// For each heavy-atom index `0..n_heavy`, lists 3D atom indices of directly bonded `H` atoms.
    pub heavy_attached_h: Vec<Vec<usize>>,
    /// Number of embedding attempts that converged with valid stereochemistry and finite geometry.
    pub converged_count: usize,
    /// Number of valid conformers pruned due to RMSD deduplication or energy window.
    pub pruned_duplicates: usize,
    /// Non-fatal geometry warnings (e.g. distorted non-cage sp3 bond angles > 150°).
    #[serde(default)]
    pub warnings: Vec<String>,
}

// ============================================================================
// 1. Deterministic PRNG (SplitMix64)
// ============================================================================

#[derive(Clone, Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform `f64` in `[0.0, 1.0)`.
    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uniform `f64` in `[-1.0, 1.0]`.
    #[inline]
    fn next_signed(&mut self) -> f64 {
        2.0 * self.next_f64() - 1.0
    }
}

// ============================================================================
// 2. Internal Molecular Graph & Force-Field Topology
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Hybridization {
    Terminal,
    Sp,
    Sp2,
    Sp3,
    Aromatic,
}

#[derive(Clone, Debug)]
struct MolBond {
    a: usize,
    b: usize,
    order: u8,
    aromatic: bool,
    stereo: BondStereoTag,
    is_amide: bool,
    is_ester_co: bool,
    is_thioester_cs: bool,
    in_ring: bool,
    smallest_ring: Option<usize>,
    r0: f64,
    k_stretch: f64,
}

#[derive(Clone, Debug)]
struct AngleTerm {
    i: usize, // end 1
    j: usize, // center
    k: usize, // end 2
    theta0: f64,
    k_bend: f64,
    is_linear: bool,
}

#[derive(Clone, Debug)]
struct TorsionTerm {
    i: usize,
    j: usize,
    k: usize,
    l: usize,
    /// Multiplicity `n` in `0.5 * v * (1 + s * cos(n * phi))`.
    n: f64,
    /// Sign `+1.0` (maximum at 0°) or `-1.0` (minimum at 0°).
    s: f64,
    /// Barrier height `kcal/mol`.
    v: f64,
}

#[derive(Clone, Debug)]
struct ImproperTerm {
    center: usize,
    a: usize,
    b: usize,
    c: usize,
    k_oop: f64,
}

/// RMS gradient convergence tolerance (`kcal / (mol · Å)`) for Stage 2 L-BFGS minimization.
const STAGE2_RMS_GRAD_TOL: f64 = 0.05;

/// Hard upper bound on graph automorphisms enumerated for symmetry-aware RMSD deduplication.
const MAX_SYMMETRY_AUTOMORPHISMS: usize = 128;

#[derive(Clone, Debug)]
struct ChiralConstraint {
    /// Index of the central atom in 3D coordinates.
    center: usize,
    /// Ordered 4 points `[p0, p1, p2, p3]` such that `sign * V(p0,p1,p2,p3) > 0`.
    /// For 3-coordinate pyramidal centers (sulfoxides, phosphines), `p3` is the center atom
    /// (since `V(p0,p1,p2,p_lp) == 4 * V(p0,p1,p2,p_c)` for `p_lp = 4*p_c - p0 - p1 - p2`).
    nbs: [usize; 4],
    /// `+1.0` for CCW (`@` / `S`), `-1.0` for CW (`@@` / `R`).
    target_sign: f64,
    min_volume: f64,
    /// `true` for 3-coordinate pyramidal centers (sulfoxides, phosphines) whose 4th point is the lone pair.
    is_pyramidal: bool,
    /// `true` when the central atom belongs to two or more distinct 3-membered rings
    /// (e.g. bicyclo[1.1.0]butane, benzvalene, tetrahedrane, [1.1.1]propellane).
    is_fused_3ring: bool,
}

#[derive(Clone, Debug)]
struct StereoExpectation3D {
    /// `(center_3d, [p0, p1, p2, p3_or_center], is_r, is_pyramidal)` in exact CIP rank order.
    atom_checks: Vec<(usize, [usize; 4], bool, bool)>,
    /// `(u_ref_3d, u_3d, v_3d, v_ref_3d, is_cis)` using exact CIP top substituents.
    bond_checks: Vec<(usize, usize, usize, usize, bool)>,
}

#[derive(Clone, Debug)]
struct DoubleBondStereo {
    u: usize,
    v: usize,
    u_ref: usize,
    v_ref: usize,
    /// `true` => cis (`~0°`), `false` => trans (`~180°`).
    is_cis: bool,
}

#[derive(Clone, Debug)]
struct NonBondedPair {
    i: usize,
    j: usize,
    r_min: f64,
    eps: f64,
    scale: f64, // 0.5 for 1-4, 1.0 for >=1-5
}

#[derive(Clone, Debug)]
struct AromaticRingInfo {
    /// Ordered ring perimeter atom indices in 3D coordinates.
    atoms: Vec<usize>,
    intensity_factor: f64,
}

#[derive(Clone, Debug)]
struct AnisoGroupSpec {
    kind: AnisotropicGroupKind,
    a: usize,
    b: usize,
    /// Third substituent for plane normal (carbonyl / alkene).
    c: Option<usize>,
}

#[derive(Clone, Debug)]
struct ExpandedMol {
    n_total: usize,
    elements: Vec<String>,
    formal_charges: Vec<i8>,
    isotopes: Vec<Option<u16>>,
    bonds: Vec<MolBond>,
    angles: Vec<AngleTerm>,
    torsions: Vec<TorsionTerm>,
    impropers: Vec<ImproperTerm>,
    chirals: Vec<ChiralConstraint>,
    /// All 4-coordinate sp3 centers `(center_3d, [nb0, nb1, nb2, nb3])`, stereocenter or not.
    tet_sp3_centers: Vec<(usize, [usize; 4])>,
    /// `true` when atom `i` belongs to at least one 3-membered ring.
    in_3ring: Vec<bool>,
    /// `true` when atom `i` belongs to two or more distinct 3-membered rings.
    fused_3ring: Vec<bool>,
    ez_bonds: Vec<DoubleBondStereo>,
    stereo_expect: StereoExpectation3D,
    nb_pairs: Vec<NonBondedPair>,
    aromatic_rings: Vec<AromaticRingInfo>,
    aniso_specs: Vec<AnisoGroupSpec>,
    heavy_to_3d: Vec<usize>,
    heavy_attached_h: Vec<Vec<usize>>,
    heavy_stereo_kind: Vec<u8>,
    topo_dist: Vec<u8>, // shortest-path bond distance (capped at 5)
    lower_bounds: Vec<f64>,
    upper_bounds: Vec<f64>,
    lower_bounds_sq: Vec<f64>,
    upper_bounds_sq: Vec<f64>,
    bounds_relaxed: bool,
}

// ============================================================================
// 3. Public API
// ============================================================================

/// Generate a deterministic, deduplicated, energy-windowed 3D conformer ensemble from an
/// [`AnalytMol`] graph with explicit-H expansion, stereochemical preservation, and automatic
/// [`AromaticRing3D`] / [`AnisotropicGroup3D`] annotations.
pub fn generate_conformers(
    mol: &AnalytMol,
    cfg: &ConformerGenConfig,
) -> Result<GeneratedConformerEnsemble, ConformerShiftError> {
    validate_config(cfg)?;
    if mol.atoms.is_empty() {
        return Err(ConformerShiftError::EmptyInput(
            "input molecule has no atoms".to_string(),
        ));
    }

    let em = build_expanded_mol(mol)?;
    let n = em.n_total;

    // Trivial single-atom molecule.
    if n == 1 {
        let conf = build_conformer_3d(&em, &[0.0, 0.0, 0.0], 0.0, "conf_0")?;
        return Ok(GeneratedConformerEnsemble {
            ensemble: ConformerEnsemble::new(vec![conf]),
            heavy_to_3d: em.heavy_to_3d,
            heavy_attached_h: em.heavy_attached_h,
            converged_count: 1,
            pruned_duplicates: 0,
            warnings: Vec::new(),
        });
    }

    let attempts = cfg.max_attempts.max(cfg.n_conformers).max(1);
    let mut candidates: Vec<(bool, f64, Vec<f64>)> = Vec::new();
    let mut converged_count = 0usize;
    let mut stereo_rejected_count = 0usize;

    let stage1_iters = if n <= 60 { 48 } else { 44 };
    let stage2_iters = cfg.max_ff_iters;
    let inv_sqrt_dim = 1.0 / ((3 * n) as f64).sqrt();

    for attempt in 0..attempts {
        let mut rng = SplitMix64::new(
            cfg.seed
                .wrapping_add((attempt as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        );

        let mut coords4 = sample_and_embed_4d(&em, &mut rng, attempt);

        // If >50% of chiral constraints start inverted, reflect x axis to start on right enantiomer.
        if !em.chirals.is_empty() {
            let mut wrong = 0usize;
            for ch in &em.chirals {
                let vol = chiral_signed_volume_4d(&coords4, ch.nbs);
                if vol * ch.target_sign < 0.0 {
                    wrong += 1;
                }
            }
            if wrong * 2 > em.chirals.len() {
                for i in 0..n {
                    coords4[4 * i] = -coords4[4 * i];
                }
            }
        }

        // Stage 1a: loose 4th-dim collapse with bounds + chirality + planarity.
        run_lbfgs_stage1(&em, &mut coords4, stage1_iters / 2 + 1, 0.12);
        // Stage 1b: stronger 4th-dim collapse into 3D space.
        run_lbfgs_stage1(&em, &mut coords4, stage1_iters / 2 + 1, 2.50);

        let mut coords3 = vec![0.0_f64; 3 * n];
        for i in 0..n {
            coords3[3 * i] = coords4[4 * i];
            coords3[3 * i + 1] = coords4[4 * i + 1];
            coords3[3 * i + 2] = coords4[4 * i + 2];
        }

        // If a chiral center is inverted right before Stage 2, try reflecting coords3.
        if !em.chirals.is_empty() && !verify_chirality(&em, &coords3) {
            let mut flipped = coords3.clone();
            for i in 0..n {
                flipped[3 * i] = -flipped[3 * i];
            }
            if verify_chirality(&em, &flipped) {
                coords3 = flipped;
            }
        }

        // Stage 2: UFF-inspired 3D minimization with exact analytic gradients and real RMS grad convergence.
        let chiral_w = if em.bounds_relaxed { 220.0 } else { 350.0 };
        let mut gnorm = run_lbfgs_stage2(&em, &mut coords3, stage2_iters, chiral_w, 1.0);
        let mut rms_grad = gnorm * inv_sqrt_dim;

        // If any chiral center or E/Z bond flipped, run one stronger stereo-recovery minimization.
        if (!em.chirals.is_empty() && !verify_chirality(&em, &coords3))
            || (!em.ez_bonds.is_empty() && !verify_ez(&em, &coords3))
        {
            let _ = run_lbfgs_stage2(&em, &mut coords3, stage2_iters / 2 + 40, 900.0, 1.5);
            gnorm = run_lbfgs_stage2(&em, &mut coords3, stage2_iters, chiral_w, 1.0);
            rms_grad = gnorm * inv_sqrt_dim;
        }

        // Fallback: if L-BFGS ran straight on stiff bond walls, run one gentle cleanup pass.
        if rms_grad.is_finite() && rms_grad > STAGE2_RMS_GRAD_TOL && rms_grad < 20.0 {
            let mut g_tmp = vec![0.0; 3 * n];
            let f_before = eval_stage2(&em, &coords3, &mut g_tmp, chiral_w, 1.0, true);
            let mut x_try = coords3.clone();
            let gn_try = run_lbfgs_stage2(&em, &mut x_try, stage2_iters, chiral_w, 1.0);
            let f_after = eval_stage2(&em, &x_try, &mut g_tmp, chiral_w, 1.0, true);
            if f_after.is_finite() && f_after <= f_before {
                coords3 = x_try;
                gnorm = gn_try;
                rms_grad = gnorm * inv_sqrt_dim;
            }
        }

        if !coords3.iter().all(|v| v.is_finite()) {
            continue;
        }
        if !em.chirals.is_empty() && !verify_chirality(&em, &coords3) {
            stereo_rejected_count += 1;
            continue;
        }
        if !em.ez_bonds.is_empty() && !verify_ez(&em, &coords3) {
            stereo_rejected_count += 1;
            continue;
        }

        // Independent post-generation 3D CIP stereochemistry verification directly from coordinates.
        if !verify_output_stereo_3d(&em, &coords3) {
            stereo_rejected_count += 1;
            continue;
        }

        // Reject severe non-bonded clashes unless the skeleton is heavily strained.
        let min_nb = min_nonbonded_dist(&em, &coords3);
        let clash_floor = if em.bounds_relaxed { 0.85 } else { 1.05 };
        if min_nb < clash_floor {
            continue;
        }

        let energy = evaluate_ff_energy_only(&em, &coords3);
        if !energy.is_finite() {
            continue;
        }

        let is_converged = rms_grad.is_finite() && rms_grad <= STAGE2_RMS_GRAD_TOL;
        if is_converged {
            converged_count += 1;
        }
        candidates.push((is_converged, energy, coords3));

        let min_converged = (cfg.n_conformers * 2).max(8);
        if n > 80 && converged_count >= min_converged && attempt + 1 >= cfg.n_conformers {
            break;
        }
    }

    if candidates.is_empty() {
        return Err(ConformerShiftError::InvalidGeometry(format!(
            "no conformer attempts survived stereochemistry and clash checks (stereo_rejected={stereo_rejected_count})"
        )));
    }

    // Prefer genuinely converged candidates whenever any converged.
    if converged_count > 0 {
        candidates.retain(|(conv, _, _)| *conv);
    }

    // Sort ascending by force-field energy.
    candidates.sort_by(|a, b| a.1.total_cmp(&b.1));

    let e_min = candidates[0].1;
    let heavy_indices = &em.heavy_to_3d;
    let heavy_sym = heavy_atom_symmetry(&em);

    // Align to lowest-energy conformer and deduplicate by symmetry-aware heavy-atom Kabsch RMSD + energy window.
    let mut kept: Vec<(f64, Vec<f64>)> = Vec::with_capacity(cfg.n_conformers);
    let mut pruned_duplicates = 0usize;

    let ref_coords = center_coords_on_subset(&candidates[0].2, heavy_indices);
    kept.push((candidates[0].1, ref_coords));

    for (_, e, mut c) in candidates.into_iter().skip(1) {
        if kept.len() >= cfg.n_conformers {
            break;
        }
        if e - e_min > cfg.energy_window_kcal_mol {
            pruned_duplicates += 1;
            continue;
        }
        let mut is_dup = false;
        let mut aligned_to_ref = None;
        for (idx, (_, prev_c)) in kept.iter().enumerate() {
            if idx == 0 {
                // Always align kept conformers to kept[0] via identity permutation so atom indices never shift.
                let (id_rmsd, aligned) = kabsch_align_coords(&c, prev_c, heavy_indices);
                aligned_to_ref = Some(aligned);
                if id_rmsd < cfg.rmsd_threshold_a {
                    is_dup = true;
                    break;
                }
                if (heavy_sym.core_perms.len() > 1 || !heavy_sym.leaf_groups.is_empty())
                    && symmetry_aware_kabsch_rmsd(&c, prev_c, heavy_indices, &heavy_sym)
                        < cfg.rmsd_threshold_a
                {
                    is_dup = true;
                    break;
                }
            } else {
                let rmsd = symmetry_aware_kabsch_rmsd(&c, prev_c, heavy_indices, &heavy_sym);
                if rmsd < cfg.rmsd_threshold_a {
                    is_dup = true;
                    break;
                }
            }
        }
        if is_dup {
            pruned_duplicates += 1;
            continue;
        }
        if let Some(al) = aligned_to_ref {
            c = al;
        }
        kept.push((e, c));
    }

    let mut conformers = Vec::with_capacity(kept.len());
    for (idx, (e, coords)) in kept.into_iter().enumerate() {
        let rel_e = (e - e_min).max(0.0);
        let conf = build_conformer_3d(&em, &coords, rel_e, &format!("conf_{idx}"))?;
        conformers.push(conf);
    }

    let warnings = detect_distorted_sp3_warnings(&em, &conformers);

    Ok(GeneratedConformerEnsemble {
        ensemble: ConformerEnsemble::new(conformers),
        heavy_to_3d: em.heavy_to_3d,
        heavy_attached_h: em.heavy_attached_h,
        converged_count,
        pruned_duplicates,
        warnings,
    })
}

/// Parse a SMILES string and generate a 3D conformer ensemble using [`generate_conformers`].
pub fn generate_conformers_from_smiles(
    smiles: &str,
    cfg: &ConformerGenConfig,
) -> Result<(AnalytMol, GeneratedConformerEnsemble), ConformerShiftError> {
    let mol = AnalytMol::from_smiles(smiles)
        .map_err(|e| ConformerShiftError::InvalidGeometry(format!("SMILES parse error: {e}")))?;
    let ens = generate_conformers(&mol, cfg)?;
    Ok((mol, ens))
}

/// Compute heavy-atom optimal rigid-body RMSD (`Å`) between two conformers using
/// Horn's (1987) closed-form 4×4 quaternion eigensystem.
pub fn kabsch_rmsd_heavy(a: &Conformer3D, b: &Conformer3D, heavy_indices: &[usize]) -> f64 {
    let mut ca = Vec::with_capacity(heavy_indices.len() * 3);
    let mut cb = Vec::with_capacity(heavy_indices.len() * 3);
    for &idx in heavy_indices {
        if idx >= a.atoms.len() || idx >= b.atoms.len() {
            return f64::NAN;
        }
        let pa = a.atoms[idx].coords_angstrom;
        let pb = b.atoms[idx].coords_angstrom;
        ca.push(pa[0]);
        ca.push(pa[1]);
        ca.push(pa[2]);
        cb.push(pb[0]);
        cb.push(pb[1]);
        cb.push(pb[2]);
    }
    let idxs: Vec<usize> = (0..heavy_indices.len()).collect();
    horn_kabsch_rmsd_and_transform(&ca, &cb, &idxs).0
}

/// Format a [`Conformer3D`] as a standard V2000 SDF / Molblock string terminated by `$$$$`.
pub fn conformer_to_sdf_block(name: &str, conf: &Conformer3D) -> String {
    let mut out = String::with_capacity(conf.atoms.len() * 80 + conf.bonds.len() * 24 + 160);
    let clean_name = name.replace(['\r', '\n'], " ");
    out.push_str(&clean_name);
    out.push('\n');
    out.push_str("  FERRIC  01012600003D 0   0.00000     0.00000     0\n");
    out.push('\n');
    out.push_str(&format!(
        "{:>3}{:>3}  0  0  0  0  0  0  0  0999 V2000\n",
        conf.atoms.len(),
        conf.bonds.len()
    ));
    for atom in &conf.atoms {
        let [x, y, z] = atom.coords_angstrom;
        let chg_code = match atom.formal_charge.unwrap_or(0) {
            3 => 1,
            2 => 2,
            1 => 3,
            -1 => 5,
            -2 => 6,
            -3 => 7,
            _ => 0,
        };
        out.push_str(&format!(
            "{x:>10.4}{y:>10.4}{z:>10.4} {:<3} 0{chg_code:>3}  0  0  0  0  0  0  0  0  0  0\n",
            atom.element
        ));
    }
    for bond in &conf.bonds {
        let bo = if bond.aromatic {
            4
        } else {
            bond.order.clamp(1, 3)
        };
        out.push_str(&format!(
            "{:>3}{:>3}{:>3}  0  0  0  0\n",
            bond.atom_a + 1,
            bond.atom_b + 1,
            bo
        ));
    }
    let iso_entries: Vec<(usize, u16)> = conf
        .atoms
        .iter()
        .enumerate()
        .filter_map(|(idx, a)| a.isotope.filter(|&m| m > 0).map(|m| (idx + 1, m)))
        .collect();
    for chunk in iso_entries.chunks(8) {
        out.push_str(&format!("M  ISO{:>3}", chunk.len()));
        for &(idx1, mass) in chunk {
            out.push_str(&format!("{idx1:>4}{mass:>4}"));
        }
        out.push('\n');
    }
    out.push_str("M  END\n");
    out.push_str(&format!(
        "> <ENERGY_KCAL_MOL>\n{:.4}\n\n$$$$\n",
        conf.energy_kcal_mol
    ));
    out
}

/// Format a [`Conformer3D`] as a standard XYZ coordinate file string.
pub fn conformer_to_xyz(conf: &Conformer3D) -> String {
    let mut out = String::with_capacity(conf.atoms.len() * 48 + 64);
    out.push_str(&format!("{}\n", conf.atoms.len()));
    out.push_str(&format!(
        "{} energy_kcal_mol={:.4}\n",
        conf.id, conf.energy_kcal_mol
    ));
    for atom in &conf.atoms {
        let [x, y, z] = atom.coords_angstrom;
        out.push_str(&format!(
            "{:<2} {:>12.6} {:>12.6} {:>12.6}\n",
            atom.element, x, y, z
        ));
    }
    out
}

// ============================================================================
// 4. Configuration Validation & Conformer3D Assembly
// ============================================================================

fn validate_config(cfg: &ConformerGenConfig) -> Result<(), ConformerShiftError> {
    if cfg.n_conformers == 0 || cfg.n_conformers > MAX_CONFORMER_GEN_COUNT {
        return Err(ConformerShiftError::InvalidParameter(format!(
            "n_conformers must be in 1..={MAX_CONFORMER_GEN_COUNT}, got {}",
            cfg.n_conformers
        )));
    }
    if cfg.max_attempts == 0 {
        return Err(ConformerShiftError::InvalidParameter(
            "max_attempts must be >= 1".to_string(),
        ));
    }
    if !cfg.rmsd_threshold_a.is_finite() || cfg.rmsd_threshold_a < 0.0 {
        return Err(ConformerShiftError::InvalidParameter(
            "rmsd_threshold_a must be finite and >= 0".to_string(),
        ));
    }
    if !cfg.energy_window_kcal_mol.is_finite() || cfg.energy_window_kcal_mol <= 0.0 {
        return Err(ConformerShiftError::InvalidParameter(
            "energy_window_kcal_mol must be finite and > 0".to_string(),
        ));
    }
    if !cfg.temperature_k.is_finite() || cfg.temperature_k <= 0.0 {
        return Err(ConformerShiftError::InvalidTemperature(format!(
            "temperature_k must be finite and > 0, got {}",
            cfg.temperature_k
        )));
    }
    Ok(())
}

fn build_conformer_3d(
    em: &ExpandedMol,
    coords: &[f64],
    energy_kcal_mol: f64,
    id: &str,
) -> Result<Conformer3D, ConformerShiftError> {
    let n = em.n_total;
    let mut atoms = Vec::with_capacity(n);
    for i in 0..n {
        let mut atom = Atom3D::new(
            em.elements[i].clone(),
            [coords[3 * i], coords[3 * i + 1], coords[3 * i + 2]],
            i,
        );
        if em.formal_charges[i] != 0 {
            atom = atom.with_formal_charge(em.formal_charges[i]);
        }
        if let Some(iso) = em.isotopes[i] {
            atom = atom.with_isotope(iso);
        }
        atoms.push(atom);
    }

    let bonds: Vec<Bond3D> = em
        .bonds
        .iter()
        .map(|b| {
            if b.aromatic {
                Bond3D::aromatic(b.a, b.b, b.order)
            } else {
                Bond3D::new(b.a, b.b, b.order)
            }
        })
        .collect();

    let mut aromatic_rings = Vec::with_capacity(em.aromatic_rings.len());
    for ring in &em.aromatic_rings {
        let verts: Vec<[f64; 3]> = ring
            .atoms
            .iter()
            .map(|&idx| atoms[idx].coords_angstrom)
            .collect();
        if let Ok(r3d) =
            AromaticRing3D::from_vertices(verts, ring.intensity_factor, ring.atoms.clone())
        {
            aromatic_rings.push(r3d);
        }
    }

    let mut anisotropic_groups = Vec::with_capacity(em.aniso_specs.len());
    for spec in &em.aniso_specs {
        let pa = atoms[spec.a].coords_angstrom;
        let pb = atoms[spec.b].coords_angstrom;
        match spec.kind {
            AnisotropicGroupKind::Carbonyl => {
                if let Some(ci) = spec.c {
                    let pc = atoms[ci].coords_angstrom;
                    if let Ok(g) =
                        AnisotropicGroup3D::carbonyl_from_atoms(pa, pb, pc, vec![spec.a, spec.b])
                    {
                        anisotropic_groups.push(g);
                    }
                }
            }
            AnisotropicGroupKind::Alkyne => {
                if let Ok(g) = AnisotropicGroup3D::alkyne_from_atoms(pa, pb, vec![spec.a, spec.b]) {
                    anisotropic_groups.push(g);
                }
            }
            AnisotropicGroupKind::Alkene => {
                if let Some(ci) = spec.c {
                    let pc = atoms[ci].coords_angstrom;
                    let center = [
                        0.5 * (pa[0] + pb[0]),
                        0.5 * (pa[1] + pb[1]),
                        0.5 * (pa[2] + pb[2]),
                    ];
                    let normal = v3_cross(v3_sub(pb, pa), v3_sub(pc, pa));
                    if v3_norm(normal) > 1e-9 {
                        if let Ok(g) = AnisotropicGroup3D::new(
                            AnisotropicGroupKind::Alkene,
                            center,
                            normal,
                            DEFAULT_ALKENE_ANISO_PPM_A3,
                            vec![spec.a, spec.b],
                        ) {
                            anisotropic_groups.push(g);
                        }
                    }
                }
            }
            AnisotropicGroupKind::Custom => {}
        }
    }

    let conf = Conformer3D {
        id: id.to_string(),
        energy_kcal_mol,
        atoms,
        bonds,
        aromatic_rings,
        anisotropic_groups,
    };
    conf.validate()?;
    Ok(conf)
}

// ============================================================================
// 5. Explicit-H Expansion, Perception & Bounds Matrix Construction
// ============================================================================

fn build_expanded_mol(mol: &AnalytMol) -> Result<ExpandedMol, ConformerShiftError> {
    let n_orig = mol.atoms.len();

    // Order non-protium ("heavy", including [2H]/[3H]/D/T to match nmr_gnn & conformer_gnn_3d)
    // atoms first (0..n_heavy), then explicit protium H from input, then added implicit H.
    let mut heavy_orig = Vec::with_capacity(n_orig);
    let mut exp_h_orig = Vec::new();
    for (i, a) in mol.atoms.iter().enumerate() {
        if is_protium_atom(a) {
            exp_h_orig.push(i);
        } else {
            heavy_orig.push(i);
        }
    }
    let n_heavy = heavy_orig.len();
    let mut orig_to_3d = vec![0usize; n_orig];

    let mut elements = Vec::with_capacity(n_orig * 2);
    let mut z_nums = Vec::with_capacity(n_orig * 2);
    let mut formal_charges = Vec::with_capacity(n_orig * 2);
    let mut isotopes = Vec::with_capacity(n_orig * 2);

    for (new_idx, &old_idx) in heavy_orig.iter().enumerate() {
        orig_to_3d[old_idx] = new_idx;
        let a = &mol.atoms[old_idx];
        let (el, iso) = match a.element.as_str() {
            "D" => ("H".to_string(), a.isotope.or(Some(2))),
            "T" => ("H".to_string(), a.isotope.or(Some(3))),
            other => (other.to_string(), a.isotope),
        };
        elements.push(el);
        z_nums.push(atomic_number(&a.element));
        formal_charges.push(a.formal_charge);
        isotopes.push(iso);
    }
    for &old_idx in &exp_h_orig {
        let new_idx = elements.len();
        orig_to_3d[old_idx] = new_idx;
        elements.push("H".to_string());
        z_nums.push(1);
        formal_charges.push(mol.atoms[old_idx].formal_charge);
        isotopes.push(mol.atoms[old_idx].isotope);
    }

    // Track explicit protium H attached to each heavy atom.
    let mut heavy_attached_h: Vec<Vec<usize>> = vec![Vec::new(); n_heavy];
    for b in &mol.bonds {
        let ua = orig_to_3d[b.a];
        let ub = orig_to_3d[b.b];
        if ua < n_heavy && ub >= n_heavy {
            heavy_attached_h[ua].push(ub);
        } else if ub < n_heavy && ua >= n_heavy {
            heavy_attached_h[ub].push(ua);
        }
    }

    // Track the first added implicit H index per original heavy atom for SMILES_BRACKET_H_SENTINEL.
    let mut first_added_h: Vec<Option<usize>> = vec![None; n_orig];
    let mut raw_bonds: Vec<(usize, usize, u8, bool, BondStereoTag)> =
        Vec::with_capacity(mol.bonds.len() + n_orig);
    let mut raw_bond_orig: Vec<Option<usize>> = Vec::with_capacity(mol.bonds.len() + n_orig);

    for (orig_bi, b) in mol.bonds.iter().enumerate() {
        if b.a < n_orig && b.b < n_orig && b.a != b.b {
            raw_bonds.push((
                orig_to_3d[b.a],
                orig_to_3d[b.b],
                b.order.clamp(1, 3),
                b.aromatic,
                b.stereo,
            ));
            raw_bond_orig.push(Some(orig_bi));
        }
    }

    for (h_pos, &old_idx) in heavy_orig.iter().enumerate() {
        let ih = mol.implicit_h_count(old_idx) as usize;
        if elements.len() + ih > MAX_CONFORMER_GEN_ATOMS {
            return Err(ConformerShiftError::InvalidParameter(format!(
                "molecule exceeds MAX_CONFORMER_GEN_ATOMS ({MAX_CONFORMER_GEN_ATOMS}) after explicit-H expansion"
            )));
        }
        for k in 0..ih {
            let h_idx = elements.len();
            if k == 0 {
                first_added_h[old_idx] = Some(h_idx);
            }
            elements.push("H".to_string());
            z_nums.push(1);
            formal_charges.push(0);
            isotopes.push(None);
            heavy_attached_h[h_pos].push(h_idx);
            raw_bonds.push((h_pos, h_idx, 1, false, BondStereoTag::None));
            raw_bond_orig.push(None);
        }
    }

    let n_total = elements.len();
    if n_total > MAX_CONFORMER_GEN_ATOMS {
        return Err(ConformerShiftError::InvalidParameter(format!(
            "molecule has {n_total} explicit atoms, exceeding MAX_CONFORMER_GEN_ATOMS ({MAX_CONFORMER_GEN_ATOMS})"
        )));
    }

    let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_total];
    for (bi, &(a, b, _, _, _)) in raw_bonds.iter().enumerate() {
        adj[a].push((b, bi));
        adj[b].push((a, bi));
    }

    // Ring & aromaticity perception on original AnalytMol (mapped to 3D indices).
    let (arom_atom_flags_orig, arom_bond_flags_orig) = mol.perceive_aromaticity_flags();
    let mut is_arom_atom = vec![false; n_total];
    for (old_idx, &flag) in arom_atom_flags_orig.iter().enumerate() {
        is_arom_atom[orig_to_3d[old_idx]] = flag;
    }
    let mut bond_aromatic_override = vec![false; raw_bonds.len()];
    for (bi, &flag) in arom_bond_flags_orig.iter().enumerate() {
        if bi < raw_bonds.len() {
            bond_aromatic_override[bi] = flag || raw_bonds[bi].3;
            if flag {
                raw_bonds[bi].3 = true;
            }
        }
    }

    let sssr_orig = mol.sssr_rings();
    let mut sssr: Vec<Vec<usize>> = Vec::with_capacity(sssr_orig.len());
    for r in &sssr_orig {
        sssr.push(r.iter().map(|&idx| orig_to_3d[idx]).collect());
    }

    let mut atom_smallest_ring = vec![None::<usize>; n_total];
    let mut atom_in_ring_sizes: Vec<Vec<usize>> = vec![Vec::new(); n_total];
    let mut bond_smallest_ring = vec![None::<usize>; raw_bonds.len()];
    let mut bond_map: HashMap<(usize, usize), usize> = HashMap::with_capacity(raw_bonds.len());
    for (bi, &(a, b, _, _, _)) in raw_bonds.iter().enumerate() {
        bond_map.insert((a.min(b), a.max(b)), bi);
    }

    // Basis-independent 3-membered ring topology per atom:
    // - `in_3ring[i]`: atom belongs to >= 1 triangle.
    // - `fused_3ring[i]`: two distinct triangles containing `i` share a bond incident on `i`
    //   (bicyclobutane, benzvalene, tetrahedrane, [1.1.1]propellane).
    // - `spiro_22[i]`: 4-coord center whose 4 neighbors split into two disjoint triangles
    //   (spiropentane, dispiro[2.0.2.1]heptane) — keeps strict stereo and containment checks.
    let mut in_3ring = vec![false; n_total];
    let mut fused_3ring = vec![false; n_total];
    let mut spiro_22 = vec![false; n_total];
    for (i, nbs) in adj.iter().enumerate() {
        let mut tris: Vec<(usize, usize)> = Vec::new();
        for a in 0..nbs.len() {
            let u = nbs[a].0;
            for &(v, _) in nbs.iter().skip(a + 1) {
                if bond_map.contains_key(&(u.min(v), u.max(v))) {
                    tris.push((u, v));
                }
            }
        }
        if !tris.is_empty() {
            in_3ring[i] = true;
        }
        'fused: for t1 in 0..tris.len() {
            for t2 in (t1 + 1)..tris.len() {
                if tris[t1].0 == tris[t2].0
                    || tris[t1].0 == tris[t2].1
                    || tris[t1].1 == tris[t2].0
                    || tris[t1].1 == tris[t2].1
                {
                    fused_3ring[i] = true;
                    break 'fused;
                }
            }
        }
        if !fused_3ring[i] && nbs.len() == 4 && tris.len() == 2 {
            spiro_22[i] = true;
        }
    }

    let mut aromatic_rings: Vec<AromaticRingInfo> = Vec::new();
    for r in &sssr {
        let len = r.len();
        let mut all_arom_bonds = true;
        for w in 0..len {
            let u = r[w];
            let v = r[(w + 1) % len];
            atom_in_ring_sizes[u].push(len);
            if atom_smallest_ring[u].is_none_or(|prev| len < prev) {
                atom_smallest_ring[u] = Some(len);
            }
            if let Some(&bi) = bond_map.get(&(u.min(v), u.max(v))) {
                if bond_smallest_ring[bi].is_none_or(|prev| len < prev) {
                    bond_smallest_ring[bi] = Some(len);
                }
                if !raw_bonds[bi].3 {
                    all_arom_bonds = false;
                }
            } else {
                all_arom_bonds = false;
            }
        }
        if all_arom_bonds && (5..=7).contains(&len) {
            let intensity = if len == 6 { 1.0 } else { 0.90 };
            aromatic_rings.push(AromaticRingInfo {
                atoms: r.clone(),
                intensity_factor: intensity,
            });
            for &u in r {
                is_arom_atom[u] = true;
            }
        }
    }

    // Identify amide C(=O)-N, ester C(=O)-O, thioester C(=O)-S, nitro N, and alkene C predicates.
    let is_carbonyl_c = |idx: usize| -> bool {
        if z_nums[idx] != 6 {
            return false;
        }
        adj[idx].iter().any(|&(nb, bi)| {
            !raw_bonds[bi].3 && raw_bonds[bi].2 == 2 && matches!(z_nums[nb], 8 | 16)
        })
    };
    let is_nitro_n = |idx: usize| -> bool {
        z_nums[idx] == 7 && adj[idx].iter().filter(|&&(nb, _)| z_nums[nb] == 8).count() >= 2
    };
    let is_alkene_c = |idx: usize| -> bool {
        !is_arom_atom[idx]
            && z_nums[idx] == 6
            && adj[idx]
                .iter()
                .any(|&(nb, bi)| !raw_bonds[bi].3 && raw_bonds[bi].2 == 2 && z_nums[nb] == 6)
    };
    let has_non_arom_multiple_bond = |idx: usize| -> bool {
        adj[idx]
            .iter()
            .any(|&(_, bi)| !raw_bonds[bi].3 && raw_bonds[bi].2 >= 2)
    };

    let mut is_amide_n = vec![false; n_total];
    let mut is_amide_bond = vec![false; raw_bonds.len()];
    let mut is_ester_co_bond = vec![false; raw_bonds.len()];
    let mut is_thioester_cs_bond = vec![false; raw_bonds.len()];
    for (bi, &(a, b, order, arom, _)) in raw_bonds.iter().enumerate() {
        if arom || order != 1 {
            continue;
        }
        if (is_carbonyl_c(a) && z_nums[b] == 7) || (is_carbonyl_c(b) && z_nums[a] == 7) {
            is_amide_bond[bi] = true;
            let n_idx = if z_nums[a] == 7 { a } else { b };
            is_amide_n[n_idx] = true;
        }
        if (is_carbonyl_c(a) && z_nums[b] == 8) || (is_carbonyl_c(b) && z_nums[a] == 8) {
            let o_idx = if z_nums[a] == 8 { a } else { b };
            if adj[o_idx].len() >= 2 {
                is_ester_co_bond[bi] = true;
            }
        }
        if (is_carbonyl_c(a) && z_nums[b] == 16) || (is_carbonyl_c(b) && z_nums[a] == 16) {
            let s_idx = if z_nums[a] == 16 { a } else { b };
            if adj[s_idx].len() >= 2 && !has_non_arom_multiple_bond(s_idx) {
                is_thioester_cs_bond[bi] = true;
            }
        }
    }

    // Exclude strained small-ring N (3-membered rings, endocyclic 4-membered rings) and
    // bridgehead N from aniline/enamine sp2 planarization.
    let is_strained_or_bridgehead_n = |idx: usize| -> bool {
        if z_nums[idx] != 7 {
            return false;
        }
        if atom_smallest_ring[idx] == Some(3) {
            return true;
        }
        if atom_smallest_ring[idx] == Some(4)
            && adj[idx]
                .iter()
                .filter(|&&(_, bi)| bond_smallest_ring[bi] == Some(4))
                .count()
                >= 2
        {
            return true;
        }
        if atom_in_ring_sizes[idx].len() >= 2
            && adj[idx]
                .iter()
                .filter(|&&(nb, bi)| z_nums[nb] != 1 && bond_smallest_ring[bi].is_some())
                .count()
                >= 3
        {
            return true;
        }
        false
    };

    // Hybridization assignment.
    let mut hyb = vec![Hybridization::Sp3; n_total];
    for i in 0..n_total {
        if z_nums[i] == 1 || adj[i].len() <= 1 {
            hyb[i] = Hybridization::Terminal;
            continue;
        }
        if is_arom_atom[i] {
            hyb[i] = Hybridization::Aromatic;
            continue;
        }
        let mut n_double = 0usize;
        let mut n_triple = 0usize;
        for &(_, bi) in &adj[i] {
            if !raw_bonds[bi].3 {
                if raw_bonds[bi].2 == 2 {
                    n_double += 1;
                } else if raw_bonds[bi].2 >= 3 {
                    n_triple += 1;
                }
            }
        }
        if n_triple > 0 || n_double >= 2 {
            // Note: S(=O)2 and P(=O) are tetrahedral/hypervalent, not linear sp!
            // Nitro groups written as N(=O)=O are trigonal planar sp2, not linear sp!
            if matches!(z_nums[i], 15 | 16) && adj[i].len() >= 3 {
                hyb[i] = Hybridization::Sp3;
            } else if z_nums[i] == 7 && is_nitro_n(i) && adj[i].len() >= 3 {
                hyb[i] = Hybridization::Sp2;
            } else {
                hyb[i] = Hybridization::Sp;
            }
        } else if n_double == 1 || is_amide_n[i] {
            // Sulfoxides S(=O), selenoxides, phosphine oxides, and 3-coord chiral S/P are pyramidal sp3.
            if matches!(z_nums[i], 15 | 16 | 33 | 34 | 52) && adj[i].len() >= 3 {
                hyb[i] = Hybridization::Sp3;
            } else {
                hyb[i] = Hybridization::Sp2;
            }
        } else if z_nums[i] == 7
            && adj[i].len() == 3
            && !is_strained_or_bridgehead_n(i)
            && adj[i]
                .iter()
                .any(|&(nb, _)| is_arom_atom[nb] || is_alkene_c(nb))
        {
            // Aniline- and enamine-like nitrogens partially planarize through conjugation,
            // except inside 3/4-membered rings or at bridgehead positions.
            hyb[i] = Hybridization::Sp2;
        } else {
            hyb[i] = Hybridization::Sp3;
        }
    }

    // Identify aromatic lactam/imide C(=O)-N bonds (e.g. caffeine, uracil, nucleobases),
    // which are experimentally longer (~1.38 Å) than pyridine C-N (~1.345 Å).
    let is_arom_lactam_cn = |a: usize, b: usize, arom: bool| -> bool {
        if !arom {
            return false;
        }
        (is_carbonyl_c(a) && z_nums[b] == 7) || (is_carbonyl_c(b) && z_nums[a] == 7)
    };

    // Build MolBond list with equilibrium bond lengths and force constants.
    let mut bonds = Vec::with_capacity(raw_bonds.len());
    for (bi, &(a, b, order, arom, stereo)) in raw_bonds.iter().enumerate() {
        let mut r0 = ideal_bond_length(
            z_nums[a],
            z_nums[b],
            hyb[a],
            hyb[b],
            order,
            arom,
            is_amide_bond[bi],
            is_ester_co_bond[bi],
            bond_smallest_ring[bi],
        );
        if is_arom_lactam_cn(a, b, arom) {
            r0 = 1.380;
        }
        let k_stretch = match (arom, order) {
            (_, 3) => 950.0,
            (false, 2) => 800.0,
            (true, _) => 720.0,
            _ => {
                if z_nums[a] == 1 || z_nums[b] == 1 {
                    580.0
                } else {
                    600.0
                }
            }
        };
        bonds.push(MolBond {
            a,
            b,
            order,
            aromatic: arom,
            stereo,
            is_amide: is_amide_bond[bi],
            is_ester_co: is_ester_co_bond[bi],
            is_thioester_cs: is_thioester_cs_bond[bi],
            in_ring: bond_smallest_ring[bi].is_some(),
            smallest_ring: bond_smallest_ring[bi],
            r0,
            k_stretch,
        });
    }

    // Map aromatic ring membership for fast angle checks.
    let mut atom_arom_rings: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_total];
    for (ri, r) in aromatic_rings.iter().enumerate() {
        let len = r.atoms.len();
        for &a in &r.atoms {
            atom_arom_rings[a].push((ri, len));
        }
    }
    let mut atom_sssr_rings: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_total];
    for (ri, r) in sssr.iter().enumerate() {
        let len = r.len();
        for &a in r {
            atom_sssr_rings[a].push((ri, len));
        }
    }

    // Build AngleTerms.
    let mut angles = Vec::new();
    for j in 0..n_total {
        let deg = adj[j].len();
        if deg < 2 {
            continue;
        }
        for p in 0..deg {
            let (i, bi_ij) = adj[j][p];
            for &(k, bi_jk) in adj[j].iter().skip(p + 1) {
                let (mut theta0, mut k_bend, is_linear) = ideal_bond_angle(
                    j,
                    i,
                    k,
                    z_nums[j],
                    hyb[j],
                    &bonds[bi_ij],
                    &bonds[bi_jk],
                    &atom_arom_rings,
                    &atom_sssr_rings,
                    &aromatic_rings,
                    &sssr,
                );
                // Spiro[2.2] inter-ring angles are ~137° (two perpendicular 3-membered rings),
                // not tetrahedral 109.5°.
                if spiro_22[j] && !bond_map.contains_key(&(i.min(k), i.max(k))) {
                    theta0 = 137.0_f64.to_radians();
                    k_bend = k_bend.max(120.0);
                }
                angles.push(AngleTerm {
                    i,
                    j,
                    k,
                    theta0,
                    k_bend,
                    is_linear,
                });
            }
        }
    }

    // Topological shortest-path distances (capped at 5).
    let mut topo_dist = vec![5u8; n_total * n_total];
    let mut queue = Vec::with_capacity(n_total);
    for src in 0..n_total {
        topo_dist[src * n_total + src] = 0;
        queue.clear();
        queue.push((src, 0u8));
        let mut head = 0usize;
        while head < queue.len() {
            let (u, d) = queue[head];
            head += 1;
            if d >= 4 {
                continue;
            }
            for &(v, _) in &adj[u] {
                let slot = src * n_total + v;
                if topo_dist[slot] > d + 1 {
                    topo_dist[slot] = d + 1;
                    queue.push((v, d + 1));
                }
            }
        }
    }

    // Extract chiral center constraints (4-coord tetrahedral & 3-coord pyramidal S/P/Se/Te/As).
    let mol_adj = mol.adjacency();
    let perceived_stereo = mol.perceive_cip_stereo();
    let map_ligand_to_3d = |orig_center: usize, center_3d: usize, lid: usize| -> Option<usize> {
        if lid == SMILES_BRACKET_H_SENTINEL {
            first_added_h[orig_center].or_else(|| heavy_attached_h[center_3d].first().copied())
        } else if lid == SMILES_LONE_PAIR_SENTINEL {
            Some(center_3d)
        } else if lid < n_orig {
            Some(orig_to_3d[lid])
        } else {
            None
        }
    };

    let mut chirals = Vec::new();
    for (h_pos, &old_idx) in heavy_orig.iter().enumerate() {
        let atom = &mol.atoms[old_idx];
        let is_tet = adj[h_pos].len() == 4;
        let is_pyr = is_pyramidal_lone_pair_center(mol, &mol_adj, old_idx) && adj[h_pos].len() == 3;
        match atom.stereo_tag {
            AtomStereoTag::None => {}
            AtomStereoTag::TetrahedralCw | AtomStereoTag::TetrahedralCcw => {
                if !is_tet && !is_pyr {
                    return Err(ConformerShiftError::InvalidGeometry(format!(
                        "unsupported tetrahedral stereo tag {:?} on {}-coordinate atom {} ({})",
                        atom.stereo_tag,
                        adj[h_pos].len(),
                        old_idx,
                        atom.element
                    )));
                }
                if !atom.smiles_neighbor_order.is_empty() {
                    let mut mapped: Vec<usize> = Vec::with_capacity(4);
                    for &lid in &atom.smiles_neighbor_order {
                        if let Some(t) = map_ligand_to_3d(old_idx, h_pos, lid) {
                            if !mapped.contains(&t) {
                                mapped.push(t);
                            }
                        }
                    }
                    if is_pyr && mapped.len() == 3 {
                        mapped.push(h_pos);
                    } else if is_tet && mapped.len() < 4 {
                        for &(nb, _) in &adj[h_pos] {
                            if !mapped.contains(&nb) {
                                mapped.push(nb);
                                if mapped.len() == 4 {
                                    break;
                                }
                            }
                        }
                    }
                    if mapped.len() != 4 {
                        return Err(ConformerShiftError::InvalidGeometry(format!(
                            "could not map 4 stereo ligands for atom {} ({})",
                            old_idx, atom.element
                        )));
                    }
                    let target_sign = if atom.stereo_tag == AtomStereoTag::TetrahedralCw {
                        -1.0
                    } else {
                        1.0
                    };
                    chirals.push(ChiralConstraint {
                        center: h_pos,
                        nbs: [mapped[0], mapped[1], mapped[2], mapped[3]],
                        target_sign,
                        min_volume: 1.5,
                        is_pyramidal: is_pyr,
                        is_fused_3ring: fused_3ring[h_pos],
                    });
                } else {
                    return Err(ConformerShiftError::InvalidGeometry(format!(
                        "tetrahedral stereo tag {:?} on atom {} ({}) lacks neighbor order",
                        atom.stereo_tag, old_idx, atom.element
                    )));
                }
            }
            AtomStereoTag::R | AtomStereoTag::S => {
                if !is_tet && !is_pyr {
                    return Err(ConformerShiftError::InvalidGeometry(format!(
                        "unsupported R/S stereo tag {:?} on {}-coordinate atom {} ({})",
                        atom.stereo_tag,
                        adj[h_pos].len(),
                        old_idx,
                        atom.element
                    )));
                }
                let ranked =
                    cip_ranked_neighbors(mol, old_idx, &perceived_stereo).ok_or_else(|| {
                        ConformerShiftError::InvalidGeometry(format!(
                            "cannot resolve CIP priority order for {:?} stereocenter atom {} ({})",
                            atom.stereo_tag, old_idx, atom.element
                        ))
                    })?;
                if ranked.len() != 4 {
                    return Err(ConformerShiftError::InvalidGeometry(format!(
                        "expected 4 CIP ligands for atom {} ({}), got {}",
                        old_idx,
                        atom.element,
                        ranked.len()
                    )));
                }
                let mut nbs = [0usize; 4];
                for k in 0..4 {
                    nbs[k] = map_ligand_to_3d(old_idx, h_pos, ranked[k]).ok_or_else(|| {
                        ConformerShiftError::InvalidGeometry(format!(
                            "failed to map CIP ligand {} for atom {}",
                            ranked[k], old_idx
                        ))
                    })?;
                }
                let is_r = atom.stereo_tag == AtomStereoTag::R;
                // For CIP-ordered [0,1,2,3], R => V < 0, S => V > 0.
                chirals.push(ChiralConstraint {
                    center: h_pos,
                    nbs,
                    target_sign: if is_r { -1.0 } else { 1.0 },
                    min_volume: 1.5,
                    is_pyramidal: is_pyr,
                    is_fused_3ring: fused_3ring[h_pos],
                });
            }
        }
    }

    // Build independent 3D stereo expectations directly from mol.perceive_cip_stereo().
    let mut stereo_atom_checks: Vec<(usize, [usize; 4], bool, bool)> = Vec::new();
    for (&orig_center, &rs_char) in &perceived_stereo.atom_rs {
        let is_r = match rs_char {
            'R' | 'r' => true,
            'S' | 's' => false,
            _ => continue,
        };
        if orig_center >= n_orig {
            continue;
        }
        let center_3d = orig_to_3d[orig_center];
        let is_pyr =
            is_pyramidal_lone_pair_center(mol, &mol_adj, orig_center) && adj[center_3d].len() == 3;
        if let Some(ranked) = cip_ranked_neighbors(mol, orig_center, &perceived_stereo) {
            if ranked.len() == 4 {
                let mut nbs = [0usize; 4];
                let mut ok = true;
                for k in 0..4 {
                    if let Some(t) = map_ligand_to_3d(orig_center, center_3d, ranked[k]) {
                        nbs[k] = t;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    stereo_atom_checks.push((center_3d, nbs, is_r, is_pyr));
                }
            }
        }
    }

    // Extract double-bond E/Z stereo constraints using real CIP ranking (incl. oximes & tetrasubstituted alkenes).
    let mut ez_bonds: Vec<DoubleBondStereo> = Vec::new();
    let mut ez_bond_set: HashSet<usize> = HashSet::new();
    for (bi, bond) in bonds.iter().enumerate() {
        if bond.aromatic || bond.order != 2 {
            continue;
        }
        let u = bond.a;
        let v = bond.b;
        let orig_bi = raw_bond_orig[bi];

        // 1. Directional '/' and '\' bonds from SMILES.
        let dir_u = directional_sign_from_bond_list(&bonds, &adj, u, v);
        let dir_v = directional_sign_from_bond_list(&bonds, &adj, v, u);
        if let (Some((u_ref, u_sign)), Some((v_ref, v_sign))) = (dir_u, dir_v) {
            ez_bonds.push(DoubleBondStereo {
                u,
                v,
                u_ref,
                v_ref,
                is_cis: u_sign == v_sign,
            });
            ez_bond_set.insert(bi);
            continue;
        }

        // 2. Explicit Cis / Trans tag or perceived E/Z using real CIP priorities.
        let ez_char = match bond.stereo {
            BondStereoTag::Cis => Some('Z'),
            BondStereoTag::Trans => Some('E'),
            _ => orig_bi.and_then(|obi| perceived_stereo.bond_ez.get(&obi).copied()),
        };
        if let Some(ez) = ez_char {
            if let Some(obi) = orig_bi {
                let (u_hi_orig, v_hi_orig) =
                    cip_top_double_bond_substituents(mol, obi, &perceived_stereo).ok_or_else(
                        || {
                            ConformerShiftError::InvalidGeometry(format!(
                                "cannot resolve CIP priorities for E/Z double bond {obi} ({:?})",
                                bond.stereo
                            ))
                        },
                    )?;
                let ob = &mol.bonds[obi];
                let u3 = orig_to_3d[ob.a];
                let v3 = orig_to_3d[ob.b];
                let ur = map_ligand_to_3d(ob.a, u3, u_hi_orig).ok_or_else(|| {
                    ConformerShiftError::InvalidGeometry(format!(
                        "failed to map CIP substituent {u_hi_orig} on double bond {obi}"
                    ))
                })?;
                let vr = map_ligand_to_3d(ob.b, v3, v_hi_orig).ok_or_else(|| {
                    ConformerShiftError::InvalidGeometry(format!(
                        "failed to map CIP substituent {v_hi_orig} on double bond {obi}"
                    ))
                })?;
                ez_bonds.push(DoubleBondStereo {
                    u: u3,
                    v: v3,
                    u_ref: ur,
                    v_ref: vr,
                    is_cis: ez == 'Z',
                });
                ez_bond_set.insert(bi);
                continue;
            }
        }

        // 3. Double bonds inside rings of size <= 7 must be cis.
        if let Some(rsz) = bond.smallest_ring {
            if rsz <= 7 {
                let u_ring = adj[u].iter().map(|&(nb, _)| nb).find(|&nb| {
                    nb != v
                        && sssr.iter().any(|r| {
                            r.len() == rsz && r.contains(&u) && r.contains(&v) && r.contains(&nb)
                        })
                });
                let v_ring = adj[v].iter().map(|&(nb, _)| nb).find(|&nb| {
                    nb != u
                        && sssr.iter().any(|r| {
                            r.len() == rsz && r.contains(&u) && r.contains(&v) && r.contains(&nb)
                        })
                });
                if let (Some(ur), Some(vr)) = (u_ring, v_ring) {
                    ez_bonds.push(DoubleBondStereo {
                        u,
                        v,
                        u_ref: ur,
                        v_ref: vr,
                        is_cis: true,
                    });
                    ez_bond_set.insert(bi);
                }
            }
        }
    }

    let mut stereo_bond_checks: Vec<(usize, usize, usize, usize, bool)> = Vec::new();
    for (&obi, &ez_char) in &perceived_stereo.bond_ez {
        let is_cis = match ez_char {
            'Z' | 'z' => true,
            'E' | 'e' => false,
            _ => continue,
        };
        if let Some((u_hi_orig, v_hi_orig)) =
            cip_top_double_bond_substituents(mol, obi, &perceived_stereo)
        {
            let ob = &mol.bonds[obi];
            let u3 = orig_to_3d[ob.a];
            let v3 = orig_to_3d[ob.b];
            if let (Some(ur), Some(vr)) = (
                map_ligand_to_3d(ob.a, u3, u_hi_orig),
                map_ligand_to_3d(ob.b, v3, v_hi_orig),
            ) {
                stereo_bond_checks.push((ur, u3, v3, vr, is_cis));
            }
        }
    }
    let stereo_expect = StereoExpectation3D {
        atom_checks: stereo_atom_checks,
        bond_checks: stereo_bond_checks,
    };

    // Build ImproperTerm planarity restraints (aromatic atoms, sp2 carbons/N, double bonds).
    let mut impropers = Vec::new();
    for c in 0..n_total {
        if adj[c].len() != 3 {
            continue;
        }
        let is_planar = matches!(hyb[c], Hybridization::Aromatic | Hybridization::Sp2);
        if !is_planar {
            continue;
        }
        let k_oop = if hyb[c] == Hybridization::Aromatic {
            240.0
        } else if is_amide_n[c] {
            65.0
        } else if z_nums[c] == 6 {
            110.0
        } else {
            50.0
        };
        impropers.push(ImproperTerm {
            center: c,
            a: adj[c][0].0,
            b: adj[c][1].0,
            c: adj[c][2].0,
            k_oop,
        });
    }

    // Build ETKDG-inspired TorsionTerms.
    let mut torsions = Vec::new();
    for (bi, bond) in bonds.iter().enumerate() {
        let j = bond.a;
        let k = bond.b;
        if adj[j].len() < 2 || adj[k].len() < 2 {
            continue;
        }
        if hyb[j] == Hybridization::Sp || hyb[k] == Hybridization::Sp {
            continue;
        }

        // Collect neighbors excluding j-k.
        let nbs_j: Vec<usize> = adj[j].iter().map(|&(x, _)| x).filter(|&x| x != k).collect();
        let nbs_k: Vec<usize> = adj[k].iter().map(|&(x, _)| x).filter(|&x| x != j).collect();
        let n_pairs = (nbs_j.len() * nbs_k.len()).max(1) as f64;

        // Check if this bond belongs to an aromatic ring.
        let in_arom_ring = aromatic_rings.iter().any(|r| {
            let len = r.atoms.len();
            (0..len).any(|w| {
                let a = r.atoms[w];
                let b = r.atoms[(w + 1) % len];
                (a == j && b == k) || (a == k && b == j)
            })
        });

        // Classify conjugated single bonds for 2-fold planar/orthogonal torsion terms.
        // Returns `Some((s, v_tot))` for `0.5 * v_tot * (1 + s * cos(2 * phi))`:
        //   `s = -1.0` -> planar minimum (0° / 180°);
        //   `s = +1.0` -> orthogonal minimum (90°).
        // Cited papers establish the preferred geometry; numerical `v_tot` heights are
        // empirically fitted to balance this UFF-inspired force field's non-bonded terms.
        let is_single_non_arom = !bond.aromatic && !in_arom_ring && bond.order == 1;
        let conjugated_torsion: Option<(f64, f64)> = if is_single_non_arom {
            let (arom_j, arom_k) = (is_arom_atom[j], is_arom_atom[k]);
            if arom_j && arom_k {
                // Biaryl Ar-Ar (geometry: Almenningen et al. 1985, biphenyl ~44° twist).
                Some((-1.0, 6.0))
            } else if arom_j != arom_k {
                let (ar, sub) = if arom_j { (j, k) } else { (k, j) };
                if is_nitro_n(sub) {
                    // Nitroaryl Ar-NO2 (geometry: Domenicano et al. 1990).
                    Some((-1.0, 10.5))
                } else if is_carbonyl_c(sub) {
                    // Aryl carbonyl Ar-C(=O)X (geometry: Grindley et al. 1974).
                    Some((-1.0, 10.5))
                } else if z_nums[sub] == 7 && is_amide_n[sub] {
                    // Anilide Ar-NH-C(=O)R (fitted: acetanilide planar, lidocaine twisted ~60°).
                    Some((-1.0, 13.0))
                } else if z_nums[sub] == 7
                    && adj[sub].len() == 3
                    && !is_strained_or_bridgehead_n(sub)
                {
                    // Aniline Ar-N(R)2 (geometry: Lister et al. 1974; fitted to balance N-Me/ortho-H).
                    Some((-1.0, 16.0))
                } else if is_alkene_c(sub) {
                    // Vinyl-aryl Ar-C=C (geometry: Hollas & Ridley 1981).
                    Some((-1.0, 7.5))
                } else if z_nums[sub] == 8 && adj[sub].len() >= 2 {
                    let has_heavy_other = adj[sub].iter().any(|&(x, _)| x != ar && z_nums[x] != 1);
                    let is_other_carbonyl =
                        adj[sub].iter().any(|&(x, _)| x != ar && is_carbonyl_c(x));
                    if is_other_carbonyl {
                        // Aryl ester / aryl carbamate Ar-O-C(=O)X (Schweizer & Dunitz 1982;
                        // Brameld et al. 2008): O lone pair is delocalized into C=O, so the
                        // Ar-O bond prefers a perpendicular (~60–90°) conformation.
                        Some((1.0, 1.8))
                    } else if has_heavy_other {
                        // Count ortho aromatic ring neighbors carrying a non-H substituent
                        // (degree >= 3 in heavy-atom graph, i.e., Me/OMe/Cl/Br/fused junction).
                        let ortho_sub_count = adj[ar]
                            .iter()
                            .filter(|&&(nb, bi_nb)| {
                                nb != sub
                                    && is_arom_atom[nb]
                                    && (raw_bonds[bi_nb].3 || bond_aromatic_override[bi_nb])
                                    && adj[nb].iter().filter(|&&(w, _)| z_nums[w] != 1).count() >= 3
                            })
                            .count();
                        if ortho_sub_count >= 2 {
                            // Di-ortho-substituted aryl ether (Brameld et al. 2008): middle OMe
                            // in trimethoprim / 1,2,3-trimethoxybenzene, 2,6-dichloroanisole, and
                            // 2,6-dimethylanisole prefer an orthogonal (~90°) orientation.
                            Some((1.0, 2.0))
                        } else {
                            // Unsubstituted / mono-ortho aryl ether (geometry: Seip & Seip 1973;
                            // Vincent & Hillier 1990; fitted to suppress spurious 90° UFF well).
                            Some((-1.0, 9.0))
                        }
                    } else {
                        // Phenol Ar-O-H (geometry: Larsen 1979).
                        Some((-1.0, 5.0))
                    }
                } else if z_nums[sub] == 16
                    && adj[sub].len() == 2
                    && !has_non_arom_multiple_bond(sub)
                {
                    // Aryl thioether Ar-S-R (geometry: Schweig & Thon 1976).
                    Some((-1.0, 4.8))
                } else {
                    None
                }
            } else if is_alkene_c(j) && is_alkene_c(k) {
                // Conjugated diene C=C-C=C (1,3-butadiene).
                Some((-1.0, 7.5))
            } else if (is_alkene_c(j) && is_carbonyl_c(k)) || (is_alkene_c(k) && is_carbonyl_c(j)) {
                // Enone / acrylamide C=C-C=O (chalcone, 4-methoxychalcone; fitted to stay planar).
                Some((-1.0, 11.5))
            } else if (is_alkene_c(j)
                && z_nums[k] == 7
                && adj[k].len() == 3
                && !is_strained_or_bridgehead_n(k))
                || (is_alkene_c(k)
                    && z_nums[j] == 7
                    && adj[j].len() == 3
                    && !is_strained_or_bridgehead_n(j))
            {
                // Enamine / enaminone C=C-N (fitted to keep N lone pair conjugated & planar,
                // excluding strained 3/4-membered-ring and bridgehead nitrogens).
                Some((-1.0, 14.0))
            } else if (is_alkene_c(j) && z_nums[k] == 8 && adj[k].len() >= 2)
                || (is_alkene_c(k) && z_nums[j] == 8 && adj[j].len() >= 2)
            {
                // Enol ether C=C-O-R (geometry: Owen & Sheppard 1964).
                Some((-1.0, 6.5))
            } else {
                None
            }
        } else {
            None
        };

        let is_enol_ether = is_single_non_arom
            && !bond.is_ester_co
            && ((is_alkene_c(j) && z_nums[k] == 8 && adj[k].len() >= 2 && !is_arom_atom[j])
                || (is_alkene_c(k) && z_nums[j] == 8 && adj[j].len() >= 2 && !is_arom_atom[k]));

        for &i in &nbs_j {
            for &l in &nbs_k {
                if i == l {
                    continue;
                }
                if bond.aromatic || in_arom_ring {
                    // Strong 2-fold barrier keeps aromatic rings flat (0° / 180°) even with
                    // sterically crowded substituents (e.g. caffeine N-Me next to C=O).
                    torsions.push(TorsionTerm {
                        i,
                        j,
                        k,
                        l,
                        n: 2.0,
                        s: -1.0,
                        v: 68.0 / n_pairs,
                    });
                } else if bond.order == 2 {
                    // Double bond: strong 2-fold barrier keeps substituents strictly coplanar.
                    torsions.push(TorsionTerm {
                        i,
                        j,
                        k,
                        l,
                        n: 2.0,
                        s: -1.0,
                        v: 85.0 / n_pairs,
                    });
                } else if bond.is_amide {
                    // Conjugated amide bond: planar (0° / 180°).
                    torsions.push(TorsionTerm {
                        i,
                        j,
                        k,
                        l,
                        n: 2.0,
                        s: -1.0,
                        v: 18.0 / n_pairs,
                    });
                } else if bond.is_ester_co {
                    // Ester C(=O)-O: prefer planar (Wiberg & Laidig 1987).
                    torsions.push(TorsionTerm {
                        i,
                        j,
                        k,
                        l,
                        n: 2.0,
                        s: -1.0,
                        v: 8.0 / n_pairs,
                    });
                } else if bond.is_thioester_cs {
                    // Thioester C(=O)-S-R: planar conjugation (Wiberg & Laidig 1987).
                    torsions.push(TorsionTerm {
                        i,
                        j,
                        k,
                        l,
                        n: 2.0,
                        s: -1.0,
                        v: 10.0 / n_pairs,
                    });
                } else if let Some((s, v_tot)) = conjugated_torsion {
                    torsions.push(TorsionTerm {
                        i,
                        j,
                        k,
                        l,
                        n: 2.0,
                        s,
                        v: v_tot / n_pairs,
                    });
                } else if matches!(hyb[j], Hybridization::Sp3)
                    && matches!(hyb[k], Hybridization::Sp3)
                {
                    // Classic 3-fold staggered torsion (e.g., ethane, butane, cyclohexane chair).
                    // Minimum at ±60° and 180°: 0.5 * V * (1 + cos(3 * phi)).
                    let v_tot = if bond.smallest_ring == Some(6) {
                        3.6
                    } else if bond.in_ring {
                        2.0
                    } else {
                        2.8
                    };
                    torsions.push(TorsionTerm {
                        i,
                        j,
                        k,
                        l,
                        n: 3.0,
                        s: 1.0,
                        v: v_tot / n_pairs,
                    });
                } else if matches!(hyb[j], Hybridization::Sp2 | Hybridization::Aromatic)
                    && matches!(hyb[k], Hybridization::Sp2 | Hybridization::Aromatic)
                {
                    // Generic conjugated sp2-sp2 single bond fallback.
                    torsions.push(TorsionTerm {
                        i,
                        j,
                        k,
                        l,
                        n: 2.0,
                        s: -1.0,
                        v: 2.2 / n_pairs,
                    });
                } else {
                    // sp3-sp2 single bond (e.g., toluene, ibuprofen): mild 3-fold preference.
                    torsions.push(TorsionTerm {
                        i,
                        j,
                        k,
                        l,
                        n: 3.0,
                        s: 1.0,
                        v: 0.9 / n_pairs,
                    });
                }
            }
        }

        // Secondary amide trans bias (cis ~ +2.3..+2.8 kcal/mol above trans, ~1% cis at 298 K).
        // In trans secondary amide R-C(=O)-NH-R', R-C-N-R' is 180° (s = +1.0).
        if bond.is_amide && !bond.in_ring {
            let (c_idx, n_idx) = if z_nums[j] == 6 { (j, k) } else { (k, j) };
            let c_o = adj[c_idx].iter().find(|&&(x, bi_x)| {
                x != n_idx
                    && !bonds[bi_x].aromatic
                    && bonds[bi_x].order == 2
                    && matches!(z_nums[x], 8 | 16)
            });
            let c_r = adj[c_idx].iter().find(|&&(x, bi_x)| {
                x != n_idx && c_o.is_none_or(|&(ox, _)| x != ox) && bonds[bi_x].order == 1
            });
            let n_h_count = adj[n_idx]
                .iter()
                .filter(|&&(x, _)| x != c_idx && z_nums[x] == 1)
                .count();
            let n_r = adj[n_idx]
                .iter()
                .find(|&&(x, _)| x != c_idx && z_nums[x] != 1);
            if n_h_count == 1 {
                if let (Some(&(r_c, _)), Some(&(r_n, _))) = (c_r, n_r) {
                    torsions.push(TorsionTerm {
                        i: r_c,
                        j: c_idx,
                        k: n_idx,
                        l: r_n,
                        n: 1.0,
                        s: 1.0,
                        v: 2.5,
                    });
                }
            }
        }

        // Acyclic ester Z (s-cis) stereoelectronic preference (E ~ +6..+8 kcal/mol above Z).
        // In Z ester, O=C-O-R is 0° (s = -1.0).
        if bond.is_ester_co && !bond.in_ring {
            let (c_idx, o_idx) = if z_nums[j] == 6 { (j, k) } else { (k, j) };
            let c_o = adj[c_idx].iter().find(|&&(x, bi_x)| {
                x != o_idx
                    && !bonds[bi_x].aromatic
                    && bonds[bi_x].order == 2
                    && matches!(z_nums[x], 8 | 16)
            });
            let o_r = adj[o_idx].iter().find(|&&(x, _)| x != c_idx);
            if let (Some(&(o_carb, _)), Some(&(r_alk, _))) = (c_o, o_r) {
                torsions.push(TorsionTerm {
                    i: o_carb,
                    j: c_idx,
                    k: o_idx,
                    l: r_alk,
                    n: 1.0,
                    s: -1.0,
                    v: 6.8,
                });
            }
        }

        // Acyclic thioester Z (s-cis) preference: O=C-S-R = 0° (s = -1.0; Wiberg & Laidig 1987).
        if bond.is_thioester_cs && !bond.in_ring {
            let (c_idx, s_idx) = if z_nums[j] == 6 { (j, k) } else { (k, j) };
            let c_o = adj[c_idx].iter().find(|&&(x, bi_x)| {
                x != s_idx
                    && !bonds[bi_x].aromatic
                    && bonds[bi_x].order == 2
                    && matches!(z_nums[x], 8 | 16)
            });
            let s_r = adj[s_idx].iter().find(|&&(x, _)| x != c_idx);
            if let (Some(&(o_carb, _)), Some(&(r_alk, _))) = (c_o, s_r) {
                torsions.push(TorsionTerm {
                    i: o_carb,
                    j: c_idx,
                    k: s_idx,
                    l: r_alk,
                    n: 1.0,
                    s: -1.0,
                    v: 4.0,
                });
            }
        }

        // Acyclic enol ether s-cis preference: C=C-O-R = 0° (s = -1.0; Owen & Sheppard 1964).
        // 4.6 compensates UFF cis-H..Me steric repulsion (~3.4 kcal/mol) to yield ΔE(s-cis) ≈ -1.2 kcal/mol.
        if is_enol_ether && !bond.in_ring {
            let (c_idx, o_idx) = if z_nums[j] == 6 { (j, k) } else { (k, j) };
            let c_dbl = adj[c_idx]
                .iter()
                .find(|&&(x, bi_x)| x != o_idx && !bonds[bi_x].aromatic && bonds[bi_x].order == 2);
            let o_r = adj[o_idx]
                .iter()
                .find(|&&(x, _)| x != c_idx && z_nums[x] != 1);
            if let (Some(&(c_beta, _)), Some(&(r_alk, _))) = (c_dbl, o_r) {
                torsions.push(TorsionTerm {
                    i: c_beta,
                    j: c_idx,
                    k: o_idx,
                    l: r_alk,
                    n: 1.0,
                    s: -1.0,
                    v: 4.6,
                });
            }
        }

        // Acyclic 2,2'-bi(aza-aryl) (e.g., 2,2'-bipyridine) trans preference:
        // N_arom-C_arom-C_arom-N_arom = 180° (s = +1.0; Göller & Grummt 2000).
        if is_single_non_arom
            && !bond.in_ring
            && is_arom_atom[j]
            && is_arom_atom[k]
            && z_nums[j] == 6
            && z_nums[k] == 6
        {
            let nj = adj[j]
                .iter()
                .find(|&&(x, _)| x != k && is_arom_atom[x] && z_nums[x] == 7);
            let nk = adj[k]
                .iter()
                .find(|&&(x, _)| x != j && is_arom_atom[x] && z_nums[x] == 7);
            if let (Some(&(n1, _)), Some(&(n2, _))) = (nj, nk) {
                torsions.push(TorsionTerm {
                    i: n1,
                    j,
                    k,
                    l: n2,
                    n: 1.0,
                    s: 1.0,
                    v: 3.5,
                });
            }
        }

        // Enforce explicit cis/trans sign for E/Z double bonds (1-fold barrier).
        if ez_bond_set.contains(&bi) {
            for ez in &ez_bonds {
                if (ez.u == j && ez.v == k) || (ez.u == k && ez.v == j) {
                    let (i, l) = if ez.u == j {
                        (ez.u_ref, ez.v_ref)
                    } else {
                        (ez.v_ref, ez.u_ref)
                    };
                    // If cis (0°): minimize 0.5 * V * (1 - cos(phi))  => s = -1
                    // If trans (180°): minimize 0.5 * V * (1 + cos(phi)) => s = +1
                    torsions.push(TorsionTerm {
                        i,
                        j,
                        k,
                        l,
                        n: 1.0,
                        s: if ez.is_cis { -1.0 } else { 1.0 },
                        v: 42.0,
                    });
                }
            }
        }
    }

    // Build non-bonded pair list (>= 1-4).
    let mut nb_pairs = Vec::new();
    for i in 0..n_total {
        let (r_i, e_i) = uff_vdw_params(z_nums[i]);
        for j in (i + 1)..n_total {
            let td = topo_dist[i * n_total + j];
            if td < 3 {
                continue;
            }
            let (r_j, e_j) = uff_vdw_params(z_nums[j]);
            // Standard UFF radii (mildly scaled for H to avoid artificial crowding in planar heterocycles)
            // and 1-4 scaling (0.55) reproduce gauche butane & axial methylcyclohexane energies.
            let r_scale = if z_nums[i] == 1 || z_nums[j] == 1 {
                0.98
            } else {
                1.00
            };
            let r_min = 0.5 * (r_i + r_j) * r_scale;
            let eps = (e_i * e_j).sqrt();
            let scale = if td == 3 { 0.55 } else { 1.0 };
            nb_pairs.push(NonBondedPair {
                i,
                j,
                r_min,
                eps,
                scale,
            });
        }
    }

    // Identify anisotropic group specs (carbonyl C=O, alkyne C#C, non-aromatic alkene C=C).
    let mut aniso_specs = Vec::new();
    for bond in &bonds {
        if bond.aromatic {
            continue;
        }
        let (a, b) = (bond.a, bond.b);
        if bond.order == 2 {
            // Carbonyl C=O.
            if (z_nums[a] == 6 && z_nums[b] == 8 && adj[b].len() == 1)
                || (z_nums[b] == 6 && z_nums[a] == 8 && adj[a].len() == 1)
            {
                let (c_idx, o_idx) = if z_nums[a] == 6 { (a, b) } else { (b, a) };
                if let Some(&(sub, _)) = adj[c_idx].iter().find(|&&(nb, _)| nb != o_idx) {
                    aniso_specs.push(AnisoGroupSpec {
                        kind: AnisotropicGroupKind::Carbonyl,
                        a: c_idx,
                        b: o_idx,
                        c: Some(sub),
                    });
                }
            } else if z_nums[a] == 6 && z_nums[b] == 6 {
                // Non-aromatic alkene C=C.
                if let Some(&(sub, _)) = adj[a].iter().find(|&&(nb, _)| nb != b) {
                    aniso_specs.push(AnisoGroupSpec {
                        kind: AnisotropicGroupKind::Alkene,
                        a,
                        b,
                        c: Some(sub),
                    });
                }
            }
        } else if bond.order == 3 && z_nums[a] == 6 && z_nums[b] == 6 {
            aniso_specs.push(AnisoGroupSpec {
                kind: AnisotropicGroupKind::Alkyne,
                a,
                b,
                c: None,
            });
        }
    }

    // Build distance bounds matrix [L_ij, U_ij] + Floyd-Warshall triangle smoothing.
    let (lower_bounds, upper_bounds, bounds_relaxed) = build_and_smooth_bounds(
        n_total,
        &z_nums,
        &bonds,
        &angles,
        &adj,
        &topo_dist,
        &ez_bonds,
        &aromatic_rings,
    );

    let lower_bounds_sq: Vec<f64> = lower_bounds.iter().map(|&v| v * v).collect();
    let upper_bounds_sq: Vec<f64> = upper_bounds.iter().map(|&v| v * v).collect();

    let heavy_stereo_kind: Vec<u8> = heavy_orig
        .iter()
        .map(|&old_idx| match mol.atoms[old_idx].stereo_tag {
            AtomStereoTag::None => 0,
            AtomStereoTag::TetrahedralCw | AtomStereoTag::R => 1,
            AtomStereoTag::TetrahedralCcw | AtomStereoTag::S => 2,
        })
        .collect();

    let tet_sp3_centers: Vec<(usize, [usize; 4])> = (0..n_total)
        .filter(|&i| hyb[i] == Hybridization::Sp3 && adj[i].len() == 4)
        .map(|i| (i, [adj[i][0].0, adj[i][1].0, adj[i][2].0, adj[i][3].0]))
        .collect();

    Ok(ExpandedMol {
        n_total,
        elements,
        formal_charges,
        isotopes,
        bonds,
        angles,
        torsions,
        impropers,
        chirals,
        tet_sp3_centers,
        in_3ring,
        fused_3ring,
        ez_bonds,
        stereo_expect,
        nb_pairs,
        aromatic_rings,
        aniso_specs,
        heavy_to_3d: (0..n_heavy).collect(),
        heavy_attached_h,
        heavy_stereo_kind,
        topo_dist,
        lower_bounds,
        upper_bounds,
        lower_bounds_sq,
        upper_bounds_sq,
        bounds_relaxed,
    })
}

fn directional_sign_from_bond_list(
    bonds: &[MolBond],
    adj: &[Vec<(usize, usize)>],
    center: usize,
    other_end: usize,
) -> Option<(usize, i8)> {
    for &(nb, bi) in &adj[center] {
        if nb == other_end {
            continue;
        }
        let b = &bonds[bi];
        let raw = match b.stereo {
            BondStereoTag::Slash => 1i8,
            BondStereoTag::Backslash => -1i8,
            _ => continue,
        };
        let sign = if b.a == center { raw } else { -raw };
        return Some((nb, sign));
    }
    None
}

// ============================================================================
// 6. Equilibrium Geometry & UFF-Inspired Parameters
// ============================================================================

fn covalent_radius(z: u8) -> f64 {
    match z {
        1 => 0.31,
        5 => 0.84,
        6 => 0.76,
        7 => 0.71,
        8 => 0.66,
        9 => 0.57,
        14 => 1.11,
        15 => 1.07,
        16 => 1.05,
        17 => 1.02,
        35 => 1.20,
        53 => 1.39,
        _ => 0.90,
    }
}

/// UFF van der Waals equilibrium distance `x_i` (`Å`, minimum of LJ 12-6) and well depth `D_i` (`kcal/mol`).
fn uff_vdw_params(z: u8) -> (f64, f64) {
    match z {
        1 => (2.886, 0.044),
        5 => (4.083, 0.180),
        6 => (3.851, 0.105),
        7 => (3.660, 0.069),
        8 => (3.500, 0.060),
        9 => (3.364, 0.050),
        14 => (4.295, 0.402),
        15 => (4.147, 0.305),
        16 => (4.035, 0.274),
        17 => (3.947, 0.227),
        35 => (4.189, 0.251),
        53 => (4.500, 0.339),
        _ => (3.800, 0.100),
    }
}

#[allow(clippy::too_many_arguments)]
fn ideal_bond_length(
    za: u8,
    zb: u8,
    ha: Hybridization,
    hb: Hybridization,
    order: u8,
    aromatic: bool,
    is_amide: bool,
    is_ester_co: bool,
    smallest_ring: Option<usize>,
) -> f64 {
    let (z1, z2, h1, h2) = if za <= zb {
        (za, zb, ha, hb)
    } else {
        (zb, za, hb, ha)
    };

    // Hydrogen bonds.
    if z1 == 1 {
        return match z2 {
            1 => 0.740,
            5 => 1.190,
            6 => match h2 {
                Hybridization::Sp => 1.060,
                Hybridization::Sp2 | Hybridization::Aromatic => 1.084,
                _ => 1.090,
            },
            7 => match h2 {
                Hybridization::Sp2 | Hybridization::Aromatic => 1.010,
                _ => 1.015,
            },
            8 => 0.960,
            9 => 0.920,
            14 => 1.480,
            15 => 1.420,
            16 => 1.336,
            17 => 1.275,
            35 => 1.415,
            53 => 1.610,
            _ => 1.050,
        };
    }

    if aromatic {
        return match (z1, z2) {
            (6, 6) => match smallest_ring {
                Some(5) => 1.405,
                _ => 1.395,
            },
            (6, 7) => 1.345,
            (6, 8) => 1.365,
            (6, 16) => 1.720,
            (7, 7) => 1.335,
            (7, 8) => 1.350,
            (7, 16) => 1.650,
            _ => (covalent_radius(z1) + covalent_radius(z2)) * 0.92,
        };
    }

    if order >= 3 {
        return match (z1, z2) {
            (6, 6) => 1.205,
            (6, 7) => 1.158,
            (7, 7) => 1.100,
            (6, 8) => 1.130,
            _ => (covalent_radius(z1) + covalent_radius(z2)) * 0.80,
        };
    }

    if order == 2 {
        return match (z1, z2) {
            (6, 6) => 1.340,
            (6, 7) => 1.280,
            (6, 8) => 1.225,
            (6, 16) => 1.610,
            (7, 7) => 1.250,
            (7, 8) => 1.220,
            (8, 15) => 1.480,
            (8, 16) => 1.445,
            _ => (covalent_radius(z1) + covalent_radius(z2)) * 0.88,
        };
    }

    // Single bonds.
    if is_amide && (z1, z2) == (6, 7) {
        return 1.350;
    }
    if is_ester_co && (z1, z2) == (6, 8) {
        return 1.355;
    }

    match (z1, z2) {
        (5, 6) => 1.560,
        (5, 7) => 1.430,
        (5, 8) => 1.370,
        (5, 9) => 1.310,
        (6, 6) => {
            let sp2_1 = matches!(h1, Hybridization::Sp2 | Hybridization::Aromatic);
            let sp2_2 = matches!(h2, Hybridization::Sp2 | Hybridization::Aromatic);
            if h1 == Hybridization::Sp || h2 == Hybridization::Sp {
                1.460
            } else if sp2_1 && sp2_2 {
                1.470
            } else if sp2_1 || sp2_2 {
                1.505
            } else {
                1.530
            }
        }
        (6, 7) => {
            if h1 == Hybridization::Aromatic || h2 == Hybridization::Aromatic {
                1.390
            } else if matches!(h1, Hybridization::Sp2) || matches!(h2, Hybridization::Sp2) {
                1.415
            } else {
                1.470
            }
        }
        (6, 8) => {
            if matches!(h1, Hybridization::Aromatic | Hybridization::Sp2) {
                1.365
            } else {
                1.425
            }
        }
        (6, 9) => {
            if matches!(h1, Hybridization::Aromatic | Hybridization::Sp2) {
                1.345
            } else {
                1.355
            }
        }
        (6, 14) => 1.870,
        (6, 15) => 1.840,
        (6, 16) => {
            if matches!(h1, Hybridization::Aromatic | Hybridization::Sp2) {
                1.765
            } else {
                1.815
            }
        }
        (6, 17) => {
            if matches!(h1, Hybridization::Aromatic | Hybridization::Sp2) {
                1.735
            } else {
                1.770
            }
        }
        (6, 35) => {
            if matches!(h1, Hybridization::Aromatic | Hybridization::Sp2) {
                1.895
            } else {
                1.940
            }
        }
        (6, 53) => {
            if matches!(h1, Hybridization::Aromatic | Hybridization::Sp2) {
                2.095
            } else {
                2.140
            }
        }
        (7, 7) => 1.450,
        (7, 8) => 1.400,
        (8, 8) => 1.460,
        (8, 14) => 1.640,
        (8, 15) => 1.610,
        (8, 16) => 1.590,
        (14, 14) => 2.340,
        (15, 15) => 2.220,
        (16, 16) => 2.040,
        _ => covalent_radius(z1) + covalent_radius(z2),
    }
}

#[allow(clippy::too_many_arguments)]
fn ideal_bond_angle(
    j: usize,
    i: usize,
    k: usize,
    zj: u8,
    hj: Hybridization,
    b_ij: &MolBond,
    b_jk: &MolBond,
    atom_arom_rings: &[Vec<(usize, usize)>],
    atom_sssr_rings: &[Vec<(usize, usize)>],
    aromatic_rings: &[AromaticRingInfo],
    sssr: &[Vec<usize>],
) -> (f64, f64, bool) {
    // Linear sp center.
    if hj == Hybridization::Sp {
        return (PI, 140.0, true);
    }

    // Check if i-j-k all lie in a shared aromatic ring.
    if hj == Hybridization::Aromatic {
        let mut shared_arom_len = None;
        for &(ri, rlen) in &atom_arom_rings[j] {
            let r = &aromatic_rings[ri].atoms;
            if r.contains(&i) && r.contains(&k) && shared_arom_len.is_none_or(|p| rlen < p) {
                shared_arom_len = Some(rlen);
            }
        }
        if let Some(rlen) = shared_arom_len {
            let deg = if rlen == 5 {
                108.0
            } else if rlen == 6 {
                120.0
            } else {
                180.0 * (rlen as f64 - 2.0) / (rlen as f64)
            };
            return (deg.to_radians(), 180.0, false);
        }
        // Exocyclic substituent angle on an aromatic ring atom:
        // If j is only in a 5-ring, exo angle ~126°; if in a 6-ring or fusion, ~120°.
        let has_5 = atom_arom_rings[j].iter().any(|&(_, l)| l == 5);
        let has_6 = atom_arom_rings[j].iter().any(|&(_, l)| l == 6);
        let deg: f64 = if has_5 && !has_6 {
            126.0
        } else if has_5 && has_6 {
            // Fused 5-6 junction (indole, caffeine/purine): 108° + 120° + 132° = 360° planar!
            132.0
        } else {
            120.0
        };
        return (deg.to_radians(), 120.0, false);
    }

    // Check if i-j-k share a non-aromatic small ring (3, 4, 5).
    let mut shared_ring_len = None;
    for &(ri, rlen) in &atom_sssr_rings[j] {
        if rlen <= 5 {
            let r = &sssr[ri];
            if r.contains(&i) && r.contains(&k) && shared_ring_len.is_none_or(|p| rlen < p) {
                shared_ring_len = Some(rlen);
            }
        }
    }
    if let Some(rlen) = shared_ring_len {
        let deg: f64 = match rlen {
            3 => 60.0,
            4 => 88.0,
            5 => {
                if hj == Hybridization::Sp2 {
                    108.0
                } else {
                    105.0
                }
            }
            _ => 109.4712,
        };
        return (deg.to_radians(), 120.0, false);
    }

    if hj == Hybridization::Sp2 {
        let k_b = if b_ij.order == 2 || b_jk.order == 2 {
            120.0
        } else {
            100.0
        };
        return ((120.0_f64).to_radians(), k_b, false);
    }

    // Sp3 defaults by element.
    let deg: f64 = match zj {
        8 => 108.0,
        15 => 102.0,
        16 => 101.0,
        _ => 109.4712,
    };
    let k_b = match zj {
        6 | 14 => 95.0,
        7 | 8 => 85.0,
        _ => 75.0,
    };
    (deg.to_radians(), k_b, false)
}

#[allow(clippy::too_many_arguments)]
fn build_and_smooth_bounds(
    n: usize,
    z_nums: &[u8],
    bonds: &[MolBond],
    angles: &[AngleTerm],
    adj: &[Vec<(usize, usize)>],
    topo_dist: &[u8],
    ez_bonds: &[DoubleBondStereo],
    aromatic_rings: &[AromaticRingInfo],
) -> (Vec<f64>, Vec<f64>, bool) {
    let mut lower = vec![0.0_f64; n * n];
    let mut upper = vec![200.0_f64; n * n];

    for i in 0..n {
        lower[i * n + i] = 0.0;
        upper[i * n + i] = 0.0;
        let (r_i, _) = uff_vdw_params(z_nums[i]);
        for j in (i + 1)..n {
            let td = topo_dist[i * n + j];
            if td >= 3 {
                let (r_j, _) = uff_vdw_params(z_nums[j]);
                let sum_cov = covalent_radius(z_nums[i]) + covalent_radius(z_nums[j]);
                // Tight enough to prevent steric clashes, soft enough for H-bonds/crowded cages.
                let vdw_floor = (0.58 * 0.5 * (r_i + r_j)).max(sum_cov * 1.18).max(1.60);
                lower[i * n + j] = vdw_floor;
                lower[j * n + i] = vdw_floor;
            }
            if td >= 5 {
                upper[i * n + j] = 120.0;
                upper[j * n + i] = 120.0;
            }
        }
    }

    // 1-2 bonded bounds.
    let mut bond_len_map = HashMap::with_capacity(bonds.len());
    for b in bonds {
        let lo = (b.r0 - 0.02).max(0.5);
        let hi = b.r0 + 0.02;
        set_bounds(&mut lower, &mut upper, n, b.a, b.b, lo, hi);
        bond_len_map.insert((b.a.min(b.b), b.a.max(b.b)), b.r0);
    }

    // 1-3 angle bounds.
    for ang in angles {
        let Some(&r1) = bond_len_map.get(&(ang.i.min(ang.j), ang.i.max(ang.j))) else {
            continue;
        };
        let Some(&r2) = bond_len_map.get(&(ang.j.min(ang.k), ang.j.max(ang.k))) else {
            continue;
        };
        let d = (r1 * r1 + r2 * r2 - 2.0 * r1 * r2 * ang.theta0.cos())
            .max(0.01)
            .sqrt();
        let slack = if ang.is_linear { 0.04 } else { 0.08 };
        let lo = (d - slack).max(0.8);
        let hi = (d + slack).min(r1 + r2);
        // If two angles share (i, k) (e.g., 3- or 4-membered ring), tighten smoothly.
        let cur_lo = lower[ang.i * n + ang.k];
        let cur_hi = upper[ang.i * n + ang.k];
        if cur_hi > 100.0 {
            set_bounds(&mut lower, &mut upper, n, ang.i, ang.k, lo, hi);
        } else {
            set_bounds(
                &mut lower,
                &mut upper,
                n,
                ang.i,
                ang.k,
                cur_lo.max(lo),
                cur_hi.min(hi),
            );
        }
    }

    // Snapshot 1-3 angle cosines so dist14 doesn't borrow lower/upper while mutating them.
    let mut ang_cos_map = HashMap::with_capacity(angles.len());
    for ang in angles {
        let c = ang.theta0.cos().clamp(-0.999, 0.999);
        ang_cos_map.insert((ang.j, ang.i.min(ang.k), ang.i.max(ang.k)), c);
    }

    // 1-4 torsion bounds (cis / trans / flexible).
    let get_r = |u: usize, v: usize| -> f64 {
        bond_len_map
            .get(&(u.min(v), u.max(v)))
            .copied()
            .unwrap_or(1.45)
    };
    let get_ang_cos = |a: usize, b: usize, c: usize| -> f64 {
        ang_cos_map
            .get(&(b, a.min(c), a.max(c)))
            .copied()
            .unwrap_or(-0.5)
    };

    let dist14 = |i: usize, j: usize, k: usize, l: usize, phi: f64| -> f64 {
        let r1 = get_r(i, j);
        let r2 = get_r(j, k);
        let r3 = get_r(k, l);
        let c1 = get_ang_cos(i, j, k);
        let s1 = (1.0 - c1 * c1).max(0.0).sqrt();
        let c2 = get_ang_cos(j, k, l);
        let s2 = (1.0 - c2 * c2).max(0.0).sqrt();
        // Place j at (0,0,0), k at (r2,0,0), i at (-r1*c1, r1*s1, 0), l at (r2+r3*c2, -r3*s2*cos(phi), ...)?
        // Wait: internal angle alpha = angle(i,j,k) => cos(alpha) = c1.
        // Vector j->i = (r1*c1, r1*s1, 0). Vector k->l = (-r3*c2, r3*s2*cos(phi), r3*s2*sin(phi)).
        let xi = r1 * c1;
        let yi = r1 * s1;
        let xl = r2 - r3 * c2;
        let yl = r3 * s2 * phi.cos();
        let zl = r3 * s2 * phi.sin();
        ((xl - xi) * (xl - xi) + (yl - yi) * (yl - yi) + zl * zl).sqrt()
    };

    // Apply flexible 1-4 bounds for all 1-4 pairs.
    for b in bonds {
        let j = b.a;
        let k = b.b;
        for &(i, _) in &adj[j] {
            if i == k {
                continue;
            }
            for &(l, _) in &adj[k] {
                if l == j || l == i || topo_dist[i * n + l] != 3 {
                    continue;
                }
                let d_cis = dist14(i, j, k, l, 0.0);
                let d_trans = dist14(i, j, k, l, PI);
                let (lo_cand, hi_cand) = if b.aromatic || b.order == 2 || b.is_amide {
                    (d_cis - 0.12, d_trans + 0.12)
                } else {
                    (d_cis - 0.15, d_trans + 0.15)
                };
                let cur_lo = lower[i * n + l];
                let cur_hi = upper[i * n + l];
                set_bounds(
                    &mut lower,
                    &mut upper,
                    n,
                    i,
                    l,
                    cur_lo.max(lo_cand.max(1.4)),
                    cur_hi.min(hi_cand),
                );
            }
        }
    }

    // Tighten aromatic rings to exact planar cis distances AND keep 5-6 fused rings flat.
    for r in aromatic_rings {
        let len = r.atoms.len();
        for p in 0..len {
            let i = r.atoms[p];
            let j = r.atoms[(p + 1) % len];
            let k = r.atoms[(p + 2) % len];
            let l = r.atoms[(p + 3) % len];
            if i != l && topo_dist[i * n + l] == 3 {
                let d_cis = dist14(i, j, k, l, 0.0);
                set_bounds(&mut lower, &mut upper, n, i, l, d_cis - 0.04, d_cis + 0.04);
            }
        }
    }

    // Tighten explicit E/Z double-bond cis/trans legs.
    for ez in ez_bonds {
        let d_ref = dist14(
            ez.u_ref,
            ez.u,
            ez.v,
            ez.v_ref,
            if ez.is_cis { 0.0 } else { PI },
        );
        set_bounds(
            &mut lower,
            &mut upper,
            n,
            ez.u_ref,
            ez.v_ref,
            (d_ref - 0.12).max(1.5),
            d_ref + 0.12,
        );
        // Opposite substituent pairs are flipped!
        let u_other = adj[ez.u]
            .iter()
            .map(|&(x, _)| x)
            .find(|&x| x != ez.v && x != ez.u_ref);
        let v_other = adj[ez.v]
            .iter()
            .map(|&(x, _)| x)
            .find(|&x| x != ez.u && x != ez.v_ref);
        if let Some(uo) = u_other {
            let d = dist14(uo, ez.u, ez.v, ez.v_ref, if ez.is_cis { PI } else { 0.0 });
            set_bounds(
                &mut lower,
                &mut upper,
                n,
                uo,
                ez.v_ref,
                (d - 0.12).max(1.5),
                d + 0.12,
            );
        }
        if let Some(vo) = v_other {
            let d = dist14(ez.u_ref, ez.u, ez.v, vo, if ez.is_cis { PI } else { 0.0 });
            set_bounds(
                &mut lower,
                &mut upper,
                n,
                ez.u_ref,
                vo,
                (d - 0.12).max(1.5),
                d + 0.12,
            );
        }
        if let (Some(uo), Some(vo)) = (u_other, v_other) {
            let d = dist14(uo, ez.u, ez.v, vo, if ez.is_cis { 0.0 } else { PI });
            set_bounds(
                &mut lower,
                &mut upper,
                n,
                uo,
                vo,
                (d - 0.12).max(1.5),
                d + 0.12,
            );
        }
    }

    // Floyd-Warshall triangle smoothing (Crippen & Havel 1988).
    let mut relaxed = false;
    for k in 0..n {
        for i in 0..n {
            let u_ik = upper[i * n + k];
            let l_ik = lower[i * n + k];
            for j in (i + 1)..n {
                let u_kj = upper[k * n + j];
                let l_kj = lower[k * n + j];
                let idx_ij = i * n + j;
                let idx_ji = j * n + i;
                let cand_u = u_ik + u_kj;
                if cand_u < upper[idx_ij] {
                    upper[idx_ij] = cand_u;
                    upper[idx_ji] = cand_u;
                }
                let cand_l = (l_ik - u_kj).max(l_kj - u_ik);
                if cand_l > lower[idx_ij] {
                    lower[idx_ij] = cand_l;
                    lower[idx_ji] = cand_l;
                }
            }
        }
    }

    // Graceful relaxation if strained fused/bridged cage caused minor bound inversion.
    for i in 0..n {
        for j in (i + 1)..n {
            let idx_ij = i * n + j;
            let idx_ji = j * n + i;
            if lower[idx_ij] > upper[idx_ij] {
                relaxed = true;
                let mid = 0.5 * (lower[idx_ij] + upper[idx_ij]).max(0.9);
                lower[idx_ij] = (mid - 0.06).max(0.8);
                upper[idx_ij] = mid + 0.06;
                lower[idx_ji] = lower[idx_ij];
                upper[idx_ji] = upper[idx_ij];
            }
        }
    }

    (lower, upper, relaxed)
}

#[inline]
fn set_bounds(
    lower: &mut [f64],
    upper: &mut [f64],
    n: usize,
    i: usize,
    j: usize,
    lo: f64,
    hi: f64,
) {
    let (lo_c, hi_c) = if lo <= hi {
        (lo, hi)
    } else {
        let m = 0.5 * (lo + hi);
        ((m - 0.02).max(0.5), m + 0.02)
    };
    lower[i * n + j] = lo_c;
    lower[j * n + i] = lo_c;
    upper[i * n + j] = hi_c;
    upper[j * n + i] = hi_c;
}

// ============================================================================
// 7. Distance Sampling & 4D Metric-Matrix Embedding (Crippen & Havel 1988)
// ============================================================================

fn sample_and_embed_4d(em: &ExpandedMol, rng: &mut SplitMix64, attempt: usize) -> Vec<f64> {
    let n = em.n_total;
    let mut lo = em.lower_bounds.clone();
    let mut hi = em.upper_bounds.clone();
    let mut d2 = vec![0.0_f64; n * n];

    // Diversify sampling bias across attempts so flexible chains explore both extended and folded states.
    let power = match attempt % 4 {
        0 => 1.0,  // uniform
        1 => 0.45, // extended bias
        2 => 1.85, // folded / compact bias
        _ => 0.75, // mildly extended
    };

    // Metrized distance sampling on first few pivots for cleaner Euclidean metric matrices.
    let metrize_limit = n.min(20);
    for i in 0..n {
        for j in (i + 1)..n {
            let l = lo[i * n + j];
            let u = hi[i * n + j].max(l);
            let t = rng.next_f64().powf(power);
            let d = l + t * (u - l);
            d2[i * n + j] = d * d;
            d2[j * n + i] = d * d;
            if i < metrize_limit {
                lo[i * n + j] = d;
                lo[j * n + i] = d;
                hi[i * n + j] = d;
                hi[j * n + i] = d;
                // Partial triangle update from fixed edge (i, j).
                for k in (j + 1)..n {
                    let u_ik = hi[i * n + k];
                    let l_ik = lo[i * n + k];
                    let u_jk = hi[j * n + k];
                    let l_jk = lo[j * n + k];
                    let new_u = (d + u_jk).min(u_ik);
                    let new_l = (d - u_jk).max(l_jk - d).max(l_ik);
                    if new_l <= new_u {
                        hi[i * n + k] = new_u;
                        hi[k * n + i] = new_u;
                        lo[i * n + k] = new_l;
                        lo[k * n + i] = new_l;
                    }
                }
            }
        }
    }

    // Center the distance matrix into the Gram matrix G = -0.5 * J * D^2 * J.
    let inv_n = 1.0 / (n as f64);
    let mut row_mean = vec![0.0_f64; n];
    let mut total_mean = 0.0_f64;
    for i in 0..n {
        let mut s = 0.0;
        for j in 0..n {
            s += d2[i * n + j];
        }
        row_mean[i] = s * inv_n;
        total_mean += row_mean[i];
    }
    total_mean *= inv_n;

    let mut gram = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in i..n {
            let g = -0.5 * (d2[i * n + j] - row_mean[i] - row_mean[j] + total_mean);
            gram[i * n + j] = g;
            gram[j * n + i] = g;
        }
    }

    // Extract top 4 eigenpairs via deterministic power iteration with Hotelling deflation.
    let dims = 4usize.min(n);
    let mut coords4 = vec![0.0_f64; 4 * n];
    let mut v = vec![0.0_f64; n];
    let mut w = vec![0.0_f64; n];

    for d in 0..dims {
        let mut norm_sq = 0.0;
        for val in &mut v {
            let r = rng.next_signed();
            *val = r;
            norm_sq += r * r;
        }
        let inv = 1.0 / norm_sq.max(1e-18).sqrt();
        for val in &mut v {
            *val *= inv;
        }

        let mut lambda = 0.0;
        let mut prev_lambda = f64::NEG_INFINITY;
        for iter in 0..32 {
            // w = gram * v
            for (i, wi) in w.iter_mut().enumerate().take(n) {
                let row = i * n;
                let mut acc = 0.0;
                for (j, &vj) in v.iter().enumerate().take(n) {
                    acc += gram[row + j] * vj;
                }
                *wi = acc;
            }
            let mut n2 = 0.0;
            let mut ray = 0.0;
            for i in 0..n {
                n2 += w[i] * w[i];
                ray += v[i] * w[i];
            }
            lambda = ray;
            if n2 < 1e-24 {
                break;
            }
            let inv_norm = 1.0 / n2.sqrt();
            for i in 0..n {
                v[i] = w[i] * inv_norm;
            }
            if iter >= 6 && (lambda - prev_lambda).abs() < 1e-4 * lambda.abs().max(1.0) {
                break;
            }
            prev_lambda = lambda;
        }

        if lambda > 1e-8 {
            let scale = lambda.sqrt();
            for i in 0..n {
                coords4[4 * i + d] = scale * v[i];
            }
            // Deflate gram -= lambda * v * v^T.
            for i in 0..n {
                let lv = lambda * v[i];
                let row = i * n;
                for j in i..n {
                    let g = gram[row + j] - lv * v[j];
                    gram[row + j] = g;
                    gram[j * n + i] = g;
                }
            }
        } else {
            // Small deterministic jitter keeps rank non-degenerate for tiny/planar molecules.
            for i in 0..n {
                coords4[4 * i + d] = 0.05 * rng.next_signed();
            }
        }
    }

    coords4
}

// ============================================================================
// 8. Stage 1: 4D -> 3D Bounds + Chirality + Planarity Optimization (L-BFGS)
// ============================================================================

#[inline]
fn chiral_signed_volume_4d(c: &[f64], nbs: [usize; 4]) -> f64 {
    let [p0, p1, p2, p3] = nbs;
    let a = [
        c[4 * p2] - c[4 * p1],
        c[4 * p2 + 1] - c[4 * p1 + 1],
        c[4 * p2 + 2] - c[4 * p1 + 2],
    ];
    let b = [
        c[4 * p3] - c[4 * p1],
        c[4 * p3 + 1] - c[4 * p1 + 1],
        c[4 * p3 + 2] - c[4 * p1 + 2],
    ];
    let d = [
        c[4 * p0] - c[4 * p1],
        c[4 * p0 + 1] - c[4 * p1 + 1],
        c[4 * p0 + 2] - c[4 * p1 + 2],
    ];
    v3_dot(v3_cross(a, b), d)
}

fn eval_stage1(em: &ExpandedMol, c: &[f64], grad: &mut [f64], w4_weight: f64) -> f64 {
    let n = em.n_total;
    grad.fill(0.0);
    let mut energy = 0.0_f64;

    // 1. Distance bounds violations (4D).
    for i in 0..n {
        let xi = c[4 * i];
        let yi = c[4 * i + 1];
        let zi = c[4 * i + 2];
        let wi = c[4 * i + 3];
        for j in (i + 1)..n {
            let slot = i * n + j;
            let lo2 = em.lower_bounds_sq[slot];
            let hi2 = em.upper_bounds_sq[slot];
            let dx = xi - c[4 * j];
            let dy = yi - c[4 * j + 1];
            let dz = zi - c[4 * j + 2];
            let dw = wi - c[4 * j + 3];
            let r2 = dx * dx + dy * dy + dz * dz + dw * dw;
            if r2 > hi2 {
                let k = match em.topo_dist[slot] {
                    1 => 4.0,
                    2 => 2.5,
                    3 => 1.5,
                    _ => 0.8,
                };
                let diff = r2 - hi2;
                let denom = hi2.max(1.0);
                energy += k * diff * diff / denom;
                let g = 4.0 * k * diff / denom;
                grad[4 * i] += g * dx;
                grad[4 * i + 1] += g * dy;
                grad[4 * i + 2] += g * dz;
                grad[4 * i + 3] += g * dw;
                grad[4 * j] -= g * dx;
                grad[4 * j + 1] -= g * dy;
                grad[4 * j + 2] -= g * dz;
                grad[4 * j + 3] -= g * dw;
            } else if r2 < lo2 {
                let k = match em.topo_dist[slot] {
                    1 => 4.0,
                    2 => 2.5,
                    3 => 1.5,
                    _ => 0.8,
                };
                let diff = lo2 - r2;
                let denom = lo2.max(1.0);
                energy += k * diff * diff / denom;
                let g = -4.0 * k * diff / denom;
                grad[4 * i] += g * dx;
                grad[4 * i + 1] += g * dy;
                grad[4 * i + 2] += g * dz;
                grad[4 * i + 3] += g * dw;
                grad[4 * j] -= g * dx;
                grad[4 * j + 1] -= g * dy;
                grad[4 * j + 2] -= g * dz;
                grad[4 * j + 3] -= g * dw;
            }
        }
    }

    // 2. Chiral signed-volume lock (on xyz).
    for ch in &em.chirals {
        energy += accum_chiral_penalty(c, grad, 4, ch, 8.0);
    }

    // 3. Out-of-plane planarity for aromatic/sp2 centers (on xyz).
    for imp in &em.impropers {
        energy += accum_improper_oop(c, grad, 4, imp, imp.k_oop * 0.30);
    }

    // 4. Fourth-coordinate collapse term.
    for i in 0..n {
        let wi = c[4 * i + 3];
        energy += w4_weight * wi * wi;
        grad[4 * i + 3] += 2.0 * w4_weight * wi;
    }

    energy
}

fn run_lbfgs_stage1(em: &ExpandedMol, coords: &mut [f64], max_iters: usize, w4_weight: f64) {
    lbfgs_minimize(coords, max_iters, 6, 5e-2, 1e-6, None, |x, g| {
        eval_stage1(em, x, g, w4_weight)
    });
}

// ============================================================================
// 9. Stage 2: UFF-Inspired 3D Force Field with Exact Analytic Gradients
// ============================================================================

fn eval_stage2(
    em: &ExpandedMol,
    c: &[f64],
    grad: &mut [f64],
    chiral_weight: f64,
    vdw_scale: f64,
    include_chiral_and_ez: bool,
) -> f64 {
    grad.fill(0.0);
    let mut energy = 0.0_f64;

    // 1. Harmonic bond stretching.
    for b in &em.bonds {
        let i = b.a;
        let j = b.b;
        let dx = c[3 * i] - c[3 * j];
        let dy = c[3 * i + 1] - c[3 * j + 1];
        let dz = c[3 * i + 2] - c[3 * j + 2];
        let r2 = dx * dx + dy * dy + dz * dz;
        let r = r2.max(1e-12).sqrt();
        let diff = r - b.r0;
        energy += 0.5 * b.k_stretch * diff * diff;
        let coeff = b.k_stretch * diff / r;
        grad[3 * i] += coeff * dx;
        grad[3 * i + 1] += coeff * dy;
        grad[3 * i + 2] += coeff * dz;
        grad[3 * j] -= coeff * dx;
        grad[3 * j + 1] -= coeff * dy;
        grad[3 * j + 2] -= coeff * dz;
    }

    // 2. Angle bending (cosine-harmonic avoids 1/sin(theta) singularity!).
    for ang in &em.angles {
        let i = ang.i;
        let j = ang.j;
        let k = ang.k;
        let u = [
            c[3 * i] - c[3 * j],
            c[3 * i + 1] - c[3 * j + 1],
            c[3 * i + 2] - c[3 * j + 2],
        ];
        let v = [
            c[3 * k] - c[3 * j],
            c[3 * k + 1] - c[3 * j + 1],
            c[3 * k + 2] - c[3 * j + 2],
        ];
        let ru2 = v3_dot(u, u).max(1e-12);
        let rv2 = v3_dot(v, v).max(1e-12);
        let ru = ru2.sqrt();
        let rv = rv2.sqrt();
        let uv = v3_dot(u, v);
        let cos_t = (uv / (ru * rv)).clamp(-1.0, 1.0);

        let d_e_dcos = if ang.is_linear {
            // E = k * (1 + cos(theta)) -> minimum at theta = 180°.
            energy += ang.k_bend * (1.0 + cos_t);
            ang.k_bend
        } else {
            // E = 0.5 * (k / sin^2(theta0)) * (cos(theta) - cos(theta0))^2.
            let c0 = ang.theta0.cos();
            let s0_sq = (1.0 - c0 * c0).max(0.25);
            let k_eff = ang.k_bend / s0_sq;
            let dc = cos_t - c0;
            energy += 0.5 * k_eff * dc * dc;
            k_eff * dc
        };

        // d(cos_t)/du = (v / (ru * rv)) - (cos_t / ru2) * u
        let inv_rurv = 1.0 / (ru * rv);
        let gi = [
            d_e_dcos * (v[0] * inv_rurv - (cos_t / ru2) * u[0]),
            d_e_dcos * (v[1] * inv_rurv - (cos_t / ru2) * u[1]),
            d_e_dcos * (v[2] * inv_rurv - (cos_t / ru2) * u[2]),
        ];
        let gk = [
            d_e_dcos * (u[0] * inv_rurv - (cos_t / rv2) * v[0]),
            d_e_dcos * (u[1] * inv_rurv - (cos_t / rv2) * v[1]),
            d_e_dcos * (u[2] * inv_rurv - (cos_t / rv2) * v[2]),
        ];
        for d in 0..3 {
            grad[3 * i + d] += gi[d];
            grad[3 * k + d] += gk[d];
            grad[3 * j + d] -= gi[d] + gk[d];
        }
    }

    // 3. Fourier torsions (exact analytic gradient via cross products).
    for tor in &em.torsions {
        energy += accum_torsion(c, grad, tor);
    }

    // 4. Out-of-plane planarity impropers (aromatic rings, sp2 carbonyls/alkenes, amide N).
    for imp in &em.impropers {
        energy += accum_improper_oop(c, grad, 3, imp, imp.k_oop);
    }

    // 5. Soft-core Lennard-Jones 12-6 vdW (>= 1-4 pairs) with smooth C^1 switching taper on [12, 16] Å.
    if vdw_scale > 0.0 {
        const R_ON: f64 = 12.0;
        const R_OFF: f64 = 16.0;
        const R_ON2: f64 = R_ON * R_ON;
        const R_OFF2: f64 = R_OFF * R_OFF;
        const INV_WIDTH: f64 = 1.0 / (R_OFF - R_ON);

        for nb in &em.nb_pairs {
            let i = nb.i;
            let j = nb.j;
            let dx = c[3 * i] - c[3 * j];
            let dy = c[3 * i + 1] - c[3 * j + 1];
            let dz = c[3 * i + 2] - c[3 * j + 2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if r2 >= R_OFF2 {
                continue;
            }
            let r_min = nb.r_min;
            let r_min2 = r_min * r_min;
            let r_soft2 = 0.3844 * r_min2; // (0.62 * r_min)^2
            let eps_eff = nb.eps * nb.scale * vdw_scale;
            if r2 >= r_soft2 {
                let inv_r2 = 1.0 / r2;
                let x2 = r_min2 * inv_r2;
                let x6 = x2 * x2 * x2;
                let x12 = x6 * x6;
                let e_lj = eps_eff * (x12 - 2.0 * x6);
                let d_lj_dr_over_r = -12.0 * eps_eff * (x12 - x6) * inv_r2;
                let (e_pair, d_e_dr_over_r) = if r2 <= R_ON2 {
                    (e_lj, d_lj_dr_over_r)
                } else {
                    let r = r2.sqrt();
                    let t = (r - R_ON) * INV_WIDTH;
                    let sw = 1.0 - t * t * (3.0 - 2.0 * t);
                    let dsw_dr = 6.0 * t * (t - 1.0) * INV_WIDTH;
                    (sw * e_lj, sw * d_lj_dr_over_r + (dsw_dr * e_lj) / r)
                };
                energy += e_pair;
                grad[3 * i] += d_e_dr_over_r * dx;
                grad[3 * i + 1] += d_e_dr_over_r * dy;
                grad[3 * i + 2] += d_e_dr_over_r * dz;
                grad[3 * j] -= d_e_dr_over_r * dx;
                grad[3 * j + 1] -= d_e_dr_over_r * dy;
                grad[3 * j + 2] -= d_e_dr_over_r * dz;
            } else {
                // C^1 continuation capped at gentle slope to push clashes apart cleanly.
                let r = r2.max(1e-8).sqrt();
                let r_soft = 0.62 * r_min;
                let x = r_min / r_soft;
                let x2 = x * x;
                let x6 = x2 * x2 * x2;
                let x12 = x6 * x6;
                let e0 = eps_eff * (x12 - 2.0 * x6);
                let g0 = (-12.0 * eps_eff * (x12 - x6) / r_soft).max(-180.0);
                let dr = r - r_soft;
                energy += e0 + g0 * dr + 90.0 * dr * dr;
                let d_e_dr_over_r = (g0 + 180.0 * dr) / r;
                grad[3 * i] += d_e_dr_over_r * dx;
                grad[3 * i + 1] += d_e_dr_over_r * dy;
                grad[3 * i + 2] += d_e_dr_over_r * dz;
                grad[3 * j] -= d_e_dr_over_r * dx;
                grad[3 * j + 1] -= d_e_dr_over_r * dy;
                grad[3 * j + 2] -= d_e_dr_over_r * dz;
            }
        }
    }

    // 6. Chiral signed-volume lock (strong penalty against inversion).
    if include_chiral_and_ez {
        for ch in &em.chirals {
            energy += accum_chiral_penalty(c, grad, 3, ch, chiral_weight);
        }
    }

    energy
}

fn accum_torsion(c: &[f64], grad: &mut [f64], tor: &TorsionTerm) -> f64 {
    let i = tor.i;
    let j = tor.j;
    let k = tor.k;
    let l = tor.l;

    let pi = [c[3 * i], c[3 * i + 1], c[3 * i + 2]];
    let pj = [c[3 * j], c[3 * j + 1], c[3 * j + 2]];
    let pk = [c[3 * k], c[3 * k + 1], c[3 * k + 2]];
    let pl = [c[3 * l], c[3 * l + 1], c[3 * l + 2]];

    let b1 = v3_sub(pj, pi);
    let b2 = v3_sub(pk, pj);
    let b3 = v3_sub(pl, pk);

    let c1 = v3_cross(b1, b2);
    let c2 = v3_cross(b2, b3);
    let c1_sq = v3_dot(c1, c1);
    let c2_sq = v3_dot(c2, c2);
    let b2_sq = v3_dot(b2, b2);
    if c1_sq < 1e-10 || c2_sq < 1e-10 || b2_sq < 1e-10 {
        return 0.0;
    }
    let b2_len = b2_sq.sqrt();
    let c1_len = c1_sq.sqrt();
    let c2_len = c2_sq.sqrt();

    let cos_phi = (v3_dot(c1, c2) / (c1_len * c2_len)).clamp(-1.0, 1.0);
    let sin_phi = (v3_dot(v3_cross(c1, c2), b2) / (c1_len * c2_len * b2_len)).clamp(-1.0, 1.0);

    // Exact Chebyshev identities eliminate atan2/cos/sin for n = 1, 2, 3.
    let (cos_n, sin_n) = match tor.n as i32 {
        1 => (cos_phi, sin_phi),
        2 => (2.0 * cos_phi * cos_phi - 1.0, 2.0 * sin_phi * cos_phi),
        3 => (
            cos_phi * (4.0 * cos_phi * cos_phi - 3.0),
            sin_phi * (4.0 * cos_phi * cos_phi - 1.0),
        ),
        _ => {
            let phi = sin_phi.atan2(cos_phi);
            ((tor.n * phi).cos(), (tor.n * phi).sin())
        }
    };

    // E = 0.5 * v * (1 + s * cos(n * phi))
    // dE/dphi = -0.5 * v * s * n * sin(n * phi)
    let energy = 0.5 * tor.v * (1.0 + tor.s * cos_n);
    let d_e_dphi = -0.5 * tor.v * tor.s * tor.n * sin_n;

    // Exact Blondel & Karplus (1996) analytic torsion gradients (b1 = pj-pi, b2 = pk-pj, b3 = pl-pk).
    // Verified: sum of forces == 0 and total torque == 0 for arbitrary bond angles.
    let gi = v3_scale(c1, -d_e_dphi * b2_len / c1_sq);
    let gl = v3_scale(c2, d_e_dphi * b2_len / c2_sq);
    let f1 = -v3_dot(b1, b2) / b2_sq;
    let f2 = -v3_dot(b3, b2) / b2_sq;
    let gj = v3_add(v3_scale(gi, f1 - 1.0), v3_scale(gl, -f2));
    let gk = v3_add(v3_scale(gl, f2 - 1.0), v3_scale(gi, -f1));

    for d in 0..3 {
        grad[3 * i + d] += gi[d];
        grad[3 * j + d] += gj[d];
        grad[3 * k + d] += gk[d];
        grad[3 * l + d] += gl[d];
    }
    energy
}

fn accum_improper_oop(
    c: &[f64],
    grad: &mut [f64],
    stride: usize,
    imp: &ImproperTerm,
    k_oop: f64,
) -> f64 {
    let pc = [
        c[stride * imp.center],
        c[stride * imp.center + 1],
        c[stride * imp.center + 2],
    ];
    let pa = [
        c[stride * imp.a],
        c[stride * imp.a + 1],
        c[stride * imp.a + 2],
    ];
    let pb = [
        c[stride * imp.b],
        c[stride * imp.b + 1],
        c[stride * imp.b + 2],
    ];
    let pd = [
        c[stride * imp.c],
        c[stride * imp.c + 1],
        c[stride * imp.c + 2],
    ];

    // Use volume-based planarity with normalized area denominator so units are Å^2 (height^2):
    // h = ((pb - pa) x (pd - pa)) . (pc - pa) / |(pb - pa) x (pd - pa)|
    // Exact gradient of h^2 treated with smooth area normalization.
    let u = v3_sub(pb, pa);
    let v = v3_sub(pd, pa);
    let w = v3_sub(pc, pa);
    let cr = v3_cross(u, v);
    let area2 = v3_dot(cr, cr);
    if area2 < 1e-8 {
        return 0.0;
    }
    let area = area2.sqrt();
    let n_hat = v3_scale(cr, 1.0 / area);
    let h = v3_dot(n_hat, w);
    let energy = k_oop * h * h;

    // Gradient of h = (cr . w) / |cr|
    let d_e_dh = 2.0 * k_oop * h;
    let inv_area = 1.0 / area;
    let w_perp = v3_sub(w, v3_scale(n_hat, h));
    let d_h_dcr = v3_scale(w_perp, inv_area);

    let gc = v3_scale(n_hat, d_e_dh);
    let gu = v3_scale(v3_cross(v, d_h_dcr), d_e_dh); // d((u x v) . p)/du = v x p
    let gv = v3_scale(v3_cross(d_h_dcr, u), d_e_dh); // d((u x v) . p)/dv = p x u
    let ga = v3_scale(v3_add(v3_add(gc, gu), gv), -1.0);

    for d in 0..3 {
        grad[stride * imp.center + d] += gc[d];
        grad[stride * imp.b + d] += gu[d];
        grad[stride * imp.c + d] += gv[d];
        grad[stride * imp.a + d] += ga[d];
    }
    energy
}

fn accum_chiral_penalty(
    c: &[f64],
    grad: &mut [f64],
    stride: usize,
    ch: &ChiralConstraint,
    weight: f64,
) -> f64 {
    let [p0, p1, p2, p3] = ch.nbs;
    let r0 = [c[stride * p0], c[stride * p0 + 1], c[stride * p0 + 2]];
    let r1 = [c[stride * p1], c[stride * p1 + 1], c[stride * p1 + 2]];
    let r2 = [c[stride * p2], c[stride * p2 + 1], c[stride * p2 + 2]];
    let r3 = [c[stride * p3], c[stride * p3 + 1], c[stride * p3 + 2]];

    let a = v3_sub(r2, r1);
    let b = v3_sub(r3, r1);
    let d = v3_sub(r0, r1);
    let ab = v3_cross(a, b);
    let vol = v3_dot(ab, d);
    let signed_v = ch.target_sign * vol;
    let mut energy = 0.0_f64;
    if signed_v < ch.min_volume {
        let diff = ch.min_volume - signed_v;
        energy += weight * diff * diff;
        let coeff = -2.0 * weight * diff * ch.target_sign;

        // V = (a x b) . d where a = r2 - r1, b = r3 - r1, d = r0 - r1
        let g0 = v3_scale(ab, coeff);
        let g2 = v3_scale(v3_cross(b, d), coeff);
        let g3 = v3_scale(v3_cross(d, a), coeff);
        let g1 = v3_scale(v3_add(v3_add(g0, g2), g3), -1.0);

        for k in 0..3 {
            grad[stride * p0 + k] += g0[k];
            grad[stride * p1 + k] += g1[k];
            grad[stride * p2 + k] += g2[k];
            grad[stride * p3 + k] += g3[k];
        }
    }

    // Center-to-face triple-product penalties pull a squeezed central atom back
    // inside its ligand tetrahedron (zero on normal tetrahedral geometries where t_k ~ 1.2-2.0).
    // Fused 3-ring centers (bicyclobutanes, [1.1.1]propellane, tetrahedrane) legitimately sit outside.
    if !ch.is_pyramidal && !ch.is_fused_3ring {
        const MIN_CENTER_TRIPLE: f64 = 0.15;
        let pc_idx = ch.center;
        let pc = [
            c[stride * pc_idx],
            c[stride * pc_idx + 1],
            c[stride * pc_idx + 2],
        ];
        let pts = [r0, r1, r2, r3];
        let idxs = [p0, p1, p2, p3];
        let triples = [(1usize, 3usize, 2usize), (0, 2, 3), (0, 3, 1), (0, 1, 2)];
        for (ia, ib, ic) in triples {
            let va = v3_sub(pts[ia], pc);
            let vb = v3_sub(pts[ib], pc);
            let vc = v3_sub(pts[ic], pc);
            let bc = v3_cross(vb, vc);
            let t = v3_dot(va, bc);
            let signed_t = ch.target_sign * t;
            if signed_t < MIN_CENTER_TRIPLE {
                let diff = MIN_CENTER_TRIPLE - signed_t;
                energy += weight * diff * diff;
                let coeff = -2.0 * weight * diff * ch.target_sign;
                let ga = v3_scale(bc, coeff);
                let gb = v3_scale(v3_cross(vc, va), coeff);
                let gc = v3_scale(v3_cross(va, vb), coeff);
                let g_center = v3_scale(v3_add(v3_add(ga, gb), gc), -1.0);
                for k in 0..3 {
                    grad[stride * idxs[ia] + k] += ga[k];
                    grad[stride * idxs[ib] + k] += gb[k];
                    grad[stride * idxs[ic] + k] += gc[k];
                    grad[stride * pc_idx + k] += g_center[k];
                }
            }
        }
    }

    energy
}

fn evaluate_ff_energy_only(em: &ExpandedMol, c: &[f64]) -> f64 {
    let mut dummy = vec![0.0_f64; c.len()];
    eval_stage2(em, c, &mut dummy, 0.0, 1.0, false)
}

fn run_lbfgs_stage2(
    em: &ExpandedMol,
    coords: &mut [f64],
    max_iters: usize,
    chiral_weight: f64,
    vdw_scale: f64,
) -> f64 {
    lbfgs_minimize(
        coords,
        max_iters,
        20,
        STAGE2_RMS_GRAD_TOL,
        1e-10,
        Some(5e-4),
        |x, g| eval_stage2(em, x, g, chiral_weight, vdw_scale, true),
    )
}

// ============================================================================
// 10. Generic Compact L-BFGS (m = 20, Armijo Backtracking Line Search)
// ============================================================================

fn lbfgs_minimize<F>(
    x: &mut [f64],
    max_iters: usize,
    m: usize,
    rms_grad_tol: f64,
    df_tol: f64,
    init_gamma: Option<f64>,
    mut eval: F,
) -> f64
where
    F: FnMut(&[f64], &mut [f64]) -> f64,
{
    let dim = x.len();
    let inv_sqrt_dim = 1.0 / (dim.max(1) as f64).sqrt();
    let mut g = vec![0.0_f64; dim];
    let mut g_new = vec![0.0_f64; dim];
    let mut x_new = vec![0.0_f64; dim];
    let mut q = vec![0.0_f64; dim];
    let mut dir = vec![0.0_f64; dim];

    // Pre-allocated flat ring buffer avoids per-iteration heap allocations.
    let mut s_buf = vec![0.0_f64; m * dim];
    let mut y_buf = vec![0.0_f64; m * dim];
    let mut rho_buf = vec![0.0_f64; m];
    let mut alpha = vec![0.0_f64; m];
    let mut hist_len = 0usize;
    let mut hist_head = 0usize; // oldest slot when full; next write slot = (head + len) % m

    let mut f = eval(x, &mut g);
    if !f.is_finite() {
        return f64::INFINITY;
    }

    let mut g_norm = dot(&g, &g).sqrt();
    let mut stall_count = 0usize;
    for _ in 0..max_iters {
        g_norm = dot(&g, &g).sqrt();
        if !g_norm.is_finite() || g_norm * inv_sqrt_dim <= rms_grad_tol {
            break;
        }

        // Two-loop L-BFGS recursion (ordered oldest 0 .. newest hist_len-1).
        q.copy_from_slice(&g);
        for offset in (0..hist_len).rev() {
            let slot = (hist_head + offset) % m;
            let s_slice = &s_buf[slot * dim..(slot + 1) * dim];
            let y_slice = &y_buf[slot * dim..(slot + 1) * dim];
            let a = rho_buf[slot] * dot(s_slice, &q);
            alpha[offset] = a;
            for i in 0..dim {
                q[i] -= a * y_slice[i];
            }
        }
        let default_gamma = init_gamma.unwrap_or_else(|| 1.0 / g_norm.max(1.0));
        let gamma = if hist_len > 0 {
            let newest = (hist_head + hist_len - 1) % m;
            let s_slice = &s_buf[newest * dim..(newest + 1) * dim];
            let y_slice = &y_buf[newest * dim..(newest + 1) * dim];
            let sy = dot(s_slice, y_slice);
            let yy = dot(y_slice, y_slice);
            if yy > 1e-18 && sy > 1e-18 {
                sy / yy
            } else {
                default_gamma
            }
        } else {
            default_gamma
        };
        for i in 0..dim {
            dir[i] = gamma * q[i];
        }
        for (offset, &a_val) in alpha.iter().enumerate().take(hist_len) {
            let slot = (hist_head + offset) % m;
            let s_slice = &s_buf[slot * dim..(slot + 1) * dim];
            let y_slice = &y_buf[slot * dim..(slot + 1) * dim];
            let beta = rho_buf[slot] * dot(y_slice, &dir);
            let diff = a_val - beta;
            for i in 0..dim {
                dir[i] += diff * s_slice[i];
            }
        }
        for d in &mut dir {
            *d = -*d;
        }

        // Ensure descent direction; fall back to scaled negative gradient if history went stale.
        let mut dg = dot(&dir, &g);
        if !dg.is_finite() || dg >= 0.0 {
            hist_len = 0;
            hist_head = 0;
            let scale = init_gamma.unwrap_or_else(|| 1.0 / g_norm.max(1.0));
            for i in 0..dim {
                dir[i] = -scale * g[i];
            }
            dg = dot(&dir, &g);
        }

        // Cap maximum single-atom step size to prevent overshooting stiff bond walls.
        let mut max_step = 0.0_f64;
        for &d in &dir {
            max_step = max_step.max(d.abs());
        }
        let mut step = if max_step > 0.25 {
            0.25 / max_step
        } else {
            1.0
        };

        let mut accepted = false;
        let mut f_new = f;
        for _ in 0..32 {
            for i in 0..dim {
                x_new[i] = x[i] + step * dir[i];
            }
            f_new = eval(&x_new, &mut g_new);
            if f_new.is_finite() && f_new <= f + 1e-4 * step * dg {
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            if hist_len > 0 {
                hist_len = 0;
                hist_head = 0;
                stall_count += 1;
                if stall_count <= 4 {
                    continue;
                }
            }
            break;
        }
        stall_count = 0;

        let write_slot = if hist_len < m {
            (hist_head + hist_len) % m
        } else {
            hist_head
        };
        let mut sy = 0.0_f64;
        let s_off = write_slot * dim;
        for i in 0..dim {
            let si = x_new[i] - x[i];
            let yi = g_new[i] - g[i];
            s_buf[s_off + i] = si;
            y_buf[s_off + i] = yi;
            sy += si * yi;
        }
        // Curvature guard (Powell/Nocedal-Wright): skip noisy pairs that stall quasi-Newton updates.
        let s_norm = dot(&s_buf[s_off..s_off + dim], &s_buf[s_off..s_off + dim]).sqrt();
        let y_norm = dot(&y_buf[s_off..s_off + dim], &y_buf[s_off..s_off + dim]).sqrt();
        if sy > 1e-10 * s_norm * y_norm && sy > 1e-14 {
            rho_buf[write_slot] = 1.0 / sy;
            if hist_len < m {
                hist_len += 1;
            } else {
                hist_head = (hist_head + 1) % m;
            }
        }

        let df = (f - f_new).abs();
        x.copy_from_slice(&x_new);
        g.copy_from_slice(&g_new);
        f = f_new;
        g_norm = dot(&g, &g).sqrt();
        if df < df_tol && step * max_step < 1e-6 {
            break;
        }
    }
    g_norm
}

// ============================================================================
// 11. Stereochemical & Geometric Validation Helpers
// ============================================================================

/// Minimum barycentric coordinate allowed for any 4-coordinate sp3 center.
/// Real strained cages (e.g. quadricyclane ~ -0.11, prismane ~ -0.13) remain safely above -0.18,
/// whereas umbrella-inverted centers lie around -0.5 to -1.5.
const MAX_TET_BARYCENTRIC_OUTSIDE: f64 = -0.18;

/// Compute the signed tetrahedron volume `V = (p2 - p1) x (p3 - p1) . (p0 - p1)`
/// and the four center-to-neighbor triple products `[t0, t1, t2, t3]`, where
/// `t_k = lambda_k * V` and `t0 + t1 + t2 + t3 == V` for barycentric coordinates `lambda_k`.
#[inline]
fn center_vector_triple_products(
    pc: [f64; 3],
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
    p3: [f64; 3],
) -> (f64, [f64; 4]) {
    let v0 = v3_sub(p0, pc);
    let v1 = v3_sub(p1, pc);
    let v2 = v3_sub(p2, pc);
    let v3 = v3_sub(p3, pc);
    let vol = v3_dot(v3_cross(v3_sub(p2, p1), v3_sub(p3, p1)), v3_sub(p0, p1));
    let t0 = v3_dot(v1, v3_cross(v3, v2));
    let t1 = v3_dot(v0, v3_cross(v2, v3));
    let t2 = v3_dot(v0, v3_cross(v3, v1));
    let t3 = v3_dot(v0, v3_cross(v1, v2));
    (vol, [t0, t1, t2, t3])
}

/// Reject any 4-coordinate sp3 center (stereocenter or not) squeezed clearly
/// outside the tetrahedron of its four neighbors, except centers shared by two or
/// more distinct 3-membered rings (bicyclobutanes, benzvalene, tetrahedrane, [1.1.1]propellane).
fn verify_sp3_centers_inside_tetrahedra(em: &ExpandedMol, c: &[f64]) -> bool {
    for &(center, nbs) in &em.tet_sp3_centers {
        if em.fused_3ring[center] {
            continue;
        }
        let pc = [c[3 * center], c[3 * center + 1], c[3 * center + 2]];
        let p0 = [c[3 * nbs[0]], c[3 * nbs[0] + 1], c[3 * nbs[0] + 2]];
        let p1 = [c[3 * nbs[1]], c[3 * nbs[1] + 1], c[3 * nbs[1] + 2]];
        let p2 = [c[3 * nbs[2]], c[3 * nbs[2] + 1], c[3 * nbs[2] + 2]];
        let p3 = [c[3 * nbs[3]], c[3 * nbs[3] + 1], c[3 * nbs[3] + 2]];
        let (vol, ts) = center_vector_triple_products(pc, p0, p1, p2, p3);
        if !vol.is_finite() || vol.abs() < 1e-4 {
            return false;
        }
        for t in ts {
            let lam = t / vol;
            if !lam.is_finite() || lam < MAX_TET_BARYCENTRIC_OUTSIDE {
                return false;
            }
        }
    }
    true
}

/// Warn if any non-3-ring 4-coordinate sp3 center exhibits a severely distorted bond angle (> 150°).
fn detect_distorted_sp3_warnings(em: &ExpandedMol, conformers: &[Conformer3D]) -> Vec<String> {
    let mut worst: Option<(f64, &str, usize, &str)> = None;
    for conf in conformers {
        for &(center, nbs) in &em.tet_sp3_centers {
            if em.in_3ring[center] {
                continue;
            }
            let pc = conf.atoms[center].coords_angstrom;
            for a in 0..4 {
                let va = v3_sub(conf.atoms[nbs[a]].coords_angstrom, pc);
                let na = v3_norm(va);
                if na < 1e-8 {
                    continue;
                }
                for &nb_b in nbs.iter().skip(a + 1) {
                    let vb = v3_sub(conf.atoms[nb_b].coords_angstrom, pc);
                    let nb = v3_norm(vb);
                    if nb < 1e-8 {
                        continue;
                    }
                    let cos_t = (v3_dot(va, vb) / (na * nb)).clamp(-1.0, 1.0);
                    let deg = cos_t.acos().to_degrees();
                    if deg > 150.0 && worst.is_none_or(|(prev, _, _, _)| deg > prev) {
                        worst = Some((deg, &conf.id, center, &conf.atoms[center].element));
                    }
                }
            }
        }
    }
    match worst {
        Some((deg, id, idx, elem)) => vec![format!(
            "distorted non-cage sp3 geometry: conformer {id} atom {} ({elem}) has a bond angle of {deg:.1}°. This shape is strained; relax it with another force field or QM before use.",
            idx + 1
        )],
        None => Vec::new(),
    }
}

/// Independently re-perceive 3D R/S (exact signed tetrahedral volume over CIP-ranked neighbors
/// plus center-to-neighbor triple-product sign checks, constructing the lone pair opposite
/// `p0 + p1 + p2 - 3*p_c` for 3-coord S/P centers), verify all 4-coordinate sp3 centers lie
/// inside (or within strained-cage tolerance of) their neighbor tetrahedra, and verify 3D E/Z
/// (exact dihedral `|phi| < 90°` vs `> 90°` over CIP-top substituents) directly from 3D coordinates,
/// comparing against `mol.perceive_cip_stereo()`.
fn verify_output_stereo_3d(em: &ExpandedMol, c: &[f64]) -> bool {
    for &(center, nbs, is_r, is_pyramidal) in &em.stereo_expect.atom_checks {
        let [p0i, p1i, p2i, p3i] = nbs;
        let pc = [c[3 * center], c[3 * center + 1], c[3 * center + 2]];
        let p0 = [c[3 * p0i], c[3 * p0i + 1], c[3 * p0i + 2]];
        let p1 = [c[3 * p1i], c[3 * p1i + 1], c[3 * p1i + 2]];
        let p2 = [c[3 * p2i], c[3 * p2i + 1], c[3 * p2i + 2]];
        let p3 = if is_pyramidal {
            [
                4.0 * pc[0] - p0[0] - p1[0] - p2[0],
                4.0 * pc[1] - p0[1] - p1[1] - p2[1],
                4.0 * pc[2] - p0[2] - p1[2] - p2[2],
            ]
        } else {
            [c[3 * p3i], c[3 * p3i + 1], c[3 * p3i + 2]]
        };
        let (vol, ts) = center_vector_triple_products(pc, p0, p1, p2, p3);
        if !vol.is_finite() {
            return false;
        }
        // CIP-ordered [p0, p1, p2, p3]: R => vol < 0, S => vol > 0.
        let sign = if is_r { -1.0 } else { 1.0 };
        if vol * sign <= 1e-4 {
            return false;
        }
        if !em.fused_3ring[center] {
            for t in ts {
                if !t.is_finite() || t * sign <= 0.0 {
                    return false;
                }
            }
        }
    }

    if !verify_sp3_centers_inside_tetrahedra(em, c) {
        return false;
    }

    for &(u_ref, u, v, v_ref, is_cis) in &em.stereo_expect.bond_checks {
        let phi = dihedral_deg_slice(c, u_ref, u, v, v_ref);
        if !phi.is_finite() {
            return false;
        }
        let abs_phi = phi.abs();
        if is_cis && abs_phi >= 90.0 {
            return false;
        }
        if !is_cis && abs_phi <= 90.0 {
            return false;
        }
    }

    true
}

fn verify_chirality(em: &ExpandedMol, c: &[f64]) -> bool {
    for ch in &em.chirals {
        let [p0, p1, p2, p3] = ch.nbs;
        let pc = [c[3 * ch.center], c[3 * ch.center + 1], c[3 * ch.center + 2]];
        let r0 = [c[3 * p0], c[3 * p0 + 1], c[3 * p0 + 2]];
        let r1 = [c[3 * p1], c[3 * p1 + 1], c[3 * p1 + 2]];
        let r2 = [c[3 * p2], c[3 * p2 + 1], c[3 * p2 + 2]];
        let r3 = if ch.is_pyramidal {
            [
                4.0 * pc[0] - r0[0] - r1[0] - r2[0],
                4.0 * pc[1] - r0[1] - r1[1] - r2[1],
                4.0 * pc[2] - r0[2] - r1[2] - r2[2],
            ]
        } else {
            [c[3 * p3], c[3 * p3 + 1], c[3 * p3 + 2]]
        };
        let (vol, ts) = center_vector_triple_products(pc, r0, r1, r2, r3);
        if !vol.is_finite() || vol * ch.target_sign <= 0.2 {
            return false;
        }
        if !ch.is_fused_3ring {
            for t in ts {
                if !t.is_finite() || t * ch.target_sign <= 0.0 {
                    return false;
                }
            }
        }
    }
    true
}

fn verify_ez(em: &ExpandedMol, c: &[f64]) -> bool {
    for ez in &em.ez_bonds {
        let phi = dihedral_deg_slice(c, ez.u_ref, ez.u, ez.v, ez.v_ref);
        if !phi.is_finite() {
            return false;
        }
        let abs_phi = phi.abs();
        if ez.is_cis && abs_phi > 35.0 {
            return false;
        }
        if !ez.is_cis && abs_phi < 145.0 {
            return false;
        }
    }
    true
}

fn min_nonbonded_dist(em: &ExpandedMol, c: &[f64]) -> f64 {
    let mut min_d = f64::INFINITY;
    for nb in &em.nb_pairs {
        let i = nb.i;
        let j = nb.j;
        let dx = c[3 * i] - c[3 * j];
        let dy = c[3 * i + 1] - c[3 * j + 1];
        let dz = c[3 * i + 2] - c[3 * j + 2];
        let d = (dx * dx + dy * dy + dz * dz).sqrt();
        if d < min_d {
            min_d = d;
        }
    }
    min_d
}

fn dihedral_deg_slice(c: &[f64], i: usize, j: usize, k: usize, l: usize) -> f64 {
    let pi = [c[3 * i], c[3 * i + 1], c[3 * i + 2]];
    let pj = [c[3 * j], c[3 * j + 1], c[3 * j + 2]];
    let pk = [c[3 * k], c[3 * k + 1], c[3 * k + 2]];
    let pl = [c[3 * l], c[3 * l + 1], c[3 * l + 2]];
    let b0 = v3_sub(pi, pj);
    let b1 = v3_sub(pk, pj);
    let b2 = v3_sub(pl, pk);
    let b1_norm = v3_norm(b1);
    if b1_norm < 1e-12 {
        return f64::NAN;
    }
    let b1_u = v3_scale(b1, 1.0 / b1_norm);
    let v = v3_sub(b0, v3_scale(b1_u, v3_dot(b0, b1_u)));
    let w = v3_sub(b2, v3_scale(b1_u, v3_dot(b2, b1_u)));
    let x = v3_dot(v, w);
    let y = v3_dot(v3_cross(b1_u, v), w);
    y.atan2(x).to_degrees()
}

// ============================================================================
// 12. Horn (1987) 4×4 Quaternion Kabsch Alignment & Symmetry Automorphisms
// ============================================================================

/// Compute heavy-atom graph automorphisms via 1-WL color refinement (Weisfeiler & Lehman 1968)
/// followed by deterministic backtracking (McKay 1981) preserving bond order, aromaticity,
/// formal charge, isotope, attached-H count, and chiral stereo-tag kind.
#[derive(Debug, Clone)]
struct TerminalLeafGroup {
    hub: usize,
    color: usize,
    leaves: Vec<usize>,
}

#[derive(Debug, Clone)]
struct HeavySymmetry {
    /// Core heavy-atom indices (all heavy atoms not belonging to a terminal sibling leaf group).
    core_atoms: Vec<usize>,
    /// Automorphisms over `core_atoms` (length == `n_heavy`, leaf slots hold identity placeholders).
    core_perms: Vec<Vec<usize>>,
    /// Terminal equivalent leaf groups factored out of core automorphism search (e.g. -tBu, -SiMe3, -CF3, -iPr).
    leaf_groups: Vec<TerminalLeafGroup>,
    /// Map `(hub, leaf_color) -> index into leaf_groups`.
    leaf_group_by_hub_color: HashMap<(usize, usize), usize>,
    /// True if core automorphism search hit `MAX_SYMMETRY_AUTOMORPHISMS`.
    #[allow(dead_code)]
    cap_hit: bool,
}

/// Compute heavy-atom graph symmetry using 1-WL color refinement (Weisfeiler & Lehman 1968),
/// factoring out equivalent terminal sibling leaf groups (degree-1 heavy atoms sharing a hub
/// and WL color, such as the three methyls of `-tBu`/`-SiMe3` or two methyls of `-iPr`) so
/// molecules like `tri-t-butylbenzene` and `Si(SiMe3)4` stay far below
/// [`MAX_SYMMETRY_AUTOMORPHISMS`].
fn heavy_atom_symmetry(em: &ExpandedMol) -> HeavySymmetry {
    let n_heavy = em.heavy_to_3d.len();
    let identity: Vec<usize> = (0..n_heavy).collect();
    if n_heavy <= 1 {
        return HeavySymmetry {
            core_atoms: identity.clone(),
            core_perms: vec![identity],
            leaf_groups: Vec::new(),
            leaf_group_by_hub_color: HashMap::new(),
            cap_hit: false,
        };
    }

    // Build heavy-only adjacency matrix and list.
    // Canonicalize all aromatic bonds to a single edge key (0xFE) so Kekule single/double
    // alternation never breaks ring symmetry (e.g. benzene/phenyl C2 flips).
    let mut adj_mat = vec![0u8; n_heavy * n_heavy];
    let mut adj_list: Vec<Vec<(usize, u8)>> = vec![Vec::new(); n_heavy];
    let mut is_arom = vec![false; n_heavy];
    for b in &em.bonds {
        if b.a < n_heavy && b.b < n_heavy {
            let ek = if b.aromatic {
                0xFE
            } else {
                b.order.clamp(1, 3)
            };
            adj_mat[b.a * n_heavy + b.b] = ek;
            adj_mat[b.b * n_heavy + b.a] = ek;
            adj_list[b.a].push((b.b, ek));
            adj_list[b.b].push((b.a, ek));
            if b.aromatic {
                is_arom[b.a] = true;
                is_arom[b.b] = true;
            }
        }
    }

    // Initial atom invariants.
    type WlInitKey = (u8, i8, Option<u16>, bool, usize, usize, u8);
    let mut init_keys: Vec<WlInitKey> = Vec::with_capacity(n_heavy);
    for u in 0..n_heavy {
        init_keys.push((
            atomic_number(&em.elements[u]),
            em.formal_charges[u],
            em.isotopes[u],
            is_arom[u],
            adj_list[u].len(),
            em.heavy_attached_h[u].len(),
            em.heavy_stereo_kind[u],
        ));
    }

    let mut uniq_init = init_keys.clone();
    uniq_init.sort_unstable();
    uniq_init.dedup();
    let mut colors: Vec<usize> = init_keys
        .iter()
        .map(|k| uniq_init.binary_search(k).unwrap())
        .collect();
    let mut n_classes = uniq_init.len();

    // 1-WL color refinement until stable partition.
    let mut sigs: Vec<(usize, Vec<(u8, usize)>)> = vec![(0, Vec::new()); n_heavy];
    for _ in 0..n_heavy {
        if n_classes == n_heavy {
            return HeavySymmetry {
                core_atoms: identity.clone(),
                core_perms: vec![identity],
                leaf_groups: Vec::new(),
                leaf_group_by_hub_color: HashMap::new(),
                cap_hit: false,
            };
        }
        for u in 0..n_heavy {
            let mut nb_sig: Vec<(u8, usize)> =
                adj_list[u].iter().map(|&(v, ek)| (ek, colors[v])).collect();
            nb_sig.sort_unstable();
            sigs[u] = (colors[u], nb_sig);
        }
        let mut uniq_sigs = sigs.clone();
        uniq_sigs.sort();
        uniq_sigs.dedup();
        let next_classes = uniq_sigs.len();
        if next_classes == n_classes {
            break;
        }
        for u in 0..n_heavy {
            colors[u] = uniq_sigs.binary_search(&sigs[u]).unwrap();
        }
        n_classes = next_classes;
    }

    if n_classes == n_heavy {
        return HeavySymmetry {
            core_atoms: identity.clone(),
            core_perms: vec![identity],
            leaf_groups: Vec::new(),
            leaf_group_by_hub_color: HashMap::new(),
            cap_hit: false,
        };
    }

    // Factor out equivalent terminal sibling leaf groups (degree-1 heavy atoms sharing a hub
    // and WL color). This eliminates combinatorial blow-up from multiple -tBu/-SiMe3/-CF3/-iPr.
    let mut leaves_by_hub_color: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for u in 0..n_heavy {
        if adj_list[u].len() == 1 {
            let hub = adj_list[u][0].0;
            leaves_by_hub_color
                .entry((hub, colors[u]))
                .or_default()
                .push(u);
        }
    }
    let mut is_factored_leaf = vec![false; n_heavy];
    let mut leaf_groups: Vec<TerminalLeafGroup> = Vec::new();
    let mut leaf_group_by_hub_color: HashMap<(usize, usize), usize> = HashMap::new();
    let mut keys: Vec<(usize, usize)> = leaves_by_hub_color.keys().copied().collect();
    keys.sort_unstable();
    for (hub, color) in keys {
        let mut leaves = leaves_by_hub_color.remove(&(hub, color)).unwrap();
        if leaves.len() >= 2 {
            leaves.sort_unstable();
            for &lf in &leaves {
                is_factored_leaf[lf] = true;
            }
            let gi = leaf_groups.len();
            leaf_groups.push(TerminalLeafGroup { hub, color, leaves });
            leaf_group_by_hub_color.insert((hub, color), gi);
        }
    }

    let core_atoms: Vec<usize> = (0..n_heavy).filter(|&u| !is_factored_leaf[u]).collect();

    // Group core heavy atoms by stable color class.
    let mut color_classes: Vec<Vec<usize>> = vec![Vec::new(); n_classes];
    for &u in &core_atoms {
        color_classes[colors[u]].push(u);
    }

    let mut perm = vec![usize::MAX; n_heavy];
    let mut used = vec![false; n_heavy];
    let mut assigned_count = 0usize;
    let mut assigned_list: Vec<usize> = Vec::with_capacity(core_atoms.len());
    // Pre-assign factored leaves to themselves as placeholders; matched locally during RMSD.
    for (u, &is_lf) in is_factored_leaf.iter().enumerate() {
        if is_lf {
            perm[u] = u;
            used[u] = true;
        }
    }
    for cls in &color_classes {
        if cls.len() == 1 {
            let u = cls[0];
            perm[u] = u;
            used[u] = true;
            assigned_list.push(u);
            assigned_count += 1;
        }
    }

    let mut perms: Vec<Vec<usize>> = Vec::new();
    perms.push(identity.clone());
    let mut cap_hit = false;

    #[allow(clippy::too_many_arguments)]
    fn backtrack(
        n_heavy: usize,
        core_len: usize,
        adj_mat: &[u8],
        adj_list: &[Vec<(usize, u8)>],
        colors: &[usize],
        color_classes: &[Vec<usize>],
        is_factored_leaf: &[bool],
        perm: &mut [usize],
        used: &mut [bool],
        assigned_list: &mut Vec<usize>,
        assigned_count: usize,
        identity: &[usize],
        perms: &mut Vec<Vec<usize>>,
        cap_hit: &mut bool,
    ) {
        if perms.len() >= MAX_SYMMETRY_AUTOMORPHISMS {
            *cap_hit = true;
            return;
        }
        if assigned_count == core_len {
            if perm != identity {
                perms.push(perm.to_vec());
            }
            return;
        }

        // Choose unassigned core atom u: prefer atoms with at least one already-assigned core
        // neighbor (for instant adjacency pruning), breaking ties by smallest color class then index.
        let mut best_u = 0usize;
        let mut best_key = (usize::MAX, usize::MAX, usize::MAX);
        for u in 0..n_heavy {
            if is_factored_leaf[u] || perm[u] != usize::MAX {
                continue;
            }
            let assigned_nbs = adj_list[u]
                .iter()
                .filter(|&&(w, _)| !is_factored_leaf[w] && perm[w] != usize::MAX)
                .count();
            let has_nb = usize::from(assigned_nbs > 0);
            let cls_len = color_classes[colors[u]].len();
            let key = (1 - has_nb, cls_len, u);
            if key < best_key {
                best_key = key;
                best_u = u;
            }
        }

        let u = best_u;
        let candidates = &color_classes[colors[u]];
        for &v in candidates {
            if used[v] {
                continue;
            }
            let mut ok = true;
            for &w in assigned_list.iter() {
                if adj_mat[u * n_heavy + w] != adj_mat[v * n_heavy + perm[w]] {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            perm[u] = v;
            used[v] = true;
            assigned_list.push(u);
            backtrack(
                n_heavy,
                core_len,
                adj_mat,
                adj_list,
                colors,
                color_classes,
                is_factored_leaf,
                perm,
                used,
                assigned_list,
                assigned_count + 1,
                identity,
                perms,
                cap_hit,
            );
            assigned_list.pop();
            used[v] = false;
            perm[u] = usize::MAX;
            if perms.len() >= MAX_SYMMETRY_AUTOMORPHISMS {
                *cap_hit = true;
                return;
            }
        }
    }

    backtrack(
        n_heavy,
        core_atoms.len(),
        &adj_mat,
        &adj_list,
        &colors,
        &color_classes,
        &is_factored_leaf,
        &mut perm,
        &mut used,
        &mut assigned_list,
        assigned_count,
        &identity,
        &mut perms,
        &mut cap_hit,
    );

    HeavySymmetry {
        core_atoms,
        core_perms: perms,
        leaf_groups,
        leaf_group_by_hub_color,
        cap_hit,
    }
}

/// Apply rigid transform `(rot, cm, ct)` to a single 3D point.
#[inline]
fn apply_kabsch_pt(p: [f64; 3], rot: &[[f64; 3]; 3], cm: [f64; 3], ct: [f64; 3]) -> [f64; 3] {
    let x = p[0] - cm[0];
    let y = p[1] - cm[1];
    let z = p[2] - cm[2];
    [
        rot[0][0] * x + rot[0][1] * y + rot[0][2] * z + ct[0],
        rot[1][0] * x + rot[1][1] * y + rot[1][2] * z + ct[1],
        rot[2][0] * x + rot[2][1] * y + rot[2][2] * z + ct[2],
    ]
}

/// Find the leaf assignment `m_leaves -> t_leaves` minimizing sum of squared Euclidean distances.
fn match_leaf_group_best(
    m_pts: &[[f64; 3]],
    t_pts: &[[f64; 3]],
    m_leaves: &[usize],
    t_leaves: &[usize],
    full_perm: &mut [usize],
) {
    let k = t_leaves.len();
    if k == 0 || m_leaves.len() != k {
        return;
    }
    if k <= 4 {
        let mut order: Vec<usize> = (0..k).collect();
        let mut best_order = order.clone();
        let mut best_d2 = f64::INFINITY;
        fn perm_search(
            pos: usize,
            k: usize,
            order: &mut [usize],
            m_pts: &[[f64; 3]],
            t_pts: &[[f64; 3]],
            best_d2: &mut f64,
            best_order: &mut [usize],
        ) {
            if pos == k {
                let mut d2 = 0.0;
                for (i, &oi) in order.iter().enumerate() {
                    let dx = m_pts[oi][0] - t_pts[i][0];
                    let dy = m_pts[oi][1] - t_pts[i][1];
                    let dz = m_pts[oi][2] - t_pts[i][2];
                    d2 += dx * dx + dy * dy + dz * dz;
                }
                if d2 < *best_d2 {
                    *best_d2 = d2;
                    best_order.copy_from_slice(order);
                }
                return;
            }
            for i in pos..k {
                order.swap(pos, i);
                perm_search(pos + 1, k, order, m_pts, t_pts, best_d2, best_order);
                order.swap(pos, i);
            }
        }
        perm_search(
            0,
            k,
            &mut order,
            m_pts,
            t_pts,
            &mut best_d2,
            &mut best_order,
        );
        for (i, &mi) in best_order.iter().enumerate() {
            full_perm[t_leaves[i]] = m_leaves[mi];
        }
    } else {
        let mut used = vec![false; k];
        for i in 0..k {
            let mut best_j = 0usize;
            let mut best_d2 = f64::INFINITY;
            for (j, &u) in used.iter().enumerate() {
                if u {
                    continue;
                }
                let dx = m_pts[j][0] - t_pts[i][0];
                let dy = m_pts[j][1] - t_pts[i][1];
                let dz = m_pts[j][2] - t_pts[i][2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_j = j;
                }
            }
            used[best_j] = true;
            full_perm[t_leaves[i]] = m_leaves[best_j];
        }
    }
}

/// Minimum proper-rotation (`det(R) = +1`) heavy-atom Kabsch RMSD (`Å`) over all graph
/// automorphisms in `sym` (with local optimal matching of factored terminal sibling leaf groups).
fn symmetry_aware_kabsch_rmsd(
    mobile: &[f64],
    target: &[f64],
    heavy_indices: &[usize],
    sym: &HeavySymmetry,
) -> f64 {
    if sym.core_perms.len() <= 1 && sym.leaf_groups.is_empty() {
        return horn_kabsch_rmsd_and_transform(mobile, target, heavy_indices).0;
    }
    let m = heavy_indices.len();
    let mut target_h = Vec::with_capacity(3 * m);
    let mut mobile_h = Vec::with_capacity(3 * m);
    for &idx in heavy_indices {
        target_h.push(target[3 * idx]);
        target_h.push(target[3 * idx + 1]);
        target_h.push(target[3 * idx + 2]);
        mobile_h.push(mobile[3 * idx]);
        mobile_h.push(mobile[3 * idx + 1]);
        mobile_h.push(mobile[3 * idx + 2]);
    }
    let lin: Vec<usize> = (0..m).collect();
    let core_lin: Vec<usize> = (0..sym.core_atoms.len()).collect();
    let mut perm_buf = vec![0.0_f64; 3 * m];
    let mut core_t_buf = vec![0.0_f64; 3 * sym.core_atoms.len()];
    let mut core_m_buf = vec![0.0_f64; 3 * sym.core_atoms.len()];
    if !sym.leaf_groups.is_empty() {
        for (k, &ci) in sym.core_atoms.iter().enumerate() {
            core_t_buf[3 * k] = target_h[3 * ci];
            core_t_buf[3 * k + 1] = target_h[3 * ci + 1];
            core_t_buf[3 * k + 2] = target_h[3 * ci + 2];
        }
    }
    let mut full_perm = vec![0usize; m];
    let mut best_rmsd = f64::INFINITY;
    for core_perm in &sym.core_perms {
        let perm_ref: &[usize] = if sym.leaf_groups.is_empty() {
            core_perm
        } else {
            full_perm.copy_from_slice(core_perm);
            let (rot, cm, ct) = if sym.core_atoms.len() >= 3 {
                for (k, &ci) in sym.core_atoms.iter().enumerate() {
                    let pk = core_perm[ci];
                    core_m_buf[3 * k] = mobile_h[3 * pk];
                    core_m_buf[3 * k + 1] = mobile_h[3 * pk + 1];
                    core_m_buf[3 * k + 2] = mobile_h[3 * pk + 2];
                }
                let (_, rot, cm, ct) =
                    horn_kabsch_rmsd_and_transform(&core_m_buf, &core_t_buf, &core_lin);
                (rot, cm, ct)
            } else {
                for (k, &pk) in core_perm.iter().enumerate() {
                    perm_buf[3 * k] = mobile_h[3 * pk];
                    perm_buf[3 * k + 1] = mobile_h[3 * pk + 1];
                    perm_buf[3 * k + 2] = mobile_h[3 * pk + 2];
                }
                let (_, rot, cm, ct) = horn_kabsch_rmsd_and_transform(&perm_buf, &target_h, &lin);
                (rot, cm, ct)
            };
            for tg in &sym.leaf_groups {
                let m_hub = core_perm[tg.hub];
                if let Some(&mg_idx) = sym.leaf_group_by_hub_color.get(&(m_hub, tg.color)) {
                    let mg = &sym.leaf_groups[mg_idx];
                    let t_pts: Vec<[f64; 3]> = tg
                        .leaves
                        .iter()
                        .map(|&idx| {
                            [
                                target_h[3 * idx],
                                target_h[3 * idx + 1],
                                target_h[3 * idx + 2],
                            ]
                        })
                        .collect();
                    let m_pts: Vec<[f64; 3]> = mg
                        .leaves
                        .iter()
                        .map(|&idx| {
                            apply_kabsch_pt(
                                [
                                    mobile_h[3 * idx],
                                    mobile_h[3 * idx + 1],
                                    mobile_h[3 * idx + 2],
                                ],
                                &rot,
                                cm,
                                ct,
                            )
                        })
                        .collect();
                    match_leaf_group_best(&m_pts, &t_pts, &mg.leaves, &tg.leaves, &mut full_perm);
                }
            }
            &full_perm
        };
        for (k, &pk) in perm_ref.iter().enumerate() {
            perm_buf[3 * k] = mobile_h[3 * pk];
            perm_buf[3 * k + 1] = mobile_h[3 * pk + 1];
            perm_buf[3 * k + 2] = mobile_h[3 * pk + 2];
        }
        let r = horn_kabsch_rmsd_and_transform(&perm_buf, &target_h, &lin).0;
        if r < best_rmsd {
            best_rmsd = r;
        }
    }
    best_rmsd
}

fn center_coords_on_subset(coords: &[f64], subset: &[usize]) -> Vec<f64> {
    let n = coords.len() / 3;
    let m = subset.len().max(1) as f64;
    let mut cen = [0.0_f64; 3];
    for &i in subset {
        cen[0] += coords[3 * i];
        cen[1] += coords[3 * i + 1];
        cen[2] += coords[3 * i + 2];
    }
    cen[0] /= m;
    cen[1] /= m;
    cen[2] /= m;
    let mut out = vec![0.0_f64; coords.len()];
    for i in 0..n {
        out[3 * i] = coords[3 * i] - cen[0];
        out[3 * i + 1] = coords[3 * i + 1] - cen[1];
        out[3 * i + 2] = coords[3 * i + 2] - cen[2];
    }
    out
}

fn kabsch_align_coords(mobile: &[f64], target: &[f64], heavy_indices: &[usize]) -> (f64, Vec<f64>) {
    let (rmsd, rot, cm, ct) = horn_kabsch_rmsd_and_transform(mobile, target, heavy_indices);
    let n = mobile.len() / 3;
    let mut out = vec![0.0_f64; mobile.len()];
    for i in 0..n {
        let p = [
            mobile[3 * i] - cm[0],
            mobile[3 * i + 1] - cm[1],
            mobile[3 * i + 2] - cm[2],
        ];
        out[3 * i] = rot[0][0] * p[0] + rot[0][1] * p[1] + rot[0][2] * p[2] + ct[0];
        out[3 * i + 1] = rot[1][0] * p[0] + rot[1][1] * p[1] + rot[1][2] * p[2] + ct[1];
        out[3 * i + 2] = rot[2][0] * p[0] + rot[2][1] * p[1] + rot[2][2] * p[2] + ct[2];
    }
    (rmsd, out)
}

/// Returns `(rmsd, rotation_3x3, centroid_mobile, centroid_target)` aligning `mobile -> target`.
fn horn_kabsch_rmsd_and_transform(
    mobile: &[f64],
    target: &[f64],
    indices: &[usize],
) -> (f64, [[f64; 3]; 3], [f64; 3], [f64; 3]) {
    let m = indices.len();
    if m == 0 {
        return (
            0.0,
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [0.0; 3],
            [0.0; 3],
        );
    }
    let inv_m = 1.0 / (m as f64);
    let mut cm = [0.0_f64; 3];
    let mut ct = [0.0_f64; 3];
    for &i in indices {
        cm[0] += mobile[3 * i];
        cm[1] += mobile[3 * i + 1];
        cm[2] += mobile[3 * i + 2];
        ct[0] += target[3 * i];
        ct[1] += target[3 * i + 1];
        ct[2] += target[3 * i + 2];
    }
    for d in 0..3 {
        cm[d] *= inv_m;
        ct[d] *= inv_m;
    }

    // Covariance S = sum_k p_k q_k^T (mobile x target) and sum of squared norms.
    let mut s = [[0.0_f64; 3]; 3];
    let mut norm_sum = 0.0_f64;
    for &i in indices {
        let p = [
            mobile[3 * i] - cm[0],
            mobile[3 * i + 1] - cm[1],
            mobile[3 * i + 2] - cm[2],
        ];
        let q = [
            target[3 * i] - ct[0],
            target[3 * i + 1] - ct[1],
            target[3 * i + 2] - ct[2],
        ];
        norm_sum += v3_dot(p, p) + v3_dot(q, q);
        for r in 0..3 {
            for c in 0..3 {
                s[r][c] += p[r] * q[c];
            }
        }
    }

    let sxx = s[0][0];
    let sxy = s[0][1];
    let sxz = s[0][2];
    let syx = s[1][0];
    let syy = s[1][1];
    let syz = s[1][2];
    let szx = s[2][0];
    let szy = s[2][1];
    let szz = s[2][2];

    // Horn (1987) symmetric 4x4 quaternion matrix N.
    let n_mat = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];

    let (_lambda_max, q_best) = jacobi_max_eigen_4x4(n_mat);
    let rot = quaternion_to_rot3(q_best);
    // Compute RMSD directly from rotated coordinates to avoid catastrophic cancellation
    // when two conformers are nearly identical (rigid rotation -> ~1e-15 Å).
    let mut sq_err = 0.0_f64;
    for &i in indices {
        let p = [
            mobile[3 * i] - cm[0],
            mobile[3 * i + 1] - cm[1],
            mobile[3 * i + 2] - cm[2],
        ];
        let q = [
            target[3 * i] - ct[0],
            target[3 * i + 1] - ct[1],
            target[3 * i + 2] - ct[2],
        ];
        let rx = rot[0][0] * p[0] + rot[0][1] * p[1] + rot[0][2] * p[2] - q[0];
        let ry = rot[1][0] * p[0] + rot[1][1] * p[1] + rot[1][2] * p[2] - q[1];
        let rz = rot[2][0] * p[0] + rot[2][1] * p[1] + rot[2][2] * p[2] - q[2];
        sq_err += rx * rx + ry * ry + rz * rz;
    }
    let _ = norm_sum;
    let rmsd = (sq_err * inv_m).sqrt();
    (rmsd, rot, cm, ct)
}

/// Exact symmetric 4×4 Jacobi eigensolver returning `(max_eigenvalue, unit_eigenvector)`.
fn jacobi_max_eigen_4x4(mut a: [[f64; 4]; 4]) -> (f64, [f64; 4]) {
    let mut v = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];

    for _ in 0..32 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = 0.0_f64;
        for (i, row) in a.iter().enumerate() {
            for (j, &entry) in row.iter().enumerate().skip(i + 1) {
                let val = entry.abs();
                if val > max_off {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off < 1e-14 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let phi = 0.5 * (2.0 * apq).atan2(aqq - app);
        let c = phi.cos();
        let s = phi.sin();

        // Update matrix A = J^T A J.
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        #[allow(clippy::needless_range_loop)]
        for k in 0..4 {
            if k != p && k != q {
                let akp = a[k][p];
                let akq = a[k][q];
                a[k][p] = c * akp - s * akq;
                a[p][k] = a[k][p];
                a[k][q] = s * akp + c * akq;
                a[q][k] = a[k][q];
            }
        }
        for row in &mut v {
            let vrp = row[p];
            let vrq = row[q];
            row[p] = c * vrp - s * vrq;
            row[q] = s * vrp + c * vrq;
        }
    }

    let mut best = 0usize;
    for i in 1..4 {
        if a[i][i] > a[best][best] {
            best = i;
        }
    }
    let mut quat = [v[0][best], v[1][best], v[2][best], v[3][best]];
    let norm = (quat[0] * quat[0] + quat[1] * quat[1] + quat[2] * quat[2] + quat[3] * quat[3])
        .sqrt()
        .max(1e-18);
    for x in &mut quat {
        *x /= norm;
    }
    (a[best][best], quat)
}

#[inline]
fn quaternion_to_rot3(q: [f64; 4]) -> [[f64; 3]; 3] {
    let [q0, qx, qy, qz] = q;
    [
        [
            q0 * q0 + qx * qx - qy * qy - qz * qz,
            2.0 * (qx * qy - q0 * qz),
            2.0 * (qx * qz + q0 * qy),
        ],
        [
            2.0 * (qy * qx + q0 * qz),
            q0 * q0 - qx * qx + qy * qy - qz * qz,
            2.0 * (qy * qz - q0 * qx),
        ],
        [
            2.0 * (qz * qx - q0 * qy),
            2.0 * (qz * qy + q0 * qx),
            q0 * q0 - qx * qx - qy * qy + qz * qz,
        ],
    ]
}

// ============================================================================
// 13. Vector Algebra Utilities
// ============================================================================

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[inline]
fn v3_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn v3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn v3_scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn v3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn v3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn v3_norm(a: [f64; 3]) -> f64 {
    v3_dot(a, a).sqrt()
}

// ============================================================================
// 14. Unit & Validation Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem_analyt::conformer_shifts::{
        compute_dihedral_deg, compute_ensemble_noe_contacts, predict_conformer_ensemble_shifts,
        EnsembleShiftConfig,
    };

    fn dist(c: &Conformer3D, i: usize, j: usize) -> f64 {
        v3_norm(v3_sub(
            c.atoms[i].coords_angstrom,
            c.atoms[j].coords_angstrom,
        ))
    }

    fn plane_rmsd(pts: &[[f64; 3]]) -> f64 {
        let m = pts.len() as f64;
        let mut cen = [0.0; 3];
        for p in pts {
            cen[0] += p[0] / m;
            cen[1] += p[1] / m;
            cen[2] += p[2] / m;
        }
        // Best plane normal via Newell's method on ordered ring perimeter.
        let mut nrm = [0.0; 3];
        for i in 0..pts.len() {
            let a = pts[i];
            let b = pts[(i + 1) % pts.len()];
            nrm[0] += (a[1] - b[1]) * (a[2] + b[2]);
            nrm[1] += (a[2] - b[2]) * (a[0] + b[0]);
            nrm[2] += (a[0] - b[0]) * (a[1] + b[1]);
        }
        let len = v3_norm(nrm);
        if len < 1e-12 {
            return 0.0;
        }
        let u = v3_scale(nrm, 1.0 / len);
        let sq_sum: f64 = pts
            .iter()
            .map(|&p| {
                let d = v3_dot(v3_sub(p, cen), u);
                d * d
            })
            .sum();
        (sq_sum / m).sqrt()
    }

    fn min_nonbonded_in_conf(mol: &AnalytMol, conf: &Conformer3D) -> f64 {
        let em = build_expanded_mol(mol).unwrap();
        let mut coords = vec![0.0; conf.atoms.len() * 3];
        for (i, a) in conf.atoms.iter().enumerate() {
            coords[3 * i] = a.coords_angstrom[0];
            coords[3 * i + 1] = a.coords_angstrom[1];
            coords[3 * i + 2] = a.coords_angstrom[2];
        }
        min_nonbonded_dist(&em, &coords)
    }

    #[test]
    fn bond_length_accuracy_diverse_panel() {
        let panel = [
            ("ethane", "CC"),
            ("ethene", "C=C"),
            ("ethyne", "C#C"),
            ("benzene", "c1ccccc1"),
            ("ethanol", "CCO"),
            ("acetic_acid", "CC(=O)O"),
            ("acetone", "CC(=O)C"),
            ("nma", "CC(=O)NC"),
            ("fluorobenzene", "Fc1ccccc1"),
            ("trimethylphosphine", "CP(C)C"),
            ("tetramethylsilane", "C[Si](C)(C)C"),
            ("chlorobenzene", "Clc1ccccc1"),
            ("pyridine", "c1ccncc1"),
            ("indole", "c1ccc2[nH]ccc2c1"),
            ("caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
        ];
        let cfg = ConformerGenConfig {
            n_conformers: 2,
            max_attempts: 8,
            seed: 42,
            ..Default::default()
        };
        let mut worst_err = 0.0_f64;
        for (name, smi) in panel {
            let (mol, res) = generate_conformers_from_smiles(smi, &cfg)
                .unwrap_or_else(|e| panic!("{name} ({smi}) failed: {e}"));
            let em = build_expanded_mol(&mol).unwrap();
            let conf = &res.ensemble.conformers[0];
            for b in &em.bonds {
                let d = dist(conf, b.a, b.b);
                let err = (d - b.r0).abs();
                worst_err = worst_err.max(err);
                assert!(
                    err <= 0.03,
                    "{name}: bond {}-{} ({}-{}) len={d:.4}, expected={:.4}, err={err:.4}",
                    em.elements[b.a],
                    em.elements[b.b],
                    b.a,
                    b.b,
                    b.r0
                );
            }
        }
        eprintln!("bond_length worst_err = {worst_err:.4} Å");
        assert!(worst_err <= 0.03);
    }

    #[test]
    fn aromatic_ring_planarity_under_0_02a() {
        let panel = [
            ("benzene", "c1ccccc1"),
            ("naphthalene", "c1ccc2ccccc2c1"),
            ("indole", "c1ccc2[nH]ccc2c1"),
            ("caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
        ];
        let cfg = ConformerGenConfig {
            n_conformers: 4,
            max_attempts: 12,
            seed: 7,
            ..Default::default()
        };
        for (name, smi) in panel {
            let (_, res) = generate_conformers_from_smiles(smi, &cfg)
                .unwrap_or_else(|e| panic!("{name} failed: {e}"));
            let conf = &res.ensemble.conformers[0];
            assert!(
                !conf.aromatic_rings.is_empty(),
                "{name} should have populated AromaticRing3D entries"
            );
            for (ri, ring) in conf.aromatic_rings.iter().enumerate() {
                let rmsd = plane_rmsd(&ring.vertices);
                eprintln!("{name} ring {ri} planarity RMSD = {rmsd:.5} Å");
                assert!(
                    rmsd < 0.02,
                    "{name} ring {ri} planarity RMSD = {rmsd:.5} Å (>= 0.02 Å)"
                );
            }
        }
    }

    #[test]
    fn cyclohexane_converges_to_chair() {
        let cfg = ConformerGenConfig {
            n_conformers: 4,
            max_attempts: 24,
            seed: 123,
            ..Default::default()
        };
        let (_, res) = generate_conformers_from_smiles("C1CCCCC1", &cfg).unwrap();
        let conf = &res.ensemble.conformers[0];
        let mut torsions = Vec::with_capacity(6);
        for i in 0..6 {
            let d = compute_dihedral_deg(
                conf.atoms[i].coords_angstrom,
                conf.atoms[(i + 1) % 6].coords_angstrom,
                conf.atoms[(i + 2) % 6].coords_angstrom,
                conf.atoms[(i + 3) % 6].coords_angstrom,
            )
            .unwrap();
            torsions.push(d);
        }
        eprintln!("cyclohexane chair torsions (deg) = {torsions:.2?}");
        for (i, &t) in torsions.iter().enumerate() {
            assert!(
                (45.0..=65.0).contains(&t.abs()),
                "cyclohexane torsion {i} = {t:.2}° outside chair range [45°, 65°]; all={torsions:?}"
            );
            let next = torsions[(i + 1) % 6];
            assert!(
                t * next < 0.0,
                "cyclohexane torsions must alternate signs: {torsions:?}"
            );
        }
    }

    #[test]
    fn double_bond_ez_butene_and_stilbene() {
        let cfg = ConformerGenConfig {
            n_conformers: 4,
            max_attempts: 16,
            seed: 11,
            ..Default::default()
        };

        // (E)-2-butene: C/C=C/C
        let (_, e_but) = generate_conformers_from_smiles("C/C=C/C", &cfg).unwrap();
        for conf in &e_but.ensemble.conformers {
            let d = compute_dihedral_deg(
                conf.atoms[0].coords_angstrom,
                conf.atoms[1].coords_angstrom,
                conf.atoms[2].coords_angstrom,
                conf.atoms[3].coords_angstrom,
            )
            .unwrap();
            assert!(d.abs() > 165.0, "(E)-2-butene dihedral={d:.2}°");
        }

        // (Z)-2-butene: C/C=C\C
        let (_, z_but) = generate_conformers_from_smiles("C/C=C\\C", &cfg).unwrap();
        for conf in &z_but.ensemble.conformers {
            let d = compute_dihedral_deg(
                conf.atoms[0].coords_angstrom,
                conf.atoms[1].coords_angstrom,
                conf.atoms[2].coords_angstrom,
                conf.atoms[3].coords_angstrom,
            )
            .unwrap();
            assert!(d.abs() < 15.0, "(Z)-2-butene dihedral={d:.2}°");
        }

        // (E)-stilbene: c1ccccc1/C=C/c2ccccc2
        let (e_mol, e_stil) =
            generate_conformers_from_smiles("c1ccccc1/C=C/c2ccccc2", &cfg).unwrap();
        let e_em = build_expanded_mol(&e_mol).unwrap();
        assert_eq!(e_em.ez_bonds.len(), 1);
        let ez_e = &e_em.ez_bonds[0];
        for (ci, conf) in e_stil.ensemble.conformers.iter().enumerate() {
            let d = compute_dihedral_deg(
                conf.atoms[ez_e.u_ref].coords_angstrom,
                conf.atoms[ez_e.u].coords_angstrom,
                conf.atoms[ez_e.v].coords_angstrom,
                conf.atoms[ez_e.v_ref].coords_angstrom,
            )
            .unwrap();
            eprintln!(
                "  (E)-stilbene conf {ci}: E={:.3}, dihedral={d:.2}°, gnorm={:.3}",
                conf.energy_kcal_mol,
                {
                    let mut x = vec![0.0; conf.atoms.len() * 3];
                    for (ai, a) in conf.atoms.iter().enumerate() {
                        x[3 * ai] = a.coords_angstrom[0];
                        x[3 * ai + 1] = a.coords_angstrom[1];
                        x[3 * ai + 2] = a.coords_angstrom[2];
                    }
                    let mut g = vec![0.0; x.len()];
                    eval_stage2(&e_em, &x, &mut g, 350.0, 1.0, true);
                    dot(&g, &g).sqrt()
                }
            );
            assert!(d.abs() > 165.0, "(E)-stilbene dihedral={d:.2}°");
        }

        // (Z)-stilbene: c1ccccc1/C=C\c2ccccc2
        let (z_mol, z_stil) =
            generate_conformers_from_smiles("c1ccccc1/C=C\\c2ccccc2", &cfg).unwrap();
        let z_em = build_expanded_mol(&z_mol).unwrap();
        assert_eq!(z_em.ez_bonds.len(), 1);
        let ez_z = &z_em.ez_bonds[0];
        eprintln!(
            "E/Z dihedrals: (E)-butene={:.2}°, (Z)-butene={:.2}°, (E)-stilbene={:.2}°, (Z)-stilbene={:.2}°",
            compute_dihedral_deg(
                e_but.ensemble.conformers[0].atoms[0].coords_angstrom,
                e_but.ensemble.conformers[0].atoms[1].coords_angstrom,
                e_but.ensemble.conformers[0].atoms[2].coords_angstrom,
                e_but.ensemble.conformers[0].atoms[3].coords_angstrom,
            )
            .unwrap(),
            compute_dihedral_deg(
                z_but.ensemble.conformers[0].atoms[0].coords_angstrom,
                z_but.ensemble.conformers[0].atoms[1].coords_angstrom,
                z_but.ensemble.conformers[0].atoms[2].coords_angstrom,
                z_but.ensemble.conformers[0].atoms[3].coords_angstrom,
            )
            .unwrap(),
            compute_dihedral_deg(
                e_stil.ensemble.conformers[0].atoms[ez_e.u_ref].coords_angstrom,
                e_stil.ensemble.conformers[0].atoms[ez_e.u].coords_angstrom,
                e_stil.ensemble.conformers[0].atoms[ez_e.v].coords_angstrom,
                e_stil.ensemble.conformers[0].atoms[ez_e.v_ref].coords_angstrom,
            )
            .unwrap(),
            compute_dihedral_deg(
                z_stil.ensemble.conformers[0].atoms[ez_z.u_ref].coords_angstrom,
                z_stil.ensemble.conformers[0].atoms[ez_z.u].coords_angstrom,
                z_stil.ensemble.conformers[0].atoms[ez_z.v].coords_angstrom,
                z_stil.ensemble.conformers[0].atoms[ez_z.v_ref].coords_angstrom,
            )
            .unwrap(),
        );
        for conf in &z_stil.ensemble.conformers {
            let d = compute_dihedral_deg(
                conf.atoms[ez_z.u_ref].coords_angstrom,
                conf.atoms[ez_z.u].coords_angstrom,
                conf.atoms[ez_z.v].coords_angstrom,
                conf.atoms[ez_z.v_ref].coords_angstrom,
            )
            .unwrap();
            assert!(d.abs() < 15.0, "(Z)-stilbene dihedral={d:.2}°");
        }
    }

    #[test]
    fn chirality_preserved_alanine_and_ibuprofen() {
        let cfg = ConformerGenConfig {
            n_conformers: 8,
            max_attempts: 24,
            seed: 99,
            ..Default::default()
        };
        let pairs = [
            ("ala_s", "C[C@H](N)C(=O)O", "ala_r", "C[C@@H](N)C(=O)O"),
            (
                "ibu_s",
                "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1",
                "ibu_r",
                "CC(C)Cc1ccc([C@H](C)C(=O)O)cc1",
            ),
        ];

        for (n1, s1, n2, s2) in pairs {
            let (m1, r1) = generate_conformers_from_smiles(s1, &cfg).unwrap();
            let (m2, r2) = generate_conformers_from_smiles(s2, &cfg).unwrap();
            let em1 = build_expanded_mol(&m1).unwrap();
            let em2 = build_expanded_mol(&m2).unwrap();
            assert_eq!(em1.chirals.len(), 1, "{n1} chiral count");
            assert_eq!(em2.chirals.len(), 1, "{n2} chiral count");
            let c1 = &em1.chirals[0];
            let c2 = &em2.chirals[0];
            assert!(
                c1.target_sign * c2.target_sign < 0.0,
                "{n1} and {n2} must have opposite chiral target signs"
            );

            for conf in &r1.ensemble.conformers {
                let [p0, p1, p2, p3] = c1.nbs;
                let vol = v3_dot(
                    v3_cross(
                        v3_sub(
                            conf.atoms[p2].coords_angstrom,
                            conf.atoms[p1].coords_angstrom,
                        ),
                        v3_sub(
                            conf.atoms[p3].coords_angstrom,
                            conf.atoms[p1].coords_angstrom,
                        ),
                    ),
                    v3_sub(
                        conf.atoms[p0].coords_angstrom,
                        conf.atoms[p1].coords_angstrom,
                    ),
                );
                assert!(vol * c1.target_sign > 0.2, "{n1} inverted volume={vol:.3}");
            }
            for conf in &r2.ensemble.conformers {
                let [p0, p1, p2, p3] = c2.nbs;
                let vol = v3_dot(
                    v3_cross(
                        v3_sub(
                            conf.atoms[p2].coords_angstrom,
                            conf.atoms[p1].coords_angstrom,
                        ),
                        v3_sub(
                            conf.atoms[p3].coords_angstrom,
                            conf.atoms[p1].coords_angstrom,
                        ),
                    ),
                    v3_sub(
                        conf.atoms[p0].coords_angstrom,
                        conf.atoms[p1].coords_angstrom,
                    ),
                );
                assert!(vol * c2.target_sign > 0.2, "{n2} inverted volume={vol:.3}");
            }
        }
    }

    #[test]
    fn diastereomers_and_bridged_terpene_valid_clash_free() {
        let cfg = ConformerGenConfig {
            n_conformers: 6,
            max_attempts: 24,
            seed: 2025,
            ..Default::default()
        };

        // trans vs cis 1,4-dimethylcyclohexane:
        // In SMILES traversal order, C[C@H]1CC[C@H](C)CC1 is trans (diequatorial ~5.8 Å)
        // and C[C@H]1CC[C@@H](C)CC1 is cis (axial-equatorial ~5.1 Å).
        let (trans_m, trans_r) =
            generate_conformers_from_smiles("C[C@H]1CC[C@H](C)CC1", &cfg).unwrap();
        let (cis_m, cis_r) =
            generate_conformers_from_smiles("C[C@H]1CC[C@@H](C)CC1", &cfg).unwrap();

        let cis_min_d = min_nonbonded_in_conf(&cis_m, &cis_r.ensemble.conformers[0]);
        let trans_min_d = min_nonbonded_in_conf(&trans_m, &trans_r.ensemble.conformers[0]);
        assert!(cis_min_d > 1.2, "cis clash: {cis_min_d:.3}");
        assert!(trans_min_d > 1.2, "trans clash: {trans_min_d:.3}");

        // Methyl-to-methyl distance distinguishes trans (dieq) vs cis (ax-eq) chairs.
        let cis_me_d = dist(&cis_r.ensemble.conformers[0], 0, 5);
        let trans_me_d = dist(&trans_r.ensemble.conformers[0], 0, 5);
        assert!(
            trans_me_d > cis_me_d + 0.2,
            "trans ({trans_me_d:.2} Å) should be farther apart than cis ({cis_me_d:.2} Å)"
        );

        // Strained bridged ent-kaurane-like tetracyclic carboxylic acid with exocyclic alkene & carbonyl.
        let ent_kaurane_smi = "C=C1C[C@@]23CC[C@H]4[C@](C)(CCC[C@@]4(C)C(=O)O)[C@H]2CC[C@H]1C3";
        let (k_mol, k_res) = generate_conformers_from_smiles(ent_kaurane_smi, &cfg).unwrap();
        assert!(!k_res.ensemble.conformers.is_empty());
        let k_conf = &k_res.ensemble.conformers[0];
        let k_min_d = min_nonbonded_in_conf(&k_mol, k_conf);
        eprintln!(
            "diastereomers: cis_me_d={cis_me_d:.3} Å (min_nb={cis_min_d:.3}), trans_me_d={trans_me_d:.3} Å (min_nb={trans_min_d:.3}), ent-kaurane min_nb={k_min_d:.3} Å"
        );
        assert!(k_min_d > 1.2, "ent-kaurane min nonbonded={k_min_d:.3} Å");
        assert!(
            k_conf
                .anisotropic_groups
                .iter()
                .any(|g| g.kind == AnisotropicGroupKind::Carbonyl),
            "expected populated carbonyl AnisotropicGroup3D"
        );
        assert!(
            k_conf
                .anisotropic_groups
                .iter()
                .any(|g| g.kind == AnisotropicGroupKind::Alkene),
            "expected populated alkene AnisotropicGroup3D"
        );
    }

    #[test]
    fn determinism_and_ibuprofen_latency() {
        let smi = "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1";
        let cfg = ConformerGenConfig {
            n_conformers: 8,
            max_attempts: 24,
            seed: 314159,
            ..Default::default()
        };
        let (_, r1) = generate_conformers_from_smiles(smi, &cfg).unwrap();
        let mut r2_opt = None;
        let mut elapsed_ms = f64::INFINITY;
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            let (_, r_run) = generate_conformers_from_smiles(smi, &cfg).unwrap();
            elapsed_ms = elapsed_ms.min(t0.elapsed().as_secs_f64() * 1000.0);
            r2_opt = Some(r_run);
        }
        let r2 = r2_opt.unwrap();

        assert_eq!(r1.ensemble.conformers.len(), r2.ensemble.conformers.len());
        for (c1, c2) in r1
            .ensemble
            .conformers
            .iter()
            .zip(r2.ensemble.conformers.iter())
        {
            assert_eq!(c1.energy_kcal_mol.to_bits(), c2.energy_kcal_mol.to_bits());
            for (a1, a2) in c1.atoms.iter().zip(c2.atoms.iter()) {
                for d in 0..3 {
                    assert_eq!(
                        a1.coords_angstrom[d].to_bits(),
                        a2.coords_angstrom[d].to_bits()
                    );
                }
            }
        }
        eprintln!(
            "ibuprofen 8-conf latency: {elapsed_ms:.2} ms (kept={}, converged={}, pruned={})",
            r2.ensemble.conformers.len(),
            r2.converged_count,
            r2.pruned_duplicates
        );
        #[cfg(not(debug_assertions))]
        assert!(
            elapsed_ms < 500.0,
            "ibuprofen 8-conf took {elapsed_ms:.2} ms (budget < 500 ms)"
        );
    }

    #[test]
    fn integration_with_conformer_shifts_and_io_formats() {
        let cfg = ConformerGenConfig {
            n_conformers: 4,
            max_attempts: 12,
            seed: 77,
            ..Default::default()
        };
        let (_, res) =
            generate_conformers_from_smiles("CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1", &cfg).unwrap();
        let n_atoms = res.ensemble.conformers[0].atoms.len();
        let base_shifts: Vec<f64> = res.ensemble.conformers[0]
            .atoms
            .iter()
            .map(|a| {
                if a.is_hydrogen() {
                    2.5
                } else if a.is_carbon() {
                    40.0
                } else {
                    0.0
                }
            })
            .collect();
        let pred = predict_conformer_ensemble_shifts(
            &res.ensemble,
            &base_shifts,
            &EnsembleShiftConfig::default(),
            None,
        )
        .unwrap();
        assert_eq!(pred.atom_shifts.len(), n_atoms);
        for s in &pred.atom_shifts {
            assert!(s.mean_shift_ppm.is_finite());
        }
        let noes =
            compute_ensemble_noe_contacts(&res.ensemble, DEFAULT_TEMPERATURE_K, 4.5).unwrap();
        assert!(!noes.is_empty(), "expected interproton NOE contacts");

        // Validate SDF and XYZ outputs.
        let conf = &res.ensemble.conformers[0];
        let sdf = conformer_to_sdf_block("ibuprofen", conf);
        assert!(sdf.starts_with("ibuprofen\n"));
        assert!(sdf.contains("V2000"));
        assert!(sdf.contains("M  END"));
        assert!(sdf.trim_end().ends_with("$$$$"));

        let xyz = conformer_to_xyz(conf);
        let lines: Vec<&str> = xyz.lines().collect();
        assert_eq!(lines[0].trim(), n_atoms.to_string());
        assert_eq!(lines.len(), n_atoms + 2);
    }

    #[test]
    fn kabsch_rmsd_zero_for_rigid_rotation() {
        let cfg = ConformerGenConfig {
            n_conformers: 1,
            max_attempts: 4,
            seed: 5,
            ..Default::default()
        };
        let (_, res) = generate_conformers_from_smiles("CC(=O)Nc1ccccc1", &cfg).unwrap();
        let a = res.ensemble.conformers[0].clone();
        let mut b = a.clone();
        let th = 1.23_f64;
        let (s, c) = th.sin_cos();
        for atom in &mut b.atoms {
            let [x, y, z] = atom.coords_angstrom;
            atom.coords_angstrom = [c * x - s * y + 3.7, s * x + c * y - 1.2, z + 5.4];
        }
        let rmsd = kabsch_rmsd_heavy(&a, &b, &res.heavy_to_3d);
        assert!(rmsd < 1e-10, "rigid rotation RMSD should be ~0, got {rmsd}");
    }

    #[test]
    fn stage2_analytic_gradient_matches_finite_diff() {
        let mol = AnalytMol::from_smiles("C[C@H](N)C(=O)O").unwrap();
        let em = build_expanded_mol(&mol).unwrap();
        let mut rng = SplitMix64::new(42);
        let c4 = sample_and_embed_4d(&em, &mut rng, 0);
        let mut x = vec![0.0_f64; 3 * em.n_total];
        for i in 0..em.n_total {
            x[3 * i] = c4[4 * i] + 0.08 * rng.next_signed();
            x[3 * i + 1] = c4[4 * i + 1] + 0.08 * rng.next_signed();
            x[3 * i + 2] = c4[4 * i + 2] + 0.08 * rng.next_signed();
        }
        let mut g = vec![0.0_f64; x.len()];
        let _ = eval_stage2(&em, &x, &mut g, 200.0, 1.0, true);
        let eps = 1e-6;
        let mut g_dummy = vec![0.0_f64; x.len()];
        let mut max_rel_err = 0.0_f64;
        for idx in 0..x.len() {
            let orig = x[idx];
            x[idx] = orig + eps;
            let ep = eval_stage2(&em, &x, &mut g_dummy, 200.0, 1.0, true);
            x[idx] = orig - eps;
            let em_val = eval_stage2(&em, &x, &mut g_dummy, 200.0, 1.0, true);
            x[idx] = orig;
            let fd = (ep - em_val) / (2.0 * eps);
            let denom = g[idx].abs().max(fd.abs()).max(1.0);
            let rel = (g[idx] - fd).abs() / denom;
            max_rel_err = max_rel_err.max(rel);
        }
        eprintln!("stage2 analytic gradient max_rel_err = {max_rel_err:.2e}");
        assert!(
            max_rel_err < 1e-4,
            "gradient mismatch: max_rel_err={max_rel_err:.2e}"
        );
    }

    #[test]
    fn h3_physical_energies_and_h4_flexible_diversity() {
        // Also check Stage 2 gradient on ibuprofen (with smooth LJ taper, aromatics, sp3 torsions, chirality).
        {
            let mol = AnalytMol::from_smiles("CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1").unwrap();
            let em = build_expanded_mol(&mol).unwrap();
            let mut rng = SplitMix64::new(7);
            let c4 = sample_and_embed_4d(&em, &mut rng, 0);
            let mut x = vec![0.0; 3 * em.n_total];
            for i in 0..em.n_total {
                x[3 * i] = c4[4 * i] + 0.05 * rng.next_signed();
                x[3 * i + 1] = c4[4 * i + 1] + 0.05 * rng.next_signed();
                x[3 * i + 2] = c4[4 * i + 2] + 0.05 * rng.next_signed();
            }
            let mut g = vec![0.0; x.len()];
            let _ = eval_stage2(&em, &x, &mut g, 350.0, 1.0, true);
            let eps = 1e-6;
            let mut gd = vec![0.0; x.len()];
            let mut max_rel = 0.0_f64;
            let mut worst_atom = 0usize;
            for idx in 0..x.len() {
                let o = x[idx];
                x[idx] = o + eps;
                let ep = eval_stage2(&em, &x, &mut gd, 350.0, 1.0, true);
                x[idx] = o - eps;
                let emv = eval_stage2(&em, &x, &mut gd, 350.0, 1.0, true);
                x[idx] = o;
                let fd = (ep - emv) / (2.0 * eps);
                let rel = (g[idx] - fd).abs() / g[idx].abs().max(fd.abs()).max(1.0);
                if rel > max_rel {
                    max_rel = rel;
                    worst_atom = idx / 3;
                }
            }
            eprintln!(
                "ibuprofen stage2 grad max_rel_err = {max_rel:.2e} (atom {worst_atom} {})",
                em.elements[worst_atom]
            );
            assert!(max_rel < 1e-4, "ibuprofen gradient mismatch: {max_rel:.2e}");
        }
        let eval_fixed_dihedral_min = |smi: &str,
                                       i: usize,
                                       j: usize,
                                       k: usize,
                                       l: usize,
                                       target_deg: f64|
         -> (f64, f64, f64) {
            let mol = AnalytMol::from_smiles(smi).unwrap();
            let em = build_expanded_mol(&mol).unwrap();
            let n = em.n_total;
            let inv_sqrt_dim = 1.0 / ((3 * n) as f64).sqrt();
            let mut best_e = f64::INFINITY;
            let mut best_phi = f64::NAN;
            let mut best_rms = f64::INFINITY;
            for attempt in 0..16 {
                let mut rng = SplitMix64::new(42 + attempt as u64 * 17);
                let mut c4 = sample_and_embed_4d(&em, &mut rng, attempt);
                run_lbfgs_stage1(&em, &mut c4, 48, 0.5);
                run_lbfgs_stage1(&em, &mut c4, 48, 3.0);
                let mut x = vec![0.0; 3 * n];
                for a in 0..n {
                    x[3 * a] = c4[4 * a];
                    x[3 * a + 1] = c4[4 * a + 1];
                    x[3 * a + 2] = c4[4 * a + 2];
                }
                // Strongly drive to target dihedral, then release to local minimum.
                let t_rad = target_deg.to_radians();
                let _ = lbfgs_minimize(&mut x, 250, 12, 0.1, 1e-9, Some(5e-4), |xx, g| {
                    let mut e = eval_stage2(&em, xx, g, 0.0, 1.0, false);
                    let phi = dihedral_deg_slice(xx, i, j, k, l).to_radians();
                    let d = (phi - t_rad).sin();
                    let c = (phi - t_rad).cos();
                    let w = 200.0;
                    // E += w * (1 - cos(phi - t))
                    e += w * (1.0 - c);
                    let d_e_dphi = w * d;
                    let pi = [xx[3 * i], xx[3 * i + 1], xx[3 * i + 2]];
                    let pj = [xx[3 * j], xx[3 * j + 1], xx[3 * j + 2]];
                    let pk = [xx[3 * k], xx[3 * k + 1], xx[3 * k + 2]];
                    let pl = [xx[3 * l], xx[3 * l + 1], xx[3 * l + 2]];
                    let b1 = v3_sub(pj, pi);
                    let b2 = v3_sub(pk, pj);
                    let b3 = v3_sub(pl, pk);
                    let c1 = v3_cross(b1, b2);
                    let c2 = v3_cross(b2, b3);
                    let c1_sq = v3_dot(c1, c1).max(1e-10);
                    let c2_sq = v3_dot(c2, c2).max(1e-10);
                    let b2_sq = v3_dot(b2, b2).max(1e-10);
                    let b2_len = b2_sq.sqrt();
                    let gi = v3_scale(c1, -d_e_dphi * b2_len / c1_sq);
                    let gl = v3_scale(c2, d_e_dphi * b2_len / c2_sq);
                    let f1 = -v3_dot(b1, b2) / b2_sq;
                    let f2 = -v3_dot(b3, b2) / b2_sq;
                    let gj = v3_add(v3_scale(gi, f1 - 1.0), v3_scale(gl, -f2));
                    let gk = v3_add(v3_scale(gl, f2 - 1.0), v3_scale(gi, -f1));
                    for dd in 0..3 {
                        g[3 * i + dd] += gi[dd];
                        g[3 * j + dd] += gj[dd];
                        g[3 * k + dd] += gk[dd];
                        g[3 * l + dd] += gl[dd];
                    }
                    e
                });
                let gnorm = run_lbfgs_stage2(&em, &mut x, 600, 0.0, 1.0);
                let rms = gnorm * inv_sqrt_dim;
                let phi = dihedral_deg_slice(&x, i, j, k, l);
                let mut diff = (phi - target_deg).abs();
                if diff > 180.0 {
                    diff = 360.0 - diff;
                }
                if diff < 35.0 {
                    let e = evaluate_ff_energy_only(&em, &x);
                    if e < best_e {
                        best_e = e;
                        best_phi = phi;
                        best_rms = rms;
                    }
                }
            }
            (best_e, best_phi, best_rms)
        };

        // 1. N-methylacetamide (CC(=O)NC): C0-C1(=O2)-N3-C4
        let (e_nma_trans, p_t, r_t) = eval_fixed_dihedral_min("CC(=O)NC", 0, 1, 3, 4, 180.0);
        let (e_nma_cis, p_c, r_c) = eval_fixed_dihedral_min("CC(=O)NC", 0, 1, 3, 4, 0.0);
        let d_nma = e_nma_cis - e_nma_trans;
        eprintln!("H3 NMA: cis-trans = {d_nma:+.3} kcal/mol (trans phi={p_t:.1}° rms={r_t:.4}, cis phi={p_c:.1}° rms={r_c:.4})");
        assert!(
            (2.0..=3.5).contains(&d_nma),
            "NMA cis-trans={d_nma:+.3} outside [2.0, 3.5]"
        );

        // 2. Methyl acetate (CC(=O)OC): O2=C1-O3-C4 (Z=0°, E=180°)
        let (e_ma_z, pz, rz) = eval_fixed_dihedral_min("CC(=O)OC", 2, 1, 3, 4, 0.0);
        let (e_ma_e, pe, re) = eval_fixed_dihedral_min("CC(=O)OC", 2, 1, 3, 4, 180.0);
        let d_ma = e_ma_e - e_ma_z;
        eprintln!("H3 Methyl acetate: E-Z = {d_ma:+.3} kcal/mol (Z phi={pz:.1}° rms={rz:.4}, E phi={pe:.1}° rms={re:.4})");
        assert!(
            (5.0..=9.0).contains(&d_ma),
            "Methyl acetate E-Z={d_ma:+.3} outside [5.0, 9.0]"
        );

        // 3. Butane (CCCC): C0-C1-C2-C3 (anti=180°, gauche=60°)
        let (e_but_anti, pa, ra) = eval_fixed_dihedral_min("CCCC", 0, 1, 2, 3, 180.0);
        let (e_but_gauche, pg, rg) = eval_fixed_dihedral_min("CCCC", 0, 1, 2, 3, 60.0);
        let d_but = e_but_gauche - e_but_anti;
        eprintln!("H3 Butane: gauche-anti = {d_but:+.3} kcal/mol (anti phi={pa:.1}° rms={ra:.4}, gauche phi={pg:.1}° rms={rg:.4})");
        assert!(
            (0.6..=1.2).contains(&d_but),
            "Butane gauche-anti={d_but:+.3} outside [0.6, 1.2]"
        );

        // 4. Cyclohexane chair convergence spread.
        let cfg_cy = ConformerGenConfig {
            n_conformers: 8,
            max_attempts: 24,
            seed: 42,
            rmsd_threshold_a: 0.0,
            energy_window_kcal_mol: 100.0,
            max_ff_iters: 600,
            ..Default::default()
        };
        let (cy_mol, cy_res) = generate_conformers_from_smiles("C1CCCCC1", &cfg_cy).unwrap();
        let cy_em = build_expanded_mol(&cy_mol).unwrap();
        let mut cy_es = Vec::new();
        for c in &cy_res.ensemble.conformers {
            let mut x = vec![0.0; c.atoms.len() * 3];
            for (ai, a) in c.atoms.iter().enumerate() {
                x[3 * ai] = a.coords_angstrom[0];
                x[3 * ai + 1] = a.coords_angstrom[1];
                x[3 * ai + 2] = a.coords_angstrom[2];
            }
            cy_es.push(evaluate_ff_energy_only(&cy_em, &x));
        }
        let cy_spread = cy_es.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            - cy_es.iter().copied().fold(f64::INFINITY, f64::min);
        eprintln!(
            "H3 Cyclohexane ({} confs, conv={}): spread={cy_spread:.5} kcal/mol, es={cy_es:.4?}",
            cy_es.len(),
            cy_res.converged_count
        );
        assert!(
            cy_spread < 0.02,
            "Cyclohexane chair spread={cy_spread:.5} >= 0.02"
        );

        // 5. Methylcyclohexane (CC1CCCCC1): axial vs equatorial using C0-C1-C2-C3 dihedral (ax~60°, eq~180°).
        let (e_mch_eq, peq, req) = eval_fixed_dihedral_min("CC1CCCCC1", 0, 1, 2, 3, 180.0);
        let (e_mch_ax, pax, rax) = eval_fixed_dihedral_min("CC1CCCCC1", 0, 1, 2, 3, 60.0);
        let d_mch = e_mch_ax - e_mch_eq;
        eprintln!("H3 Methylcyclohexane: ax-eq = {d_mch:+.3} kcal/mol (eq phi={peq:.1}° rms={req:.4}, ax phi={pax:.1}° rms={rax:.4})");
        assert!(
            (1.4..=2.0).contains(&d_mch),
            "Methylcyclohexane ax-eq={d_mch:+.3} outside [1.4, 2.0]"
        );

        // 6. t-Butylcyclohexane (CC(C)(C)C1CCCCC1): C0(tBu)-C1-C2-C3
        let (e_tbu_eq, tpeq, treq) = eval_fixed_dihedral_min("CC(C)(C)C1CCCCC1", 1, 4, 5, 6, 180.0);
        let (e_tbu_ax, tpax, trax) = eval_fixed_dihedral_min("CC(C)(C)C1CCCCC1", 1, 4, 5, 6, 60.0);
        let d_tbu = e_tbu_ax - e_tbu_eq;
        eprintln!("H3 t-Butylcyclohexane: ax-eq = {d_tbu:+.3} kcal/mol (eq phi={tpeq:.1}° rms={treq:.4}, ax phi={tpax:.1}° rms={trax:.4})");
        assert!(
            (4.0..=6.0).contains(&d_tbu),
            "t-Butylcyclohexane ax-eq={d_tbu:+.3} outside [4.0, 6.0]"
        );

        // H4 flexible panel
        let flex_panel = [
            ("icosane", "CCCCCCCCCCCCCCCCCCCC"),
            ("dodecane", "CCCCCCCCCCCC"),
            ("ibuprofen", "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1"),
            ("lidocaine", "CCN(CC)CC(=O)Nc1c(C)cccc1C"),
            ("atropine", "CN1C2CCC1CC(OC(=O)C(CO)c1ccccc1)C2"),
            (
                "quinine",
                "COc1ccc2nccc([C@@H](O)[C@H]3C[C@@H]4CCN3C[C@@H]4C=C)c2c1",
            ),
            (
                "penicillin_g",
                "CC1(C)S[C@@H]2[C@H](NC(=O)Cc3ccccc3)C(=O)N2[C@H]1C(=O)O",
            ),
            (
                "cholesterol",
                "CC(C)CCCC(C)[C@H]1CC[C@H]2[C@@H]3CC=C4C[C@@H](O)CC[C@]4(C)[C@H]3CC[C@]12C",
            ),
        ];
        let cfg_flex = ConformerGenConfig::default();
        for (name, smi) in flex_panel {
            let (m, res) = generate_conformers_from_smiles(smi, &cfg_flex)
                .unwrap_or_else(|e| panic!("{name} failed: {e}"));
            let em = build_expanded_mol(&m).unwrap();
            let c0 = &res.ensemble.conformers[0];
            let mut x = vec![0.0; c0.atoms.len() * 3];
            for (ai, a) in c0.atoms.iter().enumerate() {
                x[3 * ai] = a.coords_angstrom[0];
                x[3 * ai + 1] = a.coords_angstrom[1];
                x[3 * ai + 2] = a.coords_angstrom[2];
            }
            let e0 = evaluate_ff_energy_only(&em, &x);
            let mut g0 = vec![0.0; x.len()];
            let _ = eval_stage2(&em, &x, &mut g0, 350.0, 1.0, true);
            let rms0 = dot(&g0, &g0).sqrt() / (x.len() as f64).sqrt();
            eprintln!(
                "H4 {name:14}: kept={}/{}, conv={}, e0={e0:.2} kcal/mol, rms0={rms0:.4}",
                res.ensemble.conformers.len(),
                cfg_flex.n_conformers,
                res.converged_count
            );
            assert!(e0 < 120.0, "{name} blew up to e0={e0:.2} kcal/mol");
        }
    }

    #[test]
    fn h1_h2_stereo_24_molecules_smiles_2d_3d_multiseed() {
        let smiles_panel = [
            // Chiral amino acids, natural products & drugs (10)
            ("l_alanine", "C[C@H](N)C(=O)O"),
            ("d_alanine", "C[C@@H](N)C(=O)O"),
            ("s_ibuprofen", "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1"),
            ("r_ibuprofen", "CC(C)Cc1ccc([C@H](C)C(=O)O)cc1"),
            ("l_serine", "N[C@@H](CO)C(=O)O"),
            ("l_proline", "O=C(O)[C@@H]1CCCN1"),
            ("l_valine", "CC(C)[C@H](N)C(=O)O"),
            ("ephedrine", "C[C@@H](NC)[C@H](O)c1ccccc1"),
            ("camphor", "CC1(C)[C@@H]2CC[C@@]1(C)C(=O)C2"),
            (
                "cholesterol",
                "CC(C)CCCC(C)[C@H]1CC[C@H]2[C@@H]3CC=C4C[C@@H](O)CC[C@]4(C)[C@H]3CC[C@]12C",
            ),
            // E/Z alkenes (6)
            ("e_2_butene", "C/C=C/C"),
            ("z_2_butene", "C/C=C\\C"),
            ("e_stilbene", "c1ccccc1/C=C/c2ccccc2"),
            ("z_stilbene", "c1ccccc1/C=C\\c2ccccc2"),
            ("e_cinnamic_acid", "O=C(O)/C=C/c1ccccc1"),
            ("z_cinnamic_acid", "O=C(O)/C=C\\c1ccccc1"),
            // Tetrasubstituted alkenes (2)
            ("e_bromo_chloro_pentene", "C/C(Cl)=C(/Br)CC"),
            ("z_bromo_chloro_pentene", "C/C(Cl)=C(\\Br)CC"),
            // Oximes C=N-OH (4)
            ("e_acetaldoxime", "C/C=N\\O"),
            ("z_acetaldoxime", "C/C=N/O"),
            ("e_acetophenone_oxime", "C/C(=N\\O)c1ccccc1"),
            ("z_acetophenone_oxime", "C/C(=N/O)c1ccccc1"),
            // Sulfoxides & pyramidal phosphines (4)
            ("r_methyl_phenyl_sulfoxide", "C[S@@](=O)c1ccccc1"),
            ("s_methyl_phenyl_sulfoxide", "C[S@](=O)c1ccccc1"),
            ("r_ethyl_phenyl_sulfoxide", "CC[S@@](=O)c1ccccc1"),
            ("chiral_phosphine_cw", "C[P@@](CC)c1ccccc1"),
            ("chiral_phosphine_ccw", "C[P@](CC)c1ccccc1"),
        ];
        assert!(smiles_panel.len() >= 20);

        for seed in [1u64, 42, 99] {
            let cfg = ConformerGenConfig {
                n_conformers: 2,
                max_attempts: 16,
                seed,
                ..Default::default()
            };
            for (name, smi) in smiles_panel {
                let (mol, res) = generate_conformers_from_smiles(smi, &cfg)
                    .unwrap_or_else(|e| panic!("{name} (seed={seed}, {smi}) failed: {e}"));
                assert!(!res.ensemble.conformers.is_empty(), "{name} empty");
                let em = build_expanded_mol(&mol).unwrap();
                for conf in &res.ensemble.conformers {
                    let mut x = vec![0.0; conf.atoms.len() * 3];
                    for (ai, a) in conf.atoms.iter().enumerate() {
                        x[3 * ai] = a.coords_angstrom[0];
                        x[3 * ai + 1] = a.coords_angstrom[1];
                        x[3 * ai + 2] = a.coords_angstrom[2];
                    }
                    assert!(
                        verify_output_stereo_3d(&em, &x),
                        "{name} (seed={seed}) failed independent 3D stereo verification"
                    );
                }
            }
        }

        // Verify explicit 2D-style R/S and Cis/Trans tags (no SMILES @/@@ or /\ markers) use real CIP.
        let mut mol_2d_r = AnalytMol::from_smiles("CC(N)C(=O)O").unwrap();
        mol_2d_r.atoms[1].stereo_tag = AtomStereoTag::R;
        mol_2d_r.atoms[1].smiles_neighbor_order.clear();
        let mut mol_2d_s = mol_2d_r.clone();
        mol_2d_s.atoms[1].stereo_tag = AtomStereoTag::S;
        let cfg = ConformerGenConfig {
            n_conformers: 2,
            max_attempts: 12,
            seed: 42,
            ..Default::default()
        };
        let r_res = generate_conformers(&mol_2d_r, &cfg).unwrap();
        let s_res = generate_conformers(&mol_2d_s, &cfg).unwrap();
        assert!(!r_res.ensemble.is_empty() && !s_res.ensemble.is_empty());

        // Verify explicit 3D-style Cis/Trans on tetrasubstituted alkene.
        let mut mol_tet_z = AnalytMol::from_smiles("CC(Cl)=C(Br)CC").unwrap();
        for b in &mut mol_tet_z.bonds {
            if b.order == 2 {
                b.stereo = BondStereoTag::Cis;
            }
        }
        let mut mol_tet_e = mol_tet_z.clone();
        for b in &mut mol_tet_e.bonds {
            if b.order == 2 {
                b.stereo = BondStereoTag::Trans;
            }
        }
        let tz_res = generate_conformers(&mol_tet_z, &cfg).unwrap();
        let te_res = generate_conformers(&mol_tet_e, &cfg).unwrap();
        assert!(!tz_res.ensemble.is_empty() && !te_res.ensemble.is_empty());

        // H2: to_smiles() must preserve @/@@ on 3-coord chiral sulfoxides (never drop to CS(=O)c1ccccc1).
        let s_cw = AnalytMol::from_smiles("C[S@@](=O)c1ccccc1").unwrap();
        let s_ccw = AnalytMol::from_smiles("C[S@](=O)c1ccccc1").unwrap();
        let out_cw = s_cw.to_smiles();
        let out_ccw = s_ccw.to_smiles();
        assert!(out_cw.contains('@'), "sulfoxide @@ dropped: {out_cw}");
        assert!(out_ccw.contains('@'), "sulfoxide @ dropped: {out_ccw}");
        assert_ne!(out_cw, out_ccw, "sulfoxide enantiomers collapsed: {out_cw}");

        // H2: fail closed on unsupported stereo tag (tetrahedral tag on 2-coord alkyne carbon).
        let mut bad = AnalytMol::from_smiles("CC#CC").unwrap();
        bad.atoms[1].stereo_tag = AtomStereoTag::TetrahedralCw;
        assert!(
            generate_conformers(&bad, &cfg).is_err(),
            "expected Err for unsupported tetrahedral tag on 2-coord atom"
        );
        // Fail closed on unresolvable R/S CIP tie.
        let mut tie = AnalytMol::from_smiles("CC(C)(C)C").unwrap();
        tie.atoms[1].stereo_tag = AtomStereoTag::R;
        assert!(
            generate_conformers(&tie, &cfg).is_err(),
            "expected Err for R tag on achiral CIP-tied carbon"
        );
    }

    #[test]
    fn m3_m4_m7_isotopes_sdf_header_and_default_seed() {
        // M7: default seed must be 42.
        assert_eq!(ConformerGenConfig::default().seed, 42);

        // M3: isotope preservation in Atom3D, heavy_to_3d consistency with [2H]/[3H], and M  ISO lines.
        let cfg = ConformerGenConfig {
            n_conformers: 1,
            max_attempts: 8,
            seed: 42,
            ..Default::default()
        };
        let (d_mol, d_res) = generate_conformers_from_smiles("[2H]C([2H])([2H])CO", &cfg).unwrap();
        let conf = &d_res.ensemble.conformers[0];
        let d_count = conf.atoms.iter().filter(|a| a.isotope == Some(2)).count();
        assert_eq!(
            d_count, 3,
            "expected 3 deuterium atoms with isotope=Some(2)"
        );
        // heavy_to_3d includes [2H] so it matches nmr_gnn::try_extract_nmr_graph_features_t25_1.
        let g = crate::chem_analyt::nmr_gnn::try_extract_nmr_graph_features_t25_1(&d_mol, None)
            .unwrap();
        assert_eq!(d_res.heavy_to_3d.len(), g.num_atoms);

        let sdf = conformer_to_sdf_block("d3_ethanol", conf);
        // M4: header line 2 must have "3D" at exact 0-indexed columns 20..22.
        let line2 = sdf.lines().nth(1).unwrap();
        assert!(line2.len() >= 22, "SDF line 2 too short: {line2:?}");
        assert_eq!(
            &line2[20..22],
            "3D",
            "SDF line 2 cols 20..22 != '3D': {line2:?}"
        );
        // M3: V2000 M  ISO line emitted.
        assert!(
            sdf.contains("M  ISO  3"),
            "missing M  ISO line in SDF:\n{sdf}"
        );

        let (_, c13_res) = generate_conformers_from_smiles("[13C]C(=O)O", &cfg).unwrap();
        let c13_conf = &c13_res.ensemble.conformers[0];
        assert_eq!(
            c13_conf
                .atoms
                .iter()
                .filter(|a| a.isotope == Some(13))
                .count(),
            1
        );
        let c13_sdf = conformer_to_sdf_block("c13_acetic", c13_conf);
        assert!(
            c13_sdf.contains("M  ISO  1   1  13"),
            "missing C13 M  ISO:\n{c13_sdf}"
        );
    }

    fn twist_from_plane_deg(phi_deg: f64) -> f64 {
        let a = phi_deg.abs() % 180.0;
        a.min(180.0 - a)
    }

    fn n1_measure_dihedral(em: &ExpandedMol, conf: &Conformer3D, j: usize, k: usize) -> (f64, f64) {
        let mut adj_e: Vec<Vec<usize>> = vec![Vec::new(); em.n_total];
        for b in &em.bonds {
            adj_e[b.a].push(b.b);
            adj_e[b.b].push(b.a);
        }
        // Prefer heavy atom neighbors; fall back to H (e.g. phenol OH).
        let pick_nb = |center: usize, excl: usize| -> usize {
            adj_e[center]
                .iter()
                .copied()
                .filter(|&x| x != excl)
                .find(|&x| em.elements[x] != "H")
                .or_else(|| adj_e[center].iter().copied().find(|&x| x != excl))
                .unwrap()
        };
        let i = pick_nb(j, k);
        let l = pick_nb(k, j);
        let phi = compute_dihedral_deg(
            conf.atoms[i].coords_angstrom,
            conf.atoms[j].coords_angstrom,
            conf.atoms[k].coords_angstrom,
            conf.atoms[l].coords_angstrom,
        )
        .unwrap();
        (phi, twist_from_plane_deg(phi))
    }

    fn find_bond_by_pred<F: Fn(&ExpandedMol, usize, usize, &MolBond) -> bool>(
        em: &ExpandedMol,
        pred: F,
    ) -> (usize, usize) {
        for b in &em.bonds {
            if !b.aromatic && b.order == 1 && pred(em, b.a, b.b, b) {
                return (b.a, b.b);
            }
        }
        panic!("bond not found in molecule")
    }

    fn is_arom_idx(em: &ExpandedMol, idx: usize) -> bool {
        em.aromatic_rings.iter().any(|r| r.atoms.contains(&idx))
    }

    #[test]
    fn n1_conjugated_planar_torsions_and_ortho_controls() {
        let cfg = ConformerGenConfig {
            n_conformers: 8,
            max_attempts: 24,
            seed: 42,
            ..Default::default()
        };
        let mut failures: Vec<String> = Vec::new();

        let check_conj = |failures: &mut Vec<String>,
                          name: &str,
                          smi: &str,
                          target_pred: &dyn Fn(&ExpandedMol, usize, usize, &MolBond) -> bool,
                          min_twist: f64,
                          max_twist: f64| {
            let (mol, res) = generate_conformers_from_smiles(smi, &cfg)
                .unwrap_or_else(|e| panic!("{name} ({smi}) failed: {e}"));
            let em = build_expanded_mol(&mol).unwrap();
            let (j, k) = find_bond_by_pred(&em, target_pred);
            let conf = &res.ensemble.conformers[0];
            let (phi, twist) = n1_measure_dihedral(&em, conf, j, k);
            let ok = (min_twist..=max_twist).contains(&twist);
            eprintln!(
                "N1 {name:26} phi={phi:+7.2}° twist={twist:6.2}° (target [{min_twist:.0}°, {max_twist:.0}°]) kept={} {}",
                res.ensemble.conformers.len(),
                if ok { "OK" } else { "FAIL" }
            );
            if !ok {
                failures.push(format!(
                    "{name}: twist={twist:.2}° (phi={phi:.2}°) outside [{min_twist:.1}°, {max_twist:.1}°]"
                ));
            }
            (mol, em, conf.clone())
        };

        let ar_to = |el: &'static str| {
            move |em: &ExpandedMol, a: usize, b: usize, _bd: &MolBond| {
                (is_arom_idx(em, a) && !is_arom_idx(em, b) && em.elements[b] == el)
                    || (is_arom_idx(em, b) && !is_arom_idx(em, a) && em.elements[a] == el)
            }
        };
        let ar_ar = |em: &ExpandedMol, a: usize, b: usize, _bd: &MolBond| {
            is_arom_idx(em, a) && is_arom_idx(em, b)
        };
        let cc_o = |em: &ExpandedMol, a: usize, b: usize, _bd: &MolBond| {
            (em.elements[a] == "C" && em.elements[b] == "O")
                || (em.elements[b] == "C" && em.elements[a] == "O")
        };
        let cs_bond = |em: &ExpandedMol, a: usize, b: usize, bd: &MolBond| {
            let _ = (em, a, b);
            bd.is_thioester_cs
        };

        // 15 conjugated planar/twisted targets
        check_conj(&mut failures, "phenol", "Oc1ccccc1", &ar_to("O"), 0.0, 10.0);
        check_conj(
            &mut failures,
            "anisole",
            "COc1ccccc1",
            &ar_to("O"),
            0.0,
            10.0,
        );
        // Vanillin has Ar-OMe, Ar-OH, and Ar-CHO — verify all three!
        {
            let (mol, res) = generate_conformers_from_smiles("COc1cc(C=O)ccc1O", &cfg).unwrap();
            let em = build_expanded_mol(&mol).unwrap();
            let conf = &res.ensemble.conformers[0];
            let mut matched = 0usize;
            for b in &em.bonds {
                if b.aromatic || b.order != 1 {
                    continue;
                }
                let aj = is_arom_idx(&em, b.a);
                let ak = is_arom_idx(&em, b.b);
                if aj != ak {
                    let sub = if aj { b.b } else { b.a };
                    if matches!(em.elements[sub].as_str(), "O" | "C") {
                        let (phi, twist) = n1_measure_dihedral(&em, conf, b.a, b.b);
                        let ok = twist <= 10.0;
                        eprintln!(
                            "N1 vanillin ({}-{:<1})           phi={phi:+7.2}° twist={twist:6.2}° (target [0°, 10°]) {}",
                            em.elements[b.a], em.elements[b.b],
                            if ok { "OK" } else { "FAIL" }
                        );
                        if !ok {
                            failures.push(format!(
                                "vanillin bond {}-{} twist={twist:.2}° > 10°",
                                b.a, b.b
                            ));
                        }
                        matched += 1;
                    }
                }
            }
            assert_eq!(matched, 3, "expected 3 conjugated bonds in vanillin");
        }
        check_conj(
            &mut failures,
            "thioanisole",
            "CSc1ccccc1",
            &ar_to("S"),
            0.0,
            10.0,
        );
        check_conj(
            &mut failures,
            "N,N-dimethylaniline",
            "CN(C)c1ccccc1",
            &ar_to("N"),
            0.0,
            20.0,
        );
        check_conj(
            &mut failures,
            "nitrobenzene",
            "O=[N+]([O-])c1ccccc1",
            &ar_to("N"),
            0.0,
            10.0,
        );
        check_conj(
            &mut failures,
            "acetophenone",
            "CC(=O)c1ccccc1",
            &ar_to("C"),
            0.0,
            10.0,
        );
        check_conj(
            &mut failures,
            "methyl_benzoate",
            "COC(=O)c1ccccc1",
            &ar_to("C"),
            0.0,
            10.0,
        );
        check_conj(
            &mut failures,
            "benzoic_acid",
            "O=C(O)c1ccccc1",
            &ar_to("C"),
            0.0,
            10.0,
        );
        check_conj(
            &mut failures,
            "acetanilide",
            "CC(=O)Nc1ccccc1",
            &ar_to("N"),
            0.0,
            20.0,
        );
        // Methyl vinyl ether: verify planar AND s-cis (C=C-O-C near 0°)
        {
            let (_, em, conf) = check_conj(
                &mut failures,
                "methyl_vinyl_ether",
                "C=COC",
                &cc_o,
                0.0,
                15.0,
            );
            let (j, k) = find_bond_by_pred(&em, cc_o);
            let (phi, _) = n1_measure_dihedral(&em, &conf, j, k);
            if phi.abs() >= 15.0 {
                failures.push(format!(
                    "methyl vinyl ether should prefer s-cis (~0°), got phi={phi:.2}°"
                ));
            }
        }
        // S-methyl thioacetate: verify planar AND Z (O=C-S-C near 0°)
        {
            let (_, em, conf) = check_conj(
                &mut failures,
                "S-methyl_thioacetate",
                "CC(=O)SC",
                &cs_bond,
                0.0,
                10.0,
            );
            let (j, k) = find_bond_by_pred(&em, cs_bond);
            let (c_idx, s_idx) = if em.elements[j] == "C" {
                (j, k)
            } else {
                (k, j)
            };
            let o_carb = em
                .bonds
                .iter()
                .find(|b| !b.aromatic && b.order == 2 && (b.a == c_idx || b.b == c_idx))
                .map(|b| if b.a == c_idx { b.b } else { b.a })
                .unwrap();
            let c_me = em
                .bonds
                .iter()
                .find(|b| {
                    b.order == 1 && (b.a == s_idx || b.b == s_idx) && b.a != c_idx && b.b != c_idx
                })
                .map(|b| if b.a == s_idx { b.b } else { b.a })
                .unwrap();
            let phi_z = compute_dihedral_deg(
                conf.atoms[o_carb].coords_angstrom,
                conf.atoms[c_idx].coords_angstrom,
                conf.atoms[s_idx].coords_angstrom,
                conf.atoms[c_me].coords_angstrom,
            )
            .unwrap();
            let ok = phi_z.abs() < 15.0;
            eprintln!(
                "N1 S-methyl_thioacetate Z  O=C-S-C={phi_z:+7.2}° (target ~0°) {}",
                if ok { "OK" } else { "FAIL" }
            );
            if !ok {
                failures.push(format!(
                    "S-methyl thioacetate should prefer Z (O=C-S-C ~0°), got {phi_z:.2}°"
                ));
            }
        }
        check_conj(
            &mut failures,
            "styrene",
            "C=Cc1ccccc1",
            &ar_to("C"),
            0.0,
            25.0,
        );
        // 2,2'-bipyridine: verify planar AND N-C-C-N trans (~180°)
        {
            let (_, em, conf) = check_conj(
                &mut failures,
                "2,2'-bipyridine",
                "c1ccc(-c2ccccn2)nc1",
                &ar_ar,
                0.0,
                10.0,
            );
            let (j, k) = find_bond_by_pred(&em, ar_ar);
            let n_of = |c: usize, excl: usize| -> usize {
                em.bonds
                    .iter()
                    .find_map(|b| {
                        let nb = if b.a == c {
                            Some(b.b)
                        } else if b.b == c {
                            Some(b.a)
                        } else {
                            None
                        }?;
                        (nb != excl && em.elements[nb] == "N").then_some(nb)
                    })
                    .unwrap()
            };
            let n1 = n_of(j, k);
            let n2 = n_of(k, j);
            let phi_nccn = compute_dihedral_deg(
                conf.atoms[n1].coords_angstrom,
                conf.atoms[j].coords_angstrom,
                conf.atoms[k].coords_angstrom,
                conf.atoms[n2].coords_angstrom,
            )
            .unwrap();
            let ok = phi_nccn.abs() > 170.0;
            eprintln!(
                "N1 2,2'-bipyridine N-C-C-N phi={phi_nccn:+7.2}° (target ~180°) {}",
                if ok { "OK" } else { "FAIL" }
            );
            if !ok {
                failures.push(format!(
                    "2,2'-bipyridine should prefer trans N-C-C-N (~180°), got {phi_nccn:.2}°"
                ));
            }
        }
        check_conj(
            &mut failures,
            "biphenyl",
            "c1ccc(-c2ccccc2)cc1",
            &ar_ar,
            35.0,
            55.0,
        );

        // 3 ortho-crowded negative controls (must stay twisted!)
        check_conj(
            &mut failures,
            "2,6-dimethylanisole",
            "COc1c(C)cccc1C",
            &ar_to("O"),
            55.0,
            90.0,
        );
        check_conj(
            &mut failures,
            "2,2'-dimethylbiphenyl",
            "Cc1ccccc1-c1ccccc1C",
            &ar_ar,
            65.0,
            90.0,
        );
        check_conj(
            &mut failures,
            "lidocaine",
            "CCN(CC)CC(=O)Nc1c(C)cccc1C",
            &ar_to("N"),
            50.0,
            90.0,
        );
        assert!(failures.is_empty(), "N1 failures:\n{}", failures.join("\n"));
    }

    #[test]
    fn n2_symmetry_aware_rmsd_deduplication() {
        let cfg = ConformerGenConfig {
            n_conformers: 8,
            max_attempts: 24,
            seed: 42,
            ..Default::default()
        };
        let mut failures: Vec<String> = Vec::new();

        let n_eff_of = |confs: &[Conformer3D]| -> f64 {
            let kt = 0.001_987_204_1 * DEFAULT_TEMPERATURE_K;
            let ws: Vec<f64> = confs
                .iter()
                .map(|c| (-c.energy_kcal_mol / kt).exp())
                .collect();
            let s: f64 = ws.iter().sum();
            let sq: f64 = ws.iter().map(|&w| (w / s).powi(2)).sum();
            1.0 / sq
        };

        let min_pairwise_sym_rms = |em: &ExpandedMol, confs: &[Conformer3D], mirror: bool| -> f64 {
            let sym = heavy_atom_symmetry(em);
            let mut min_r = f64::INFINITY;
            for i in 0..confs.len() {
                let ci: Vec<f64> = confs[i]
                    .atoms
                    .iter()
                    .flat_map(|a| a.coords_angstrom)
                    .collect();
                for conf_j in confs.iter().skip(i + 1) {
                    let cj: Vec<f64> = conf_j
                        .atoms
                        .iter()
                        .flat_map(|a| {
                            let [x, y, z] = a.coords_angstrom;
                            if mirror {
                                [-x, y, z]
                            } else {
                                [x, y, z]
                            }
                        })
                        .collect();
                    let r = symmetry_aware_kabsch_rmsd(&cj, &ci, &em.heavy_to_3d, &sym);
                    min_r = min_r.min(r);
                }
            }
            min_r
        };

        let count_unique_achiral = |em: &ExpandedMol, confs: &[Conformer3D]| -> usize {
            let sym = heavy_atom_symmetry(em);
            let mut reps: Vec<Vec<f64>> = Vec::new();
            for c in confs {
                let cc: Vec<f64> = c.atoms.iter().flat_map(|a| a.coords_angstrom).collect();
                let cm: Vec<f64> = c
                    .atoms
                    .iter()
                    .flat_map(|a| {
                        [
                            -a.coords_angstrom[0],
                            a.coords_angstrom[1],
                            a.coords_angstrom[2],
                        ]
                    })
                    .collect();
                let is_enantiomer = reps.iter().any(|r| {
                    symmetry_aware_kabsch_rmsd(&cc, r, &em.heavy_to_3d, &sym) < 0.05
                        || symmetry_aware_kabsch_rmsd(&cm, r, &em.heavy_to_3d, &sym) < 0.05
                });
                if !is_enantiomer {
                    reps.push(cc);
                }
            }
            reps.len()
        };

        // (name, smiles, max_so3_kept_or_none, max_achiral_unique, exact_one)
        let cases = [
            (
                "neopentylbenzene",
                "CC(C)(C)Cc1ccccc1",
                Some(1usize),
                1usize,
                true,
            ),
            (
                "t-butylcyclohexane",
                "CC(C)(C)C1CCCCC1",
                Some(1usize),
                1usize,
                true,
            ),
            ("anisole", "COc1ccccc1", Some(1usize), 1usize, true),
            ("triethylamine", "CCN(CC)CC", None, 5usize, false),
            ("pentane", "CCCCC", Some(6usize), 4usize, false),
            ("diisopropyl_ether", "CC(C)OC(C)C", None, 5usize, false),
            (
                "tri_t_butylbenzene",
                "CC(C)(C)c1cc(C(C)(C)C)cc(C(C)(C)C)c1",
                Some(2usize),
                2usize,
                false,
            ),
            (
                "Si_SiMe3_4",
                "C[Si](C)(C)[Si]([Si](C)(C)C)([Si](C)(C)C)[Si](C)(C)C",
                Some(2usize),
                2usize,
                false,
            ),
        ];

        for (name, smi, max_so3, max_achiral, exact_one) in cases {
            let (mol, res) = generate_conformers_from_smiles(smi, &cfg).unwrap();
            let em = build_expanded_mol(&mol).unwrap();
            let sym = heavy_atom_symmetry(&em);
            let n_perms = sym.core_perms.len();
            let kept = res.ensemble.conformers.len();
            let n_achiral = count_unique_achiral(&em, &res.ensemble.conformers);
            let min_rms = if kept > 1 {
                min_pairwise_sym_rms(&em, &res.ensemble.conformers, false)
            } else {
                f64::INFINITY
            };
            let neff = n_eff_of(&res.ensemble.conformers);
            let no_dups = min_rms >= cfg.rmsd_threshold_a;
            let ok = if exact_one {
                kept == 1 && (neff - 1.0).abs() < 1e-6
            } else {
                no_dups && n_achiral <= max_achiral && max_so3.is_none_or(|m| kept <= m)
            };
            eprintln!(
                "N2 {name:20} perms={n_perms:3} kept={kept:2} achiral={n_achiral:2} (max_a {max_achiral}) min_rms={min_rms:.3} N_eff={neff:.2} {}",
                if ok { "OK" } else { "FAIL" }
            );
            if !ok {
                let es: Vec<f64> = res
                    .ensemble
                    .conformers
                    .iter()
                    .map(|c| c.energy_kcal_mol)
                    .collect();
                failures.push(format!(
                    "{name}: kept={kept}, achiral={n_achiral} (max={max_achiral}), min_rms={min_rms:.4}, perms={n_perms}, N_eff={neff:.2}, es={es:.4?}"
                ));
            }
        }

        // Verify t-butylcyclohexane finds eq + ax at 8 kcal/mol window.
        // Proper rotation det(R)=+1 keeps the two enantiomeric axial twist-boats (mirror RMS ~0.003 Å) separate -> 3 SO(3), 2 unique achiral (eq + ax).
        let cfg_8 = ConformerGenConfig {
            n_conformers: 8,
            max_attempts: 32,
            seed: 42,
            energy_window_kcal_mol: 8.0,
            ..Default::default()
        };
        let (tbu8_mol, tbu8) = generate_conformers_from_smiles("CC(C)(C)C1CCCCC1", &cfg_8).unwrap();
        let tbu8_em = build_expanded_mol(&tbu8_mol).unwrap();
        let tbu8_achiral = count_unique_achiral(&tbu8_em, &tbu8.ensemble.conformers);
        let tbu8_min_rms = min_pairwise_sym_rms(&tbu8_em, &tbu8.ensemble.conformers, false);
        let tbu8_es: Vec<f64> = tbu8
            .ensemble
            .conformers
            .iter()
            .map(|c| c.energy_kcal_mol)
            .collect();
        eprintln!(
            "N2 t-BuCy (8 kcal/mol) kept={} achiral={tbu8_achiral} min_rms={tbu8_min_rms:.4} es={tbu8_es:.4?}",
            tbu8.ensemble.conformers.len(),
        );
        if tbu8_achiral != 2 || tbu8_min_rms < cfg_8.rmsd_threshold_a {
            failures.push(format!(
                "t-BuCy (8 kcal/mol): achiral={tbu8_achiral} != 2 (kept={}, min_rms={tbu8_min_rms:.4}), es={tbu8_es:.4?}",
                tbu8.ensemble.conformers.len()
            ));
        }

        // Verify mirror-image gauche+/gauche- remain DISTINCT in butane and pentane.
        let cfg_flex = ConformerGenConfig {
            n_conformers: 16,
            max_attempts: 48,
            seed: 42,
            ..Default::default()
        };
        let (_, but) = generate_conformers_from_smiles("CCCC", &cfg_flex).unwrap();
        let but_phis: Vec<f64> = but
            .ensemble
            .conformers
            .iter()
            .map(|c| {
                compute_dihedral_deg(
                    c.atoms[0].coords_angstrom,
                    c.atoms[1].coords_angstrom,
                    c.atoms[2].coords_angstrom,
                    c.atoms[3].coords_angstrom,
                )
                .unwrap()
            })
            .collect();
        let has_gp = but_phis.iter().any(|&p| (35.0..=85.0).contains(&p));
        let has_gm = but_phis.iter().any(|&p| (-85.0..=-35.0).contains(&p));
        eprintln!(
            "N2 butane kept={} phis={but_phis:.1?} (g+={has_gp}, g-={has_gm})",
            but_phis.len()
        );
        if !(has_gp && has_gm) {
            failures.push(format!(
                "butane lost g+/g- mirror-image conformer: {but_phis:?}"
            ));
        }

        let (_, pen) = generate_conformers_from_smiles("CCCCC", &cfg_flex).unwrap();
        let pen_pairs: Vec<(f64, f64)> = pen
            .ensemble
            .conformers
            .iter()
            .map(|c| {
                let p1 = compute_dihedral_deg(
                    c.atoms[0].coords_angstrom,
                    c.atoms[1].coords_angstrom,
                    c.atoms[2].coords_angstrom,
                    c.atoms[3].coords_angstrom,
                )
                .unwrap();
                let p2 = compute_dihedral_deg(
                    c.atoms[1].coords_angstrom,
                    c.atoms[2].coords_angstrom,
                    c.atoms[3].coords_angstrom,
                    c.atoms[4].coords_angstrom,
                )
                .unwrap();
                (p1, p2)
            })
            .collect();
        let pen_has_pos = pen_pairs.iter().any(|&(p1, p2)| p1 > 35.0 || p2 > 35.0);
        let pen_has_neg = pen_pairs.iter().any(|&(p1, p2)| p1 < -35.0 || p2 < -35.0);
        eprintln!(
            "N2 pentane kept={} pairs={pen_pairs:.1?} (pos={pen_has_pos}, neg={pen_has_neg})",
            pen_pairs.len()
        );
        if !(pen_has_pos && pen_has_neg) {
            failures.push(format!(
                "pentane lost g+/g- mirror-image conformer: {pen_pairs:?}"
            ));
        }

        // Verify ibuprofen early-exits cleanly with identity at index 0.
        let (ibu_mol, _) =
            generate_conformers_from_smiles("CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1", &cfg).unwrap();
        let ibu_em = build_expanded_mol(&ibu_mol).unwrap();
        let ibu_perms = heavy_atom_symmetry(&ibu_em).core_perms;
        eprintln!("N2 ibuprofen perms={}", ibu_perms.len());
        if ibu_perms[0] != (0..ibu_em.heavy_to_3d.len()).collect::<Vec<_>>() {
            failures.push("ibuprofen perms[0] is not identity".to_string());
        }

        assert!(failures.is_empty(), "N2 failures:\n{}", failures.join("\n"));
    }

    #[test]
    fn p1_aryl_esters_diortho_enones_enamines() {
        let cfg = ConformerGenConfig {
            n_conformers: 8,
            max_attempts: 24,
            seed: 42,
            energy_window_kcal_mol: 5.0,
            rmsd_threshold_a: 0.35,
            ..Default::default()
        };

        let twist_out_of_plane = |deg: f64| -> f64 {
            let a = deg.abs() % 180.0;
            a.min(180.0 - a)
        };

        // Find bond (j, k) matching predicate and return twist in [0, 90] deg across heaviest neighbors.
        let find_bond_twist = |mol: &AnalytMol,
                               conf: &Conformer3D,
                               pred: &dyn Fn(usize, usize) -> bool|
         -> Option<(f64, f64)> {
            let adj = mol.adjacency();
            for b in &mol.bonds {
                let (j, k) = if pred(b.a, b.b) {
                    (b.a, b.b)
                } else if pred(b.b, b.a) {
                    (b.b, b.a)
                } else {
                    continue;
                };
                let i_opt = adj[j]
                    .iter()
                    .map(|&(nb, _)| nb)
                    .filter(|&nb| nb != k)
                    .max_by_key(|&nb| atomic_number(&mol.atoms[nb].element));
                let l_opt = adj[k]
                    .iter()
                    .map(|&(nb, _)| nb)
                    .filter(|&nb| nb != j)
                    .max_by_key(|&nb| atomic_number(&mol.atoms[nb].element));
                if let (Some(i), Some(l)) = (i_opt, l_opt) {
                    if let Ok(d) = compute_dihedral_deg(
                        conf.atoms[i].coords_angstrom,
                        conf.atoms[j].coords_angstrom,
                        conf.atoms[k].coords_angstrom,
                        conf.atoms[l].coords_angstrom,
                    ) {
                        return Some((d, twist_out_of_plane(d)));
                    }
                }
            }
            None
        };

        let is_arom_c = |mol: &AnalytMol, idx: usize| -> bool {
            let (af, _) = mol.perceive_aromaticity_flags();
            af[idx] && mol.atoms[idx].element == "C"
        };
        let is_carb_c = |mol: &AnalytMol, idx: usize| -> bool {
            if mol.atoms[idx].element != "C" {
                return false;
            }
            mol.bonds.iter().any(|b| {
                !b.aromatic
                    && b.order == 2
                    && b.other(idx)
                        .is_some_and(|nb| matches!(mol.atoms[nb].element.as_str(), "O" | "S"))
            })
        };
        let is_alk_c = |mol: &AnalytMol, idx: usize| -> bool {
            let (af, _) = mol.perceive_aromaticity_flags();
            !af[idx]
                && mol.atoms[idx].element == "C"
                && mol.bonds.iter().any(|b| {
                    !b.aromatic
                        && b.order == 2
                        && b.other(idx).is_some_and(|nb| mol.atoms[nb].element == "C")
                })
        };

        let mut failures: Vec<String> = Vec::new();

        // Aryl esters & carbamates: O-aryl twist in [55, 90] deg.
        for (name, smi) in [
            ("aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
            ("phenyl_benzoate", "O=C(Oc1ccccc1)c1ccccc1"),
            ("4-nitrophenyl_acetate", "CC(=O)Oc1ccc([N+](=O)[O-])cc1"),
            ("phenyl_N-methylcarbamate", "CNC(=O)Oc1ccccc1"),
        ] {
            let (mol, res) = generate_conformers_from_smiles(smi, &cfg).unwrap();
            let c0 = &res.ensemble.conformers[0];
            let adj = mol.adjacency();
            let got = find_bond_twist(&mol, c0, &|j, k| {
                is_arom_c(&mol, j)
                    && mol.atoms[k].element == "O"
                    && adj[k].iter().any(|&(nb, _)| nb != j && is_carb_c(&mol, nb))
            });
            match got {
                Some((phi, tw)) => {
                    eprintln!("P1 {name:26} O-aryl phi={phi:7.2} twist={tw:5.2} [55, 90]");
                    if !(55.0..=90.0).contains(&tw) {
                        failures.push(format!("{name}: O-aryl twist={tw:.2} outside [55, 90]"));
                    }
                }
                None => failures.push(format!("{name}: O-aryl ester bond not found")),
            }
        }

        // Di-ortho-substituted aryl ethers: orthogonal [60, 90] deg.
        for (name, smi) in [
            ("trimethoprim_mid", "COc1cc(Cc2cnc(N)nc2N)cc(OC)c1OC"),
            ("1,2,3-trimethoxybenzene", "COc1cccc(OC)c1OC"),
            ("2,6-dichloroanisole", "COc1c(Cl)cccc1Cl"),
        ] {
            let (mol, res) = generate_conformers_from_smiles(smi, &cfg).unwrap();
            let c0 = &res.ensemble.conformers[0];
            let adj = mol.adjacency();
            let (af, bf) = mol.perceive_aromaticity_flags();
            let got = find_bond_twist(&mol, c0, &|j, k| {
                if !af[j] || mol.atoms[j].element != "C" || mol.atoms[k].element != "O" {
                    return false;
                }
                let ortho_subs = adj[j]
                    .iter()
                    .filter(|&&(nb, bi)| {
                        nb != k
                            && af[nb]
                            && bf[bi]
                            && adj[nb]
                                .iter()
                                .filter(|&&(w, _)| mol.atoms[w].element != "H")
                                .count()
                                >= 3
                    })
                    .count();
                ortho_subs >= 2
            });
            match got {
                Some((phi, tw)) => {
                    eprintln!("P1 {name:26} di-ortho OMe phi={phi:7.2} twist={tw:5.2} [60, 90]");
                    if !(60.0..=90.0).contains(&tw) {
                        failures.push(format!(
                            "{name}: di-ortho OMe twist={tw:.2} outside [60, 90]"
                        ));
                    }
                }
                None => failures.push(format!("{name}: di-ortho OMe bond not found")),
            }
        }

        // Enones (C=C-C=O): planar [0, 20] deg.
        for (name, smi) in [
            ("chalcone", "O=C(/C=C/c1ccccc1)c1ccccc1"),
            ("4-methoxychalcone", "COc1ccc(/C=C/C(=O)c2ccccc2)cc1"),
        ] {
            let (mol, res) = generate_conformers_from_smiles(smi, &cfg).unwrap();
            let c0 = &res.ensemble.conformers[0];
            let got = find_bond_twist(&mol, c0, &|j, k| is_alk_c(&mol, j) && is_carb_c(&mol, k));
            match got {
                Some((phi, tw)) => {
                    eprintln!("P1 {name:26} C=C-C=O phi={phi:7.2} twist={tw:5.2} [0, 20]");
                    if tw > 20.0 {
                        failures.push(format!("{name}: C=C-C=O twist={tw:.2} > 20"));
                    }
                }
                None => failures.push(format!("{name}: enone bond not found")),
            }
        }

        // Enamines / enaminones (N-C=C): planar [0, 20] deg.
        for (name, smi) in [
            ("N,N-dimethylvinylamine", "CN(C)C=C"),
            ("enaminone", "CN(C)/C=C/C(=O)C"),
        ] {
            let (mol, res) = generate_conformers_from_smiles(smi, &cfg).unwrap();
            let c0 = &res.ensemble.conformers[0];
            let got = find_bond_twist(&mol, c0, &|j, k| {
                mol.atoms[j].element == "N" && is_alk_c(&mol, k)
            });
            match got {
                Some((phi, tw)) => {
                    eprintln!("P1 {name:26} N-C=C phi={phi:7.2} twist={tw:5.2} [0, 20]");
                    if tw > 20.0 {
                        failures.push(format!("{name}: N-C=C twist={tw:.2} > 20"));
                    }
                }
                None => failures.push(format!("{name}: enamine bond not found")),
            }
        }

        assert!(failures.is_empty(), "P1 failures:\n{}", failures.join("\n"));
    }

    #[test]
    fn q1_q2_q3_ring_ez_closures_sdf_roundtrip_and_strained_enamine_n() {
        let cfg = ConformerGenConfig {
            n_conformers: 4,
            max_attempts: 24,
            seed: 42,
            ..Default::default()
        };

        // Q1: hardcoded ground-truth ring C-C=C-C dihedrals (NOT derived from AnalytMol parser!).
        let q1_cases: [(&str, &str, Vec<bool>); 8] = [
            (
                "1,5-cyclooctadiene_ZZ",
                "C1C/C=C\\CC/C=C\\1",
                vec![true, true],
            ),
            ("E-cyclooctene_close_slash", "C1=C/CCCCCC/1", vec![false]),
            ("Z-cyclooctene_close_slash", "C1=C\\CCCCCC/1", vec![true]),
            (
                "E-cyclododecene_close_slash",
                "C1=C/CCCCCCCCCC/1",
                vec![false],
            ),
            ("E-cyclooct-2-en-1-one", "C1=C/C(=O)CCCCC/1", vec![false]),
            ("E-cyclooctene_alt", "C1CCC/C=C/CC1", vec![false]),
            ("Z-cyclooctene_open_slash", "C/1=C/CCCCCC1", vec![true]),
            ("E-cyclooctene_open_bslash", "C\\1=C/CCCCCC1", vec![false]),
        ];
        for (name, smi, expect_cis_list) in q1_cases {
            let (mol, res) = generate_conformers_from_smiles(smi, &cfg).expect(name);
            let c0 = &res.ensemble.conformers[0];
            let adj = mol.adjacency();
            let mut got_cis: Vec<bool> = Vec::new();
            for b in &mol.bonds {
                if !b.aromatic
                    && b.order == 2
                    && mol.atoms[b.a].element == "C"
                    && mol.atoms[b.b].element == "C"
                {
                    // Pick ring carbon neighbors (degree >= 2 heavy) on each end.
                    let nb_a = adj[b.a]
                        .iter()
                        .map(|&(x, _)| x)
                        .find(|&x| x != b.b && mol.atoms[x].element == "C")
                        .unwrap();
                    let nb_b = adj[b.b]
                        .iter()
                        .map(|&(x, _)| x)
                        .find(|&x| x != b.a && mol.atoms[x].element == "C")
                        .unwrap();
                    let phi = compute_dihedral_deg(
                        c0.atoms[nb_a].coords_angstrom,
                        c0.atoms[b.a].coords_angstrom,
                        c0.atoms[b.b].coords_angstrom,
                        c0.atoms[nb_b].coords_angstrom,
                    )
                    .unwrap();
                    let is_cis = phi.abs() < 45.0;
                    let is_trans = phi.abs() > 110.0;
                    assert!(
                        is_cis || is_trans,
                        "Q1 {name}: ambiguous ring dihedral {phi:.2}°"
                    );
                    got_cis.push(is_cis);
                }
            }
            assert_eq!(
                got_cis, expect_cis_list,
                "Q1 {name} ({smi}): wrong ring E/Z geometry (got cis={got_cis:?}, expected={expect_cis_list:?})"
            );

            // Parity: AnalytMol::from_smiles vs chem_mol::parse_smiles E/Z count and labels.
            let am_ez: Vec<char> = mol
                .perceive_cip_stereo()
                .bond_ez
                .values()
                .copied()
                .collect();
            let cm = crate::chem_mol::parse_smiles(smi).expect("chem_mol parse");
            let cm_ez: Vec<char> = crate::chem_mol::stereo::perceive_cip(&cm)
                .bonds
                .values()
                .map(|d| match d {
                    crate::chem_mol::stereo::CipBondDescriptor::E => 'E',
                    crate::chem_mol::stereo::CipBondDescriptor::Z => 'Z',
                })
                .collect();
            assert_eq!(am_ez.len(), cm_ez.len(), "Q1 parity len {name}");
            let mut a_sorted = am_ez.clone();
            a_sorted.sort_unstable();
            let mut c_sorted = cm_ez.clone();
            c_sorted.sort_unstable();
            assert_eq!(
                a_sorted, c_sorted,
                "Q1 parity labels {name}: {a_sorted:?} vs {c_sorted:?}"
            );
        }

        // Agreeing vs conflicting directional tags on both ends of a ring closure.
        assert!(AnalytMol::from_smiles(r"C/1=C/CCCCCC\1").is_ok()); // open '/' (other->cur) vs close '\' flipped -> '/' (agree!)
        assert!(AnalytMol::from_smiles(r"C/1=C/CCCCCC/1").is_err()); // open '/' vs close '/' flipped -> '\' (conflict!)

        // Q2: SMILES -> conformer SDF (with explicit H) -> re-parse preserves E/Z CIP & canonical SMILES.
        for (name, smi, expect_ez) in [
            ("E-cyclooctene", "C1CCC/C=C/CC1", 'E'),
            ("Z-cyclooctene", "C1CCC/C=C\\CC1", 'Z'),
            ("E-cyclododecene", "C1=C/CCCCCCCCCC/1", 'E'),
            ("Z-cyclododecene", "C1=C\\CCCCCCCCCC/1", 'Z'),
            ("E-2-butene", "C/C=C/C", 'E'),
            ("Z-2-butene", "C/C=C\\C", 'Z'),
        ] {
            let (_, res) = generate_conformers_from_smiles(smi, &cfg).expect(name);
            let sdf = conformer_to_sdf_block(name, &res.ensemble.conformers[0]);
            let cm = crate::chem_mol::mol_sdf::read_mol(&sdf).expect("read SDF");
            let cm_ez: Vec<char> = crate::chem_mol::stereo::perceive_cip(&cm)
                .bonds
                .values()
                .map(|d| match d {
                    crate::chem_mol::stereo::CipBondDescriptor::E => 'E',
                    crate::chem_mol::stereo::CipBondDescriptor::Z => 'Z',
                })
                .collect();
            assert_eq!(cm_ez, vec![expect_ez], "Q2 SDF CIP failed for {name}");
            let canon = crate::chem_mol::smiles_inchi::write_canonical_smiles(&cm);
            let reparsed = crate::chem_mol::parse_smiles(&canon).expect("reparse canon");
            let re_ez: Vec<char> = crate::chem_mol::stereo::perceive_cip(&reparsed)
                .bonds
                .values()
                .map(|d| match d {
                    crate::chem_mol::stereo::CipBondDescriptor::E => 'E',
                    crate::chem_mol::stereo::CipBondDescriptor::Z => 'Z',
                })
                .collect();
            assert_eq!(
                re_ez,
                vec![expect_ez],
                "Q2 SDF->canonical SMILES inverted {name}: canon={canon}"
            );
        }

        // Q3: strained 3/4-ring and bridgehead N must stay pyramidal (<345°),
        // while 5-ring N-vinylpyrrolidine stays planar (>350°).
        let n_angle_sum = |mol: &AnalytMol, conf: &Conformer3D| -> f64 {
            let em = build_expanded_mol(mol).unwrap();
            let n_idx = (0..em.n_total).find(|&i| em.elements[i] == "N").unwrap();
            let nbs: Vec<usize> = em
                .bonds
                .iter()
                .filter_map(|b| {
                    if b.a == n_idx {
                        Some(b.b)
                    } else if b.b == n_idx {
                        Some(b.a)
                    } else {
                        None
                    }
                })
                .collect();
            assert_eq!(nbs.len(), 3);
            let p0 = conf.atoms[n_idx].coords_angstrom;
            let mut sum = 0.0;
            for (u, v) in [(nbs[0], nbs[1]), (nbs[1], nbs[2]), (nbs[0], nbs[2])] {
                let pu = v3_sub(conf.atoms[u].coords_angstrom, p0);
                let pv = v3_sub(conf.atoms[v].coords_angstrom, p0);
                let cos_a = (v3_dot(pu, pv) / (v3_norm(pu) * v3_norm(pv))).clamp(-1.0, 1.0);
                sum += cos_a.acos().to_degrees();
            }
            sum
        };
        for (name, smi, expect_max_sum) in [
            ("N-vinylaziridine", "C=CN1CC1", 315.0),
            ("N-phenylaziridine", "c1ccc(N2CC2)cc1", 315.0),
            ("2-azetine", "C1=CNC1", 345.0),
            ("dehydroquinuclidine", "C1=CN2CCC1CC2", 340.0),
        ] {
            let (mol, res) = generate_conformers_from_smiles(smi, &cfg).expect(name);
            let ang_sum = n_angle_sum(&mol, &res.ensemble.conformers[0]);
            eprintln!("Q3 {name:22} N angle sum = {ang_sum:.1}° (max {expect_max_sum:.1}°)");
            assert!(
                ang_sum <= expect_max_sum,
                "Q3 {name}: N too flat ({ang_sum:.1}° > {expect_max_sum:.1}°)"
            );
        }
        let (nvp_mol, nvp_res) =
            generate_conformers_from_smiles("C=CN1CCCC1", &cfg).expect("N-vinylpyrrolidine");
        let nvp_sum = n_angle_sum(&nvp_mol, &nvp_res.ensemble.conformers[0]);
        eprintln!("Q3 N-vinylpyrrolidine     N angle sum = {nvp_sum:.1}° (min 350.0°)");
        assert!(
            nvp_sum >= 350.0,
            "N-vinylpyrrolidine should stay planar: {nvp_sum:.1}°"
        );
    }

    #[test]
    fn s1_center_vector_chirality_natural_products_and_cages() {
        // Independent center-to-neighbor triple-product verifier (does NOT reuse neighbor-only volume).
        let check_conf_center_vectors = |mol: &AnalytMol, conf: &Conformer3D, label: &str| {
            let em = build_expanded_mol(mol).unwrap();
            let coords: Vec<f64> = conf.atoms.iter().flat_map(|a| a.coords_angstrom).collect();
            for ch in &em.chirals {
                let pc = [
                    coords[3 * ch.center],
                    coords[3 * ch.center + 1],
                    coords[3 * ch.center + 2],
                ];
                let [p0, p1, p2, p3] = ch.nbs;
                let r0 = [coords[3 * p0], coords[3 * p0 + 1], coords[3 * p0 + 2]];
                let r1 = [coords[3 * p1], coords[3 * p1 + 1], coords[3 * p1 + 2]];
                let r2 = [coords[3 * p2], coords[3 * p2 + 1], coords[3 * p2 + 2]];
                let r3 = if ch.is_pyramidal {
                    [
                        4.0 * pc[0] - r0[0] - r1[0] - r2[0],
                        4.0 * pc[1] - r0[1] - r1[1] - r2[1],
                        4.0 * pc[2] - r0[2] - r1[2] - r2[2],
                    ]
                } else {
                    [coords[3 * p3], coords[3 * p3 + 1], coords[3 * p3 + 2]]
                };
                let v0 = v3_sub(r0, pc);
                let v1 = v3_sub(r1, pc);
                let v2 = v3_sub(r2, pc);
                let v3 = v3_sub(r3, pc);
                let ts = [
                    v3_dot(v1, v3_cross(v3, v2)),
                    v3_dot(v0, v3_cross(v2, v3)),
                    v3_dot(v0, v3_cross(v3, v1)),
                    v3_dot(v0, v3_cross(v1, v2)),
                ];
                for (k, t) in ts.iter().enumerate() {
                    assert!(
                        t.is_finite() && t * ch.target_sign > 0.0,
                        "S1 {label}: center {} triple t{k}={t:.4} disagrees with sign {}",
                        ch.center,
                        ch.target_sign
                    );
                }
            }
            for &(center, nbs) in &em.tet_sp3_centers {
                let pc = [
                    coords[3 * center],
                    coords[3 * center + 1],
                    coords[3 * center + 2],
                ];
                let pts =
                    nbs.map(|idx| [coords[3 * idx], coords[3 * idx + 1], coords[3 * idx + 2]]);
                let (vol, ts) = center_vector_triple_products(pc, pts[0], pts[1], pts[2], pts[3]);
                assert!(
                    vol.is_finite() && vol.abs() >= 1e-4,
                    "S1 {label}: degenerate sp3 center {center}"
                );
                for (k, t) in ts.iter().enumerate() {
                    let lam = t / vol;
                    assert!(
                        lam.is_finite() && lam >= MAX_TET_BARYCENTRIC_OUTSIDE,
                        "S1 {label}: sp3 center {center} barycentric lam_{k}={lam:.3} < {MAX_TET_BARYCENTRIC_OUTSIDE}"
                    );
                }
            }
        };

        let natural_products = [
            ("oleanolic_acid", "C[C@]12CC[C@@H](C([C@@H]1CC[C@@]3([C@@H]2CC=C4[C@]3(CC[C@@]5([C@H]4CC(CC5)(C)C)C(=O)O)C)C)(C)C)O"),
            ("ursolic_acid", "C[C@@H]1CC[C@@]2(CC[C@@]3(C(=CC[C@H]4[C@]3(CC[C@@H]5[C@@]4(CC[C@@H](C5(C)C)O)C)C)[C@@H]2[C@H]1C)C)C(=O)O"),
            ("betulin", "CC(=C)[C@@H]1CC[C@]2([C@H]1[C@H]3CC[C@@H]4[C@]5(CC[C@@H](C([C@@H]5CC[C@]4([C@@]3(CC2)C)C)(C)C)O)C)CO"),
            ("lupeol", "CC(=C)[C@@H]1CC[C@]2([C@H]1[C@H]3CC[C@@H]4[C@]5(CC[C@@H](C([C@@H]5CC[C@]4([C@@]3(CC2)C)C)(C)C)O)C)C"),
            ("erythromycin", "CC[C@@H]1[C@@]([C@@H]([C@H](C(=O)[C@@H](C[C@@]([C@@H]([C@H]([C@@H]([C@H](C(=O)O1)C)O[C@H]2C[C@@]([C@H]([C@@H](O2)C)O)(C)OC)C)O[C@H]3[C@@H]([C@H](C[C@H](O3)C)N(C)C)O)(C)O)C)C)O)(C)O"),
            ("reserpine", "CO[C@H]1[C@@H](C[C@@H]2CN3CCC4=C([C@H]3C[C@@H]2[C@@H]1C(=O)OC)NC5=C4C=CC(=C5)OC)OC(=O)C6=CC(=C(C(=C6)OC)OC)OC"),
        ];
        let seeds = [42u64, 1, 2, 3, 4, 5, 6, 7];
        for (name, smi) in natural_products {
            for seed in seeds {
                let cfg = ConformerGenConfig {
                    n_conformers: 1,
                    seed,
                    ..ConformerGenConfig::default()
                };
                let (mol, res) = generate_conformers_from_smiles(smi, &cfg)
                    .unwrap_or_else(|e| panic!("S1 {name} seed={seed} failed: {e}"));
                check_conf_center_vectors(
                    &mol,
                    &res.ensemble.conformers[0],
                    &format!("{name}_s{seed}"),
                );
            }
        }

        // Smaller macrolactone at max_attempts = 8, n_conformers = 1.
        let small_macrolactone =
            "[C@H]1(C(=O)O[C@@H]2[C@]([C@H]1O)(C)O[C@H]([C@H](OC(/C=C/[C@H](CCCC)O)=O)[C@H]2C)C)C";
        for seed in seeds {
            let cfg = ConformerGenConfig {
                n_conformers: 1,
                max_attempts: 8,
                seed,
                ..ConformerGenConfig::default()
            };
            let (mol, res) = generate_conformers_from_smiles(small_macrolactone, &cfg)
                .unwrap_or_else(|e| panic!("S1 small_macrolactone seed={seed} failed: {e}"));
            check_conf_center_vectors(
                &mol,
                &res.ensemble.conformers[0],
                &format!("small_macrolactone_s{seed}"),
            );
        }

        // Strained cages (chiral and achiral).
        for (name, smi) in [
            ("quadricyclane", "C1C2C3C4C2C1C34"),
            (
                "methyl_quadricyclane",
                "C[C@@]12[C@H]3[C@@H]4[C@H]2[C@H]1[C@@H]34",
            ),
            (
                "quadricyclane_acid",
                "O=C(O)[C@]12[C@@H]3C[C@H]4[C@@H]1[C@@H]3[C@H]24",
            ),
            ("cubane", "C12C3C4C1C5C2C3C45"),
            ("prismane", "C12C3C1C4C2C34"),
            ("camphor", "CC1(C)[C@@H]2CC[C@@]1(C)C(=O)C2"),
        ] {
            let cfg = ConformerGenConfig {
                n_conformers: 1,
                seed: 42,
                ..ConformerGenConfig::default()
            };
            let (mol, res) = generate_conformers_from_smiles(smi, &cfg)
                .unwrap_or_else(|e| panic!("S1 cage {name} failed: {e}"));
            check_conf_center_vectors(&mol, &res.ensemble.conformers[0], name);
        }

        // Minor consistency check: conflicting ring-closure directional tags rejected by chem_mol too.
        assert!(
            crate::chem_mol::parse_smiles("C/1=C/CCCCCC/1").is_err(),
            "chem_mol::parse_smiles should reject conflicting ring-closure tags C/1=C/CCCCCC/1"
        );
        assert!(
            crate::chem_mol::parse_smiles(r"C/1=C/CCCCCC\1").is_ok(),
            "chem_mol::parse_smiles should accept agreeing ring-closure tags C/1=C/CCCCCC\\1"
        );
    }

    #[test]
    fn u1_n_conformers_cap_never_exceeded() {
        for (name, smi) in [
            ("butane", "CCCC"),
            ("octane", "CCCCCCCC"),
            ("ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"),
            ("E-cyclooctene", "C1CCC/C=C/CC1"),
        ] {
            for target in [1usize, 2, 3] {
                let cfg = ConformerGenConfig {
                    n_conformers: target,
                    max_attempts: 24,
                    seed: 42,
                    ..ConformerGenConfig::default()
                };
                let (_, res) = generate_conformers_from_smiles(smi, &cfg)
                    .unwrap_or_else(|e| panic!("U1 {name} n={target} failed: {e}"));
                let got = res.ensemble.conformers.len();
                assert!(
                    got >= 1 && got <= target,
                    "U1 {name}: asked n_conformers={target}, got {got}"
                );
                if target == 1 {
                    assert_eq!(got, 1, "U1 {name}: n=1 must return exactly 1 conformer");
                    let w = res
                        .ensemble
                        .boltzmann_weights(DEFAULT_TEMPERATURE_K)
                        .unwrap();
                    assert_eq!(w.len(), 1);
                    assert!((w[0] - 1.0).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn u2_fused_3ring_cages_and_u3_angle_warning() {
        let cages = [
            ("bicyclo[1.1.0]butane", "C1C2CC12"),
            ("chiral_bicyclobutane_ester", "COC(=O)[C@]12C[C@@]1(C)C2"),
            ("bicyclobutane_phenyl_sulfone", "O=S(=O)(c1ccccc1)C12CC1C2"),
            ("azabicyclobutane", "C1N2CC12"),
            ("benzvalene", "C1=CC2C3C1C23"),
            ("tetrahedrane", "C12C3C1C23"),
            ("[1.1.1]propellane", "C1C23CC12C3"),
            ("spiropentane", "C1CC12CC2"),
            (
                "tetra_tert_butyltetrahedrane",
                "CC(C)(C)C12C3(C(C)(C)C)C1(C(C)(C)C)C23C(C)(C)C",
            ),
        ];
        for (name, smi) in cages {
            for seed in [42u64, 1, 2, 3, 4, 5] {
                let cfg = ConformerGenConfig {
                    n_conformers: 1,
                    seed,
                    ..ConformerGenConfig::default()
                };
                let (mol, res) = generate_conformers_from_smiles(smi, &cfg)
                    .unwrap_or_else(|e| panic!("U2 {name} seed={seed} failed: {e}"));
                assert_eq!(res.ensemble.conformers.len(), 1, "U2 {name} seed={seed}");
                let em = build_expanded_mol(&mol).unwrap();
                let coords: Vec<f64> = res.ensemble.conformers[0]
                    .atoms
                    .iter()
                    .flat_map(|a| a.coords_angstrom)
                    .collect();
                assert!(
                    verify_output_stereo_3d(&em, &coords),
                    "U2 {name} seed={seed} stereo failed"
                );
            }
        }

        // U3: normal molecule produces no warning; congested natural product with angle > 150° warns.
        let cfg_norm = ConformerGenConfig {
            n_conformers: 1,
            seed: 42,
            ..ConformerGenConfig::default()
        };
        let (_, ibu) =
            generate_conformers_from_smiles("CC(C)Cc1ccc(C(C)C(=O)O)cc1", &cfg_norm).unwrap();
        assert!(
            ibu.warnings.is_empty(),
            "U3 false-positive warning on ibuprofen: {:?}",
            ibu.warnings
        );

        let (_, copaene) = generate_conformers_from_smiles(
            "CC1=CC[C@@H]2[C@H]3[C@@H]1[C@@]2(CC[C@@H]3C(C)C)C",
            &cfg_norm,
        )
        .unwrap();
        assert!(
            !copaene.warnings.is_empty()
                && copaene.warnings[0].contains("relax it with another force field or QM"),
            "U3 expected strained-angle warning on alpha-copaene, got: {:?}",
            copaene.warnings
        );
    }

    #[test]
    fn v1_spiropentanes_strict_stereo_and_perpendicular_rings() {
        // Inter-ring angle between the two 3-membered rings sharing spiro atom `s`.
        let spiro_inter_ring_angles = |mol: &AnalytMol, conf: &Conformer3D| -> Vec<f64> {
            let em = build_expanded_mol(mol).unwrap();
            let mut adj = vec![Vec::<usize>::new(); em.n_total];
            let mut edges = HashSet::<(usize, usize)>::new();
            for b in &em.bonds {
                adj[b.a].push(b.b);
                adj[b.b].push(b.a);
                edges.insert((b.a.min(b.b), b.a.max(b.b)));
            }
            let mut out = Vec::new();
            for (s, nbs) in adj.iter().enumerate() {
                if nbs.len() != 4 {
                    continue;
                }
                let mut tris = Vec::new();
                for a in 0..4 {
                    for &b in nbs.iter().skip(a + 1) {
                        if edges.contains(&(nbs[a].min(b), nbs[a].max(b))) {
                            tris.push((nbs[a], b));
                        }
                    }
                }
                if tris.len() != 2 {
                    continue;
                }
                let (u1, v1) = tris[0];
                let (u2, v2) = tris[1];
                if u1 == u2 || u1 == v2 || v1 == u2 || v1 == v2 {
                    continue;
                }
                let ps = conf.atoms[s].coords_angstrom;
                let n1 = v3_cross(
                    v3_sub(conf.atoms[u1].coords_angstrom, ps),
                    v3_sub(conf.atoms[v1].coords_angstrom, ps),
                );
                let n2 = v3_cross(
                    v3_sub(conf.atoms[u2].coords_angstrom, ps),
                    v3_sub(conf.atoms[v2].coords_angstrom, ps),
                );
                let cos_a = (v3_dot(n1, n2) / (v3_norm(n1) * v3_norm(n2)))
                    .abs()
                    .clamp(0.0, 1.0);
                out.push(cos_a.acos().to_degrees());
            }
            out
        };

        // Perpendicular inter-ring angles (> 80°) for spiropentane and both centers of dispiro[2.0.2.1]heptane.
        for (name, smi, expect_spiros) in [
            ("spiropentane", "C1CC12CC2", 1usize),
            ("spiropentylamine", "NC1CC12CC2", 1usize),
            ("dispiro[2.0.2.1]heptane", "C1CC12CC21CC1", 2usize),
        ] {
            for seed in [42u64, 1, 2, 3, 4, 5] {
                let cfg = ConformerGenConfig {
                    n_conformers: 1,
                    seed,
                    ..ConformerGenConfig::default()
                };
                let (mol, res) = generate_conformers_from_smiles(smi, &cfg)
                    .unwrap_or_else(|e| panic!("V1 {name} seed={seed} failed: {e}"));
                let angs = spiro_inter_ring_angles(&mol, &res.ensemble.conformers[0]);
                assert_eq!(angs.len(), expect_spiros, "V1 {name}: wrong spiro count");
                for &ang in &angs {
                    assert!(
                        ang > 80.0,
                        "V1 {name} seed={seed}: inter-ring angle {ang:.1}° <= 80°"
                    );
                }
            }
        }

        // All stereoisomers of the 3 substituted spiropentane families verified by center-vector triple products.
        let spiro_isomers = [
            "C[C@H]1C[C@]12C[C@H]2C",
            "C[C@H]1C[C@]12C[C@@H]2C",
            "C[C@@H]1C[C@]12C[C@H]2C",
            "C[C@@H]1C[C@]12C[C@@H]2C",
            "C[C@H]1C[C@]12C[C@H]2F",
            "C[C@H]1C[C@]12C[C@@H]2F",
            "C[C@@H]1C[C@]12C[C@H]2F",
            "C[C@@H]1C[C@]12C[C@@H]2F",
            "C[C@H]1C[C@@]12C[C@H]2F",
            "C[C@H]1C[C@@]12C[C@@H]2F",
            "C[C@@H]1C[C@@]12C[C@H]2F",
            "C[C@@H]1C[C@@]12C[C@@H]2F",
            "C[C@H]1C[C@]12C[C@H]2C(=O)O",
            "C[C@H]1C[C@]12C[C@@H]2C(=O)O",
            "C[C@@H]1C[C@]12C[C@H]2C(=O)O",
            "C[C@@H]1C[C@]12C[C@@H]2C(=O)O",
            "C[C@H]1C[C@@]12C[C@H]2C(=O)O",
            "C[C@H]1C[C@@]12C[C@@H]2C(=O)O",
            "C[C@@H]1C[C@@]12C[C@H]2C(=O)O",
            "C[C@@H]1C[C@@]12C[C@@H]2C(=O)O",
        ];
        for smi in spiro_isomers {
            let cfg = ConformerGenConfig {
                n_conformers: 1,
                seed: 42,
                ..ConformerGenConfig::default()
            };
            let (mol, res) = generate_conformers_from_smiles(smi, &cfg)
                .unwrap_or_else(|e| panic!("V1 spiro isomer {smi} failed: {e}"));
            let em = build_expanded_mol(&mol).unwrap();
            let coords: Vec<f64> = res.ensemble.conformers[0]
                .atoms
                .iter()
                .flat_map(|a| a.coords_angstrom)
                .collect();
            for ch in &em.chirals {
                assert!(
                    !ch.is_fused_3ring,
                    "V1 {smi}: spiro center wrongly marked fused_3ring"
                );
                let pc = [
                    coords[3 * ch.center],
                    coords[3 * ch.center + 1],
                    coords[3 * ch.center + 2],
                ];
                let pts = ch
                    .nbs
                    .map(|idx| [coords[3 * idx], coords[3 * idx + 1], coords[3 * idx + 2]]);
                let (_, ts) = center_vector_triple_products(pc, pts[0], pts[1], pts[2], pts[3]);
                for (k, t) in ts.iter().enumerate() {
                    assert!(
                        t * ch.target_sign > 0.0,
                        "V1 {smi}: center {} triple t{k}={t:.4} wrong sign",
                        ch.center
                    );
                }
            }
        }
    }
}
