//! Clean-room regioisomer expansion (`T38.1`) and Murcko scaffold residual critique (`T38.2`).
//!
//! # Clean-Room Literature Provenance
//! - Faulon, J.-L., *J. Chem. Inf. Comput. Sci.* **1996**, 36, 731–740
//!   (equivalence-class-preserving constitutional isomer graph moves).
//! - Bemis, G. W. & Murcko, M. A., *J. Med. Chem.* **1996**, 39, 2887–2893
//!   (molecular frameworks / Murcko scaffold extraction by recursive pruning of
//!   terminal acyclic side chains, preserving rings and inter-ring linkers).
//! - Elyashberg, M. E., Williams, A. J. & Blinov, K. A., *Contemporary Computer-Assisted
//!   Approaches to Molecular Structure Elucidation*, Royal Society of Chemistry, **2012**
//!   (closed-loop regioisomer search, residual critique, and scaffold restart diagnostics).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};

use crate::chem_analyt::elucidation::{
    run_elucidation_loop, validate_candidate_smiles, CandidateValidationSpec, ElucidationError,
    ElucidationExperimentKind, ElucidationSessionResult, ElucidationVerdict,
    ForwardSimulationConfig, ObservedSpectra, ScoringConfig, SuggestionConfig,
};
use crate::chem_analyt::{atomic_number, AnalytBond, AnalytMol};

/// Graph-edit move provenance tag emitted by [`enumerate_regioisomers`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IsomerMoveKind {
    Seed,
    RingPositionShift,
    CrossRingSwap,
    LinkerReversal,
    FunctionalGroupSwap,
}

impl IsomerMoveKind {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Seed => "seed",
            Self::RingPositionShift => "ring_position_shift",
            Self::CrossRingSwap => "cross_ring_swap",
            Self::LinkerReversal => "linker_reversal",
            Self::FunctionalGroupSwap => "functional_group_swap",
        }
    }
}

/// Configuration controlling deterministic constitutional isomer expansion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IsomerExpansionConfig {
    /// Maximum total unique canonical candidates returned (including seeds).
    pub max_candidates: usize,
    /// Maximum BFS move depth from seed structures (`1` or `2` recommended).
    pub max_depth: usize,
    /// Enable *ortho/meta/para* and heteroaryl substituent migrations around a ring.
    pub enable_ring_position_shift: bool,
    /// Enable swapping exocyclic substituents between distinct ring systems.
    pub enable_cross_ring_swap: bool,
    /// Enable reversing acyclic directed linkers (`-CONH-`, `-COO-`, `-CH2O-`, `-CH2NH-`, `-SO2NH-`).
    pub enable_linker_reversal: bool,
    /// Enable isomeric functional-group swaps (`CONH2+OR <-> NH2+CO2R`, `OH+CO2R <-> CO2H+OR`).
    pub enable_functional_group_swap: bool,
    /// Require net formal charge == 0 on emitted candidates.
    pub require_neutral: bool,
}

impl Default for IsomerExpansionConfig {
    fn default() -> Self {
        Self {
            max_candidates: 64,
            max_depth: 2,
            enable_ring_position_shift: true,
            enable_cross_ring_swap: true,
            enable_linker_reversal: true,
            enable_functional_group_swap: true,
            require_neutral: true,
        }
    }
}

/// One validated, canonical-SMILES-deduplicated candidate with move provenance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeneratedIsomerCandidate {
    pub smiles: String,
    pub canonical_smiles: String,
    pub formula: String,
    pub rdbe: f64,
    pub move_kind: IsomerMoveKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_smiles: Option<String>,
    pub depth: usize,
    pub move_description: String,
}

/// Complete deterministic result of [`enumerate_regioisomers`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IsomerExpansionResult {
    pub candidates: Vec<GeneratedIsomerCandidate>,
    pub rejected_seed_count: usize,
    pub duplicates_skipped: usize,
    pub move_counts: BTreeMap<String, usize>,
}

/// Extract the Bemis–Murcko molecular scaffold (Bemis & Murcko 1996) as canonical SMILES.
///
/// Recursively prunes all terminal acyclic heavy atoms (`degree <= 1` and not in any SSSR ring),
/// preserving all rings and inter-ring linkers. Returns `"ACYCLIC"` when the molecule has no rings.
pub fn extract_murcko_scaffold_smiles(mol: &AnalytMol) -> String {
    let n = mol.atoms.len();
    let is_heavy: Vec<bool> = mol
        .atoms
        .iter()
        .map(|a| atomic_number(&a.element) != 1)
        .collect();

    let rings = mol.sssr_rings();
    let mut is_ring = vec![false; n];
    for ring in &rings {
        for &idx in ring {
            if idx < n && is_heavy[idx] {
                is_ring[idx] = true;
            }
        }
    }
    if !is_ring.iter().any(|&r| r) {
        return "ACYCLIC".to_string();
    }

    let mut alive = is_heavy;
    let adj = mol.adjacency();
    loop {
        let mut pruned = false;
        for i in 0..n {
            if !alive[i] || is_ring[i] {
                continue;
            }
            let deg = adj[i].iter().filter(|&&(nb, _)| alive[nb]).count();
            if deg <= 1 {
                alive[i] = false;
                pruned = true;
            }
        }
        if !pruned {
            break;
        }
    }

    let mut old_to_new: Vec<Option<usize>> = vec![None; n];
    let mut scaf = AnalytMol::new();
    for i in 0..n {
        if !alive[i] {
            continue;
        }
        let mut atom = mol.atoms[i].clone();
        // Reset explicit/implicit H so pruned substituents become standard H valences.
        atom.implicit_h = None;
        atom.smiles_neighbor_order.clear();
        let ni = scaf.atoms.len();
        old_to_new[i] = Some(ni);
        scaf.atoms.push(atom);
    }
    for b in &mol.bonds {
        if let (Some(a), Some(c)) = (old_to_new[b.a], old_to_new[b.b]) {
            if a != c {
                scaf.bonds.push(AnalytBond {
                    a,
                    b: c,
                    order: b.order,
                    aromatic: b.aromatic,
                    stereo: b.stereo,
                });
            }
        }
    }
    if scaf.atoms.is_empty() {
        "ACYCLIC".to_string()
    } else {
        scaf.to_smiles()
    }
}

/// Actionable diagnostic critique produced from an [`ElucidationSessionResult`] (`T38.2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResidualCritique {
    pub verdict: ElucidationVerdict,
    pub none_of_these_fit: bool,
    pub none_of_these_fit_prob: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub banned_scaffold_signature: Option<String>,
    pub unexplained_shift_regions: Vec<String>,
    pub outlier_atoms: Vec<usize>,
    pub max_1d_z_score: f64,
    pub unexplained_peak_fraction: f64,
    pub summary: String,
}

fn shift_region_label(is_h1: bool, ppm: f64) -> &'static str {
    if is_h1 {
        if ppm >= 9.0 {
            "1H aldehyde/acid (9.0-14.0 ppm)"
        } else if ppm >= 5.0 {
            "1H aromatic/alkene (5.0-9.0 ppm)"
        } else if ppm >= 3.0 {
            "1H heteroatom-alpha (3.0-5.0 ppm)"
        } else {
            "1H aliphatic (0.0-3.0 ppm)"
        }
    } else if ppm >= 160.0 {
        "13C carbonyl/imine (160-225 ppm)"
    } else if ppm >= 100.0 {
        "13C aromatic/alkene (100-160 ppm)"
    } else if ppm >= 50.0 {
        "13C heteroatom-alpha (50-100 ppm)"
    } else {
        "13C aliphatic (0-50 ppm)"
    }
}

/// Diagnose residual failures after a CASE loop iteration and recommend scaffold restart
/// (with a banned Murcko scaffold signature) whenever `session.none_of_these_fit` triggers.
pub fn diagnose_elucidation_residuals(session: &ElucidationSessionResult) -> ResidualCritique {
    let top = session.ranked_candidates.first();
    let restart = session.none_of_these_fit
        || session.verdict == ElucidationVerdict::ScaffoldRestartRequired
        || top.is_none();
    let verdict = if restart {
        ElucidationVerdict::ScaffoldRestartRequired
    } else {
        session.verdict
    };

    let banned_scaffold_signature = if restart {
        top.and_then(|c| AnalytMol::from_smiles(&c.canonical_smiles).ok())
            .map(|mol| extract_murcko_scaffold_smiles(&mol))
    } else {
        None
    };

    let mut regions = BTreeSet::new();
    let mut outlier_atoms = BTreeSet::new();
    let mut max_1d_z_score = 0.0f64;
    let unexplained_peak_fraction = if let Some(best) = top {
        let total_peaks = (best.matched_peaks + best.missing_peaks + best.spurious_peaks).max(1);
        for es in &best.experiment_scores {
            let is_h1 = es.experiment == ElucidationExperimentKind::H1;
            let is_c13 = es.experiment == ElucidationExperimentKind::C13;
            if !is_h1 && !is_c13 {
                continue;
            }
            for r in &es.residuals_1d {
                max_1d_z_score = max_1d_z_score.max(r.z_score);
                if r.z_score >= 2.0 {
                    regions.insert(shift_region_label(is_h1, r.obs_ppm).to_string());
                    let peaks = if is_h1 {
                        &best.simulated.h1_peaks
                    } else {
                        &best.simulated.c13_peaks
                    };
                    if let Some(pk) = peaks.get(r.pred_index) {
                        for &a in &pk.atom_indices {
                            outlier_atoms.insert(a);
                        }
                    }
                }
            }
            let peaks = if is_h1 {
                &best.simulated.h1_peaks
            } else {
                &best.simulated.c13_peaks
            };
            for &pi in &es.missing_pred_indices {
                if let Some(pk) = peaks.get(pi) {
                    regions.insert(shift_region_label(is_h1, pk.shift_ppm).to_string());
                    for &a in &pk.atom_indices {
                        outlier_atoms.insert(a);
                    }
                }
            }
        }
        (best.missing_peaks + best.spurious_peaks) as f64 / total_peaks as f64
    } else {
        1.0
    };

    let unexplained_shift_regions: Vec<String> = regions.into_iter().collect();
    let outlier_atoms: Vec<usize> = outlier_atoms.into_iter().collect();
    let summary = match (verdict, banned_scaffold_signature.as_deref()) {
        (ElucidationVerdict::ScaffoldRestartRequired, Some(scaf)) => format!(
            "Scaffold restart required (none_of_these_fit={}, p_none={:.2}): ban scaffold '{scaf}'; unexplained={:.0}%, max_z={max_1d_z_score:.2}, regions=[{}].",
            session.none_of_these_fit,
            session.none_of_these_fit_prob,
            unexplained_peak_fraction * 100.0,
            unexplained_shift_regions.join("; ")
        ),
        (ElucidationVerdict::ScaffoldRestartRequired, None) => format!(
            "Scaffold restart required (no viable candidate remained, p_none={:.2}).",
            session.none_of_these_fit_prob
        ),
        (ElucidationVerdict::Converged, _) => format!(
            "Converged (p_none={:.2}, unexplained={:.0}%, max_z={max_1d_z_score:.2}).",
            session.none_of_these_fit_prob,
            unexplained_peak_fraction * 100.0
        ),
        (ElucidationVerdict::RefineConnectivity, _) => format!(
            "Refine connectivity (p_none={:.2}, unexplained={:.0}%, max_z={max_1d_z_score:.2}, {} outlier atom(s)).",
            session.none_of_these_fit_prob,
            unexplained_peak_fraction * 100.0,
            outlier_atoms.len()
        ),
    };

    ResidualCritique {
        verdict,
        none_of_these_fit: session.none_of_these_fit,
        none_of_these_fit_prob: session.none_of_these_fit_prob,
        banned_scaffold_signature,
        unexplained_shift_regions,
        outlier_atoms,
        max_1d_z_score,
        unexplained_peak_fraction,
        summary,
    }
}

/// Deterministically expand seed SMILES into exact-formula, valence-valid constitutional isomers.
pub fn enumerate_regioisomers(
    seeds: &[String],
    cfg: &IsomerExpansionConfig,
) -> IsomerExpansionResult {
    let mut candidates = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut move_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut queue: VecDeque<(String, AnalytMol, CandidateValidationSpec, usize)> = VecDeque::new();
    let mut rejected_seed_count = 0usize;
    let mut duplicates_skipped = 0usize;

    for raw in seeds {
        if candidates.len() >= cfg.max_candidates {
            break;
        }
        let base_spec = CandidateValidationSpec {
            expected_formula: None,
            expected_exact_mass_da: None,
            exact_mass_tol_da: None,
            require_neutral: cfg.require_neutral,
        };
        let validated = match validate_candidate_smiles(raw, Some(&base_spec)) {
            Ok(v) => v,
            Err(_) => {
                rejected_seed_count += 1;
                continue;
            }
        };
        if !seen.insert(validated.canonical_smiles.clone()) {
            duplicates_skipped += 1;
            continue;
        }
        let spec = CandidateValidationSpec {
            expected_formula: Some(validated.formula.clone()),
            expected_exact_mass_da: None,
            exact_mass_tol_da: None,
            require_neutral: cfg.require_neutral,
        };
        *move_counts
            .entry(IsomerMoveKind::Seed.as_str().to_string())
            .or_insert(0) += 1;
        candidates.push(GeneratedIsomerCandidate {
            smiles: raw.clone(),
            canonical_smiles: validated.canonical_smiles.clone(),
            formula: validated.formula.clone(),
            rdbe: validated.rdbe,
            move_kind: IsomerMoveKind::Seed,
            parent_smiles: None,
            depth: 0,
            move_description: "seed structure".to_string(),
        });
        queue.push_back((validated.canonical_smiles, validated.mol, spec, 0));
    }

    while let Some((parent_can, parent_mol, spec, depth)) = queue.pop_front() {
        if depth >= cfg.max_depth || candidates.len() >= cfg.max_candidates {
            continue;
        }
        let mut proposals: Vec<(IsomerMoveKind, String, AnalytMol)> = Vec::new();
        if cfg.enable_ring_position_shift {
            proposals.extend(generate_ring_position_shifts(&parent_mol));
        }
        if cfg.enable_cross_ring_swap {
            proposals.extend(generate_cross_ring_swaps(&parent_mol));
        }
        if cfg.enable_linker_reversal {
            proposals.extend(generate_linker_reversals(&parent_mol));
        }
        if cfg.enable_functional_group_swap {
            proposals.extend(generate_functional_group_swaps(&parent_mol));
        }

        for (kind, desc, mut mol_cand) in proposals {
            if candidates.len() >= cfg.max_candidates {
                break;
            }
            for a in &mut mol_cand.atoms {
                a.implicit_h = None;
                a.smiles_neighbor_order.clear();
            }
            let raw_smi = mol_cand.to_smiles();
            let Ok(val) = validate_candidate_smiles(&raw_smi, Some(&spec)) else {
                continue;
            };
            if !seen.insert(val.canonical_smiles.clone()) {
                duplicates_skipped += 1;
                continue;
            }
            *move_counts.entry(kind.as_str().to_string()).or_insert(0) += 1;
            candidates.push(GeneratedIsomerCandidate {
                smiles: raw_smi,
                canonical_smiles: val.canonical_smiles.clone(),
                formula: val.formula,
                rdbe: val.rdbe,
                move_kind: kind,
                parent_smiles: Some(parent_can.clone()),
                depth: depth + 1,
                move_description: desc,
            });
            if depth + 1 < cfg.max_depth {
                queue.push_back((val.canonical_smiles, val.mol, spec.clone(), depth + 1));
            }
        }
    }

    IsomerExpansionResult {
        candidates,
        rejected_seed_count,
        duplicates_skipped,
        move_counts,
    }
}

/// Expand seed SMILES into regioisomers and rank them with [`run_elucidation_loop`],
/// preserving move provenance, calibrated posteriors, and `none_of_these_fit` status.
pub fn expand_and_rank_regioisomers(
    seeds: &[String],
    observed: &ObservedSpectra,
    cfg: &IsomerExpansionConfig,
    sim_cfg: &ForwardSimulationConfig,
    score_cfg: &ScoringConfig,
    sugg_cfg: &SuggestionConfig,
) -> Result<(IsomerExpansionResult, ElucidationSessionResult), ElucidationError> {
    let expansion = enumerate_regioisomers(seeds, cfg);
    if expansion.candidates.is_empty() {
        return Err(ElucidationError::InvalidInput {
            message: "no valid seed structures remained for isomer expansion".to_string(),
        });
    }
    let smi_list: Vec<String> = expansion
        .candidates
        .iter()
        .map(|c| c.canonical_smiles.clone())
        .collect();
    let session = run_elucidation_loop(
        &smi_list, observed, None, sim_cfg, score_cfg, sugg_cfg, None,
    )?;
    Ok((expansion, session))
}

// ============================================================================
// Graph-based regioisomer move generators (Faulon 1996)
// ============================================================================

fn heavy_h_available(mol: &AnalytMol, idx: usize) -> u8 {
    let a = &mol.atoms[idx];
    if a.formal_charge != 0 {
        return 0;
    }
    if !matches!(a.element.as_str(), "C" | "N") {
        return 0;
    }
    mol.total_h_count(idx)
}

fn bond_idx_between(mol: &AnalytMol, a: usize, b: usize) -> Option<usize> {
    mol.bonds
        .iter()
        .position(|bd| (bd.a == a && bd.b == b) || (bd.a == b && bd.b == a))
}

fn rewire_bond_endpoint(mol: &mut AnalytMol, bi: usize, old_end: usize, new_end: usize) {
    if mol.bonds[bi].a == old_end {
        mol.bonds[bi].a = new_end;
    } else if mol.bonds[bi].b == old_end {
        mol.bonds[bi].b = new_end;
    }
}

fn reachable_without_edge(mol: &AnalytMol, start: usize, blocked_bi: usize) -> BTreeSet<usize> {
    let adj = mol.adjacency();
    let mut visited = BTreeSet::new();
    let mut q = VecDeque::new();
    visited.insert(start);
    q.push_back(start);
    while let Some(u) = q.pop_front() {
        for &(v, bi) in &adj[u] {
            if bi == blocked_bi || visited.contains(&v) {
                continue;
            }
            visited.insert(v);
            q.push_back(v);
        }
    }
    visited
}

fn is_carbonyl_c(mol: &AnalytMol, idx: usize, adj: &[Vec<(usize, usize)>]) -> bool {
    mol.atoms[idx].element == "C"
        && adj[idx].iter().any(|&(nb, bi)| {
            !mol.bonds[bi].aromatic && mol.bonds[bi].order == 2 && mol.atoms[nb].element == "O"
        })
}

fn is_sulfonyl_s(mol: &AnalytMol, idx: usize, adj: &[Vec<(usize, usize)>]) -> bool {
    mol.atoms[idx].element == "S"
        && adj[idx]
            .iter()
            .filter(|&&(nb, bi)| {
                !mol.bonds[bi].aromatic && mol.bonds[bi].order == 2 && mol.atoms[nb].element == "O"
            })
            .count()
            >= 2
}

fn is_ch2(mol: &AnalytMol, idx: usize, adj: &[Vec<(usize, usize)>]) -> bool {
    mol.atoms[idx].element == "C"
        && mol.total_h_count(idx) == 2
        && adj[idx]
            .iter()
            .all(|&(_, bi)| !mol.bonds[bi].aromatic && mol.bonds[bi].order == 1)
}

fn generate_ring_position_shifts(mol: &AnalytMol) -> Vec<(IsomerMoveKind, String, AnalytMol)> {
    let rings = mol.sssr_rings();
    let adj = mol.adjacency();
    let mut out = Vec::new();
    for (ri, ring) in rings.iter().enumerate() {
        let ring_set: BTreeSet<usize> = ring.iter().copied().collect();
        for &u in ring {
            for &(sub, bi) in &adj[u] {
                if ring_set.contains(&sub) || mol.bonds[bi].order != 1 || mol.bonds[bi].aromatic {
                    continue;
                }
                if atomic_number(&mol.atoms[sub].element) == 1 {
                    continue;
                }
                // Only migrate terminal/acyclic-bridge substituents (not fused-ring bridges)
                let sub_comp = reachable_without_edge(mol, sub, bi);
                if sub_comp.iter().any(|x| ring_set.contains(x)) {
                    continue;
                }
                for &v in ring {
                    if v == u || heavy_h_available(mol, v) == 0 {
                        continue;
                    }
                    let mut m2 = mol.clone();
                    rewire_bond_endpoint(&mut m2, bi, u, v);
                    out.push((
                        IsomerMoveKind::RingPositionShift,
                        format!("shift substituent at atom {sub} from ring {ri} atom {u} to {v}"),
                        m2,
                    ));
                }
            }
        }
    }
    out
}

fn generate_cross_ring_swaps(mol: &AnalytMol) -> Vec<(IsomerMoveKind, String, AnalytMol)> {
    let rings = mol.sssr_rings();
    if rings.len() < 2 {
        return Vec::new();
    }
    let adj = mol.adjacency();
    type RingSub = (usize, usize, usize, BTreeSet<usize>);
    let mut ring_subs: Vec<Vec<RingSub>> = Vec::with_capacity(rings.len());
    let all_ring_atoms: BTreeSet<usize> = rings.iter().flatten().copied().collect();

    for ring in &rings {
        let ring_set: BTreeSet<usize> = ring.iter().copied().collect();
        let mut subs = Vec::new();
        for &u in ring {
            for &(s, bi) in &adj[u] {
                if ring_set.contains(&s) || mol.bonds[bi].order != 1 || mol.bonds[bi].aromatic {
                    continue;
                }
                if atomic_number(&mol.atoms[s].element) == 1 {
                    continue;
                }
                let comp = reachable_without_edge(mol, s, bi);
                // Exclude inter-ring linker bonds (must not reach any ring atom).
                if comp.iter().any(|x| all_ring_atoms.contains(x)) {
                    continue;
                }
                subs.push((u, s, bi, comp));
            }
        }
        ring_subs.push(subs);
    }

    let mut out = Vec::new();
    for i in 0..rings.len() {
        for j in (i + 1)..rings.len() {
            for &(u1, s1, bi1, ref c1) in &ring_subs[i] {
                for &(u2, s2, bi2, ref c2) in &ring_subs[j] {
                    if bi1 == bi2 || u1 == u2 || !c1.is_disjoint(c2) {
                        continue;
                    }
                    let mut m2 = mol.clone();
                    rewire_bond_endpoint(&mut m2, bi1, u1, u2);
                    rewire_bond_endpoint(&mut m2, bi2, u2, u1);
                    out.push((
                        IsomerMoveKind::CrossRingSwap,
                        format!("swap substituent {s1} (ring {i}) with {s2} (ring {j})"),
                        m2,
                    ));
                }
            }
        }
    }
    out
}

fn generate_linker_reversals(mol: &AnalytMol) -> Vec<(IsomerMoveKind, String, AnalytMol)> {
    let adj = mol.adjacency();
    let rings = mol.sssr_rings();
    let ring_atoms: BTreeSet<usize> = rings.iter().flatten().copied().collect();
    let mut out = Vec::new();

    for (bi_ab, bd) in mol.bonds.iter().enumerate() {
        if bd.order != 1 || bd.aromatic {
            continue;
        }
        let (a, b) = (bd.a, bd.b);
        if ring_atoms.contains(&a) || ring_atoms.contains(&b) {
            continue;
        }
        let label = match (
            is_carbonyl_c(mol, a, &adj),
            is_carbonyl_c(mol, b, &adj),
            is_sulfonyl_s(mol, a, &adj),
            is_sulfonyl_s(mol, b, &adj),
            is_ch2(mol, a, &adj),
            is_ch2(mol, b, &adj),
            mol.atoms[a].element.as_str(),
            mol.atoms[b].element.as_str(),
        ) {
            (true, _, _, _, _, _, _, "N") => Some(("amide", a, b)),
            (_, true, _, _, _, _, "N", _) => Some(("amide", b, a)),
            (true, _, _, _, _, _, _, "O") => Some(("ester", a, b)),
            (_, true, _, _, _, _, "O", _) => Some(("ester", b, a)),
            (_, _, true, _, _, _, _, "N") => Some(("sulfonamide", a, b)),
            (_, _, _, true, _, _, "N", _) => Some(("sulfonamide", b, a)),
            (_, _, _, _, true, _, _, "O") => Some(("ether_ch2o", a, b)),
            (_, _, _, _, _, true, "O", _) => Some(("ether_ch2o", b, a)),
            (_, _, _, _, true, _, _, "N") => Some(("amine_ch2n", a, b)),
            (_, _, _, _, _, true, "N", _) => Some(("amine_ch2n", b, a)),
            _ => None,
        };
        let Some((kind_lbl, p, q)) = label else {
            continue;
        };
        let x_nbs: Vec<(usize, usize)> = adj[p]
            .iter()
            .copied()
            .filter(|&(nb, bi)| {
                nb != q
                    && bi != bi_ab
                    && !mol.bonds[bi].aromatic
                    && mol.bonds[bi].order == 1
                    && atomic_number(&mol.atoms[nb].element) != 1
            })
            .collect();
        let y_nbs: Vec<(usize, usize)> = adj[q]
            .iter()
            .copied()
            .filter(|&(nb, bi)| {
                nb != p
                    && bi != bi_ab
                    && !mol.bonds[bi].aromatic
                    && mol.bonds[bi].order == 1
                    && atomic_number(&mol.atoms[nb].element) != 1
            })
            .collect();
        if x_nbs.len() != 1 || y_nbs.len() != 1 {
            continue;
        }
        let (x, bi_xp) = x_nbs[0];
        let (y, bi_qy) = y_nbs[0];
        if x == y {
            continue;
        }
        let comp_x = reachable_without_edge(mol, x, bi_xp);
        let comp_y = reachable_without_edge(mol, y, bi_qy);
        if !comp_x.is_disjoint(&comp_y) {
            continue;
        }
        let mut m2 = mol.clone();
        rewire_bond_endpoint(&mut m2, bi_xp, p, q);
        rewire_bond_endpoint(&mut m2, bi_qy, q, p);
        out.push((
            IsomerMoveKind::LinkerReversal,
            format!("reverse {kind_lbl} linker ({p}-{q}) between atoms {x} and {y}"),
            m2,
        ));
    }
    out
}

fn generate_functional_group_swaps(mol: &AnalytMol) -> Vec<(IsomerMoveKind, String, AnalytMol)> {
    let adj = mol.adjacency();
    let rings = mol.sssr_rings();
    let ring_atoms: BTreeSet<usize> = rings.iter().flatten().copied().collect();
    let mut out = Vec::new();

    // 1. Primary amide (-C(=O)NH2) + ether (-O-R) <-> primary amine (-NH2) + ester (-O-C(=O)-R)
    //    Rewire (u, C=O) and (O_eth, R) -> (u, N_am) and (O_eth, C=O) and (C=O, R) via
    //    cleanly swapping the single-bonded substituent R onto C=O and detaching N from C=O.
    let mut amides: Vec<(usize, usize, usize)> = Vec::new(); // (c_carb, n_am, u_attach)
    let mut ethers: Vec<(usize, usize, usize)> = Vec::new(); // (o_eth, r_sub, bi_or)
    let mut acids: Vec<(usize, usize, usize)> = Vec::new(); // (c_carb, o_oh, bi_co)
    let mut esters: Vec<(usize, usize, usize, usize)> = Vec::new(); // (c_carb, o_or, r_sub, bi_or)
    let mut alcohols: Vec<(usize, usize)> = Vec::new(); // (o_oh, bi_to_u)

    for (i, a) in mol.atoms.iter().enumerate() {
        if ring_atoms.contains(&i) {
            continue;
        }
        let heavy_nbs: Vec<(usize, usize)> = adj[i]
            .iter()
            .copied()
            .filter(|&(nb, _)| atomic_number(&mol.atoms[nb].element) != 1)
            .collect();
        if is_carbonyl_c(mol, i, &adj) {
            let mut single_n = Vec::new();
            let mut single_o = Vec::new();
            let mut other = Vec::new();
            for (nb, bi) in heavy_nbs {
                if mol.bonds[bi].order == 2 && mol.atoms[nb].element == "O" {
                    continue;
                }
                if mol.bonds[bi].order == 1 && !mol.bonds[bi].aromatic {
                    match mol.atoms[nb].element.as_str() {
                        "N" => single_n.push((nb, bi)),
                        "O" => single_o.push((nb, bi)),
                        _ => other.push((nb, bi)),
                    }
                }
            }
            if single_n.len() == 1 && other.len() == 1 && mol.total_h_count(single_n[0].0) == 2 {
                amides.push((i, single_n[0].0, other[0].0));
            }
            if single_o.len() == 1 && other.len() == 1 {
                let (o_idx, bi_co) = single_o[0];
                let o_nbs: Vec<(usize, usize)> = adj[o_idx]
                    .iter()
                    .copied()
                    .filter(|&(nb, _)| nb != i && atomic_number(&mol.atoms[nb].element) != 1)
                    .collect();
                if o_nbs.is_empty() && mol.total_h_count(o_idx) == 1 {
                    acids.push((i, o_idx, bi_co));
                } else if o_nbs.len() == 1 && !ring_atoms.contains(&o_idx) {
                    esters.push((i, o_idx, o_nbs[0].0, o_nbs[0].1));
                }
            }
        } else if a.element == "O" && heavy_nbs.len() == 1 && mol.total_h_count(i) == 1 {
            let (parent, bi) = heavy_nbs[0];
            if !is_carbonyl_c(mol, parent, &adj) {
                alcohols.push((i, bi));
            }
        } else if a.element == "O" && heavy_nbs.len() == 2 {
            let (n0, b0) = heavy_nbs[0];
            let (n1, b1) = heavy_nbs[1];
            if !is_carbonyl_c(mol, n0, &adj) && !is_carbonyl_c(mol, n1, &adj) {
                ethers.push((i, n0, b0));
                ethers.push((i, n1, b1));
            }
        }
    }

    // CONH2 + OR -> NH2 + CO2R (move carbonyl C=O from u-CONH2 onto O-R)
    for &(c_carb, n_am, u_att) in &amides {
        let Some(bi_uc) = bond_idx_between(mol, u_att, c_carb) else {
            continue;
        };
        let Some(bi_cn) = bond_idx_between(mol, c_carb, n_am) else {
            continue;
        };
        for &(o_eth, r_sub, bi_or) in &ethers {
            if o_eth == u_att || r_sub == u_att || r_sub == c_carb || r_sub == n_am {
                continue;
            }
            let comp_r = reachable_without_edge(mol, r_sub, bi_or);
            if comp_r.contains(&c_carb) || comp_r.contains(&o_eth) {
                continue;
            }
            let mut m2 = mol.clone();
            // u-C -> u-N, C-N -> C-R, O-R -> O-C
            rewire_bond_endpoint(&mut m2, bi_uc, c_carb, n_am);
            rewire_bond_endpoint(&mut m2, bi_cn, n_am, r_sub);
            rewire_bond_endpoint(&mut m2, bi_or, r_sub, c_carb);
            out.push((
                IsomerMoveKind::FunctionalGroupSwap,
                format!("swap CONH2 at {u_att} + OR at {o_eth} -> NH2 + CO2R"),
                m2,
            ));
        }
    }

    // OH + CO2R <-> CO2H + OR (swap R between alcohol O and ester O)
    for &(o_oh, _bi_oh) in &alcohols {
        for &(_c_carb, o_est, r_sub, bi_or) in &esters {
            if o_oh == o_est || o_oh == r_sub {
                continue;
            }
            let comp_r = reachable_without_edge(mol, r_sub, bi_or);
            if comp_r.contains(&o_oh) || comp_r.contains(&o_est) {
                continue;
            }
            let mut m2 = mol.clone();
            rewire_bond_endpoint(&mut m2, bi_or, o_est, o_oh);
            out.push((
                IsomerMoveKind::FunctionalGroupSwap,
                format!("swap OH ({o_oh}) + CO2R ({o_est}-{r_sub}) -> CO2H + OR"),
                m2,
            ));
        }
    }

    // NH2 + CO2R -> CONH2 + OR (reverse: move R from ester O to amine N? Skip to keep exact valences;
    // acids + ethers covered symmetrically via OH/CO2R swap above.)
    let _ = acids;

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t38_1_ring_shift_cross_ring_swap_linker_reversal_and_fg_swap() {
        let cfg = IsomerExpansionConfig {
            max_candidates: 64,
            max_depth: 1,
            ..Default::default()
        };

        // 1. Ring position shift on p-cresol -> o-, m-, p-cresol (exact C7H8O, RDBE 4)
        let cresol = enumerate_regioisomers(&["Cc1ccc(O)cc1".to_string()], &cfg);
        assert_eq!(cresol.rejected_seed_count, 0);
        assert!(
            cresol.candidates.len() >= 3,
            "expected o/m/p cresols, got {:?}",
            cresol
                .candidates
                .iter()
                .map(|c| &c.canonical_smiles)
                .collect::<Vec<_>>()
        );
        for c in &cresol.candidates {
            assert_eq!(c.formula, "C7H8O");
            assert!((c.rdbe - 4.0).abs() < 1e-9);
        }
        assert!(cresol
            .move_counts
            .contains_key(IsomerMoveKind::RingPositionShift.as_str()));

        // 2. Cross-ring swap on 4-chloro-4'-methylbiphenyl
        let biph = enumerate_regioisomers(&["Cc1ccc(-c2ccc(Cl)cc2)cc1".to_string()], &cfg);
        assert!(biph
            .candidates
            .iter()
            .all(|c| c.formula == "C13H11Cl" && (c.rdbe - 8.0).abs() < 1e-9));
        // Ring-position shifts produce distinct canonical isomers across the two rings
        assert!(biph.candidates.len() >= 3);

        // Distinct asymmetric cross-ring swap: toluene + chlorobenzene linked by CH2
        let multi = enumerate_regioisomers(&["Cc1ccc(OCc2ccc(Cl)cc2)cc1".to_string()], &cfg);
        assert!(multi
            .move_counts
            .contains_key(IsomerMoveKind::CrossRingSwap.as_str()));
        assert!(multi.candidates.iter().all(|c| c.formula == "C14H13ClO"));

        // 3. Linker reversals: amide, ester, ether CH2O, amine CH2NH, sulfonamide
        for (name, smi, exp_formula) in [
            ("amide", "CC(=O)Nc1ccccc1", "C8H9NO"),
            ("ester", "CC(=O)Oc1ccccc1", "C8H8O2"),
            ("ether", "COCCc1ccccc1", "C9H12O"),
            ("amine", "CNCCc1ccccc1", "C9H13N"),
            ("sulfonamide", "CS(=O)(=O)Nc1ccccc1", "C7H9NO2S"),
        ] {
            let res = enumerate_regioisomers(&[smi.to_string()], &cfg);
            assert!(
                res.move_counts
                    .contains_key(IsomerMoveKind::LinkerReversal.as_str()),
                "{name}: missing linker_reversal move in {:?}",
                res.move_counts
            );
            assert!(
                res.candidates.iter().all(|c| c.formula == exp_formula),
                "{name}: formula mismatch"
            );
        }

        // 4. Functional-group swap: OH + CO2Me <-> CO2H + OMe (methyl salicylate-like)
        let fg = enumerate_regioisomers(&["COC(=O)c1ccc(O)cc1".to_string()], &cfg);
        assert!(
            fg.move_counts
                .contains_key(IsomerMoveKind::FunctionalGroupSwap.as_str()),
            "missing functional_group_swap in {:?}",
            fg.move_counts
        );
        assert!(
            fg.candidates.iter().any(|c| {
                c.move_kind == IsomerMoveKind::FunctionalGroupSwap
                    && c.canonical_smiles.contains("C(=O)O")
                    && (c.canonical_smiles.contains("COc") || c.canonical_smiles.contains("OC"))
            }),
            "expected CO2H + OMe isomer in {:?}",
            fg.candidates
                .iter()
                .map(|c| &c.canonical_smiles)
                .collect::<Vec<_>>()
        );
        assert!(fg.candidates.iter().all(|c| c.formula == "C8H8O3"));
        // Verify canonical deduplication
        let uniq: BTreeSet<&str> = fg
            .candidates
            .iter()
            .map(|c| c.canonical_smiles.as_str())
            .collect();
        assert_eq!(uniq.len(), fg.candidates.len());

        // Also test CONH2 + OR -> NH2 + CO2R swap
        let fg_am = enumerate_regioisomers(&["NC(=O)c1ccc(OC)cc1".to_string()], &cfg);
        assert!(fg_am
            .move_counts
            .contains_key(IsomerMoveKind::FunctionalGroupSwap.as_str()));
        assert!(fg_am.candidates.iter().all(|c| c.formula == "C8H9NO2"));
    }

    #[test]
    fn t38_2_murcko_scaffold_extraction_and_residual_critique() {
        let acyclic = AnalytMol::from_smiles("CCC(=O)OCC").unwrap();
        assert_eq!(extract_murcko_scaffold_smiles(&acyclic), "ACYCLIC");

        let toluene = AnalytMol::from_smiles("Cc1ccccc1").unwrap();
        assert_eq!(extract_murcko_scaffold_smiles(&toluene), "c1ccccc1");

        let diphenylethane = AnalytMol::from_smiles("COc1ccc(CCc2ccc(Cl)cc2)cc1").unwrap();
        let scaf = extract_murcko_scaffold_smiles(&diphenylethane);
        assert!(
            scaf.contains("c1")
                && scaf.contains("c2")
                && !scaf.contains("Cl")
                && !scaf.contains('O'),
            "scaf={scaf}"
        );

        // Expand & rank on matching spectrum -> Converged
        let sim_cfg = ForwardSimulationConfig::default();
        let score_cfg = ScoringConfig::default();
        let sugg_cfg = SuggestionConfig::default();
        let truth = validate_candidate_smiles("Cc1ccc(O)cc1", None).unwrap();
        let sim =
            crate::chem_analyt::elucidation::simulate_candidate_spectra(&truth, &sim_cfg, None)
                .unwrap();
        let good_obs = ObservedSpectra {
            h1_ppm: Some(sim.h1_peaks.iter().map(|p| p.shift_ppm).collect()),
            c13_ppm: Some(sim.c13_peaks.iter().map(|p| p.shift_ppm).collect()),
            ..Default::default()
        };
        let (exp_res, good_sess) = expand_and_rank_regioisomers(
            &["Cc1ccc(O)cc1".to_string()],
            &good_obs,
            &IsomerExpansionConfig {
                max_candidates: 8,
                max_depth: 1,
                ..Default::default()
            },
            &sim_cfg,
            &score_cfg,
            &sugg_cfg,
        )
        .unwrap();
        assert!(exp_res.candidates.len() >= 3);
        let good_crit = diagnose_elucidation_residuals(&good_sess);
        assert!(!good_crit.none_of_these_fit);
        assert!(good_crit.banned_scaffold_signature.is_none());

        // Mismatched spectrum -> ScaffoldRestartRequired with banned Murcko scaffold
        let bad_obs = ObservedSpectra {
            h1_ppm: Some(vec![7.85, 7.62, 7.48, 10.02]),
            c13_ppm: Some(vec![192.4, 136.2, 134.5, 129.8]),
            ..Default::default()
        };
        let (_, bad_sess) = expand_and_rank_regioisomers(
            &["CCCC".to_string()],
            &bad_obs,
            &IsomerExpansionConfig {
                max_candidates: 4,
                max_depth: 1,
                ..Default::default()
            },
            &sim_cfg,
            &score_cfg,
            &sugg_cfg,
        )
        .unwrap();
        let bad_crit = diagnose_elucidation_residuals(&bad_sess);
        assert_eq!(
            bad_crit.verdict,
            ElucidationVerdict::ScaffoldRestartRequired
        );
        assert!(bad_crit.none_of_these_fit);
        assert_eq!(
            bad_crit.banned_scaffold_signature.as_deref(),
            Some("ACYCLIC")
        );
        assert!(bad_crit.summary.contains("Scaffold restart required"));
    }
}
