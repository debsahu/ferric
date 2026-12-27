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
    canonicalize_elucidation_smiles, run_elucidation_loop, validate_candidate_smiles,
    CandidateValidationSpec, ElucidationError, ElucidationExperimentKind, ElucidationSessionResult,
    ElucidationVerdict, ForwardSimulationConfig, ObservedSpectra, RejectedCandidate, ScoringConfig,
    SuggestionConfig, ThroughSpaceContact,
};
use crate::chem_analyt::{atomic_number, AnalytBond, AnalytMol, AtomStereoTag, BondStereoTag};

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
    #[serde(default)]
    pub rejected_seeds: Vec<RejectedCandidate>,
    pub duplicates_skipped: usize,
    #[serde(default)]
    pub truncated: bool,
    pub move_counts: BTreeMap<String, usize>,
}

/// Extract the Bemis–Murcko molecular scaffold (Bemis & Murcko 1996) as canonical SMILES.
///
/// Recursively prunes all terminal acyclic heavy atoms (`degree <= 1` and not in any SSSR ring),
/// preserving all rings, inter-ring linkers, and terminal double-bonded exocyclic heteroatoms
/// (such as `=O`, `=S`, `=NH`) attached directly to a ring or linker atom. Returns `"ACYCLIC"`
/// when the molecule has no rings.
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

    let mut alive = is_heavy.clone();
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

    // Standard Bemis–Murcko carbonyl/heteroatom-preserving convention: keep terminal
    // heavy atoms double-bonded directly to an alive ring or linker atom (e.g. C=O, C=S, C=N).
    let mut keep = alive.clone();
    for i in 0..n {
        if keep[i] || !is_heavy[i] {
            continue;
        }
        let heavy_nbs: Vec<(usize, usize)> = adj[i]
            .iter()
            .copied()
            .filter(|&(nb, _)| is_heavy[nb])
            .collect();
        if heavy_nbs.len() == 1 {
            let (nb, bi) = heavy_nbs[0];
            if alive[nb] && mol.bonds[bi].order == 2 && !mol.bonds[bi].aromatic {
                keep[i] = true;
            }
        }
    }

    let mut old_to_new: Vec<Option<usize>> = vec![None; n];
    let mut scaf = AnalytMol::new();
    for i in 0..n {
        if !keep[i] {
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
        canonicalize_elucidation_smiles(&scaf.to_smiles())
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
            "Scaffold restart required (none_of_these_fit={}, p_none={:.2}): consider expanding regioisomers first; if none fit, consider excluding scaffold '{scaf}'; unexplained={:.0}%, max_z={max_1d_z_score:.2}, regions=[{}].",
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

fn flat_constitution_key(mol: &AnalytMol) -> String {
    let mut flat = mol.clone();
    for a in &mut flat.atoms {
        a.stereo_tag = AtomStereoTag::None;
        a.implicit_h = None;
        a.smiles_neighbor_order.clear();
    }
    for b in &mut flat.bonds {
        b.stereo = BondStereoTag::None;
    }
    canonicalize_elucidation_smiles(&flat.to_smiles())
}

/// Deterministically expand seed SMILES into exact-formula, valence-valid constitutional isomers.
///
/// Always validates and preserves every valid supplied seed even when `seeds.len() > cfg.max_candidates`
/// (setting `truncated = true` instead of silently dropping user seeds). Enforces `validation_spec`
/// (formula, exact mass, neutrality) on both seeds and generated expansions, and records every
/// rejected seed in `rejected_seeds`.
///
/// User-supplied stereoisomers are preserved as distinct candidates, while any *generated* isomer
/// whose stereo-stripped constitution matches a seed or an already-generated isomer is skipped
/// (preventing a stereochemical seed from being duplicated as its flat counterpart).
pub fn enumerate_regioisomers(
    seeds: &[String],
    validation_spec: Option<&CandidateValidationSpec>,
    cfg: &IsomerExpansionConfig,
) -> IsomerExpansionResult {
    let mut candidates = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut seen_constitutions: BTreeSet<String> = BTreeSet::new();
    let mut move_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut queue: VecDeque<(String, AnalytMol, CandidateValidationSpec, usize)> = VecDeque::new();
    let mut rejected_seeds: Vec<RejectedCandidate> = Vec::new();
    let mut duplicates_skipped = 0usize;
    let mut truncated = false;

    let base_spec = CandidateValidationSpec {
        expected_formula: validation_spec.and_then(|s| s.expected_formula.clone()),
        expected_exact_mass_da: validation_spec.and_then(|s| s.expected_exact_mass_da),
        exact_mass_tol_da: validation_spec.and_then(|s| s.exact_mass_tol_da),
        require_neutral: cfg.require_neutral || validation_spec.is_some_and(|s| s.require_neutral),
    };

    // Always validate and retain every valid supplied seed (never drop seeds at max_candidates).
    for raw in seeds {
        let validated = match validate_candidate_smiles(raw, Some(&base_spec)) {
            Ok(v) => v,
            Err(e) => {
                rejected_seeds.push(RejectedCandidate {
                    smiles: raw.clone(),
                    error_code: e.code().to_string(),
                    reason: e.to_string(),
                });
                continue;
            }
        };
        if !seen.insert(validated.canonical_smiles.clone()) {
            duplicates_skipped += 1;
            continue;
        }
        seen_constitutions.insert(flat_constitution_key(&validated.mol));
        let spec = CandidateValidationSpec {
            expected_formula: Some(validated.formula.clone()),
            expected_exact_mass_da: base_spec.expected_exact_mass_da,
            exact_mass_tol_da: base_spec.exact_mass_tol_da,
            require_neutral: base_spec.require_neutral,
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

    if candidates.len() > cfg.max_candidates {
        truncated = true;
    }

    while let Some((parent_can, parent_mol, spec, depth)) = queue.pop_front() {
        if depth >= cfg.max_depth {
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
            for a in &mut mol_cand.atoms {
                a.implicit_h = None;
                a.smiles_neighbor_order.clear();
            }
            let raw_smi = mol_cand.to_smiles();
            let Ok(val) = validate_candidate_smiles(&raw_smi, Some(&spec)) else {
                continue;
            };
            let const_key = flat_constitution_key(&val.mol);
            if seen.contains(&val.canonical_smiles) || seen_constitutions.contains(&const_key) {
                duplicates_skipped += 1;
                continue;
            }
            if candidates.len() >= cfg.max_candidates {
                truncated = true;
                break;
            }
            seen.insert(val.canonical_smiles.clone());
            seen_constitutions.insert(const_key);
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
        if truncated {
            break;
        }
    }

    let rejected_seed_count = rejected_seeds.len();
    IsomerExpansionResult {
        candidates,
        rejected_seed_count,
        rejected_seeds,
        duplicates_skipped,
        truncated,
        move_counts,
    }
}

/// Expand seed SMILES into regioisomers and rank them with [`run_elucidation_loop`],
/// preserving `validation_spec`, rejected seeds, `through_space_by_smiles`, move provenance,
/// calibrated posteriors, and `none_of_these_fit` status.
#[allow(clippy::too_many_arguments)]
pub fn expand_and_rank_regioisomers(
    seeds: &[String],
    observed: &ObservedSpectra,
    validation_spec: Option<&CandidateValidationSpec>,
    cfg: &IsomerExpansionConfig,
    sim_cfg: &ForwardSimulationConfig,
    score_cfg: &ScoringConfig,
    sugg_cfg: &SuggestionConfig,
    through_space_by_smiles: Option<&BTreeMap<String, Vec<ThroughSpaceContact>>>,
) -> Result<(IsomerExpansionResult, ElucidationSessionResult), ElucidationError> {
    if seeds.is_empty() {
        return Err(ElucidationError::InvalidInput {
            message: "no seed structures supplied for isomer expansion".to_string(),
        });
    }
    let expansion = enumerate_regioisomers(seeds, validation_spec, cfg);
    // Preserve raw seed SMILES for depth-0 entries so raw-keyed `through_space_by_smiles` matches.
    let smi_list: Vec<String> = expansion
        .candidates
        .iter()
        .map(|c| {
            if c.depth == 0 {
                c.smiles.clone()
            } else {
                c.canonical_smiles.clone()
            }
        })
        .collect();
    let mut session = run_elucidation_loop(
        &smi_list,
        observed,
        validation_spec,
        sim_cfg,
        score_cfg,
        sugg_cfg,
        through_space_by_smiles,
    )?;
    if !expansion.rejected_seeds.is_empty() {
        let mut merged = expansion.rejected_seeds.clone();
        merged.append(&mut session.rejected_candidates);
        session.rejected_candidates = merged;
        let rej_n = session.rejected_candidates.len();
        if session.ranked_candidates.is_empty() {
            session.summary_note = format!("No valid candidates remained ({rej_n} rejected).");
        } else if !session.summary_note.contains("rejected during validation") {
            session.summary_note.push_str(&format!(
                " {rej_n} candidate(s) rejected during validation."
            ));
        }
    }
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
    let mut amines: Vec<(usize, usize, usize)> = Vec::new(); // (n_am, u_attach, bi_un)
    let mut ethers: Vec<(usize, usize, usize)> = Vec::new(); // (o_eth, r_sub, bi_or)
    let mut acids: Vec<(usize, usize, usize)> = Vec::new(); // (c_carb, o_oh, bi_co)
                                                            // (c_carb, o_or, r_sub, bi_or, v_att, bi_vc, bi_co)
    let mut esters: Vec<(usize, usize, usize, usize, usize, usize, usize)> = Vec::new();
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
                let (v_att, bi_vc) = other[0];
                let o_nbs: Vec<(usize, usize)> = adj[o_idx]
                    .iter()
                    .copied()
                    .filter(|&(nb, _)| nb != i && atomic_number(&mol.atoms[nb].element) != 1)
                    .collect();
                if o_nbs.is_empty() && mol.total_h_count(o_idx) == 1 {
                    acids.push((i, o_idx, bi_co));
                } else if o_nbs.len() == 1 && !ring_atoms.contains(&o_idx) {
                    esters.push((i, o_idx, o_nbs[0].0, o_nbs[0].1, v_att, bi_vc, bi_co));
                }
            }
        } else if a.element == "N" && heavy_nbs.len() == 1 && mol.total_h_count(i) == 2 {
            let (u_att, bi_un) = heavy_nbs[0];
            if !is_carbonyl_c(mol, u_att, &adj)
                && !mol.bonds[bi_un].aromatic
                && mol.bonds[bi_un].order == 1
            {
                amines.push((i, u_att, bi_un));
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

    // CONH2 + OR -> NH2 + CO2R (move carbonyl C=O from u-CONH2 onto O-R, both orientations:
    //   (a) u-NH2 + R-C(=O)-O-v (carbonyl onto R side; e.g. 4-aminophenyl acetate)
    //   (b) u-NH2 + v-C(=O)-O-R (carbonyl inserted between v and O; e.g. methyl 4-aminobenzoate))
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
            // Orientation (a): detach r_sub from o_eth and place C=O between r_sub and o_eth.
            let comp_r = reachable_without_edge(mol, r_sub, bi_or);
            if !comp_r.contains(&c_carb) && !comp_r.contains(&o_eth) {
                let mut m2 = mol.clone();
                // u-C -> u-N, C-N -> C-R, O-R -> O-C
                rewire_bond_endpoint(&mut m2, bi_uc, c_carb, n_am);
                rewire_bond_endpoint(&mut m2, bi_cn, n_am, r_sub);
                rewire_bond_endpoint(&mut m2, bi_or, r_sub, c_carb);
                out.push((
                    IsomerMoveKind::FunctionalGroupSwap,
                    format!("swap CONH2 at {u_att} + OR at {o_eth} -> NH2 + CO2R (acyl-R)"),
                    m2,
                ));
            }
            // Orientation (b): insert C=O directly between v_att (= r_sub) and o_eth, keeping the
            // other ether substituent intact (exact inverse of NH2 + CO2R -> CONH2 + OR).
            let mut other_o_nbs = adj[o_eth]
                .iter()
                .copied()
                .filter(|&(nb, _)| nb != r_sub && atomic_number(&mol.atoms[nb].element) != 1);
            if let Some((r_keep, _)) = other_o_nbs.next() {
                if other_o_nbs.next().is_none()
                    && r_keep != c_carb
                    && r_keep != n_am
                    && r_keep != u_att
                    && r_sub != o_eth
                {
                    let mut m3 = mol.clone();
                    // u-C -> u-N, C-N -> C-O, v-O -> v-C (O-r_keep untouched)
                    rewire_bond_endpoint(&mut m3, bi_uc, c_carb, n_am);
                    rewire_bond_endpoint(&mut m3, bi_cn, n_am, o_eth);
                    rewire_bond_endpoint(&mut m3, bi_or, o_eth, c_carb);
                    out.push((
                        IsomerMoveKind::FunctionalGroupSwap,
                        format!("swap CONH2 at {u_att} + OR at {o_eth} -> NH2 + CO2R (insert C=O)"),
                        m3,
                    ));
                }
            }
        }
    }

    // NH2 + CO2R -> CONH2 + OR (reverse: move C=O from v-CO2R onto u-NH2)
    for &(n_am, u_att, bi_un) in &amines {
        for &(c_carb, o_est, r_sub, bi_or, v_att, bi_vc, bi_co) in &esters {
            if n_am == c_carb
                || n_am == o_est
                || n_am == r_sub
                || u_att == c_carb
                || u_att == o_est
                || u_att == r_sub
                || u_att == v_att
            {
                continue;
            }
            let comp_r = reachable_without_edge(mol, r_sub, bi_or);
            if comp_r.contains(&n_am)
                || comp_r.contains(&u_att)
                || comp_r.contains(&v_att)
                || comp_r.contains(&c_carb)
                || comp_r.contains(&o_est)
            {
                continue;
            }
            let mut m2 = mol.clone();
            // u-N -> u-C, v-C -> v-O, C-O -> C-N (keep O-R intact)
            rewire_bond_endpoint(&mut m2, bi_un, n_am, c_carb);
            rewire_bond_endpoint(&mut m2, bi_vc, c_carb, o_est);
            rewire_bond_endpoint(&mut m2, bi_co, o_est, n_am);
            out.push((
                IsomerMoveKind::FunctionalGroupSwap,
                format!("swap NH2 at {u_att} + CO2R at {v_att} -> CONH2 + OR"),
                m2,
            ));
        }
    }

    // OH + CO2R -> CO2H + OR (swap R between alcohol O and ester O)
    for &(o_oh, _bi_oh) in &alcohols {
        for &(_c_carb, o_est, r_sub, bi_or, _v_att, _bi_vc, _bi_co) in &esters {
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

    // CO2H + OR -> OH + CO2R (reverse: move R from ether O onto carboxylic acid O)
    for &(c_carb, o_acid, _bi_co) in &acids {
        for &(o_eth, r_sub, bi_or) in &ethers {
            if o_eth == o_acid || r_sub == c_carb || r_sub == o_acid {
                continue;
            }
            let comp_r = reachable_without_edge(mol, r_sub, bi_or);
            if comp_r.contains(&c_carb) || comp_r.contains(&o_acid) || comp_r.contains(&o_eth) {
                continue;
            }
            let mut m2 = mol.clone();
            rewire_bond_endpoint(&mut m2, bi_or, o_eth, o_acid);
            out.push((
                IsomerMoveKind::FunctionalGroupSwap,
                format!("swap CO2H ({c_carb}-{o_acid}) + OR ({o_eth}-{r_sub}) -> OH + CO2R"),
                m2,
            ));
        }
    }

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
        let cresol = enumerate_regioisomers(&["Cc1ccc(O)cc1".to_string()], None, &cfg);
        assert_eq!(cresol.rejected_seed_count, 0);
        assert!(!cresol.truncated);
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

        // A3: 3-methylpyridine expansion has zero duplicate canonical isomers.
        let pic = enumerate_regioisomers(&["Cc1cccnc1".to_string()], None, &cfg);
        let pic_uniq: BTreeSet<&str> = pic
            .candidates
            .iter()
            .map(|c| c.canonical_smiles.as_str())
            .collect();
        assert_eq!(
            pic_uniq.len(),
            pic.candidates.len(),
            "duplicate 3-methylpyridine isomers: {:?}",
            pic.candidates
                .iter()
                .map(|c| &c.canonical_smiles)
                .collect::<Vec<_>>()
        );

        // 2. Cross-ring swap on 4-chloro-4'-methylbiphenyl
        let biph = enumerate_regioisomers(&["Cc1ccc(-c2ccc(Cl)cc2)cc1".to_string()], None, &cfg);
        assert!(biph
            .candidates
            .iter()
            .all(|c| c.formula == "C13H11Cl" && (c.rdbe - 8.0).abs() < 1e-9));
        assert!(biph.candidates.len() >= 3);

        // Distinct asymmetric cross-ring swap: toluene + chlorobenzene linked by CH2O
        let multi = enumerate_regioisomers(&["Cc1ccc(OCc2ccc(Cl)cc2)cc1".to_string()], None, &cfg);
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
            let res = enumerate_regioisomers(&[smi.to_string()], None, &cfg);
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

        // 4. Functional-group swap forward: OH + CO2Me -> CO2H + OMe
        let fg = enumerate_regioisomers(&["COC(=O)c1ccc(O)cc1".to_string()], None, &cfg);
        assert!(
            fg.move_counts
                .contains_key(IsomerMoveKind::FunctionalGroupSwap.as_str()),
            "missing functional_group_swap in {:?}",
            fg.move_counts
        );
        assert!(
            fg.candidates.iter().any(|c| {
                c.move_kind == IsomerMoveKind::FunctionalGroupSwap
                    && (c.canonical_smiles.contains("C(=O)O")
                        || c.canonical_smiles.contains("C(O)=O"))
            }),
            "expected CO2H + OMe isomer in {:?}",
            fg.candidates
                .iter()
                .map(|c| &c.canonical_smiles)
                .collect::<Vec<_>>()
        );
        assert!(fg.candidates.iter().all(|c| c.formula == "C8H8O3"));
        let uniq: BTreeSet<&str> = fg
            .candidates
            .iter()
            .map(|c| c.canonical_smiles.as_str())
            .collect();
        assert_eq!(uniq.len(), fg.candidates.len());

        // B1 reverse: CO2H + OMe -> OH + CO2Me
        let expected_rev_acid = validate_candidate_smiles("COC(=O)c1ccc(O)cc1", None)
            .unwrap()
            .canonical_smiles;
        let fg_rev_acid = enumerate_regioisomers(&["OC(=O)c1ccc(OC)cc1".to_string()], None, &cfg);
        assert!(
            fg_rev_acid
                .move_counts
                .contains_key(IsomerMoveKind::FunctionalGroupSwap.as_str()),
            "missing reverse CO2H+OR swap in {:?}",
            fg_rev_acid.move_counts
        );
        assert!(
            fg_rev_acid
                .candidates
                .iter()
                .any(|c| c.canonical_smiles == expected_rev_acid),
            "expected {expected_rev_acid} from OC(=O)c1ccc(OC)cc1, got {:?}",
            fg_rev_acid
                .candidates
                .iter()
                .map(|c| &c.canonical_smiles)
                .collect::<Vec<_>>()
        );
        assert!(fg_rev_acid.candidates.iter().all(|c| c.formula == "C8H8O3"));

        // 5. Functional-group swap forward: CONH2 + OR -> NH2 + CO2R
        let fg_am = enumerate_regioisomers(&["NC(=O)c1ccc(OC)cc1".to_string()], None, &cfg);
        assert!(fg_am
            .move_counts
            .contains_key(IsomerMoveKind::FunctionalGroupSwap.as_str()));
        assert!(fg_am.candidates.iter().all(|c| c.formula == "C8H9NO2"));

        // B1 reverse: NH2 + CO2R -> CONH2 + OR
        let expected_rev_am = validate_candidate_smiles("NC(=O)c1ccc(OC)cc1", None)
            .unwrap()
            .canonical_smiles;
        let fg_rev_am = enumerate_regioisomers(&["Nc1ccc(C(=O)OC)cc1".to_string()], None, &cfg);
        assert!(
            fg_rev_am
                .move_counts
                .contains_key(IsomerMoveKind::FunctionalGroupSwap.as_str()),
            "missing reverse NH2+CO2R swap in {:?}",
            fg_rev_am.move_counts
        );
        assert!(
            fg_rev_am
                .candidates
                .iter()
                .any(|c| c.canonical_smiles == expected_rev_am),
            "expected {expected_rev_am} from Nc1ccc(C(=O)OC)cc1, got {:?}",
            fg_rev_am
                .candidates
                .iter()
                .map(|c| &c.canonical_smiles)
                .collect::<Vec<_>>()
        );
        assert!(fg_rev_am.candidates.iter().all(|c| c.formula == "C8H9NO2"));

        // D2 round-trip: 4-methoxybenzamide must generate methyl 4-aminobenzoate (CONH2+OR -> NH2+CO2R insert C=O)
        let expected_ester = validate_candidate_smiles("Nc1ccc(C(=O)OC)cc1", None)
            .unwrap()
            .canonical_smiles;
        assert!(
            fg_am
                .candidates
                .iter()
                .any(|c| c.canonical_smiles == expected_ester),
            "expected {expected_ester} from NC(=O)c1ccc(OC)cc1, got {:?}",
            fg_am
                .candidates
                .iter()
                .map(|c| &c.canonical_smiles)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn phase38_r3_c1_stereo_seed_not_duplicated_and_user_stereoisomers_preserved() {
        let cfg = IsomerExpansionConfig {
            max_candidates: 16,
            max_depth: 1,
            ..Default::default()
        };

        // C1 repro: chiral seed C[C@@H](O)c1ccccc1 expanded must NOT duplicate itself as flat CC(O)c1ccccc1.
        let exp_chiral = enumerate_regioisomers(&["C[C@@H](O)c1ccccc1".to_string()], None, &cfg);
        let flat_keys: BTreeSet<String> = exp_chiral
            .candidates
            .iter()
            .map(|c| {
                let m = AnalytMol::from_smiles(&c.canonical_smiles).unwrap();
                flat_constitution_key(&m)
            })
            .collect();
        assert_eq!(
            flat_keys.len(),
            exp_chiral.candidates.len(),
            "chiral seed duplicated its flat constitution: {:?}",
            exp_chiral
                .candidates
                .iter()
                .map(|c| &c.canonical_smiles)
                .collect::<Vec<_>>()
        );

        // User-supplied enantiomer pair MUST remain separate candidates.
        let exp_pair = enumerate_regioisomers(
            &[
                "C[C@@H](O)c1ccccc1".to_string(),
                "C[C@H](O)c1ccccc1".to_string(),
            ],
            None,
            &cfg,
        );
        let seed_count = exp_pair
            .candidates
            .iter()
            .filter(|c| c.move_kind == IsomerMoveKind::Seed)
            .count();
        assert_eq!(
            seed_count,
            2,
            "user-supplied stereoisomers must remain separate seeds: {:?}",
            exp_pair
                .candidates
                .iter()
                .map(|c| &c.canonical_smiles)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn t38_2_murcko_scaffold_extraction_and_residual_critique() {
        let acyclic = AnalytMol::from_smiles("CCC(=O)OCC").unwrap();
        assert_eq!(extract_murcko_scaffold_smiles(&acyclic), "ACYCLIC");

        let toluene = AnalytMol::from_smiles("Cc1ccccc1").unwrap();
        assert_eq!(extract_murcko_scaffold_smiles(&toluene), "c1ccccc1");

        // B3: Carbonyl-preserving Bemis-Murcko scaffold
        let benzophenone = AnalytMol::from_smiles("O=C(c1ccccc1)c1ccccc1").unwrap();
        let diphenylmethane = AnalytMol::from_smiles("c1ccc(Cc2ccccc2)cc1").unwrap();
        let scaf_bp = extract_murcko_scaffold_smiles(&benzophenone);
        let scaf_dpm = extract_murcko_scaffold_smiles(&diphenylmethane);
        assert_ne!(
            scaf_bp, scaf_dpm,
            "benzophenone scaffold must differ from diphenylmethane: {scaf_bp} vs {scaf_dpm}"
        );
        assert!(
            scaf_bp.contains('O'),
            "benzophenone must keep =O: {scaf_bp}"
        );
        let caffeine = AnalytMol::from_smiles("Cn1cnc2c1c(=O)n(C)c(=O)n2C").unwrap();
        let scaf_caf = extract_murcko_scaffold_smiles(&caffeine);
        assert_eq!(
            scaf_caf.matches('O').count(),
            2,
            "caffeine scaffold must retain both carbonyl oxygens: {scaf_caf}"
        );

        let diphenylethane = AnalytMol::from_smiles("COc1ccc(CCc2ccc(Cl)cc2)cc1").unwrap();
        let scaf = extract_murcko_scaffold_smiles(&diphenylethane);
        assert!(
            scaf.matches("c1").count() == 4
                && scaf.contains("CC")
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
            None,
            &IsomerExpansionConfig {
                max_candidates: 8,
                max_depth: 1,
                ..Default::default()
            },
            &sim_cfg,
            &score_cfg,
            &sugg_cfg,
            None,
        )
        .unwrap();
        assert!(exp_res.candidates.len() >= 3);
        let good_crit = diagnose_elucidation_residuals(&good_sess);
        assert!(!good_crit.none_of_these_fit);
        assert!(good_crit.banned_scaffold_signature.is_none());

        // Mismatched spectrum -> ScaffoldRestartRequired with advisory excluded scaffold (B2)
        let bad_obs = ObservedSpectra {
            h1_ppm: Some(vec![7.85, 7.62, 7.48, 10.02]),
            c13_ppm: Some(vec![192.4, 136.2, 134.5, 129.8]),
            ..Default::default()
        };
        let (_, bad_sess) = expand_and_rank_regioisomers(
            &["CCCC".to_string()],
            &bad_obs,
            None,
            &IsomerExpansionConfig {
                max_candidates: 4,
                max_depth: 1,
                ..Default::default()
            },
            &sim_cfg,
            &score_cfg,
            &sugg_cfg,
            None,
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
        assert!(bad_crit
            .summary
            .contains("consider expanding regioisomers first"));
        assert!(bad_crit.summary.contains("consider excluding scaffold"));
        assert!(!bad_crit.summary.contains("ban scaffold"));
    }

    #[test]
    fn phase38_r2_a1_a2_validation_spec_rejected_seeds_contacts_and_cap() {
        let sim_cfg = ForwardSimulationConfig::default();
        let score_cfg = ScoringConfig::default();
        let sugg_cfg = SuggestionConfig::default();
        let spec = CandidateValidationSpec {
            expected_formula: Some("C4H8O2".to_string()),
            require_neutral: true,
            ..Default::default()
        };
        let truth = validate_candidate_smiles("CCOC(=O)C", None).unwrap();
        let sim =
            crate::chem_analyt::elucidation::simulate_candidate_spectra(&truth, &sim_cfg, None)
                .unwrap();
        let obs = ObservedSpectra {
            h1_ppm: Some(sim.h1_peaks.iter().map(|p| p.shift_ppm).collect()),
            c13_ppm: Some(sim.c13_peaks.iter().map(|p| p.shift_ppm).collect()),
            ..Default::default()
        };

        // A1: wrong-formula and unparsable seeds are rejected and preserved.
        let (exp, sess) = expand_and_rank_regioisomers(
            &[
                "CCOC(C)=O".to_string(),
                "CCCCO".to_string(),
                "NOT_A_SMILES!!!".to_string(),
            ],
            &obs,
            Some(&spec),
            &IsomerExpansionConfig {
                max_candidates: 16,
                max_depth: 1,
                ..Default::default()
            },
            &sim_cfg,
            &score_cfg,
            &sugg_cfg,
            None,
        )
        .unwrap();
        assert_eq!(exp.rejected_seed_count, 2);
        assert_eq!(sess.rejected_candidates.len(), 2);
        assert!(sess.ranked_candidates.iter().all(|c| c.formula == "C4H8O2"));
        assert!(sess.summary_note.contains("2 candidate(s) rejected"));

        // A1: only wrong-formula seed returns 0 ranked, 1 rejected.
        let (exp_empty, sess_empty) = expand_and_rank_regioisomers(
            &["Cc1ccc(O)cc1".to_string()],
            &obs,
            Some(&spec),
            &IsomerExpansionConfig::default(),
            &sim_cfg,
            &score_cfg,
            &sugg_cfg,
            None,
        )
        .unwrap();
        assert_eq!(exp_empty.candidates.len(), 0);
        assert_eq!(sess_empty.ranked_candidates.len(), 0);
        assert_eq!(sess_empty.rejected_candidates.len(), 1);
        assert_eq!(
            sess_empty.verdict,
            ElucidationVerdict::ScaffoldRestartRequired
        );

        // A2: 5 valid C4H8O2 seeds with max_candidates=4 keeps ALL 5 (ethyl acetate last ranks #1)
        // and sets truncated=true.
        let seeds5 = vec![
            "CCC(=O)OC".to_string(),
            "CCCC(=O)O".to_string(),
            "CC(C)C(=O)O".to_string(),
            "CCOC=O".to_string(), // wrong formula if spec set, so use C4H8O2 methyl propanoate alt
            "CCOC(=O)C".to_string(),
        ];
        // Replace 4th with valid C4H8O2 isomer (1,4-dioxane: C4H8O2).
        let mut seeds5_valid = seeds5;
        seeds5_valid[3] = "C1COCCO1".to_string();
        let (exp_cap, sess_cap) = expand_and_rank_regioisomers(
            &seeds5_valid,
            &obs,
            Some(&spec),
            &IsomerExpansionConfig {
                max_candidates: 4,
                max_depth: 1,
                ..Default::default()
            },
            &sim_cfg,
            &score_cfg,
            &sugg_cfg,
            None,
        )
        .unwrap();
        assert!(
            exp_cap.truncated,
            "expected truncated=true when cap < seeds"
        );
        assert_eq!(sess_cap.ranked_candidates.len(), 5);
        assert_eq!(sess_cap.ranked_candidates[0].canonical_smiles, "CCOC(C)=O");

        // A1: through_space_contacts are forwarded through expand_and_rank_regioisomers.
        let mut contacts = BTreeMap::new();
        contacts.insert(
            "CCOC(=O)C".to_string(),
            vec![ThroughSpaceContact {
                atom_a: 0,
                atom_b: 5,
                distance_angstrom: 2.3,
            }],
        );
        let (_, sess_with_ts) = expand_and_rank_regioisomers(
            &["CCOC(=O)C".to_string()],
            &obs,
            Some(&spec),
            &IsomerExpansionConfig {
                max_candidates: 8,
                max_depth: 1,
                ..Default::default()
            },
            &sim_cfg,
            &score_cfg,
            &sugg_cfg,
            Some(&contacts),
        )
        .unwrap();
        assert!(sess_with_ts.ranked_candidates[0].simulated.used_3d_contacts);
    }
}
