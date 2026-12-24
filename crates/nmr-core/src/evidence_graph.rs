//! Auditable 3-layer cross-spectrum NMR evidence graph with explicit `Exact`,
//! `Collective`, and `Ambiguous` assignments plus mutually exclusive swap sets (`T30.5`).
//!
//! # Clean-Room Provenance & Literature Citations
//! Original clean-room relational data model grounded in peer-reviewed NMR reporting
//! and Computer-Assisted Structure Elucidation (CASE) principles:
//! - Ulrich, E. L. et al. "NMR-STAR v3.2: BMRB archive exchange format, chemical-shift
//!   referencing, and ambiguity codes", *J. Biomol. NMR* **2019**, 73, 5-9.
//! - Elyashberg, M. E.; Williams, A. J.; Blinov, K. A. *Contemporary Computer-Assisted
//!   Approaches to Molecular Structure Elucidation*, Royal Society of Chemistry, **2012**
//!   (separation of observed spectral peaks, spin/resonance nodes, and candidate structural
//!   atom/regioisomer assignments without overclaiming unresolvable stereocenters).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::chem_analyt::elucidation::ElucidationSessionResult;
use crate::chem_assign::{is_carbon_nucleus, AutoAssign1DResult};
use crate::reaction_monitor::{
    emit_drift_to_evidence_graph, MultiModalityKind, MultiModalitySlot, ReactionAnalysisSummary,
};

/// Supported 1D and 2D NMR experiment categories in an auditable evidence graph.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ExperimentKind {
    H1,
    C13,
    Hsqc,
    Hmbc,
    Cosy,
    Noesy,
    Tocsy,
    Dept135,
    Other(String),
}

/// Magnetic nucleus type attached to a resonance entity.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum EvidenceNucleus {
    H1,
    C13,
    N15,
    P31,
    F19,
    B11,
    Si29,
    Other(String),
}

/// Anchored 1D or 2D coordinate window on an experimental spectrum.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum SpectralAnchor {
    Point1D {
        ppm: f64,
        lo_ppm: f64,
        hi_ppm: f64,
    },
    Region1D {
        lo_ppm: f64,
        hi_ppm: f64,
    },
    CrossPeak2D {
        f2_ppm: f64,
        f1_ppm: f64,
        f2_tol_ppm: f64,
        f1_tol_ppm: f64,
    },
}

/// Chemical-shift referencing audit record for a spectrum or observation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReferencingAudit {
    pub reference_compound: String,
    pub f2_offset_ppm: f64,
    pub f1_offset_ppm: Option<f64>,
    pub notes: String,
}

/// Fitted multiplet summary attached to an experimental observation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultipletFitSummary {
    pub multiplicity: String,
    pub couplings_hz: Vec<f64>,
    pub fwhm_hz: Option<f64>,
    pub rms_residual: Option<f64>,
    pub r_squared: Option<f64>,
    pub integral: Option<f64>,
}

/// Layer 1: Anchored spectral observation (peak or region in 1D/2D data).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpectralObservation {
    pub id: String,
    pub experiment: ExperimentKind,
    pub experiment_label: String,
    pub anchor: SpectralAnchor,
    pub referencing: Option<ReferencingAudit>,
    pub fit_summary: Option<MultipletFitSummary>,
    pub assigned_resonance_ids: Vec<String>,
    pub notes: String,
}

/// Layer 2: Shared spin / chemical-shift resonance entity decoupling spectra from atom numbers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResonanceEntity {
    pub id: String,
    pub label: String,
    pub nucleus: EvidenceNucleus,
    pub shift_ppm: f64,
    pub sd_ppm: Option<f64>,
    pub observation_ids: Vec<String>,
}

/// Layer 3: Structural atom, symmetry group, or competing regioisomer/component target.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MolecularTarget {
    pub id: String,
    pub label: String,
    /// 0-based `Octet` / `Molecule` atom indices.
    pub atom_indices: Vec<usize>,
    /// Synchronized 1-based MOL/SDF atom numbers (`idx + 1`).
    pub sdf_atom_numbers: Vec<usize>,
    /// Optional component or competing isomer identifier (e.g., `"isomer_A"`).
    pub component_label: Option<String>,
}

/// Granularity / certainty mode for a direct resonance-to-target assignment link.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AssignmentMode {
    Exact,
    Collective,
    Ambiguous,
}

/// Direct link associating one [`ResonanceEntity`] with one [`MolecularTarget`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssignmentLink {
    pub id: String,
    pub resonance_id: String,
    pub target_id: String,
    pub mode: AssignmentMode,
    pub confidence: f64,
    pub locked: bool,
    pub rationale: String,
}

/// One resonance -> target pairing inside a mutually exclusive swap-set candidate.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct AlternativePairing {
    pub resonance_id: String,
    pub target_id: String,
}

/// One internally consistent assignment permutation within an [`AssignmentAlternativeSet`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssignmentAlternativeCandidate {
    pub candidate_id: String,
    pub pairings: Vec<AlternativePairing>,
    pub posterior_prob: Option<f64>,
    pub note: String,
}

/// Mutually exclusive assignment alternatives (e.g. unresolved diastereotopic CH2 pairs,
/// geminal methyls, or competing regioisomers) without overclaiming unobservable stereocenters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssignmentAlternativeSet {
    pub id: String,
    pub label: String,
    pub candidates: Vec<AssignmentAlternativeCandidate>,
}

/// Validation or mutation error reported by [`EvidenceGraph`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceGraphError {
    pub code: String,
    pub message: String,
}

impl fmt::Display for EvidenceGraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}", self.code, self.message)
    }
}

impl std::error::Error for EvidenceGraphError {}

fn err(code: &str, message: impl Into<String>) -> EvidenceGraphError {
    EvidenceGraphError {
        code: code.to_string(),
        message: message.into(),
    }
}

/// Schema version tag emitted by [`EvidenceGraph`].
pub const EVIDENCE_GRAPH_SCHEMA_VERSION: &str = "ferric.evidence_graph.v1";

/// Schema version tag emitted by [`ElucidationSummaryRecord`].
pub const ELUCIDATION_SUMMARY_SCHEMA_VERSION: &str = "ferric.elucidation_summary.v1";

/// Ranked candidate hypothesis captured inside an [`ElucidationSummaryRecord`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElucidationHypothesisRecord {
    pub rank: usize,
    pub canonical_smiles: String,
    pub formula: String,
    pub exact_mass_da: f64,
    pub rdbe: f64,
    pub posterior_prob: f64,
    pub log_likelihood: f64,
    pub total_cost: f64,
    pub h1_mae_ppm: Option<f64>,
    pub c13_mae_ppm: Option<f64>,
    pub matched_peaks: usize,
    pub missing_peaks: usize,
    pub spurious_peaks: usize,
}

/// Ranked next-experiment recommendation captured inside an [`ElucidationSummaryRecord`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElucidationSuggestionRecord {
    pub experiment: String,
    pub information_gain_bits: f64,
    pub already_acquired: bool,
    pub distinguishing_peak_count: usize,
    pub rationale: String,
}

/// Auditable closed-loop CASE summary attached idempotently to an [`EvidenceGraph`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElucidationSummaryRecord {
    pub id: String,
    pub schema_version: String,
    pub posterior_entropy_bits: f64,
    pub is_degenerate: bool,
    pub acquired_experiments: Vec<String>,
    pub hypotheses: Vec<ElucidationHypothesisRecord>,
    pub suggestions: Vec<ElucidationSuggestionRecord>,
    pub rejected_count: usize,
    pub notes: String,
}

/// Complete 3-layer cross-spectrum evidence graph (`Observations -> Resonances -> Targets`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvidenceGraph {
    pub schema_version: String,
    pub structure_label: Option<String>,
    pub canonical_smiles: Option<String>,
    pub observations: Vec<SpectralObservation>,
    pub resonances: Vec<ResonanceEntity>,
    pub targets: Vec<MolecularTarget>,
    pub links: Vec<AssignmentLink>,
    pub alternative_sets: Vec<AssignmentAlternativeSet>,
    #[serde(default)]
    pub multi_modality: Vec<MultiModalitySlot>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub elucidation_summaries: Vec<ElucidationSummaryRecord>,
}

impl Default for EvidenceGraph {
    fn default() -> Self {
        Self::new(None, None)
    }
}

impl EvidenceGraph {
    /// Construct an empty auditable evidence graph with canonical schema version.
    pub fn new(structure_label: Option<String>, canonical_smiles: Option<String>) -> Self {
        Self {
            schema_version: EVIDENCE_GRAPH_SCHEMA_VERSION.to_string(),
            structure_label,
            canonical_smiles,
            observations: Vec::new(),
            resonances: Vec::new(),
            targets: Vec::new(),
            links: Vec::new(),
            alternative_sets: Vec::new(),
            multi_modality: Vec::new(),
            elucidation_summaries: Vec::new(),
        }
    }

    /// Strict referential-integrity and consistency validation across all 3 layers.
    pub fn validate(&self) -> Result<(), Vec<EvidenceGraphError>> {
        let mut errors = Vec::new();

        let obs_ids = collect_unique_ids(
            self.observations.iter().map(|o| o.id.as_str()),
            "observation",
            &mut errors,
        );
        let res_ids = collect_unique_ids(
            self.resonances.iter().map(|r| r.id.as_str()),
            "resonance",
            &mut errors,
        );
        let tgt_ids = collect_unique_ids(
            self.targets.iter().map(|t| t.id.as_str()),
            "target",
            &mut errors,
        );
        collect_unique_ids(
            self.links.iter().map(|l| l.id.as_str()),
            "link",
            &mut errors,
        );
        collect_unique_ids(
            self.alternative_sets.iter().map(|a| a.id.as_str()),
            "alternative_set",
            &mut errors,
        );
        collect_unique_ids(
            self.multi_modality.iter().map(|m| m.id.as_str()),
            "multi_modality",
            &mut errors,
        );
        collect_unique_ids(
            self.elucidation_summaries.iter().map(|s| s.id.as_str()),
            "elucidation_summary",
            &mut errors,
        );

        for slot in &self.multi_modality {
            validate_multi_modality_slot(slot, &mut errors);
        }
        for summary in &self.elucidation_summaries {
            validate_elucidation_summary(summary, &mut errors);
        }

        for obs in &self.observations {
            validate_anchor(&obs.id, &obs.anchor, &mut errors);
            if let Some(ref ref_audit) = obs.referencing {
                if !ref_audit.f2_offset_ppm.is_finite()
                    || ref_audit.f1_offset_ppm.is_some_and(|v| !v.is_finite())
                {
                    errors.push(err(
                        "NON_FINITE_REFERENCING",
                        format!("observation '{}' has non-finite referencing offset", obs.id),
                    ));
                }
            }
            if let Some(ref fit) = obs.fit_summary {
                if fit.couplings_hz.iter().any(|j| !j.is_finite())
                    || fit.fwhm_hz.is_some_and(|w| !w.is_finite() || w <= 0.0)
                    || fit.rms_residual.is_some_and(|r| !r.is_finite() || r < 0.0)
                    || fit.r_squared.is_some_and(|r| !r.is_finite())
                    || fit.integral.is_some_and(|i| !i.is_finite() || i < 0.0)
                {
                    errors.push(err(
                        "INVALID_FIT_SUMMARY",
                        format!("observation '{}' has invalid MultipletFitSummary", obs.id),
                    ));
                }
            }
            for rid in &obs.assigned_resonance_ids {
                if !res_ids.contains(rid.as_str()) {
                    errors.push(err(
                        "DANGLING_RESONANCE_REF",
                        format!(
                            "observation '{}' references missing resonance '{}'",
                            obs.id, rid
                        ),
                    ));
                }
            }
        }

        for res in &self.resonances {
            if !res.shift_ppm.is_finite() {
                errors.push(err(
                    "NON_FINITE_SHIFT",
                    format!("resonance '{}' has non-finite shift_ppm", res.id),
                ));
            }
            if res.sd_ppm.is_some_and(|sd| !sd.is_finite() || sd <= 0.0) {
                errors.push(err(
                    "INVALID_SD_PPM",
                    format!("resonance '{}' has invalid sd_ppm {:?}", res.id, res.sd_ppm),
                ));
            }
            for oid in &res.observation_ids {
                if !obs_ids.contains(oid.as_str()) {
                    errors.push(err(
                        "DANGLING_OBSERVATION_REF",
                        format!(
                            "resonance '{}' references missing observation '{}'",
                            res.id, oid
                        ),
                    ));
                }
            }
        }

        let mut exact_resonances = BTreeSet::new();
        let mut exact_targets = BTreeSet::new();

        for link in &self.links {
            if !res_ids.contains(link.resonance_id.as_str()) {
                errors.push(err(
                    "DANGLING_RESONANCE_REF",
                    format!(
                        "link '{}' references missing resonance '{}'",
                        link.id, link.resonance_id
                    ),
                ));
            }
            if !tgt_ids.contains(link.target_id.as_str()) {
                errors.push(err(
                    "DANGLING_TARGET_REF",
                    format!(
                        "link '{}' references missing target '{}'",
                        link.id, link.target_id
                    ),
                ));
            }
            if !link.confidence.is_finite() || !(0.0..=1.0).contains(&link.confidence) {
                errors.push(err(
                    "INVALID_CONFIDENCE",
                    format!(
                        "link '{}' has out-of-range confidence {}",
                        link.id, link.confidence
                    ),
                ));
            }
            if link.mode == AssignmentMode::Exact {
                exact_resonances.insert(link.resonance_id.as_str());
                exact_targets.insert(link.target_id.as_str());
            }
        }

        for alt_set in &self.alternative_sets {
            if alt_set.candidates.len() < 2 {
                errors.push(err(
                    "INSUFFICIENT_ALTERNATIVES",
                    format!(
                        "alternative_set '{}' must have >= 2 distinct candidates (got {})",
                        alt_set.id,
                        alt_set.candidates.len()
                    ),
                ));
            }
            let mut cand_ids = BTreeSet::new();
            let mut seen_mappings: BTreeSet<Vec<(&str, &str)>> = BTreeSet::new();

            for cand in &alt_set.candidates {
                if cand.candidate_id.trim().is_empty()
                    || !cand_ids.insert(cand.candidate_id.as_str())
                {
                    errors.push(err(
                        "INVALID_CANDIDATE_ID",
                        format!(
                            "alternative_set '{}' has empty or duplicate candidate_id '{}'",
                            alt_set.id, cand.candidate_id
                        ),
                    ));
                }
                if cand.pairings.is_empty() {
                    errors.push(err(
                        "EMPTY_ALTERNATIVE_CANDIDATE",
                        format!(
                            "alternative_set '{}' candidate '{}' has zero pairings",
                            alt_set.id, cand.candidate_id
                        ),
                    ));
                }
                if cand
                    .posterior_prob
                    .is_some_and(|p| !p.is_finite() || !(0.0..=1.0).contains(&p))
                {
                    errors.push(err(
                        "INVALID_POSTERIOR_PROB",
                        format!(
                            "alternative_set '{}' candidate '{}' has invalid posterior_prob",
                            alt_set.id, cand.candidate_id
                        ),
                    ));
                }
                let mut cand_res = BTreeSet::new();
                let mut cand_tgt = BTreeSet::new();
                let mut norm_pairs: Vec<(&str, &str)> = Vec::with_capacity(cand.pairings.len());

                for p in &cand.pairings {
                    if !res_ids.contains(p.resonance_id.as_str()) {
                        errors.push(err(
                            "DANGLING_RESONANCE_REF",
                            format!(
                                "alternative_set '{}' references missing resonance '{}'",
                                alt_set.id, p.resonance_id
                            ),
                        ));
                    }
                    if !tgt_ids.contains(p.target_id.as_str()) {
                        errors.push(err(
                            "DANGLING_TARGET_REF",
                            format!(
                                "alternative_set '{}' references missing target '{}'",
                                alt_set.id, p.target_id
                            ),
                        ));
                    }
                    if !cand_res.insert(p.resonance_id.as_str()) {
                        errors.push(err(
                            "DUPLICATE_RESONANCE_IN_CANDIDATE",
                            format!(
                                "alternative_set '{}' candidate '{}' assigns resonance '{}' multiple times",
                                alt_set.id, cand.candidate_id, p.resonance_id
                            ),
                        ));
                    }
                    if !cand_tgt.insert(p.target_id.as_str()) {
                        errors.push(err(
                            "DUPLICATE_TARGET_IN_CANDIDATE",
                            format!(
                                "alternative_set '{}' candidate '{}' assigns target '{}' multiple times",
                                alt_set.id, cand.candidate_id, p.target_id
                            ),
                        ));
                    }
                    if exact_resonances.contains(p.resonance_id.as_str()) {
                        errors.push(err(
                            "EXACT_VS_ALTERNATIVE_CONFLICT",
                            format!(
                                "resonance '{}' cannot hold both an Exact AssignmentLink and active alternative_set '{}'",
                                p.resonance_id, alt_set.id
                            ),
                        ));
                    }
                    if exact_targets.contains(p.target_id.as_str()) {
                        errors.push(err(
                            "EXACT_VS_ALTERNATIVE_CONFLICT",
                            format!(
                                "target '{}' cannot hold both an Exact AssignmentLink and active alternative_set '{}'",
                                p.target_id, alt_set.id
                            ),
                        ));
                    }
                    norm_pairs.push((p.resonance_id.as_str(), p.target_id.as_str()));
                }
                norm_pairs.sort_unstable();
                if !seen_mappings.insert(norm_pairs) {
                    errors.push(err(
                        "DUPLICATE_ALTERNATIVE_MAPPING",
                        format!(
                            "alternative_set '{}' contains identical candidate mappings (candidate '{}')",
                            alt_set.id, cand.candidate_id
                        ),
                    ));
                }
            }
        }

        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }

    /// Add an observation and validate referential integrity atomically.
    pub fn add_observation(&mut self, obs: SpectralObservation) -> Result<(), EvidenceGraphError> {
        self.observations.push(obs);
        if let Err(mut errs) = self.validate() {
            self.observations.pop();
            return Err(errs.remove(0));
        }
        Ok(())
    }

    /// Add a resonance entity and validate referential integrity atomically.
    pub fn add_resonance(&mut self, res: ResonanceEntity) -> Result<(), EvidenceGraphError> {
        self.resonances.push(res);
        if let Err(mut errs) = self.validate() {
            self.resonances.pop();
            return Err(errs.remove(0));
        }
        Ok(())
    }

    /// Add a molecular target and validate referential integrity atomically.
    pub fn add_target(&mut self, target: MolecularTarget) -> Result<(), EvidenceGraphError> {
        self.targets.push(target);
        if let Err(mut errs) = self.validate() {
            self.targets.pop();
            return Err(errs.remove(0));
        }
        Ok(())
    }

    /// Add an assignment link and validate referential integrity & conflict rules atomically.
    pub fn add_link(&mut self, link: AssignmentLink) -> Result<(), EvidenceGraphError> {
        self.links.push(link);
        if let Err(mut errs) = self.validate() {
            self.links.pop();
            return Err(errs.remove(0));
        }
        Ok(())
    }

    /// Add a mutually exclusive swap-set alternative and validate atomically.
    pub fn add_alternative_set(
        &mut self,
        alt_set: AssignmentAlternativeSet,
    ) -> Result<(), EvidenceGraphError> {
        self.alternative_sets.push(alt_set);
        if let Err(mut errs) = self.validate() {
            self.alternative_sets.pop();
            return Err(errs.remove(0));
        }
        Ok(())
    }

    /// Add an orthogonal multi-modality evidence slot and validate uniqueness and finiteness atomically.
    pub fn add_multi_modality_slot(
        &mut self,
        slot: MultiModalitySlot,
    ) -> Result<(), EvidenceGraphError> {
        self.multi_modality.push(slot);
        if let Err(mut errs) = self.validate() {
            self.multi_modality.pop();
            return Err(errs.remove(0));
        }
        Ok(())
    }

    /// Idempotently attach a [`ReactionAnalysisSummary`] (significant drift observations and
    /// multi-modality evidence slots) to this graph. Rolls back atomically on validation error.
    pub fn attach_reaction_summary(
        &mut self,
        summary: &ReactionAnalysisSummary,
    ) -> Result<(), Vec<EvidenceGraphError>> {
        let orig_obs_len = self.observations.len();
        let orig_mm_len = self.multi_modality.len();
        let existing_mm_ids: BTreeSet<String> =
            self.multi_modality.iter().map(|m| m.id.clone()).collect();

        if let Err(msg) = emit_drift_to_evidence_graph(&summary.drift, self) {
            self.observations.truncate(orig_obs_len);
            return Err(vec![err("REACTION_DRIFT_ERROR", msg)]);
        }

        for slot in &summary.multi_modality {
            if !existing_mm_ids.contains(&slot.id) {
                self.multi_modality.push(slot.clone());
            }
        }

        if let Err(errs) = self.validate() {
            self.observations.truncate(orig_obs_len);
            self.multi_modality.truncate(orig_mm_len);
            return Err(errs);
        }
        Ok(())
    }

    /// Idempotently attach a closed-loop [`ElucidationSessionResult`] summary (ranked
    /// hypotheses, residuals, and Shannon-MI 2D experiment suggestions) under `summary_id`.
    ///
    /// Calling this method repeatedly with the same `summary_id` updates the existing record
    /// in place instead of creating duplicates, keeping JSON serialization deterministic.
    /// Rolls back atomically if validation fails.
    pub fn attach_elucidation_summary(
        &mut self,
        summary_id: &str,
        session: &ElucidationSessionResult,
    ) -> Result<(), Vec<EvidenceGraphError>> {
        if summary_id.trim().is_empty() {
            return Err(vec![err(
                "EMPTY_ID",
                "elucidation_summary id must not be empty",
            )]);
        }

        let record = ElucidationSummaryRecord {
            id: summary_id.to_string(),
            schema_version: ELUCIDATION_SUMMARY_SCHEMA_VERSION.to_string(),
            posterior_entropy_bits: session.posterior_entropy_bits,
            is_degenerate: session.is_degenerate,
            acquired_experiments: session
                .acquired_experiments
                .iter()
                .map(|e| e.as_str().to_string())
                .collect(),
            hypotheses: session
                .ranked_candidates
                .iter()
                .map(|c| ElucidationHypothesisRecord {
                    rank: c.rank,
                    canonical_smiles: c.canonical_smiles.clone(),
                    formula: c.formula.clone(),
                    exact_mass_da: c.exact_mass_da,
                    rdbe: c.rdbe,
                    posterior_prob: c.posterior_prob,
                    log_likelihood: c.log_likelihood,
                    total_cost: c.total_cost,
                    h1_mae_ppm: c.h1_mae_ppm,
                    c13_mae_ppm: c.c13_mae_ppm,
                    matched_peaks: c.matched_peaks,
                    missing_peaks: c.missing_peaks,
                    spurious_peaks: c.spurious_peaks,
                })
                .collect(),
            suggestions: session
                .suggestions
                .iter()
                .map(|s| ElucidationSuggestionRecord {
                    experiment: s.experiment.as_str().to_string(),
                    information_gain_bits: s.information_gain_bits,
                    already_acquired: s.already_acquired,
                    distinguishing_peak_count: s.distinguishing_peak_pairs.len(),
                    rationale: s.rationale.clone(),
                })
                .collect(),
            rejected_count: session.rejected_candidates.len(),
            notes: session.summary_note.clone(),
        };

        let backup = self.elucidation_summaries.clone();
        if let Some(existing) = self
            .elucidation_summaries
            .iter_mut()
            .find(|s| s.id == summary_id)
        {
            *existing = record;
        } else {
            self.elucidation_summaries.push(record);
        }

        if let Err(errs) = self.validate() {
            self.elucidation_summaries = backup;
            return Err(errs);
        }
        Ok(())
    }

    /// Remove an observation by ID. When `cascade == false`, refuses if any resonance references it.
    pub fn remove_observation(
        &mut self,
        obs_id: &str,
        cascade: bool,
    ) -> Result<(), EvidenceGraphError> {
        let Some(pos) = self.observations.iter().position(|o| o.id == obs_id) else {
            return Err(err(
                "NOT_FOUND",
                format!("observation '{obs_id}' does not exist"),
            ));
        };
        let referenced = self
            .resonances
            .iter()
            .any(|r| r.observation_ids.iter().any(|oid| oid == obs_id));
        if referenced && !cascade {
            return Err(err(
                "REFERENCED_ENTITY",
                format!("observation '{obs_id}' is referenced by at least one resonance entity"),
            ));
        }
        self.observations.remove(pos);
        if cascade {
            for res in &mut self.resonances {
                res.observation_ids.retain(|oid| oid != obs_id);
            }
        }
        self.validate().map_err(|mut e| e.remove(0))
    }

    /// Remove a resonance entity by ID. When `cascade == false`, refuses if referenced by
    /// any observation, assignment link, or alternative set.
    pub fn remove_resonance(
        &mut self,
        res_id: &str,
        cascade: bool,
    ) -> Result<(), EvidenceGraphError> {
        let Some(pos) = self.resonances.iter().position(|r| r.id == res_id) else {
            return Err(err(
                "NOT_FOUND",
                format!("resonance '{res_id}' does not exist"),
            ));
        };
        let used_in_obs = self
            .observations
            .iter()
            .any(|o| o.assigned_resonance_ids.iter().any(|rid| rid == res_id));
        let used_in_links = self.links.iter().any(|l| l.resonance_id == res_id);
        let used_in_alts = self.alternative_sets.iter().any(|a| {
            a.candidates
                .iter()
                .any(|c| c.pairings.iter().any(|p| p.resonance_id == res_id))
        });
        if (used_in_obs || used_in_links || used_in_alts) && !cascade {
            return Err(err(
                "REFERENCED_ENTITY",
                format!("resonance '{res_id}' is still referenced by observations, links, or alternative sets"),
            ));
        }
        self.resonances.remove(pos);
        if cascade {
            for obs in &mut self.observations {
                obs.assigned_resonance_ids.retain(|rid| rid != res_id);
            }
            self.links.retain(|l| l.resonance_id != res_id);
            self.prune_alternative_sets_for_deleted_entity(Some(res_id), None);
        }
        self.validate().map_err(|mut e| e.remove(0))
    }

    /// Remove a molecular target by ID. When `cascade == false`, refuses if referenced by
    /// any assignment link or alternative set.
    pub fn remove_target(
        &mut self,
        target_id: &str,
        cascade: bool,
    ) -> Result<(), EvidenceGraphError> {
        let Some(pos) = self.targets.iter().position(|t| t.id == target_id) else {
            return Err(err(
                "NOT_FOUND",
                format!("target '{target_id}' does not exist"),
            ));
        };
        let used_in_links = self.links.iter().any(|l| l.target_id == target_id);
        let used_in_alts = self.alternative_sets.iter().any(|a| {
            a.candidates
                .iter()
                .any(|c| c.pairings.iter().any(|p| p.target_id == target_id))
        });
        if (used_in_links || used_in_alts) && !cascade {
            return Err(err(
                "REFERENCED_ENTITY",
                format!("target '{target_id}' is still referenced by links or alternative sets"),
            ));
        }
        self.targets.remove(pos);
        if cascade {
            self.links.retain(|l| l.target_id != target_id);
            self.prune_alternative_sets_for_deleted_entity(None, Some(target_id));
        }
        self.validate().map_err(|mut e| e.remove(0))
    }

    fn prune_alternative_sets_for_deleted_entity(
        &mut self,
        res_id: Option<&str>,
        target_id: Option<&str>,
    ) {
        self.alternative_sets.retain_mut(|alt_set| {
            for cand in &mut alt_set.candidates {
                cand.pairings.retain(|p| {
                    res_id.is_none_or(|r| p.resonance_id != r)
                        && target_id.is_none_or(|t| p.target_id != t)
                });
            }
            alt_set.candidates.retain(|c| !c.pairings.is_empty());
            // Deduplicate candidates and keep alternative_set only if >= 2 distinct remain.
            let mut seen = BTreeSet::new();
            alt_set.candidates.retain(|c| {
                let mut key: Vec<(&str, &str)> = c
                    .pairings
                    .iter()
                    .map(|p| (p.resonance_id.as_str(), p.target_id.as_str()))
                    .collect();
                key.sort_unstable();
                let owned_key: Vec<(String, String)> = key
                    .into_iter()
                    .map(|(a, b)| (a.to_string(), b.to_string()))
                    .collect();
                seen.insert(owned_key)
            });
            alt_set.candidates.len() >= 2
        });
    }

    /// Return all spectral observations supporting `target_id` across both direct links and
    /// active alternative sets.
    pub fn observations_for_target(&self, target_id: &str) -> Vec<&SpectralObservation> {
        let mut linked_res: BTreeSet<&str> = BTreeSet::new();
        for link in &self.links {
            if link.target_id == target_id {
                linked_res.insert(link.resonance_id.as_str());
            }
        }
        for alt in &self.alternative_sets {
            for cand in &alt.candidates {
                for p in &cand.pairings {
                    if p.target_id == target_id {
                        linked_res.insert(p.resonance_id.as_str());
                    }
                }
            }
        }

        let mut obs_ids: BTreeSet<&str> = BTreeSet::new();
        for res in &self.resonances {
            if linked_res.contains(res.id.as_str()) {
                for oid in &res.observation_ids {
                    obs_ids.insert(oid.as_str());
                }
            }
        }
        for obs in &self.observations {
            if obs
                .assigned_resonance_ids
                .iter()
                .any(|rid| linked_res.contains(rid.as_str()))
            {
                obs_ids.insert(obs.id.as_str());
            }
        }

        self.observations
            .iter()
            .filter(|o| obs_ids.contains(o.id.as_str()))
            .collect()
    }

    /// Return all molecular targets associated with observation `obs_id` along with mode.
    pub fn targets_for_observation(&self, obs_id: &str) -> Vec<(&MolecularTarget, AssignmentMode)> {
        let mut res_ids: BTreeSet<&str> = BTreeSet::new();
        if let Some(obs) = self.observations.iter().find(|o| o.id == obs_id) {
            for rid in &obs.assigned_resonance_ids {
                res_ids.insert(rid.as_str());
            }
        }
        for res in &self.resonances {
            if res.observation_ids.iter().any(|oid| oid == obs_id) {
                res_ids.insert(res.id.as_str());
            }
        }

        let mut tgt_modes: BTreeMap<&str, AssignmentMode> = BTreeMap::new();
        for link in &self.links {
            if res_ids.contains(link.resonance_id.as_str()) {
                tgt_modes
                    .entry(link.target_id.as_str())
                    .or_insert(link.mode);
            }
        }
        for alt in &self.alternative_sets {
            for cand in &alt.candidates {
                for p in &cand.pairings {
                    if res_ids.contains(p.resonance_id.as_str()) {
                        tgt_modes
                            .entry(p.target_id.as_str())
                            .or_insert(AssignmentMode::Ambiguous);
                    }
                }
            }
        }

        tgt_modes
            .into_iter()
            .filter_map(|(tid, mode)| self.targets.iter().find(|t| t.id == tid).map(|t| (t, mode)))
            .collect()
    }

    /// Query all resonances matching `nucleus` inside `[lo_ppm, hi_ppm]` (bounds auto-ordered).
    pub fn resonances_in_ppm_window(
        &self,
        nucleus: &EvidenceNucleus,
        a_ppm: f64,
        b_ppm: f64,
    ) -> Vec<&ResonanceEntity> {
        let (lo, hi) = if a_ppm <= b_ppm {
            (a_ppm, b_ppm)
        } else {
            (b_ppm, a_ppm)
        };
        self.resonances
            .iter()
            .filter(|r| &r.nucleus == nucleus && r.shift_ppm >= lo && r.shift_ppm <= hi)
            .collect()
    }

    /// Return observations with no assigned molecular targets (neither via links nor swap sets).
    pub fn unassigned_observations(&self) -> Vec<&SpectralObservation> {
        self.observations
            .iter()
            .filter(|o| self.targets_for_observation(&o.id).is_empty())
            .collect()
    }

    /// Build a validated 1D [`EvidenceGraph`] directly from an [`AutoAssign1DResult`].
    pub fn from_chem_assignments(
        assign: &AutoAssign1DResult,
        experiment_label: &str,
    ) -> Result<Self, EvidenceGraphError> {
        let is_c13 = is_carbon_nucleus(&assign.nucleus);
        let (exp_kind, nuc) = if is_c13 {
            (ExperimentKind::C13, EvidenceNucleus::C13)
        } else {
            (ExperimentKind::H1, EvidenceNucleus::H1)
        };

        let mut graph = Self::new(None, None);
        for grp in &assign.predicted_groups {
            graph.targets.push(MolecularTarget {
                id: format!("tgt_grp_{}", grp.group_idx),
                label: grp.label.clone(),
                atom_indices: grp.atom_indices.clone(),
                sdf_atom_numbers: grp.atom_indices.iter().map(|i| i + 1).collect(),
                component_label: None,
            });
        }

        let mut peak_to_res: BTreeMap<usize, String> = BTreeMap::new();
        for pk in &assign.experimental_peaks {
            let obs_id = format!(
                "obs_{}_{}",
                assign.nucleus.to_ascii_lowercase(),
                pk.peak_idx
            );
            let res_id = format!(
                "res_{}_{}",
                assign.nucleus.to_ascii_lowercase(),
                pk.peak_idx
            );
            peak_to_res.insert(pk.peak_idx, res_id.clone());

            let tol = if is_c13 { 0.25 } else { 0.03 };
            graph.observations.push(SpectralObservation {
                id: obs_id.clone(),
                experiment: exp_kind.clone(),
                experiment_label: experiment_label.to_string(),
                anchor: SpectralAnchor::Point1D {
                    ppm: pk.ppm,
                    lo_ppm: pk.ppm - tol,
                    hi_ppm: pk.ppm + tol,
                },
                referencing: (!assign.solvent.trim().is_empty()).then(|| ReferencingAudit {
                    reference_compound: format!(
                        "{} ({})",
                        assign.solvent.trim(),
                        assign.spectrometer_mhz
                    ),
                    f2_offset_ppm: 0.0,
                    f1_offset_ppm: None,
                    notes: String::new(),
                }),
                fit_summary: Some(MultipletFitSummary {
                    multiplicity: pk.multiplicity.clone().unwrap_or_default(),
                    couplings_hz: pk.couplings_hz.clone(),
                    fwhm_hz: None,
                    rms_residual: None,
                    r_squared: None,
                    integral: pk.integral,
                }),
                assigned_resonance_ids: vec![res_id.clone()],
                notes: String::new(),
            });

            graph.resonances.push(ResonanceEntity {
                id: res_id,
                label: format!("{} @ {:.3} ppm", assign.nucleus, pk.ppm),
                nucleus: nuc.clone(),
                shift_ppm: pk.ppm,
                sd_ppm: None,
                observation_ids: vec![obs_id],
            });
        }

        // Count how many predicted groups share each peak so many-to-one overlaps map cleanly
        // to Collective rather than claiming exclusive 1:1 Exact.
        let mut peak_usage: BTreeMap<usize, usize> = BTreeMap::new();
        for a in &assign.assignments {
            if let Some(pk) = a.peak_idx {
                *peak_usage.entry(pk).or_insert(0) += 1;
            }
        }

        for a in &assign.assignments {
            let Some(pk_idx) = a.peak_idx else {
                continue;
            };
            let Some(res_id) = peak_to_res.get(&pk_idx) else {
                continue;
            };
            let tgt_id = format!("tgt_grp_{}", a.group_idx);
            let mode =
                if a.atom_indices.len() > 1 || peak_usage.get(&pk_idx).copied().unwrap_or(1) > 1 {
                    AssignmentMode::Collective
                } else if a.locked || a.confidence >= 0.70 {
                    AssignmentMode::Exact
                } else {
                    AssignmentMode::Ambiguous
                };
            graph.links.push(AssignmentLink {
                id: format!("lnk_grp_{}_pk_{}", a.group_idx, pk_idx),
                resonance_id: res_id.clone(),
                target_id: tgt_id,
                mode,
                confidence: a.confidence.clamp(0.0, 1.0),
                locked: a.locked,
                rationale: match a.delta_ppm {
                    Some(d) => {
                        format!("predicted {:.3} ppm (delta {:+.3} ppm)", a.predicted_ppm, d)
                    }
                    None => format!("predicted {:.3} ppm", a.predicted_ppm),
                },
            });
        }

        graph.validate().map_err(|mut e| e.remove(0))?;
        Ok(graph)
    }

    /// Serialize this evidence graph as deterministic pretty JSON.
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Parse and strictly validate an [`EvidenceGraph`] from JSON.
    pub fn from_json_str(raw: &str) -> Result<Self, EvidenceGraphError> {
        let graph: Self = serde_json::from_str(raw).map_err(|e| {
            err(
                "JSON_PARSE_ERROR",
                format!("failed to parse EvidenceGraph JSON: {e}"),
            )
        })?;
        graph.validate().map_err(|mut errs| errs.remove(0))?;
        Ok(graph)
    }
}

fn collect_unique_ids<'a>(
    ids: impl Iterator<Item = &'a str>,
    kind: &str,
    errors: &mut Vec<EvidenceGraphError>,
) -> BTreeSet<&'a str> {
    let mut set = BTreeSet::new();
    for id in ids {
        if id.trim().is_empty() {
            errors.push(err("EMPTY_ID", format!("{kind} entry has an empty id")));
        } else if !set.insert(id) {
            errors.push(err("DUPLICATE_ID", format!("duplicate {kind} id '{id}'")));
        }
    }
    set
}

fn validate_anchor(obs_id: &str, anchor: &SpectralAnchor, errors: &mut Vec<EvidenceGraphError>) {
    match *anchor {
        SpectralAnchor::Point1D {
            ppm,
            lo_ppm,
            hi_ppm,
        } => {
            if !ppm.is_finite() || !lo_ppm.is_finite() || !hi_ppm.is_finite() || lo_ppm > hi_ppm {
                errors.push(err(
                    "INVALID_ANCHOR_1D",
                    format!(
                        "observation '{obs_id}' has invalid Point1D ({ppm}, {lo_ppm}, {hi_ppm})"
                    ),
                ));
            }
        }
        SpectralAnchor::Region1D { lo_ppm, hi_ppm } => {
            if !lo_ppm.is_finite() || !hi_ppm.is_finite() || lo_ppm > hi_ppm {
                errors.push(err(
                    "INVALID_ANCHOR_1D",
                    format!("observation '{obs_id}' has invalid Region1D ({lo_ppm}, {hi_ppm})"),
                ));
            }
        }
        SpectralAnchor::CrossPeak2D {
            f2_ppm,
            f1_ppm,
            f2_tol_ppm,
            f1_tol_ppm,
        } => {
            if !f2_ppm.is_finite()
                || !f1_ppm.is_finite()
                || !f2_tol_ppm.is_finite()
                || !f1_tol_ppm.is_finite()
                || f2_tol_ppm < 0.0
                || f1_tol_ppm < 0.0
            {
                errors.push(err(
                    "INVALID_ANCHOR_2D",
                    format!("observation '{obs_id}' has invalid CrossPeak2D anchor"),
                ));
            }
        }
    }
}

fn validate_elucidation_summary(
    summary: &ElucidationSummaryRecord,
    errors: &mut Vec<EvidenceGraphError>,
) {
    if !summary.posterior_entropy_bits.is_finite() || summary.posterior_entropy_bits < 0.0 {
        errors.push(err(
            "INVALID_ELUCIDATION_SUMMARY",
            format!(
                "elucidation_summary '{}' has invalid posterior_entropy_bits {}",
                summary.id, summary.posterior_entropy_bits
            ),
        ));
    }
    for h in &summary.hypotheses {
        if !h.posterior_prob.is_finite() || !(0.0..=1.0).contains(&h.posterior_prob) {
            errors.push(err(
                "INVALID_POSTERIOR_PROB",
                format!(
                    "elucidation_summary '{}' hypothesis '{}' has invalid posterior_prob {}",
                    summary.id, h.canonical_smiles, h.posterior_prob
                ),
            ));
        }
        if !h.exact_mass_da.is_finite()
            || !h.rdbe.is_finite()
            || !h.log_likelihood.is_finite()
            || !h.total_cost.is_finite()
            || h.h1_mae_ppm.is_some_and(|v| !v.is_finite() || v < 0.0)
            || h.c13_mae_ppm.is_some_and(|v| !v.is_finite() || v < 0.0)
        {
            errors.push(err(
                "INVALID_ELUCIDATION_SUMMARY",
                format!(
                    "elucidation_summary '{}' hypothesis '{}' has non-finite or negative metric",
                    summary.id, h.canonical_smiles
                ),
            ));
        }
    }
    for s in &summary.suggestions {
        if !s.information_gain_bits.is_finite() || s.information_gain_bits < 0.0 {
            errors.push(err(
                "INVALID_ELUCIDATION_SUMMARY",
                format!(
                    "elucidation_summary '{}' suggestion '{}' has invalid information_gain_bits {}",
                    summary.id, s.experiment, s.information_gain_bits
                ),
            ));
        }
    }
}

fn validate_multi_modality_slot(slot: &MultiModalitySlot, errors: &mut Vec<EvidenceGraphError>) {
    match &slot.evidence {
        MultiModalityKind::MsHrms {
            mz,
            mass_error_ppm,
            isotope_pattern_score,
            ..
        } => {
            if !mz.is_finite() || *mz <= 0.0 {
                errors.push(err(
                    "INVALID_MULTI_MODALITY",
                    format!("multi_modality '{}' has invalid MsHrms mz={mz}", slot.id),
                ));
            }
            if mass_error_ppm.is_some_and(|v| !v.is_finite()) {
                errors.push(err(
                    "INVALID_MULTI_MODALITY",
                    format!(
                        "multi_modality '{}' has non-finite MsHrms mass_error_ppm",
                        slot.id
                    ),
                ));
            }
            if isotope_pattern_score.is_some_and(|v| !v.is_finite() || v < 0.0) {
                errors.push(err(
                    "INVALID_MULTI_MODALITY",
                    format!(
                        "multi_modality '{}' has invalid MsHrms isotope_pattern_score",
                        slot.id
                    ),
                ));
            }
        }
        MultiModalityKind::IrBand {
            wavenumber_cm1,
            relative_intensity,
            ..
        } => {
            if !wavenumber_cm1.is_finite() || *wavenumber_cm1 <= 0.0 {
                errors.push(err(
                    "INVALID_MULTI_MODALITY",
                    format!(
                        "multi_modality '{}' has invalid IrBand wavenumber_cm1={wavenumber_cm1}",
                        slot.id
                    ),
                ));
            }
            if relative_intensity.is_some_and(|v| !v.is_finite() || v < 0.0) {
                errors.push(err(
                    "INVALID_MULTI_MODALITY",
                    format!(
                        "multi_modality '{}' has invalid IrBand relative_intensity",
                        slot.id
                    ),
                ));
            }
        }
        MultiModalityKind::LcUvPeak {
            retention_time_min,
            wavelength_nm,
            area_pct,
        } => {
            if !retention_time_min.is_finite() || *retention_time_min < 0.0 {
                errors.push(err(
                    "INVALID_MULTI_MODALITY",
                    format!(
                        "multi_modality '{}' has invalid LcUvPeak retention_time_min={retention_time_min}",
                        slot.id
                    ),
                ));
            }
            if wavelength_nm.is_some_and(|v| !v.is_finite() || v <= 0.0) {
                errors.push(err(
                    "INVALID_MULTI_MODALITY",
                    format!(
                        "multi_modality '{}' has invalid LcUvPeak wavelength_nm",
                        slot.id
                    ),
                ));
            }
            if area_pct.is_some_and(|v| !v.is_finite() || !(0.0..=100.0).contains(&v)) {
                errors.push(err(
                    "INVALID_MULTI_MODALITY",
                    format!("multi_modality '{}' has invalid LcUvPeak area_pct", slot.id),
                ));
            }
        }
    }
}
