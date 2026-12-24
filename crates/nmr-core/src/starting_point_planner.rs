//! Unknown-protein assignment starting-point predictor & Day-1 experiment planner (`T34.5`,
//! `docs/specs/28-protein-cs-ensemble-and-planner.md`).
//!
//! # Clean-Room Provenance
//! Original clean-room planning engine combining `POTENCI` coil shifts (`potenci.rs`),
//! optional `pLDDT`-blended 3D predictions (`struct_shifts.rs`), sequence motif / Proline /
//! crowding heuristics, and portable `.ferric` project bundle export (`project.rs`).

use serde::{Deserialize, Serialize};

/// Isotopic labeling scheme selected for Day-1 planning.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlannerLabeling {
    Uniform15N13C,
    Perdeuterated2H15N13C,
    MethylIlvmat13C,
    C13DetectedIdp,
}

/// Target acquisition conditions and optional sample parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlannerInput {
    pub protein_name: String,
    pub sequence: String,
    pub ph: f64,
    pub temperature_k: f64,
    pub ionic_strength_m: f64,
    pub field_mhz: f64,
    pub labeling: PlannerLabeling,
    /// Optional estimated molecular weight override (kDa); inferred from sequence if `None`.
    pub molecular_weight_kda: Option<f64>,
    /// Optional per-residue `pLDDT` (`0..=100`) when a structure model is supplied.
    pub plddt: Option<Vec<f64>>,
}

/// Predicted protein NMR regime inferred from sequence and optional `pLDDT` / MW.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlannerRegime {
    GlobularTripleRes,
    HighProlineIdp13C,
    IntrinsicallyDisorderedHn,
    LargeSupramolecularMethyl,
}

/// One virtual predicted cross-peak ellipse in a reference 2D plane (`15N-HSQC`, `13C-CON`, `13C-Methyl HMQC`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VirtualPeakEllipse {
    pub res_index: usize,
    pub aa: char,
    pub label: String,
    pub experiment: String,
    pub f2_ppm: f64,
    pub f1_ppm: f64,
    pub f2_sigma_ppm: f64,
    pub f1_sigma_ppm: f64,
    pub crowding_score: f64,
    pub is_anchor_seed: bool,
}

/// Recommended NMR experiment entry with rationale.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecommendedExperiment {
    pub name: String,
    pub priority: u8,
    pub rationale: String,
}

/// Complete Day-1 assignment starting-point plan.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StartingPointPlan {
    pub protein_name: String,
    pub residue_count: usize,
    pub estimated_mw_kda: f64,
    pub proline_fraction: f64,
    pub glycine_fraction: f64,
    pub regime: PlannerRegime,
    pub crowding_index: f64,
    pub diagnostics: Vec<String>,
    pub recommended_experiments: Vec<RecommendedExperiment>,
    pub anchor_seed_indices: Vec<usize>,
    pub virtual_hsqc: Vec<VirtualPeakEllipse>,
    pub virtual_con: Vec<VirtualPeakEllipse>,
    pub virtual_methyl: Vec<VirtualPeakEllipse>,
}

/// Build a Day-1 assignment starting-point plan from FASTA (+ optional `pLDDT` & conditions).
#[allow(unused_variables)]
pub fn build_starting_point_plan(input: &PlannerInput) -> Result<StartingPointPlan, String> {
    todo!("T34.5: implement unknown-protein starting-point planner")
}

/// Serialize a portable `.ferric` starting-point project summary JSON (zero host paths).
#[allow(unused_variables)]
pub fn export_plan_ferric_json(plan: &StartingPointPlan) -> Result<String, String> {
    todo!("T34.5: export portable starting-point JSON")
}
