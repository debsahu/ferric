//! Clean-room `NMRexp` multi-nucleus (`19F`, `31P`, `11B`, `29Si`) chemical-shift &
//! *J*-coupling predictor, lazy SHA-256-verified `NMREXP-V1` neural head loader, and
//! Hungarian optimal-transport unassigned-peak matcher (`T35.5`,
//! `docs/specs/29-agentic-structure-elucidation.md`).
//!
//! # Clean-Room Literature Provenance
//! - Wang, X. & Zhu, H., *Scientific Data* **2025**, Zenodo `10.5281/zenodo.17296666`
//!   (`CC-BY-4.0`) — open multi-nucleus experimental NMR corpus (`NMRexp`).
//! - Kuhn, H. W., *Nav. Res. Logist. Q.* **1955**, 2, 83–97; Munkres, J., *J. Soc. Ind.
//!   Appl. Math.* **1957**, 5, 32–38 — exact optimal assignment via
//!   [`crate::csp::hungarian_min_cost_assignment`].
//! - Empirical heteronuclear chemical-shift and spin–spin coupling ranges derived strictly
//!   from peer-reviewed NMR spectroscopy references:
//!   - `19F` (ref. `CFCl3 = 0.0 ppm`): Dolbier, W. R., *Guide to Fluorine NMR for Organic
//!     Chemists*, Wiley, 2009.
//!   - `31P` (ref. `85% H3PO4 = 0.0 ppm`): Kühl, O., *Phosphorus-31 NMR Spectroscopy*,
//!     Springer, 2008.
//!   - `11B` (ref. `BF3·OEt2 = 0.0 ppm`): Nöth, H. & Wrackmeyer, B., *Nuclear Magnetic
//!     Resonance Spectroscopy of Boron Compounds*, Springer, 1978.
//!   - `29Si` (ref. `TMS = 0.0 ppm`): Marsmann, H., *29Si-NMR Spectroscopic Results*,
//!     Springer, 1981.
//! - On-demand SHA-256-verified bundle loading delegates strictly to
//!   [`crate::lazy_model_loader::LazyModelRegistry`] and [`crate::torsion_db::sha256_hex`]
//!   with zero bundled weights and zero startup/`wasm32` bloat.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::chem_analyt::nmr_gnn::{
    try_extract_nmr_graph_features_t25_1, AtomShiftPrediction, NmrGnnBundle,
};
use crate::chem_analyt::nmr_predict::{perceive_topological_env, NmrNucleus, NmrSignal};
use crate::chem_analyt::AnalytMol;
use crate::csp::hungarian_min_cost_assignment;
use crate::lazy_model_loader::{
    LazyModelError, LazyModelKind, LazyModelRegistry, LazyModelSpec, MAX_LAZY_MODEL_BYTES,
};
use crate::torsion_db::sha256_hex;

/// Canonical bundle format tag for lazily loaded `NMRexp` heteronucleus neural heads.
pub const NMREXP_BUNDLE_FORMAT_V1: &str = "NMREXP-V1";

/// Required open-data license for `NMRexp` corpus manifests and neural head bundles.
pub const NMREXP_CANONICAL_LICENSE: &str = "CC-BY-4.0";

/// Canonical Zenodo DOI for the `NMRexp` open dataset (Wang & Zhu, *Scientific Data* 2025).
pub const NMREXP_SOURCE_DOI: &str = "10.5281/zenodo.17296666";

/// Maximum permitted serialized byte size for an `NMREXP-V1` neural head bundle (`32 MiB`).
pub const MAX_NMREXP_BUNDLE_BYTES: usize = 32 * 1024 * 1024;

/// Maximum permitted layer count in an `NMREXP-V1` JSON head bundle.
pub const MAX_NMREXP_LAYERS: usize = 16;

/// Maximum permitted parameter count per layer in an `NMREXP-V1` JSON head bundle.
pub const MAX_NMREXP_LAYER_PARAMS: usize = 131_072;

/// Literature provenance tag emitted by rule-based heteronucleus shift predictions.
pub const NMREXP_RULE_SOURCE_TAG: &str = "literature-rule-v1";

/// Provenance tag emitted by the embedded 4-member `NMRexp` heteronucleus GNN ensembles.
pub const NMREXP_GNN_SOURCE_TAG: &str = "nmrexp-gnn-v1";

/// Honest calibrated uncertainty label emitted strictly for single-env GNN outputs.
/// Per-atom familiarity checking is active for supported heteronuclei.
pub const NMREXP_CALIBRATED_UNCERTAINTY_LABEL: &str =
    "Student-t5 calibrated ±σ (single-env NMRexp GNN v1; per-atom familiarity checking active for supported heteronuclei; uncalibrated for multi-env/unfamiliar atoms)";

/// Honest uncertainty label emitted for multi-environment GNN predictions.
pub const NMREXP_MULTI_ENV_UNCERTAINTY_LABEL: &str =
    "GNN ±σ (uncalibrated for multi-environment molecules; calibrated on single-env scaffold val only)";

/// Honest uncertainty label emitted for rule-based / fallback / empty outputs.
pub const NMREXP_RULE_UNCERTAINTY_LABEL: &str = "literature-estimate ±σ (uncalibrated)";

/// Honest warning label emitted when any predicted atom is unfamiliar (out-of-distribution)
/// or its nucleus lacks sufficient development data for calibration.
pub const NMREXP_UNFAMILIAR_UNCERTAINTY_LABEL: &str =
    "unfamiliar chemistry warning: widened ±σ (uncalibrated; atom environment outside training support)";

/// Honest label emitted when a heteronucleus with familiarity support (`19F`, `31P`, `29Si`)
/// lacks a loaded familiarity table (e.g. failed browser download or non-embedded build).
pub const NMREXP_FAMILIARITY_UNAVAILABLE_LABEL: &str =
    "familiarity check unavailable (uncalibrated; familiarity table not loaded)";

/// Predictor engine selector for heteronuclear chemical-shift evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum HeteroPredictorMode {
    #[default]
    Gnn,
    Rule,
}

impl HeteroPredictorMode {
    /// Parse `"gnn"` or `"rule"` (case-insensitive).
    pub fn parse(raw: &str) -> Result<Self, HeteroNucleusError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "gnn" => Ok(Self::Gnn),
            "rule" | "rules" | "literature" => Ok(Self::Rule),
            other => Err(HeteroNucleusError::InvalidParameter(format!(
                "unsupported predictor '{other}'; expected 'gnn' or 'rule'"
            ))),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Gnn => "gnn",
            Self::Rule => "rule",
        }
    }
}

/// Validate a user-supplied solvent string and resolve it to one of FERRIC's 7 canonical
/// buckets (`CDCl3`, `DMSO-d6`, `CD3OD`, `D2O`, `Acetone-d6`, `C6D6`, `Other`).
/// Rejects empty strings, typos like `"CDC13"`, and unrecognized names fail-closed.
pub fn resolve_hetero_solvent(raw: &str) -> Result<&'static str, HeteroNucleusError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HeteroNucleusError::InvalidParameter(
            "solvent must not be empty; expected CDCl3, DMSO-d6, CD3OD, D2O, Acetone-d6, C6D6, CD2Cl2, CD3CN, MeCN, THF-d8, Toluene-d8, Pyridine-d5, or Other"
                .to_string(),
        ));
    }
    let norm = trimmed.to_ascii_lowercase().replace('\u{2013}', "-");
    match norm.as_str() {
        "cdcl3" | "chloroform" | "chloroform-d" => Ok("CDCl3"),
        "dmso-d6" | "dmso" | "(cd3)2so" | "d6-dmso" => Ok("DMSO-d6"),
        "cd3od" | "meod" | "meod-d4" | "methanol-d4" | "cd3od-d4" | "methanol" => Ok("CD3OD"),
        "d2o" | "deuterium oxide" | "h2o/d2o" | "h2o" => Ok("D2O"),
        "acetone-d6" | "acetone" | "cd3cocd3" | "d6-acetone" => Ok("Acetone-d6"),
        "c6d6" | "benzene-d6" | "benzene" => Ok("C6D6"),
        "cd2cl2" | "dcm-d2" | "dcm" | "ch2cl2" | "cd3cn" | "mecn-d3" | "mecn"
        | "acetonitrile" | "acetonitrile-d3" | "thf-d8" | "thf" | "toluene-d8" | "toluene"
        | "pyridine-d5" | "c5d5n" | "pyridine" | "other" => Ok("Other"),
        _ => Err(HeteroNucleusError::InvalidParameter(format!(
            "unrecognized solvent '{trimmed}'; expected CDCl3, DMSO-d6, CD3OD, D2O, Acetone-d6, C6D6, CD2Cl2, CD3CN, MeCN, THF-d8, Toluene-d8, Pyridine-d5, or Other"
        ))),
    }
}

/// Exact-identity inorganic counterions and reference standards kept on literature rule
/// values in GNN mode (sparse/absent in organic `NMRexp` training corpora).
/// Note: `BF4-` is intentionally omitted — the `19F`/`11B` GNNs outperform the fixed rule on
/// true `BF4-` (and avoid mis-pinning `R-BF3-`/BODIPY species).
fn is_exact_identity_inorganic_site(label: &str) -> bool {
    matches!(label, "PF6-" | "BH4-" | "CFCl3" | "PH3")
}

/// Assess honestly whether `uncertainty_calibrated` holds for `(mol, predictions)`.
/// Returns `true` ONLY when `predictions` is non-empty, `bundle_calibrated` is `true`,
/// every site came from the GNN (no rule fallback or exact-identity inorganic rule),
/// every predicted nucleus has at most one distinct topological symmetry environment,
/// and no predicted atom is flagged unfamiliar or `insufficient_data`.
pub fn assess_hetero_calibration(
    mol: &AnalytMol,
    predictions: &[HeteroShiftPrediction],
    bundle_calibrated: bool,
) -> (bool, &'static str) {
    if predictions.is_empty() || !bundle_calibrated {
        return (false, NMREXP_RULE_UNCERTAINTY_LABEL);
    }
    let all_gnn = predictions
        .iter()
        .all(|p| p.source == NMREXP_GNN_SOURCE_TAG || p.source == "external-fnmrgn01-v2");
    if !all_gnn {
        return (false, NMREXP_RULE_UNCERTAINTY_LABEL);
    }
    if predictions
        .iter()
        .any(|p| p.familiarity.as_ref().is_some_and(|f| !f.is_familiar))
    {
        return (false, NMREXP_UNFAMILIAR_UNCERTAINTY_LABEL);
    }
    if predictions.iter().any(|p| {
        p.familiarity.is_none()
            && matches!(
                p.nucleus,
                HeteroNucleus::F19 | HeteroNucleus::P31 | HeteroNucleus::Si29
            )
    }) {
        return (false, NMREXP_FAMILIARITY_UNAVAILABLE_LABEL);
    }
    let env = perceive_topological_env(mol);
    for nuc in HeteroNucleus::ALL {
        let mut classes = std::collections::BTreeSet::new();
        for p in predictions.iter().filter(|p| p.nucleus == nuc) {
            if let Some(&mol_idx) = p.atom_indices.first() {
                if let Some(heavy_pos) = env.from_mol.iter().position(|&m| m == mol_idx) {
                    if let Some(&cls) = env.symmetry_class.get(heavy_pos) {
                        classes.insert(cls);
                    }
                }
            }
        }
        if classes.len() > 1 {
            return (false, NMREXP_MULTI_ENV_UNCERTAINTY_LABEL);
        }
    }
    if predictions
        .iter()
        .any(|p| p.familiarity.as_ref().is_some_and(|f| f.insufficient_data))
    {
        return (false, NMREXP_UNFAMILIAR_UNCERTAINTY_LABEL);
    }
    (true, NMREXP_CALIBRATED_UNCERTAINTY_LABEL)
}

/// Rich counterpart to [`assess_hetero_calibration`] that emits a plain-English warning
/// naming every unfamiliar atom, nucleus, and reason when familiarity flags trigger.
pub fn assess_hetero_calibration_with_warning(
    mol: &AnalytMol,
    predictions: &[HeteroShiftPrediction],
    bundle_calibrated: bool,
) -> (bool, String) {
    let mut unfamiliar_msgs: Vec<String> = Vec::new();
    let mut any_widened = false;
    let mut insuff_msgs: Vec<String> = Vec::new();
    let mut seen_insuff: std::collections::BTreeSet<&'static str> =
        std::collections::BTreeSet::new();
    for p in predictions {
        if let Some(ref f) = p.familiarity {
            if f.insufficient_data {
                if seen_insuff.insert(p.nucleus.as_str()) {
                    let msg = f.reason.clone().unwrap_or_else(|| {
                        format!("{} dataset too small for reliable calibration", p.nucleus)
                    });
                    insuff_msgs.push(msg);
                }
            } else if !f.is_familiar {
                if f.sigma_multiplier > 1.0 {
                    any_widened = true;
                }
                let idx_str = p
                    .atom_indices
                    .first()
                    .map_or_else(|| "?".to_string(), |i| i.to_string());
                let reason = f.reason.as_deref().unwrap_or("unfamiliar environment");
                unfamiliar_msgs.push(format!("{} atom {idx_str}: {reason}", p.nucleus));
            }
        }
    }
    if !unfamiliar_msgs.is_empty() {
        let prefix = if any_widened {
            "unfamiliar chemistry warning (uncertainty widened, not calibrated)"
        } else {
            "unfamiliar chemistry warning (not calibrated)"
        };
        return (false, format!("{prefix}: {}", unfamiliar_msgs.join("; ")));
    }
    let (is_cal, base_lbl) = assess_hetero_calibration(mol, predictions, bundle_calibrated);
    if !insuff_msgs.is_empty() {
        return (false, insuff_msgs.join("; "));
    }
    (is_cal, base_lbl.to_string())
}

#[cfg(feature = "embedded-models")]
const EMBEDDED_F19_GNN_V1: &[u8] = include_bytes!("../../data/nmr_gnn_19f_v1.bin");
#[cfg(feature = "embedded-models")]
const EMBEDDED_P31_GNN_V1: &[u8] = include_bytes!("../../data/nmr_gnn_31p_v1.bin");
#[cfg(feature = "embedded-models")]
const EMBEDDED_B11_GNN_V1: &[u8] = include_bytes!("../../data/nmr_gnn_11b_v1.bin");
#[cfg(feature = "embedded-models")]
const EMBEDDED_SI29_GNN_V1: &[u8] = include_bytes!("../../data/nmr_gnn_29si_v1.bin");

static HETERO_GNN_F19: OnceLock<NmrGnnBundle> = OnceLock::new();
static HETERO_GNN_P31: OnceLock<NmrGnnBundle> = OnceLock::new();
static HETERO_GNN_B11: OnceLock<NmrGnnBundle> = OnceLock::new();
static HETERO_GNN_SI29: OnceLock<NmrGnnBundle> = OnceLock::new();

fn hetero_gnn_cell(nucleus: HeteroNucleus) -> &'static OnceLock<NmrGnnBundle> {
    match nucleus {
        HeteroNucleus::F19 => &HETERO_GNN_F19,
        HeteroNucleus::P31 => &HETERO_GNN_P31,
        HeteroNucleus::B11 => &HETERO_GNN_B11,
        HeteroNucleus::Si29 => &HETERO_GNN_SI29,
    }
}

/// Validate (including SHA-256) and register an `NMRexp` heteronucleus `FNMRGN01` V2 bundle
/// at runtime. Parse-first so corrupted downloads never poison the cache.
pub fn register_hetero_gnn_bytes(
    nucleus: HeteroNucleus,
    bytes: &[u8],
) -> Result<(), HeteroNucleusError> {
    let label = nucleus.as_str();
    let bundle = NmrGnnBundle::from_bytes(bytes)
        .map_err(|e| HeteroNucleusError::BundleFormat(format!("{label} GNN bundle failed: {e}")))?;
    let _ = hetero_gnn_cell(nucleus).set(bundle);
    Ok(())
}

/// Returns `true` once the `NMRexp` GNN v1 bundle for `nucleus` is decoded and cached.
pub fn is_hetero_gnn_loaded(nucleus: HeteroNucleus) -> bool {
    hetero_gnn_cell(nucleus).get().is_some()
}

/// Total serialized byte size of all four embedded `NMRexp` heteronucleus GNN ensembles
/// (`0` when compiled without the `embedded-models` feature).
pub fn embedded_hetero_gnn_total_bytes() -> usize {
    #[cfg(feature = "embedded-models")]
    {
        EMBEDDED_F19_GNN_V1.len()
            + EMBEDDED_P31_GNN_V1.len()
            + EMBEDDED_B11_GNN_V1.len()
            + EMBEDDED_SI29_GNN_V1.len()
    }
    #[cfg(not(feature = "embedded-models"))]
    {
        0
    }
}

/// Lazily decode and SHA-256-verify the embedded (or runtime-registered) `FNMRGN01` V2 ensemble
/// for `nucleus`.
pub fn embedded_hetero_gnn_bundle(
    nucleus: HeteroNucleus,
) -> Result<&'static NmrGnnBundle, HeteroNucleusError> {
    let cell = hetero_gnn_cell(nucleus);
    let label = nucleus.as_str();
    if let Some(bundle) = cell.get() {
        return Ok(bundle);
    }
    #[cfg(feature = "embedded-models")]
    {
        let bytes = match nucleus {
            HeteroNucleus::F19 => EMBEDDED_F19_GNN_V1,
            HeteroNucleus::P31 => EMBEDDED_P31_GNN_V1,
            HeteroNucleus::B11 => EMBEDDED_B11_GNN_V1,
            HeteroNucleus::Si29 => EMBEDDED_SI29_GNN_V1,
        };
        let bundle = NmrGnnBundle::from_bytes(bytes).map_err(|e| {
            HeteroNucleusError::BundleFormat(format!("embedded {label} GNN bundle failed: {e}"))
        })?;
        let _ = cell.set(bundle);
        cell.get().ok_or_else(|| {
            HeteroNucleusError::BundleFormat(format!("failed to cache embedded {label} GNN bundle"))
        })
    }
    #[cfg(not(feature = "embedded-models"))]
    {
        Err(HeteroNucleusError::BundleFormat(format!(
            "{label} GNN bundle is not yet loaded (lazy-load build)"
        )))
    }
}

/// Supported heteronuclei for `T35.5` rule-based shift prediction and `NMREXP-V1` heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum HeteroNucleus {
    F19,
    P31,
    B11,
    Si29,
}

impl HeteroNucleus {
    /// Canonical nucleus symbol (`"19F"`, `"31P"`, `"11B"`, `"29Si"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::F19 => "19F",
            Self::P31 => "31P",
            Self::B11 => "11B",
            Self::Si29 => "29Si",
        }
    }

    /// Periodic-table element symbol matched against [`AnalytMol`] atoms.
    pub fn element_symbol(&self) -> &'static str {
        match self {
            Self::F19 => "F",
            Self::P31 => "P",
            Self::B11 => "B",
            Self::Si29 => "Si",
        }
    }

    /// Primary chemical-shift referencing standard (`0.0 ppm`).
    pub fn reference_standard(&self) -> &'static str {
        match self {
            Self::F19 => "CFCl3 (0.0 ppm)",
            Self::P31 => "85% H3PO4 (0.0 ppm)",
            Self::B11 => "BF3·OEt2 (0.0 ppm)",
            Self::Si29 => "TMS (0.0 ppm)",
        }
    }

    /// Parse a heteronucleus tag case-insensitively (e.g. `"19F"`, `"f19"`, `"31P"`, `"11B"`, `"29Si"`).
    pub fn parse(raw: &str) -> Result<Self, HeteroNucleusError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "19f" | "f19" | "f-19" => Ok(Self::F19),
            "31p" | "p31" | "p-31" => Ok(Self::P31),
            "11b" | "b11" | "b-11" => Ok(Self::B11),
            "29si" | "si29" | "si-29" => Ok(Self::Si29),
            other => Err(HeteroNucleusError::UnsupportedNucleus(other.to_string())),
        }
    }

    /// All four supported heteronuclei in canonical order.
    pub const ALL: [Self; 4] = [Self::F19, Self::P31, Self::B11, Self::Si29];
}

impl fmt::Display for HeteroNucleus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Structured error type for heteronucleus prediction, `NMREXP-V1` loading, and peak matching.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum HeteroNucleusError {
    /// Molecule, SMILES, or input collection was empty.
    EmptyInput(String),
    /// Molecular graph failed parsing or structural validation.
    InvalidMolecule(String),
    /// Nucleus tag is not one of `19F`, `31P`, `11B`, `29Si`.
    UnsupportedNucleus(String),
    /// Tolerance, penalty, or numeric input was invalid/non-finite.
    InvalidParameter(String),
    /// `NMREXP-V1` bundle JSON or schema validation failed.
    BundleFormat(String),
    /// Bundle nucleus did not match the requested nucleus.
    WrongNucleus {
        expected: HeteroNucleus,
        actual: HeteroNucleus,
    },
    /// Bundle rejected fail-closed because weights are untrained or unverified.
    UntrainedWeights(String),
    /// Error propagated from [`LazyModelRegistry`].
    LazyLoader(String),
    /// Hungarian solver error.
    SolverError(String),
}

impl fmt::Display for HeteroNucleusError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput(msg) => write!(f, "empty input: {msg}"),
            Self::InvalidMolecule(msg) => write!(f, "invalid molecule: {msg}"),
            Self::UnsupportedNucleus(nuc) => write!(
                f,
                "unsupported heteronucleus '{nuc}'; expected one of 19F, 31P, 11B, 29Si"
            ),
            Self::InvalidParameter(msg) => write!(f, "invalid parameter: {msg}"),
            Self::BundleFormat(msg) => write!(f, "NMREXP-V1 bundle error: {msg}"),
            Self::WrongNucleus { expected, actual } => write!(
                f,
                "NMREXP-V1 nucleus mismatch: expected {expected}, found {actual}"
            ),
            Self::UntrainedWeights(msg) => {
                write!(f, "refusing untrained NMREXP-V1 weights: {msg}")
            }
            Self::LazyLoader(msg) => write!(f, "lazy model loader error: {msg}"),
            Self::SolverError(msg) => write!(f, "Hungarian matcher error: {msg}"),
        }
    }
}

impl std::error::Error for HeteroNucleusError {}

impl From<LazyModelError> for HeteroNucleusError {
    fn from(err: LazyModelError) -> Self {
        match err {
            LazyModelError::UntrainedWeights(msg) => Self::UntrainedWeights(msg),
            other => Self::LazyLoader(other.to_string()),
        }
    }
}

/// Characteristic spin–spin *J*-coupling prediction for a heteronucleus site.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeteroCoupling {
    /// Magnitude of the scalar coupling constant in Hz.
    pub j_hz: f64,
    /// Bond separation (`1` = one-bond, `2` = geminal, `3` = vicinal).
    pub n_bonds: u8,
    /// Coupled partner element symbol (e.g. `"C"`, `"H"`, `"F"`, `"P"`).
    pub partner_element: String,
    /// Partner atom indices in the [`AnalytMol`] graph.
    pub partner_atoms: Vec<usize>,
    /// Number of equivalent spin-1/2 (or coupled) partner nuclei contributing to splitting.
    pub multiplicity_count: usize,
    /// Human-readable coupling notation (e.g. `"1J(C,F)"`, `"2J(H,F)"`, `"1J(P,F)"`).
    pub label: String,
}

/// Predicted chemical shift, uncertainty (`±σ`),
/// and *J*-couplings for one heteronucleus site.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeteroShiftPrediction {
    pub nucleus: HeteroNucleus,
    pub atom_indices: Vec<usize>,
    pub shift_ppm: f64,
    pub sigma_ppm: f64,
    pub reference: String,
    pub environment_label: String,
    pub h_count: u8,
    pub multiplicity: String,
    pub couplings: Vec<HeteroCoupling>,
    pub source: String,
    /// Optional per-atom familiarity/OOD metadata (`None` if no familiarity table is loaded).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub familiarity: Option<crate::chem_analyt::familiarity::SignalFamiliarity>,
}

// ============================================================================
// 1. Multi-Nucleus Literature Shift & J-Coupling Predictors
// ============================================================================

/// Predict chemical shifts using the embedded `NMRexp` `FNMRGN01` V2 GNN ensembles
/// (`CDCl3` default solvent), preserving rule-based `environment_label`, `h_count`,
/// `multiplicity`, and characteristic *J*-couplings, and falling back cleanly to
/// `literature-rule-v1` if graph extraction exceeds safety bounds.
pub fn predict_heteronucleus_shifts(
    mol: &AnalytMol,
    nucleus: HeteroNucleus,
) -> Result<Vec<HeteroShiftPrediction>, HeteroNucleusError> {
    predict_heteronucleus_shifts_in_solvent(mol, nucleus, Some("CDCl3"))
}

fn apply_gnn_overlay(
    mol: &AnalytMol,
    preds: &mut [HeteroShiftPrediction],
    atom_preds: &[AtomShiftPrediction],
    source_tag: &str,
) {
    let mut by_mol_idx: BTreeMap<usize, (f64, f64, f64, f64)> = BTreeMap::new();
    for ap in atom_preds {
        by_mol_idx.insert(
            ap.mol_atom_idx,
            (
                ap.mu_ppm,
                ap.sd_ppm,
                ap.aleatoric_sd_ppm,
                ap.epistemic_sd_ppm,
            ),
        );
    }
    let fam_tbl = crate::chem_analyt::familiarity::embedded_familiarity_table();
    for p in preds {
        if is_exact_identity_inorganic_site(&p.environment_label) {
            continue;
        }
        if let Some(&atom_idx) = p.atom_indices.first() {
            if let Some(&(mu, sd, al, ep)) = by_mol_idx.get(&atom_idx) {
                if mu.is_finite() && sd.is_finite() && sd > 0.0 {
                    // Never change predicted shift_ppm; only widen sigma_ppm when unfamiliar.
                    p.shift_ppm = mu;
                    let mut final_sd = sd;
                    p.familiarity = fam_tbl.and_then(|tbl| {
                        let fam_nuc = crate::chem_analyt::familiarity::FamiliarityNucleus::from_hetero_nucleus(p.nucleus);
                        let af = crate::chem_analyt::familiarity::assess_atom_familiarity_with_table(
                            mol,
                            atom_idx,
                            fam_nuc,
                            tbl,
                            Some(ep),
                            Some(al),
                        )?;
                        let max_sd = tbl
                            .for_nucleus(fam_nuc)
                            .map_or_else(|| fam_nuc.default_max_sigma_ppm(), |nt| f64::from(nt.max_sigma_ppm));
                        final_sd = crate::chem_analyt::familiarity::widen_sd_ppm(final_sd, &af, max_sd);
                        Some(crate::chem_analyt::familiarity::SignalFamiliarity::from(&af))
                    });
                    p.sigma_ppm = final_sd;
                    p.source = source_tag.to_string();
                }
            }
        }
    }
}

/// Predict chemical shifts in a specified `solvent` (e.g. `Some("CDCl3")`, `Some("DMSO-d6")`)
/// using the embedded `NMRexp` `FNMRGN01` V2 GNN ensemble for `nucleus`, keeping exact-identity
/// inorganic counterions/standards (`PF6-`, `BH4-`, `CFCl3`, `PH3`) on `literature-rule-v1` and
/// falling back cleanly if graph extraction exceeds `MAX_ATOMS` / `MAX_BONDS`.
pub fn predict_heteronucleus_shifts_in_solvent(
    mol: &AnalytMol,
    nucleus: HeteroNucleus,
    solvent: Option<&str>,
) -> Result<Vec<HeteroShiftPrediction>, HeteroNucleusError> {
    let mut preds = predict_heteronucleus_shifts_rule_based(mol, nucleus)?;
    if preds.is_empty() {
        return Ok(preds);
    }
    let Ok(bundle) = embedded_hetero_gnn_bundle(nucleus) else {
        return Ok(preds);
    };
    let Ok(features) = try_extract_nmr_graph_features_t25_1(mol, solvent) else {
        return Ok(preds);
    };
    let Ok(atom_preds) = bundle.forward_all_heavy_atoms(&features, true, false) else {
        return Ok(preds);
    };
    apply_gnn_overlay(mol, &mut preds, &atom_preds, NMREXP_GNN_SOURCE_TAG);
    Ok(preds)
}

/// Predict chemical shifts for `nucleus` using an explicit [`HeteroPredictorMode`].
pub fn predict_heteronucleus_shifts_with_mode(
    mol: &AnalytMol,
    nucleus: HeteroNucleus,
    solvent: Option<&str>,
    mode: HeteroPredictorMode,
) -> Result<Vec<HeteroShiftPrediction>, HeteroNucleusError> {
    match mode {
        HeteroPredictorMode::Gnn => predict_heteronucleus_shifts_in_solvent(mol, nucleus, solvent),
        HeteroPredictorMode::Rule => predict_heteronucleus_shifts_rule_based(mol, nucleus),
    }
}

/// Predict chemical shifts across all four heteronuclei using an explicit [`HeteroPredictorMode`].
pub fn predict_all_heteronucleus_shifts_with_mode(
    mol: &AnalytMol,
    solvent: Option<&str>,
    mode: HeteroPredictorMode,
) -> Result<Vec<HeteroShiftPrediction>, HeteroNucleusError> {
    validate_molecule(mol)?;
    let mut out = Vec::new();
    for nuc in HeteroNucleus::ALL {
        out.extend(predict_heteronucleus_shifts_with_mode(
            mol, nuc, solvent, mode,
        )?);
    }
    Ok(out)
}

/// Predict heteronuclear chemical shifts using a caller-supplied verified `FNMRGN01` V2
/// `NmrGnnBundle`, sharing the same exact-identity inorganic overlay guard as embedded mode
/// and preserving rule-based `environment_label`, `h_count`, `multiplicity`, and *J*-couplings.
pub fn predict_heteronucleus_shifts_with_gnn_bundle(
    mol: &AnalytMol,
    nucleus: HeteroNucleus,
    solvent: Option<&str>,
    bundle: &NmrGnnBundle,
    source_tag: &str,
) -> Result<Vec<HeteroShiftPrediction>, HeteroNucleusError> {
    let mut preds = predict_heteronucleus_shifts_rule_based(mol, nucleus)?;
    if preds.is_empty() {
        return Ok(preds);
    }
    let features = try_extract_nmr_graph_features_t25_1(mol, solvent)
        .map_err(|e| HeteroNucleusError::InvalidMolecule(e.to_string()))?;
    let atom_preds = bundle
        .forward_all_heavy_atoms(&features, true, false)
        .map_err(|e| HeteroNucleusError::BundleFormat(e.to_string()))?;
    apply_gnn_overlay(mol, &mut preds, &atom_preds, source_tag);
    Ok(preds)
}

/// Predict chemical shifts, `±σ` uncertainties,
/// and characteristic *J*-couplings strictly from peer-reviewed rule tables (`literature-rule-v1`).
pub fn predict_heteronucleus_shifts_rule_based(
    mol: &AnalytMol,
    nucleus: HeteroNucleus,
) -> Result<Vec<HeteroShiftPrediction>, HeteroNucleusError> {
    validate_molecule(mol)?;
    let adj = mol.adjacency();
    let (arom_atoms, _) = mol.perceive_aromaticity_flags();
    let target_el = nucleus.element_symbol();

    let mut out = Vec::new();
    for (idx, atom) in mol.atoms.iter().enumerate() {
        if atom.element != target_el {
            continue;
        }
        let pred = match nucleus {
            HeteroNucleus::F19 => predict_f19_site(mol, &adj, &arom_atoms, idx),
            HeteroNucleus::P31 => predict_p31_site(mol, &adj, &arom_atoms, idx),
            HeteroNucleus::B11 => predict_b11_site(mol, &adj, &arom_atoms, idx),
            HeteroNucleus::Si29 => predict_si29_site(mol, &adj, &arom_atoms, idx),
        };
        out.push(pred);
    }

    Ok(out)
}

/// Parse a SMILES string and predict heteronuclear shifts for `nucleus`.
pub fn predict_heteronucleus_shifts_from_smiles(
    smiles: &str,
    nucleus: HeteroNucleus,
) -> Result<Vec<HeteroShiftPrediction>, HeteroNucleusError> {
    let trimmed = smiles.trim();
    if trimmed.is_empty() {
        return Err(HeteroNucleusError::EmptyInput(
            "SMILES string must not be empty".to_string(),
        ));
    }
    let mol = AnalytMol::from_smiles(trimmed).map_err(HeteroNucleusError::InvalidMolecule)?;
    predict_heteronucleus_shifts(&mol, nucleus)
}

/// Predict shifts across all four supported heteronuclei (`19F`, `31P`, `11B`, `29Si`).
pub fn predict_all_heteronucleus_shifts(
    mol: &AnalytMol,
) -> Result<Vec<HeteroShiftPrediction>, HeteroNucleusError> {
    predict_all_heteronucleus_shifts_in_solvent(mol, Some("CDCl3"))
}

/// Predict shifts across all four supported heteronuclei in a specified `solvent`.
pub fn predict_all_heteronucleus_shifts_in_solvent(
    mol: &AnalytMol,
    solvent: Option<&str>,
) -> Result<Vec<HeteroShiftPrediction>, HeteroNucleusError> {
    validate_molecule(mol)?;
    let mut out = Vec::new();
    for nuc in HeteroNucleus::ALL {
        out.extend(predict_heteronucleus_shifts_in_solvent(mol, nuc, solvent)?);
    }
    Ok(out)
}

fn validate_molecule(mol: &AnalytMol) -> Result<(), HeteroNucleusError> {
    if mol.atoms.is_empty() {
        return Err(HeteroNucleusError::EmptyInput(
            "molecule contains no atoms".to_string(),
        ));
    }
    let n = mol.atoms.len();
    for (bi, b) in mol.bonds.iter().enumerate() {
        if b.a >= n || b.b >= n {
            return Err(HeteroNucleusError::InvalidMolecule(format!(
                "bond {bi} references out-of-bounds atom index ({}, {}) for {n} atoms",
                b.a, b.b
            )));
        }
    }
    Ok(())
}

fn is_hydrogen_symbol(el: &str) -> bool {
    matches!(el, "H" | "D" | "T")
}

fn count_heavy_neighbors(mol: &AnalytMol, adj: &[Vec<(usize, usize)>], idx: usize) -> usize {
    adj[idx]
        .iter()
        .filter(|&&(nb, _)| !is_hydrogen_symbol(&mol.atoms[nb].element))
        .count()
}

fn has_carbonyl_double_o(mol: &AnalytMol, adj: &[Vec<(usize, usize)>], c_idx: usize) -> bool {
    adj[c_idx]
        .iter()
        .any(|&(nb, bi)| mol.atoms[nb].element == "O" && mol.bonds[bi].order == 2)
}

fn is_hydroxy_oxygen(mol: &AnalytMol, adj: &[Vec<(usize, usize)>], o_idx: usize) -> bool {
    if mol.atoms[o_idx].element != "O" {
        return false;
    }
    let heavy_deg = count_heavy_neighbors(mol, adj, o_idx);
    heavy_deg == 1 && mol.total_h_count(o_idx) >= 1
}

fn collect_vicinal_h_atoms(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    center: usize,
    exclude_neighbor: usize,
) -> (usize, Vec<usize>) {
    let mut total = 0usize;
    let mut heavy_hosts = Vec::new();
    for &(nb, _) in &adj[center] {
        if nb == exclude_neighbor {
            continue;
        }
        let h_cnt = usize::from(mol.total_h_count(nb));
        if h_cnt > 0 {
            total += h_cnt;
            heavy_hosts.push(nb);
        }
    }
    (total, heavy_hosts)
}

fn first_order_multiplicity_label(n_equivalent_half_spin: usize) -> String {
    match n_equivalent_half_spin {
        0 => "s".to_string(),
        1 => "d".to_string(),
        2 => "t".to_string(),
        3 => "q".to_string(),
        4 => "quint".to_string(),
        5 => "sext".to_string(),
        6 => "sept".to_string(),
        _ => "m".to_string(),
    }
}

fn derive_multiplicity(couplings: &[HeteroCoupling]) -> String {
    // Derive dominant observed 1H / 19F / 31P splitting (skipping low-abundance 13C satellites).
    let active: Vec<&HeteroCoupling> = couplings
        .iter()
        .filter(|c| {
            c.multiplicity_count > 0 && matches!(c.partner_element.as_str(), "H" | "F" | "P")
        })
        .collect();
    if active.is_empty() {
        return "s".to_string();
    }
    if active.len() == 1 {
        return first_order_multiplicity_label(active[0].multiplicity_count);
    }
    // Check if the dominant coupling is clearly larger than secondary couplings.
    let mut sorted = active;
    sorted.sort_by(|a, b| {
        b.j_hz
            .partial_cmp(&a.j_hz)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.label.cmp(&b.label))
    });
    if sorted[0].j_hz > sorted[1].j_hz * 1.25 {
        let mut parts = String::new();
        for c in sorted.iter().take(2) {
            parts.push_str(&first_order_multiplicity_label(c.multiplicity_count));
        }
        parts
    } else {
        "m".to_string()
    }
}

fn predict_f19_site(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    arom_atoms: &[bool],
    idx: usize,
) -> HeteroShiftPrediction {
    let mut couplings = Vec::new();
    let h_count = mol.total_h_count(idx);

    let first_nb = adj[idx].first().copied();
    let Some((nb, _)) = first_nb else {
        return HeteroShiftPrediction {
            nucleus: HeteroNucleus::F19,
            atom_indices: vec![idx],
            shift_ppm: -120.0,
            sigma_ppm: 30.0,
            reference: HeteroNucleus::F19.reference_standard().to_string(),
            environment_label: "F- (unbonded/halide)".to_string(),
            h_count,
            multiplicity: "s".to_string(),
            couplings,
            source: NMREXP_RULE_SOURCE_TAG.to_string(),
            familiarity: None,
        };
    };

    let nb_atom = &mol.atoms[nb];
    let (shift_ppm, sigma_ppm, env_label) = match nb_atom.element.as_str() {
        "P" => {
            let p_f_count = adj[nb]
                .iter()
                .filter(|&&(x, _)| mol.atoms[x].element == "F")
                .count();
            let (shift, sigma, j_pf, label) = if p_f_count >= 6 {
                (-72.0, 6.0, 710.0, "PF6-")
            } else if p_f_count == 5 {
                (-66.0, 15.0, 930.0, "PF5")
            } else if p_f_count == 3 {
                (-34.0, 15.0, 1400.0, "PF3")
            } else {
                (-68.0, 25.0, 820.0, "P-F")
            };
            couplings.push(HeteroCoupling {
                j_hz: j_pf,
                n_bonds: 1,
                partner_element: "P".to_string(),
                partner_atoms: vec![nb],
                multiplicity_count: 1,
                label: "1J(P,F)".to_string(),
            });
            (shift, sigma, label.to_string())
        }
        "B" => {
            let b_f_count = adj[nb]
                .iter()
                .filter(|&&(x, _)| mol.atoms[x].element == "F")
                .count();
            let b_heavy_deg = count_heavy_neighbors(mol, adj, nb);
            let b_h = mol.total_h_count(nb);
            if b_f_count == 4 && b_heavy_deg == 4 && b_h == 0 {
                (-151.0, 8.0, "BF4-".to_string())
            } else if b_f_count == 3 && nb_atom.formal_charge < 0 {
                (-142.0, 12.0, "R-BF3-".to_string())
            } else if b_f_count == 2 && nb_atom.formal_charge < 0 {
                (-145.0, 12.0, "R2BF2-".to_string())
            } else {
                (-131.0, 16.0, "BF3-complex".to_string())
            }
        }
        "S" => {
            let o_dbl_count = adj[nb]
                .iter()
                .filter(|&&(x, bi)| mol.atoms[x].element == "O" && mol.bonds[bi].order == 2)
                .count();
            if o_dbl_count >= 2 {
                (60.0, 15.0, "R-SO2F".to_string())
            } else {
                (35.0, 25.0, "S-F".to_string())
            }
        }
        "Si" => (-155.0, 18.0, "Si-F".to_string()),
        "C" => {
            let f_on_c = adj[nb]
                .iter()
                .filter(|&&(x, _)| mol.atoms[x].element == "F")
                .count();
            let c_h_count = usize::from(mol.total_h_count(nb));
            let is_arom_c = arom_atoms.get(nb).copied().unwrap_or(false);
            let is_carbonyl = has_carbonyl_double_o(mol, adj, nb);
            let has_c_double = adj[nb]
                .iter()
                .any(|&(x, bi)| mol.atoms[x].element == "C" && mol.bonds[bi].order == 2);

            if is_carbonyl {
                couplings.push(HeteroCoupling {
                    j_hz: 275.0,
                    n_bonds: 1,
                    partner_element: "C".to_string(),
                    partner_atoms: vec![nb],
                    multiplicity_count: 1,
                    label: "1J(C,F)".to_string(),
                });
                (28.0, 12.0, "acyl-F".to_string())
            } else if c_h_count == 0
                && adj[nb]
                    .iter()
                    .filter(|&&(x, _)| mol.atoms[x].element == "Cl")
                    .count()
                    == 3
                && f_on_c == 1
                && adj[nb].len() == 4
            {
                couplings.push(HeteroCoupling {
                    j_hz: 337.0,
                    n_bonds: 1,
                    partner_element: "C".to_string(),
                    partner_atoms: vec![nb],
                    multiplicity_count: 1,
                    label: "1J(C,F)".to_string(),
                });
                (0.0, 1.0, "CFCl3".to_string())
            } else if is_arom_c {
                // Ar-F with simple electronic substituent adjustment.
                let mut shift = -113.5_f64;
                for &(ring_nb, _) in &adj[nb] {
                    if !arom_atoms.get(ring_nb).copied().unwrap_or(false) {
                        continue;
                    }
                    for &(sub, _) in &adj[ring_nb] {
                        if sub == nb || arom_atoms.get(sub).copied().unwrap_or(false) {
                            continue;
                        }
                        match mol.atoms[sub].element.as_str() {
                            "O" | "N" => shift -= 3.5,
                            "F" | "Cl" | "Br" => shift += 1.0,
                            "C" if has_carbonyl_double_o(mol, adj, sub) => shift += 3.0,
                            _ => {}
                        }
                    }
                }
                shift = shift.clamp(-125.0, -105.0);
                couplings.push(HeteroCoupling {
                    j_hz: 245.0,
                    n_bonds: 1,
                    partner_element: "C".to_string(),
                    partner_atoms: vec![nb],
                    multiplicity_count: 1,
                    label: "1J(C,F)".to_string(),
                });
                let (vic_h, vic_hosts) = collect_vicinal_h_atoms(mol, adj, nb, idx);
                if vic_h > 0 {
                    couplings.push(HeteroCoupling {
                        j_hz: 8.5,
                        n_bonds: 3,
                        partner_element: "H".to_string(),
                        partner_atoms: vic_hosts,
                        multiplicity_count: vic_h,
                        label: "3J(H,F)".to_string(),
                    });
                }
                (shift, 18.0, "Ar-F".to_string())
            } else if f_on_c >= 3 {
                let adj_arom = adj[nb].iter().any(|&(x, _)| {
                    x != idx
                        && mol.atoms[x].element == "C"
                        && arom_atoms.get(x).copied().unwrap_or(false)
                });
                let adj_carbonyl = adj[nb]
                    .iter()
                    .any(|&(x, _)| x != idx && has_carbonyl_double_o(mol, adj, x));
                let adj_o = adj[nb]
                    .iter()
                    .any(|&(x, _)| x != idx && mol.atoms[x].element == "O");
                let (shift, sigma, j_cf, label) = if adj_arom {
                    (-62.5, 8.0, 271.0, "Ar-CF3")
                } else if adj_o {
                    (-60.5, 10.0, 265.0, "O-CF3")
                } else if adj_carbonyl {
                    (-75.5, 10.0, 274.0, "CF3-C=O")
                } else {
                    (-69.0, 18.0, 272.0, "alkyl-CF3")
                };
                couplings.push(HeteroCoupling {
                    j_hz: j_cf,
                    n_bonds: 1,
                    partner_element: "C".to_string(),
                    partner_atoms: vec![nb],
                    multiplicity_count: 1,
                    label: "1J(C,F)".to_string(),
                });
                let (vic_h, vic_hosts) = collect_vicinal_h_atoms(mol, adj, nb, idx);
                if vic_h > 0 {
                    couplings.push(HeteroCoupling {
                        j_hz: 10.0,
                        n_bonds: 3,
                        partner_element: "H".to_string(),
                        partner_atoms: vic_hosts,
                        multiplicity_count: vic_h,
                        label: "3J(H,F)".to_string(),
                    });
                }
                (shift, sigma, label.to_string())
            } else if f_on_c == 2 {
                couplings.push(HeteroCoupling {
                    j_hz: 240.0,
                    n_bonds: 1,
                    partner_element: "C".to_string(),
                    partner_atoms: vec![nb],
                    multiplicity_count: 1,
                    label: "1J(C,F)".to_string(),
                });
                if c_h_count > 0 {
                    couplings.push(HeteroCoupling {
                        j_hz: 55.0,
                        n_bonds: 2,
                        partner_element: "H".to_string(),
                        partner_atoms: vec![nb],
                        multiplicity_count: c_h_count,
                        label: "2J(H,F)".to_string(),
                    });
                }
                let (vic_h, vic_hosts) = collect_vicinal_h_atoms(mol, adj, nb, idx);
                if vic_h > 0 {
                    couplings.push(HeteroCoupling {
                        j_hz: 15.5,
                        n_bonds: 3,
                        partner_element: "H".to_string(),
                        partner_atoms: vic_hosts,
                        multiplicity_count: vic_h,
                        label: "3J(H,F)".to_string(),
                    });
                }
                let label = if c_h_count >= 1 { "CHF2" } else { "CF2" };
                (-122.0, 20.0, label.to_string())
            } else if has_c_double {
                couplings.push(HeteroCoupling {
                    j_hz: 260.0,
                    n_bonds: 1,
                    partner_element: "C".to_string(),
                    partner_atoms: vec![nb],
                    multiplicity_count: 1,
                    label: "1J(C,F)".to_string(),
                });
                if c_h_count > 0 {
                    couplings.push(HeteroCoupling {
                        j_hz: 80.0,
                        n_bonds: 2,
                        partner_element: "H".to_string(),
                        partner_atoms: vec![nb],
                        multiplicity_count: c_h_count,
                        label: "2J(H,F)".to_string(),
                    });
                }
                (-125.0, 25.0, "vinyl-F".to_string())
            } else {
                // Aliphatic monofluoride: CH3F, CH2F, CHF, tertiary C-F.
                let (shift, sigma, j_cf, j_2hf, j_3hf, label) = match c_h_count {
                    3 => (-222.0, 12.0, 162.0, 46.5, 0.0, "CH3F"),
                    2 => (-214.0, 15.0, 168.0, 47.5, 24.0, "CH2F"),
                    1 => (-176.0, 20.0, 180.0, 48.0, 21.0, "CHF"),
                    _ => (-145.0, 24.0, 188.0, 0.0, 19.0, "C(quat)-F"),
                };
                couplings.push(HeteroCoupling {
                    j_hz: j_cf,
                    n_bonds: 1,
                    partner_element: "C".to_string(),
                    partner_atoms: vec![nb],
                    multiplicity_count: 1,
                    label: "1J(C,F)".to_string(),
                });
                if c_h_count > 0 {
                    couplings.push(HeteroCoupling {
                        j_hz: j_2hf,
                        n_bonds: 2,
                        partner_element: "H".to_string(),
                        partner_atoms: vec![nb],
                        multiplicity_count: c_h_count,
                        label: "2J(H,F)".to_string(),
                    });
                }
                let (vic_h, vic_hosts) = collect_vicinal_h_atoms(mol, adj, nb, idx);
                if vic_h > 0 && j_3hf > 0.0 {
                    couplings.push(HeteroCoupling {
                        j_hz: j_3hf,
                        n_bonds: 3,
                        partner_element: "H".to_string(),
                        partner_atoms: vic_hosts,
                        multiplicity_count: vic_h,
                        label: "3J(H,F)".to_string(),
                    });
                }
                (shift, sigma, label.to_string())
            }
        }
        _ => (-120.0, 35.0, format!("{}-F", nb_atom.element)),
    };

    let multiplicity = derive_multiplicity(&couplings);
    HeteroShiftPrediction {
        nucleus: HeteroNucleus::F19,
        atom_indices: vec![idx],
        shift_ppm,
        sigma_ppm,
        reference: HeteroNucleus::F19.reference_standard().to_string(),
        environment_label: env_label,
        h_count,
        multiplicity,
        couplings,
        source: NMREXP_RULE_SOURCE_TAG.to_string(),
        familiarity: None,
    }
}

fn predict_p31_site(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    arom_atoms: &[bool],
    idx: usize,
) -> HeteroShiftPrediction {
    let mut couplings = Vec::new();
    let h_count = mol.total_h_count(idx);

    let mut n_f = 0usize;
    let mut f_atoms = Vec::new();
    let mut n_o_double = 0usize;
    let mut n_s_double = 0usize;
    let mut n_o_single = 0usize;
    let mut n_oh = 0usize;
    let mut n_c = 0usize;
    let mut n_arom_c = 0usize;
    let mut n_me_c = 0usize;
    let mut c_atoms = Vec::new();

    for &(nb, bi) in &adj[idx] {
        let el = mol.atoms[nb].element.as_str();
        let order = mol.bonds[bi].order;
        match el {
            "F" => {
                n_f += 1;
                f_atoms.push(nb);
            }
            "O" if order == 2 => n_o_double += 1,
            "O" => {
                n_o_single += 1;
                if is_hydroxy_oxygen(mol, adj, nb) {
                    n_oh += 1;
                }
            }
            "S" if order == 2 => n_s_double += 1,
            "C" => {
                n_c += 1;
                c_atoms.push(nb);
                if arom_atoms.get(nb).copied().unwrap_or(false) {
                    n_arom_c += 1;
                } else if count_heavy_neighbors(mol, adj, nb) == 1 && mol.total_h_count(nb) == 3 {
                    n_me_c += 1;
                }
            }
            _ => {}
        }
    }

    let charge = mol.atoms[idx].formal_charge;
    let p_heavy_deg = count_heavy_neighbors(mol, adj, idx);
    let (shift_ppm, sigma_ppm, env_label, is_pv) = if n_f == 6 && p_heavy_deg == 6 && h_count == 0 {
        couplings.push(HeteroCoupling {
            j_hz: 710.0,
            n_bonds: 1,
            partner_element: "F".to_string(),
            partner_atoms: f_atoms,
            multiplicity_count: n_f,
            label: "1J(P,F)".to_string(),
        });
        (-144.0, 5.0, "PF6-".to_string(), true)
    } else if n_f == 5 {
        couplings.push(HeteroCoupling {
            j_hz: 930.0,
            n_bonds: 1,
            partner_element: "F".to_string(),
            partner_atoms: f_atoms,
            multiplicity_count: n_f,
            label: "1J(P,F)".to_string(),
        });
        (-80.0, 14.0, "PF5".to_string(), true)
    } else if n_f == 3 && n_o_double == 0 {
        couplings.push(HeteroCoupling {
            j_hz: 1400.0,
            n_bonds: 1,
            partner_element: "F".to_string(),
            partner_atoms: f_atoms,
            multiplicity_count: n_f,
            label: "1J(P,F)".to_string(),
        });
        (97.0, 16.0, "PF3".to_string(), false)
    } else if n_o_double >= 1 {
        if n_o_single >= 3 {
            let shift = (0.0_f64 + 0.4 * (n_oh as f64)).clamp(-5.0, 5.0);
            let label = if n_oh == n_o_single { "H3PO4" } else { "PO4R3" };
            (shift, 6.0, label.to_string(), true)
        } else if n_o_single == 2 && n_c == 1 {
            (25.0, 14.0, "phosphonate".to_string(), true)
        } else if n_o_single == 2 && h_count >= 1 {
            (7.0, 10.0, "H-phosphonate".to_string(), true)
        } else if n_o_single == 1 && n_c == 2 {
            (42.0, 15.0, "phosphinate".to_string(), true)
        } else if n_c == 3 {
            let shift = if n_arom_c == 3 {
                29.0
            } else if n_me_c == 3 {
                36.0
            } else {
                44.0
            };
            let label = if n_arom_c == 3 { "Ph3P=O" } else { "R3P=O" };
            (shift, 14.0, label.to_string(), true)
        } else {
            (32.0, 20.0, "P=O".to_string(), true)
        }
    } else if n_s_double >= 1 {
        (45.0, 18.0, "R3P=S".to_string(), true)
    } else if n_o_single >= 3 {
        (140.0, 12.0, "P(OR)3".to_string(), false)
    } else if n_o_single == 2 && n_c >= 1 {
        (160.0, 18.0, "RP(OR)2".to_string(), false)
    } else if n_o_single == 1 && n_c >= 2 {
        (112.0, 18.0, "R2POR".to_string(), false)
    } else if charge > 0 && n_c >= 4 {
        (22.0, 12.0, "PR4+".to_string(), true)
    } else if n_c >= 3 {
        let shift = if n_arom_c == 3 {
            -5.5
        } else if n_arom_c > 0 {
            -14.0
        } else if n_me_c == 3 {
            -58.0
        } else {
            -26.0
        };
        let label = if n_arom_c == 3 { "PPh3" } else { "PR3" };
        (shift, 16.0, label.to_string(), false)
    } else if h_count > 0 && n_c >= 1 {
        (-45.0, 25.0, "RPH2/R2PH".to_string(), false)
    } else if h_count == 3 && p_heavy_deg == 0 && charge == 0 {
        (-240.0, 5.0, "PH3".to_string(), false)
    } else {
        (0.0, 65.0, "P(generic)".to_string(), false)
    };

    if h_count > 0 {
        let j_ph = if is_pv { 685.0 } else { 215.0 };
        couplings.push(HeteroCoupling {
            j_hz: j_ph,
            n_bonds: 1,
            partner_element: "H".to_string(),
            partner_atoms: vec![idx],
            multiplicity_count: usize::from(h_count),
            label: "1J(P,H)".to_string(),
        });
    }
    if !c_atoms.is_empty() && n_f == 0 {
        let j_pc = if is_pv {
            if n_o_single == 2 {
                145.0
            } else {
                68.0
            }
        } else {
            16.0
        };
        couplings.push(HeteroCoupling {
            j_hz: j_pc,
            n_bonds: 1,
            partner_element: "C".to_string(),
            partner_atoms: c_atoms.clone(),
            multiplicity_count: c_atoms.len(),
            label: "1J(P,C)".to_string(),
        });
    }

    let multiplicity = derive_multiplicity(&couplings);
    HeteroShiftPrediction {
        nucleus: HeteroNucleus::P31,
        atom_indices: vec![idx],
        shift_ppm,
        sigma_ppm,
        reference: HeteroNucleus::P31.reference_standard().to_string(),
        environment_label: env_label,
        h_count,
        multiplicity,
        couplings,
        source: NMREXP_RULE_SOURCE_TAG.to_string(),
        familiarity: None,
    }
}

fn predict_b11_site(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    arom_atoms: &[bool],
    idx: usize,
) -> HeteroShiftPrediction {
    let mut couplings = Vec::new();
    let h_count = mol.total_h_count(idx);
    let charge = mol.atoms[idx].formal_charge;

    let mut n_f = 0usize;
    let mut f_atoms = Vec::new();
    let mut n_o = 0usize;
    let mut n_oh = 0usize;
    let mut n_c = 0usize;
    let mut n_arom_c = 0usize;
    for &(nb, _) in &adj[idx] {
        match mol.atoms[nb].element.as_str() {
            "F" => {
                n_f += 1;
                f_atoms.push(nb);
            }
            "O" => {
                n_o += 1;
                if is_hydroxy_oxygen(mol, adj, nb) {
                    n_oh += 1;
                }
            }
            "C" => {
                n_c += 1;
                if arom_atoms.get(nb).copied().unwrap_or(false) {
                    n_arom_c += 1;
                }
            }
            _ => {}
        }
    }

    let b_heavy_deg = count_heavy_neighbors(mol, adj, idx);
    let (shift_ppm, sigma_ppm, env_label) = if h_count == 4 && b_heavy_deg == 0 {
        (-40.0, 4.0, "BH4-".to_string())
    } else if n_f == 4 && b_heavy_deg == 4 && h_count == 0 {
        couplings.push(HeteroCoupling {
            j_hz: 1.4,
            n_bonds: 1,
            partner_element: "F".to_string(),
            partner_atoms: f_atoms,
            multiplicity_count: n_f,
            label: "1J(B,F)".to_string(),
        });
        (-1.2, 3.0, "BF4-".to_string())
    } else if n_f == 3 {
        couplings.push(HeteroCoupling {
            j_hz: 14.5,
            n_bonds: 1,
            partner_element: "F".to_string(),
            partner_atoms: f_atoms,
            multiplicity_count: n_f,
            label: "1J(B,F)".to_string(),
        });
        (0.0, 6.0, "BF3-complex".to_string())
    } else if n_c == 1 && n_o == 2 {
        if n_oh == 2 {
            let shift = if n_arom_c == 1 { 28.5 } else { 32.0 };
            (shift, 5.0, "RB(OH)2".to_string())
        } else {
            let shift = if n_arom_c == 1 { 30.5 } else { 33.5 };
            (shift, 6.0, "RB(OR)2".to_string())
        }
    } else if n_o == 3 && n_c == 0 {
        (18.5, 5.0, "B(OR)3/B(OH)3".to_string())
    } else if n_c == 3 && n_o == 0 {
        (82.0, 16.0, "BR3".to_string())
    } else if charge < 0 && h_count > 0 {
        (-18.0, 16.0, "RBH-ate".to_string())
    } else if h_count > 0 {
        (15.0, 18.0, "hydroborane".to_string())
    } else {
        (25.0, 30.0, "B(generic)".to_string())
    };

    if h_count > 0 {
        let j_bh = if h_count >= 4 { 81.0 } else { 88.0 };
        couplings.push(HeteroCoupling {
            j_hz: j_bh,
            n_bonds: 1,
            partner_element: "H".to_string(),
            partner_atoms: vec![idx],
            multiplicity_count: usize::from(h_count),
            label: "1J(B,H)".to_string(),
        });
    }

    let multiplicity = derive_multiplicity(&couplings);
    HeteroShiftPrediction {
        nucleus: HeteroNucleus::B11,
        atom_indices: vec![idx],
        shift_ppm,
        sigma_ppm,
        reference: HeteroNucleus::B11.reference_standard().to_string(),
        environment_label: env_label,
        h_count,
        multiplicity,
        couplings,
        source: NMREXP_RULE_SOURCE_TAG.to_string(),
        familiarity: None,
    }
}

fn smallest_ring_size_containing(
    adj: &[Vec<(usize, usize)>],
    start: usize,
    max_size: usize,
) -> Option<usize> {
    let mut best: Option<usize> = None;
    for &(first_nb, first_bi) in &adj[start] {
        // BFS from first_nb back to start without reusing edge first_bi.
        let mut dist = vec![usize::MAX; adj.len()];
        let mut queue = std::collections::VecDeque::new();
        dist[first_nb] = 1;
        queue.push_back(first_nb);
        while let Some(u) = queue.pop_front() {
            let d = dist[u];
            if d >= max_size {
                continue;
            }
            for &(v, bi) in &adj[u] {
                if bi == first_bi {
                    continue;
                }
                if v == start {
                    let cyc_len = d + 1;
                    if cyc_len <= max_size && best.is_none_or(|b| cyc_len < b) {
                        best = Some(cyc_len);
                    }
                    break;
                }
                if dist[v] == usize::MAX {
                    dist[v] = d + 1;
                    queue.push_back(v);
                }
            }
        }
    }
    best
}

fn predict_si29_site(
    mol: &AnalytMol,
    adj: &[Vec<(usize, usize)>],
    arom_atoms: &[bool],
    idx: usize,
) -> HeteroShiftPrediction {
    let mut couplings = Vec::new();
    let h_count = mol.total_h_count(idx);

    let mut n_o = 0usize;
    let mut n_c = 0usize;
    let mut n_me = 0usize;
    let mut n_arom_c = 0usize;
    let mut n_alkyne_c = 0usize;
    let mut n_si = 0usize;
    let mut n_f = 0usize;
    let mut n_cl = 0usize;
    let mut c_atoms = Vec::new();
    let mut f_atoms = Vec::new();

    for &(nb, _) in &adj[idx] {
        match mol.atoms[nb].element.as_str() {
            "O" => n_o += 1,
            "Si" => n_si += 1,
            "C" => {
                n_c += 1;
                c_atoms.push(nb);
                let has_triple = adj[nb]
                    .iter()
                    .any(|&(x, bi)| x != idx && mol.bonds[bi].order == 3);
                if has_triple {
                    n_alkyne_c += 1;
                } else if arom_atoms.get(nb).copied().unwrap_or(false) {
                    n_arom_c += 1;
                } else if count_heavy_neighbors(mol, adj, nb) == 1 && mol.total_h_count(nb) == 3 {
                    n_me += 1;
                }
            }
            "F" => {
                n_f += 1;
                f_atoms.push(nb);
            }
            "Cl" => n_cl += 1,
            _ => {}
        }
    }

    let silacycle_size = smallest_ring_size_containing(adj, idx, 6);

    let (shift_ppm, sigma_ppm, j_sic, j_2sih, env_label) = if n_o >= 4 {
        (-92.0, 14.0, 0.0, 0.0, "Si(OR)4".to_string())
    } else if n_o == 3 && n_c == 1 {
        (-52.0, 15.0, 95.0, 7.8, "RSi(OR)3".to_string())
    } else if n_o == 2 && n_c == 2 {
        (-20.0, 12.0, 74.0, 7.5, "R2SiO2".to_string())
    } else if n_o == 1 && n_c == 3 {
        (17.5, 15.0, 58.0, 7.0, "R3Si-O".to_string())
    } else if n_c == 4 && n_me == 4 {
        (0.0, 1.0, 50.2, 6.6, "SiMe4".to_string())
    } else if n_o == 0 && n_f == 0 && n_cl == 0 && n_alkyne_c >= 1 {
        // Silyl-alkyne (-C#C-SiR3): Marsmann (1981), Me3Si-C#CR ≈ -18 ppm;
        // bulkier iPr3Si / hydrido-silyl-alkynes span ~-2 to -59 ppm.
        (-18.0, 15.0, 82.0, 6.8, "R3Si-alkyne".to_string())
    } else if n_o == 0 && n_f == 0 && n_cl == 0 && n_si >= 1 {
        // Disilane / polysilane (Si-Si): Marsmann (1981), Me3Si-SiMe3 ≈ -19.8 ppm.
        (-20.0, 20.0, 52.0, 6.6, "Si-Si".to_string())
    } else if n_o == 0
        && n_f == 0
        && n_cl == 0
        && silacycle_size.is_some_and(|s| (4..=6).contains(&s))
    {
        // 4/5/6-membered silacycle: Marsmann (1981), typical range -12 to -28 ppm
        // (up to +6 ppm for strained/hydrido 5-rings).
        (-14.0, 18.0, 58.0, 6.8, "silacycle".to_string())
    } else if n_c >= 3 && n_arom_c > 0 && n_o == 0 && n_f == 0 && n_cl == 0 {
        // Aryl-substituted silanes (Ar-SiR3 / Ar2SiHR): Marsmann (1981), -4 to -33 ppm.
        (-8.0, 14.0, 64.0, 6.9, "Ar-SiR3".to_string())
    } else if n_c >= 3 && n_o == 0 && n_f == 0 && n_cl == 0 {
        (2.0, 12.0, 52.0, 6.8, "R3Si-".to_string())
    } else if n_f >= 1 {
        couplings.push(HeteroCoupling {
            j_hz: 275.0,
            n_bonds: 1,
            partner_element: "F".to_string(),
            partner_atoms: f_atoms,
            multiplicity_count: n_f,
            label: "1J(Si,F)".to_string(),
        });
        (31.0, 18.0, 56.0, 7.2, "Si-F".to_string())
    } else if n_cl >= 1 {
        (30.0, 16.0, 58.0, 7.2, "Si-Cl".to_string())
    } else {
        (0.0, 40.0, 52.0, 6.8, "Si(generic)".to_string())
    };

    if h_count > 0 {
        couplings.push(HeteroCoupling {
            j_hz: 185.0,
            n_bonds: 1,
            partner_element: "H".to_string(),
            partner_atoms: vec![idx],
            multiplicity_count: usize::from(h_count),
            label: "1J(Si,H)".to_string(),
        });
    }
    if !c_atoms.is_empty() && j_sic > 0.0 {
        couplings.push(HeteroCoupling {
            j_hz: j_sic,
            n_bonds: 1,
            partner_element: "C".to_string(),
            partner_atoms: c_atoms.clone(),
            multiplicity_count: c_atoms.len(),
            label: "1J(Si,C)".to_string(),
        });
    }
    if j_2sih > 0.0 {
        let mut beta_h = 0usize;
        let mut beta_hosts = Vec::new();
        for &c_idx in &c_atoms {
            let hc = usize::from(mol.total_h_count(c_idx));
            if hc > 0 {
                beta_h += hc;
                beta_hosts.push(c_idx);
            }
        }
        if beta_h > 0 {
            couplings.push(HeteroCoupling {
                j_hz: j_2sih,
                n_bonds: 2,
                partner_element: "H".to_string(),
                partner_atoms: beta_hosts,
                multiplicity_count: beta_h,
                label: "2J(Si,H)".to_string(),
            });
        }
    }

    let multiplicity = derive_multiplicity(&couplings);
    HeteroShiftPrediction {
        nucleus: HeteroNucleus::Si29,
        atom_indices: vec![idx],
        shift_ppm,
        sigma_ppm,
        reference: HeteroNucleus::Si29.reference_standard().to_string(),
        environment_label: env_label,
        h_count,
        multiplicity,
        couplings,
        source: NMREXP_RULE_SOURCE_TAG.to_string(),
        familiarity: None,
    }
}

// ============================================================================
// 2. Lazy SHA-256-Verified NMREXP-V1 Neural Head Loader
// ============================================================================

/// Serializable `NMREXP-V1` heteronucleus neural head bundle loaded strictly on demand
/// via [`LazyModelRegistry`]. Zero bundled weights are shipped in the crate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NmrExpHeadBundle {
    pub format_version: String,
    pub model_id: String,
    pub nucleus: HeteroNucleus,
    pub weights_trained: bool,
    pub weights_provenance: String,
    pub license: String,
    pub source_doi: String,
    #[serde(default)]
    pub sha256_payload: String,
    pub shift_offset_ppm: f64,
    pub shift_scale: f64,
    #[serde(default)]
    pub layer_weights: Vec<Vec<f64>>,
    #[serde(default)]
    pub corpus_entry_count: u64,
    #[serde(default)]
    pub holdout_firewall_verified: bool,
}

impl NmrExpHeadBundle {
    /// Compute the canonical SHA-256 hex digest of this bundle's immutable header and weights
    /// (excluding the `sha256_payload` self-field).
    pub fn compute_payload_sha256(&self) -> Result<String, HeteroNucleusError> {
        validate_nmrexp_bundle_values(self)?;
        let mut canonical = String::new();
        canonical.push_str(&self.format_version);
        canonical.push('\n');
        canonical.push_str(&self.model_id);
        canonical.push('\n');
        canonical.push_str(self.nucleus.as_str());
        canonical.push('\n');
        canonical.push_str(if self.weights_trained { "1" } else { "0" });
        canonical.push('\n');
        canonical.push_str(&self.weights_provenance);
        canonical.push('\n');
        canonical.push_str(&self.license);
        canonical.push('\n');
        canonical.push_str(&self.source_doi);
        canonical.push('\n');
        canonical.push_str(&format!(
            "{:016x}:{:016x}\n",
            self.shift_offset_ppm.to_bits(),
            self.shift_scale.to_bits()
        ));
        canonical.push_str(&format!(
            "{}:{}\n",
            self.corpus_entry_count,
            if self.holdout_firewall_verified {
                "1"
            } else {
                "0"
            }
        ));
        for layer in &self.layer_weights {
            canonical.push_str(&format!("L{}:", layer.len()));
            for &w in layer {
                canonical.push_str(&format!("{:016x},", w.to_bits()));
            }
            canonical.push('\n');
        }
        Ok(sha256_hex(canonical.as_bytes()))
    }
}

/// Build a [`LazyModelSpec`] for an `NMREXP-V1` JSON weight bundle bounded by
/// `min(MAX_NMREXP_BUNDLE_BYTES, MAX_LAZY_MODEL_BYTES)`.
pub fn nmrexp_lazy_bundle_spec(
    model_id: impl Into<String>,
    kind: LazyModelKind,
    filename: impl Into<String>,
    expected_sha256: impl Into<String>,
    license: impl Into<String>,
    source_url: impl Into<String>,
) -> LazyModelSpec {
    LazyModelSpec {
        kind,
        model_id: model_id.into(),
        format_version: NMREXP_BUNDLE_FORMAT_V1.to_string(),
        expected_sha256: expected_sha256.into(),
        filename: filename.into(),
        max_bytes: MAX_NMREXP_BUNDLE_BYTES.min(MAX_LAZY_MODEL_BYTES),
        license: license.into(),
        source_url: source_url.into(),
    }
}

fn validate_nmrexp_bundle_values(bundle: &NmrExpHeadBundle) -> Result<(), HeteroNucleusError> {
    if bundle.format_version != NMREXP_BUNDLE_FORMAT_V1 {
        return Err(HeteroNucleusError::BundleFormat(format!(
            "expected format_version '{}', got '{}'",
            NMREXP_BUNDLE_FORMAT_V1, bundle.format_version
        )));
    }
    if bundle.model_id.trim().is_empty() {
        return Err(HeteroNucleusError::BundleFormat(
            "model_id must not be empty".to_string(),
        ));
    }
    if bundle.weights_provenance.trim().is_empty() {
        return Err(HeteroNucleusError::BundleFormat(
            "weights_provenance must not be empty".to_string(),
        ));
    }
    if bundle.license.trim() != NMREXP_CANONICAL_LICENSE {
        return Err(HeteroNucleusError::BundleFormat(format!(
            "license '{}' rejected; strictly '{}' is required",
            bundle.license, NMREXP_CANONICAL_LICENSE
        )));
    }
    if !bundle.shift_offset_ppm.is_finite() || !bundle.shift_scale.is_finite() {
        return Err(HeteroNucleusError::BundleFormat(
            "shift_offset_ppm and shift_scale must be finite".to_string(),
        ));
    }
    if bundle.layer_weights.len() > MAX_NMREXP_LAYERS {
        return Err(HeteroNucleusError::BundleFormat(format!(
            "layer count {} exceeds maximum {MAX_NMREXP_LAYERS}",
            bundle.layer_weights.len()
        )));
    }
    for (li, layer) in bundle.layer_weights.iter().enumerate() {
        if layer.len() > MAX_NMREXP_LAYER_PARAMS {
            return Err(HeteroNucleusError::BundleFormat(format!(
                "layer {li} parameter count {} exceeds maximum {MAX_NMREXP_LAYER_PARAMS}",
                layer.len()
            )));
        }
        if layer.iter().any(|w| !w.is_finite()) {
            return Err(HeteroNucleusError::BundleFormat(format!(
                "layer {li} contains non-finite weight"
            )));
        }
    }
    Ok(())
}

fn parse_and_validate_nmrexp_bundle(
    bytes: &[u8],
    expected_nucleus: HeteroNucleus,
    require_trained: bool,
) -> Result<NmrExpHeadBundle, HeteroNucleusError> {
    if bytes.len() > MAX_NMREXP_BUNDLE_BYTES {
        return Err(HeteroNucleusError::BundleFormat(format!(
            "bundle size {} exceeds maximum {MAX_NMREXP_BUNDLE_BYTES}",
            bytes.len()
        )));
    }
    let json = std::str::from_utf8(bytes)
        .map_err(|e| HeteroNucleusError::BundleFormat(format!("invalid UTF-8 JSON: {e}")))?;
    let bundle: NmrExpHeadBundle = serde_json::from_str(json)
        .map_err(|e| HeteroNucleusError::BundleFormat(format!("JSON parse failed: {e}")))?;

    validate_nmrexp_bundle_values(&bundle)?;

    if bundle.nucleus != expected_nucleus {
        return Err(HeteroNucleusError::WrongNucleus {
            expected: expected_nucleus,
            actual: bundle.nucleus,
        });
    }

    if !bundle.sha256_payload.is_empty() {
        let computed = bundle.compute_payload_sha256()?;
        if computed != bundle.sha256_payload {
            return Err(HeteroNucleusError::BundleFormat(format!(
                "payload SHA-256 mismatch: expected {}, got {}",
                bundle.sha256_payload, computed
            )));
        }
    }

    if require_trained {
        let prov_lower = bundle.weights_provenance.to_ascii_lowercase();
        if !bundle.weights_trained
            || prov_lower.contains("untrained")
            || prov_lower.contains("placeholder")
        {
            return Err(HeteroNucleusError::UntrainedWeights(
                bundle.weights_provenance.clone(),
            ));
        }
    }

    Ok(bundle)
}

/// Verify raw `NMREXP-V1` bundle bytes through [`LazyModelRegistry`], parse and validate
/// nucleus/license/integrity, and enforce the fail-closed `weights_trained` gate.
pub fn load_nmrexp_bundle_lazy(
    registry: &mut LazyModelRegistry,
    model_id: &str,
    bytes: Vec<u8>,
    expected_nucleus: HeteroNucleus,
    require_trained: bool,
) -> Result<NmrExpHeadBundle, HeteroNucleusError> {
    let verified = registry.load_from_bytes(model_id, bytes)?;
    parse_and_validate_nmrexp_bundle(&verified.bytes, expected_nucleus, require_trained)
}

/// Safely load and SHA-256-verify an `NMREXP-V1` bundle from `cache_dir` through
/// [`LazyModelRegistry`], then parse and enforce nucleus/license/`weights_trained` guards.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_nmrexp_bundle_lazy_from_cache_dir(
    registry: &mut LazyModelRegistry,
    model_id: &str,
    cache_dir: &std::path::Path,
    expected_nucleus: HeteroNucleus,
    require_trained: bool,
) -> Result<NmrExpHeadBundle, HeteroNucleusError> {
    let verified = registry.load_from_cache_dir(model_id, cache_dir)?;
    parse_and_validate_nmrexp_bundle(&verified.bytes, expected_nucleus, require_trained)
}

// ============================================================================
// 3. Hungarian Optimal-Transport Unassigned-Peak Matcher
// ============================================================================

/// Predicted nucleus site supplied to the Hungarian unassigned-peak matcher.
///
/// Note: `sigma_ppm` is retained as uncalibrated literature-estimate metadata; the current
/// assignment cost uses `|δ_pred - δ_exp| / shift_tolerance_ppm` plus discrete mismatch
/// penalties rather than σ-normalized z-scores.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PeakSitePrediction {
    pub site_id: String,
    pub nucleus: String,
    pub shift_ppm: f64,
    pub sigma_ppm: f64,
    pub h_count: Option<u8>,
    pub multiplicity: Option<String>,
}

impl PeakSitePrediction {
    /// Construct a matcher site from a [`HeteroShiftPrediction`].
    pub fn from_hetero_prediction(
        site_id: impl Into<String>,
        pred: &HeteroShiftPrediction,
    ) -> Self {
        Self {
            site_id: site_id.into(),
            nucleus: pred.nucleus.as_str().to_string(),
            shift_ppm: pred.shift_ppm,
            sigma_ppm: pred.sigma_ppm,
            h_count: Some(pred.h_count),
            multiplicity: Some(pred.multiplicity.clone()),
        }
    }

    /// Construct a matcher site from a `1H`/`13C` [`NmrSignal`] predicted by `nmr_predict`,
    /// enabling weakly-supervised pseudo-labeling of unassigned peaks.
    pub fn from_nmr_signal(
        site_id: impl Into<String>,
        nucleus: NmrNucleus,
        signal: &NmrSignal,
        h_count: Option<u8>,
    ) -> Self {
        Self {
            site_id: site_id.into(),
            nucleus: nucleus.as_str().to_string(),
            shift_ppm: signal.shift_ppm,
            sigma_ppm: signal.sd_ppm,
            h_count,
            multiplicity: Some(signal.multiplicity()),
        }
    }
}

/// Experimental unassigned NMR peak with optional H-count and multiplicity constraints.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnassignedPeak {
    pub peak_id: String,
    pub nucleus: String,
    pub shift_ppm: f64,
    pub h_count: Option<u8>,
    pub multiplicity: Option<String>,
}

/// Cost and gating configuration for [`match_unassigned_peaks_hungarian`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HungarianMatchConfig {
    /// Maximum allowed `|δ_pred - δ_exp|` in ppm for a feasible match.
    pub shift_tolerance_ppm: f64,
    /// Soft penalty added when both site and peak specify `h_count` and they disagree.
    pub h_count_mismatch_penalty: f64,
    /// Soft penalty added when both site and peak specify `multiplicity` and they disagree.
    pub multiplicity_mismatch_penalty: f64,
    /// Penalty for leaving a predicted site unassigned.
    pub unmatched_site_penalty: f64,
    /// Penalty for leaving an experimental peak unassigned.
    pub unmatched_peak_penalty: f64,
    /// If `true`, disagreements in specified `h_count` are hard-forbidden.
    pub require_h_count_match: bool,
    /// If `true`, disagreements in specified `multiplicity` are hard-forbidden.
    pub require_multiplicity_match: bool,
}

impl Default for HungarianMatchConfig {
    fn default() -> Self {
        Self {
            shift_tolerance_ppm: 1.0,
            h_count_mismatch_penalty: 5.0,
            multiplicity_mismatch_penalty: 3.0,
            unmatched_site_penalty: 10.0,
            unmatched_peak_penalty: 10.0,
            require_h_count_match: false,
            require_multiplicity_match: false,
        }
    }
}

/// One matched `(site, peak)` pair produced by Kuhn–Munkres assignment.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PeakMatchAssignment {
    pub site_index: usize,
    pub peak_index: usize,
    pub site_id: String,
    pub peak_id: String,
    pub shift_residual_ppm: f64,
    pub h_count_matched: Option<bool>,
    pub multiplicity_matched: Option<bool>,
    pub cost: f64,
}

/// Complete deterministic output of [`match_unassigned_peaks_hungarian`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HungarianMatchResult {
    pub assignments: Vec<PeakMatchAssignment>,
    pub unmatched_sites: Vec<usize>,
    pub unmatched_peaks: Vec<usize>,
    pub total_cost: f64,
}

fn canonicalize_multiplicity(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "singlet" | "s" => "s".to_string(),
        "doublet" | "d" => "d".to_string(),
        "triplet" | "t" => "t".to_string(),
        "quartet" | "q" => "q".to_string(),
        "quintet" | "pentet" | "quint" | "p" => "quint".to_string(),
        "sextet" | "sext" => "sext".to_string(),
        "septet" | "heptet" | "sept" => "sept".to_string(),
        "multiplet" | "m" => "m".to_string(),
        other => other.to_string(),
    }
}

fn canonicalize_nucleus(raw: &str) -> String {
    raw.trim().to_ascii_lowercase().replace('-', "")
}

/// Exact deterministic Kuhn–Munkres optimal-transport matcher assigning predicted sites to
/// unassigned experimental peaks under `(shift_ppm, h_count, multiplicity)` constraints.
///
/// The solver canonicalizes row and column ordering before invoking
/// [`crate::csp::hungarian_min_cost_assignment`] so results are invariant to input order.
pub fn match_unassigned_peaks_hungarian(
    sites: &[PeakSitePrediction],
    peaks: &[UnassignedPeak],
    config: &HungarianMatchConfig,
) -> Result<HungarianMatchResult, HeteroNucleusError> {
    if !config.shift_tolerance_ppm.is_finite() || config.shift_tolerance_ppm <= 0.0 {
        return Err(HeteroNucleusError::InvalidParameter(
            "shift_tolerance_ppm must be finite and > 0".to_string(),
        ));
    }
    for (name, val) in [
        ("h_count_mismatch_penalty", config.h_count_mismatch_penalty),
        (
            "multiplicity_mismatch_penalty",
            config.multiplicity_mismatch_penalty,
        ),
        ("unmatched_site_penalty", config.unmatched_site_penalty),
        ("unmatched_peak_penalty", config.unmatched_peak_penalty),
    ] {
        if !val.is_finite() || val < 0.0 {
            return Err(HeteroNucleusError::InvalidParameter(format!(
                "{name} must be finite and >= 0"
            )));
        }
    }
    for (i, s) in sites.iter().enumerate() {
        if !s.shift_ppm.is_finite() || !s.sigma_ppm.is_finite() || s.sigma_ppm < 0.0 {
            return Err(HeteroNucleusError::InvalidParameter(format!(
                "site {i} ('{}') has invalid shift_ppm or sigma_ppm",
                s.site_id
            )));
        }
    }
    for (j, p) in peaks.iter().enumerate() {
        if !p.shift_ppm.is_finite() {
            return Err(HeteroNucleusError::InvalidParameter(format!(
                "peak {j} ('{}') has non-finite shift_ppm",
                p.peak_id
            )));
        }
    }

    if sites.is_empty() || peaks.is_empty() {
        let mut unmatched_sites: Vec<usize> = (0..sites.len()).collect();
        unmatched_sites.sort_by(|&a, &b| sites[a].site_id.cmp(&sites[b].site_id).then(a.cmp(&b)));
        let mut unmatched_peaks: Vec<usize> = (0..peaks.len()).collect();
        unmatched_peaks.sort_by(|&a, &b| peaks[a].peak_id.cmp(&peaks[b].peak_id).then(a.cmp(&b)));
        let total_cost = (sites.len() as f64) * config.unmatched_site_penalty
            + (peaks.len() as f64) * config.unmatched_peak_penalty;
        return Ok(HungarianMatchResult {
            assignments: Vec::new(),
            unmatched_sites,
            unmatched_peaks,
            total_cost,
        });
    }

    // Canonicalize row and column orders for strict input-permutation invariance.
    let mut site_order: Vec<usize> = (0..sites.len()).collect();
    site_order.sort_by(|&a, &b| {
        let sa = &sites[a];
        let sb = &sites[b];
        canonicalize_nucleus(&sa.nucleus)
            .cmp(&canonicalize_nucleus(&sb.nucleus))
            .then_with(|| sa.site_id.cmp(&sb.site_id))
            .then_with(|| sa.shift_ppm.to_bits().cmp(&sb.shift_ppm.to_bits()))
            .then_with(|| sa.h_count.cmp(&sb.h_count))
            .then_with(|| {
                sa.multiplicity
                    .as_deref()
                    .map(canonicalize_multiplicity)
                    .cmp(&sb.multiplicity.as_deref().map(canonicalize_multiplicity))
            })
            .then(a.cmp(&b))
    });

    let mut peak_order: Vec<usize> = (0..peaks.len()).collect();
    peak_order.sort_by(|&a, &b| {
        let pa = &peaks[a];
        let pb = &peaks[b];
        canonicalize_nucleus(&pa.nucleus)
            .cmp(&canonicalize_nucleus(&pb.nucleus))
            .then_with(|| pa.peak_id.cmp(&pb.peak_id))
            .then_with(|| pa.shift_ppm.to_bits().cmp(&pb.shift_ppm.to_bits()))
            .then_with(|| pa.h_count.cmp(&pb.h_count))
            .then_with(|| {
                pa.multiplicity
                    .as_deref()
                    .map(canonicalize_multiplicity)
                    .cmp(&pb.multiplicity.as_deref().map(canonicalize_multiplicity))
            })
            .then(a.cmp(&b))
    });

    let n_sites = site_order.len();
    let n_peaks = peak_order.len();
    let n_cols = n_peaks + n_sites;
    let dummy_cost = config.unmatched_site_penalty + config.unmatched_peak_penalty;
    let max_feasible_cost =
        1.0 + config.h_count_mismatch_penalty + config.multiplicity_mismatch_penalty;
    let infeasible_cost = dummy_cost.max(max_feasible_cost) + 1.0e6;

    // Track per-pair details alongside the matrix.
    let mut cost_matrix = vec![vec![infeasible_cost; n_cols]; n_sites];
    let mut pair_feasible = vec![vec![false; n_peaks]; n_sites];
    let mut pair_h_ok = vec![vec![None; n_peaks]; n_sites];
    let mut pair_m_ok = vec![vec![None; n_peaks]; n_sites];
    let mut pair_cost = vec![vec![0.0; n_peaks]; n_sites];
    let mut pair_residual = vec![vec![0.0; n_peaks]; n_sites];

    for (r, &si) in site_order.iter().enumerate() {
        let s = &sites[si];
        let s_nuc = canonicalize_nucleus(&s.nucleus);
        let s_mult = s.multiplicity.as_deref().map(canonicalize_multiplicity);

        // Private unmatched dummy column for row `r` guarantees unambiguous rejection.
        cost_matrix[r][n_peaks + r] = dummy_cost;

        for (c, &pi) in peak_order.iter().enumerate() {
            let p = &peaks[pi];
            if canonicalize_nucleus(&p.nucleus) != s_nuc {
                continue;
            }
            let residual = (s.shift_ppm - p.shift_ppm).abs();
            if residual > config.shift_tolerance_ppm {
                continue;
            }

            let h_ok = match (s.h_count, p.h_count) {
                (Some(sh), Some(ph)) => Some(sh == ph),
                _ => None,
            };
            if config.require_h_count_match && h_ok == Some(false) {
                continue;
            }

            let p_mult = p.multiplicity.as_deref().map(canonicalize_multiplicity);
            let m_ok = match (s_mult.as_deref(), p_mult.as_deref()) {
                (Some(sm), Some(pm)) => Some(sm == pm),
                _ => None,
            };
            if config.require_multiplicity_match && m_ok == Some(false) {
                continue;
            }

            let mut cost = residual / config.shift_tolerance_ppm;
            if h_ok == Some(false) {
                cost += config.h_count_mismatch_penalty;
            }
            if m_ok == Some(false) {
                cost += config.multiplicity_mismatch_penalty;
            }

            // Leave unmatched when pair cost is strictly worse than (or equal to) dummy penalty.
            if cost < dummy_cost {
                cost_matrix[r][c] = cost;
                pair_feasible[r][c] = true;
                pair_h_ok[r][c] = h_ok;
                pair_m_ok[r][c] = m_ok;
                pair_cost[r][c] = cost;
                pair_residual[r][c] = residual;
            }
        }
    }

    let (row_to_col, _matrix_cost) =
        hungarian_min_cost_assignment(&cost_matrix).map_err(HeteroNucleusError::SolverError)?;

    let mut matched_peak_flags = vec![false; n_peaks];
    let mut assignments = Vec::new();
    let mut unmatched_sites = Vec::new();
    let mut matched_cost_sum = 0.0;

    for (r, &col) in row_to_col.iter().enumerate() {
        let si = site_order[r];
        if col < n_peaks && pair_feasible[r][col] {
            let pi = peak_order[col];
            matched_peak_flags[col] = true;
            let cost = pair_cost[r][col];
            matched_cost_sum += cost;
            assignments.push(PeakMatchAssignment {
                site_index: si,
                peak_index: pi,
                site_id: sites[si].site_id.clone(),
                peak_id: peaks[pi].peak_id.clone(),
                shift_residual_ppm: pair_residual[r][col],
                h_count_matched: pair_h_ok[r][col],
                multiplicity_matched: pair_m_ok[r][col],
                cost,
            });
        } else {
            unmatched_sites.push(si);
        }
    }

    let mut unmatched_peaks = Vec::new();
    for (c, &matched) in matched_peak_flags.iter().enumerate() {
        if !matched {
            unmatched_peaks.push(peak_order[c]);
        }
    }

    // Deterministic output ordering.
    assignments.sort_by(|a, b| {
        a.site_id
            .cmp(&b.site_id)
            .then_with(|| a.peak_id.cmp(&b.peak_id))
    });
    unmatched_sites.sort_by(|&a, &b| sites[a].site_id.cmp(&sites[b].site_id).then(a.cmp(&b)));
    unmatched_peaks.sort_by(|&a, &b| peaks[a].peak_id.cmp(&peaks[b].peak_id).then(a.cmp(&b)));

    let total_cost = matched_cost_sum
        + (unmatched_sites.len() as f64) * config.unmatched_site_penalty
        + (unmatched_peaks.len() as f64) * config.unmatched_peak_penalty;

    Ok(HungarianMatchResult {
        assignments,
        unmatched_sites,
        unmatched_peaks,
        total_cost,
    })
}

/// Group per-nucleus counts from a slice of [`HeteroShiftPrediction`] records.
pub fn count_predictions_by_nucleus(
    predictions: &[HeteroShiftPrediction],
) -> BTreeMap<HeteroNucleus, usize> {
    let mut counts = BTreeMap::new();
    for p in predictions {
        *counts.entry(p.nucleus).or_insert(0) += 1;
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_register_hetero_rejects_corrupt_bytes() {
        assert!(register_hetero_gnn_bytes(HeteroNucleus::F19, b"corrupt-gnn").is_err());
    }

    #[cfg(not(feature = "embedded-models"))]
    #[test]
    fn lazy_hetero_build_falls_back_and_registers_cleanly() {
        assert_eq!(embedded_hetero_gnn_total_bytes(), 0);
        let mol = AnalytMol::from_smiles("FC(F)(F)c1ccccc1").expect("parse benzotrifluoride");
        if !is_hetero_gnn_loaded(HeteroNucleus::F19) {
            assert!(embedded_hetero_gnn_bundle(HeteroNucleus::F19).is_err());
            let rule_preds =
                predict_heteronucleus_shifts_in_solvent(&mol, HeteroNucleus::F19, Some("CDCl3"))
                    .expect("rule fallback");
            assert!(!rule_preds.is_empty());
            assert!(rule_preds
                .iter()
                .all(|p| p.source == NMREXP_RULE_SOURCE_TAG));
        }
        let f19_bytes = include_bytes!("../../data/nmr_gnn_19f_v1.bin");
        register_hetero_gnn_bytes(HeteroNucleus::F19, f19_bytes).expect("register valid 19F GNN");
        assert!(is_hetero_gnn_loaded(HeteroNucleus::F19));
        let gnn_preds =
            predict_heteronucleus_shifts_in_solvent(&mol, HeteroNucleus::F19, Some("CDCl3"))
                .expect("GNN prediction after register");
        assert!(!gnn_preds.is_empty());
        assert!(gnn_preds.iter().all(|p| p.source == NMREXP_GNN_SOURCE_TAG));
    }
}
