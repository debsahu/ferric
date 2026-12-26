//! Clean-room typed node-and-port NMR workflow `DAG` compiler, static validator,
//! content-addressed execution manifest (`ferric-dag-v1`), and deterministic dry-run
//! caching executor (`T22.11`).
//!
//! Provenance: Original clean-room typed dataflow graph compiler and content-addressed
//! workflow manifest design for `FERRIC`. Uses Kahn's topological sort algorithm
//! (Kahn, A. B., *Commun. ACM* 1962, 5(11), 558–562) with deterministic lexicographical
//! tie-breaking and FIPS 180-4 SHA-256 content addressing via [`crate::torsion_db::sha256_hex`].

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::evaluate::to_reference;
use crate::evo_graph::{assign_evo_graph_from_peaks, EvoGraphConfig};
use crate::metabolomics::{
    export_bucket_table_csv, export_study_summary_json, generate_demo_biofluid_cohort,
    preprocess_cohort_1d, run_metabolomics_pipeline, CohortSample1D, MetabolomicsPipelineConfig,
    MetabolomicsStudyResult,
};
use crate::nef::{read_nef_str, write_nef_str, NefDocument};
use crate::nmrstar::{read_star_str, Reference};
use crate::peaks::{read_peaks_str, Peak};
use crate::picker::{pick_hsqc_2d, PickerConfig};
use crate::priors::Priors;
use crate::process::process_fid_dir_2d;
use crate::report::{generate_quality_report_html, predict_csi_dihedrals, ReportInput};
use crate::simulate::{render_hsqc_2d, simulate, SimConfig, SpectrumRenderConfig};
use crate::solver::{assign, AnnealConfig, ScoreConfig};
use crate::spectrum::{read_bruker_pdata_2d, read_nmrpipe_2d, read_ucsf_2d, AxisPpm, Spectrum2D};
use crate::spinsystems::{root_hsqc_priority, Tolerances};
use crate::torsion_db::sha256_hex;

const EMBEDDED_DAG_DEMO_UBIQUITIN_STAR: &str =
    include_str!("../../../data/fixtures/synthetic_ubiquitin.str");

/// Mandatory provenance tag stamped onto NEF metadata, HTML quality reports, JSON summaries,
/// and execution traces whenever a DAG run uses synthetic/simulated peaks (`allow_simulation_demo`).
pub const SIMULATION_DEMO_PROVENANCE_TAG: &str =
    "[SIMULATION_DEMO: synthetic peaks — NOT measured experimental data]";

/// Canonical manifest schema identifier.
pub const DAG_MANIFEST_SCHEMA: &str = "ferric-dag-v1";

/// Maximum permitted nodes in a single workflow `DAG` (hostile input cap).
pub const MAX_DAG_NODES: usize = 128;

/// Maximum permitted edges in a single workflow `DAG` (hostile input cap).
pub const MAX_DAG_EDGES: usize = 512;

/// Maximum permitted serialized JSON payload size in bytes (`1 MiB`).
pub const MAX_DAG_JSON_BYTES: usize = 1024 * 1024;

/// Maximum permitted length of a node identifier.
pub const MAX_NODE_ID_LEN: usize = 64;

/// Maximum permitted parameter entries per node.
pub const MAX_PARAM_KEYS: usize = 64;

/// Maximum permitted length of a string parameter or label.
pub const MAX_STRING_PARAM_LEN: usize = 4096;

/// Maximum JSON nesting depth allowed in node parameter values.
const MAX_PARAM_JSON_DEPTH: usize = 8;

/// Strongly typed NMR data port categories enforced statically on every `DAG` edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PortType {
    RawFid,
    ProcessedSpectrum1D,
    ProcessedSpectrum2D,
    ProcessedSpectrum3D,
    PeakList,
    SpinSystems,
    BackboneAssignments,
    RestraintSet,
    StructureModel,
    RelaxationRates,
    ExchangeProfiles,
    ChemometricsMatrix,
    ReportBundle,
}

impl PortType {
    /// All supported strongly typed NMR ports in canonical order.
    pub const ALL: [PortType; 13] = [
        PortType::RawFid,
        PortType::ProcessedSpectrum1D,
        PortType::ProcessedSpectrum2D,
        PortType::ProcessedSpectrum3D,
        PortType::PeakList,
        PortType::SpinSystems,
        PortType::BackboneAssignments,
        PortType::RestraintSet,
        PortType::StructureModel,
        PortType::RelaxationRates,
        PortType::ExchangeProfiles,
        PortType::ChemometricsMatrix,
        PortType::ReportBundle,
    ];

    /// Human-readable display name.
    pub const fn display_name(self) -> &'static str {
        match self {
            PortType::RawFid => "Raw FID",
            PortType::ProcessedSpectrum1D => "1D Spectrum",
            PortType::ProcessedSpectrum2D => "2D Spectrum",
            PortType::ProcessedSpectrum3D => "3D Spectrum",
            PortType::PeakList => "Peak List",
            PortType::SpinSystems => "Spin Systems",
            PortType::BackboneAssignments => "Backbone Shifts",
            PortType::RestraintSet => "Restraint Set",
            PortType::StructureModel => "Structure Model",
            PortType::RelaxationRates => "Relaxation Rates",
            PortType::ExchangeProfiles => "Exchange Profiles",
            PortType::ChemometricsMatrix => "Chemometrics Matrix",
            PortType::ReportBundle => "Report Bundle",
        }
    }

    /// Compact ASCII tag for port badges.
    pub const fn short_tag(self) -> &'static str {
        match self {
            PortType::RawFid => "FID",
            PortType::ProcessedSpectrum1D => "1D",
            PortType::ProcessedSpectrum2D => "2D",
            PortType::ProcessedSpectrum3D => "3D",
            PortType::PeakList => "PK",
            PortType::SpinSystems => "SS",
            PortType::BackboneAssignments => "BB",
            PortType::RestraintSet => "RST",
            PortType::StructureModel => "MOD",
            PortType::RelaxationRates => "RLX",
            PortType::ExchangeProfiles => "EX",
            PortType::ChemometricsMatrix => "CHM",
            PortType::ReportBundle => "RPT",
        }
    }

    /// Canonical snake_case identifier used in content-addressed hashing.
    pub const fn canonical_id(self) -> &'static str {
        match self {
            PortType::RawFid => "raw_fid",
            PortType::ProcessedSpectrum1D => "processed_spectrum_1d",
            PortType::ProcessedSpectrum2D => "processed_spectrum_2d",
            PortType::ProcessedSpectrum3D => "processed_spectrum_3d",
            PortType::PeakList => "peak_list",
            PortType::SpinSystems => "spin_systems",
            PortType::BackboneAssignments => "backbone_assignments",
            PortType::RestraintSet => "restraint_set",
            PortType::StructureModel => "structure_model",
            PortType::RelaxationRates => "relaxation_rates",
            PortType::ExchangeProfiles => "exchange_profiles",
            PortType::ChemometricsMatrix => "chemometrics_matrix",
            PortType::ReportBundle => "report_bundle",
        }
    }
}

impl fmt::Display for PortType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.display_name())
    }
}

/// Direction of a port on a workflow stage node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PortDirection {
    Input,
    Output,
}

impl fmt::Display for PortDirection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PortDirection::Input => f.write_str("input"),
            PortDirection::Output => f.write_str("output"),
        }
    }
}

/// Static port specification belonging to a [`NodeKind`] template.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PortSpec {
    pub name: &'static str,
    pub port_type: PortType,
    pub required: bool,
}

/// Built-in NMR processing, assignment, dynamics, structure, and reporting stage templates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeKind {
    IngestBrukerVarian,
    ProcessFidNus,
    PeakPick,
    DeconvolveNd,
    BackboneAssign,
    SidechainAssign,
    DynamicsRelax,
    ExchangeCestCpmg,
    Titration2d,
    StructureFoldDock,
    MetabolomicsChemometrics,
    ExportNefReport,
}

impl NodeKind {
    /// All built-in NMR stage templates in canonical order.
    pub const ALL: [NodeKind; 12] = [
        NodeKind::IngestBrukerVarian,
        NodeKind::ProcessFidNus,
        NodeKind::PeakPick,
        NodeKind::DeconvolveNd,
        NodeKind::BackboneAssign,
        NodeKind::SidechainAssign,
        NodeKind::DynamicsRelax,
        NodeKind::ExchangeCestCpmg,
        NodeKind::Titration2d,
        NodeKind::StructureFoldDock,
        NodeKind::MetabolomicsChemometrics,
        NodeKind::ExportNefReport,
    ];

    /// Canonical snake_case identifier used in content-addressed hashing.
    pub const fn canonical_id(self) -> &'static str {
        match self {
            NodeKind::IngestBrukerVarian => "ingest_bruker_varian",
            NodeKind::ProcessFidNus => "process_fid_nus",
            NodeKind::PeakPick => "peak_pick",
            NodeKind::DeconvolveNd => "deconvolve_nd",
            NodeKind::BackboneAssign => "backbone_assign",
            NodeKind::SidechainAssign => "sidechain_assign",
            NodeKind::DynamicsRelax => "dynamics_relax",
            NodeKind::ExchangeCestCpmg => "exchange_cest_cpmg",
            NodeKind::Titration2d => "titration_2d",
            NodeKind::StructureFoldDock => "structure_fold_dock",
            NodeKind::MetabolomicsChemometrics => "metabolomics_chemometrics",
            NodeKind::ExportNefReport => "export_nef_report",
        }
    }

    /// Concise human-readable stage title.
    pub const fn display_name(self) -> &'static str {
        match self {
            NodeKind::IngestBrukerVarian => "Ingest Bruker/Varian",
            NodeKind::ProcessFidNus => "Process FID / NUS",
            NodeKind::PeakPick => "Peak Pick",
            NodeKind::DeconvolveNd => "Deconvolve nD",
            NodeKind::BackboneAssign => "Backbone Assign",
            NodeKind::SidechainAssign => "Sidechain Assign",
            NodeKind::DynamicsRelax => "Dynamics Relax",
            NodeKind::ExchangeCestCpmg => "Exchange CEST/CPMG",
            NodeKind::Titration2d => "Titration 2D",
            NodeKind::StructureFoldDock => "Structure Fold/Dock",
            NodeKind::MetabolomicsChemometrics => "Metabolomics PCA/PLS",
            NodeKind::ExportNefReport => "Export NEF Report",
        }
    }

    /// Short prefix for auto-generated node identifiers.
    pub const fn id_prefix(self) -> &'static str {
        match self {
            NodeKind::IngestBrukerVarian => "ingest",
            NodeKind::ProcessFidNus => "process",
            NodeKind::PeakPick => "pick",
            NodeKind::DeconvolveNd => "deconv",
            NodeKind::BackboneAssign => "backbone",
            NodeKind::SidechainAssign => "sidechain",
            NodeKind::DynamicsRelax => "relax",
            NodeKind::ExchangeCestCpmg => "exchange",
            NodeKind::Titration2d => "titration",
            NodeKind::StructureFoldDock => "structure",
            NodeKind::MetabolomicsChemometrics => "chemometrics",
            NodeKind::ExportNefReport => "export",
        }
    }

    /// Typed input ports exposed by this stage template.
    pub const fn input_ports(self) -> &'static [PortSpec] {
        match self {
            NodeKind::IngestBrukerVarian => &[],
            NodeKind::ProcessFidNus => &[PortSpec {
                name: "raw_fid",
                port_type: PortType::RawFid,
                required: true,
            }],
            NodeKind::PeakPick => &[
                PortSpec {
                    name: "spectrum_1d",
                    port_type: PortType::ProcessedSpectrum1D,
                    required: false,
                },
                PortSpec {
                    name: "spectrum_2d",
                    port_type: PortType::ProcessedSpectrum2D,
                    required: false,
                },
                PortSpec {
                    name: "spectrum_3d",
                    port_type: PortType::ProcessedSpectrum3D,
                    required: false,
                },
            ],
            NodeKind::DeconvolveNd => &[
                PortSpec {
                    name: "seed_peaks",
                    port_type: PortType::PeakList,
                    required: true,
                },
                PortSpec {
                    name: "spectrum_2d",
                    port_type: PortType::ProcessedSpectrum2D,
                    required: false,
                },
                PortSpec {
                    name: "spectrum_3d",
                    port_type: PortType::ProcessedSpectrum3D,
                    required: false,
                },
            ],
            NodeKind::BackboneAssign => &[
                PortSpec {
                    name: "peaks",
                    port_type: PortType::PeakList,
                    required: true,
                },
                PortSpec {
                    name: "spin_systems",
                    port_type: PortType::SpinSystems,
                    required: false,
                },
            ],
            NodeKind::SidechainAssign => &[
                PortSpec {
                    name: "assignments",
                    port_type: PortType::BackboneAssignments,
                    required: true,
                },
                PortSpec {
                    name: "peaks",
                    port_type: PortType::PeakList,
                    required: false,
                },
            ],
            NodeKind::DynamicsRelax => &[
                PortSpec {
                    name: "peaks",
                    port_type: PortType::PeakList,
                    required: true,
                },
                PortSpec {
                    name: "assignments",
                    port_type: PortType::BackboneAssignments,
                    required: false,
                },
            ],
            NodeKind::ExchangeCestCpmg => &[
                PortSpec {
                    name: "peaks",
                    port_type: PortType::PeakList,
                    required: true,
                },
                PortSpec {
                    name: "assignments",
                    port_type: PortType::BackboneAssignments,
                    required: false,
                },
            ],
            NodeKind::Titration2d => &[
                PortSpec {
                    name: "spectrum_2d",
                    port_type: PortType::ProcessedSpectrum2D,
                    required: true,
                },
                PortSpec {
                    name: "assignments",
                    port_type: PortType::BackboneAssignments,
                    required: false,
                },
            ],
            NodeKind::StructureFoldDock => &[
                PortSpec {
                    name: "restraints",
                    port_type: PortType::RestraintSet,
                    required: true,
                },
                PortSpec {
                    name: "assignments",
                    port_type: PortType::BackboneAssignments,
                    required: false,
                },
            ],
            NodeKind::MetabolomicsChemometrics => &[PortSpec {
                name: "spectrum_1d",
                port_type: PortType::ProcessedSpectrum1D,
                required: true,
            }],
            NodeKind::ExportNefReport => &[
                PortSpec {
                    name: "assignments",
                    port_type: PortType::BackboneAssignments,
                    required: false,
                },
                PortSpec {
                    name: "structure",
                    port_type: PortType::StructureModel,
                    required: false,
                },
                PortSpec {
                    name: "rates",
                    port_type: PortType::RelaxationRates,
                    required: false,
                },
                PortSpec {
                    name: "profiles",
                    port_type: PortType::ExchangeProfiles,
                    required: false,
                },
                PortSpec {
                    name: "matrix",
                    port_type: PortType::ChemometricsMatrix,
                    required: false,
                },
                PortSpec {
                    name: "peaks",
                    port_type: PortType::PeakList,
                    required: false,
                },
                PortSpec {
                    name: "restraints",
                    port_type: PortType::RestraintSet,
                    required: false,
                },
            ],
        }
    }

    /// Typed output ports exposed by this stage template.
    pub const fn output_ports(self) -> &'static [PortSpec] {
        match self {
            NodeKind::IngestBrukerVarian => &[
                PortSpec {
                    name: "raw_fid",
                    port_type: PortType::RawFid,
                    required: false,
                },
                PortSpec {
                    name: "spectrum_1d",
                    port_type: PortType::ProcessedSpectrum1D,
                    required: false,
                },
                PortSpec {
                    name: "spectrum_2d",
                    port_type: PortType::ProcessedSpectrum2D,
                    required: false,
                },
                PortSpec {
                    name: "spectrum_3d",
                    port_type: PortType::ProcessedSpectrum3D,
                    required: false,
                },
            ],
            NodeKind::ProcessFidNus => &[
                PortSpec {
                    name: "spectrum_1d",
                    port_type: PortType::ProcessedSpectrum1D,
                    required: false,
                },
                PortSpec {
                    name: "spectrum_2d",
                    port_type: PortType::ProcessedSpectrum2D,
                    required: false,
                },
                PortSpec {
                    name: "spectrum_3d",
                    port_type: PortType::ProcessedSpectrum3D,
                    required: false,
                },
            ],
            NodeKind::PeakPick => &[PortSpec {
                name: "peaks",
                port_type: PortType::PeakList,
                required: false,
            }],
            NodeKind::DeconvolveNd => &[
                PortSpec {
                    name: "peaks",
                    port_type: PortType::PeakList,
                    required: false,
                },
                PortSpec {
                    name: "spin_systems",
                    port_type: PortType::SpinSystems,
                    required: false,
                },
            ],
            NodeKind::BackboneAssign => &[
                PortSpec {
                    name: "spin_systems",
                    port_type: PortType::SpinSystems,
                    required: false,
                },
                PortSpec {
                    name: "assignments",
                    port_type: PortType::BackboneAssignments,
                    required: false,
                },
            ],
            NodeKind::SidechainAssign => &[
                PortSpec {
                    name: "assignments",
                    port_type: PortType::BackboneAssignments,
                    required: false,
                },
                PortSpec {
                    name: "restraints",
                    port_type: PortType::RestraintSet,
                    required: false,
                },
            ],
            NodeKind::DynamicsRelax => &[PortSpec {
                name: "rates",
                port_type: PortType::RelaxationRates,
                required: false,
            }],
            NodeKind::ExchangeCestCpmg => &[PortSpec {
                name: "profiles",
                port_type: PortType::ExchangeProfiles,
                required: false,
            }],
            NodeKind::Titration2d => &[
                PortSpec {
                    name: "peaks",
                    port_type: PortType::PeakList,
                    required: false,
                },
                PortSpec {
                    name: "restraints",
                    port_type: PortType::RestraintSet,
                    required: false,
                },
            ],
            NodeKind::StructureFoldDock => &[PortSpec {
                name: "structure",
                port_type: PortType::StructureModel,
                required: false,
            }],
            NodeKind::MetabolomicsChemometrics => &[
                PortSpec {
                    name: "matrix",
                    port_type: PortType::ChemometricsMatrix,
                    required: false,
                },
                PortSpec {
                    name: "peaks",
                    port_type: PortType::PeakList,
                    required: false,
                },
            ],
            NodeKind::ExportNefReport => &[PortSpec {
                name: "report",
                port_type: PortType::ReportBundle,
                required: false,
            }],
        }
    }

    /// Whether this stage has a wired real `nmr-core` execution backend in
    /// [`execute_dag_manifest_real`]. Stages returning `false` fail closed with
    /// [`DagError::StageNotExecutable`] during real execution (while still supporting
    /// graph validation, compilation, and `--dry-run`).
    pub const fn is_real_executable(self) -> bool {
        matches!(
            self,
            NodeKind::IngestBrukerVarian
                | NodeKind::ProcessFidNus
                | NodeKind::PeakPick
                | NodeKind::BackboneAssign
                | NodeKind::MetabolomicsChemometrics
                | NodeKind::ExportNefReport
        )
    }

    /// Whether a stage with only optional polymorphic inputs requires at least one connected input.
    pub const fn requires_any_input(self) -> bool {
        matches!(self, NodeKind::PeakPick | NodeKind::ExportNefReport)
    }

    /// Look up an input port specification by name.
    pub fn find_input_port(self, name: &str) -> Option<PortSpec> {
        self.input_ports().iter().copied().find(|p| p.name == name)
    }

    /// Look up an output port specification by name.
    pub fn find_output_port(self, name: &str) -> Option<PortSpec> {
        self.output_ports().iter().copied().find(|p| p.name == name)
    }

    /// Default validated parameter map for this stage template.
    pub fn default_params(self) -> BTreeMap<String, serde_json::Value> {
        let mut p = BTreeMap::new();
        match self {
            NodeKind::IngestBrukerVarian => {
                p.insert("vendor".to_string(), serde_json::json!("bruker"));
                p.insert(
                    "dataset_path".to_string(),
                    serde_json::json!("datasets/nmr_bundle"),
                );
            }
            NodeKind::ProcessFidNus => {
                p.insert("apodization".to_string(), serde_json::json!("cosine_bell"));
                p.insert("nus_method".to_string(), serde_json::json!("ist"));
                p.insert("zero_fill_factor".to_string(), serde_json::json!(2));
            }
            NodeKind::PeakPick => {
                p.insert("snr_threshold".to_string(), serde_json::json!(5.0));
                p.insert("mode".to_string(), serde_json::json!("two_pass"));
            }
            NodeKind::DeconvolveNd => {
                p.insert("lineshape".to_string(), serde_json::json!("voigt"));
                p.insert("max_iterations".to_string(), serde_json::json!(64));
            }
            NodeKind::BackboneAssign => {
                p.insert("solver".to_string(), serde_json::json!("evo_graph"));
                p.insert("seeds".to_string(), serde_json::json!(5));
            }
            NodeKind::SidechainAssign => {
                p.insert("include_aromatic".to_string(), serde_json::json!(true));
                p.insert("ppm_tolerance".to_string(), serde_json::json!(0.04));
            }
            NodeKind::DynamicsRelax => {
                p.insert("model".to_string(), serde_json::json!("lipari_szabo"));
                p.insert("field_mhz".to_string(), serde_json::json!(800.0));
            }
            NodeKind::ExchangeCestCpmg => {
                p.insert("exchange_model".to_string(), serde_json::json!("two_state"));
                p.insert("b1_hz".to_string(), serde_json::json!(25.0));
            }
            NodeKind::Titration2d => {
                p.insert("csp_weight_n".to_string(), serde_json::json!(0.154));
                p.insert("binding_model".to_string(), serde_json::json!("one_site"));
            }
            NodeKind::StructureFoldDock => {
                p.insert("ensemble_size".to_string(), serde_json::json!(20));
                p.insert("torsion_priors".to_string(), serde_json::json!(true));
            }
            NodeKind::MetabolomicsChemometrics => {
                p.insert("normalization".to_string(), serde_json::json!("pqn"));
                p.insert("n_components".to_string(), serde_json::json!(4));
            }
            NodeKind::ExportNefReport => {
                p.insert("format".to_string(), serde_json::json!("nef_v1_1_html"));
                p.insert(
                    "output_path".to_string(),
                    serde_json::json!("reports/ferric_bundle.nef"),
                );
            }
        }
        p
    }
}

/// A single stage node in a [`WorkflowDag`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DagNode {
    pub id: String,
    pub kind: NodeKind,
    pub label: String,
    #[serde(default)]
    pub params: BTreeMap<String, serde_json::Value>,
    /// Visual canvas coordinates `[x, y]`; excluded from content-addressed hashing.
    #[serde(default)]
    pub position: [f32; 2],
}

impl DagNode {
    /// Construct a node with default parameters for `kind`.
    pub fn new(id: impl Into<String>, kind: NodeKind, label: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            kind,
            label: label.into(),
            params: kind.default_params(),
            position: [40.0, 40.0],
        }
    }

    /// Builder helper to set visual canvas coordinates.
    pub fn with_position(mut self, x: f32, y: f32) -> Self {
        self.position = [x, y];
        self
    }

    /// Builder helper to insert or override a parameter.
    pub fn with_param(mut self, key: impl Into<String>, value: serde_json::Value) -> Self {
        self.params.insert(key.into(), value);
        self
    }
}

/// A directed typed edge connecting an output port on `from_node` to an input port on `to_node`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DagEdge {
    pub from_node: String,
    pub from_port: String,
    pub to_node: String,
    pub to_port: String,
}

impl DagEdge {
    /// Construct a new directed edge.
    pub fn new(
        from_node: impl Into<String>,
        from_port: impl Into<String>,
        to_node: impl Into<String>,
        to_port: impl Into<String>,
    ) -> Self {
        Self {
            from_node: from_node.into(),
            from_port: from_port.into(),
            to_node: to_node.into(),
            to_port: to_port.into(),
        }
    }
}

/// Declarative typed NMR workflow graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkflowDag {
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub nodes: Vec<DagNode>,
    pub edges: Vec<DagEdge>,
}

/// Fail-closed validation, serialization, and execution error variants.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DagError {
    EmptyDag,
    TooManyNodes {
        count: usize,
        max: usize,
    },
    TooManyEdges {
        count: usize,
        max: usize,
    },
    JsonTooLarge {
        bytes: usize,
        max: usize,
    },
    JsonParseError {
        message: String,
    },
    InvalidNodeId {
        node_id: String,
        reason: String,
    },
    DuplicateNodeId {
        node_id: String,
    },
    InvalidParam {
        node_id: String,
        key: String,
        reason: String,
    },
    MissingNode {
        edge: Box<DagEdge>,
        missing_node_id: String,
    },
    UnknownPort {
        edge: Box<DagEdge>,
        node_id: String,
        port: String,
        direction: PortDirection,
    },
    PortTypeMismatch {
        edge: Box<DagEdge>,
        from_type: PortType,
        to_type: PortType,
    },
    DuplicateEdge {
        edge: Box<DagEdge>,
    },
    InputPortAlreadyConnected {
        node_id: String,
        port: String,
    },
    MissingRequiredInput {
        node_id: String,
        port: String,
    },
    CycleDetected {
        cycle_nodes: Vec<String>,
    },
    ManifestIntegrityMismatch {
        reason: String,
    },
    StageNotExecutable {
        stage: NodeKind,
        reason: String,
    },
    ExecutionFailed {
        node_id: String,
        reason: String,
    },
}

impl fmt::Display for DagError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DagError::EmptyDag => write!(f, "Workflow DAG must contain at least one node"),
            DagError::TooManyNodes { count, max } => {
                write!(f, "Node count {count} exceeds maximum {max}")
            }
            DagError::TooManyEdges { count, max } => {
                write!(f, "Edge count {count} exceeds maximum {max}")
            }
            DagError::JsonTooLarge { bytes, max } => {
                write!(f, "JSON payload {bytes} bytes exceeds maximum {max} bytes")
            }
            DagError::JsonParseError { message } => {
                write!(f, "Invalid DAG JSON: {message}")
            }
            DagError::InvalidNodeId { node_id, reason } => {
                write!(f, "Invalid node ID '{node_id}': {reason}")
            }
            DagError::DuplicateNodeId { node_id } => {
                write!(f, "Duplicate node ID '{node_id}'")
            }
            DagError::InvalidParam {
                node_id,
                key,
                reason,
            } => {
                write!(f, "Invalid parameter '{key}' on node '{node_id}': {reason}")
            }
            DagError::MissingNode {
                edge,
                missing_node_id,
            } => {
                write!(
                    f,
                    "Edge {}:{} -> {}:{} references missing node '{}'",
                    edge.from_node, edge.from_port, edge.to_node, edge.to_port, missing_node_id
                )
            }
            DagError::UnknownPort {
                node_id,
                port,
                direction,
                ..
            } => {
                write!(f, "Unknown {direction} port '{port}' on node '{node_id}'")
            }
            DagError::PortTypeMismatch {
                edge,
                from_type,
                to_type,
            } => {
                write!(
                    f,
                    "Port type mismatch on {}:{} ({}) -> {}:{} ({})",
                    edge.from_node, edge.from_port, from_type, edge.to_node, edge.to_port, to_type
                )
            }
            DagError::DuplicateEdge { edge } => {
                write!(
                    f,
                    "Duplicate edge {}:{} -> {}:{}",
                    edge.from_node, edge.from_port, edge.to_node, edge.to_port
                )
            }
            DagError::InputPortAlreadyConnected { node_id, port } => {
                write!(f, "Input port '{node_id}:{port}' is already connected")
            }
            DagError::MissingRequiredInput { node_id, port } => {
                write!(f, "Node '{node_id}' missing required input '{port}'")
            }
            DagError::CycleDetected { cycle_nodes } => {
                write!(f, "Cycle detected involving: {}", cycle_nodes.join(", "))
            }
            DagError::ManifestIntegrityMismatch { reason } => {
                write!(f, "Manifest integrity mismatch: {reason}")
            }
            DagError::StageNotExecutable { stage, reason } => {
                write!(
                    f,
                    "Stage '{}' is not executable: {reason}",
                    stage.canonical_id()
                )
            }
            DagError::ExecutionFailed { node_id, reason } => {
                write!(f, "Execution failed at node '{node_id}': {reason}")
            }
        }
    }
}

impl std::error::Error for DagError {}

/// Result of static graph validation carrying canonical topological order and resolved edge types.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedDag {
    pub topological_order: Vec<String>,
    pub edge_types: BTreeMap<DagEdge, PortType>,
}

/// Resolved upstream input binding recorded in a [`CompiledDagNode`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledInputBinding {
    pub to_port: String,
    pub from_node: String,
    pub from_port: String,
    pub port_type: PortType,
    pub upstream_sha256: String,
}

/// Single content-addressed stage entry in a compiled [`DagManifest`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompiledDagNode {
    pub id: String,
    pub kind: NodeKind,
    pub label: String,
    pub params: BTreeMap<String, serde_json::Value>,
    pub inputs: Vec<CompiledInputBinding>,
    pub node_sha256: String,
}

/// Deterministic content-addressed execution manifest (`schema: "ferric-dag-v1"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DagManifest {
    pub schema: String,
    pub workflow_name: String,
    pub manifest_sha256: String,
    pub topological_order: Vec<String>,
    pub nodes: Vec<CompiledDagNode>,
    pub edges: Vec<DagEdge>,
}

/// Cached stage output metadata and optional serialized stage artifact payload,
/// keyed by a composite SHA-256 over `(node_sha256, input_fingerprint, dry_run, upstream_digests)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CachedArtifact {
    /// Composite content-addressed lookup key from [`compute_stage_cache_key`].
    #[serde(default)]
    pub cache_key: String,
    pub node_sha256: String,
    pub kind: NodeKind,
    /// Cryptographic fingerprint of the run inputs and execution options.
    #[serde(default)]
    pub input_fingerprint: String,
    /// Distinguishes dry-run entries (`true`) from real stage executions (`false`).
    #[serde(default)]
    pub dry_run: bool,
    pub output_digest: String,
    pub summary: String,
    /// Serialized real stage artifact payload (shifts, peaks, 2D spectrum, NEF, HTML, metrics)
    /// restored on cache hit during real DAG execution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub payload_json: Option<String>,
    /// Stage warnings recorded during execution and replayed on cache hits (`R3 M1`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

/// Compute a deterministic SHA-256 cache key combining `(node_sha256, input_data_fingerprint,
/// dry_run, upstream_artifact_digests)`.
pub fn compute_stage_cache_key(
    node_sha256: &str,
    input_data_fingerprint: &str,
    dry_run: bool,
    upstream_artifact_digests: &[(&str, &str)],
) -> String {
    let mut sorted_upstream: Vec<(&str, &str)> = upstream_artifact_digests.to_vec();
    sorted_upstream.sort_unstable();
    let mut material = String::new();
    material.push_str("ferric-dag-cache-key-v2\nnode_sha256=");
    material.push_str(node_sha256);
    material.push_str("\ninput_fingerprint=");
    material.push_str(input_data_fingerprint);
    material.push_str("\ndry_run=");
    material.push_str(if dry_run { "1" } else { "0" });
    material.push_str("\nupstream=[");
    for (idx, (port, digest)) in sorted_upstream.iter().enumerate() {
        if idx > 0 {
            material.push(',');
        }
        material.push_str(port);
        material.push('=');
        material.push_str(digest);
    }
    material.push_str("]\n");
    sha256_hex(material.as_bytes())
}

/// Maximum number of files hashed individually during recursive `data_root` directory fingerprinting.
/// When a dataset directory contains more than this many files, fingerprinting marks the run
/// **uncacheable** so `execute_dag_manifest_real` bypasses cache reads and writes instead of
/// hashing only a partial prefix (`T22.11` `P2-7`, Round 2 `S1`).
pub const MAX_FINGERPRINT_FILES: usize = 1024;

/// Maximum directory recursion depth during `data_root` fingerprinting.
/// Directories nested deeper than this limit mark the run **uncacheable** so no nested file is
/// silently skipped (`T22.11` `P2-7`, Round 2 `S1`).
pub const MAX_FINGERPRINT_DEPTH: usize = 4;

fn entry_approx_bytes(key: &str, art: &CachedArtifact) -> usize {
    key.len()
        .saturating_add(art.cache_key.len())
        .saturating_add(art.node_sha256.len())
        .saturating_add(art.input_fingerprint.len())
        .saturating_add(art.output_digest.len())
        .saturating_add(art.summary.len())
        .saturating_add(art.payload_json.as_deref().map_or(0, str::len))
        .saturating_add(64)
}

/// Content-addressed artifact cache shared across incremental executions.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DagArtifactCache {
    pub entries: BTreeMap<String, CachedArtifact>,
    /// Monotonic insertion sequence per key for oldest-first eviction (`S2`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    entry_order: BTreeMap<String, u64>,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    next_seq: u64,
}

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

impl DagArtifactCache {
    /// Create an empty artifact cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of cached stage artifacts currently stored.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the cache contains zero artifacts.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Approximate in-memory serialized byte footprint of all cached entries (keys, metadata, and
    /// serialized stage payloads).
    pub fn approx_bytes(&self) -> usize {
        self.entries.iter().fold(0usize, |acc, (k, art)| {
            acc.saturating_add(entry_approx_bytes(k, art))
        })
    }

    /// Remove all cached entries, returning the number of evicted entries.
    pub fn clear(&mut self) -> usize {
        let count = self.entries.len();
        self.entries.clear();
        self.entry_order.clear();
        self.next_seq = 0;
        count
    }

    /// Deterministically evict entries **oldest-first** until `self.len() <= max_entries` and
    /// `self.approx_bytes() <= max_bytes`:
    /// 1. First drops any single entry whose individual size exceeds `max_bytes` so one oversized
    ///    entry cannot wipe out smaller valid entries (`S2`).
    /// 2. Tracks a running byte total in `O(n log n)` total time rather than re-summing per
    ///    eviction (`M1`).
    /// 3. Spares keys in `preserve_keys` first and falls back to evicting preserved entries only
    ///    if limits are still exceeded.
    pub fn prune_to_limits(
        &mut self,
        max_entries: usize,
        max_bytes: usize,
        preserve_keys: &BTreeSet<String>,
    ) -> usize {
        let mut evicted = 0usize;
        let mut running_bytes = 0usize;
        let mut oversized: Vec<String> = Vec::new();

        for (k, art) in &self.entries {
            let sz = entry_approx_bytes(k, art);
            if sz > max_bytes {
                oversized.push(k.clone());
            } else {
                running_bytes = running_bytes.saturating_add(sz);
            }
        }
        for k in oversized {
            self.entries.remove(&k);
            self.entry_order.remove(&k);
            evicted += 1;
        }

        if self.entries.len() > max_entries || running_bytes > max_bytes {
            let mut candidates: Vec<(bool, u64, String, usize)> = self
                .entries
                .iter()
                .map(|(k, art)| {
                    let is_preserved = preserve_keys.contains(k);
                    let seq = self.entry_order.get(k).copied().unwrap_or(0);
                    let sz = entry_approx_bytes(k, art);
                    (is_preserved, seq, k.clone(), sz)
                })
                .collect();
            candidates.sort_by(|a, b| {
                a.0.cmp(&b.0)
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
            });

            for (_, _, k, sz) in candidates {
                if self.entries.len() <= max_entries && running_bytes <= max_bytes {
                    break;
                }
                self.entries.remove(&k);
                self.entry_order.remove(&k);
                running_bytes = running_bytes.saturating_sub(sz);
                evicted += 1;
            }
        }

        evicted
    }

    /// Deterministically evict entries oldest-first until `self.approx_bytes() <= max_bytes`.
    pub fn prune_to_max_bytes(&mut self, max_bytes: usize) -> usize {
        self.prune_to_limits(usize::MAX, max_bytes, &BTreeSet::new())
    }

    /// Look up a cached artifact by its composite cache key (or legacy `node_sha256`).
    pub fn get(&self, key: &str) -> Option<&CachedArtifact> {
        self.entries.get(key)
    }

    /// Insert or update an artifact keyed by `artifact.cache_key` (falling back to `node_sha256`
    /// if `cache_key` is empty), updating its monotonic insertion sequence for oldest-first
    /// eviction.
    pub fn insert(&mut self, artifact: CachedArtifact) {
        let key = if artifact.cache_key.is_empty() {
            artifact.node_sha256.clone()
        } else {
            artifact.cache_key.clone()
        };
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        self.entry_order.insert(key.clone(), seq);
        self.entries.insert(key, artifact);
    }

    /// Recorded insertion sequence number for `key`, if present.
    pub fn entry_seq(&self, key: &str) -> Option<u64> {
        self.entry_order.get(key).copied()
    }
}

/// Compute the canonical integrity digest over a real stage's cached output (`T22.11` `P2-6`).
pub fn compute_real_output_digest(
    node_sha256: &str,
    input_fingerprint: &str,
    summary: &str,
    payload_json: &str,
) -> String {
    let digest_payload = format!(
        "ferric-dag-real-output-v2\nnode_sha256={node_sha256}\ninput_fp={input_fingerprint}\nsummary={summary}\npayload={payload_json}\n"
    );
    sha256_hex(digest_payload.as_bytes())
}

/// Whether a stage in a [`DagExecutionTrace`] executed fresh or reused a cached artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepStatus {
    Executed,
    CacheHit,
}

/// Per-stage provenance record emitted by [`execute_dag_manifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DagStepProvenance {
    pub step_index: usize,
    pub node_id: String,
    pub kind: NodeKind,
    pub node_sha256: String,
    pub status: StepStatus,
    pub output_digest: String,
    pub summary: String,
}

/// Complete deterministic execution provenance trace for a [`DagManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DagExecutionTrace {
    pub schema: String,
    pub manifest_sha256: String,
    pub steps: Vec<DagStepProvenance>,
    pub executed_count: usize,
    pub cache_hit_count: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

fn contains_control_chars(s: &str) -> bool {
    s.chars().any(char::is_control)
}

fn validate_node_id(node_id: &str) -> Result<(), DagError> {
    if node_id.is_empty() {
        return Err(DagError::InvalidNodeId {
            node_id: node_id.to_string(),
            reason: "node ID must not be empty".to_string(),
        });
    }
    if node_id.len() > MAX_NODE_ID_LEN {
        return Err(DagError::InvalidNodeId {
            node_id: node_id.to_string(),
            reason: format!("node ID length exceeds {MAX_NODE_ID_LEN}"),
        });
    }
    if contains_control_chars(node_id) {
        return Err(DagError::InvalidNodeId {
            node_id: node_id.to_string(),
            reason: "node ID must not contain control characters".to_string(),
        });
    }
    if !node_id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(DagError::InvalidNodeId {
            node_id: node_id.to_string(),
            reason: "node ID must use only ASCII letters, digits, '_' or '-'".to_string(),
        });
    }
    Ok(())
}

fn is_path_like_key(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    lower.contains("path")
        || lower.contains("file")
        || lower.contains("dir")
        || lower.contains("uri")
        || lower.ends_with("_out")
        || lower == "output"
        || lower == "input"
}

fn validate_no_path_traversal_in_string(
    node_id: &str,
    key: &str,
    value: &str,
) -> Result<(), DagError> {
    for candidate in [value, value.trim()] {
        if candidate.starts_with('/') || candidate.starts_with('\\') {
            return Err(DagError::InvalidParam {
                node_id: node_id.to_string(),
                key: key.to_string(),
                reason: "absolute paths are forbidden in portable DAG manifests".to_string(),
            });
        }
        if candidate.contains('\\') {
            return Err(DagError::InvalidParam {
                node_id: node_id.to_string(),
                key: key.to_string(),
                reason: "backslashes are forbidden in portable DAG manifest parameters".to_string(),
            });
        }
        let bytes = candidate.as_bytes();
        if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
            return Err(DagError::InvalidParam {
                node_id: node_id.to_string(),
                key: key.to_string(),
                reason: "drive-letter paths are forbidden in portable DAG manifests".to_string(),
            });
        }
        if candidate.split(['/', '\\']).any(|seg| seg.trim() == "..") {
            return Err(DagError::InvalidParam {
                node_id: node_id.to_string(),
                key: key.to_string(),
                reason: "path traversal ('..') is forbidden in DAG manifest parameters".to_string(),
            });
        }
    }
    Ok(())
}

fn validate_safe_relative_path(node_id: &str, key: &str, value: &str) -> Result<(), DagError> {
    if value.is_empty() {
        return Err(DagError::InvalidParam {
            node_id: node_id.to_string(),
            key: key.to_string(),
            reason: "manifest path must not be empty".to_string(),
        });
    }
    validate_no_path_traversal_in_string(node_id, key, value)
}

fn json_as_exact_u64(v: &serde_json::Value) -> Option<u64> {
    if let Some(u) = v.as_u64() {
        return Some(u);
    }
    if let Some(f) = v.as_f64() {
        if f.is_finite() && f >= 0.0 && f.fract() == 0.0 && f <= 9_007_199_254_740_992.0 {
            return Some(f as u64);
        }
    }
    None
}

fn validate_param_value(
    node_id: &str,
    key: &str,
    value: &serde_json::Value,
    depth: usize,
    enforce_path_rules: bool,
) -> Result<(), DagError> {
    if depth > MAX_PARAM_JSON_DEPTH {
        return Err(DagError::InvalidParam {
            node_id: node_id.to_string(),
            key: key.to_string(),
            reason: format!("parameter nesting exceeds depth {MAX_PARAM_JSON_DEPTH}"),
        });
    }
    match value {
        serde_json::Value::Null | serde_json::Value::Bool(_) => Ok(()),
        serde_json::Value::Number(n) => {
            if let Some(f) = n.as_f64() {
                if !f.is_finite() {
                    return Err(DagError::InvalidParam {
                        node_id: node_id.to_string(),
                        key: key.to_string(),
                        reason: "numeric parameter must be finite".to_string(),
                    });
                }
            }
            Ok(())
        }
        serde_json::Value::String(s) => {
            if s.len() > MAX_STRING_PARAM_LEN {
                return Err(DagError::InvalidParam {
                    node_id: node_id.to_string(),
                    key: key.to_string(),
                    reason: format!("string parameter exceeds {MAX_STRING_PARAM_LEN} bytes"),
                });
            }
            if contains_control_chars(s) {
                return Err(DagError::InvalidParam {
                    node_id: node_id.to_string(),
                    key: key.to_string(),
                    reason: "string parameter contains control characters".to_string(),
                });
            }
            if enforce_path_rules {
                validate_safe_relative_path(node_id, key, s)?;
            } else {
                validate_no_path_traversal_in_string(node_id, key, s)?;
            }
            Ok(())
        }
        serde_json::Value::Array(items) => {
            if items.len() > MAX_PARAM_KEYS {
                return Err(DagError::InvalidParam {
                    node_id: node_id.to_string(),
                    key: key.to_string(),
                    reason: format!("array parameter exceeds {MAX_PARAM_KEYS} elements"),
                });
            }
            for item in items {
                validate_param_value(node_id, key, item, depth + 1, enforce_path_rules)?;
            }
            Ok(())
        }
        serde_json::Value::Object(map) => {
            if map.len() > MAX_PARAM_KEYS {
                return Err(DagError::InvalidParam {
                    node_id: node_id.to_string(),
                    key: key.to_string(),
                    reason: format!("object parameter exceeds {MAX_PARAM_KEYS} keys"),
                });
            }
            for (sub_k, sub_v) in map {
                if sub_k.is_empty()
                    || sub_k.len() > MAX_NODE_ID_LEN
                    || contains_control_chars(sub_k)
                {
                    return Err(DagError::InvalidParam {
                        node_id: node_id.to_string(),
                        key: key.to_string(),
                        reason: format!("invalid nested parameter key '{sub_k}'"),
                    });
                }
                let sub_is_path = enforce_path_rules || is_path_like_key(sub_k);
                validate_param_value(node_id, key, sub_v, depth + 1, sub_is_path)?;
            }
            Ok(())
        }
    }
}

fn validate_node_params(node: &DagNode) -> Result<(), DagError> {
    if !node.position[0].is_finite() || !node.position[1].is_finite() {
        return Err(DagError::InvalidParam {
            node_id: node.id.clone(),
            key: "position".to_string(),
            reason: "canvas coordinates must be finite".to_string(),
        });
    }
    if node.label.is_empty()
        || node.label.len() > MAX_STRING_PARAM_LEN
        || contains_control_chars(&node.label)
    {
        return Err(DagError::InvalidParam {
            node_id: node.id.clone(),
            key: "label".to_string(),
            reason: "node label must be non-empty and free of control characters".to_string(),
        });
    }
    if node.params.len() > MAX_PARAM_KEYS {
        return Err(DagError::InvalidParam {
            node_id: node.id.clone(),
            key: "*".to_string(),
            reason: format!("parameter count exceeds maximum {MAX_PARAM_KEYS}"),
        });
    }
    for (k, v) in &node.params {
        if k.is_empty() || k.len() > MAX_NODE_ID_LEN || contains_control_chars(k) {
            return Err(DagError::InvalidParam {
                node_id: node.id.clone(),
                key: k.clone(),
                reason: "parameter key must be 1..=64 chars without control characters".to_string(),
            });
        }
        validate_param_value(&node.id, k, v, 0, is_path_like_key(k))?;
    }

    // Domain-specific numeric sanity checks for common NMR parameters.
    match node.kind {
        NodeKind::ProcessFidNus => {
            if let Some(zf) = node.params.get("zero_fill_factor") {
                let valid = json_as_exact_u64(zf).is_some_and(|n| (1..=16).contains(&n));
                if !valid {
                    return Err(DagError::InvalidParam {
                        node_id: node.id.clone(),
                        key: "zero_fill_factor".to_string(),
                        reason: "must be an integer in 1..=16".to_string(),
                    });
                }
            }
        }
        NodeKind::PeakPick => {
            if let Some(snr) = node.params.get("snr_threshold") {
                let valid = snr.as_f64().is_some_and(|f| f.is_finite() && f > 0.0);
                if !valid {
                    return Err(DagError::InvalidParam {
                        node_id: node.id.clone(),
                        key: "snr_threshold".to_string(),
                        reason: "must be a positive finite number".to_string(),
                    });
                }
            }
        }
        NodeKind::BackboneAssign => {
            if let Some(seeds) = node.params.get("seeds") {
                let valid = json_as_exact_u64(seeds).is_some_and(|n| (1..=256).contains(&n));
                if !valid {
                    return Err(DagError::InvalidParam {
                        node_id: node.id.clone(),
                        key: "seeds".to_string(),
                        reason: "must be an integer in 1..=256".to_string(),
                    });
                }
            }
        }
        _ => {}
    }

    Ok(())
}

/// Extract deterministic sorted cycle-participating node IDs from nodes left unvisited by Kahn's sort.
fn extract_cycle_nodes(remaining: &BTreeSet<String>, edges: &[DagEdge]) -> Vec<String> {
    let mut active = remaining.clone();
    loop {
        let mut out_degree: BTreeMap<String, usize> =
            active.iter().map(|id| (id.clone(), 0usize)).collect();
        for edge in edges {
            if active.contains(&edge.from_node) && active.contains(&edge.to_node) {
                if let Some(deg) = out_degree.get_mut(&edge.from_node) {
                    *deg += 1;
                }
            }
        }
        let sinks: Vec<String> = out_degree
            .into_iter()
            .filter_map(|(id, deg)| (deg == 0).then_some(id))
            .collect();
        if sinks.is_empty() {
            break;
        }
        for sink in sinks {
            active.remove(&sink);
        }
    }
    if active.is_empty() {
        remaining.iter().cloned().collect()
    } else {
        active.into_iter().collect()
    }
}

/// Run Kahn's deterministic topological sort over a validated set of node IDs and edges.
fn kahn_topological_sort(
    node_ids: &BTreeSet<String>,
    edges: &[DagEdge],
) -> Result<Vec<String>, DagError> {
    let mut in_degree: BTreeMap<String, usize> =
        node_ids.iter().map(|id| (id.clone(), 0usize)).collect();
    let mut outgoing: BTreeMap<String, Vec<String>> =
        node_ids.iter().map(|id| (id.clone(), Vec::new())).collect();

    for edge in edges {
        if let Some(list) = outgoing.get_mut(&edge.from_node) {
            list.push(edge.to_node.clone());
        }
        if let Some(deg) = in_degree.get_mut(&edge.to_node) {
            *deg += 1;
        }
    }

    let mut ready: BTreeSet<String> = in_degree
        .iter()
        .filter_map(|(id, &deg)| (deg == 0).then_some(id.clone()))
        .collect();

    let mut order = Vec::with_capacity(node_ids.len());
    while let Some(curr) = ready.pop_first() {
        order.push(curr.clone());
        if let Some(neighbors) = outgoing.get(&curr) {
            for next in neighbors {
                if let Some(deg) = in_degree.get_mut(next) {
                    *deg = deg.saturating_sub(1);
                    if *deg == 0 {
                        ready.insert(next.clone());
                    }
                }
            }
        }
    }

    if order.len() < node_ids.len() {
        let visited: BTreeSet<String> = order.into_iter().collect();
        let remaining: BTreeSet<String> = node_ids.difference(&visited).cloned().collect();
        let cycle_nodes = extract_cycle_nodes(&remaining, edges);
        return Err(DagError::CycleDetected { cycle_nodes });
    }

    Ok(order)
}

/// Validate a single candidate edge against an existing `WorkflowDag` without requiring
/// unrelated nodes to already have all required inputs wired (used during interactive editing).
pub fn validate_candidate_edge(
    dag: &WorkflowDag,
    candidate: &DagEdge,
) -> Result<PortType, DagError> {
    if dag.edges.len() >= MAX_DAG_EDGES {
        return Err(DagError::TooManyEdges {
            count: dag.edges.len() + 1,
            max: MAX_DAG_EDGES,
        });
    }

    let mut node_map: BTreeMap<String, NodeKind> = BTreeMap::new();
    for node in &dag.nodes {
        node_map.insert(node.id.clone(), node.kind);
    }

    let from_kind =
        node_map
            .get(&candidate.from_node)
            .copied()
            .ok_or_else(|| DagError::MissingNode {
                edge: Box::new(candidate.clone()),
                missing_node_id: candidate.from_node.clone(),
            })?;
    let to_kind =
        node_map
            .get(&candidate.to_node)
            .copied()
            .ok_or_else(|| DagError::MissingNode {
                edge: Box::new(candidate.clone()),
                missing_node_id: candidate.to_node.clone(),
            })?;

    let from_spec = from_kind
        .find_output_port(&candidate.from_port)
        .ok_or_else(|| DagError::UnknownPort {
            edge: Box::new(candidate.clone()),
            node_id: candidate.from_node.clone(),
            port: candidate.from_port.clone(),
            direction: PortDirection::Output,
        })?;
    let to_spec =
        to_kind
            .find_input_port(&candidate.to_port)
            .ok_or_else(|| DagError::UnknownPort {
                edge: Box::new(candidate.clone()),
                node_id: candidate.to_node.clone(),
                port: candidate.to_port.clone(),
                direction: PortDirection::Input,
            })?;

    if from_spec.port_type != to_spec.port_type {
        return Err(DagError::PortTypeMismatch {
            edge: Box::new(candidate.clone()),
            from_type: from_spec.port_type,
            to_type: to_spec.port_type,
        });
    }

    if dag.edges.iter().any(|e| e == candidate) {
        return Err(DagError::DuplicateEdge {
            edge: Box::new(candidate.clone()),
        });
    }

    if dag
        .edges
        .iter()
        .any(|e| e.to_node == candidate.to_node && e.to_port == candidate.to_port)
    {
        return Err(DagError::InputPortAlreadyConnected {
            node_id: candidate.to_node.clone(),
            port: candidate.to_port.clone(),
        });
    }

    let node_ids: BTreeSet<String> = node_map.keys().cloned().collect();
    let mut trial_edges = Vec::with_capacity(dag.edges.len() + 1);
    trial_edges.extend(dag.edges.iter().cloned());
    trial_edges.push(candidate.clone());
    let _ = kahn_topological_sort(&node_ids, &trial_edges)?;

    Ok(from_spec.port_type)
}

/// Strictly validate a [`WorkflowDag`]: bounds, IDs, parameters, port type-checking,
/// cycle detection (Kahn's algorithm), and dangling required-input detection.
pub fn validate_dag(dag: &WorkflowDag) -> Result<ValidatedDag, DagError> {
    if dag.nodes.is_empty() {
        return Err(DagError::EmptyDag);
    }
    if dag.nodes.len() > MAX_DAG_NODES {
        return Err(DagError::TooManyNodes {
            count: dag.nodes.len(),
            max: MAX_DAG_NODES,
        });
    }
    if dag.edges.len() > MAX_DAG_EDGES {
        return Err(DagError::TooManyEdges {
            count: dag.edges.len(),
            max: MAX_DAG_EDGES,
        });
    }
    if dag.name.is_empty()
        || dag.name.len() > MAX_STRING_PARAM_LEN
        || contains_control_chars(&dag.name)
    {
        return Err(DagError::InvalidParam {
            node_id: "<workflow>".to_string(),
            key: "name".to_string(),
            reason: "workflow name must be non-empty and free of control characters".to_string(),
        });
    }
    if dag.description.len() > MAX_STRING_PARAM_LEN || contains_control_chars(&dag.description) {
        return Err(DagError::InvalidParam {
            node_id: "<workflow>".to_string(),
            key: "description".to_string(),
            reason: "workflow description must be free of control characters".to_string(),
        });
    }

    let mut nodes_by_id: BTreeMap<String, &DagNode> = BTreeMap::new();
    for node in &dag.nodes {
        validate_node_id(&node.id)?;
        validate_node_params(node)?;
        if nodes_by_id.insert(node.id.clone(), node).is_some() {
            return Err(DagError::DuplicateNodeId {
                node_id: node.id.clone(),
            });
        }
    }

    let mut seen_edges: BTreeSet<DagEdge> = BTreeSet::new();
    let mut connected_inputs: BTreeSet<(String, String)> = BTreeSet::new();
    let mut edge_types: BTreeMap<DagEdge, PortType> = BTreeMap::new();

    for edge in &dag.edges {
        let from_node =
            nodes_by_id
                .get(&edge.from_node)
                .copied()
                .ok_or_else(|| DagError::MissingNode {
                    edge: Box::new(edge.clone()),
                    missing_node_id: edge.from_node.clone(),
                })?;
        let to_node =
            nodes_by_id
                .get(&edge.to_node)
                .copied()
                .ok_or_else(|| DagError::MissingNode {
                    edge: Box::new(edge.clone()),
                    missing_node_id: edge.to_node.clone(),
                })?;

        let from_spec = from_node
            .kind
            .find_output_port(&edge.from_port)
            .ok_or_else(|| DagError::UnknownPort {
                edge: Box::new(edge.clone()),
                node_id: edge.from_node.clone(),
                port: edge.from_port.clone(),
                direction: PortDirection::Output,
            })?;
        let to_spec =
            to_node
                .kind
                .find_input_port(&edge.to_port)
                .ok_or_else(|| DagError::UnknownPort {
                    edge: Box::new(edge.clone()),
                    node_id: edge.to_node.clone(),
                    port: edge.to_port.clone(),
                    direction: PortDirection::Input,
                })?;

        if from_spec.port_type != to_spec.port_type {
            return Err(DagError::PortTypeMismatch {
                edge: Box::new(edge.clone()),
                from_type: from_spec.port_type,
                to_type: to_spec.port_type,
            });
        }

        if !seen_edges.insert(edge.clone()) {
            return Err(DagError::DuplicateEdge {
                edge: Box::new(edge.clone()),
            });
        }

        if !connected_inputs.insert((edge.to_node.clone(), edge.to_port.clone())) {
            return Err(DagError::InputPortAlreadyConnected {
                node_id: edge.to_node.clone(),
                port: edge.to_port.clone(),
            });
        }

        edge_types.insert(edge.clone(), from_spec.port_type);
    }

    let node_ids: BTreeSet<String> = nodes_by_id.keys().cloned().collect();
    let topological_order = kahn_topological_sort(&node_ids, &dag.edges)?;

    // Check dangling required inputs in deterministic node-ID order.
    for (node_id, node) in &nodes_by_id {
        for spec in node.kind.input_ports() {
            if spec.required
                && !connected_inputs.contains(&(node_id.clone(), spec.name.to_string()))
            {
                return Err(DagError::MissingRequiredInput {
                    node_id: node_id.clone(),
                    port: spec.name.to_string(),
                });
            }
        }
        if node.kind.requires_any_input() {
            let has_any =
                node.kind.input_ports().iter().any(|spec| {
                    connected_inputs.contains(&(node_id.clone(), spec.name.to_string()))
                });
            if !has_any {
                return Err(DagError::MissingRequiredInput {
                    node_id: node_id.clone(),
                    port: "<any_input>".to_string(),
                });
            }
        }
    }

    Ok(ValidatedDag {
        topological_order,
        edge_types,
    })
}

/// Produce canonical, whitespace-free, sorted-key JSON for deterministic hashing.
fn canonical_json_value(value: &serde_json::Value, out: &mut String) {
    match value {
        serde_json::Value::Null => out.push_str("null"),
        serde_json::Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else if let Some(f) = n.as_f64() {
                // Canonicalize `-0.0` -> `0` and integral IEEE-754 floats (e.g. `5.0`)
                // within exact integer precision (`±2^53`) to their integer decimal form
                // so `5` and `5.0` hash identically.
                let clean = if f == 0.0 { 0.0 } else { f };
                if clean.is_finite()
                    && clean.fract() == 0.0
                    && (-9_007_199_254_740_992.0..=9_007_199_254_740_992.0).contains(&clean)
                {
                    out.push_str(&(clean as i64).to_string());
                } else {
                    out.push_str(&format!("{clean:?}"));
                }
            } else {
                out.push_str(&n.to_string());
            }
        }
        serde_json::Value::String(s) => {
            if let Ok(encoded) = serde_json::to_string(s) {
                out.push_str(&encoded);
            }
        }
        serde_json::Value::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                canonical_json_value(item, out);
            }
            out.push(']');
        }
        serde_json::Value::Object(map) => {
            let mut sorted_keys: Vec<&String> = map.keys().collect();
            sorted_keys.sort();
            out.push('{');
            for (idx, key) in sorted_keys.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                if let Ok(encoded_key) = serde_json::to_string(key) {
                    out.push_str(&encoded_key);
                }
                out.push(':');
                if let Some(val) = map.get(*key) {
                    canonical_json_value(val, out);
                }
            }
            out.push('}');
        }
    }
}

fn canonical_params_string(params: &BTreeMap<String, serde_json::Value>) -> String {
    let mut out = String::new();
    out.push('{');
    for (idx, (k, v)) in params.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        if let Ok(encoded_k) = serde_json::to_string(k) {
            out.push_str(&encoded_k);
        }
        out.push(':');
        canonical_json_value(v, &mut out);
    }
    out.push('}');
    out
}

/// Compile a [`WorkflowDag`] into a canonical, content-addressed [`DagManifest`] (`ferric-dag-v1`).
///
/// The resulting `node_sha256` and `manifest_sha256` digests are invariant to node/edge
/// insertion order, JSON parameter key order, and visual canvas coordinates.
pub fn compile_dag_manifest(dag: &WorkflowDag) -> Result<DagManifest, DagError> {
    let validated = validate_dag(dag)?;

    let mut nodes_by_id: BTreeMap<String, &DagNode> = BTreeMap::new();
    for node in &dag.nodes {
        nodes_by_id.insert(node.id.clone(), node);
    }

    let mut canonical_edges = dag.edges.clone();
    canonical_edges.sort();

    let mut incoming_by_node: BTreeMap<String, Vec<&DagEdge>> = BTreeMap::new();
    for edge in &canonical_edges {
        incoming_by_node
            .entry(edge.to_node.clone())
            .or_default()
            .push(edge);
    }

    let mut node_hashes: BTreeMap<String, String> = BTreeMap::new();
    let mut compiled_nodes = Vec::with_capacity(validated.topological_order.len());

    for node_id in &validated.topological_order {
        let Some(node) = nodes_by_id.get(node_id).copied() else {
            return Err(DagError::InvalidNodeId {
                node_id: node_id.clone(),
                reason: "internal node lookup failure".to_string(),
            });
        };

        let mut bindings = Vec::new();
        if let Some(in_edges) = incoming_by_node.get(node_id) {
            for edge in in_edges {
                let upstream_sha256 = node_hashes
                    .get(&edge.from_node)
                    .cloned()
                    .unwrap_or_default();
                let port_type = validated
                    .edge_types
                    .get(*edge)
                    .copied()
                    .unwrap_or(PortType::RawFid);
                bindings.push(CompiledInputBinding {
                    to_port: edge.to_port.clone(),
                    from_node: edge.from_node.clone(),
                    from_port: edge.from_port.clone(),
                    port_type,
                    upstream_sha256,
                });
            }
        }
        bindings.sort_by(|a, b| {
            a.to_port
                .cmp(&b.to_port)
                .then_with(|| a.from_node.cmp(&b.from_node))
                .then_with(|| a.from_port.cmp(&b.from_port))
        });

        let canonical_params = canonical_params_string(&node.params);
        let mut node_hash_input = String::new();
        node_hash_input.push_str("ferric-dag-node-v1\nkind=");
        node_hash_input.push_str(node.kind.canonical_id());
        node_hash_input.push_str("\nparams=");
        node_hash_input.push_str(&canonical_params);
        node_hash_input.push_str("\ninputs=[");
        for (idx, b) in bindings.iter().enumerate() {
            if idx > 0 {
                node_hash_input.push(',');
            }
            node_hash_input.push_str(&b.to_port);
            node_hash_input.push('<');
            node_hash_input.push_str(b.port_type.canonical_id());
            node_hash_input.push(':');
            node_hash_input.push_str(&b.from_port);
            node_hash_input.push('@');
            node_hash_input.push_str(&b.upstream_sha256);
        }
        node_hash_input.push_str("]\n");

        let node_sha256 = sha256_hex(node_hash_input.as_bytes());
        node_hashes.insert(node.id.clone(), node_sha256.clone());

        compiled_nodes.push(CompiledDagNode {
            id: node.id.clone(),
            kind: node.kind,
            label: node.label.clone(),
            params: node.params.clone(),
            inputs: bindings,
            node_sha256,
        });
    }

    let mut manifest_hash_input = String::new();
    manifest_hash_input.push_str("schema=");
    manifest_hash_input.push_str(DAG_MANIFEST_SCHEMA);
    manifest_hash_input.push_str("\nnodes=[");
    for (idx, cn) in compiled_nodes.iter().enumerate() {
        if idx > 0 {
            manifest_hash_input.push(',');
        }
        manifest_hash_input.push_str(&cn.id);
        manifest_hash_input.push('@');
        manifest_hash_input.push_str(&cn.node_sha256);
    }
    manifest_hash_input.push_str("]\nedges=[");
    for (idx, edge) in canonical_edges.iter().enumerate() {
        if idx > 0 {
            manifest_hash_input.push(',');
        }
        manifest_hash_input.push_str(&edge.from_node);
        manifest_hash_input.push(':');
        manifest_hash_input.push_str(&edge.from_port);
        manifest_hash_input.push_str("->");
        manifest_hash_input.push_str(&edge.to_node);
        manifest_hash_input.push(':');
        manifest_hash_input.push_str(&edge.to_port);
    }
    manifest_hash_input.push_str("]\n");

    let manifest_sha256 = sha256_hex(manifest_hash_input.as_bytes());

    Ok(DagManifest {
        schema: DAG_MANIFEST_SCHEMA.to_string(),
        workflow_name: dag.name.clone(),
        manifest_sha256,
        topological_order: validated.topological_order,
        nodes: compiled_nodes,
        edges: canonical_edges,
    })
}

/// Fail-closed integrity verification of a compiled [`DagManifest`]:
/// 1. Verifies schema identifier, hostile bounds, and valid graph structure/parameters.
/// 2. Recomputes canonical Kahn topological ordering, canonical sorted edges, every input
///    binding (`upstream_sha256` & `port_type`), every `node_sha256`, and `manifest_sha256`.
/// 3. Rejects any forged hash, parameter tampering, altered edge/input binding, or
///    non-topological / reversed node ordering with [`DagError::ManifestIntegrityMismatch`].
pub fn verify_dag_manifest(manifest: &DagManifest) -> Result<(), DagError> {
    if manifest.schema != DAG_MANIFEST_SCHEMA {
        return Err(DagError::ManifestIntegrityMismatch {
            reason: format!(
                "unsupported manifest schema '{}'; expected '{DAG_MANIFEST_SCHEMA}'",
                manifest.schema
            ),
        });
    }
    if manifest.nodes.is_empty() {
        return Err(DagError::ManifestIntegrityMismatch {
            reason: "manifest contains zero nodes".to_string(),
        });
    }
    if manifest.nodes.len() > MAX_DAG_NODES {
        return Err(DagError::ManifestIntegrityMismatch {
            reason: format!(
                "manifest node count {} exceeds maximum {MAX_DAG_NODES}",
                manifest.nodes.len()
            ),
        });
    }
    if manifest.edges.len() > MAX_DAG_EDGES {
        return Err(DagError::ManifestIntegrityMismatch {
            reason: format!(
                "manifest edge count {} exceeds maximum {MAX_DAG_EDGES}",
                manifest.edges.len()
            ),
        });
    }
    if manifest.topological_order.len() != manifest.nodes.len() {
        return Err(DagError::ManifestIntegrityMismatch {
            reason: format!(
                "topological_order length {} does not match node count {}",
                manifest.topological_order.len(),
                manifest.nodes.len()
            ),
        });
    }

    let reconstructed = WorkflowDag {
        name: manifest.workflow_name.clone(),
        description: String::new(),
        nodes: manifest
            .nodes
            .iter()
            .map(|n| DagNode {
                id: n.id.clone(),
                kind: n.kind,
                label: n.label.clone(),
                params: n.params.clone(),
                position: [0.0, 0.0],
            })
            .collect(),
        edges: manifest.edges.clone(),
    };

    let expected =
        compile_dag_manifest(&reconstructed).map_err(|e| DagError::ManifestIntegrityMismatch {
            reason: format!("manifest graph validation failed: {e}"),
        })?;

    if manifest.topological_order != expected.topological_order {
        return Err(DagError::ManifestIntegrityMismatch {
            reason: "topological_order does not match canonical Kahn topological order".to_string(),
        });
    }
    if manifest.edges != expected.edges {
        return Err(DagError::ManifestIntegrityMismatch {
            reason: "manifest edges do not match canonical sorted edge list".to_string(),
        });
    }
    if manifest.nodes.len() != expected.nodes.len() {
        return Err(DagError::ManifestIntegrityMismatch {
            reason: "manifest node count mismatch".to_string(),
        });
    }

    for (idx, (actual, exp)) in manifest.nodes.iter().zip(expected.nodes.iter()).enumerate() {
        if actual.id != exp.id {
            return Err(DagError::ManifestIntegrityMismatch {
                reason: format!(
                    "node ordering mismatch at step {idx}: expected '{}', found '{}'",
                    exp.id, actual.id
                ),
            });
        }
        if actual.kind != exp.kind {
            return Err(DagError::ManifestIntegrityMismatch {
                reason: format!(
                    "node kind mismatch for '{}': expected '{}', found '{}'",
                    exp.id,
                    exp.kind.canonical_id(),
                    actual.kind.canonical_id()
                ),
            });
        }
        if actual.inputs != exp.inputs {
            return Err(DagError::ManifestIntegrityMismatch {
                reason: format!(
                    "compiled input bindings mismatch for node '{}' (possible tampered upstream_sha256 or port binding)",
                    exp.id
                ),
            });
        }
        if actual.node_sha256 != exp.node_sha256 {
            return Err(DagError::ManifestIntegrityMismatch {
                reason: format!(
                    "node_sha256 mismatch for node '{}': expected '{}', found '{}'",
                    exp.id, exp.node_sha256, actual.node_sha256
                ),
            });
        }
    }

    if manifest.manifest_sha256 != expected.manifest_sha256 {
        return Err(DagError::ManifestIntegrityMismatch {
            reason: format!(
                "manifest_sha256 mismatch: expected '{}', found '{}'",
                expected.manifest_sha256, manifest.manifest_sha256
            ),
        });
    }

    Ok(())
}

/// Execute a compiled [`DagManifest`] in deterministic topological order using a
/// caller-supplied pure/mockable stage `runner`, reusing cached upstream artifacts
/// keyed by `(node_sha256, input_fingerprint, dry_run=true, upstream_artifact_digests)`.
///
/// Fail-closed: calls [`verify_dag_manifest`] BEFORE consulting `cache` or executing
/// any stage, rejecting forged hashes or non-topological / reversed node ordering.
pub fn execute_dag_manifest<F>(
    manifest: &DagManifest,
    cache: &mut DagArtifactCache,
    mut runner: F,
) -> Result<DagExecutionTrace, DagError>
where
    F: FnMut(&CompiledDagNode, &[&CachedArtifact]) -> Result<String, DagError>,
{
    verify_dag_manifest(manifest)?;

    let input_fp = "dry_run";
    let mut steps = Vec::with_capacity(manifest.nodes.len());
    let mut node_output_digests: BTreeMap<String, String> = BTreeMap::new();
    let mut node_cache_keys: BTreeMap<String, String> = BTreeMap::new();
    let mut executed_count = 0usize;
    let mut cache_hit_count = 0usize;

    for (step_index, node) in manifest.nodes.iter().enumerate() {
        let mut upstream_digests: Vec<(&str, &str)> = Vec::with_capacity(node.inputs.len());
        for input in &node.inputs {
            let digest = node_output_digests
                .get(&input.from_node)
                .map(String::as_str)
                .unwrap_or(&input.upstream_sha256);
            upstream_digests.push((input.to_port.as_str(), digest));
        }
        let cache_key =
            compute_stage_cache_key(&node.node_sha256, input_fp, true, &upstream_digests);

        if let Some(cached) = cache.get(&cache_key).filter(|art| {
            art.kind == node.kind
                && art.node_sha256 == node.node_sha256
                && art.dry_run
                && art.input_fingerprint == input_fp
                && (art.cache_key.is_empty() || art.cache_key == cache_key)
                && !art.output_digest.is_empty()
        }) {
            let digest = cached.output_digest.clone();
            let summary = cached.summary.clone();
            node_output_digests.insert(node.id.clone(), digest.clone());
            node_cache_keys.insert(node.id.clone(), cache_key);
            cache_hit_count += 1;
            steps.push(DagStepProvenance {
                step_index,
                node_id: node.id.clone(),
                kind: node.kind,
                node_sha256: node.node_sha256.clone(),
                status: StepStatus::CacheHit,
                output_digest: digest,
                summary,
            });
            continue;
        }

        let mut upstream_artifacts = Vec::with_capacity(node.inputs.len());
        for input in &node.inputs {
            if let Some(up_key) = node_cache_keys.get(&input.from_node) {
                if let Some(art) = cache.get(up_key) {
                    upstream_artifacts.push(art);
                }
            }
        }

        let summary = runner(node, &upstream_artifacts)?;
        let digest_payload = format!(
            "ferric-dag-output-v2\nnode_sha256={}\ndry_run=1\nsummary={}\n",
            node.node_sha256, summary
        );
        let output_digest = sha256_hex(digest_payload.as_bytes());

        cache.insert(CachedArtifact {
            cache_key: cache_key.clone(),
            node_sha256: node.node_sha256.clone(),
            kind: node.kind,
            input_fingerprint: input_fp.to_string(),
            dry_run: true,
            output_digest: output_digest.clone(),
            summary: summary.clone(),
            payload_json: None,
            warnings: Vec::new(),
        });
        node_output_digests.insert(node.id.clone(), output_digest.clone());
        node_cache_keys.insert(node.id.clone(), cache_key);

        executed_count += 1;
        steps.push(DagStepProvenance {
            step_index,
            node_id: node.id.clone(),
            kind: node.kind,
            node_sha256: node.node_sha256.clone(),
            status: StepStatus::Executed,
            output_digest,
            summary,
        });
    }

    Ok(DagExecutionTrace {
        schema: manifest.schema.clone(),
        manifest_sha256: manifest.manifest_sha256.clone(),
        steps,
        executed_count,
        cache_hit_count,
        warnings: Vec::new(),
    })
}

/// Pure deterministic dry-run executor for a compiled [`DagManifest`] with content-addressed caching.
pub fn execute_dag_manifest_dry_run(
    manifest: &DagManifest,
    cache: &mut DagArtifactCache,
) -> Result<DagExecutionTrace, DagError> {
    execute_dag_manifest(manifest, cache, |node, upstream| {
        let short_hash: String = node.node_sha256.chars().take(12).collect();
        Ok(format!(
            "dry-run {} ({}) inputs={} sha256={}",
            node.kind.canonical_id(),
            node.id,
            upstream.len(),
            short_hash
        ))
    })
}

/// Inputs and execution options for real `nmr-core` stage execution of a compiled [`DagManifest`].
#[derive(Debug, Clone, Default)]
pub struct DagRunOptions {
    /// Optional NMR-STAR text supplying reference sequence and shifts.
    pub star_text: Option<String>,
    /// Optional TSV peak list text (`experiment\tH\tN\tC\tsign...`).
    pub peaks_tsv: Option<String>,
    /// Optional NEF v1.1 text supplying molecular system and/or spectrum peaks.
    pub nef_text: Option<String>,
    /// Optional raw 1-letter or FASTA amino-acid sequence.
    pub sequence: Option<String>,
    /// Optional sandboxed root directory for resolving relative `dataset_path` node parameters.
    pub data_root: Option<PathBuf>,
    /// Optional output directory where `ExportNefReport` writes real artifacts.
    pub output_dir: Option<PathBuf>,
    /// When `true` and no explicit inline or disk inputs are found, load built-in synthetic
    /// demo fixtures (still requires `allow_simulation_demo: true` for synthetic peak simulation).
    pub use_demo_fixture: bool,
    /// Explicit opt-in allowing `ProcessFidNus` to synthesize peaks/2D HSQC from reference shifts
    /// or run synthetic demo fixtures (set by CLI `--demo`; defaults to `false`).
    /// When active, NEF provenance, HTML reports, JSON summaries, and traces are stamped with
    /// [`SIMULATION_DEMO_PROVENANCE_TAG`].
    pub allow_simulation_demo: bool,
    /// Deterministic PRNG seed for spectral simulation and solver stages.
    pub seed: u64,
    /// Optional cap on solver replicas (defaults to bounded deterministic count `8`).
    pub max_runs: Option<usize>,
    /// Optional cap on solver steps per spin system (defaults to `400`).
    pub max_steps_per_system: Option<usize>,
}

/// Real artifacts, metrics, and provenance trace produced by [`execute_dag_manifest_real`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DagRunOutput {
    pub trace: DagExecutionTrace,
    pub artifacts: BTreeMap<String, String>,
    pub written_files: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nef_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub report_html: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metrics_json: Option<serde_json::Value>,
}

const B64_ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn encode_f32_slice_base64(values: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(values.len().saturating_mul(4));
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut out = String::with_capacity(bytes.len().div_ceil(3).saturating_mul(4));
    let mut i = 0usize;
    while i < bytes.len() {
        let b0 = bytes[i];
        let b1 = if i + 1 < bytes.len() { bytes[i + 1] } else { 0 };
        let b2 = if i + 2 < bytes.len() { bytes[i + 2] } else { 0 };
        let triple = ((b0 as u32) << 16) | ((b1 as u32) << 8) | (b2 as u32);
        out.push(B64_ALPHABET[((triple >> 18) & 0x3F) as usize] as char);
        out.push(B64_ALPHABET[((triple >> 12) & 0x3F) as usize] as char);
        if i + 1 < bytes.len() {
            out.push(B64_ALPHABET[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if i + 2 < bytes.len() {
            out.push(B64_ALPHABET[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        i += 3;
    }
    out
}

fn decode_b64_char(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

fn decode_f32_slice_base64(encoded: &str, expected_len: usize) -> Option<Vec<f32>> {
    let raw = encoded.as_bytes();
    if !raw.len().is_multiple_of(4) {
        return None;
    }
    let mut bytes = Vec::with_capacity((raw.len() / 4).saturating_mul(3));
    let mut i = 0usize;
    while i < raw.len() {
        let c0 = decode_b64_char(raw[i])? as u32;
        let c1 = decode_b64_char(raw[i + 1])? as u32;
        let pad2 = raw[i + 2] == b'=';
        let pad3 = raw[i + 3] == b'=';
        if pad2 && !pad3 {
            return None;
        }
        let c2 = if pad2 {
            0
        } else {
            decode_b64_char(raw[i + 2])? as u32
        };
        let c3 = if pad3 {
            0
        } else {
            decode_b64_char(raw[i + 3])? as u32
        };
        let triple = (c0 << 18) | (c1 << 12) | (c2 << 6) | c3;
        bytes.push(((triple >> 16) & 0xFF) as u8);
        if !pad2 {
            bytes.push(((triple >> 8) & 0xFF) as u8);
        }
        if !pad3 {
            bytes.push((triple & 0xFF) as u8);
        }
        i += 4;
    }
    let expected_bytes = expected_len.checked_mul(4)?;
    if bytes.len() != expected_bytes {
        return None;
    }
    let mut out = Vec::with_capacity(expected_len);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Some(out)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedPeak {
    exp: String,
    h: f64,
    n: f64,
    c: Option<f64>,
    sign: i32,
    height: Option<f64>,
    volume: Option<f64>,
    h2: Option<f64>,
}

impl From<&Peak> for CachedPeak {
    fn from(p: &Peak) -> Self {
        Self {
            exp: p.exp.clone(),
            h: p.h,
            n: p.n,
            c: p.c,
            sign: p.sign,
            height: p.height,
            volume: p.volume,
            h2: p.h2,
        }
    }
}

impl From<CachedPeak> for Peak {
    fn from(p: CachedPeak) -> Self {
        Self {
            exp: p.exp,
            h: p.h,
            n: p.n,
            c: p.c,
            sign: p.sign,
            height: p.height,
            volume: p.volume,
            h2: p.h2,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedReference {
    sequence: Vec<String>,
    seq_ids: Vec<i32>,
    shifts: Vec<(usize, String, f64)>,
    ambiguity_codes: Vec<(usize, String, u8)>,
}

impl From<&Reference> for CachedReference {
    fn from(r: &Reference) -> Self {
        Self {
            sequence: r.sequence.clone(),
            seq_ids: r.seq_ids.clone(),
            shifts: r
                .shifts
                .iter()
                .map(|((idx, atom), &val)| (*idx, atom.clone(), val))
                .collect(),
            ambiguity_codes: r
                .ambiguity_codes
                .iter()
                .map(|((idx, atom), &code)| (*idx, atom.clone(), code))
                .collect(),
        }
    }
}

impl From<CachedReference> for Reference {
    fn from(r: CachedReference) -> Self {
        let mut shifts = BTreeMap::new();
        for (idx, atom, val) in r.shifts {
            shifts.insert((idx, atom), val);
        }
        let mut ambiguity_codes = BTreeMap::new();
        for (idx, atom, code) in r.ambiguity_codes {
            ambiguity_codes.insert((idx, atom), code);
        }
        Self {
            sequence: r.sequence,
            seq_ids: r.seq_ids,
            shifts,
            ambiguity_codes,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedAxisPpm {
    label: String,
    size: usize,
    first_ppm: f64,
    step_ppm: f64,
    obs_mhz: f64,
}

impl From<&AxisPpm> for CachedAxisPpm {
    fn from(a: &AxisPpm) -> Self {
        Self {
            label: a.label.clone(),
            size: a.size,
            first_ppm: a.first_ppm,
            step_ppm: a.step_ppm,
            obs_mhz: a.obs_mhz,
        }
    }
}

impl From<CachedAxisPpm> for AxisPpm {
    fn from(a: CachedAxisPpm) -> Self {
        Self {
            label: a.label,
            size: a.size,
            first_ppm: a.first_ppm,
            step_ppm: a.step_ppm,
            obs_mhz: a.obs_mhz,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedSpectrum2D {
    name: String,
    axis_x: CachedAxisPpm,
    axis_y: CachedAxisPpm,
    data_b64: String,
}

impl CachedSpectrum2D {
    fn from_spectrum(s: &Spectrum2D) -> Self {
        Self {
            name: s.name.clone(),
            axis_x: CachedAxisPpm::from(&s.axis_x),
            axis_y: CachedAxisPpm::from(&s.axis_y),
            data_b64: encode_f32_slice_base64(&s.data),
        }
    }

    fn into_spectrum(self) -> Option<Spectrum2D> {
        let expected_len = self.axis_x.size.checked_mul(self.axis_y.size)?;
        let data = decode_f32_slice_base64(&self.data_b64, expected_len)?;
        Some(Spectrum2D {
            name: self.name,
            axis_x: AxisPpm::from(self.axis_x),
            axis_y: AxisPpm::from(self.axis_y),
            data,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum CachedStagePayload {
    Ingest {
        source_tag: String,
        is_simulation_demo: bool,
        peaks_from_measured_input: bool,
        reference: Option<CachedReference>,
        sequence: Vec<String>,
        seq_ids: Vec<i32>,
        peaks: Vec<CachedPeak>,
        spectrum_2d: Option<CachedSpectrum2D>,
        raw_fid_2d_dir: Option<String>,
        metabolomics_cohort: Option<Vec<CohortSample1D>>,
    },
    Process {
        is_simulation_demo: bool,
        peaks: Vec<CachedPeak>,
        spectrum_2d: Option<CachedSpectrum2D>,
        metabolomics_cohort: Option<Vec<CohortSample1D>>,
    },
    PeakPick {
        is_simulation_demo: bool,
        peaks: Vec<CachedPeak>,
    },
    BackboneAssign {
        is_simulation_demo: bool,
        pred_ref: Option<CachedReference>,
        confidence: Vec<(usize, f64)>,
        n_spin_systems: usize,
        n_assigned: usize,
        n_high_confidence: usize,
        solver_score: Option<f64>,
        metrics_json: Option<serde_json::Value>,
    },
    Metabolomics {
        is_simulation_demo: bool,
        metabolomics_study: Option<Box<MetabolomicsStudyResult>>,
        metrics_json: Option<serde_json::Value>,
    },
    Export {
        is_simulation_demo: bool,
        artifacts: BTreeMap<String, String>,
        exported_files: BTreeMap<String, String>,
        nef_text: Option<String>,
        report_html: Option<String>,
    },
}

/// Safely write a relative artifact file inside `out_dir`, enforcing containment BEFORE creating
/// any intermediate directories and rejecting symlinks at every directory component AND at the
/// final output file component (`symlink_metadata`).
pub fn write_safe_output_file(
    node_id: &str,
    out_dir: &Path,
    rel_path: &str,
    content: &str,
) -> Result<String, DagError> {
    validate_safe_relative_path(node_id, "output_path", rel_path)?;
    let segments: Vec<&str> = rel_path.split('/').collect();
    if segments.is_empty()
        || segments
            .iter()
            .any(|seg| seg.is_empty() || *seg == "." || *seg == "..")
    {
        return Err(DagError::ExecutionFailed {
            node_id: node_id.to_string(),
            reason: format!("invalid relative output path '{rel_path}'"),
        });
    }

    std::fs::create_dir_all(out_dir).map_err(|e| DagError::ExecutionFailed {
        node_id: node_id.to_string(),
        reason: format!("failed to create output directory: {e}"),
    })?;
    let canon_out = std::fs::canonicalize(out_dir).map_err(|e| DagError::ExecutionFailed {
        node_id: node_id.to_string(),
        reason: format!("failed to canonicalize output directory: {e}"),
    })?;

    // Verify every intermediate parent component BEFORE creating subdirectories so a planted
    // symlink directory cannot redirect `create_dir` outside `canon_out`.
    let mut cur = canon_out.clone();
    let dir_segments = &segments[..segments.len().saturating_sub(1)];
    for &dir_seg in dir_segments {
        cur.push(dir_seg);
        match std::fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(DagError::ExecutionFailed {
                        node_id: node_id.to_string(),
                        reason: format!(
                            "refusing to traverse symlink directory component '{dir_seg}' in output path '{rel_path}'"
                        ),
                    });
                }
                if !meta.is_dir() {
                    return Err(DagError::ExecutionFailed {
                        node_id: node_id.to_string(),
                        reason: format!(
                            "output path parent component '{dir_seg}' in '{rel_path}' is not a directory"
                        ),
                    });
                }
                let canon_cur =
                    std::fs::canonicalize(&cur).map_err(|e| DagError::ExecutionFailed {
                        node_id: node_id.to_string(),
                        reason: format!("failed to canonicalize output parent directory: {e}"),
                    })?;
                if !canon_cur.starts_with(&canon_out) {
                    return Err(DagError::ExecutionFailed {
                        node_id: node_id.to_string(),
                        reason: format!("output path '{rel_path}' escapes output directory"),
                    });
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                std::fs::create_dir(&cur).map_err(|ce| DagError::ExecutionFailed {
                    node_id: node_id.to_string(),
                    reason: format!(
                        "failed to create output directory component '{dir_seg}': {ce}"
                    ),
                })?;
                let canon_cur =
                    std::fs::canonicalize(&cur).map_err(|ce| DagError::ExecutionFailed {
                        node_id: node_id.to_string(),
                        reason: format!("failed to canonicalize created output directory: {ce}"),
                    })?;
                if !canon_cur.starts_with(&canon_out) {
                    return Err(DagError::ExecutionFailed {
                        node_id: node_id.to_string(),
                        reason: format!("output path '{rel_path}' escapes output directory"),
                    });
                }
            }
            Err(e) => {
                return Err(DagError::ExecutionFailed {
                    node_id: node_id.to_string(),
                    reason: format!("failed to inspect output parent component '{dir_seg}': {e}"),
                });
            }
        }
    }

    // Reject any symlink at the final file component before writing.
    let Some(&file_seg) = segments.last() else {
        return Err(DagError::ExecutionFailed {
            node_id: node_id.to_string(),
            reason: format!("invalid empty output path '{rel_path}'"),
        });
    };
    let target = cur.join(file_seg);
    match std::fs::symlink_metadata(&target) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(DagError::ExecutionFailed {
                    node_id: node_id.to_string(),
                    reason: format!(
                        "refusing to write through symlink at output path '{rel_path}'"
                    ),
                });
            }
            if meta.is_dir() {
                return Err(DagError::ExecutionFailed {
                    node_id: node_id.to_string(),
                    reason: format!("output path '{rel_path}' is a directory"),
                });
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(DagError::ExecutionFailed {
                node_id: node_id.to_string(),
                reason: format!("failed to inspect output target '{rel_path}': {e}"),
            });
        }
    }

    std::fs::write(&target, content).map_err(|e| DagError::ExecutionFailed {
        node_id: node_id.to_string(),
        reason: format!("failed to write artifact '{rel_path}': {e}"),
    })?;
    Ok(rel_path.to_string())
}

fn push_unique_warning(warnings: &mut Vec<String>, msg: String) {
    if !warnings.contains(&msg) {
        warnings.push(msg);
    }
}

fn format_cache_bypass_warning(rel_path: &str, reason: &str) -> String {
    let detail = match reason {
        "invalid" => "dataset path is invalid or escapes data_root",
        "missing_root" => "data_root directory does not exist or cannot be canonicalized",
        "missing_target" => "dataset path does not exist",
        "unreadable" => "dataset path cannot be canonicalized or read",
        "escaped" => "dataset path escapes sandboxed data_root",
        "file_unreadable" => "dataset file is unreadable",
        "dir_unreadable" => "dataset directory is unreadable",
        "unreadable_dir_entry" => "dataset directory contains an unreadable entry",
        "entry_stat_failed" => "failed to stat a dataset directory entry",
        "dangling_symlink" => "dataset contains a dangling symlink",
        "escaping_symlink" => "dataset contains a symlink escaping data_root",
        "symlink_target_unreadable" => "dataset symlink target is unreadable",
        "symlink_cycle" => "dataset contains a symlink directory cycle",
        "dir_canonicalize_failed" => "failed to canonicalize a subdirectory",
        "dir_cycle" => "dataset contains a directory cycle",
        "max_depth_exceeded" => "dataset directory nesting exceeds MAX_FINGERPRINT_DEPTH",
        "max_files_exceeded" => "dataset file count exceeds MAX_FINGERPRINT_FILES",
        "special_file" => "dataset contains a special (non-regular) file",
        "special_target" => "dataset path is neither a regular file nor a directory",
        _ => reason,
    };
    format!("DAG cache bypassed for '{rel_path}': {detail} ({reason})")
}

/// Fingerprint a sandboxed `data_root` path, returning `true` when the fingerprint covers
/// every file's actual contents (including in-sandbox symlink targets) and `false` when caching
/// must be bypassed (escaping/dangling/cyclic symlink, unreadable entry, depth >
/// `MAX_FINGERPRINT_DEPTH`, or file count > `MAX_FINGERPRINT_FILES`; Round 2 `B1` & `S1`).
fn fingerprint_sandboxed_data_path(
    root: &Path,
    rel_path: &str,
    out: &mut String,
    warnings: &mut Vec<String>,
) -> bool {
    if validate_safe_relative_path("<fingerprint>", "dataset_path", rel_path).is_err() {
        out.push_str("disk=invalid;uncacheable=1;");
        push_unique_warning(warnings, format_cache_bypass_warning(rel_path, "invalid"));
        return false;
    }
    let Ok(canon_root) = std::fs::canonicalize(root) else {
        out.push_str("disk=missing_root;uncacheable=1;");
        push_unique_warning(
            warnings,
            format_cache_bypass_warning(rel_path, "missing_root"),
        );
        return false;
    };
    let joined = canon_root.join(rel_path);
    if !joined.exists() {
        out.push_str("disk=missing_target;uncacheable=1;");
        push_unique_warning(
            warnings,
            format_cache_bypass_warning(rel_path, "missing_target"),
        );
        return false;
    }
    let Ok(canon_target) = std::fs::canonicalize(&joined) else {
        out.push_str("disk=unreadable;uncacheable=1;");
        push_unique_warning(
            warnings,
            format_cache_bypass_warning(rel_path, "unreadable"),
        );
        return false;
    };
    if !canon_target.starts_with(&canon_root) {
        out.push_str("disk=escaped;uncacheable=1;");
        push_unique_warning(warnings, format_cache_bypass_warning(rel_path, "escaped"));
        return false;
    }
    if canon_target.is_file() {
        match std::fs::read(&canon_target) {
            Ok(bytes) => {
                out.push_str("disk_file=");
                out.push_str(rel_path);
                out.push(':');
                out.push_str(&bytes.len().to_string());
                out.push(':');
                out.push_str(&sha256_hex(&bytes));
                out.push(';');
                true
            }
            Err(_) => {
                out.push_str("disk_file_unreadable=1;uncacheable=1;");
                push_unique_warning(
                    warnings,
                    format_cache_bypass_warning(rel_path, "file_unreadable"),
                );
                false
            }
        }
    } else if canon_target.is_dir() {
        let mut files: Vec<(String, PathBuf, u64)> = Vec::new();
        let mut visited_dirs: BTreeSet<PathBuf> = BTreeSet::new();
        visited_dirs.insert(canon_target.clone());
        let mut dir_stack: Vec<(PathBuf, PathBuf, usize)> =
            vec![(canon_target.clone(), PathBuf::new(), 0)];
        let mut cacheable = true;
        let mut uncacheable_reason: Option<&'static str> = None;

        while let Some((dir, rel_dir, depth)) = dir_stack.pop() {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                cacheable = false;
                uncacheable_reason = Some("dir_unreadable");
                break;
            };
            let mut batch: Vec<PathBuf> = Vec::new();
            for entry in entries {
                match entry {
                    Ok(e) => batch.push(e.path()),
                    Err(_) => {
                        cacheable = false;
                        uncacheable_reason = Some("unreadable_dir_entry");
                        break;
                    }
                }
            }
            if !cacheable {
                break;
            }
            batch.sort();
            for p in batch {
                let Some(fname) = p.file_name() else {
                    continue;
                };
                let rel_path_buf = rel_dir.join(fname);
                let rel_name = rel_path_buf.to_string_lossy().replace('\\', "/");
                let Ok(meta) = std::fs::symlink_metadata(&p) else {
                    cacheable = false;
                    uncacheable_reason = Some("entry_stat_failed");
                    break;
                };
                if meta.file_type().is_symlink() {
                    // B1: resolve in-sandbox symlink target and hash its actual contents.
                    let Ok(canon_entry) = std::fs::canonicalize(&p) else {
                        cacheable = false;
                        uncacheable_reason = Some("dangling_symlink");
                        break;
                    };
                    if !canon_entry.starts_with(&canon_root) {
                        cacheable = false;
                        uncacheable_reason = Some("escaping_symlink");
                        break;
                    }
                    let Ok(tgt_meta) = std::fs::metadata(&canon_entry) else {
                        cacheable = false;
                        uncacheable_reason = Some("symlink_target_unreadable");
                        break;
                    };
                    if tgt_meta.is_dir() {
                        if !visited_dirs.insert(canon_entry.clone()) {
                            cacheable = false;
                            uncacheable_reason = Some("symlink_cycle");
                            break;
                        }
                        if depth >= MAX_FINGERPRINT_DEPTH {
                            cacheable = false;
                            uncacheable_reason = Some("max_depth_exceeded");
                            break;
                        }
                        dir_stack.push((canon_entry, rel_path_buf, depth + 1));
                    } else if tgt_meta.is_file() {
                        if files.len() >= MAX_FINGERPRINT_FILES {
                            cacheable = false;
                            uncacheable_reason = Some("max_files_exceeded");
                            break;
                        }
                        files.push((rel_name, canon_entry, tgt_meta.len()));
                    } else {
                        cacheable = false;
                        uncacheable_reason = Some("special_file");
                        break;
                    }
                } else if meta.is_dir() {
                    let Ok(canon_dir) = std::fs::canonicalize(&p) else {
                        cacheable = false;
                        uncacheable_reason = Some("dir_canonicalize_failed");
                        break;
                    };
                    if !visited_dirs.insert(canon_dir.clone()) {
                        cacheable = false;
                        uncacheable_reason = Some("dir_cycle");
                        break;
                    }
                    if depth >= MAX_FINGERPRINT_DEPTH {
                        cacheable = false;
                        uncacheable_reason = Some("max_depth_exceeded");
                        break;
                    }
                    dir_stack.push((canon_dir, rel_path_buf, depth + 1));
                } else if meta.is_file() {
                    if files.len() >= MAX_FINGERPRINT_FILES {
                        cacheable = false;
                        uncacheable_reason = Some("max_files_exceeded");
                        break;
                    }
                    files.push((rel_name, p, meta.len()));
                } else {
                    cacheable = false;
                    uncacheable_reason = Some("special_file");
                    break;
                }
            }
            if !cacheable {
                break;
            }
        }

        if !cacheable {
            let reason = uncacheable_reason.unwrap_or("unknown");
            out.push_str("uncacheable=");
            out.push_str(reason);
            out.push(';');
            push_unique_warning(warnings, format_cache_bypass_warning(rel_path, reason));
            return false;
        }

        files.sort_by(|a, b| a.0.cmp(&b.0));
        out.push_str(&format!("disk_dir_count={};disk_dir=[", files.len()));
        for (idx, (rel_name, fpath, fsize)) in files.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            match std::fs::read(fpath) {
                Ok(bytes) => {
                    out.push_str(rel_name);
                    out.push(':');
                    out.push_str(&fsize.to_string());
                    out.push(':');
                    out.push_str(&sha256_hex(&bytes));
                }
                Err(_) => {
                    out.push_str("uncacheable=file_unreadable];");
                    push_unique_warning(
                        warnings,
                        format_cache_bypass_warning(rel_path, "file_unreadable"),
                    );
                    return false;
                }
            }
        }
        out.push_str("];");
        true
    } else {
        out.push_str("disk=special_target;uncacheable=1;");
        push_unique_warning(
            warnings,
            format_cache_bypass_warning(rel_path, "special_target"),
        );
        false
    }
}

/// Compute `(input_fingerprint, cacheable, bypass_warnings)` over all real execution inputs and options.
pub fn compute_real_input_fingerprint_with_warnings(
    manifest: &DagManifest,
    opts: &DagRunOptions,
) -> (String, bool, Vec<String>) {
    let mut material = String::new();
    let mut cacheable = true;
    let mut warnings: Vec<String> = Vec::new();
    material.push_str("ferric-dag-input-fp-v3\ndag_cache_sem=v2\n");
    material.push_str(if opts.use_demo_fixture {
        "use_demo=1;"
    } else {
        "use_demo=0;"
    });
    material.push_str(if opts.allow_simulation_demo {
        "allow_sim=1;"
    } else {
        "allow_sim=0;"
    });
    material.push_str(&format!("seed={};", opts.seed));
    material.push_str(&format!("max_runs={:?};", opts.max_runs));
    material.push_str(&format!("max_steps={:?};", opts.max_steps_per_system));

    for (tag, opt) in [
        ("star", opts.star_text.as_deref()),
        ("peaks", opts.peaks_tsv.as_deref()),
        ("nef", opts.nef_text.as_deref()),
        ("seq", opts.sequence.as_deref()),
    ] {
        if let Some(txt) = opt.filter(|s| !s.trim().is_empty()) {
            material.push_str(tag);
            material.push('=');
            material.push_str(&sha256_hex(txt.as_bytes()));
            material.push(';');
        } else {
            material.push_str(tag);
            material.push_str("=none;");
        }
    }

    if let Some(root) = opts.data_root.as_deref() {
        let mut ds_paths: BTreeSet<&str> = BTreeSet::new();
        for node in &manifest.nodes {
            if node.kind == NodeKind::IngestBrukerVarian {
                if let Some(ds) = node.params.get("dataset_path").and_then(|v| v.as_str()) {
                    ds_paths.insert(ds);
                }
            }
        }
        for ds in ds_paths {
            if !fingerprint_sandboxed_data_path(root, ds, &mut material, &mut warnings) {
                cacheable = false;
            }
        }
    }

    (sha256_hex(material.as_bytes()), cacheable, warnings)
}

/// Compute `(input_fingerprint, cacheable)` over all real execution inputs and options.
///
/// When `cacheable` is `false` (e.g., dataset directory exceeds [`MAX_FINGERPRINT_FILES`] or
/// [`MAX_FINGERPRINT_DEPTH`], or contains escaping/dangling/cyclic symlinks or unreadable entries),
/// callers MUST bypass both cache lookup and cache insertion rather than trusting a partial hash.
pub fn compute_real_input_fingerprint_checked(
    manifest: &DagManifest,
    opts: &DagRunOptions,
) -> (String, bool) {
    let (fp, cacheable, _warnings) = compute_real_input_fingerprint_with_warnings(manifest, opts);
    (fp, cacheable)
}

/// Compute a deterministic SHA-256 fingerprint over all real execution inputs and options
/// (`star_text`, `peaks_tsv`, `nef_text`, `sequence`, sandboxed `data_root` files including
/// in-sandbox symlink target contents, demo flags, PRNG `seed`, `max_runs`, `max_steps_per_system`).
pub fn compute_real_input_fingerprint(manifest: &DagManifest, opts: &DagRunOptions) -> String {
    compute_real_input_fingerprint_checked(manifest, opts).0
}

struct DagRealRuntime {
    reference: Option<Reference>,
    sequence: Vec<String>,
    seq_ids: Vec<i32>,
    peaks: Vec<Peak>,
    peaks_from_measured_input: bool,
    spectrum_2d: Option<Spectrum2D>,
    raw_fid_2d_dir: Option<String>,
    pred_ref: Option<Reference>,
    confidence: BTreeMap<usize, f64>,
    n_spin_systems: usize,
    n_assigned: usize,
    n_high_confidence: usize,
    solver_score: Option<f64>,
    metabolomics_cohort: Option<Vec<CohortSample1D>>,
    metabolomics_study: Option<MetabolomicsStudyResult>,
    is_simulation_demo: bool,
    source_tag: String,
    artifacts: BTreeMap<String, String>,
    written_files: Vec<String>,
    nef_text: Option<String>,
    report_html: Option<String>,
    metrics_json: Option<serde_json::Value>,
    warnings: Vec<String>,
}

impl DagRealRuntime {
    fn new() -> Self {
        Self {
            reference: None,
            sequence: Vec::new(),
            seq_ids: Vec::new(),
            peaks: Vec::new(),
            peaks_from_measured_input: false,
            spectrum_2d: None,
            raw_fid_2d_dir: None,
            pred_ref: None,
            confidence: BTreeMap::new(),
            n_spin_systems: 0,
            n_assigned: 0,
            n_high_confidence: 0,
            solver_score: None,
            metabolomics_cohort: None,
            metabolomics_study: None,
            is_simulation_demo: false,
            source_tag: String::new(),
            artifacts: BTreeMap::new(),
            written_files: Vec::new(),
            nef_text: None,
            report_html: None,
            metrics_json: None,
            warnings: Vec::new(),
        }
    }

    fn apply_cached_payload(
        &mut self,
        node_id: &str,
        payload: CachedStagePayload,
        opts: &DagRunOptions,
    ) -> Result<(), DagError> {
        match payload {
            CachedStagePayload::Ingest {
                source_tag,
                is_simulation_demo,
                peaks_from_measured_input,
                reference,
                sequence,
                seq_ids,
                peaks,
                spectrum_2d,
                raw_fid_2d_dir,
                metabolomics_cohort,
            } => {
                self.source_tag = source_tag;
                self.is_simulation_demo = is_simulation_demo;
                self.peaks_from_measured_input = peaks_from_measured_input;
                self.reference = reference.map(Reference::from);
                self.sequence = sequence;
                self.seq_ids = seq_ids;
                self.peaks = peaks.into_iter().map(Peak::from).collect();
                self.spectrum_2d = match spectrum_2d {
                    Some(cs) => {
                        let spec = cs
                            .into_spectrum()
                            .ok_or_else(|| DagError::ExecutionFailed {
                                node_id: node_id.to_string(),
                                reason: "corrupted cached 2D spectrum payload".to_string(),
                            })?;
                        Some(spec)
                    }
                    None => None,
                };
                self.raw_fid_2d_dir = raw_fid_2d_dir;
                self.metabolomics_cohort = metabolomics_cohort;
            }
            CachedStagePayload::Process {
                is_simulation_demo,
                peaks,
                spectrum_2d,
                metabolomics_cohort,
            } => {
                self.is_simulation_demo = self.is_simulation_demo || is_simulation_demo;
                self.peaks = peaks.into_iter().map(Peak::from).collect();
                self.spectrum_2d = match spectrum_2d {
                    Some(cs) => {
                        let spec = cs
                            .into_spectrum()
                            .ok_or_else(|| DagError::ExecutionFailed {
                                node_id: node_id.to_string(),
                                reason: "corrupted cached 2D spectrum payload".to_string(),
                            })?;
                        Some(spec)
                    }
                    None => None,
                };
                if metabolomics_cohort.is_some() {
                    self.metabolomics_cohort = metabolomics_cohort;
                }
            }
            CachedStagePayload::PeakPick {
                is_simulation_demo,
                peaks,
            } => {
                self.is_simulation_demo = self.is_simulation_demo || is_simulation_demo;
                self.peaks = peaks.into_iter().map(Peak::from).collect();
            }
            CachedStagePayload::BackboneAssign {
                is_simulation_demo,
                pred_ref,
                confidence,
                n_spin_systems,
                n_assigned,
                n_high_confidence,
                solver_score,
                metrics_json,
            } => {
                self.is_simulation_demo = self.is_simulation_demo || is_simulation_demo;
                self.pred_ref = pred_ref.map(Reference::from);
                self.confidence = confidence.into_iter().collect();
                self.n_spin_systems = n_spin_systems;
                self.n_assigned = n_assigned;
                self.n_high_confidence = n_high_confidence;
                self.solver_score = solver_score;
                self.metrics_json = metrics_json;
            }
            CachedStagePayload::Metabolomics {
                is_simulation_demo,
                metabolomics_study,
                metrics_json,
            } => {
                self.is_simulation_demo = self.is_simulation_demo || is_simulation_demo;
                self.metabolomics_study = metabolomics_study.map(|b| *b);
                self.metrics_json = metrics_json;
            }
            CachedStagePayload::Export {
                is_simulation_demo,
                artifacts,
                exported_files,
                nef_text,
                report_html,
            } => {
                self.is_simulation_demo = self.is_simulation_demo || is_simulation_demo;
                for (k, v) in artifacts {
                    self.artifacts.insert(k, v);
                }
                if nef_text.is_some() {
                    self.nef_text = nef_text;
                }
                if report_html.is_some() {
                    self.report_html = report_html;
                }
                if let Some(out_dir) = opts.output_dir.as_deref() {
                    for (rel_path, content) in &exported_files {
                        let written = write_safe_output_file(node_id, out_dir, rel_path, content)?;
                        self.written_files.push(written);
                    }
                }
            }
        }
        Ok(())
    }

    fn parse_sequence_text(raw: &str) -> Result<(Vec<String>, Vec<i32>), String> {
        crate::sequence::parse_sequence_text(raw, 1)
    }

    fn resolve_sandboxed_input_path(
        node_id: &str,
        data_root: &Path,
        rel_path: &str,
    ) -> Result<Option<PathBuf>, DagError> {
        validate_safe_relative_path(node_id, "dataset_path", rel_path)?;
        let Ok(canon_root) = std::fs::canonicalize(data_root) else {
            return Ok(None);
        };
        let joined = canon_root.join(rel_path);
        if !joined.exists() {
            return Ok(None);
        }
        let canon_target =
            std::fs::canonicalize(&joined).map_err(|e| DagError::ExecutionFailed {
                node_id: node_id.to_string(),
                reason: format!("failed to canonicalize dataset path '{rel_path}': {e}"),
            })?;
        if !canon_target.starts_with(&canon_root) {
            return Err(DagError::ExecutionFailed {
                node_id: node_id.to_string(),
                reason: format!("dataset path '{rel_path}' escapes sandboxed data_root"),
            });
        }
        Ok(Some(canon_target))
    }

    fn load_inputs_if_needed(
        &mut self,
        node_id: &str,
        dataset_path: Option<&str>,
        is_metabolomics: bool,
        opts: &DagRunOptions,
    ) -> Result<String, DagError> {
        if !self.source_tag.is_empty() {
            return Ok(self.source_tag.clone());
        }

        let mut loaded_parts = Vec::new();

        // 1. Optional sandboxed disk dataset_path under `opts.data_root`
        if let (Some(root), Some(rel)) = (opts.data_root.as_deref(), dataset_path) {
            if let Some(path) = Self::resolve_sandboxed_input_path(node_id, root, rel)? {
                if path.is_file() {
                    let ext = path
                        .extension()
                        .and_then(|s| s.to_str())
                        .map(str::to_ascii_lowercase)
                        .unwrap_or_default();
                    if ext == "ft2" || ext == "pipe" {
                        let spec =
                            read_nmrpipe_2d(&path).map_err(|e| DagError::ExecutionFailed {
                                node_id: node_id.to_string(),
                                reason: format!("invalid NMRPipe 2D spectrum '{rel}': {e}"),
                            })?;
                        loaded_parts.push(format!(
                            "file_nmrpipe_2d({}) grid={}x{}",
                            rel, spec.axis_x.size, spec.axis_y.size
                        ));
                        self.spectrum_2d = Some(spec);
                    } else if ext == "ucsf" {
                        let spec = read_ucsf_2d(&path).map_err(|e| DagError::ExecutionFailed {
                            node_id: node_id.to_string(),
                            reason: format!("invalid UCSF 2D spectrum '{rel}': {e}"),
                        })?;
                        loaded_parts.push(format!(
                            "file_ucsf_2d({}) grid={}x{}",
                            rel, spec.axis_x.size, spec.axis_y.size
                        ));
                        self.spectrum_2d = Some(spec);
                    } else {
                        let text = std::fs::read_to_string(&path).map_err(|e| {
                            DagError::ExecutionFailed {
                                node_id: node_id.to_string(),
                                reason: format!("failed to read '{}': {e}", path.display()),
                            }
                        })?;
                        if ext == "str" || text.contains("_Atom_chem_shift.") {
                            let r = read_star_str(&text, None).map_err(|e| {
                                DagError::ExecutionFailed {
                                    node_id: node_id.to_string(),
                                    reason: format!("invalid NMR-STAR file '{rel}': {e}"),
                                }
                            })?;
                            self.sequence = r.sequence.clone();
                            self.seq_ids = r.seq_ids.clone();
                            loaded_parts.push(format!(
                                "file_star({}) residues={} shifts={}",
                                rel,
                                r.sequence.len(),
                                r.shifts.len()
                            ));
                            self.reference = Some(r);
                        } else if ext == "nef" || text.contains("data_nef_") {
                            let doc =
                                read_nef_str(&text).map_err(|e| DagError::ExecutionFailed {
                                    node_id: node_id.to_string(),
                                    reason: format!("invalid NEF file '{rel}': {e}"),
                                })?;
                            let r = doc.to_reference().map_err(|e| DagError::ExecutionFailed {
                                node_id: node_id.to_string(),
                                reason: format!(
                                    "failed to extract reference from NEF '{rel}': {e}"
                                ),
                            })?;
                            self.sequence = r.sequence.clone();
                            self.seq_ids = r.seq_ids.clone();
                            let nef_pks = doc.to_peaks();
                            if !nef_pks.is_empty() {
                                self.peaks = nef_pks;
                                self.peaks_from_measured_input = true;
                            }
                            loaded_parts.push(format!(
                                "file_nef({}) residues={} peaks={}",
                                rel,
                                r.sequence.len(),
                                self.peaks.len()
                            ));
                            self.reference = Some(r);
                        } else if ext == "tsv" {
                            let pks =
                                read_peaks_str(&text).map_err(|e| DagError::ExecutionFailed {
                                    node_id: node_id.to_string(),
                                    reason: format!("invalid peaks TSV '{rel}': {e}"),
                                })?;
                            loaded_parts.push(format!("file_peaks({}) count={}", rel, pks.len()));
                            self.peaks = pks;
                            self.peaks_from_measured_input = !self.peaks.is_empty();
                        }
                    }
                } else if path.is_dir() {
                    // Check for Bruker processed 2D pdata or raw 2D FID directories first.
                    let pdata1 = path.join("pdata").join("1");
                    if path.join("2rr").is_file() && path.join("procs").is_file() {
                        let spec =
                            read_bruker_pdata_2d(&path).map_err(|e| DagError::ExecutionFailed {
                                node_id: node_id.to_string(),
                                reason: format!("invalid Bruker 2D pdata '{rel}': {e}"),
                            })?;
                        loaded_parts.push(format!(
                            "dir_bruker_2d({}) grid={}x{}",
                            rel, spec.axis_x.size, spec.axis_y.size
                        ));
                        self.spectrum_2d = Some(spec);
                    } else if pdata1.join("2rr").is_file() && pdata1.join("procs").is_file() {
                        let spec = read_bruker_pdata_2d(&pdata1).map_err(|e| {
                            DagError::ExecutionFailed {
                                node_id: node_id.to_string(),
                                reason: format!("invalid Bruker 2D pdata/1 '{rel}': {e}"),
                            }
                        })?;
                        loaded_parts.push(format!(
                            "dir_bruker_pdata_2d({}) grid={}x{}",
                            rel, spec.axis_x.size, spec.axis_y.size
                        ));
                        self.spectrum_2d = Some(spec);
                    } else if (path.join("ser").is_file()
                        && path.join("acqus").is_file()
                        && path.join("acqu2s").is_file())
                        || (path.join("fid").is_file() && path.join("procpar").is_file())
                    {
                        self.raw_fid_2d_dir = Some(path.to_string_lossy().into_owned());
                        loaded_parts.push(format!("dir_raw_fid_2d({rel})"));
                    }

                    // Also scan known NMR-STAR / NEF / TSV / 2D spectrum files inside the directory.
                    if let Ok(entries) = std::fs::read_dir(&path) {
                        let mut paths: Vec<PathBuf> = Vec::new();
                        for entry in entries {
                            match entry {
                                Ok(e) => paths.push(e.path()),
                                Err(e) => {
                                    return Err(DagError::ExecutionFailed {
                                        node_id: node_id.to_string(),
                                        reason: format!(
                                            "unreadable directory entry while scanning dataset '{rel}': {e}"
                                        ),
                                    });
                                }
                            }
                        }
                        paths.sort();
                        for fpath in paths {
                            if !fpath.is_file() {
                                continue;
                            }
                            let ext = fpath
                                .extension()
                                .and_then(|s| s.to_str())
                                .map(str::to_ascii_lowercase)
                                .unwrap_or_default();
                            if (ext == "ft2" || ext == "pipe") && self.spectrum_2d.is_none() {
                                if let Ok(spec) = read_nmrpipe_2d(&fpath) {
                                    loaded_parts.push(format!(
                                        "dir_nmrpipe_2d grid={}x{}",
                                        spec.axis_x.size, spec.axis_y.size
                                    ));
                                    self.spectrum_2d = Some(spec);
                                }
                            } else if ext == "ucsf" && self.spectrum_2d.is_none() {
                                if let Ok(spec) = read_ucsf_2d(&fpath) {
                                    loaded_parts.push(format!(
                                        "dir_ucsf_2d grid={}x{}",
                                        spec.axis_x.size, spec.axis_y.size
                                    ));
                                    self.spectrum_2d = Some(spec);
                                }
                            } else if ext == "str" && self.reference.is_none() {
                                if let Ok(txt) = std::fs::read_to_string(&fpath) {
                                    if let Ok(r) = read_star_str(&txt, None) {
                                        self.sequence = r.sequence.clone();
                                        self.seq_ids = r.seq_ids.clone();
                                        loaded_parts.push(format!(
                                            "dir_star residues={} shifts={}",
                                            r.sequence.len(),
                                            r.shifts.len()
                                        ));
                                        self.reference = Some(r);
                                    }
                                }
                            } else if ext == "tsv" && self.peaks.is_empty() {
                                if let Ok(txt) = std::fs::read_to_string(&fpath) {
                                    if let Ok(pks) = read_peaks_str(&txt) {
                                        loaded_parts.push(format!("dir_peaks count={}", pks.len()));
                                        self.peaks_from_measured_input = !pks.is_empty();
                                        self.peaks = pks;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. Explicit inline payloads (`star_text`, `nef_text`, `peaks_tsv`, `sequence`)
        if let Some(star_txt) = opts.star_text.as_deref().filter(|s| !s.trim().is_empty()) {
            let r = read_star_str(star_txt, None).map_err(|e| DagError::ExecutionFailed {
                node_id: node_id.to_string(),
                reason: format!("invalid inline NMR-STAR input: {e}"),
            })?;
            self.sequence = r.sequence.clone();
            self.seq_ids = r.seq_ids.clone();
            loaded_parts.push(format!(
                "inline_star residues={} shifts={}",
                r.sequence.len(),
                r.shifts.len()
            ));
            self.reference = Some(r);
        }
        if let Some(nef_txt) = opts.nef_text.as_deref().filter(|s| !s.trim().is_empty()) {
            let doc = read_nef_str(nef_txt).map_err(|e| DagError::ExecutionFailed {
                node_id: node_id.to_string(),
                reason: format!("invalid inline NEF input: {e}"),
            })?;
            let r = doc.to_reference().map_err(|e| DagError::ExecutionFailed {
                node_id: node_id.to_string(),
                reason: format!("failed to extract reference from inline NEF: {e}"),
            })?;
            if self.sequence.is_empty() {
                self.sequence = r.sequence.clone();
                self.seq_ids = r.seq_ids.clone();
            }
            if self.reference.is_none() {
                self.reference = Some(r);
            }
            let nef_peaks = doc.to_peaks();
            if !nef_peaks.is_empty() && self.peaks.is_empty() {
                self.peaks = nef_peaks;
                self.peaks_from_measured_input = true;
            }
            loaded_parts.push(format!("inline_nef peaks={}", self.peaks.len()));
        }
        if let Some(tsv) = opts.peaks_tsv.as_deref().filter(|s| !s.trim().is_empty()) {
            let pks = read_peaks_str(tsv).map_err(|e| DagError::ExecutionFailed {
                node_id: node_id.to_string(),
                reason: format!("invalid inline peaks TSV: {e}"),
            })?;
            loaded_parts.push(format!("inline_peaks count={}", pks.len()));
            self.peaks_from_measured_input = !pks.is_empty();
            self.peaks = pks;
        }
        if let Some(seq_txt) = opts.sequence.as_deref().filter(|s| !s.trim().is_empty()) {
            let (seq, sids) =
                Self::parse_sequence_text(seq_txt).map_err(|e| DagError::ExecutionFailed {
                    node_id: node_id.to_string(),
                    reason: format!("invalid inline sequence: {e}"),
                })?;
            loaded_parts.push(format!("inline_seq residues={}", seq.len()));
            self.sequence = seq;
            self.seq_ids = sids;
        }

        // 3. Explicit synthetic demo fixture fallback ONLY when `use_demo_fixture` or
        //    `allow_simulation_demo` is enabled and no explicit data was supplied.
        if loaded_parts.is_empty() && (opts.use_demo_fixture || opts.allow_simulation_demo) {
            if is_metabolomics {
                let cohort = generate_demo_biofluid_cohort(opts.seed);
                self.is_simulation_demo = true;
                loaded_parts.push(format!(
                    "demo_fixture_metabolomics samples={} {SIMULATION_DEMO_PROVENANCE_TAG}",
                    cohort.len()
                ));
                self.metabolomics_cohort = Some(cohort);
            } else {
                let r = read_star_str(EMBEDDED_DAG_DEMO_UBIQUITIN_STAR, None).map_err(|e| {
                    DagError::ExecutionFailed {
                        node_id: node_id.to_string(),
                        reason: format!("failed to load embedded demo ubiquitin fixture: {e}"),
                    }
                })?;
                self.sequence = r.sequence.clone();
                self.seq_ids = r.seq_ids.clone();
                self.is_simulation_demo = true;
                loaded_parts.push(format!(
                    "demo_fixture_ubiquitin residues={} shifts={} {SIMULATION_DEMO_PROVENANCE_TAG}",
                    r.sequence.len(),
                    r.shifts.len()
                ));
                self.reference = Some(r);
            }
        }

        if loaded_parts.is_empty() {
            let ds = dataset_path.unwrap_or("<unspecified>");
            return Err(DagError::ExecutionFailed {
                node_id: node_id.to_string(),
                reason: format!(
                    "no input dataset available for '{ds}'; supply peaks_tsv/nef_text + sequence, --data-dir containing real spectra/FIDs, --demo (allow_simulation_demo=true), or --dry-run"
                ),
            });
        }

        self.source_tag = loaded_parts.join("; ");
        Ok(self.source_tag.clone())
    }

    fn execute_stage(
        &mut self,
        manifest: &DagManifest,
        node: &CompiledDagNode,
        is_metabolomics_pipeline: bool,
        ingest_dataset_path: Option<&str>,
        opts: &DagRunOptions,
    ) -> Result<(String, CachedStagePayload), DagError> {
        match node.kind {
            NodeKind::IngestBrukerVarian => {
                let ds = node.params.get("dataset_path").and_then(|v| v.as_str());
                let info = self.load_inputs_if_needed(&node.id, ds, is_metabolomics_pipeline, opts)?;
                let vendor = node
                    .params
                    .get("vendor")
                    .and_then(|v| v.as_str())
                    .unwrap_or("bruker");
                let summary = format!("ingest vendor={vendor} {info}");
                let payload = CachedStagePayload::Ingest {
                    source_tag: self.source_tag.clone(),
                    is_simulation_demo: self.is_simulation_demo,
                    peaks_from_measured_input: self.peaks_from_measured_input,
                    reference: self.reference.as_ref().map(CachedReference::from),
                    sequence: self.sequence.clone(),
                    seq_ids: self.seq_ids.clone(),
                    peaks: self.peaks.iter().map(CachedPeak::from).collect(),
                    spectrum_2d: self
                        .spectrum_2d
                        .as_ref()
                        .map(CachedSpectrum2D::from_spectrum),
                    raw_fid_2d_dir: self.raw_fid_2d_dir.clone(),
                    metabolomics_cohort: self.metabolomics_cohort.clone(),
                };
                Ok((summary, payload))
            }
            NodeKind::ProcessFidNus => {
                self.load_inputs_if_needed(
                    &node.id,
                    ingest_dataset_path,
                    is_metabolomics_pipeline,
                    opts,
                )?;
                let nus = node
                    .params
                    .get("nus_method")
                    .and_then(|v| v.as_str())
                    .unwrap_or("ist");
                let zf = node
                    .params
                    .get("zero_fill_factor")
                    .and_then(json_as_exact_u64)
                    .unwrap_or(2);

                let summary = if let Some(ref cohort) = self.metabolomics_cohort {
                    let cfg = MetabolomicsPipelineConfig::default();
                    let (grid, masked, _, _, _) = preprocess_cohort_1d(cohort, &cfg);
                    let active_pts = masked.iter().filter(|&&m| !m).count();
                    let base = format!(
                        "process_1d_cohort samples={} grid_pts={} active_pts={} zf={zf}",
                        cohort.len(),
                        grid.len(),
                        active_pts
                    );
                    if self.is_simulation_demo {
                        format!("{base} {SIMULATION_DEMO_PROVENANCE_TAG}")
                    } else {
                        base
                    }
                } else if let Some(ref fid_dir) = self.raw_fid_2d_dir {
                    let (spec, _) =
                        process_fid_dir_2d(fid_dir, false, false).map_err(|e| {
                            DagError::ExecutionFailed {
                                node_id: node.id.clone(),
                                reason: format!("2D FID processing failed for '{fid_dir}': {e}"),
                            }
                        })?;
                    let summary = format!(
                        "process_raw_fid_2d grid={}x{} nus={nus} zf={zf}",
                        spec.axis_x.size, spec.axis_y.size
                    );
                    self.spectrum_2d = Some(spec);
                    summary
                } else if let Some(ref spec) = self.spectrum_2d {
                    format!(
                        "process_2d_spectrum grid={}x{} measured_peaks={} nus={nus} zf={zf}",
                        spec.axis_x.size,
                        spec.axis_y.size,
                        self.peaks.len()
                    )
                } else if self.peaks_from_measured_input && !self.peaks.is_empty() {
                    format!(
                        "process_passthrough measured_peaks={} nus={nus} zf={zf}",
                        self.peaks.len()
                    )
                } else if opts.allow_simulation_demo {
                    let Some(ref ref_data) = self.reference else {
                        return Err(DagError::ExecutionFailed {
                            node_id: node.id.clone(),
                            reason: "ProcessFidNus with allow_simulation_demo=true requires reference shifts to synthesize demo spectra".to_string(),
                        });
                    };
                    let (sim_peaks, _) = simulate(
                        ref_data,
                        &SimConfig {
                            seed: opts.seed,
                            ..SimConfig::default()
                        },
                    );
                    let rcfg = SpectrumRenderConfig {
                        nx_h: 256,
                        ny_n: 128,
                        seed: opts.seed,
                        ..SpectrumRenderConfig::default()
                    };
                    let hsqc = render_hsqc_2d(&sim_peaks, &rcfg);
                    let nx = hsqc.axis_x.size;
                    let ny = hsqc.axis_y.size;
                    self.peaks = sim_peaks;
                    self.spectrum_2d = Some(hsqc);
                    self.is_simulation_demo = true;
                    format!(
                        "process_sim_2d_hsqc grid={nx}x{ny} synthetic_peaks={} nus={nus} zf={zf} {SIMULATION_DEMO_PROVENANCE_TAG}",
                        self.peaks.len()
                    )
                } else {
                    return Err(DagError::ExecutionFailed {
                        node_id: node.id.clone(),
                        reason: "ProcessFidNus requires real FID/spectrum input or measured peak lists; refusing to synthesize peaks from reference shifts without explicit allow_simulation_demo=true (--demo)".to_string(),
                    });
                };

                let payload = CachedStagePayload::Process {
                    is_simulation_demo: self.is_simulation_demo,
                    peaks: self.peaks.iter().map(CachedPeak::from).collect(),
                    spectrum_2d: self
                        .spectrum_2d
                        .as_ref()
                        .map(CachedSpectrum2D::from_spectrum),
                    metabolomics_cohort: self.metabolomics_cohort.clone(),
                };
                Ok((summary, payload))
            }
            NodeKind::PeakPick => {
                let snr = node
                    .params
                    .get("snr_threshold")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(5.0);
                let hsqc_picked = if let Some(ref spec) = self.spectrum_2d {
                    let cfg = PickerConfig {
                        snr_threshold: snr as f32,
                        ..PickerConfig::default()
                    };
                    let picked_hsqc = pick_hsqc_2d(spec, &cfg);
                    let count = picked_hsqc.len();
                    // Pass picked 2D HSQC peaks directly into downstream `BackboneAssign`
                    // (replacing any prior root peaks/aliases so picked peaks are NEVER discarded).
                    self.peaks
                        .retain(|p| root_hsqc_priority(&p.exp).is_none());
                    self.peaks.extend(picked_hsqc);
                    count
                } else if !self.peaks.is_empty() {
                    self.peaks
                        .iter()
                        .filter(|p| root_hsqc_priority(&p.exp).is_some())
                        .count()
                } else {
                    return Err(DagError::ExecutionFailed {
                        node_id: node.id.clone(),
                        reason: "PeakPick requires either a processed 2D spectrum or a supplied measured peak list".to_string(),
                    });
                };

                let base = format!(
                    "peak_pick hsqc_picked={hsqc_picked} total_peaks={} snr={snr:.2}",
                    self.peaks.len()
                );
                let summary = if self.is_simulation_demo {
                    format!("{base} {SIMULATION_DEMO_PROVENANCE_TAG}")
                } else {
                    base
                };
                let payload = CachedStagePayload::PeakPick {
                    is_simulation_demo: self.is_simulation_demo,
                    peaks: self.peaks.iter().map(CachedPeak::from).collect(),
                };
                Ok((summary, payload))
            }
            NodeKind::BackboneAssign => {
                if self.sequence.is_empty() {
                    return Err(DagError::ExecutionFailed {
                        node_id: node.id.clone(),
                        reason: "BackboneAssign requires a non-empty protein sequence".to_string(),
                    });
                }
                if self.peaks.is_empty() {
                    return Err(DagError::ExecutionFailed {
                        node_id: node.id.clone(),
                        reason: "BackboneAssign requires non-empty NMR peak lists".to_string(),
                    });
                }
                let solver_name = node
                    .params
                    .get("solver")
                    .and_then(|v| v.as_str())
                    .unwrap_or("evo_graph");
                let priors = Priors::default();
                let runs = opts.max_runs.unwrap_or(8).clamp(1, 64);
                let steps = opts.max_steps_per_system.unwrap_or(400).clamp(100, 4000);

                let score_cfg = ScoreConfig {
                    seq_ids: (!self.seq_ids.is_empty()).then(|| self.seq_ids.clone()),
                    ..ScoreConfig::default()
                };
                let (systems, assign_res) = if solver_name == "standard" {
                    let rep = crate::spinsystems::build_spin_systems_with_options(
                        &self.peaks,
                        &Tolerances::default(),
                        3,
                        false,
                        crate::spinsystems::SpinSystemBuildOptions::default(),
                    )
                    .map_err(|e| DagError::ExecutionFailed {
                        node_id: node.id.clone(),
                        reason: format!("spin-system assembly failed: {e}"),
                    })?;
                    for w in rep.warnings {
                        push_unique_warning(&mut self.warnings, w);
                    }
                    let systems = rep.systems;
                    let anneal_cfg = AnnealConfig {
                        runs,
                        steps_per_system: steps,
                        seed: opts.seed,
                        ..AnnealConfig::default()
                    };
                    let res = assign(
                        &systems,
                        &self.sequence,
                        &priors,
                        &score_cfg,
                        &anneal_cfg,
                    );
                    (systems, res)
                } else {
                    let evo_cfg = EvoGraphConfig {
                        population_size: runs.clamp(4, 32),
                        num_islands: runs.clamp(2, 8),
                        generations: 3,
                        steps_per_system_per_gen: (steps / 2).clamp(100, 800),
                        score_cfg: score_cfg.clone(),
                        seed: opts.seed,
                        ..EvoGraphConfig::default()
                    };
                    let (systems, res, evo_report) =
                        assign_evo_graph_from_peaks(&self.peaks, &self.sequence, &priors, &evo_cfg);
                    for w in evo_report.warnings {
                        push_unique_warning(&mut self.warnings, w);
                    }
                    (systems, res)
                };
                if systems.is_empty() && !self.peaks.is_empty() {
                    push_unique_warning(
                        &mut self.warnings,
                        format!(
                            "BackboneAssign produced 0 spin systems from {} input peak(s)",
                            self.peaks.len()
                        ),
                    );
                }

                let (pred_ref, conf) = to_reference(
                    &assign_res,
                    &systems,
                    &self.sequence,
                    &self.seq_ids,
                    0.0,
                    Some(&priors),
                );
                let mut n_assigned = 0usize;
                let mut n_hc = 0usize;
                for (s, &pos) in assign_res.position.iter().enumerate() {
                    if pos >= 0 {
                        n_assigned += 1;
                        if assign_res.confidence.get(s).copied().unwrap_or(0.0) >= 0.80 {
                            n_hc += 1;
                        }
                    }
                }
                self.n_spin_systems = systems.len();
                self.n_assigned = n_assigned;
                self.n_high_confidence = n_hc;
                self.solver_score = Some(assign_res.score);
                self.pred_ref = Some(pred_ref);
                self.confidence = conf;
                let provenance_tag = self
                    .is_simulation_demo
                    .then_some(SIMULATION_DEMO_PROVENANCE_TAG);
                self.metrics_json = Some(serde_json::json!({
                    "solver": solver_name,
                    "n_residues": self.sequence.len(),
                    "n_peaks": self.peaks.len(),
                    "n_spin_systems": self.n_spin_systems,
                    "n_assigned": self.n_assigned,
                    "n_high_confidence": self.n_high_confidence,
                    "solver_score": assign_res.score,
                    "simulation_demo": self.is_simulation_demo,
                    "provenance_tag": provenance_tag,
                }));

                let base = format!(
                    "backbone_assign solver={solver_name} residues={} spin_systems={} assigned={} high_conf={} score={:.2}",
                    self.sequence.len(),
                    self.n_spin_systems,
                    self.n_assigned,
                    self.n_high_confidence,
                    assign_res.score
                );
                let summary = if self.is_simulation_demo {
                    format!("{base} {SIMULATION_DEMO_PROVENANCE_TAG}")
                } else {
                    base
                };
                let payload = CachedStagePayload::BackboneAssign {
                    is_simulation_demo: self.is_simulation_demo,
                    pred_ref: self.pred_ref.as_ref().map(CachedReference::from),
                    confidence: self.confidence.iter().map(|(&k, &v)| (k, v)).collect(),
                    n_spin_systems: self.n_spin_systems,
                    n_assigned: self.n_assigned,
                    n_high_confidence: self.n_high_confidence,
                    solver_score: self.solver_score,
                    metrics_json: self.metrics_json.clone(),
                };
                Ok((summary, payload))
            }
            NodeKind::MetabolomicsChemometrics => {
                self.load_inputs_if_needed(&node.id, ingest_dataset_path, true, opts)?;
                let cohort =
                    self.metabolomics_cohort
                        .as_ref()
                        .ok_or_else(|| DagError::ExecutionFailed {
                            node_id: node.id.clone(),
                            reason: "MetabolomicsChemometrics requires a 1D NMR cohort".to_string(),
                        })?;
                let mut cfg = MetabolomicsPipelineConfig::default();
                if let Some(n_comp) = node.params.get("n_components").and_then(json_as_exact_u64) {
                    cfg.pca_components = (n_comp as usize).clamp(1, 8);
                }
                let study = run_metabolomics_pipeline(cohort, &cfg);
                let pc1 = study
                    .pca
                    .explained_variance_ratio
                    .first()
                    .copied()
                    .unwrap_or(0.0);
                let n_samples = study.sample_ids.len();
                let n_buckets = study.buckets.len();
                let n_biomarkers = study.biomarkers.len();
                let provenance_tag = self
                    .is_simulation_demo
                    .then_some(SIMULATION_DEMO_PROVENANCE_TAG);
                self.metrics_json = Some(serde_json::json!({
                    "n_samples": n_samples,
                    "n_buckets": n_buckets,
                    "pca_pc1_explained_variance": pc1,
                    "n_biomarkers": n_biomarkers,
                    "simulation_demo": self.is_simulation_demo,
                    "provenance_tag": provenance_tag,
                }));
                self.metabolomics_study = Some(study);
                let base = format!(
                    "metabolomics_chemometrics samples={n_samples} buckets={n_buckets} pc1_var={pc1:.4} biomarkers={n_biomarkers}"
                );
                let summary = if self.is_simulation_demo {
                    format!("{base} {SIMULATION_DEMO_PROVENANCE_TAG}")
                } else {
                    base
                };
                let payload = CachedStagePayload::Metabolomics {
                    is_simulation_demo: self.is_simulation_demo,
                    metabolomics_study: self.metabolomics_study.clone().map(Box::new),
                    metrics_json: self.metrics_json.clone(),
                };
                Ok((summary, payload))
            }
            NodeKind::ExportNefReport => {
                let out_rel = node
                    .params
                    .get("output_path")
                    .and_then(|v| v.as_str())
                    .unwrap_or("reports/ferric_bundle.nef");

                let mut stage_artifacts: BTreeMap<String, String> = BTreeMap::new();
                let mut exported_files: BTreeMap<String, String> = BTreeMap::new();

                if let Some(ref study) = self.metabolomics_study {
                    let raw_summary_json = export_study_summary_json(study, 10).map_err(|e| {
                        DagError::ExecutionFailed {
                            node_id: node.id.clone(),
                            reason: format!("failed to serialize metabolomics study JSON: {e}"),
                        }
                    })?;
                    let summary_json = if self.is_simulation_demo {
                        if let Ok(mut val) =
                            serde_json::from_str::<serde_json::Value>(&raw_summary_json)
                        {
                            if let Some(obj) = val.as_object_mut() {
                                obj.insert(
                                    "provenance_warning".to_string(),
                                    serde_json::json!(SIMULATION_DEMO_PROVENANCE_TAG),
                                );
                            }
                            serde_json::to_string_pretty(&val).unwrap_or(raw_summary_json)
                        } else {
                            raw_summary_json
                        }
                    } else {
                        raw_summary_json
                    };
                    let csv = export_bucket_table_csv(study);
                    let json_sha = sha256_hex(summary_json.as_bytes());
                    let csv_sha = sha256_hex(csv.as_bytes());
                    stage_artifacts
                        .insert("metabolomics_summary.json".to_string(), json_sha.clone());
                    stage_artifacts.insert("metabolomics_buckets.csv".to_string(), csv_sha);

                    let csv_rel = format!("{out_rel}.buckets.csv");
                    exported_files.insert(out_rel.to_string(), summary_json.clone());
                    exported_files.insert(csv_rel.clone(), csv.clone());

                    for (k, v) in &stage_artifacts {
                        self.artifacts.insert(k.clone(), v.clone());
                    }
                    if let Some(out_dir) = opts.output_dir.as_deref() {
                        let written =
                            write_safe_output_file(&node.id, out_dir, out_rel, &summary_json)?;
                        self.written_files.push(written);
                        let written_csv =
                            write_safe_output_file(&node.id, out_dir, &csv_rel, &csv)?;
                        self.written_files.push(written_csv);
                    }
                    let short_sha: String = json_sha.chars().take(12).collect();
                    let base = format!(
                        "export_metabolomics json_bytes={} csv_bytes={} sha256={short_sha}",
                        summary_json.len(),
                        csv.len()
                    );
                    let summary = if self.is_simulation_demo {
                        format!("{base} {SIMULATION_DEMO_PROVENANCE_TAG}")
                    } else {
                        base
                    };
                    let payload = CachedStagePayload::Export {
                        is_simulation_demo: self.is_simulation_demo,
                        artifacts: stage_artifacts,
                        exported_files,
                        nef_text: None,
                        report_html: None,
                    };
                    Ok((summary, payload))
                } else {
                    let export_ref = self
                        .pred_ref
                        .as_ref()
                        .or(self.reference.as_ref())
                        .ok_or_else(|| DagError::ExecutionFailed {
                            node_id: node.id.clone(),
                            reason: "ExportNefReport has no assigned or reference shifts to export"
                                .to_string(),
                        })?;
                    let conf_opt = if self.confidence.is_empty() {
                        None
                    } else {
                        Some(&self.confidence)
                    };
                    let mut nef_doc = NefDocument::from_reference_and_peaks(
                        &manifest.workflow_name,
                        export_ref,
                        conf_opt,
                        &self.peaks,
                    );
                    if self.is_simulation_demo {
                        nef_doc.meta_data.program_name =
                            format!("FERRIC {SIMULATION_DEMO_PROVENANCE_TAG}");
                    }
                    let nef_str = write_nef_str(&nef_doc);
                    let nef_sha = sha256_hex(nef_str.as_bytes());

                    let mut report_in = ReportInput::new(
                        &manifest.workflow_name,
                        export_ref.clone(),
                        self.confidence.clone(),
                    );
                    if self.is_simulation_demo {
                        report_in.title =
                            format!("{} {SIMULATION_DEMO_PROVENANCE_TAG}", report_in.title);
                        report_in.engine_label =
                            Some(format!("FERRIC DAG {SIMULATION_DEMO_PROVENANCE_TAG}"));
                    }
                    report_in.n_peaks = Some(self.peaks.len());
                    if self.n_spin_systems > 0 {
                        report_in.n_spin_systems = Some(self.n_spin_systems);
                    }
                    report_in.solver_score = self.solver_score;
                    report_in.dihedrals = predict_csi_dihedrals(export_ref);
                    let html = generate_quality_report_html(&report_in);
                    let html_sha = sha256_hex(html.as_bytes());

                    stage_artifacts.insert(out_rel.to_string(), nef_sha.clone());
                    stage_artifacts.insert("report.html".to_string(), html_sha);
                    for (k, v) in &stage_artifacts {
                        self.artifacts.insert(k.clone(), v.clone());
                    }

                    let html_rel = format!("{out_rel}.report.html");
                    exported_files.insert(out_rel.to_string(), nef_str.clone());
                    exported_files.insert(html_rel.clone(), html.clone());

                    if let Some(out_dir) = opts.output_dir.as_deref() {
                        let written_nef =
                            write_safe_output_file(&node.id, out_dir, out_rel, &nef_str)?;
                        self.written_files.push(written_nef);
                        let written_html =
                            write_safe_output_file(&node.id, out_dir, &html_rel, &html)?;
                        self.written_files.push(written_html);
                    }
                    let short_sha: String = nef_sha.chars().take(12).collect();
                    let nef_len = nef_str.len();
                    let html_len = html.len();
                    self.nef_text = Some(nef_str.clone());
                    self.report_html = Some(html.clone());
                    let base = format!(
                        "export_nef_report nef_bytes={nef_len} html_bytes={html_len} sha256={short_sha}"
                    );
                    let summary = if self.is_simulation_demo {
                        format!("{base} {SIMULATION_DEMO_PROVENANCE_TAG}")
                    } else {
                        base
                    };
                    let payload = CachedStagePayload::Export {
                        is_simulation_demo: self.is_simulation_demo,
                        artifacts: stage_artifacts,
                        exported_files,
                        nef_text: Some(nef_str),
                        report_html: Some(html),
                    };
                    Ok((summary, payload))
                }
            }
            NodeKind::DeconvolveNd
            | NodeKind::DynamicsRelax
            | NodeKind::ExchangeCestCpmg
            | NodeKind::SidechainAssign
            | NodeKind::Titration2d
            | NodeKind::StructureFoldDock => Err(DagError::StageNotExecutable {
                stage: node.kind,
                reason: format!(
                    "real DAG execution is not implemented for stage '{}' (node '{}'); use --dry-run to validate graph topology or invoke the dedicated CLI command",
                    node.kind.canonical_id(),
                    node.id
                ),
            }),
        }
    }
}

/// Execute a compiled [`DagManifest`] deterministically against real `nmr-core` processing,
/// peak-picking, backbone-assignment, metabolomics-chemometrics, and NEF/HTML export engines.
///
/// Fail-closed guarantees:
/// 1. Calls [`verify_dag_manifest`] BEFORE consulting `cache` or running any stage.
/// 2. Rejects any non-wired stage (`DeconvolveNd`, `DynamicsRelax`, `ExchangeCestCpmg`,
///    `SidechainAssign`, `Titration2d`, `StructureFoldDock`) with [`DagError::StageNotExecutable`].
/// 3. Keys every cache entry on `(node_sha256, input_data_fingerprint, dry_run=false,
///    upstream_artifact_digests)` and stores/restores full stage payloads so cache hits emit
///    byte-identical real outputs and feed downstream stages cleanly.
pub fn execute_dag_manifest_real(
    manifest: &DagManifest,
    cache: &mut DagArtifactCache,
    opts: &DagRunOptions,
) -> Result<DagRunOutput, DagError> {
    verify_dag_manifest(manifest)?;

    // Fail closed immediately if any node in the manifest is not wired for real execution.
    for node in &manifest.nodes {
        if !node.kind.is_real_executable() {
            return Err(DagError::StageNotExecutable {
                stage: node.kind,
                reason: format!(
                    "real DAG execution is not implemented for stage '{}' (node '{}'); use --dry-run to validate graph topology or invoke the dedicated CLI command",
                    node.kind.canonical_id(),
                    node.id
                ),
            });
        }
    }

    let is_metabolomics_pipeline = manifest
        .nodes
        .iter()
        .any(|n| n.kind == NodeKind::MetabolomicsChemometrics);
    let ingest_dataset_path: Option<String> = manifest
        .nodes
        .iter()
        .find(|n| n.kind == NodeKind::IngestBrukerVarian)
        .and_then(|n| n.params.get("dataset_path"))
        .and_then(|v| v.as_str())
        .map(ToOwned::to_owned);

    let (input_fingerprint, cacheable, mut warnings) =
        compute_real_input_fingerprint_with_warnings(manifest, opts);
    let mut rt = DagRealRuntime::new();
    let mut node_output_digests: BTreeMap<String, String> = BTreeMap::new();
    let mut steps = Vec::with_capacity(manifest.nodes.len());
    let mut executed_count = 0usize;
    let mut cache_hit_count = 0usize;

    for (step_index, node) in manifest.nodes.iter().enumerate() {
        let mut upstream_digests: Vec<(&str, &str)> = Vec::with_capacity(node.inputs.len());
        for input in &node.inputs {
            let digest = node_output_digests
                .get(&input.from_node)
                .map(String::as_str)
                .unwrap_or(&input.upstream_sha256);
            upstream_digests.push((input.to_port.as_str(), digest));
        }
        let cache_key = compute_stage_cache_key(
            &node.node_sha256,
            &input_fingerprint,
            false,
            &upstream_digests,
        );

        let cached_hit = if cacheable {
            cache
                .get(&cache_key)
                .filter(|art| {
                    art.kind == node.kind
                        && art.node_sha256 == node.node_sha256
                        && !art.dry_run
                        && art.input_fingerprint == input_fingerprint
                        && (art.cache_key.is_empty() || art.cache_key == cache_key)
                })
                .and_then(|art| {
                    let raw_payload = art.payload_json.as_deref()?;
                    // Re-hash payload on cache hit so tampered/corrupted cache entries are never trusted (P2-6).
                    let expected_digest = compute_real_output_digest(
                        &node.node_sha256,
                        &input_fingerprint,
                        &art.summary,
                        raw_payload,
                    );
                    if art.output_digest != expected_digest {
                        return None;
                    }
                    let payload = serde_json::from_str::<CachedStagePayload>(raw_payload).ok()?;
                    Some((
                        art.output_digest.clone(),
                        art.summary.clone(),
                        payload,
                        art.warnings.clone(),
                    ))
                })
        } else {
            None
        };

        if let Some((output_digest, summary, payload, cached_warnings)) = cached_hit {
            rt.apply_cached_payload(&node.id, payload, opts)?;
            for w in cached_warnings {
                push_unique_warning(&mut warnings, w);
            }
            node_output_digests.insert(node.id.clone(), output_digest.clone());
            cache_hit_count += 1;
            steps.push(DagStepProvenance {
                step_index,
                node_id: node.id.clone(),
                kind: node.kind,
                node_sha256: node.node_sha256.clone(),
                status: StepStatus::CacheHit,
                output_digest,
                summary,
            });
            continue;
        }

        let (summary, payload) = rt.execute_stage(
            manifest,
            node,
            is_metabolomics_pipeline,
            ingest_dataset_path.as_deref(),
            opts,
        )?;
        let stage_warnings: Vec<String> = std::mem::take(&mut rt.warnings);
        for w in &stage_warnings {
            push_unique_warning(&mut warnings, w.clone());
        }

        let payload_json =
            serde_json::to_string(&payload).map_err(|e| DagError::ExecutionFailed {
                node_id: node.id.clone(),
                reason: format!("failed to serialize cached stage payload: {e}"),
            })?;
        let output_digest = compute_real_output_digest(
            &node.node_sha256,
            &input_fingerprint,
            &summary,
            &payload_json,
        );

        if cacheable {
            cache.insert(CachedArtifact {
                cache_key,
                node_sha256: node.node_sha256.clone(),
                kind: node.kind,
                input_fingerprint: input_fingerprint.clone(),
                dry_run: false,
                output_digest: output_digest.clone(),
                summary: summary.clone(),
                payload_json: Some(payload_json),
                warnings: stage_warnings,
            });
        }
        node_output_digests.insert(node.id.clone(), output_digest.clone());
        executed_count += 1;
        steps.push(DagStepProvenance {
            step_index,
            node_id: node.id.clone(),
            kind: node.kind,
            node_sha256: node.node_sha256.clone(),
            status: StepStatus::Executed,
            output_digest,
            summary,
        });
    }

    let trace = DagExecutionTrace {
        schema: manifest.schema.clone(),
        manifest_sha256: manifest.manifest_sha256.clone(),
        steps,
        executed_count,
        cache_hit_count,
        warnings,
    };

    Ok(DagRunOutput {
        trace,
        artifacts: rt.artifacts,
        written_files: rt.written_files,
        nef_text: rt.nef_text,
        report_html: rt.report_html,
        metrics_json: rt.metrics_json,
    })
}

/// Look up a built-in canonical NMR workflow preset by short name (`backbone`, `dynamics`, `metabolomics`).
pub fn preset_by_name(name: &str) -> Option<WorkflowDag> {
    match name.trim().to_ascii_lowercase().as_str() {
        "backbone" | "backbone_assignment" | "backbone-assignment" => {
            Some(preset_backbone_assignment_dag())
        }
        "dynamics" | "dynamics_relax_cest" | "dynamics-relax-cest" => {
            Some(preset_dynamics_relax_cest_dag())
        }
        "metabolomics" | "metabolomics_1d" | "metabolomics-1d" => {
            Some(preset_metabolomics_1d_dag())
        }
        _ => None,
    }
}

/// Serialize a [`WorkflowDag`] to pretty-printed JSON respecting [`MAX_DAG_JSON_BYTES`].
pub fn dag_to_json(dag: &WorkflowDag) -> Result<String, DagError> {
    let encoded = serde_json::to_string_pretty(dag).map_err(|e| DagError::JsonParseError {
        message: e.to_string(),
    })?;
    if encoded.len() > MAX_DAG_JSON_BYTES {
        return Err(DagError::JsonTooLarge {
            bytes: encoded.len(),
            max: MAX_DAG_JSON_BYTES,
        });
    }
    Ok(encoded)
}

/// Parse a [`WorkflowDag`] from JSON with a fail-closed [`MAX_DAG_JSON_BYTES`] cap.
pub fn dag_from_json(json: &str) -> Result<WorkflowDag, DagError> {
    if json.len() > MAX_DAG_JSON_BYTES {
        return Err(DagError::JsonTooLarge {
            bytes: json.len(),
            max: MAX_DAG_JSON_BYTES,
        });
    }
    serde_json::from_str(json).map_err(|e| DagError::JsonParseError {
        message: e.to_string(),
    })
}

/// Serialize a compiled [`DagManifest`] to pretty-printed JSON respecting [`MAX_DAG_JSON_BYTES`].
pub fn manifest_to_json(manifest: &DagManifest) -> Result<String, DagError> {
    let encoded = serde_json::to_string_pretty(manifest).map_err(|e| DagError::JsonParseError {
        message: e.to_string(),
    })?;
    if encoded.len() > MAX_DAG_JSON_BYTES {
        return Err(DagError::JsonTooLarge {
            bytes: encoded.len(),
            max: MAX_DAG_JSON_BYTES,
        });
    }
    Ok(encoded)
}

/// Parse a compiled [`DagManifest`] from JSON with a fail-closed [`MAX_DAG_JSON_BYTES`] cap
/// and mandatory full cryptographic + topological integrity verification via [`verify_dag_manifest`].
pub fn manifest_from_json(json: &str) -> Result<DagManifest, DagError> {
    if json.len() > MAX_DAG_JSON_BYTES {
        return Err(DagError::JsonTooLarge {
            bytes: json.len(),
            max: MAX_DAG_JSON_BYTES,
        });
    }
    let manifest: DagManifest =
        serde_json::from_str(json).map_err(|e| DagError::JsonParseError {
            message: e.to_string(),
        })?;
    verify_dag_manifest(&manifest)?;
    Ok(manifest)
}

/// Built-in canonical preset: Protein Backbone Assignment (`Ingest -> Process -> Pick -> Assign -> Export`).
pub fn preset_backbone_assignment_dag() -> WorkflowDag {
    WorkflowDag {
        name: "Backbone Assignment Pipeline".to_string(),
        description: "End-to-end 2D/3D triple-resonance backbone assignment and NEF report bundle."
            .to_string(),
        nodes: vec![
            DagNode::new("ingest", NodeKind::IngestBrukerVarian, "Ingest Bruker")
                .with_position(24.0, 128.0)
                .with_param("dataset_path", serde_json::json!("datasets/backbone_3d")),
            DagNode::new("process", NodeKind::ProcessFidNus, "Process NUS 3D")
                .with_position(258.0, 128.0),
            DagNode::new("pick", NodeKind::PeakPick, "Two-Pass Pick").with_position(492.0, 128.0),
            DagNode::new("assign_bb", NodeKind::BackboneAssign, "Evo-Graph Assign")
                .with_position(726.0, 128.0),
            DagNode::new("export", NodeKind::ExportNefReport, "Export NEF")
                .with_position(960.0, 128.0)
                .with_param(
                    "output_path",
                    serde_json::json!("reports/backbone_assignments.nef"),
                ),
        ],
        edges: vec![
            DagEdge::new("ingest", "raw_fid", "process", "raw_fid"),
            DagEdge::new("process", "spectrum_2d", "pick", "spectrum_2d"),
            DagEdge::new("process", "spectrum_3d", "pick", "spectrum_3d"),
            DagEdge::new("pick", "peaks", "assign_bb", "peaks"),
            DagEdge::new("assign_bb", "assignments", "export", "assignments"),
        ],
    }
}

/// Built-in canonical preset: Protein Dynamics (`R1/R2/hetNOE` Relaxation + `CEST/CPMG` Exchange).
pub fn preset_dynamics_relax_cest_dag() -> WorkflowDag {
    WorkflowDag {
        name: "Dynamics Relax & CEST/CPMG".to_string(),
        description: "Parallel relaxation rate fitting and CEST/CPMG chemical exchange profiling."
            .to_string(),
        nodes: vec![
            DagNode::new("ingest", NodeKind::IngestBrukerVarian, "Ingest Dynamics")
                .with_position(24.0, 128.0)
                .with_param("dataset_path", serde_json::json!("datasets/dynamics_2d")),
            DagNode::new("process", NodeKind::ProcessFidNus, "Process 2D Series")
                .with_position(258.0, 128.0),
            DagNode::new("pick", NodeKind::PeakPick, "Pick 2D HSQC").with_position(492.0, 128.0),
            DagNode::new("relax", NodeKind::DynamicsRelax, "Relaxation R1/R2")
                .with_position(726.0, 24.0),
            DagNode::new("exchange", NodeKind::ExchangeCestCpmg, "CEST / CPMG Fit")
                .with_position(726.0, 224.0),
            DagNode::new("export", NodeKind::ExportNefReport, "Export Dynamics")
                .with_position(960.0, 128.0)
                .with_param(
                    "output_path",
                    serde_json::json!("reports/dynamics_exchange.nef"),
                ),
        ],
        edges: vec![
            DagEdge::new("ingest", "raw_fid", "process", "raw_fid"),
            DagEdge::new("process", "spectrum_2d", "pick", "spectrum_2d"),
            DagEdge::new("pick", "peaks", "relax", "peaks"),
            DagEdge::new("pick", "peaks", "exchange", "peaks"),
            DagEdge::new("relax", "rates", "export", "rates"),
            DagEdge::new("exchange", "profiles", "export", "profiles"),
        ],
    }
}

/// Built-in canonical preset: 1D Quantitative Metabolomics & Chemometrics (`PCA / PLS-DA`).
pub fn preset_metabolomics_1d_dag() -> WorkflowDag {
    WorkflowDag {
        name: "Metabolomics 1D Chemometrics".to_string(),
        description: "1D 1H cohort ingestion, FID processing, PQN normalization, and PCA/PLS-DA."
            .to_string(),
        nodes: vec![
            DagNode::new("ingest", NodeKind::IngestBrukerVarian, "Ingest 1D Cohort")
                .with_position(56.0, 128.0)
                .with_param(
                    "dataset_path",
                    serde_json::json!("datasets/metabolomics_1d"),
                ),
            DagNode::new("process", NodeKind::ProcessFidNus, "Process 1D FIDs")
                .with_position(346.0, 128.0)
                .with_param("nus_method", serde_json::json!("none")),
            DagNode::new(
                "chemometrics",
                NodeKind::MetabolomicsChemometrics,
                "PQN + PCA/PLS-DA",
            )
            .with_position(636.0, 128.0),
            DagNode::new("export", NodeKind::ExportNefReport, "Export Cohort")
                .with_position(926.0, 128.0)
                .with_param(
                    "output_path",
                    serde_json::json!("reports/metabolomics_cohort.nef"),
                ),
        ],
        edges: vec![
            DagEdge::new("ingest", "raw_fid", "process", "raw_fid"),
            DagEdge::new("process", "spectrum_1d", "chemometrics", "spectrum_1d"),
            DagEdge::new("chemometrics", "matrix", "export", "matrix"),
        ],
    }
}
