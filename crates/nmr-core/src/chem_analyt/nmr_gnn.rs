//! Clean-room API declaration stub for Spec 26 (Phase 32 Wave 1).
//!
//! Real frozen original file moves here unchanged (imports only) during `T32.5` integration.
#![allow(unused_variables, unused_imports, unused_mut, dead_code, clippy::all)]

use crate::chem_analyt::{is_metal_element, AnalytMol, BondStereoTag};

use crate::torsion_db::sha256_hex;

use serde::{Deserialize, Serialize};

use std::collections::{HashMap, HashSet, VecDeque};

use std::fmt;

pub const NODE_FEAT_DIM: usize = 44;

pub const EDGE_FEAT_DIM: usize = 14;

pub const NODE_FEAT_DIM_V2: usize = 92;

pub const HBOND_FEAT_DIM: usize = 16;

pub const NODE_FEAT_DIM_V2_HBOND: usize = NODE_FEAT_DIM_V2 + HBOND_FEAT_DIM;

pub const EDGE_FEAT_DIM_V2: usize = 18;

pub const SOLVENT_DIM: usize = 7;

pub const SOLVENT_PHYS_DIM: usize = 5;

pub const SOLVENT_TOTAL_DIM_T25_1: usize = SOLVENT_DIM + SOLVENT_PHYS_DIM;

pub const MAX_ATOMS: usize = 512;

pub const MAX_BONDS: usize = 2048;

pub const MAX_BUNDLE_BYTES: usize = 16 * 1024 * 1024;

pub const MAX_LAYERS: usize = 16;

pub const MAX_HIDDEN_DIM: usize = 512;

pub const MAX_EDGE_DIM: usize = 256;

pub const MAX_ENSEMBLE_MEMBERS: usize = 16;

pub const MAX_METADATA_BYTES: usize = 1024 * 1024;

pub const LAYER_NORM_EPS: f32 = 1e-5;

pub const SIGMA_FLOOR: f32 = 1e-3;

pub type DualHeadShiftPairs = (Vec<(f64, f64)>, Vec<(f64, f64)>);

pub type DualHeadAtomPredictions = (
    Vec<AtomShiftPrediction>,
    Vec<AtomShiftPrediction>,
    Option<u64>,
);

pub const FERRIC_NMRGNN_MAGIC: &[u8; 8] = b"FNMRGN01";

pub const FERRIC_NMRGNN_VERSION: u32 = 1;

pub const FERRIC_NMRGNN_VERSION_V2: u32 = 2;

pub const MAX_VN_RANK: usize = 128;

pub const SOLVENT_NAMES: [&str; SOLVENT_DIM] = [
    "CDCl3",
    "DMSO-d6",
    "CD3OD",
    "D2O",
    "Acetone-d6",
    "C6D6",
    "Other",
];

pub const SOLVENT_PHYS_NAMES: [&str; SOLVENT_PHYS_DIM] = [
    "solvent_missing",
    "eps_log_norm",
    "alpha",
    "beta",
    "pi_star",
];

pub fn solvent_to_index(solvent: Option<&str>) -> usize {
    todo!("Spec 26 frozen interface stub")
}

pub fn solvent_to_index_legacy_v0192(solvent: Option<&str>) -> usize {
    todo!("Spec 26 frozen interface stub")
}

pub fn solvent_to_index_for_model(solvent: Option<&str>, has_solvent_physics: bool) -> usize {
    todo!("Spec 26 frozen interface stub")
}

pub fn solvent_name_from_index(idx: usize) -> &'static str {
    todo!("Spec 26 frozen interface stub")
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SolventPhysics {
    pub solvent_idx: usize,

    pub canonical_key: &'static str,

    pub solvent_missing: bool,

    pub eps_r: f32,

    pub alpha: f32,

    pub beta: f32,

    pub pi_star: f32,
}

impl SolventPhysics {
    pub const fn missing(solvent_idx: usize, canonical_key: &'static str) -> Self {
        panic!("Spec 26 frozen interface stub")
    }

    pub fn to_feature_array(&self) -> [f32; SOLVENT_PHYS_DIM] {
        todo!("Spec 26 frozen interface stub")
    }
}

pub fn solvent_to_physics(solvent: Option<&str>) -> SolventPhysics {
    todo!("Spec 26 frozen interface stub")
}

pub fn is_solvent_missing(solvent: Option<&str>) -> bool {
    todo!("Spec 26 frozen interface stub")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NmrGnnError {
    UntrainedWeights,

    EmptyEnsemble(&'static str),

    TooManyAtoms { count: usize, max: usize },

    TooManyBonds { count: usize, max: usize },

    BundleTooLarge { bytes: usize, max: usize },

    InvalidFormat(String),

    ChecksumMismatch { expected: String, actual: String },

    DimensionMismatch(String),
}

impl fmt::Display for NmrGnnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        todo!("Spec 26 frozen interface stub")
    }
}

impl std::error::Error for NmrGnnError {}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NmrGraphFeatures {
    pub num_atoms: usize,
    pub num_edges: usize,

    pub x_node: Vec<f32>,

    pub edge_index: Vec<[usize; 2]>,

    pub edge_attr: Vec<f32>,

    pub solvent_idx: usize,

    pub solvent_onehot: [f32; SOLVENT_DIM],

    pub solvent_missing: bool,

    pub solvent_physics: [f32; SOLVENT_PHYS_DIM],

    pub from_mol: Vec<usize>,

    pub to_heavy: Vec<Option<usize>>,

    pub heavy_elements: Vec<String>,

    pub heavy_total_h: Vec<u8>,
}

pub fn count_p1_6_ring_feature_diffs(mol: &AnalytMol) -> usize {
    todo!("Spec 26 frozen interface stub")
}

pub fn try_extract_nmr_graph_features(
    mol: &AnalytMol,
    solvent: Option<&str>,
) -> Result<NmrGraphFeatures, NmrGnnError> {
    todo!("Spec 26 frozen interface stub")
}

pub fn try_extract_nmr_graph_features_for_model(
    mol: &AnalytMol,
    solvent: Option<&str>,
    has_solvent_physics: bool,
) -> Result<NmrGraphFeatures, NmrGnnError> {
    todo!("Spec 26 frozen interface stub")
}

pub fn extract_nmr_graph_features(mol: &AnalytMol, solvent: Option<&str>) -> NmrGraphFeatures {
    todo!("Spec 26 frozen interface stub")
}

pub fn augment_v1_to_v2_features(v1: &NmrGraphFeatures) -> Result<NmrGraphFeatures, NmrGnnError> {
    todo!("Spec 26 frozen interface stub")
}

pub fn augment_v1_to_t25_1_features(
    v1: &NmrGraphFeatures,
) -> Result<NmrGraphFeatures, NmrGnnError> {
    todo!("Spec 26 frozen interface stub")
}

pub fn try_extract_nmr_graph_features_v2(
    mol: &AnalytMol,
    solvent: Option<&str>,
) -> Result<NmrGraphFeatures, NmrGnnError> {
    todo!("Spec 26 frozen interface stub")
}

pub fn try_extract_nmr_graph_features_v2_for_model(
    mol: &AnalytMol,
    solvent: Option<&str>,
    has_solvent_physics: bool,
) -> Result<NmrGraphFeatures, NmrGnnError> {
    todo!("Spec 26 frozen interface stub")
}

pub fn extract_nmr_graph_features_v2(mol: &AnalytMol, solvent: Option<&str>) -> NmrGraphFeatures {
    todo!("Spec 26 frozen interface stub")
}

pub fn try_extract_nmr_graph_features_t25_1(
    mol: &AnalytMol,
    solvent: Option<&str>,
) -> Result<NmrGraphFeatures, NmrGnnError> {
    todo!("Spec 26 frozen interface stub")
}

pub fn try_extract_nmr_graph_features_t25_1_for_model(
    mol: &AnalytMol,
    solvent: Option<&str>,
    has_solvent_physics: bool,
) -> Result<NmrGraphFeatures, NmrGnnError> {
    todo!("Spec 26 frozen interface stub")
}

pub fn extract_nmr_graph_features_t25_1(
    mol: &AnalytMol,
    solvent: Option<&str>,
) -> NmrGraphFeatures {
    todo!("Spec 26 frozen interface stub")
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantLinear {
    pub out_dim: usize,
    pub in_dim: usize,
    pub weights_i8: Vec<i8>,
    pub scales: Vec<f32>,
    pub bias: Vec<f32>,
}

impl QuantLinear {
    pub fn quantize_from_f32(
        out_dim: usize,
        in_dim: usize,
        weights: &[f32],
        bias: &[f32],
    ) -> Result<Self, NmrGnnError> {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn validate(&self, expected_out: usize, expected_in: usize) -> Result<(), NmrGnnError> {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn zeros(out_dim: usize, in_dim: usize) -> Self {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn dequantize_weights(&self) -> Vec<f32> {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn forward_into(&self, input: &[f32], out: &mut [f32]) {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn forward_batch(&self, inputs: &[f32], batch: usize, outputs: &mut [f32]) {
        todo!("Spec 26 frozen interface stub")
    }

    pub(crate) fn forward_batch_with_scratch(
        &self,
        inputs: &[f32],
        batch: usize,
        outputs: &mut [f32],
        dequant_scratch: Option<&mut Vec<f32>>,
    ) {
        todo!("Spec 26 frozen interface stub")
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerNormParams {
    pub dim: usize,
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
}

impl LayerNormParams {
    pub fn identity(dim: usize) -> Self {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn validate(&self, expected_dim: usize) -> Result<(), NmrGnnError> {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn forward_inplace(&self, x: &mut [f32]) {
        todo!("Spec 26 frozen interface stub")
    }

    pub(crate) fn forward_inplace_silu(&self, x: &mut [f32]) {
        todo!("Spec 26 frozen interface stub")
    }

    pub(crate) fn forward_add_silu(&self, ee: &[f32], dst: &mut [f32]) {
        todo!("Spec 26 frozen interface stub")
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EdgeGatedLayerV2 {
    pub eps: f32,
    pub edge_u: QuantLinear,
    pub edge_v: QuantLinear,
    pub edge_e: QuantLinear,
    pub edge_norm: LayerNormParams,
    pub gate_e: QuantLinear,
    pub msg_e: QuantLinear,
    pub alpha_mean: Vec<f32>,
    pub mlp1: QuantLinear,
    pub norm1: LayerNormParams,
    pub mlp2: QuantLinear,
    pub norm2: LayerNormParams,
}

impl EdgeGatedLayerV2 {
    pub fn zeros(hidden_dim: usize, edge_dim: usize) -> Self {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn validate(&self, hidden_dim: usize, edge_dim: usize) -> Result<(), NmrGnnError> {
        todo!("Spec 26 frozen interface stub")
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompactVirtualNodeV2 {
    pub vn_rank: usize,
    pub vn_init: QuantLinear,
    pub fc1: QuantLinear,
    pub norm1: LayerNormParams,
    pub fc2: QuantLinear,
    pub norm2: LayerNormParams,
}

impl CompactVirtualNodeV2 {
    pub fn zeros(
        hidden_dim: usize,
        solvent_dim: usize,
        vn_rank: usize,
    ) -> Result<Self, NmrGnnError> {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn validate(&self, hidden_dim: usize, solvent_dim: usize) -> Result<(), NmrGnnError> {
        todo!("Spec 26 frozen interface stub")
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NmrGnnV2Member {
    pub hidden_dim: usize,
    pub edge_dim: usize,
    pub node_feat_dim: usize,
    pub edge_feat_dim: usize,
    pub shared_dual_head: bool,
    pub has_xh_head: bool,
    #[serde(default)]
    pub has_solvent_physics: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compact_vn: Option<CompactVirtualNodeV2>,
    pub node_enc: QuantLinear,
    pub node_norm: LayerNormParams,
    pub edge_init: QuantLinear,
    pub edge_init_norm: LayerNormParams,
    pub layers: Vec<EdgeGatedLayerV2>,
    pub head_fc1: QuantLinear,
    pub head_norm: LayerNormParams,
    pub head_fc2: QuantLinear,
    pub head_h1_fc1: Option<QuantLinear>,
    pub head_h1_norm: Option<LayerNormParams>,
    pub head_h1_fc2: Option<QuantLinear>,
    pub xh_fc1: Option<QuantLinear>,
    pub xh_norm: Option<LayerNormParams>,
    pub xh_fc2: Option<QuantLinear>,
}

impl NmrGnnV2Member {
    pub fn solvent_dim(&self) -> usize {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn xh_feat_slice_dim(&self) -> usize {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn zeros(
        hidden_dim: usize,
        edge_dim: usize,
        num_layers: usize,
        shared_dual_head: bool,
        has_xh_head: bool,
    ) -> Result<Self, NmrGnnError> {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn zeros_with_dims(
        hidden_dim: usize,
        edge_dim: usize,
        num_layers: usize,
        node_feat_dim: usize,
        shared_dual_head: bool,
        has_xh_head: bool,
        has_solvent_physics: bool,
    ) -> Result<Self, NmrGnnError> {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn validate(&self) -> Result<(), NmrGnnError> {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn forward(
        &self,
        features: &NmrGraphFeatures,
        use_h1_head: bool,
    ) -> Result<Vec<(f64, f64)>, NmrGnnError> {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn forward_both(
        &self,
        features: &NmrGraphFeatures,
    ) -> Result<DualHeadShiftPairs, NmrGnnError> {
        todo!("Spec 26 frozen interface stub")
    }

    pub(crate) fn forward_with_ws(
        &self,
        features: &NmrGraphFeatures,
        use_h1_head: bool,
        ws: &mut V2ForwardWorkspace,
    ) -> Result<Vec<(f64, f64)>, NmrGnnError> {
        todo!("Spec 26 frozen interface stub")
    }

    pub(crate) fn forward_both_with_ws(
        &self,
        features: &NmrGraphFeatures,
        ws: &mut V2ForwardWorkspace,
    ) -> Result<DualHeadShiftPairs, NmrGnnError> {
        todo!("Spec 26 frozen interface stub")
    }
}

#[derive(Default)]
pub(crate) struct V2ForwardWorkspace {
    node_in_all: Vec<f32>,
    h: Vec<f32>,
    h_0: Vec<f32>,
    h_2: Vec<f32>,
    deg: Vec<f32>,
    inv_deg: Vec<f32>,
    e_state: Vec<f32>,
    eu: Vec<f32>,
    ev: Vec<f32>,
    ee_all: Vec<f32>,
    gate_all: Vec<f32>,
    me_all: Vec<f32>,
    agg_sum_f64: Vec<f64>,
    agg_sum: Vec<f32>,
    comb_all: Vec<f32>,
    z1_all: Vec<f32>,
    z2_all: Vec<f32>,
    jk_all: Vec<f32>,
    head_h_all: Vec<f32>,
    head_out_all: Vec<f32>,
    xh_in: Vec<f32>,
    xh_h: Vec<f32>,
    vn_state: Vec<f32>,
    vn_in: Vec<f32>,
    vn_pool_f64: Vec<f64>,
    vn_mid: Vec<f32>,
    vn_delta: Vec<f32>,
    w_dequant: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NmrGnnV2Ensemble {
    pub hidden_dim: usize,
    pub edge_dim: usize,
    pub num_layers: usize,
    pub node_feat_dim: usize,
    pub edge_feat_dim: usize,
    pub shared_dual_head: bool,
    pub has_xh_head: bool,
    #[serde(default)]
    pub has_solvent_physics: bool,
    pub sigma_scale: f32,
    pub sigma_scale_h1: f32,
    pub members: Vec<NmrGnnV2Member>,
}

impl NmrGnnV2Ensemble {
    pub fn validate(&self, require_nonempty: bool) -> Result<(), NmrGnnError> {
        todo!("Spec 26 frozen interface stub")
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NmrGnnV2Bundle {
    pub shared_dual_head: bool,
    pub c13: NmrGnnV2Ensemble,
    pub h1: Option<NmrGnnV2Ensemble>,
}

impl NmrGnnV2Bundle {
    pub fn validate(&self, require_nonempty: bool) -> Result<(), NmrGnnError> {
        todo!("Spec 26 frozen interface stub")
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GineLayer {
    pub eps: f32,
    pub edge_enc: QuantLinear,
    pub mlp1: QuantLinear,
    pub norm1: LayerNormParams,
    pub mlp2: QuantLinear,
    pub norm2: LayerNormParams,
}

impl GineLayer {
    pub fn zeros(hidden_dim: usize) -> Self {
        todo!("Spec 26 frozen interface stub")
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GineMember {
    pub hidden_dim: usize,
    pub node_enc: QuantLinear,
    pub node_norm: LayerNormParams,
    pub layers: Vec<GineLayer>,
    pub head_fc1: QuantLinear,
    pub head_norm: LayerNormParams,
    pub head_fc2: QuantLinear,
}

impl GineMember {
    pub fn zeros(hidden_dim: usize, num_layers: usize) -> Result<Self, NmrGnnError> {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn validate(&self) -> Result<(), NmrGnnError> {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn forward(&self, features: &NmrGraphFeatures) -> Result<Vec<(f64, f64)>, NmrGnnError> {
        todo!("Spec 26 frozen interface stub")
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GineEnsemble {
    pub hidden_dim: usize,
    pub num_layers: usize,
    pub sigma_scale: f32,
    pub members: Vec<GineMember>,
}

impl GineEnsemble {
    pub fn empty(hidden_dim: usize, num_layers: usize) -> Self {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn validate(&self, require_nonempty: bool) -> Result<(), NmrGnnError> {
        todo!("Spec 26 frozen interface stub")
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UncertaintyCalibrationV1 {
    pub method: String,
    pub student_t_nu: f64,
    pub c13_s_al: f64,
    pub c13_s_ep: f64,
    pub c13_gnn_sd_scale: f64,
    pub c13_disagree_scale: f64,
    pub c13_s_hose_hit: f64,
    pub c13_s_novel: f64,
    pub h1_ch_s_al: f64,
    pub h1_ch_s_ep: f64,
    pub h1_xh_s_al: f64,
    pub h1_xh_s_ep: f64,
    pub h1_gnn_sd_scale: f64,
    pub h1_disagree_scale: f64,
    pub h1_s_hose_hit: f64,
    pub h1_ch_s_novel: f64,
    pub h1_xh_s_novel: f64,
}

impl UncertaintyCalibrationV1 {
    pub fn validate(&self) -> Result<(), NmrGnnError> {
        todo!("Spec 26 frozen interface stub")
    }
}

fn default_sigma_scale_h1_xh() -> f32 {
    todo!("Spec 26 frozen interface stub")
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GnnBundleMetadata {
    pub format: String,
    pub provenance: String,
    pub created_utc: String,
    pub train_records: u64,
    pub val_mae_c13: Option<f32>,
    pub val_mae_h1: Option<f32>,
    pub solvent_names: Vec<String>,

    #[serde(default = "default_sigma_scale_h1_xh")]
    pub sigma_scale_h1_xh: f32,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty_calibration: Option<UncertaintyCalibrationV1>,
}

impl Default for GnnBundleMetadata {
    fn default() -> Self {
        todo!("Spec 26 frozen interface stub")
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AtomShiftPrediction {
    pub heavy_idx: usize,
    pub mol_atom_idx: usize,
    pub element: String,
    pub total_h: u8,
    pub mu_ppm: f64,
    pub sd_ppm: f64,
    pub aleatoric_sd_ppm: f64,
    pub epistemic_sd_ppm: f64,
    pub member_mus: Vec<f64>,
    pub member_sigmas: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NmrGnnBundle {
    pub version: u32,
    pub weights_trained: bool,
    pub metadata: GnnBundleMetadata,
    pub c13: GineEnsemble,
    pub h1: GineEnsemble,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v2: Option<NmrGnnV2Bundle>,
}

impl NmrGnnBundle {
    pub fn new_untrained(c13: GineEnsemble, h1: GineEnsemble, metadata: GnnBundleMetadata) -> Self {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn new_trained(c13: GineEnsemble, h1: GineEnsemble, metadata: GnnBundleMetadata) -> Self {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn new_v2_untrained(v2: NmrGnnV2Bundle, metadata: GnnBundleMetadata) -> Self {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn new_v2_trained(v2: NmrGnnV2Bundle, metadata: GnnBundleMetadata) -> Self {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn predict_c13(
        &self,
        mol: &AnalytMol,
        solvent: Option<&str>,
    ) -> Result<Vec<AtomShiftPrediction>, NmrGnnError> {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn predict_h1(
        &self,
        mol: &AnalytMol,
        solvent: Option<&str>,
    ) -> Result<Vec<AtomShiftPrediction>, NmrGnnError> {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn predict_c13_with_options(
        &self,
        mol: &AnalytMol,
        solvent: Option<&str>,
        allow_untrained: bool,
    ) -> Result<Vec<AtomShiftPrediction>, NmrGnnError> {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn predict_h1_with_options(
        &self,
        mol: &AnalytMol,
        solvent: Option<&str>,
        allow_untrained: bool,
    ) -> Result<Vec<AtomShiftPrediction>, NmrGnnError> {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn uses_solvent_physics(&self) -> bool {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn predict_with_scaffold_hash(
        &self,
        mol: &AnalytMol,
        solvent: Option<&str>,
        is_c13: bool,
        allow_untrained: bool,
    ) -> Result<(Vec<AtomShiftPrediction>, Option<u64>), NmrGnnError> {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn predict_both_with_scaffold_hash(
        &self,
        mol: &AnalytMol,
        solvent: Option<&str>,
        allow_untrained: bool,
    ) -> Result<DualHeadAtomPredictions, NmrGnnError> {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn forward_both_heavy_atoms(
        &self,
        features: &NmrGraphFeatures,
        allow_untrained: bool,
    ) -> Result<(Vec<AtomShiftPrediction>, Vec<AtomShiftPrediction>), NmrGnnError> {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn forward_all_heavy_atoms(
        &self,
        features: &NmrGraphFeatures,
        is_c13: bool,
        allow_untrained: bool,
    ) -> Result<Vec<AtomShiftPrediction>, NmrGnnError> {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, NmrGnnError> {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, NmrGnnError> {
        todo!("Spec 26 frozen interface stub")
    }
}

pub fn compute_murcko_scaffold_hash(features: &NmrGraphFeatures) -> Option<u64> {
    todo!("Spec 26 frozen interface stub")
}

pub fn compute_murcko_scaffold_key(features: &NmrGraphFeatures) -> String {
    todo!("Spec 26 frozen interface stub")
}

pub const FERRIC_SCAFFOLD_MAGIC: &[u8; 8] = b"FERRSCAF";

pub const FERRIC_SCAFFOLD_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TrainScaffoldTable {
    hashes: Vec<u64>,
}

impl TrainScaffoldTable {
    pub fn from_hashes(mut hashes: Vec<u64>) -> Self {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn len(&self) -> usize {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn is_empty(&self) -> bool {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn contains(&self, hash: u64) -> bool {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn is_novel_hash(&self, scaffold_hash: Option<u64>) -> bool {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        todo!("Spec 26 frozen interface stub")
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        todo!("Spec 26 frozen interface stub")
    }
}
