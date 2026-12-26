//! Clean-room SE(3)-invariant 3D spatial-edge residual GINE architecture and
//! compact quantized binary codec (`FNMR3D01`) for conformer-aware `13C` and `1H`
//! NMR chemical-shift residual prediction.
//!
//! All feature extractors, forward passes, ensemble pooling, and Boltzmann averaging
//! are pure Rust, zero-bundled-weights, and `wasm32-unknown-unknown` clean.
//!
//! # Clean-Room Literature Provenance
//! - Hu, W.; Liu, B.; Gomes, J.; Zitnik, M.; Liang, P.; Pande, V.; Leskovec, J.,
//!   *ICLR* **2020** (GINE convolution with continuous edge embeddings).
//! - Schütt, K. T.; Kindermans, P.-J.; Sauceda, H. E.; Chmiela, S.; Tkatchenko, A.;
//!   Müller, K.-R., *NeurIPS* **2017** (Gaussian radial basis distance expansion with
//!   smooth cosine cutoff envelope).
//! - Ba, J. L.; Kiros, J. R.; Hinton, G. E., *arXiv:1607.06450* **2016** (Layer Normalization).
//! - Ramachandran, P.; Zoph, B.; Le, Q. V., *arXiv:1710.05941* **2017** (SiLU activation).
//! - Nix, D. A.; Weigend, A. S., *IEEE ICNN* **1994** & Lakshminarayanan, B.; Pritzel, A.;
//!   Blundell, C., *NeurIPS* **2017** (heteroscedastic dual-head Deep Ensembles and
//!   law-of-total-variance pooling).
//! - Haigh, C. W. & Mallion, R. B., *Mol. Phys.* **1972**, 24, 955–970;
//!   Case, D. A., *J. Biomol. NMR* **1995**, 6, 341–346 (ring-current shielding).
//! - McConnell, H. M., *J. Chem. Phys.* **1957**, 27, 226–229 (magnetic anisotropy).
//! - Grant, D. M. & Cheney, B. V., *J. Am. Chem. Soc.* **1967**, 89, 5315–5318
//!   (steric non-bonded H···H shielding).

use std::collections::{HashMap, VecDeque};
use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::chem_analyt::conformer_shifts::{
    compute_boltzmann_weights, grant_cheney_hh_steric_delta_ppm, haigh_mallion_ring_current_ppm,
    total_anisotropy_ppm, Conformer3D, ConformerEnsemble, ConformerPluginManifest,
    ConformerShiftError, ConformerShiftPlugin, CONFORMER_PLUGIN_FORMAT_V1,
    DEFAULT_ANISOTROPY_CUTOFF_ANGSTROM, DEFAULT_RING_CURRENT_CUTOFF_ANGSTROM,
    GRANT_CHENEY_CUTOFF_ANGSTROM,
};
use crate::chem_analyt::nmr_gnn::{
    try_extract_nmr_graph_features_t25_1, LayerNormParams, NmrGraphFeatures, QuantLinear,
    EDGE_FEAT_DIM_V2, LAYER_NORM_EPS, NODE_FEAT_DIM_V2_HBOND, SOLVENT_TOTAL_DIM_T25_1,
};
use crate::chem_analyt::{AnalytAtom, AnalytBond, AnalytMol, AtomStereoTag};

// ============================================================================
// 1. Public Constants
// ============================================================================

/// Binary bundle magic bytes identifying a 3D spatial NMR GNN (`FNMR3D01`).
pub const FERRIC_3DGNN_MAGIC: &[u8; 8] = b"FNMR3D01";
/// Supported binary bundle format version.
pub const FERRIC_3DGNN_VERSION: u32 = 1;
/// Hard safety cap on serialized bundle size (`16 MiB`).
pub const MAX_3D_BUNDLE_BYTES: usize = 16 * 1024 * 1024;
/// Hard safety cap on UTF-8 JSON metadata length (`1 MiB`).
pub const MAX_3D_METADATA_BYTES: usize = 1024 * 1024;
/// Hard safety cap on message-passing depth.
pub const MAX_3D_LAYERS: usize = 8;
/// Hard safety cap on hidden width.
pub const MAX_3D_HIDDEN_DIM: usize = 256;
/// Hard safety cap on ensemble member count.
pub const MAX_3D_ENSEMBLE_MEMBERS: usize = 8;

/// Non-bonded spatial edge cutoff radius (`Å`).
pub const SPATIAL_CUTOFF_A: f32 = 5.5;
/// Heavy-atom SE(3)-invariant 3D node feature width.
pub const GEOM_NODE_DIM: usize = 16;
/// Spatial edge feature width: `18` covalent + `1` nonbonded + `4` topo one-hot + `12` RBF + `1` `1/r³`.
pub const SPATIAL_EDGE_DIM: usize = 36;
/// Per-explicit-proton SE(3)-invariant 3D feature width.
pub const H_GEOM_DIM: usize = 16;
/// Total concatenated heavy-atom input width (`108 + 16 = 124`).
pub const NODE3D_TOTAL_DIM: usize = NODE_FEAT_DIM_V2_HBOND + GEOM_NODE_DIM;
/// Solvent conditioning vector width (`7` one-hot + `5` missing-flagged physics = `12`).
pub const SOLVENT_3D_DIM: usize = SOLVENT_TOTAL_DIM_T25_1;

/// Minimum positive standard deviation floor (`ppm`) added after `softplus`.
pub const SIGMA3D_FLOOR: f32 = 0.01;

/// Bundle header flag indicating verified trained weights.
pub const FLAG_3D_WEIGHTS_TRAINED: u32 = 1;

const HEADER_3D_BYTES: usize = 52;
const RBF_EDGE_COUNT: usize = 12;
const RBF_EDGE_MIN_A: f64 = 1.0;
const RBF_EDGE_MAX_A: f64 = 5.5;
const RBF_EDGE_GAMMA: f64 = 2.0;
const MAX_PARAM_SCALE: f32 = 1e4;
const MAX_PARAM_BIAS: f32 = 1e6;
const MAX_SIGMA_SCALE: f32 = 100.0;
const MIN_SIGMA_SCALE: f32 = 1e-3;
const POLAR_RBF_CENTERS: [f64; 4] = [2.0, 2.7, 3.5, 4.5];
const AROM_RBF_CENTERS: [f64; 3] = [2.5, 3.5, 4.8];
const H_RBF_GAMMA: f64 = 2.0;

// ============================================================================
// 2. Metadata & Model Structures
// ============================================================================

fn default_sigma_scale() -> f32 {
    1.0
}

/// JSON metadata stored inside an `FNMR3D01` binary bundle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConformerGnn3dMetadata {
    pub model_id: String,
    pub architecture: String,
    pub license: String,
    pub provenance: String,
    pub weights_trained: bool,
    #[serde(default = "default_sigma_scale")]
    pub sigma_scale_c13: f32,
    #[serde(default = "default_sigma_scale")]
    pub sigma_scale_h1: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub train_notes: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub val_mae_c13_ppm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub val_mae_h1_ppm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prediction_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blend_alpha_c13: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blend_alpha_h1: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zero_3d_inputs: Option<bool>,
}

impl ConformerGnn3dMetadata {
    pub fn validate(&self, require_trained: bool) -> Result<(), ConformerShiftError> {
        if self.model_id.trim().is_empty() {
            return Err(ConformerShiftError::PluginManifestInvalid(
                "3D GNN metadata model_id must not be empty".to_string(),
            ));
        }
        if self.license.trim().is_empty() {
            return Err(ConformerShiftError::PluginManifestInvalid(
                "3D GNN metadata license must not be empty".to_string(),
            ));
        }
        if self.provenance.trim().is_empty() {
            return Err(ConformerShiftError::PluginManifestInvalid(
                "3D GNN metadata provenance must not be empty".to_string(),
            ));
        }
        validate_sigma_scale(self.sigma_scale_c13, "sigma_scale_c13")?;
        validate_sigma_scale(self.sigma_scale_h1, "sigma_scale_h1")?;
        if require_trained && !self.weights_trained {
            return Err(ConformerShiftError::PluginUnavailable(format!(
                "3D GNN bundle '{}' carries untrained weights",
                self.model_id
            )));
        }
        Ok(())
    }
}

/// One spatial-edge residual GINE message-passing layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Gine3dLayer {
    pub edge_lin: QuantLinear,
    pub upd_fc1: QuantLinear,
    pub upd_fc2: QuantLinear,
    pub norm: LayerNormParams,
}

impl Gine3dLayer {
    pub fn validate(&self, hidden_dim: usize, edge_dim: usize) -> Result<(), ConformerShiftError> {
        validate_quant_linear(&self.edge_lin, hidden_dim, edge_dim, "layer.edge_lin")?;
        validate_quant_linear(&self.upd_fc1, hidden_dim, hidden_dim, "layer.upd_fc1")?;
        validate_quant_linear(&self.upd_fc2, hidden_dim, hidden_dim, "layer.upd_fc2")?;
        validate_layer_norm(&self.norm, hidden_dim, "layer.norm")?;
        Ok(())
    }
}

/// Single ensemble member of the SE(3)-invariant 3D residual GINE.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConformerGnn3dMember {
    pub node_in: QuantLinear,
    pub solv_in: QuantLinear,
    pub in_norm: LayerNormParams,
    pub layers: Vec<Gine3dLayer>,
    pub c_fc1: QuantLinear,
    pub c_fc2: QuantLinear,
    pub h_fc1: QuantLinear,
    pub h_fc2: QuantLinear,
}

impl ConformerGnn3dMember {
    pub fn validate(
        &self,
        n_layers: usize,
        hidden_dim: usize,
        node_dim: usize,
        edge_dim: usize,
        h_geom_dim: usize,
        solv_dim: usize,
    ) -> Result<(), ConformerShiftError> {
        if self.layers.len() != n_layers {
            return Err(ConformerShiftError::MismatchedLength {
                context: "3D GNN member layer count".to_string(),
                expected: n_layers,
                actual: self.layers.len(),
            });
        }
        validate_quant_linear(&self.node_in, hidden_dim, node_dim, "node_in")?;
        validate_quant_linear(&self.solv_in, hidden_dim, solv_dim, "solv_in")?;
        validate_layer_norm(&self.in_norm, hidden_dim, "in_norm")?;
        for layer in &self.layers {
            layer.validate(hidden_dim, edge_dim)?;
        }
        validate_quant_linear(&self.c_fc1, hidden_dim, hidden_dim + solv_dim, "c_fc1")?;
        validate_quant_linear(&self.c_fc2, 2, hidden_dim, "c_fc2")?;
        validate_quant_linear(
            &self.h_fc1,
            hidden_dim,
            hidden_dim + h_geom_dim + solv_dim,
            "h_fc1",
        )?;
        validate_quant_linear(&self.h_fc2, 2, hidden_dim, "h_fc2")?;
        Ok(())
    }
}

/// Complete decoded `FNMR3D01` quantized 3D spatial NMR GNN ensemble bundle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConformerGnn3dBundle {
    pub flags: u32,
    pub n_layers: usize,
    pub hidden_dim: usize,
    pub node_dim: usize,
    pub edge_dim: usize,
    pub h_geom_dim: usize,
    pub solv_dim: usize,
    pub metadata: ConformerGnn3dMetadata,
    pub members: Vec<ConformerGnn3dMember>,
}

impl ConformerGnn3dBundle {
    pub fn weights_trained(&self) -> bool {
        (self.flags & FLAG_3D_WEIGHTS_TRAINED) != 0 && self.metadata.weights_trained
    }

    pub fn validate(&self, require_trained: bool) -> Result<(), ConformerShiftError> {
        let k = self.members.len();
        if k == 0 || k > MAX_3D_ENSEMBLE_MEMBERS {
            return Err(ConformerShiftError::InvalidParameter(format!(
                "k_members {k} must be in 1..={MAX_3D_ENSEMBLE_MEMBERS}"
            )));
        }
        if self.n_layers == 0 || self.n_layers > MAX_3D_LAYERS {
            return Err(ConformerShiftError::InvalidParameter(format!(
                "n_layers {} must be in 1..={MAX_3D_LAYERS}",
                self.n_layers
            )));
        }
        if self.hidden_dim == 0 || self.hidden_dim > MAX_3D_HIDDEN_DIM {
            return Err(ConformerShiftError::InvalidParameter(format!(
                "hidden_dim {} must be in 1..={MAX_3D_HIDDEN_DIM}",
                self.hidden_dim
            )));
        }
        if self.node_dim != NODE3D_TOTAL_DIM {
            return Err(ConformerShiftError::InvalidParameter(format!(
                "node_dim {} != expected {NODE3D_TOTAL_DIM}",
                self.node_dim
            )));
        }
        if self.edge_dim != SPATIAL_EDGE_DIM {
            return Err(ConformerShiftError::InvalidParameter(format!(
                "edge_dim {} != expected {SPATIAL_EDGE_DIM}",
                self.edge_dim
            )));
        }
        if self.h_geom_dim != H_GEOM_DIM {
            return Err(ConformerShiftError::InvalidParameter(format!(
                "h_geom_dim {} != expected {H_GEOM_DIM}",
                self.h_geom_dim
            )));
        }
        if self.solv_dim != SOLVENT_3D_DIM {
            return Err(ConformerShiftError::InvalidParameter(format!(
                "solv_dim {} != expected {SOLVENT_3D_DIM}",
                self.solv_dim
            )));
        }
        if require_trained && (self.flags & FLAG_3D_WEIGHTS_TRAINED) == 0 {
            return Err(ConformerShiftError::PluginUnavailable(format!(
                "3D GNN bundle '{}' missing trained-weights header flag",
                self.metadata.model_id
            )));
        }
        self.metadata.validate(require_trained)?;
        for member in &self.members {
            member.validate(
                self.n_layers,
                self.hidden_dim,
                self.node_dim,
                self.edge_dim,
                self.h_geom_dim,
                self.solv_dim,
            )?;
        }
        Ok(())
    }
}

// ============================================================================
// 3. SE(3)-Invariant 3D Graph Feature Extraction
// ============================================================================

/// Extracted SE(3)-invariant 3D graph features for a single conformer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Conformer3dGraphFeatures {
    pub num_heavy: usize,
    pub num_edges: usize,
    /// Row-major `[num_heavy * NODE3D_TOTAL_DIM]` node features (`108` 2D + `16` 3D).
    pub x_node: Vec<f32>,
    /// Directed spatial + covalent edges `[src, dst]` in `0..num_heavy`.
    pub edge_index: Vec<[usize; 2]>,
    /// Row-major `[num_edges * SPATIAL_EDGE_DIM]` spatial edge features.
    pub edge_attr: Vec<f32>,
    /// Solvent conditioning vector `[SOLVENT_3D_DIM]` (`7` one-hot + `5` missing-flagged physics).
    pub solvent: [f32; SOLVENT_3D_DIM],
    /// Flattened per-explicit-proton 3D descriptors, row-major `[total_h * H_GEOM_DIM]`.
    pub x_h_geom: Vec<f32>,
    /// Parent heavy-atom index for each explicit proton row in `x_h_geom`.
    pub h_parent_heavy: Vec<usize>,
    /// Ranges `[start, end)` in `x_h_geom` / `h_parent_heavy` for each heavy atom `0..num_heavy`.
    pub heavy_h_ranges: Vec<[usize; 2]>,
    /// Heavy-atom mapping `heavy_idx -> original AnalytMol atom index`.
    pub from_mol: Vec<usize>,
}

/// Extract strictly SE(3)-invariant 2D+3D node, spatial edge, and per-explicit-proton features.
///
/// `heavy_to_3d[i]` maps heavy atom `i` (from `try_extract_nmr_graph_features_t25_1(mol, solvent)`)
/// to its positional index inside `conf.atoms`. `heavy_attached_h[i]` lists the positional indices
/// inside `conf.atoms` of all explicit protons covalently attached to heavy atom `i`.
pub fn extract_3d_graph_features(
    mol: &AnalytMol,
    solvent: Option<&str>,
    conf: &Conformer3D,
    heavy_to_3d: &[usize],
    heavy_attached_h: &[Vec<usize>],
) -> Result<Conformer3dGraphFeatures, ConformerShiftError> {
    conf.validate()?;
    let base: NmrGraphFeatures = try_extract_nmr_graph_features_t25_1(mol, solvent)
        .map_err(|e| ConformerShiftError::InvalidParameter(format!("2D graph extraction: {e}")))?;

    let n_heavy = base.num_atoms;
    if heavy_to_3d.len() != n_heavy {
        return Err(ConformerShiftError::MismatchedLength {
            context: "heavy_to_3d".to_string(),
            expected: n_heavy,
            actual: heavy_to_3d.len(),
        });
    }
    if heavy_attached_h.len() != n_heavy {
        return Err(ConformerShiftError::MismatchedLength {
            context: "heavy_attached_h".to_string(),
            expected: n_heavy,
            actual: heavy_attached_h.len(),
        });
    }

    let n_3d = conf.atoms.len();
    for &idx in heavy_to_3d {
        if idx >= n_3d {
            return Err(ConformerShiftError::AtomIndexOutOfBounds {
                atom_index: idx,
                atom_count: n_3d,
            });
        }
    }
    for h_list in heavy_attached_h {
        for &h_idx in h_list {
            if h_idx >= n_3d {
                return Err(ConformerShiftError::AtomIndexOutOfBounds {
                    atom_index: h_idx,
                    atom_count: n_3d,
                });
            }
        }
    }

    // Build solvent vector: [7 one-hot, 5 missing-flagged physics].
    let mut solv_vec = [0.0f32; SOLVENT_3D_DIM];
    solv_vec[..7].copy_from_slice(&base.solvent_onehot);
    solv_vec[7..12].copy_from_slice(&base.solvent_physics);

    // Build heavy-atom undirected adjacency & covalent edge lookup into base.edge_attr.
    let mut heavy_adj: Vec<Vec<usize>> = vec![Vec::new(); n_heavy];
    let mut cov_edge_map: HashMap<(usize, usize), usize> = HashMap::with_capacity(base.num_edges);
    for (ei, &[u, v]) in base.edge_index.iter().enumerate() {
        cov_edge_map.entry((u, v)).or_insert(ei);
        if !heavy_adj[u].contains(&v) {
            heavy_adj[u].push(v);
        }
        if !heavy_adj[v].contains(&u) {
            heavy_adj[v].push(u);
        }
    }

    // All-pairs shortest topological distance on the heavy-atom graph, capped at 4.
    let mut topo_dist = vec![4u8; n_heavy * n_heavy];
    let mut dist_buf = vec![u8::MAX; n_heavy];
    let mut queue = VecDeque::with_capacity(n_heavy);
    for src in 0..n_heavy {
        dist_buf.fill(u8::MAX);
        queue.clear();
        dist_buf[src] = 0;
        queue.push_back(src);
        while let Some(u) = queue.pop_front() {
            let du = dist_buf[u];
            topo_dist[src * n_heavy + u] = du.min(4);
            if du >= 3 {
                continue;
            }
            for &v in &heavy_adj[u] {
                if dist_buf[v] == u8::MAX {
                    dist_buf[v] = du + 1;
                    queue.push_back(v);
                }
            }
        }
    }

    // Heavy-atom topological properties.
    let mut in_ring = vec![false; n_heavy];
    for ring in mol.sssr_rings() {
        for orig_idx in ring {
            if let Some(Some(hi)) = base.to_heavy.get(orig_idx) {
                if *hi < n_heavy {
                    in_ring[*hi] = true;
                }
            }
        }
    }

    let mut is_chiral = vec![false; n_heavy];
    for (hi, flag) in is_chiral.iter_mut().enumerate() {
        let orig = base.from_mol[hi];
        if let Some(atom) = mol.atoms.get(orig) {
            if atom.stereo_tag != AtomStereoTag::None {
                *flag = true;
            }
        }
    }

    let mut is_aromatic_heavy = vec![false; n_heavy];
    let mut is_carbonyl_o = vec![false; n_heavy];
    for bond in &mol.bonds {
        let Some(Some(ha)) = base.to_heavy.get(bond.a) else {
            continue;
        };
        let Some(Some(hb)) = base.to_heavy.get(bond.b) else {
            continue;
        };
        if bond.aromatic {
            is_aromatic_heavy[*ha] = true;
            is_aromatic_heavy[*hb] = true;
        } else if bond.order == 2 {
            let ea = base.heavy_elements[*ha].as_str();
            let eb = base.heavy_elements[*hb].as_str();
            if ea == "C" && eb == "O" {
                is_carbonyl_o[*hb] = true;
            } else if ea == "O" && eb == "C" {
                is_carbonyl_o[*ha] = true;
            }
        }
    }
    for hi in 0..n_heavy {
        let atom_id = conf.atoms[heavy_to_3d[hi]].atom_index;
        if conf
            .aromatic_rings
            .iter()
            .any(|r| r.atom_indices.contains(&atom_id))
        {
            is_aromatic_heavy[hi] = true;
        }
    }

    let is_polar: Vec<bool> = base
        .heavy_elements
        .iter()
        .map(|el| matches!(el.as_str(), "N" | "O" | "F" | "Cl" | "Br" | "S"))
        .collect();

    let heavy_pos: Vec<[f64; 3]> = heavy_to_3d
        .iter()
        .map(|&idx| conf.atoms[idx].coords_angstrom)
        .collect();
    let heavy_atom_ids: Vec<usize> = heavy_to_3d
        .iter()
        .map(|&idx| conf.atoms[idx].atom_index)
        .collect();

    // Flatten explicit proton records.
    let mut total_h = 0usize;
    let mut heavy_h_ranges = Vec::with_capacity(n_heavy);
    for h_list in heavy_attached_h {
        let start = total_h;
        total_h += h_list.len();
        heavy_h_ranges.push([start, total_h]);
    }
    let mut h_parent_heavy = Vec::with_capacity(total_h);
    let mut h_3d_indices = Vec::with_capacity(total_h);
    let mut h_positions = Vec::with_capacity(total_h);
    for (hi, h_list) in heavy_attached_h.iter().enumerate() {
        for &h_idx in h_list {
            h_parent_heavy.push(hi);
            h_3d_indices.push(h_idx);
            h_positions.push(conf.atoms[h_idx].coords_angstrom);
        }
    }

    // Precompute per-proton ring current, McConnell anisotropy, Grant–Cheney steric score, and H_GEOM_DIM vector.
    let mut h_rc = vec![0.0f64; total_h];
    let mut h_aniso = vec![0.0f64; total_h];
    let mut h_gc_score = vec![0.0f64; total_h];
    let mut x_h_geom = vec![0.0f32; total_h * H_GEOM_DIM];

    for p in 0..total_h {
        let parent_h = h_parent_heavy[p];
        let parent_pos = heavy_pos[parent_h];
        let parent_id = heavy_atom_ids[parent_h];
        let hp_3d_idx = h_3d_indices[p];
        let hp_id = conf.atoms[hp_3d_idx].atom_index;
        let hp_pos = h_positions[p];

        let ch_vec = v_sub(hp_pos, parent_pos);
        let ch_norm = v_norm(ch_vec);
        let ch_unit = if ch_norm > 1e-9 {
            Some([
                ch_vec[0] / ch_norm,
                ch_vec[1] / ch_norm,
                ch_vec[2] / ch_norm,
            ])
        } else {
            None
        };

        // [0] Ring-current shielding (skip rings containing this proton OR its parent heavy atom).
        let mut rc_sum = 0.0f64;
        let mut min_arom_d = f64::INFINITY;
        let mut nearest_arom_cos = 0.0f64;
        for ring in &conf.aromatic_rings {
            if ring.atom_indices.contains(&hp_id) || ring.atom_indices.contains(&parent_id) {
                continue;
            }
            rc_sum +=
                haigh_mallion_ring_current_ppm(ring, hp_pos, DEFAULT_RING_CURRENT_CUTOFF_ANGSTROM)?;
            let dc = v_dist(hp_pos, ring.center);
            if dc < min_arom_d {
                min_arom_d = dc;
                if let Some(u_ch) = ch_unit {
                    let rn = v_norm(ring.normal);
                    if rn > 1e-9 {
                        let cos_t = (v_dot(u_ch, ring.normal) / rn).abs().clamp(0.0, 1.0);
                        nearest_arom_cos = cos_t * (-((dc - 3.2) * (dc - 3.2)) / 2.5).exp();
                    }
                }
            }
        }
        let rc_clamped = rc_sum.clamp(-5.0, 5.0);
        h_rc[p] = rc_clamped;

        // [1] McConnell anisotropy at proton.
        let aniso_clamped = total_anisotropy_ppm(
            &conf.anisotropic_groups,
            hp_pos,
            hp_id,
            DEFAULT_ANISOTROPY_CUTOFF_ANGSTROM,
        )?
        .clamp(-5.0, 5.0);
        h_aniso[p] = aniso_clamped;

        // [2] & [12] Grant–Cheney non-geminal H–H steric score (positive in [0, 10]) and min H-H distance.
        let mut gc_delta_sum = 0.0f64;
        let mut min_hh_d = f64::INFINITY;
        for q in 0..total_h {
            if h_parent_heavy[q] == parent_h {
                continue;
            }
            let dv = v_sub(h_positions[q], hp_pos);
            let d = v_norm(dv);
            if d < min_hh_d {
                min_hh_d = d;
            }
            if d > 1e-9 && d < GRANT_CHENEY_CUTOFF_ANGSTROM {
                if let Some(u_ch) = ch_unit {
                    let u_hh = [dv[0] / d, dv[1] / d, dv[2] / d];
                    let cos_ch = v_dot(u_ch, u_hh);
                    gc_delta_sum += grant_cheney_hh_steric_delta_ppm(d, cos_ch)?;
                }
            }
        }
        let gc_score = (-gc_delta_sum).clamp(0.0, 10.0);
        h_gc_score[p] = gc_score;

        // Heavy-atom neighborhood distances relative to proton p (excluding parent heavy).
        let mut min_polar_d = f64::INFINITY;
        let mut min_co_d = f64::INFINITY;
        let mut cnt_3 = 0usize;
        let mut cnt_4 = 0usize;
        for j in 0..n_heavy {
            if j == parent_h {
                continue;
            }
            let d = v_dist(hp_pos, heavy_pos[j]);
            if d <= 3.0 {
                cnt_3 += 1;
            }
            if d <= 4.0 {
                cnt_4 += 1;
            }
            if is_polar[j] && d < min_polar_d {
                min_polar_d = d;
            }
            if is_carbonyl_o[j] && d < min_co_d {
                min_co_d = d;
            }
        }

        let row = &mut x_h_geom[p * H_GEOM_DIM..(p + 1) * H_GEOM_DIM];
        row[0] = rc_clamped as f32;
        row[1] = aniso_clamped as f32;
        row[2] = gc_score as f32;
        if min_polar_d.is_finite() {
            for (k, &c) in POLAR_RBF_CENTERS.iter().enumerate() {
                row[3 + k] = (-H_RBF_GAMMA * (min_polar_d - c) * (min_polar_d - c)).exp() as f32;
            }
        }
        if min_arom_d.is_finite() {
            for (k, &c) in AROM_RBF_CENTERS.iter().enumerate() {
                row[7 + k] = (-H_RBF_GAMMA * (min_arom_d - c) * (min_arom_d - c)).exp() as f32;
            }
            row[10] = nearest_arom_cos as f32;
        }
        if min_co_d.is_finite() {
            row[11] = (-min_co_d / 2.5).exp() as f32;
        }
        if min_hh_d.is_finite() {
            let d_eff = min_hh_d.max(1.2);
            row[12] = (1.0 / (d_eff * d_eff)) as f32;
        }
        row[13] = (cnt_3 as f32) / 6.0;
        row[14] = (cnt_4 as f32) / 12.0;
        row[15] = if in_ring[parent_h] { 1.0 } else { 0.0 };
    }

    // Build concatenated heavy-atom node features [num_heavy * (108 + 16)].
    let mut x_node = vec![0.0f32; n_heavy * NODE3D_TOTAL_DIM];
    for i in 0..n_heavy {
        let src_2d = &base.x_node[i * NODE_FEAT_DIM_V2_HBOND..(i + 1) * NODE_FEAT_DIM_V2_HBOND];
        let dst = &mut x_node[i * NODE3D_TOTAL_DIM..(i + 1) * NODE3D_TOTAL_DIM];
        dst[..NODE_FEAT_DIM_V2_HBOND].copy_from_slice(src_2d);
        let g = &mut dst[NODE_FEAT_DIM_V2_HBOND..NODE3D_TOTAL_DIM];

        let pi = heavy_pos[i];
        let aid = heavy_atom_ids[i];

        // [0] Ring-current shielding at heavy atom i.
        let mut rc_i = 0.0f64;
        for ring in &conf.aromatic_rings {
            if ring.atom_indices.contains(&aid) {
                continue;
            }
            rc_i += haigh_mallion_ring_current_ppm(ring, pi, DEFAULT_RING_CURRENT_CUTOFF_ANGSTROM)?;
        }
        g[0] = rc_i.clamp(-5.0, 5.0) as f32;

        // [1..=3], [5..=7] Aggregated over attached explicit Hs.
        let [hs, he] = heavy_h_ranges[i];
        let h_count = he - hs;
        if h_count > 0 {
            let inv = 1.0 / (h_count as f64);
            let mut rc_sum = 0.0;
            let mut rc_min = f64::INFINITY;
            let mut rc_max = f64::NEG_INFINITY;
            let mut aniso_sum = 0.0;
            let mut gc_sum = 0.0;
            let mut gc_max = f64::NEG_INFINITY;
            for p in hs..he {
                let r = h_rc[p];
                rc_sum += r;
                rc_min = rc_min.min(r);
                rc_max = rc_max.max(r);
                aniso_sum += h_aniso[p];
                let sc = h_gc_score[p];
                gc_sum += sc;
                gc_max = gc_max.max(sc);
            }
            g[1] = (rc_sum * inv) as f32;
            g[2] = rc_min as f32;
            g[3] = rc_max as f32;
            g[5] = (aniso_sum * inv) as f32;
            g[6] = (gc_sum * inv) as f32;
            g[7] = gc_max as f32;
        }

        // [4] McConnell anisotropy at heavy atom i.
        let aniso_i = total_anisotropy_ppm(
            &conf.anisotropic_groups,
            pi,
            aid,
            DEFAULT_ANISOTROPY_CUTOFF_ANGSTROM,
        )?
        .clamp(-5.0, 5.0);
        g[4] = aniso_i as f32;

        // [8..=13] Heavy-atom spatial neighborhood descriptors.
        let mut gamma_gauche = 0.0f64;
        let mut cnt_30 = 0usize;
        let mut cnt_40 = 0usize;
        let mut cnt_55 = 0usize;
        let mut cnt_polar_38 = 0usize;
        let mut cnt_arom_45 = 0usize;
        for j in 0..n_heavy {
            if j == i {
                continue;
            }
            let d = v_dist(pi, heavy_pos[j]);
            let td = topo_dist[i * n_heavy + j];
            if td == 3 {
                gamma_gauche += (-((d - 2.9) * (d - 2.9)) / 0.8).exp();
            }
            if d <= 3.0 {
                cnt_30 += 1;
            }
            if d <= 4.0 {
                cnt_40 += 1;
            }
            if d <= f64::from(SPATIAL_CUTOFF_A) {
                cnt_55 += 1;
            }
            if is_polar[j] && d <= 3.8 {
                cnt_polar_38 += 1;
            }
            if is_aromatic_heavy[j] && td >= 2 && d <= 4.5 {
                cnt_arom_45 += 1;
            }
        }
        g[8] = gamma_gauche as f32;
        g[9] = (cnt_30 as f32) / 6.0;
        g[10] = (cnt_40 as f32) / 12.0;
        g[11] = (cnt_55 as f32) / 24.0;
        g[12] = (cnt_polar_38 as f32) / 6.0;
        g[13] = (cnt_arom_45 as f32) / 8.0;
        g[14] = (h_count as f32) / 4.0;

        // [15] Diastereotopicity proxy.
        let is_carbon = base.heavy_elements[i] == "C";
        let has_chiral_nbr = heavy_adj[i].iter().any(|&nb| is_chiral[nb]);
        let diastereo =
            is_chiral[i] || (is_carbon && h_count >= 2 && (in_ring[i] || has_chiral_nbr));
        g[15] = if diastereo { 1.0 } else { 0.0 };
    }

    // Build directed spatial + covalent edges (SPATIAL_EDGE_DIM = 36).
    let mut edge_index = Vec::new();
    let mut edge_attr = Vec::new();
    let rbf_step = (RBF_EDGE_MAX_A - RBF_EDGE_MIN_A) / ((RBF_EDGE_COUNT - 1) as f64);

    for src in 0..n_heavy {
        for dst in 0..n_heavy {
            if src == dst {
                continue;
            }
            let d = v_dist(heavy_pos[src], heavy_pos[dst]);
            let cov_opt = cov_edge_map.get(&(src, dst)).copied();
            if cov_opt.is_none() && d > f64::from(SPATIAL_CUTOFF_A) {
                continue;
            }
            edge_index.push([src, dst]);
            let mut feat = [0.0f32; SPATIAL_EDGE_DIM];
            if let Some(ei) = cov_opt {
                let src_e = &base.edge_attr[ei * EDGE_FEAT_DIM_V2..(ei + 1) * EDGE_FEAT_DIM_V2];
                feat[..EDGE_FEAT_DIM_V2].copy_from_slice(src_e);
                feat[18] = 0.0;
            } else {
                feat[18] = 1.0;
            }
            let td = topo_dist[src * n_heavy + dst];
            match td {
                1 => feat[19] = 1.0,
                2 => feat[20] = 1.0,
                3 => feat[21] = 1.0,
                _ => feat[22] = 1.0,
            }
            let d_ratio = (d / f64::from(SPATIAL_CUTOFF_A)).clamp(0.0, 1.0);
            let env = 0.5 * (1.0 + (PI * d_ratio).cos());
            for k in 0..RBF_EDGE_COUNT {
                let c = RBF_EDGE_MIN_A + rbf_step * (k as f64);
                feat[23 + k] = (env * (-RBF_EDGE_GAMMA * (d - c) * (d - c)).exp()) as f32;
            }
            let d_eff = d.max(1.0);
            feat[35] = (1.0 / (d_eff * d_eff * d_eff)) as f32;
            edge_attr.extend_from_slice(&feat);
        }
    }

    Ok(Conformer3dGraphFeatures {
        num_heavy: n_heavy,
        num_edges: edge_index.len(),
        x_node,
        edge_index,
        edge_attr,
        solvent: solv_vec,
        x_h_geom,
        h_parent_heavy,
        heavy_h_ranges,
        from_mol: base.from_mol,
    })
}

// ============================================================================
// 4. Exact Forward Pass & Ensemble / Boltzmann Prediction
// ============================================================================

/// Per-conformer 3D residual prediction (`(mean_delta_ppm, std_ppm)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Conformer3dResidualPrediction {
    /// Predicted `13C` residual shift `(mu, sd)` per heavy atom `0..num_heavy`.
    pub c13_delta: Vec<(f64, f64)>,
    /// Predicted `1H` residual shift `(mu, sd)` per explicit proton, grouped by heavy atom.
    pub h1_delta_by_heavy: Vec<Vec<(f64, f64)>>,
    /// Mean `1H` residual shift `(mu, sd)` across attached explicit protons for each heavy atom.
    pub h1_mean_by_heavy: Vec<Option<(f64, f64)>>,
}

/// Boltzmann-averaged ensemble 3D residual prediction (`(mean_delta_ppm, std_ppm)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ensemble3dResidualPrediction {
    pub boltzmann_weights: Vec<f64>,
    /// Boltzmann-averaged `13C` residual `(mu, sd)` per heavy atom.
    pub c13_delta: Vec<(f64, f64)>,
    /// Boltzmann-averaged `1H` residual `(mu, sd)` per explicit proton, grouped by heavy atom.
    pub h1_delta_by_heavy: Vec<Vec<(f64, f64)>>,
    /// Boltzmann-averaged mean `1H` residual `(mu, sd)` across attached explicit protons per heavy atom.
    pub h1_mean_by_heavy: Vec<Option<(f64, f64)>>,
}

#[inline]
fn silu_exact(x: f32) -> f32 {
    x / (1.0f32 + (-x).exp())
}

#[inline]
fn softplus_3d(raw: f32) -> f32 {
    let sp = if raw > 20.0 {
        raw
    } else if raw < -20.0 {
        raw.exp()
    } else {
        (1.0f32 + raw.exp()).ln()
    };
    sp + SIGMA3D_FLOOR
}

type DualResidualPairs = (Vec<(f64, f64)>, Vec<(f64, f64)>);

fn forward_member(
    member: &ConformerGnn3dMember,
    hidden_dim: usize,
    node_dim: usize,
    edge_dim: usize,
    h_geom_dim: usize,
    solv_dim: usize,
    feat: &Conformer3dGraphFeatures,
) -> DualResidualPairs {
    let n = feat.num_heavy;
    let m = feat.num_edges;
    let total_h = feat.h_parent_heavy.len();

    let mut solv_proj = vec![0.0f32; hidden_dim];
    member.solv_in.forward_into(&feat.solvent, &mut solv_proj);

    let mut h = vec![0.0f32; n * hidden_dim];
    let mut tmp = vec![0.0f32; hidden_dim];
    for i in 0..n {
        let xn = &feat.x_node[i * node_dim..(i + 1) * node_dim];
        let hi = &mut h[i * hidden_dim..(i + 1) * hidden_dim];
        member.node_in.forward_into(xn, hi);
        for d in 0..hidden_dim {
            hi[d] += solv_proj[d];
        }
        member.in_norm.forward_inplace(hi);
        for v in hi.iter_mut() {
            *v = silu_exact(*v);
        }
    }

    let mut agg = vec![0.0f32; n * hidden_dim];
    let mut edge_emb = vec![0.0f32; hidden_dim];
    let mut upd_mid = vec![0.0f32; hidden_dim];
    for layer in &member.layers {
        agg.fill(0.0);
        for e in 0..m {
            let [src, dst] = feat.edge_index[e];
            let ea = &feat.edge_attr[e * edge_dim..(e + 1) * edge_dim];
            layer.edge_lin.forward_into(ea, &mut edge_emb);
            let h_src = &h[src * hidden_dim..(src + 1) * hidden_dim];
            let a_dst = &mut agg[dst * hidden_dim..(dst + 1) * hidden_dim];
            for d in 0..hidden_dim {
                a_dst[d] += silu_exact(h_src[d] + edge_emb[d]);
            }
        }
        for i in 0..n {
            let ai = &agg[i * hidden_dim..(i + 1) * hidden_dim];
            layer.upd_fc1.forward_into(ai, &mut upd_mid);
            for v in upd_mid.iter_mut() {
                *v = silu_exact(*v);
            }
            layer.upd_fc2.forward_into(&upd_mid, &mut tmp);
            let hi = &mut h[i * hidden_dim..(i + 1) * hidden_dim];
            for d in 0..hidden_dim {
                hi[d] += tmp[d];
            }
            layer.norm.forward_inplace(hi);
        }
    }

    // 13C residual readout per heavy atom.
    let mut c_in = vec![0.0f32; hidden_dim + solv_dim];
    c_in[hidden_dim..].copy_from_slice(&feat.solvent);
    let mut out2 = [0.0f32; 2];
    let mut c13_out = Vec::with_capacity(n);
    for i in 0..n {
        c_in[..hidden_dim].copy_from_slice(&h[i * hidden_dim..(i + 1) * hidden_dim]);
        member.c_fc1.forward_into(&c_in, &mut upd_mid);
        for v in upd_mid.iter_mut() {
            *v = silu_exact(*v);
        }
        member.c_fc2.forward_into(&upd_mid, &mut out2);
        c13_out.push((f64::from(out2[0]), f64::from(softplus_3d(out2[1]))));
    }

    // 1H residual readout per explicit proton.
    let mut h_in = vec![0.0f32; hidden_dim + h_geom_dim + solv_dim];
    h_in[hidden_dim + h_geom_dim..].copy_from_slice(&feat.solvent);
    let mut h1_out = Vec::with_capacity(total_h);
    for p in 0..total_h {
        let parent = feat.h_parent_heavy[p];
        h_in[..hidden_dim].copy_from_slice(&h[parent * hidden_dim..(parent + 1) * hidden_dim]);
        h_in[hidden_dim..hidden_dim + h_geom_dim]
            .copy_from_slice(&feat.x_h_geom[p * h_geom_dim..(p + 1) * h_geom_dim]);
        member.h_fc1.forward_into(&h_in, &mut upd_mid);
        for v in upd_mid.iter_mut() {
            *v = silu_exact(*v);
        }
        member.h_fc2.forward_into(&upd_mid, &mut out2);
        h1_out.push((f64::from(out2[0]), f64::from(softplus_3d(out2[1]))));
    }

    (c13_out, h1_out)
}

fn pool_ensemble_predictions(
    member_preds: &[Vec<(f64, f64)>],
    count: usize,
    sigma_scale: f64,
) -> Vec<(f64, f64)> {
    let k = member_preds.len() as f64;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let mut mu_sum = 0.0f64;
        for mp in member_preds {
            mu_sum += mp[i].0;
        }
        let mu = mu_sum / k;
        let mut alea_sum = 0.0f64;
        let mut epis_sum = 0.0f64;
        for mp in member_preds {
            let sd = mp[i].1 * sigma_scale;
            alea_sum += sd * sd;
            let dm = mp[i].0 - mu;
            epis_sum += dm * dm;
        }
        let var = (alea_sum + epis_sum) / k;
        out.push((mu, var.max(0.0).sqrt()));
    }
    out
}

fn summarize_h1_mean(h1_by_heavy: &[Vec<(f64, f64)>]) -> Vec<Option<(f64, f64)>> {
    h1_by_heavy
        .iter()
        .map(|hs| {
            if hs.is_empty() {
                return None;
            }
            let k = hs.len() as f64;
            let mu = hs.iter().map(|&(m, _)| m).sum::<f64>() / k;
            let var = hs
                .iter()
                .map(|&(m, sd)| {
                    let dm = m - mu;
                    sd * sd + dm * dm
                })
                .sum::<f64>()
                / k;
            Some((mu, var.max(0.0).sqrt()))
        })
        .collect()
}

/// Predict ensemble-pooled `13C` and `1H` 3D residual shifts from pre-extracted features.
pub fn predict_features_3d_residuals(
    bundle: &ConformerGnn3dBundle,
    feat: &Conformer3dGraphFeatures,
) -> Result<Conformer3dResidualPrediction, ConformerShiftError> {
    bundle.validate(false)?;
    let n = feat.num_heavy;
    let total_h = feat.h_parent_heavy.len();
    if feat.x_node.len() != n * bundle.node_dim {
        return Err(ConformerShiftError::MismatchedLength {
            context: "x_node".to_string(),
            expected: n * bundle.node_dim,
            actual: feat.x_node.len(),
        });
    }
    if feat.edge_attr.len() != feat.num_edges * bundle.edge_dim
        || feat.edge_index.len() != feat.num_edges
    {
        return Err(ConformerShiftError::MismatchedLength {
            context: "edge_attr / edge_index".to_string(),
            expected: feat.num_edges * bundle.edge_dim,
            actual: feat.edge_attr.len(),
        });
    }
    if feat.x_h_geom.len() != total_h * bundle.h_geom_dim {
        return Err(ConformerShiftError::MismatchedLength {
            context: "x_h_geom".to_string(),
            expected: total_h * bundle.h_geom_dim,
            actual: feat.x_h_geom.len(),
        });
    }

    let masked_buf;
    let feat: &Conformer3dGraphFeatures = if bundle.metadata.zero_3d_inputs == Some(true) {
        let mut f = feat.clone();
        for row in f.x_node.chunks_exact_mut(NODE3D_TOTAL_DIM) {
            row[NODE_FEAT_DIM_V2_HBOND..NODE3D_TOTAL_DIM].fill(0.0);
        }
        let mut new_ei = Vec::with_capacity(f.num_edges);
        let mut new_ea = Vec::with_capacity(f.edge_attr.len());
        for (idx, &edge) in f.edge_index.iter().enumerate() {
            let start = idx * SPATIAL_EDGE_DIM;
            let row = &f.edge_attr[start..start + SPATIAL_EDGE_DIM];
            if row[EDGE_FEAT_DIM_V2] < 0.5 {
                new_ei.push(edge);
                new_ea.extend_from_slice(&row[..EDGE_FEAT_DIM_V2]);
                new_ea.extend(std::iter::repeat_n(
                    0.0f32,
                    SPATIAL_EDGE_DIM - EDGE_FEAT_DIM_V2,
                ));
            }
        }
        f.num_edges = new_ei.len();
        f.edge_index = new_ei;
        f.edge_attr = new_ea;
        f.x_h_geom.fill(0.0);
        masked_buf = f;
        &masked_buf
    } else {
        feat
    };

    let mut c13_members = Vec::with_capacity(bundle.members.len());
    let mut h1_members = Vec::with_capacity(bundle.members.len());
    for member in &bundle.members {
        let (c_out, h_out) = forward_member(
            member,
            bundle.hidden_dim,
            bundle.node_dim,
            bundle.edge_dim,
            bundle.h_geom_dim,
            bundle.solv_dim,
            feat,
        );
        c13_members.push(c_out);
        h1_members.push(h_out);
    }

    let c13_delta =
        pool_ensemble_predictions(&c13_members, n, f64::from(bundle.metadata.sigma_scale_c13));
    let h1_flat = pool_ensemble_predictions(
        &h1_members,
        total_h,
        f64::from(bundle.metadata.sigma_scale_h1),
    );

    let mut h1_delta_by_heavy = Vec::with_capacity(n);
    for &[hs, he] in &feat.heavy_h_ranges {
        h1_delta_by_heavy.push(h1_flat[hs..he].to_vec());
    }
    let h1_mean_by_heavy = summarize_h1_mean(&h1_delta_by_heavy);

    Ok(Conformer3dResidualPrediction {
        c13_delta,
        h1_delta_by_heavy,
        h1_mean_by_heavy,
    })
}

/// Predict ensemble-pooled `13C` and `1H` 3D residual shifts for a single conformer.
pub fn predict_conformer_3d_residuals(
    bundle: &ConformerGnn3dBundle,
    mol: &AnalytMol,
    solvent: Option<&str>,
    conf: &Conformer3D,
    heavy_to_3d: &[usize],
    heavy_attached_h: &[Vec<usize>],
) -> Result<Conformer3dResidualPrediction, ConformerShiftError> {
    let feat = extract_3d_graph_features(mol, solvent, conf, heavy_to_3d, heavy_attached_h)?;
    predict_features_3d_residuals(bundle, &feat)
}

/// Predict Boltzmann-averaged `13C` and `1H` 3D residual shifts across a conformer ensemble,
/// combining intra-conformer ensemble variance and inter-conformer conformational variance
/// via the law of total variance.
pub fn predict_ensemble_3d_residuals(
    bundle: &ConformerGnn3dBundle,
    mol: &AnalytMol,
    solvent: Option<&str>,
    ensemble: &ConformerEnsemble,
    heavy_to_3d: &[usize],
    heavy_attached_h: &[Vec<usize>],
    temperature_k: f64,
) -> Result<Ensemble3dResidualPrediction, ConformerShiftError> {
    bundle.validate(false)?;
    ensemble.validate()?;
    let energies: Vec<f64> = ensemble
        .conformers
        .iter()
        .map(|c| c.energy_kcal_mol)
        .collect();
    let weights = compute_boltzmann_weights(&energies, temperature_k)?;

    #[cfg(not(target_arch = "wasm32"))]
    let per_conf: Vec<Conformer3dResidualPrediction> = if ensemble.conformers.len() >= 4 {
        std::thread::scope(|s| {
            let handles: Vec<_> = ensemble
                .conformers
                .iter()
                .map(|conf| {
                    s.spawn(move || {
                        predict_conformer_3d_residuals(
                            bundle,
                            mol,
                            solvent,
                            conf,
                            heavy_to_3d,
                            heavy_attached_h,
                        )
                    })
                })
                .collect();
            let mut out = Vec::with_capacity(handles.len());
            for handle in handles {
                let res = handle.join().map_err(|_| {
                    ConformerShiftError::PluginInvalidOutput(
                        "conformer 3D GNN worker thread panicked".to_string(),
                    )
                })??;
                out.push(res);
            }
            Ok::<_, ConformerShiftError>(out)
        })?
    } else {
        ensemble
            .conformers
            .iter()
            .map(|conf| {
                predict_conformer_3d_residuals(
                    bundle,
                    mol,
                    solvent,
                    conf,
                    heavy_to_3d,
                    heavy_attached_h,
                )
            })
            .collect::<Result<Vec<_>, _>>()?
    };

    #[cfg(target_arch = "wasm32")]
    let per_conf: Vec<Conformer3dResidualPrediction> = ensemble
        .conformers
        .iter()
        .map(|conf| {
            predict_conformer_3d_residuals(
                bundle,
                mol,
                solvent,
                conf,
                heavy_to_3d,
                heavy_attached_h,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;

    let n_heavy = per_conf[0].c13_delta.len();
    let mut c13_delta = Vec::with_capacity(n_heavy);
    for i in 0..n_heavy {
        let mu = per_conf
            .iter()
            .zip(&weights)
            .map(|(p, &w)| w * p.c13_delta[i].0)
            .sum::<f64>();
        let var = per_conf
            .iter()
            .zip(&weights)
            .map(|(p, &w)| {
                let (m, sd) = p.c13_delta[i];
                let dm = m - mu;
                w * (sd * sd + dm * dm)
            })
            .sum::<f64>();
        c13_delta.push((mu, var.max(0.0).sqrt()));
    }

    let mut h1_delta_by_heavy = Vec::with_capacity(n_heavy);
    for i in 0..n_heavy {
        let nh = per_conf[0].h1_delta_by_heavy[i].len();
        let mut hs_out = Vec::with_capacity(nh);
        for j in 0..nh {
            let mu = per_conf
                .iter()
                .zip(&weights)
                .map(|(p, &w)| w * p.h1_delta_by_heavy[i][j].0)
                .sum::<f64>();
            let var = per_conf
                .iter()
                .zip(&weights)
                .map(|(p, &w)| {
                    let (m, sd) = p.h1_delta_by_heavy[i][j];
                    let dm = m - mu;
                    w * (sd * sd + dm * dm)
                })
                .sum::<f64>();
            hs_out.push((mu, var.max(0.0).sqrt()));
        }
        h1_delta_by_heavy.push(hs_out);
    }
    let h1_mean_by_heavy = summarize_h1_mean(&h1_delta_by_heavy);

    Ok(Ensemble3dResidualPrediction {
        boltzmann_weights: weights,
        c13_delta,
        h1_delta_by_heavy,
        h1_mean_by_heavy,
    })
}

// ============================================================================
// 5. Compact Quantized Binary Codec (FNMR3D01)
// ============================================================================

fn write_u32_le(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn write_f32_le(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn write_quant_linear(buf: &mut Vec<u8>, ql: &QuantLinear) {
    for &w in &ql.weights_i8 {
        buf.push(w as u8);
    }
    for &s in &ql.scales {
        write_f32_le(buf, s);
    }
    for &b in &ql.bias {
        write_f32_le(buf, b);
    }
}

fn write_layer_norm(buf: &mut Vec<u8>, ln: &LayerNormParams) {
    for &g in &ln.gamma {
        write_f32_le(buf, g);
    }
    for &b in &ln.beta {
        write_f32_le(buf, b);
    }
}

/// Encode a validated [`ConformerGnn3dBundle`] into the compact `FNMR3D01` binary format.
pub fn encode_3d_gnn_bundle(bundle: &ConformerGnn3dBundle) -> Result<Vec<u8>, ConformerShiftError> {
    bundle.validate(false)?;
    let meta_bytes = serde_json::to_vec(&bundle.metadata).map_err(|e| {
        ConformerShiftError::PluginManifestInvalid(format!("serialize 3D GNN metadata: {e}"))
    })?;
    if meta_bytes.len() > MAX_3D_METADATA_BYTES {
        return Err(ConformerShiftError::PluginManifestInvalid(format!(
            "3D GNN metadata length {} exceeds cap {MAX_3D_METADATA_BYTES}",
            meta_bytes.len()
        )));
    }

    let mut payload = Vec::new();
    for member in &bundle.members {
        write_quant_linear(&mut payload, &member.node_in);
        write_quant_linear(&mut payload, &member.solv_in);
        write_layer_norm(&mut payload, &member.in_norm);
        for layer in &member.layers {
            write_quant_linear(&mut payload, &layer.edge_lin);
            write_quant_linear(&mut payload, &layer.upd_fc1);
            write_quant_linear(&mut payload, &layer.upd_fc2);
            write_layer_norm(&mut payload, &layer.norm);
        }
        write_quant_linear(&mut payload, &member.c_fc1);
        write_quant_linear(&mut payload, &member.c_fc2);
        write_quant_linear(&mut payload, &member.h_fc1);
        write_quant_linear(&mut payload, &member.h_fc2);
    }

    let total_len = HEADER_3D_BYTES
        .checked_add(meta_bytes.len())
        .and_then(|x| x.checked_add(payload.len()))
        .ok_or_else(|| {
            ConformerShiftError::InvalidParameter("3D GNN bundle size overflow".to_string())
        })?;
    if total_len > MAX_3D_BUNDLE_BYTES {
        return Err(ConformerShiftError::InvalidParameter(format!(
            "3D GNN bundle size {total_len} exceeds cap {MAX_3D_BUNDLE_BYTES}"
        )));
    }

    let mut flags = bundle.flags;
    if bundle.metadata.weights_trained {
        flags |= FLAG_3D_WEIGHTS_TRAINED;
    } else {
        flags &= !FLAG_3D_WEIGHTS_TRAINED;
    }

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(FERRIC_3DGNN_MAGIC);
    write_u32_le(&mut out, FERRIC_3DGNN_VERSION);
    write_u32_le(&mut out, flags);
    write_u32_le(&mut out, bundle.members.len() as u32);
    write_u32_le(&mut out, bundle.n_layers as u32);
    write_u32_le(&mut out, bundle.hidden_dim as u32);
    write_u32_le(&mut out, bundle.node_dim as u32);
    write_u32_le(&mut out, bundle.edge_dim as u32);
    write_u32_le(&mut out, bundle.h_geom_dim as u32);
    write_u32_le(&mut out, bundle.solv_dim as u32);
    write_u32_le(&mut out, meta_bytes.len() as u32);
    write_u32_le(&mut out, payload.len() as u32);
    out.extend_from_slice(&meta_bytes);
    out.extend_from_slice(&payload);
    Ok(out)
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize, label: &str) -> Result<&'a [u8], ConformerShiftError> {
        let end = self.pos.checked_add(n).ok_or_else(|| {
            ConformerShiftError::PluginInvalidOutput(format!("cursor overflow reading {label}"))
        })?;
        if end > self.bytes.len() {
            return Err(ConformerShiftError::PluginInvalidOutput(format!(
                "truncated FNMR3D01 buffer reading {label}: need {n} bytes at {}",
                self.pos
            )));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u32_le(&mut self, label: &str) -> Result<u32, ConformerShiftError> {
        let b = self.read_bytes(4, label)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32_vec(&mut self, count: usize, label: &str) -> Result<Vec<f32>, ConformerShiftError> {
        let byte_len = count.checked_mul(4).ok_or_else(|| {
            ConformerShiftError::PluginInvalidOutput(format!("size overflow reading {label}"))
        })?;
        let raw = self.read_bytes(byte_len, label)?;
        let mut out = Vec::with_capacity(count);
        for chunk in raw.chunks_exact(4) {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if !v.is_finite() {
                return Err(ConformerShiftError::NonFiniteValue(format!(
                    "non-finite float in {label}"
                )));
            }
            out.push(v);
        }
        Ok(out)
    }

    fn read_quant_linear(
        &mut self,
        out_dim: usize,
        in_dim: usize,
        label: &str,
    ) -> Result<QuantLinear, ConformerShiftError> {
        let w_len = out_dim.checked_mul(in_dim).ok_or_else(|| {
            ConformerShiftError::PluginInvalidOutput(format!("dim overflow reading {label}"))
        })?;
        let raw_w = self.read_bytes(w_len, label)?;
        let weights_i8: Vec<i8> = raw_w.iter().map(|&b| b as i8).collect();
        let scales = self.read_f32_vec(out_dim, &format!("{label}.scales"))?;
        let bias = self.read_f32_vec(out_dim, &format!("{label}.bias"))?;
        let ql = QuantLinear {
            out_dim,
            in_dim,
            weights_i8,
            scales,
            bias,
        };
        validate_quant_linear(&ql, out_dim, in_dim, label)?;
        Ok(ql)
    }

    fn read_layer_norm(
        &mut self,
        dim: usize,
        label: &str,
    ) -> Result<LayerNormParams, ConformerShiftError> {
        let gamma = self.read_f32_vec(dim, &format!("{label}.gamma"))?;
        let beta = self.read_f32_vec(dim, &format!("{label}.beta"))?;
        let ln = LayerNormParams { dim, gamma, beta };
        validate_layer_norm(&ln, dim, label)?;
        Ok(ln)
    }
}

/// Strictly decode and validate an `FNMR3D01` binary bundle.
pub fn decode_3d_gnn_bundle(
    bytes: &[u8],
    require_trained: bool,
) -> Result<ConformerGnn3dBundle, ConformerShiftError> {
    if bytes.len() > MAX_3D_BUNDLE_BYTES {
        return Err(ConformerShiftError::InvalidParameter(format!(
            "FNMR3D01 bundle length {} exceeds MAX_3D_BUNDLE_BYTES ({MAX_3D_BUNDLE_BYTES})",
            bytes.len()
        )));
    }
    if bytes.len() < HEADER_3D_BYTES {
        return Err(ConformerShiftError::PluginInvalidOutput(format!(
            "FNMR3D01 bundle too short: {} < {HEADER_3D_BYTES}",
            bytes.len()
        )));
    }
    let mut cur = Cursor::new(bytes);
    let magic = cur.read_bytes(8, "magic")?;
    if magic != FERRIC_3DGNN_MAGIC {
        return Err(ConformerShiftError::PluginInvalidOutput(
            "invalid FNMR3D01 magic header".to_string(),
        ));
    }
    let version = cur.read_u32_le("version")?;
    if version != FERRIC_3DGNN_VERSION {
        return Err(ConformerShiftError::PluginInvalidOutput(format!(
            "unsupported FNMR3D01 version {version}, expected {FERRIC_3DGNN_VERSION}"
        )));
    }
    let flags = cur.read_u32_le("flags")?;
    let k_members = cur.read_u32_le("k_members")? as usize;
    let n_layers = cur.read_u32_le("n_layers")? as usize;
    let hidden_dim = cur.read_u32_le("hidden_dim")? as usize;
    let node_dim = cur.read_u32_le("node_dim")? as usize;
    let edge_dim = cur.read_u32_le("edge_dim")? as usize;
    let h_geom_dim = cur.read_u32_le("h_geom_dim")? as usize;
    let solv_dim = cur.read_u32_le("solv_dim")? as usize;
    let meta_len = cur.read_u32_le("meta_len")? as usize;
    let payload_len = cur.read_u32_le("payload_len")? as usize;

    if k_members == 0 || k_members > MAX_3D_ENSEMBLE_MEMBERS {
        return Err(ConformerShiftError::InvalidParameter(format!(
            "invalid k_members {k_members}"
        )));
    }
    if n_layers == 0 || n_layers > MAX_3D_LAYERS {
        return Err(ConformerShiftError::InvalidParameter(format!(
            "invalid n_layers {n_layers}"
        )));
    }
    if hidden_dim == 0 || hidden_dim > MAX_3D_HIDDEN_DIM {
        return Err(ConformerShiftError::InvalidParameter(format!(
            "invalid hidden_dim {hidden_dim}"
        )));
    }
    if node_dim != NODE3D_TOTAL_DIM
        || edge_dim != SPATIAL_EDGE_DIM
        || h_geom_dim != H_GEOM_DIM
        || solv_dim != SOLVENT_3D_DIM
    {
        return Err(ConformerShiftError::InvalidParameter(format!(
            "incompatible FNMR3D01 feature dims: node={node_dim}, edge={edge_dim}, h_geom={h_geom_dim}, solv={solv_dim}"
        )));
    }
    if meta_len > MAX_3D_METADATA_BYTES {
        return Err(ConformerShiftError::PluginManifestInvalid(format!(
            "metadata length {meta_len} exceeds cap {MAX_3D_METADATA_BYTES}"
        )));
    }
    let expected_total = HEADER_3D_BYTES
        .checked_add(meta_len)
        .and_then(|x| x.checked_add(payload_len))
        .ok_or_else(|| {
            ConformerShiftError::PluginInvalidOutput("FNMR3D01 length overflow".to_string())
        })?;
    if expected_total != bytes.len() {
        return Err(ConformerShiftError::PluginInvalidOutput(format!(
            "FNMR3D01 EOF mismatch: header declares {expected_total} bytes, got {}",
            bytes.len()
        )));
    }

    let meta_raw = cur.read_bytes(meta_len, "metadata")?;
    let meta_str = std::str::from_utf8(meta_raw).map_err(|e| {
        ConformerShiftError::PluginManifestInvalid(format!("metadata not valid UTF-8: {e}"))
    })?;
    let metadata: ConformerGnn3dMetadata = serde_json::from_str(meta_str).map_err(|e| {
        ConformerShiftError::PluginManifestInvalid(format!("invalid metadata JSON: {e}"))
    })?;
    if require_trained && (flags & FLAG_3D_WEIGHTS_TRAINED) == 0 {
        return Err(ConformerShiftError::PluginUnavailable(format!(
            "3D GNN bundle '{}' missing trained-weights header flag",
            metadata.model_id
        )));
    }
    metadata.validate(require_trained)?;

    let mut members = Vec::with_capacity(k_members);
    for _ in 0..k_members {
        let node_in = cur.read_quant_linear(hidden_dim, node_dim, "node_in")?;
        let solv_in = cur.read_quant_linear(hidden_dim, solv_dim, "solv_in")?;
        let in_norm = cur.read_layer_norm(hidden_dim, "in_norm")?;
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let edge_lin = cur.read_quant_linear(hidden_dim, edge_dim, "layer.edge_lin")?;
            let upd_fc1 = cur.read_quant_linear(hidden_dim, hidden_dim, "layer.upd_fc1")?;
            let upd_fc2 = cur.read_quant_linear(hidden_dim, hidden_dim, "layer.upd_fc2")?;
            let norm = cur.read_layer_norm(hidden_dim, "layer.norm")?;
            layers.push(Gine3dLayer {
                edge_lin,
                upd_fc1,
                upd_fc2,
                norm,
            });
        }
        let c_fc1 = cur.read_quant_linear(hidden_dim, hidden_dim + solv_dim, "c_fc1")?;
        let c_fc2 = cur.read_quant_linear(2, hidden_dim, "c_fc2")?;
        let h_fc1 =
            cur.read_quant_linear(hidden_dim, hidden_dim + h_geom_dim + solv_dim, "h_fc1")?;
        let h_fc2 = cur.read_quant_linear(2, hidden_dim, "h_fc2")?;
        members.push(ConformerGnn3dMember {
            node_in,
            solv_in,
            in_norm,
            layers,
            c_fc1,
            c_fc2,
            h_fc1,
            h_fc2,
        });
    }

    if cur.pos != bytes.len() {
        return Err(ConformerShiftError::PluginInvalidOutput(format!(
            "FNMR3D01 trailing payload bytes: consumed {}, total {}",
            cur.pos,
            bytes.len()
        )));
    }

    let bundle = ConformerGnn3dBundle {
        flags,
        n_layers,
        hidden_dim,
        node_dim,
        edge_dim,
        h_geom_dim,
        solv_dim,
        metadata,
        members,
    };
    bundle.validate(require_trained)?;
    Ok(bundle)
}

// ============================================================================
// 6. ConformerShiftPlugin Adapter
// ============================================================================

/// Wrapper exposing a validated [`ConformerGnn3dBundle`] as a [`ConformerShiftPlugin`].
#[derive(Debug, Clone)]
pub struct ConformerGnn3dPlugin {
    bundle: ConformerGnn3dBundle,
    manifest: ConformerPluginManifest,
    solvent: Option<String>,
}

impl ConformerGnn3dPlugin {
    pub fn from_bundle(
        bundle: ConformerGnn3dBundle,
        solvent: Option<String>,
        require_trained: bool,
    ) -> Result<Self, ConformerShiftError> {
        bundle.validate(require_trained)?;
        let manifest = ConformerPluginManifest {
            format_version: CONFORMER_PLUGIN_FORMAT_V1.to_string(),
            plugin_id: bundle.metadata.model_id.clone(),
            architecture: bundle.metadata.architecture.clone(),
            weights_trained: bundle.weights_trained(),
            license: bundle.metadata.license.clone(),
            provenance: bundle.metadata.provenance.clone(),
        };
        manifest.validate(require_trained)?;
        Ok(Self {
            bundle,
            manifest,
            solvent,
        })
    }

    pub fn from_bytes(
        bytes: &[u8],
        solvent: Option<String>,
        require_trained: bool,
    ) -> Result<Self, ConformerShiftError> {
        let bundle = decode_3d_gnn_bundle(bytes, require_trained)?;
        Self::from_bundle(bundle, solvent, require_trained)
    }

    pub fn bundle(&self) -> &ConformerGnn3dBundle {
        &self.bundle
    }
}

type ConformerMolMapping = (AnalytMol, Vec<usize>, Vec<Vec<usize>>);

fn build_mol_and_mapping_from_conformer(
    conf: &Conformer3D,
) -> Result<ConformerMolMapping, ConformerShiftError> {
    if conf.bonds.is_empty() && conf.atoms.len() > 1 {
        return Err(ConformerShiftError::InvalidGeometry(
            "conformer requires explicit bonds for ConformerGnn3dPlugin inference".to_string(),
        ));
    }
    let mut mol = AnalytMol::new();
    let mut heavy_to_3d = Vec::new();
    let mut conf_to_heavy = vec![None; conf.atoms.len()];

    for (pos, atom) in conf.atoms.iter().enumerate() {
        let mut a = AnalytAtom::new(&atom.element);
        if let Some(q) = atom.formal_charge {
            a = a.with_charge(q);
        }
        mol.add_atom(a);
        if !atom.is_hydrogen() {
            let hi = heavy_to_3d.len();
            heavy_to_3d.push(pos);
            conf_to_heavy[pos] = Some(hi);
        }
    }

    let mut heavy_attached_h = vec![Vec::new(); heavy_to_3d.len()];
    for bond in &conf.bonds {
        let b = if bond.aromatic {
            AnalytBond::aromatic_bond(bond.atom_a, bond.atom_b, bond.order)
        } else {
            AnalytBond::new(bond.atom_a, bond.atom_b, bond.order)
        };
        mol.add_bond(b);
        let a_h = conf.atoms[bond.atom_a].is_hydrogen();
        let b_h = conf.atoms[bond.atom_b].is_hydrogen();
        if a_h && !b_h {
            if let Some(hi) = conf_to_heavy[bond.atom_b] {
                heavy_attached_h[hi].push(bond.atom_a);
            }
        } else if b_h && !a_h {
            if let Some(hi) = conf_to_heavy[bond.atom_a] {
                heavy_attached_h[hi].push(bond.atom_b);
            }
        }
    }

    Ok((mol, heavy_to_3d, heavy_attached_h))
}

impl ConformerShiftPlugin for ConformerGnn3dPlugin {
    fn plugin_id(&self) -> &str {
        &self.manifest.plugin_id
    }

    fn weights_trained(&self) -> bool {
        self.bundle.weights_trained()
    }

    fn manifest(&self) -> Option<&ConformerPluginManifest> {
        Some(&self.manifest)
    }

    fn predict_conformer_residuals(
        &self,
        conformer: &Conformer3D,
    ) -> Result<Vec<f64>, ConformerShiftError> {
        conformer.validate()?;
        let (mol, heavy_to_3d, heavy_attached_h) = build_mol_and_mapping_from_conformer(conformer)?;
        let pred = predict_conformer_3d_residuals(
            &self.bundle,
            &mol,
            self.solvent.as_deref(),
            conformer,
            &heavy_to_3d,
            &heavy_attached_h,
        )?;
        let mut out = vec![0.0f64; conformer.atoms.len()];
        for (hi, &pos3d) in heavy_to_3d.iter().enumerate() {
            out[pos3d] = pred.c13_delta[hi].0;
            for (j, &h_pos3d) in heavy_attached_h[hi].iter().enumerate() {
                out[h_pos3d] = pred.h1_delta_by_heavy[hi][j].0;
            }
        }
        Ok(out)
    }
}

// ============================================================================
// 7. Validation & Small Linear Algebra Helpers
// ============================================================================

fn validate_sigma_scale(v: f32, label: &str) -> Result<(), ConformerShiftError> {
    if !v.is_finite() || !(MIN_SIGMA_SCALE..=MAX_SIGMA_SCALE).contains(&v) {
        return Err(ConformerShiftError::InvalidParameter(format!(
            "{label} ({v}) must be finite in [{MIN_SIGMA_SCALE}, {MAX_SIGMA_SCALE}]"
        )));
    }
    Ok(())
}

fn validate_quant_linear(
    ql: &QuantLinear,
    expected_out: usize,
    expected_in: usize,
    label: &str,
) -> Result<(), ConformerShiftError> {
    if ql.out_dim != expected_out || ql.in_dim != expected_in {
        return Err(ConformerShiftError::InvalidParameter(format!(
            "{label} dims ({}x{}) != expected ({expected_out}x{expected_in})",
            ql.out_dim, ql.in_dim
        )));
    }
    let expected_w = expected_out.checked_mul(expected_in).ok_or_else(|| {
        ConformerShiftError::InvalidParameter(format!("{label} weight dim overflow"))
    })?;
    if ql.weights_i8.len() != expected_w
        || ql.scales.len() != expected_out
        || ql.bias.len() != expected_out
    {
        return Err(ConformerShiftError::MismatchedLength {
            context: label.to_string(),
            expected: expected_w,
            actual: ql.weights_i8.len(),
        });
    }
    for &s in &ql.scales {
        if !s.is_finite() || s <= 0.0 || s > MAX_PARAM_SCALE {
            return Err(ConformerShiftError::InvalidParameter(format!(
                "{label}.scale ({s}) must be finite in (0, {MAX_PARAM_SCALE}]"
            )));
        }
    }
    for &b in &ql.bias {
        if !b.is_finite() || b.abs() > MAX_PARAM_BIAS {
            return Err(ConformerShiftError::InvalidParameter(format!(
                "{label}.bias ({b}) must be finite with |b| <= {MAX_PARAM_BIAS}"
            )));
        }
    }
    Ok(())
}

fn validate_layer_norm(
    ln: &LayerNormParams,
    expected_dim: usize,
    label: &str,
) -> Result<(), ConformerShiftError> {
    if ln.dim != expected_dim || ln.gamma.len() != expected_dim || ln.beta.len() != expected_dim {
        return Err(ConformerShiftError::MismatchedLength {
            context: label.to_string(),
            expected: expected_dim,
            actual: ln.dim,
        });
    }
    for &g in &ln.gamma {
        if !g.is_finite() || g.abs() > MAX_PARAM_SCALE {
            return Err(ConformerShiftError::InvalidParameter(format!(
                "{label}.gamma ({g}) is non-finite or out of bounds"
            )));
        }
    }
    for &b in &ln.beta {
        if !b.is_finite() || b.abs() > MAX_PARAM_SCALE {
            return Err(ConformerShiftError::InvalidParameter(format!(
                "{label}.beta ({b}) is non-finite or out of bounds"
            )));
        }
    }
    // Keep reference to LAYER_NORM_EPS explicit so parity with nmr_gnn is clear.
    let _ = LAYER_NORM_EPS;
    Ok(())
}

#[inline]
fn v_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn v_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn v_norm(a: [f64; 3]) -> f64 {
    v_dot(a, a).sqrt()
}

#[inline]
fn v_dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    v_norm(v_sub(a, b))
}

// ============================================================================
// 8. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem_analyt::conformer_shifts::{
        AnisotropicGroup3D, AromaticRing3D, Atom3D, Bond3D,
    };

    fn make_deterministic_linear(out_dim: usize, in_dim: usize, seed: u64) -> QuantLinear {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut next = || {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let x = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
            ((x >> 40) as f32) / ((1u32 << 23) as f32) - 1.0
        };
        let mut weights = Vec::with_capacity(out_dim * in_dim);
        for _ in 0..out_dim * in_dim {
            weights.push(next() * 0.25);
        }
        let bias: Vec<f32> = (0..out_dim).map(|_| next() * 0.05).collect();
        QuantLinear::quantize_from_f32(out_dim, in_dim, &weights, &bias).unwrap()
    }

    fn make_test_bundle(
        k_members: usize,
        n_layers: usize,
        hidden_dim: usize,
        trained: bool,
    ) -> ConformerGnn3dBundle {
        let mut members = Vec::with_capacity(k_members);
        for k in 0..k_members {
            let base = (k as u64 + 1) * 1009;
            let mut layers = Vec::with_capacity(n_layers);
            for l in 0..n_layers {
                let ls = base + (l as u64 + 1) * 97;
                layers.push(Gine3dLayer {
                    edge_lin: make_deterministic_linear(hidden_dim, SPATIAL_EDGE_DIM, ls + 1),
                    upd_fc1: make_deterministic_linear(hidden_dim, hidden_dim, ls + 2),
                    upd_fc2: make_deterministic_linear(hidden_dim, hidden_dim, ls + 3),
                    norm: LayerNormParams::identity(hidden_dim),
                });
            }
            members.push(ConformerGnn3dMember {
                node_in: make_deterministic_linear(hidden_dim, NODE3D_TOTAL_DIM, base + 10),
                solv_in: make_deterministic_linear(hidden_dim, SOLVENT_3D_DIM, base + 11),
                in_norm: LayerNormParams::identity(hidden_dim),
                layers,
                c_fc1: make_deterministic_linear(
                    hidden_dim,
                    hidden_dim + SOLVENT_3D_DIM,
                    base + 20,
                ),
                c_fc2: make_deterministic_linear(2, hidden_dim, base + 21),
                h_fc1: make_deterministic_linear(
                    hidden_dim,
                    hidden_dim + H_GEOM_DIM + SOLVENT_3D_DIM,
                    base + 30,
                ),
                h_fc2: make_deterministic_linear(2, hidden_dim, base + 31),
            });
        }
        ConformerGnn3dBundle {
            flags: if trained { FLAG_3D_WEIGHTS_TRAINED } else { 0 },
            n_layers,
            hidden_dim,
            node_dim: NODE3D_TOTAL_DIM,
            edge_dim: SPATIAL_EDGE_DIM,
            h_geom_dim: H_GEOM_DIM,
            solv_dim: SOLVENT_3D_DIM,
            metadata: ConformerGnn3dMetadata {
                model_id: "test-3d-gnn".to_string(),
                architecture: "SE3-SpatialGINE-v1".to_string(),
                license: "MIT".to_string(),
                provenance: "synthetic unit test".to_string(),
                weights_trained: trained,
                sigma_scale_c13: 1.0,
                sigma_scale_h1: 1.0,
                train_notes: Some("synthetic".to_string()),
                val_mae_c13_ppm: None,
                val_mae_h1_ppm: None,
                prediction_mode: None,
                blend_alpha_c13: None,
                blend_alpha_h1: None,
                zero_3d_inputs: None,
            },
            members,
        }
    }

    /// Build a chiral-neighbor molecule: HO-CH(F)-CH2-OH with explicit protons on CH2.
    /// The two methylene protons experience distinct 3D environments relative to F and OH.
    fn make_diastereotopic_ch2_fixture() -> (AnalytMol, Conformer3D, Vec<usize>, Vec<Vec<usize>>) {
        let mut mol = AnalytMol::new();
        // 0: C(chiral), 1: C(CH2), 2: O(at C0), 3: F(at C0), 4: O(at C1)
        mol.add_atom(AnalytAtom::new("C").with_stereo(AtomStereoTag::R));
        mol.add_atom(AnalytAtom::new("C"));
        mol.add_atom(AnalytAtom::new("O"));
        mol.add_atom(AnalytAtom::new("F"));
        mol.add_atom(AnalytAtom::new("O"));
        mol.add_bond(AnalytBond::single(0, 1));
        mol.add_bond(AnalytBond::single(0, 2));
        mol.add_bond(AnalytBond::single(0, 3));
        mol.add_bond(AnalytBond::single(1, 4));

        let atoms = vec![
            Atom3D::new("C", [0.00, 0.00, 0.00], 0),    // 0
            Atom3D::new("C", [1.52, 0.00, 0.00], 1),    // 1
            Atom3D::new("O", [-0.50, 1.30, 0.30], 2),   // 2
            Atom3D::new("F", [-0.45, -0.80, -1.05], 3), // 3
            Atom3D::new("O", [2.05, 1.15, -0.60], 4),   // 4
            Atom3D::new("H", [-0.45, -0.55, 0.85], 5),  // 5 on C0
            Atom3D::new("H", [1.90, -0.85, -0.55], 6),  // 6 Ha on C1 (near F!)
            Atom3D::new("H", [1.90, -0.10, 1.02], 7),   // 7 Hb on C1 (far from F, near C0-H!)
        ];
        let bonds = vec![
            Bond3D::new(0, 1, 1),
            Bond3D::new(0, 2, 1),
            Bond3D::new(0, 3, 1),
            Bond3D::new(1, 4, 1),
            Bond3D::new(0, 5, 1),
            Bond3D::new(1, 6, 1),
            Bond3D::new(1, 7, 1),
        ];
        // Add a nearby aromatic ring & carbonyl group to exercise all 3D physics channels.
        let ring = AromaticRing3D::from_vertices(
            vec![
                [3.6, 0.0, 2.2],
                [4.3, 1.2, 2.2],
                [3.6, 2.4, 2.2],
                [2.2, 2.4, 2.2],
                [1.5, 1.2, 2.2],
                [2.2, 0.0, 2.2],
            ],
            1.0,
            vec![100, 101, 102, 103, 104, 105],
        )
        .unwrap();
        let co = AnisotropicGroup3D::carbonyl_from_atoms(
            [0.2, 3.2, -0.8],
            [-0.4, 4.2, -0.8],
            [1.6, 3.0, -0.8],
            vec![200, 201],
        )
        .unwrap();
        let conf = Conformer3D {
            id: "conf0".to_string(),
            energy_kcal_mol: 0.0,
            atoms,
            bonds,
            aromatic_rings: vec![ring],
            anisotropic_groups: vec![co],
        };
        let heavy_to_3d = vec![0, 1, 2, 3, 4];
        let heavy_attached_h = vec![vec![5], vec![6, 7], vec![], vec![], vec![]];
        (mol, conf, heavy_to_3d, heavy_attached_h)
    }

    fn apply_se3_transform(conf: &Conformer3D, rot: [[f64; 3]; 3], trans: [f64; 3]) -> Conformer3D {
        let xf_pt = |p: [f64; 3]| {
            [
                rot[0][0] * p[0] + rot[0][1] * p[1] + rot[0][2] * p[2] + trans[0],
                rot[1][0] * p[0] + rot[1][1] * p[1] + rot[1][2] * p[2] + trans[1],
                rot[2][0] * p[0] + rot[2][1] * p[1] + rot[2][2] * p[2] + trans[2],
            ]
        };
        let xf_vec = |v: [f64; 3]| {
            [
                rot[0][0] * v[0] + rot[0][1] * v[1] + rot[0][2] * v[2],
                rot[1][0] * v[0] + rot[1][1] * v[1] + rot[1][2] * v[2],
                rot[2][0] * v[0] + rot[2][1] * v[1] + rot[2][2] * v[2],
            ]
        };
        let mut out = conf.clone();
        for a in &mut out.atoms {
            a.coords_angstrom = xf_pt(a.coords_angstrom);
        }
        for r in &mut out.aromatic_rings {
            r.vertices = r.vertices.iter().map(|&v| xf_pt(v)).collect();
            r.center = xf_pt(r.center);
            r.normal = xf_vec(r.normal);
        }
        for g in &mut out.anisotropic_groups {
            g.center = xf_pt(g.center);
            g.axis = xf_vec(g.axis);
        }
        out
    }

    fn rotation_matrix_euler(alpha: f64, beta: f64, gamma: f64) -> [[f64; 3]; 3] {
        let (sa, ca) = alpha.sin_cos();
        let (sb, cb) = beta.sin_cos();
        let (sg, cg) = gamma.sin_cos();
        [
            [ca * cb, ca * sb * sg - sa * cg, ca * sb * cg + sa * sg],
            [sa * cb, sa * sb * sg + ca * cg, sa * sb * cg - ca * sg],
            [-sb, cb * sg, cb * cg],
        ]
    }

    #[test]
    fn encode_decode_roundtrip_and_production_size() {
        let bundle = make_test_bundle(4, 3, 64, true);
        let bytes = encode_3d_gnn_bundle(&bundle).unwrap();
        assert!(
            bytes.len() < 4 * 1024 * 1024,
            "K=4, L=3, H=64 bundle {} bytes exceeds 4 MB target",
            bytes.len()
        );
        let decoded = decode_3d_gnn_bundle(&bytes, true).unwrap();
        assert_eq!(bundle, decoded);

        // Fail-closed validation checks.
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(decode_3d_gnn_bundle(&bad_magic, false).is_err());

        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(decode_3d_gnn_bundle(&trailing, false).is_err());

        let untrained = make_test_bundle(2, 2, 32, false);
        let ubytes = encode_3d_gnn_bundle(&untrained).unwrap();
        assert!(decode_3d_gnn_bundle(&ubytes, true).is_err());
        assert!(decode_3d_gnn_bundle(&ubytes, false).is_ok());
    }

    #[test]
    fn se3_rotation_translation_invariance() {
        let bundle = make_test_bundle(2, 2, 32, true);
        let (mol, conf, heavy_to_3d, heavy_attached_h) = make_diastereotopic_ch2_fixture();
        let pred_a = predict_conformer_3d_residuals(
            &bundle,
            &mol,
            Some("CDCl3"),
            &conf,
            &heavy_to_3d,
            &heavy_attached_h,
        )
        .unwrap();

        let rot = rotation_matrix_euler(0.73, -1.14, 2.09);
        let trans = [12.3, -7.8, 42.1];
        let conf_xf = apply_se3_transform(&conf, rot, trans);
        let pred_b = predict_conformer_3d_residuals(
            &bundle,
            &mol,
            Some("CDCl3"),
            &conf_xf,
            &heavy_to_3d,
            &heavy_attached_h,
        )
        .unwrap();

        let mut max_diff = 0.0f64;
        for (a, b) in pred_a.c13_delta.iter().zip(&pred_b.c13_delta) {
            max_diff = max_diff.max((a.0 - b.0).abs()).max((a.1 - b.1).abs());
        }
        for (ha, hb) in pred_a
            .h1_delta_by_heavy
            .iter()
            .zip(&pred_b.h1_delta_by_heavy)
        {
            for (a, b) in ha.iter().zip(hb) {
                max_diff = max_diff.max((a.0 - b.0).abs()).max((a.1 - b.1).abs());
            }
        }
        assert!(
            max_diff < 1e-5,
            "SE(3) invariance violated: max_diff = {max_diff}"
        );
        println!("se3_max_diff={max_diff:.3e}");
    }

    #[test]
    fn diastereotopic_ch2_protons_receive_distinct_predictions() {
        let bundle = make_test_bundle(2, 2, 32, true);
        let (mol, conf, heavy_to_3d, heavy_attached_h) = make_diastereotopic_ch2_fixture();
        let pred = predict_conformer_3d_residuals(
            &bundle,
            &mol,
            Some("CDCl3"),
            &conf,
            &heavy_to_3d,
            &heavy_attached_h,
        )
        .unwrap();

        let ch2_h = &pred.h1_delta_by_heavy[1];
        assert_eq!(ch2_h.len(), 2);
        let delta_ppm = (ch2_h[0].0 - ch2_h[1].0).abs();
        assert!(
            delta_ppm > 1e-4,
            "expected distinct shifts for diastereotopic CH2 protons, got delta={delta_ppm}"
        );
        println!(
            "diastereotopic_ch2_delta_ppm={delta_ppm:.6} ha=({:.6},{:.6}) hb=({:.6},{:.6})",
            ch2_h[0].0, ch2_h[0].1, ch2_h[1].0, ch2_h[1].1
        );
        assert!(ch2_h[0].1 >= f64::from(SIGMA3D_FLOOR));
        assert!(ch2_h[1].1 >= f64::from(SIGMA3D_FLOOR));
    }

    #[test]
    fn boltzmann_ensemble_variance_and_plugin_adapter() {
        let bundle = make_test_bundle(2, 2, 32, true);
        let (mol, conf0, heavy_to_3d, heavy_attached_h) = make_diastereotopic_ch2_fixture();
        let mut conf1 = conf0.clone();
        conf1.id = "conf1".to_string();
        conf1.energy_kcal_mol = 0.4;
        conf1.atoms[7].coords_angstrom = [1.85, 0.70, 0.80];

        let ens = ConformerEnsemble::new(vec![conf0.clone(), conf1.clone()]);
        let ens_pred = predict_ensemble_3d_residuals(
            &bundle,
            &mol,
            Some("DMSO-d6"),
            &ens,
            &heavy_to_3d,
            &heavy_attached_h,
            298.15,
        )
        .unwrap();
        assert_eq!(ens_pred.boltzmann_weights.len(), 2);
        let w_sum: f64 = ens_pred.boltzmann_weights.iter().sum();
        assert!((w_sum - 1.0).abs() < 1e-12);
        assert!(ens_pred.boltzmann_weights[0] > ens_pred.boltzmann_weights[1]);
        assert!(ens_pred.h1_mean_by_heavy[1].is_some());
        assert!(ens_pred.h1_mean_by_heavy[2].is_none());

        // Test 4-conformer parallel path (native std::thread::scope).
        let ens4 = ConformerEnsemble::new(vec![
            conf0.clone(),
            conf1.clone(),
            conf0.clone(),
            conf1.clone(),
        ]);
        let ens4_pred = predict_ensemble_3d_residuals(
            &bundle,
            &mol,
            Some("DMSO-d6"),
            &ens4,
            &heavy_to_3d,
            &heavy_attached_h,
            298.15,
        )
        .unwrap();
        for (a, b) in ens_pred.c13_delta.iter().zip(&ens4_pred.c13_delta) {
            assert!((a.0 - b.0).abs() < 1e-10);
            assert!((a.1 - b.1).abs() < 1e-10);
        }

        // Test ConformerShiftPlugin adapter.
        let bytes = encode_3d_gnn_bundle(&bundle).unwrap();
        let plugin =
            ConformerGnn3dPlugin::from_bytes(&bytes, Some("CDCl3".to_string()), true).unwrap();
        assert!(plugin.weights_trained());
        assert_eq!(plugin.plugin_id(), "test-3d-gnn");
        let res = plugin.predict_conformer_residuals(&conf0).unwrap();
        assert_eq!(res.len(), conf0.atoms.len());
        assert!(res.iter().all(|v| v.is_finite()));
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn optional_python_pytorch_parity_check() {
        let Ok(bundle_path) = std::env::var("FERRIC_3DGNN_PARITY_BUNDLE") else {
            return;
        };
        let Ok(cases_path) = std::env::var("FERRIC_3DGNN_PARITY_CASES") else {
            return;
        };
        let bytes = std::fs::read(&bundle_path).unwrap();
        let bundle = decode_3d_gnn_bundle(&bytes, true).unwrap();
        let cases: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cases_path).unwrap()).unwrap();
        let mut max_diff = 0.0f64;
        for case in cases.as_array().unwrap() {
            let num_heavy = case["num_heavy"].as_u64().unwrap() as usize;
            let x_node: Vec<f32> = case["x_node"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            let edge_index: Vec<[usize; 2]> = case["edge_index"]
                .as_array()
                .unwrap()
                .iter()
                .map(|e| {
                    [
                        e[0].as_u64().unwrap() as usize,
                        e[1].as_u64().unwrap() as usize,
                    ]
                })
                .collect();
            let edge_attr: Vec<f32> = case["edge_attr"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            let mut solvent = [0.0f32; SOLVENT_3D_DIM];
            for (i, v) in case["solvent"].as_array().unwrap().iter().enumerate() {
                solvent[i] = v.as_f64().unwrap() as f32;
            }
            let x_h_geom: Vec<f32> = case["x_h_geom"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            let h_parent_heavy: Vec<usize> = case["h_parent_heavy"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            let mut heavy_h_ranges = Vec::with_capacity(num_heavy);
            let mut cursor = 0usize;
            for i in 0..num_heavy {
                let start = cursor;
                while cursor < h_parent_heavy.len() && h_parent_heavy[cursor] == i {
                    cursor += 1;
                }
                heavy_h_ranges.push([start, cursor]);
            }
            let feat = Conformer3dGraphFeatures {
                num_heavy,
                num_edges: edge_index.len(),
                x_node,
                edge_index,
                edge_attr,
                solvent,
                x_h_geom,
                h_parent_heavy,
                heavy_h_ranges,
                from_mol: (0..num_heavy).collect(),
            };
            let pred = predict_features_3d_residuals(&bundle, &feat).unwrap();
            for (i, exp) in case["expected_c13"].as_array().unwrap().iter().enumerate() {
                let emu = exp[0].as_f64().unwrap();
                let esd = exp[1].as_f64().unwrap();
                max_diff = max_diff
                    .max((pred.c13_delta[i].0 - emu).abs())
                    .max((pred.c13_delta[i].1 - esd).abs());
            }
            let mut h_idx = 0usize;
            for hs in &pred.h1_delta_by_heavy {
                for &(mu, sd) in hs {
                    let exp = &case["expected_h1"][h_idx];
                    let emu = exp[0].as_f64().unwrap();
                    let esd = exp[1].as_f64().unwrap();
                    max_diff = max_diff.max((mu - emu).abs()).max((sd - esd).abs());
                    h_idx += 1;
                }
            }
        }
        assert!(
            max_diff < 1e-4,
            "PyTorch <-> Rust parity mismatch: max_diff={max_diff}"
        );
        println!("pytorch_rust_parity_max_diff={max_diff:.3e}");
    }
}
